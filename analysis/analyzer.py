"""Per-move game analysis: evaluation backends, move classification, accuracy, caching (§7).

Conventions: every score in a MoveAnalysis is from the *mover's* point of view; ``white_probs``
holds White's win probability for each position of the game (n moves -> n + 1 points).
"""
from __future__ import annotations

import enum
import hashlib
import json
import logging
import math
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import chess
import chess.engine
import chess.pgn

from engine.config import get_path, resolve_model_path
from engine.scoring import DEFAULT_K, engine_score_win_prob

log = logging.getLogger(__name__)

ANALYSIS_VERSION = 1


class Label(str, enum.Enum):
    BEST = "Best"
    EXCELLENT = "Excellent"
    GOOD = "Good"
    INACCURACY = "Inaccuracy"
    MISTAKE = "Mistake"
    BLUNDER = "Blunder"


LABEL_ORDER: list[Label] = [Label.BEST, Label.EXCELLENT, Label.GOOD, Label.INACCURACY, Label.MISTAKE,
                            Label.BLUNDER]
LABEL_SYMBOLS: dict[Label, str] = {Label.BEST: "*", Label.EXCELLENT: "!", Label.GOOD: "+",
                                   Label.INACCURACY: "?!", Label.MISTAKE: "?", Label.BLUNDER: "??"}


class BackendError(RuntimeError):
    """The evaluation backend could not be started or stopped working."""


class AnalysisCancelled(Exception):
    """Raised when a stop event interrupts an analysis (nothing is cached)."""


# ===================================================================== scoring
def move_accuracy(delta_w: float) -> float:
    """Per-move accuracy (0-100) from the win-probability loss, Lichess-style:

        accuracy = 103.1668 * exp(-0.04354 * (100 * delta_w)) - 3.1669,  clamped to [0, 100]

    rounded to 2 decimals, so a perfect move (delta_w = 0) scores 100 and a 20-point drop about 40.
    """
    acc = 103.1668 * math.exp(-0.04354 * 100.0 * max(0.0, delta_w)) - 3.1669
    return round(max(0.0, min(100.0, acc)), 2)


def _is_mate_for(score: chess.engine.Score) -> bool:
    """The side whose view ``score`` is from has (or has already delivered) a forced mate."""
    mate = score.mate()
    return mate is not None and (mate > 0 or (mate == 0 and score > chess.engine.Cp(0)))


def _is_mate_against(score: chess.engine.Score) -> bool:
    mate = score.mate()
    return mate is not None and (mate < 0 or (mate == 0 and score < chess.engine.Cp(0)))


@dataclass
class Classification:
    label: Label
    delta_w: float
    accuracy: float
    missed_mate: bool = False
    walked_into_mate: bool = False


def classify(before: chess.engine.Score, after: chess.engine.Score, is_best: bool, gives_mate: bool,
             thresholds: dict[str, float], k: float = DEFAULT_K) -> Classification:
    """Label one move from the mover's evals before it (best play) and after it (played move).

    Rules, in order: the engine's best move or a mating move is Best; walking into a forced mate
    that wasn't there before is a Blunder; letting a forced mate slip is at least a Mistake;
    otherwise the delta-W thresholds from config.yaml decide.
    """
    delta_w = max(0.0, engine_score_win_prob(before, k) - engine_score_win_prob(after, k))
    if is_best or gives_mate:
        delta_w = 0.0 if is_best else delta_w  # search noise can't make the engine's own move worse
        return Classification(Label.BEST, delta_w, move_accuracy(delta_w))
    walked = _is_mate_against(after) and not _is_mate_against(before)
    missed = _is_mate_for(before) and not _is_mate_for(after)
    if delta_w < thresholds["excellent"]:
        label = Label.EXCELLENT
    elif delta_w < thresholds["good"]:
        label = Label.GOOD
    elif delta_w < thresholds["inaccuracy"]:
        label = Label.INACCURACY
    elif delta_w < thresholds["mistake"]:
        label = Label.MISTAKE
    else:
        label = Label.BLUNDER
    if walked:
        label = Label.BLUNDER
    elif missed and LABEL_ORDER.index(label) < LABEL_ORDER.index(Label.MISTAKE):
        label = Label.MISTAKE
    return Classification(label, delta_w, move_accuracy(delta_w), missed, walked)


# ==================================================================== backends
class Backend(Protocol):
    name: str
    cache_id: str

    def analyse(self, board: chess.Board) -> tuple[chess.Move | None, chess.engine.PovScore]:
        """Best move and evaluation of ``board`` (PovScore, so .pov(color) works)."""
        ...

    def score_after(self, board_after: chess.Board) -> chess.engine.PovScore:
        """Evaluation of the position after the played move."""
        ...

    def close(self) -> None:
        ...


class OwnBackend:
    """This project's engine. Alpha-beta at a fixed depth (material), or MCTS with a fixed number
    of playouts (network, ``analysis.own_algorithm: auto``)."""

    def __init__(self, cfg: dict[str, Any], depth: int | None = None) -> None:
        from engine.player import Engine

        a = cfg["analysis"]
        self.depth = int(depth if depth is not None else a["own_depth"])
        tl = a.get("own_time_limit")
        playouts = int(a.get("own_playouts", 400))
        # time_limit=0 means "no limit" (None would fall back to the difficulty's limit)
        self.engine = Engine(cfg, depth=self.depth, time_limit=float(tl) if tl else 0.0,
                             algorithm=a.get("own_algorithm", "auto"), playouts=playouts)
        self.stop_event: threading.Event | None = None
        self._memo: dict[tuple, tuple[chess.Move | None, chess.engine.PovScore]] = {}
        path = resolve_model_path(cfg, cfg["engine"]["model"])
        ident = "material"
        if self.engine.uses_network and path is not None and path.is_file():
            st = path.stat()
            ident = f"{path.resolve()}:{st.st_mtime_ns}:{st.st_size}"
        common = f"t{tl}:k{self.engine.k}:m{self.engine.mate_score}"
        if self.engine.algorithm == "mcts":
            m = self.engine.mcts
            self.name = f"own ({self.engine.evaluator.name}, MCTS {playouts})"
            self.cache_id = (f"own:{ident}:mcts:p{playouts}:c{m.c_puct}:f{m.fpu_reduction}:"
                             f"b{m.batch_size}:s{m.smart_pruning}:{common}")
        else:
            qd = getattr(self.engine.evaluator, "quiescence_depth", 0)
            self.name = f"own ({self.engine.evaluator.name}, depth {self.depth})"
            self.cache_id = f"own:{ident}:d{self.depth}:q{qd}:{common}"

    def analyse(self, board: chess.Board) -> tuple[chess.Move | None, chess.engine.PovScore]:
        # MCTS treats in-tree repetitions as draws, so the result depends on the moves since the
        # last capture or pawn move as well as the position.
        hist = board.move_stack[len(board.move_stack) - min(board.halfmove_clock, len(board.move_stack)):]
        key = (board.fen(), tuple(m.uci() for m in hist))
        if self.engine.algorithm == "mcts" and key in self._memo:
            return self._memo[key]
        result = self.engine.search(board, stop_event=self.stop_event)
        out = (result.best_move, chess.engine.PovScore(self.engine.to_engine_score(result.score), board.turn))
        if self.engine.algorithm == "mcts" and not (self.stop_event and self.stop_event.is_set()):
            self._memo[key] = out  # a search cut short by cancelling must not be reused
        return out

    def score_after(self, board_after: chess.Board) -> chess.engine.PovScore:
        if self.engine.algorithm == "mcts":
            # Search the position after the move the same way as every other position (a child's
            # Q from the previous tree can rest on very few visits); reused as the next "before".
            # A claimable draw (threefold, 50-move) is scored 0, as Engine.evaluate does for alpha-beta.
            if board_after.is_checkmate():
                return chess.engine.PovScore(chess.engine.Mate(-0), board_after.turn)
            if board_after.is_game_over(claim_draw=True):
                return chess.engine.PovScore(chess.engine.Cp(0), board_after.turn)
            return self.analyse(board_after)[1]
        # Alpha-beta: searching the child at depth d-1 gives the exact value the root move has at
        # depth d (root_scores of non-best moves are only bounds).
        return self.engine.evaluate(board_after, depth=max(1, self.depth - 1), stop_event=self.stop_event)

    def close(self) -> None:
        pass


class StockfishBackend:
    """Local Stockfish via UCI (python-chess ``SimpleEngine``)."""

    def __init__(self, path: str | Path, depth: int, threads: int = 1, hash_mb: int = 64) -> None:
        path = Path(path).expanduser()
        if not path.is_file():
            raise BackendError(f"Stockfish not found at {path}")
        if not os.access(path, os.X_OK):
            raise BackendError(f"Stockfish at {path} is not executable")
        try:
            self.engine = chess.engine.SimpleEngine.popen_uci(str(path))
        except (OSError, chess.engine.EngineError, chess.engine.EngineTerminatedError) as exc:
            raise BackendError(f"could not start Stockfish at {path}: {exc}") from exc
        try:
            self.engine.configure({k: v for k, v in (("Threads", threads), ("Hash", hash_mb))
                                   if k in self.engine.options})
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError) as exc:
            self.close()
            raise BackendError(f"could not configure Stockfish at {path}: {exc}") from exc
        self.depth = depth
        self.name = f"stockfish (depth {depth})"
        version = self.engine.id.get("name", "stockfish")
        self.cache_id = f"stockfish:{version}:{path.resolve()}:d{depth}:t{threads}"
        self._memo: dict[str, tuple[chess.Move | None, chess.engine.PovScore]] = {}

    def analyse(self, board: chess.Board) -> tuple[chess.Move | None, chess.engine.PovScore]:
        key = board.fen()
        if key in self._memo:
            return self._memo[key]
        try:
            info = self.engine.analyse(board, chess.engine.Limit(depth=self.depth))
            pv = info.get("pv") or []
            best = pv[0] if pv else None
            if best is None and not board.is_game_over():
                best = self.engine.play(board, chess.engine.Limit(depth=self.depth)).move
            score = info["score"]
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError) as exc:
            raise BackendError(f"Stockfish stopped responding: {exc}") from exc
        except KeyError as exc:
            raise BackendError("Stockfish returned no score") from exc
        out = (best, score)
        self._memo[key] = out
        return out

    def score_after(self, board_after: chess.Board) -> chess.engine.PovScore:
        return self.analyse(board_after)[1]  # memoised: reused as the next ply's "before"

    def close(self) -> None:
        try:
            self.engine.quit()
        except Exception:  # noqa: BLE001 - already dead
            pass

    def __enter__(self) -> "StockfishBackend":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def select_backend(cfg: dict[str, Any], override: str | None = None, depth: int | None = None) -> Backend:
    """``auto``: Stockfish if ``analysis.stockfish_path`` is an executable file, else own."""
    a = cfg["analysis"]
    choice = (override or a.get("backend") or "auto").lower()
    sf_path = a.get("stockfish_path")
    sf_depth = int(depth if depth is not None else a["stockfish_depth"])
    threads, hash_mb = int(a.get("stockfish_threads", 1)), int(a.get("stockfish_hash_mb", 64))
    if choice == "own":
        return OwnBackend(cfg, depth)
    if choice == "stockfish":
        if not sf_path:
            raise BackendError("analysis.stockfish_path is not set (put it in config.local.yaml)")
        return StockfishBackend(sf_path, sf_depth, threads, hash_mb)
    if choice != "auto":
        raise ValueError(f"unknown analysis backend {choice!r}")
    if not sf_path:
        log.info("analysis backend: own (stockfish_path not set)")
        return OwnBackend(cfg, depth)
    try:
        return StockfishBackend(sf_path, sf_depth, threads, hash_mb)
    except BackendError as exc:
        log.warning("analysis backend: own (%s)", exc)
        return OwnBackend(cfg, depth)


# ==================================================================== analysis
@dataclass
class MoveAnalysis:
    ply: int                       # 0-based index into the game's moves
    move: chess.Move
    san: str
    color: chess.Color
    move_number: int
    eval_before: chess.engine.Score   # mover's view, best play
    best_move: chess.Move | None
    best_san: str | None
    eval_after: chess.engine.Score    # mover's view, after the played move
    label: Label = Label.GOOD
    delta_w: float = 0.0
    accuracy: float = 100.0
    missed_mate: bool = False
    walked_into_mate: bool = False

    @property
    def is_best(self) -> bool:
        return self.best_move is not None and self.best_move == self.move


@dataclass
class GameAnalysis:
    start_fen: str
    headers: dict[str, str]
    moves: list[MoveAnalysis]
    white_probs: list[float]                  # len(moves) + 1: start, then after each move
    white_scores: list[chess.engine.Score]    # White's view, same length
    backend_name: str
    warnings: list[str] = field(default_factory=list)
    from_cache: bool = False

    def accuracy(self, color: chess.Color) -> float | None:
        vals = [m.accuracy for m in self.moves if m.color == color]
        return sum(vals) / len(vals) if vals else None


ProgressFn = Callable[[int, int], None]


def _terminal_after_score(board_after: chess.Board) -> chess.engine.Score | None:
    """Mover's score when the played move ended the game (no backend call needed)."""
    if board_after.is_checkmate():
        return chess.engine.MateGiven
    if board_after.is_stalemate() or board_after.is_insufficient_material():
        return chess.engine.Cp(0)
    return None


def _white_view(score: chess.engine.Score, color: chess.Color) -> chess.engine.Score:
    return score if color == chess.WHITE else -score


def game_moves(game: chess.pgn.Game) -> tuple[list[chess.Move], list[str]]:
    """Mainline moves up to the first null move, plus warnings about PGN errors/null moves."""
    warnings: list[str] = []
    if game.errors:
        warnings.append(f"PGN has errors; analysing the legal moves before the first one ({game.errors[0]})")
    moves = list(game.mainline_moves())
    if any(not m for m in moves):
        moves = moves[: next(i for i, m in enumerate(moves) if not m)]
        warnings.append("null move found; analysis stops there")
    return moves, warnings


def analyze_game(game: chess.pgn.Game, backend: Backend, cfg: dict[str, Any],
                 progress: ProgressFn | None = None,
                 stop_event: threading.Event | None = None) -> GameAnalysis:
    """Analyse every move of ``game`` (raw evals + labels). Raises AnalysisCancelled if stopped."""
    variant = game.headers.get("Variant", "Standard").strip().lower()
    if variant not in ("standard", "chess", "from position"):
        raise ValueError(f"unsupported variant: {game.headers.get('Variant')}")
    board = game.board()
    start_fen = board.fen()
    moves, warnings = game_moves(game)
    if hasattr(backend, "stop_event"):
        backend.stop_event = stop_event  # lets a long search stop early
    raw = []
    n = len(moves)
    for i, move in enumerate(moves):
        if stop_event is not None and stop_event.is_set():
            raise AnalysisCancelled
        mover = board.turn
        best, before_pov = backend.analyse(board)
        san = board.san(move)
        best_san = board.san(best) if best is not None and best in board.legal_moves else None
        number = board.fullmove_number
        board.push(move)
        terminal = _terminal_after_score(board)
        if terminal is not None:
            after = terminal
        elif best == move:
            after = before_pov.pov(mover)  # the played move *is* the best line
        else:
            after = backend.score_after(board).pov(mover)
        if stop_event is not None and stop_event.is_set():
            raise AnalysisCancelled  # searches may have been cut short: don't keep their results
        raw.append((i, move, san, mover, number, before_pov.pov(mover), best, best_san, after))
        if progress is not None:
            progress(i + 1, n)
    return build_analysis(start_fen, dict(game.headers), raw, backend.name, cfg, warnings)


def build_analysis(start_fen: str, headers: dict[str, str], raw: list[tuple], backend_name: str,
                   cfg: dict[str, Any], warnings: list[str] | None = None,
                   from_cache: bool = False) -> GameAnalysis:
    """Classify raw per-move evals (labels are recomputed from config, so thresholds can change)."""
    a = cfg["analysis"]
    k = float(a.get("win_prob_k", DEFAULT_K))
    thresholds = {key: float(v) for key, v in a["thresholds"].items()}
    moves: list[MoveAnalysis] = []
    white_scores: list[chess.engine.Score] = []
    for (ply, move, san, color, number, before, best, best_san, after) in raw:
        delivered_mate = after.mate() == 0 and after > chess.engine.Cp(0)  # MateGiven
        c = classify(before, after, best is not None and best == move, delivered_mate, thresholds, k)
        moves.append(MoveAnalysis(ply, move, san, color, number, before, best, best_san, after, c.label,
                                  c.delta_w, c.accuracy, c.missed_mate, c.walked_into_mate))
    # Point 0 = start position (best play); point i + 1 = the position after move i, scored as
    # that move's eval_after, so the eval bar, graph and move header always agree.
    if raw:
        white_scores.append(_white_view(raw[0][5], raw[0][3]))
        white_scores += [_white_view(r[8], r[3]) for r in raw]
    else:
        white_scores.append(chess.engine.Cp(0))
    white_probs = [engine_score_win_prob(s, k) for s in white_scores]
    return GameAnalysis(start_fen, headers, moves, white_probs, white_scores, backend_name,
                        list(warnings or []), from_cache)


# ======================================================================= cache
def _score_to_json(score: chess.engine.Score) -> dict[str, Any]:
    mate = score.mate()
    if mate is not None:
        return {"mate": mate, "given": bool(mate == 0 and score > chess.engine.Cp(0))}
    return {"cp": score.score()}


def _score_from_json(d: dict[str, Any]) -> chess.engine.Score:
    if "cp" in d:
        return chess.engine.Cp(int(d["cp"]))
    if d.get("given"):
        return chess.engine.MateGiven
    return chess.engine.Mate(int(d["mate"])) if d["mate"] != 0 else chess.engine.Mate(-0)


def analysis_cache_key(game: chess.pgn.Game, backend: Backend) -> str:
    moves = [m.uci() for m in game_moves(game)[0]]
    ident = json.dumps([ANALYSIS_VERSION, game.board().fen(), moves, backend.cache_id])
    return hashlib.sha256(ident.encode()).hexdigest()[:32]


def analyze_game_cached(game: chess.pgn.Game, backend: Backend, cfg: dict[str, Any],
                        use_cache: bool = True, progress: ProgressFn | None = None,
                        stop_event: threading.Event | None = None) -> GameAnalysis:
    """Like :func:`analyze_game`, but reuses/stores raw results in data/cache/analysis/."""
    if not use_cache or not cfg["analysis"].get("cache", True):
        return analyze_game(game, backend, cfg, progress, stop_event)
    path = get_path(cfg, "analysis_cache") / f"{analysis_cache_key(game, backend)}.json"
    if path.is_file():
        try:
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            raw = []
            for r in data["moves"]:
                raw.append((r["ply"], chess.Move.from_uci(r["move"]), r["san"], bool(r["color"]), r["number"],
                            _score_from_json(r["before"]),
                            chess.Move.from_uci(r["best"]) if r["best"] else None, r["best_san"],
                            _score_from_json(r["after"])))
            if progress is not None:
                progress(len(raw), len(raw))
            return build_analysis(data["start_fen"], dict(game.headers), raw, data["backend"], cfg,
                                  game_moves(game)[1], from_cache=True)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("analysis cache %s unreadable (%s); re-analysing", path.name, exc)
    result = analyze_game(game, backend, cfg, progress, stop_event)
    payload = {
        "version": ANALYSIS_VERSION, "start_fen": result.start_fen, "headers": result.headers,
        "backend": result.backend_name, "warnings": result.warnings,
        "moves": [{"ply": m.ply, "move": m.move.uci(), "san": m.san, "color": int(m.color),
                   "number": m.move_number, "before": _score_to_json(m.eval_before),
                   "best": m.best_move.uci() if m.best_move else None, "best_san": m.best_san,
                   "after": _score_to_json(m.eval_after)} for m in result.moves],
    }
    try:
        from engine.model import replace_with_retry

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        replace_with_retry(tmp, path)
    except OSError:
        log.exception("could not write analysis cache")
    return result
