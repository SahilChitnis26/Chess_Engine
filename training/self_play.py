"""Engine-vs-engine games: model-vs-model evaluation matches and promotion (§5.6)."""
from __future__ import annotations

import logging
import math
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import chess
import chess.pgn

from engine.config import get_path, project_path
from engine.player import Engine

log = logging.getLogger(__name__)


@dataclass
class MatchResult:
    """Results from A's point of view."""

    wins: int = 0
    draws: int = 0
    losses: int = 0
    games: list[chess.pgn.Game] = field(default_factory=list)
    ms_a: list[float] = field(default_factory=list)   # milliseconds per move for each side
    ms_b: list[float] = field(default_factory=list)

    @property
    def avg_ms(self) -> tuple[float, float]:
        mean = lambda xs: sum(xs) / len(xs) if xs else 0.0  # noqa: E731
        return mean(self.ms_a), mean(self.ms_b)

    @property
    def stderr(self) -> float:
        """Standard error of the score (per-game outcomes 1 / 0.5 / 0)."""
        n = self.played
        if n < 2:
            return 0.0
        xs = [1.0] * self.wins + [0.5] * self.draws + [0.0] * self.losses
        mu = sum(xs) / n
        return math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1) / n)

    @property
    def played(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def score(self) -> float:
        return (self.wins + 0.5 * self.draws) / self.played if self.played else 0.0


@dataclass
class EvaluationReport:
    a: str
    b: str
    result: MatchResult
    threshold: float
    promoted: bool
    best_path: Path | None = None

    def summary(self) -> str:
        r = self.result
        verdict = "promoted to best.pt" if self.promoted else "not promoted"
        ma, mb = r.avg_ms
        return (f"{self.a} vs {self.b}: +{r.wins} ={r.draws} -{r.losses} over {r.played} games, "
                f"score {r.score:.1%} +/- {r.stderr:.1%} (threshold {self.threshold:.0%}) -> {verdict}; "
                f"avg {ma:.0f} ms/move (A) vs {mb:.0f} ms/move (B)")


def random_opening(rng: random.Random, plies: int, avoid: set[str] | None = None,
                   attempts: int = 100) -> list[chess.Move]:
    """Random legal opening of ``plies`` moves that doesn't end the game and isn't in ``avoid`` (FENs)."""
    for _ in range(attempts):
        board = chess.Board()
        moves: list[chess.Move] = []
        for _ in range(plies):
            legal = list(board.legal_moves)
            if not legal:
                break
            move = rng.choice(legal)
            board.push(move)
            moves.append(move)
        if len(moves) == plies and not board.is_game_over() and (avoid is None or board.fen() not in avoid):
            return moves
    return moves  # give up on uniqueness after many attempts (tiny ply counts)


def play_game(white: Engine, black: Engine, opening: list[chess.Move], max_plies: int,
              stop_event: threading.Event | None = None,
              timings: dict[chess.Color, list[float]] | None = None) -> chess.pgn.Game:
    """Play one game after ``opening``; adjudicated a draw after ``max_plies`` total plies."""
    board = chess.Board()
    for move in opening:
        board.push(move)
    termination = None
    while not board.is_game_over(claim_draw=True):
        if board.ply() >= max_plies:
            termination = "adjudicated"
            break
        if stop_event is not None and stop_event.is_set():
            termination = "stopped"
            break
        engine = white if board.turn == chess.WHITE else black
        t0 = time.monotonic()
        move = engine.choose_move(board)
        if timings is not None:
            timings.setdefault(board.turn, []).append((time.monotonic() - t0) * 1000.0)
        if move is None:
            break
        board.push(move)
    outcome = board.outcome(claim_draw=True)
    result = outcome.result() if outcome is not None else "1/2-1/2"
    game = chess.pgn.Game.from_board(board)
    game.headers["Event"] = "Model evaluation"
    game.headers["White"] = white.name
    game.headers["Black"] = black.name
    game.headers["Result"] = result
    game.headers["Termination"] = termination or (outcome.termination.name.lower() if outcome else "unknown")
    return game


def play_match(a: Engine, b: Engine, games: int, opening_plies: int, max_plies: int, seed: int = 0,
               on_game: Callable[[int, chess.pgn.Game], None] | None = None,
               stop_event: threading.Event | None = None) -> MatchResult:
    """Play ``games`` games (rounded up to even): each opening once with A as White and once as Black."""
    pairs = math.ceil(games / 2)
    if pairs * 2 != games:
        log.info("rounding %d games up to %d so each opening is played with both colors", games, pairs * 2)
    rng = random.Random(seed)
    used: set[str] = set()
    result = MatchResult()
    for pair in range(pairs):
        opening = random_opening(rng, opening_plies, used)
        b0 = chess.Board()
        for m in opening:
            b0.push(m)
        used.add(b0.fen())
        for a_white in (True, False):
            if stop_event is not None and stop_event.is_set():
                return result
            white, black = (a, b) if a_white else (b, a)
            timings: dict[chess.Color, list[float]] = {}
            game = play_game(white, black, opening, max_plies, stop_event, timings)
            result.ms_a += timings.get(chess.WHITE if a_white else chess.BLACK, [])
            result.ms_b += timings.get(chess.BLACK if a_white else chess.WHITE, [])
            if game.headers.get("Termination") == "stopped":
                return result  # an interrupted game is not scored
            res = game.headers["Result"]
            if res == "1/2-1/2":
                result.draws += 1
            elif (res == "1-0") == a_white:
                result.wins += 1
            else:
                result.losses += 1
            result.games.append(game)
            if on_game is not None:
                on_game(len(result.games), game)
            log.info("game %d: %s (A as %s) %s", len(result.games), res, "White" if a_white else "Black",
                     game.headers.get("Termination", ""))
    return result


def make_match_engine(cfg: dict[str, Any], spec: str, depth: int, time_limit: float | None,
                      algorithm: str | None = None, playouts: int | None = None) -> Engine:
    """Engine for a match side: 'material' or a checkpoint path. Missing/corrupt checkpoints raise."""
    if spec.strip().lower() == "material":
        return Engine(cfg, model="material", depth=depth, time_limit=time_limit, algorithm=algorithm,
                      playouts=playouts)
    path = project_path(spec)
    if not path.is_file():
        raise FileNotFoundError(f"model not found: {path}")
    engine = Engine(cfg, model=str(path), depth=depth, time_limit=time_limit, algorithm=algorithm,
                    playouts=playouts)
    if not engine.uses_network:
        raise ValueError(f"could not load {path.name}: {engine.fallback_reason}")
    return engine


def evaluate_models(cfg: dict[str, Any], a: str, b: str, games: int | None = None, promote: bool = True,
                    seed: int = 0, depth: int | None = None, time_limit: float | None = None,
                    on_game: Callable[[int, chess.pgn.Game], None] | None = None,
                    algorithm_a: str | None = None, algorithm_b: str | None = None,
                    playouts: int | None = None, depth_b: int | None = None) -> EvaluationReport:
    """Play A vs B; promote A to best.pt if its score exceeds ``evaluation.promotion_threshold``.

    If B is models/best.pt and doesn't exist yet, the material evaluator is used as the baseline.
    Match games are not saved to data/played_games/ (they would be trained on as user games).
    """
    ev = cfg["evaluation"]
    depth = int(depth if depth is not None else ev["depth"])
    time_limit = float(time_limit if time_limit is not None else ev["time_limit"])
    games = int(games if games is not None else ev["games"])
    playouts = int(playouts if playouts is not None else ev.get("playouts", 200))
    depth_b = int(depth_b if depth_b is not None else depth)
    best = get_path(cfg, "models") / "best.pt"
    if b.strip().lower() != "material" and project_path(b).resolve() == best.resolve() and not best.is_file():
        log.info("models/best.pt does not exist yet; using the material evaluator as the baseline")
        b = "material"
    # Snapshot A now: if training rewrites the file during a long match, the model that was
    # actually evaluated is the one promoted.
    snapshot = None
    if a.strip().lower() != "material" and project_path(a).is_file():
        from engine.model import load_checkpoint

        snapshot = load_checkpoint(project_path(a))
    engine_a = make_match_engine(cfg, a, depth, time_limit, algorithm_a, playouts)
    engine_b = make_match_engine(cfg, b, depth_b, time_limit, algorithm_b, playouts)
    log.info("A: %s   B: %s", engine_a.name, engine_b.name)
    result = play_match(engine_a, engine_b, games, int(ev["random_opening_plies"]), int(ev["max_plies"]),
                        seed, on_game)
    threshold = float(ev["promotion_threshold"])
    promoted, best_path = False, None
    if promote and result.score > threshold:
        if a.strip().lower() == "material":
            log.info("A is the material evaluator; nothing to promote")
        elif project_path(a).resolve() == best.resolve():
            log.info("A is already best.pt; nothing to promote")
        else:
            from training.train import promote_to_best

            best_path = promote_to_best(cfg, project_path(a), {
                "match_score": result.score, "match_games": result.played, "opponent": Path(b).name,
                "algorithm": engine_a.algorithm, "playouts": engine_a.playouts},
                snapshot=snapshot)
            promoted = True
    return EvaluationReport(a, b, result, threshold, promoted, best_path)


def default_model_paths(cfg: dict[str, Any]) -> tuple[str, str]:
    """Default A/B for the CLI: models/latest.pt vs models/best.pt."""
    models = get_path(cfg, "models")
    return str(models / "latest.pt"), str(models / "best.pt")


__all__ = ["MatchResult", "EvaluationReport", "random_opening", "play_game", "play_match",
           "make_match_engine", "evaluate_models", "default_model_paths"]
