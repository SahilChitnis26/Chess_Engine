"""High-level Engine class: choose_move(board) and evaluate(board)."""
from __future__ import annotations

import logging
import threading
from typing import Any

import chess
import chess.engine

from engine.config import load_config
from engine.scoring import DEFAULT_K, search_score_to_engine_score
from engine.search import Evaluator, MaterialEvaluator, Searcher, SearchResult

log = logging.getLogger(__name__)


class Engine:
    """Chess engine combining an evaluator (network or material) with alpha-beta search."""

    def __init__(self, cfg: dict[str, Any] | None = None, model: str | None = None,
                 difficulty: str | None = None, depth: int | None = None,
                 time_limit: float | None = None, algorithm: str | None = None,
                 playouts: int | None = None) -> None:
        self.cfg = cfg or load_config()
        search_cfg = self.cfg["search"]
        diff = difficulty or search_cfg["default_difficulty"]
        if diff not in search_cfg["difficulties"]:
            raise ValueError(f"unknown difficulty {diff!r}; choose from {list(search_cfg['difficulties'])}")
        self.difficulty = diff
        self.depth: int = depth if depth is not None else int(search_cfg["difficulties"][diff]["depth"])
        self.time_limit: float | None = (
            time_limit if time_limit is not None else float(search_cfg["difficulties"][diff]["time_limit"])
        )
        self.k: float = float(self.cfg["analysis"].get("win_prob_k", DEFAULT_K))
        self.mate_score: float = float(search_cfg["mate_score"])
        self.uses_network = False
        self.fallback_reason: str | None = None
        self.evaluator: Evaluator = self._load_evaluator(model or self.cfg["engine"]["model"])
        self.searcher = Searcher(self.evaluator, self.mate_score)
        diff_cfg = search_cfg["difficulties"][diff]
        self.playouts: int = int(playouts if playouts is not None else diff_cfg.get("playouts", 400))
        self.algorithm = self._resolve_algorithm(algorithm or search_cfg.get("algorithm", "auto"))
        self.mcts = None
        if self.algorithm == "mcts":
            from engine.mcts import MCTSSearcher

            self.mcts = MCTSSearcher(self.evaluator, search_cfg.get("mcts", {}), self.mate_score)
        self._lock = threading.Lock()  # one search at a time per Engine

    def _resolve_algorithm(self, algorithm: str) -> str:
        algorithm = algorithm.lower()
        if algorithm == "auto":
            return "mcts" if self.uses_network else "alphabeta"
        if algorithm not in ("alphabeta", "mcts"):
            raise ValueError(f"unknown search algorithm {algorithm!r}; use auto, alphabeta or mcts")
        return algorithm

    @property
    def name(self) -> str:
        if self.algorithm == "mcts":
            return f"Engine ({self.evaluator.name}, MCTS {self.playouts})"
        return f"Engine ({self.evaluator.name}, depth {self.depth})"

    def _load_evaluator(self, model: str) -> Evaluator:
        """Network evaluator for ``model`` (auto | material | path), or the material fallback.

        Any failure to load a checkpoint falls back to material and sets ``fallback_reason``."""
        from engine.config import resolve_model_path

        material = MaterialEvaluator(quiescence_depth=int(self.cfg["search"]["material_quiescence_depth"]))
        path = resolve_model_path(self.cfg, model)
        if path is None:
            if str(model).strip().lower() == "auto":
                self.fallback_reason = "no promoted model yet"
            return material
        if not path.is_file():
            self.fallback_reason = f"model not found: {path.name}"
            log.warning("model %s not found; using material evaluation", path)
            return material
        threads = int(self.cfg["engine"].get("torch_threads", 0) or 0)
        if threads > 0:
            import torch

            if torch.get_num_threads() != threads:  # process-wide setting: only change when needed
                torch.set_num_threads(threads)
        from engine.network_eval import load_network_evaluator  # imports torch only when needed

        try:
            evaluator = load_network_evaluator(self.cfg, path)
        except Exception as exc:  # noqa: BLE001 - corrupt/truncated/mismatched checkpoints
            self.fallback_reason = f"failed to load {path.name} ({type(exc).__name__})"
            log.warning("could not load %s; using material evaluation", path, exc_info=True)
            return material
        self.uses_network = True
        return evaluator

    def search(self, board: chess.Board, depth: int | None = None, time_limit: float | None = None,
               stop_event: threading.Event | None = None, playouts: int | None = None) -> SearchResult:
        """Run a search on a copy of ``board`` (``depth`` applies to alpha-beta, ``playouts`` to MCTS)."""
        with self._lock:
            if self.mcts is not None:
                return self.mcts.search(
                    board,
                    playouts if playouts is not None else self.playouts,
                    time_limit if time_limit is not None else self.time_limit,
                    stop_event,
                )
            return self.searcher.search(
                board,
                depth if depth is not None else self.depth,
                time_limit if time_limit is not None else self.time_limit,
                stop_event,
            )

    def choose_move(self, board: chess.Board, stop_event: threading.Event | None = None) -> chess.Move | None:
        """Best move for the side to move, or None if the game is over."""
        if board.is_game_over():
            return None
        result = self.search(board, stop_event=stop_event)
        log.debug("chose %s score=%.3f depth=%d nodes=%d", result.best_move, result.score,
                  result.depth, result.nodes)
        return result.best_move

    def to_engine_score(self, score: float) -> chess.engine.Score:
        """Convert a search score to a python-chess Score (same perspective)."""
        return search_score_to_engine_score(score, self.mate_score, self.k)

    def evaluate(self, board: chess.Board, depth: int | None = None, time_limit: float | None = None,
                 stop_event: threading.Event | None = None, playouts: int | None = None) -> chess.engine.PovScore:
        """Evaluate ``board``; returns a PovScore (use ``.white()`` / ``.pov(color)``)."""
        if board.is_checkmate():
            return chess.engine.PovScore(chess.engine.Mate(-0), board.turn)
        if board.is_game_over(claim_draw=True):
            return chess.engine.PovScore(chess.engine.Cp(0), board.turn)
        result = self.search(board, depth=depth, time_limit=time_limit, stop_event=stop_event,
                             playouts=playouts)
        return chess.engine.PovScore(self.to_engine_score(result.score), board.turn)
