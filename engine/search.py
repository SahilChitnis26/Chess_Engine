"""Alpha-beta (negamax) search with a pluggable leaf evaluator.

Leaf evaluators return a value in [-1, 1] for the side to move (and optionally move
priors used for move ordering). Forced mates score +/-(mate_score - ply).
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Protocol, Sequence

import chess

from engine.scoring import cp_to_value

log = logging.getLogger(__name__)

PIECE_VALUES: dict[int, int] = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

# Small positional bonuses (centipawns), indexed from White's point of view (a1 = 0).
_CENTER_BONUS: list[int] = [
    min(f, 7 - f) + min(r, 7 - r) for r in range(8) for f in range(8)
]  # 0 at corners .. 6 in the centre


Priors = dict[chess.Move, float]


class Evaluator(Protocol):
    """Leaf evaluator interface used by :class:`Searcher`."""

    name: str
    quiescence_depth: int

    def evaluate_batch(self, boards: Sequence[chess.Board],
                       need_priors: bool = True) -> list[tuple[float, Priors | None]]:
        """Return (value for side to move in [-1, 1], move priors or None) for each board.

        ``need_priors=False`` lets an evaluator skip computing priors (leaf nodes)."""
        ...


def material_cp(board: chess.Board) -> int:
    """Material + small positional score in centipawns, from the side to move's view."""
    score = 0
    for square, piece in board.piece_map().items():
        value = PIECE_VALUES[piece.piece_type]
        if piece.piece_type in (chess.KNIGHT, chess.BISHOP):
            value += 4 * _CENTER_BONUS[square]
        elif piece.piece_type == chess.PAWN:
            rank = chess.square_rank(square)
            advance = rank - 1 if piece.color == chess.WHITE else 6 - rank
            value += 5 * advance + (10 if 2 <= chess.square_file(square) <= 5 and advance >= 2 else 0)
        score += value if piece.color == chess.WHITE else -value
    return score if board.turn == chess.WHITE else -score


class MaterialEvaluator:
    """Fallback evaluator: material count plus tiny positional terms."""

    name = "material"

    def __init__(self, quiescence_depth: int = 4) -> None:
        self.quiescence_depth = quiescence_depth

    def evaluate_batch(self, boards: Sequence[chess.Board],
                       need_priors: bool = True) -> list[tuple[float, Priors | None]]:
        return [(cp_to_value(material_cp(b)), None) for b in boards]


class SearchAborted(Exception):
    """Raised internally when the time limit or a stop request interrupts a search."""


@dataclass
class SearchResult:
    """Outcome of a search, scores from the root side to move's perspective."""

    best_move: chess.Move | None
    score: float
    depth: int
    nodes: int
    elapsed: float
    root_scores: dict[chess.Move, float] = field(default_factory=dict)
    visits: dict[chess.Move, int] = field(default_factory=dict)   # MCTS only
    algorithm: str = "alphabeta"


def _mvv_lva(board: chess.Board, move: chess.Move) -> int:
    """Capture/promotion ordering key: higher = search earlier."""
    key = 0
    if move.promotion:
        key += 10 * PIECE_VALUES[move.promotion]
    if board.is_capture(move):
        victim = board.piece_type_at(move.to_square) or chess.PAWN  # en passant
        attacker = board.piece_type_at(move.from_square) or chess.PAWN
        key += 10 * PIECE_VALUES[victim] - PIECE_VALUES[attacker] + 10000
    return key


class Searcher:
    """Iterative-deepening negamax alpha-beta search."""

    def __init__(self, evaluator: Evaluator, mate_score: float = 100.0) -> None:
        self.evaluator = evaluator
        self.mate_score = mate_score
        self.nodes = 0
        self._deadline: float | None = None
        self._stop: threading.Event | None = None

    # ----------------------------------------------------------------- helpers
    def _check_abort(self) -> None:
        if self._stop is not None and self._stop.is_set():
            raise SearchAborted
        if self._deadline is not None and time.monotonic() > self._deadline:
            raise SearchAborted

    def _order(self, board: chess.Board, moves: list[chess.Move], priors: Priors | None,
               first: chess.Move | None = None) -> list[chess.Move]:
        if priors:
            moves.sort(key=lambda m: (priors.get(m, 0.0), _mvv_lva(board, m)), reverse=True)
        else:
            moves.sort(key=lambda m: _mvv_lva(board, m), reverse=True)
        if first is not None and first in moves:
            moves.remove(first)
            moves.insert(0, first)
        return moves

    def _terminal_score(self, board: chess.Board, moves: list[chess.Move], ply: int) -> float | None:
        """Score for finished/drawn positions, or None if play continues."""
        if not moves:
            return -(self.mate_score - ply) if board.is_check() else 0.0
        if board.is_insufficient_material() or board.halfmove_clock >= 100:
            return 0.0
        if ply > 0 and board.is_repetition(2):
            return 0.0
        return None

    # ------------------------------------------------------------------ search
    def _quiesce(self, board: chess.Board, alpha: float, beta: float, qdepth: int, ply: int,
                 stand_pat: float | None = None) -> float:
        self.nodes += 1
        if self.nodes % 256 == 0:
            self._check_abort()
        in_check = board.is_check()
        if qdepth > 0 and in_check:
            # No standing pat in check: every evasion is searched; no evasions = mated.
            moves = list(board.legal_moves)
            if not moves:
                return -(self.mate_score - ply)
        else:
            if stand_pat is None:
                stand_pat = self.evaluator.evaluate_batch([board], need_priors=False)[0][0]
            if qdepth <= 0 or stand_pat >= beta:
                return stand_pat
            alpha = max(alpha, stand_pat)
            moves = [m for m in board.legal_moves if board.is_capture(m) or m.promotion == chess.QUEEN]
        for move in self._order(board, moves, None):
            board.push(move)
            try:
                if not any(board.generate_legal_moves()):
                    score = (self.mate_score - ply - 1) if board.is_check() else 0.0  # mate / stalemate
                else:
                    score = -self._quiesce(board, -beta, -alpha, qdepth - 1, ply + 1)
            finally:
                board.pop()
            if score >= beta:
                return score
            alpha = max(alpha, score)
        return alpha

    def _negamax(self, board: chess.Board, depth: int, alpha: float, beta: float, ply: int) -> float:
        self.nodes += 1
        if self.nodes % 256 == 0:
            self._check_abort()
        moves = list(board.legal_moves)
        terminal = self._terminal_score(board, moves, ply)
        if terminal is not None:
            return terminal
        if depth <= 0:
            return self._quiesce(board, alpha, beta, self.evaluator.quiescence_depth, ply)
        if depth == 1 and self.evaluator.quiescence_depth <= 0:
            return self._depth_one_batched(board, moves, ply)

        priors = self.evaluator.evaluate_batch([board])[0][1] if depth >= 2 else None
        best = -float("inf")
        for move in self._order(board, moves, priors):
            board.push(move)
            try:
                score = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1)
            finally:
                board.pop()
            if score > best:
                best = score
            alpha = max(alpha, score)
            if alpha >= beta:
                break
        return best

    def _depth_one_batched(self, board: chess.Board, moves: list[chess.Move], ply: int) -> float:
        """Evaluate every child in one batch (fast for the neural network)."""
        best = -float("inf")
        pending: list[chess.Board] = []
        for move in moves:
            board.push(move)
            child_moves = list(board.legal_moves)
            terminal = self._terminal_score(board, child_moves, ply + 1)
            if terminal is not None:
                best = max(best, -terminal)
            else:
                pending.append(board.copy(stack=False))
            board.pop()
        self.nodes += len(moves)
        if pending:
            for value, _ in self.evaluator.evaluate_batch(pending, need_priors=False):
                best = max(best, -value)
        return best

    def _root(self, board: chess.Board, depth: int, prev_best: chess.Move | None) -> tuple[chess.Move, float, dict]:
        moves = list(board.legal_moves)
        priors = self.evaluator.evaluate_batch([board])[0][1]
        alpha, beta = -float("inf"), float("inf")
        best_move, best_score = moves[0], -float("inf")
        scores: dict[chess.Move, float] = {}
        for move in self._order(board, moves, priors, first=prev_best):
            board.push(move)
            try:
                score = -self._negamax(board, depth - 1, -beta, -alpha, 1)
            finally:
                board.pop()
            scores[move] = score
            if score > best_score:
                best_move, best_score = move, score
            alpha = max(alpha, score)
        return best_move, best_score, scores

    def search(self, board: chess.Board, depth: int, time_limit: float | None = None,
               stop_event: threading.Event | None = None) -> SearchResult:
        """Search ``board`` (not modified) to ``depth`` plies with iterative deepening.

        Depth 1 always completes; deeper iterations stop early when ``time_limit``
        seconds pass or ``stop_event`` is set, returning the last completed iteration.
        """
        start = time.monotonic()
        board = board.copy()
        self.nodes = 0
        self._stop = stop_event
        moves = list(board.legal_moves)
        if not moves:
            score = -self.mate_score if board.is_check() else 0.0
            return SearchResult(None, score, 0, 1, 0.0)

        result: SearchResult | None = None
        for d in range(1, max(1, depth) + 1):
            self._deadline = None if (d == 1 or not time_limit) else start + time_limit
            try:
                move, score, scores = self._root(board, d, result.best_move if result else None)
            except SearchAborted:
                log.debug("search aborted during depth %d", d)
                break
            result = SearchResult(move, score, d, self.nodes, time.monotonic() - start, scores)
            if abs(score) > self.mate_score / 2:  # forced mate found
                break
            if stop_event is not None and stop_event.is_set():
                break
        self._deadline = None
        if result is None:  # stopped externally before depth 1 finished
            result = SearchResult(self._order(board, moves, None)[0], 0.0, 0, self.nodes, 0.0)
        result.elapsed = time.monotonic() - start
        result.nodes = self.nodes
        return result
