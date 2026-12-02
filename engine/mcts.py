"""AlphaZero/Leela-style Monte Carlo Tree Search (PUCT) over a policy + value evaluator.

The policy head decides which moves get explored; the value head scores the positions reached;
many evaluations are averaged instead of trusting one noisy number in a minimax line.

Conventions:
- ``W[i]`` / ``Q[i] = W[i] / N[i]`` of an edge are from the view of the player who *chooses*
  that edge (the side to move at the node), so a node simply maximises Q + U over its edges.
- Values from the evaluator are for the side to move at the evaluated position, in [-1, 1].
- Batch size 1 is exact sequential MCTS; larger batches gather leaves with virtual loss and
  evaluate them in one forward pass.
"""
from __future__ import annotations

import logging
import math
import random
import threading
import time
from typing import Any, Sequence

import chess
import numpy as np

from engine.search import Evaluator, Priors, SearchResult

log = logging.getLogger(__name__)

MIN_TEMPERATURE = 1e-3


class Node:
    """A position in the tree. Edge statistics live in the parent's arrays."""

    __slots__ = ("moves", "P", "N", "W", "children", "terminal", "value", "expanded")

    def __init__(self) -> None:
        self.moves: list[chess.Move] = []
        self.P = np.zeros(0)
        self.N = np.zeros(0)
        self.W = np.zeros(0)
        self.children: list[Node | None] = []
        self.terminal: float | None = None   # exact value for the side to move if the game is over
        self.value = 0.0                      # evaluator value at expansion (side to move)
        self.expanded = False

    def expand(self, moves: list[chess.Move], priors: Priors | None, value: float) -> None:
        self.moves = moves
        n = len(moves)
        p = np.array([priors.get(m, 0.0) for m in moves], dtype=np.float64) if priors else np.zeros(n)
        total = p.sum()
        if n and (not np.isfinite(total) or total <= 0):
            p = np.full(n, 1.0 / n)
        elif n:
            p = p / total
        self.P = p
        self.N = np.zeros(n)
        self.W = np.zeros(n)
        self.children = [None] * n
        self.value = float(value)
        self.expanded = True

    def mean_value(self) -> float:
        """Average value from this node's side to move (falls back to the evaluator's value)."""
        total = self.N.sum()
        return float(self.W.sum() / total) if total > 0 else self.value


def ordered_moves(board: chess.Board) -> list[chess.Move]:
    """Legal moves in a fixed order relative to the side to move.

    Equal PUCT scores are broken by move index, so ordering by side-relative squares makes the
    search of a position and of its colour-mirror identical (python-chess's own order is not).
    """
    flip = board.turn == chess.BLACK
    def key(m: chess.Move) -> tuple[int, int, int]:
        f, t = m.from_square, m.to_square
        if flip:
            f, t = chess.square_mirror(f), chess.square_mirror(t)
        return f, t, m.promotion or 0
    return sorted(board.legal_moves, key=key)


def terminal_value(board: chess.Board) -> float | None:
    """Exact value for the side to move at a non-root node, or None if play continues.

    Twofold repetition inside the tree counts as a draw (as in the alpha-beta search and Leela).
    """
    if board.is_checkmate():
        return -1.0
    if board.is_stalemate() or board.is_insufficient_material() or board.halfmove_clock >= 100:
        return 0.0
    if board.is_repetition(2):
        return 0.0
    return None


class MCTSSearcher:
    """PUCT search. ``cfg_mcts`` holds c_puct, fpu_reduction, batch_size, smart_pruning,
    dirichlet_alpha and dirichlet_epsilon (see config.yaml ``search.mcts``)."""

    def __init__(self, evaluator: Evaluator, cfg_mcts: dict[str, Any], mate_score: float = 100.0) -> None:
        self.evaluator = evaluator
        self.c_puct = float(cfg_mcts.get("c_puct", 1.5))
        self.fpu_reduction = float(cfg_mcts.get("fpu_reduction", 0.3))
        self.batch_size = max(1, int(cfg_mcts.get("batch_size", 8)))
        self.smart_pruning = bool(cfg_mcts.get("smart_pruning", True))
        self.dirichlet_alpha = float(cfg_mcts.get("dirichlet_alpha", 0.3))
        self.dirichlet_epsilon = float(cfg_mcts.get("dirichlet_epsilon", 0.25))
        self.mate_score = mate_score
        self.nodes = 0

    # ---------------------------------------------------------------- helpers
    def _select(self, node: Node, fpu_reduction: float) -> int:
        N, W, P = node.N, node.W, node.P
        total = N.sum()
        visited = N > 0
        fpu = node.mean_value() - fpu_reduction * math.sqrt(float(P[visited].sum()))
        q = np.where(visited, W / np.maximum(N, 1), fpu)
        u = self.c_puct * P * math.sqrt(max(1.0, total)) / (1.0 + N)
        return int(np.argmax(q + u))

    @staticmethod
    def _backup(path: list[tuple[Node, int]], leaf_value: float) -> None:
        """``leaf_value`` is for the side to move at the leaf; the last edge was chosen by the opponent."""
        val = -leaf_value
        for node, i in reversed(path):
            node.N[i] += 1
            node.W[i] += val
            val = -val

    @staticmethod
    def _virtual_loss(path: list[tuple[Node, int]], sign: int) -> None:
        for node, i in path:
            node.N[i] += sign
            node.W[i] -= sign

    def _expand_root(self, board: chess.Board, add_noise: bool, rng: random.Random) -> Node:
        root = Node()
        (value, priors), = self.evaluator.evaluate_batch([board], need_priors=True)
        root.expand(ordered_moves(board), priors, value)
        if add_noise and len(root.moves) > 1:
            nrng = np.random.default_rng(rng.getrandbits(32))
            noise = nrng.dirichlet([self.dirichlet_alpha] * len(root.moves))
            root.P = (1 - self.dirichlet_epsilon) * root.P + self.dirichlet_epsilon * noise
        return root

    def _gather_and_evaluate(self, root: Node, board: chess.Board, fpu_root: float) -> tuple[int, int]:
        """Run up to batch_size playouts. Returns (playouts completed, deepest path length)."""
        pending: list[tuple[list[tuple[Node, int]], Node, chess.Board]] = []
        done = 0
        deepest = 0
        for _ in range(self.batch_size):
            node, path, pushed = root, [], 0
            collision = False
            leaf_value: float | None = None
            while True:
                i = self._select(node, fpu_root if node is root else self.fpu_reduction)
                path.append((node, i))
                board.push(node.moves[i])
                pushed += 1
                child = node.children[i]
                if child is None:
                    child = Node()
                    node.children[i] = child
                    t = terminal_value(board)
                    if t is not None:
                        child.terminal = t
                        leaf_value = t
                    else:
                        pending.append((path, child, board.copy(stack=False)))
                        self._virtual_loss(path, +1)
                    break
                if child.terminal is not None:
                    leaf_value = child.terminal
                    break
                if not child.expanded:  # already waiting in this batch
                    collision = True
                    break
                node = child
            for _ in range(pushed):
                board.pop()
            deepest = max(deepest, len(path))
            if collision:
                break  # evaluate what we have; this leaf will be reached again next batch
            if leaf_value is not None:
                self._backup(path, leaf_value)
                done += 1
        if pending:
            results = self.evaluator.evaluate_batch([b for _, _, b in pending], need_priors=True)
            for (path, child, b), (value, priors) in zip(pending, results):
                child.expand(ordered_moves(b), priors, value)
                self._virtual_loss(path, -1)
                self._backup(path, value)
                done += 1
        self.nodes += done
        return done, deepest

    # ----------------------------------------------------------------- search
    def search(self, board: chess.Board, playouts: int, time_limit: float | None = None,
               stop_event: threading.Event | None = None, add_noise: bool = False,
               temperature: float = 0.0, rng: random.Random | None = None) -> SearchResult:
        """Search ``board`` (not modified). At least one batch of playouts always runs."""
        start = time.monotonic()
        rng = rng or random.Random(0)
        self.nodes = 0
        board = board.copy()  # keeps the move stack so repetition checks see the game history
        moves = ordered_moves(board)
        if not moves:
            score = -self.mate_score if board.is_check() else 0.0
            return SearchResult(None, score, 0, 0, 0.0, algorithm="mcts")
        for m in moves:  # mate in one: a low-prior mating move might never be visited
            board.push(m)
            mate = board.is_checkmate()
            board.pop()
            if mate:
                return SearchResult(m, self.mate_score - 1, 1, 1, time.monotonic() - start,
                                    {m: self.mate_score - 1}, {m: 1}, "mcts")
        root = self._expand_root(board, add_noise, rng)
        if len(moves) == 1:
            return SearchResult(moves[0], root.value, 1, 1, time.monotonic() - start,
                                {moves[0]: root.value}, {moves[0]: 1}, "mcts")
        fpu_root = 0.0 if add_noise else self.fpu_reduction
        playouts = max(1, int(playouts))
        done, deepest, first = 0, 0, True
        while done < playouts:
            if not first:
                if stop_event is not None and stop_event.is_set():
                    break
                if time_limit and time.monotonic() - start > time_limit:
                    break
                if self.smart_pruning and not add_noise and len(root.N) > 1:
                    top2 = np.partition(root.N, -2)[-2:]
                    if top2[1] - top2[0] > playouts - done:
                        break  # the runner-up can no longer catch the leader
            first = False
            n, d = self._gather_and_evaluate(root, board, fpu_root)
            done += n
            deepest = max(deepest, d)
        return self._result(root, done, deepest, start, temperature, rng)

    def _result(self, root: Node, done: int, deepest: int, start: float, temperature: float,
                rng: random.Random) -> SearchResult:
        N, W, P = root.N, root.W, root.P
        if N.sum() == 0:
            best = int(np.argmax(P))
        elif temperature >= MIN_TEMPERATURE:
            # normalise first: N ** (1/T) overflows to inf for small T and large visit counts
            weights = (N / N.max()) ** (1.0 / temperature)
            best = rng.choices(range(len(N)), weights=list(weights))[0]
        else:  # T = 0, or so small that sampling is the same as taking the most-visited move
            q = np.where(N > 0, W / np.maximum(N, 1), -np.inf)
            best = max(range(len(N)), key=lambda i: (N[i], q[i], P[i]))
        q_best = float(W[best] / N[best]) if N[best] > 0 else root.value
        visits = {m: int(n) for m, n in zip(root.moves, N) if n > 0}
        root_scores = {m: float(w / n) for m, w, n in zip(root.moves, W, N) if n > 0}
        return SearchResult(root.moves[best], q_best, deepest, done, time.monotonic() - start,
                            root_scores, visits, "mcts")


def policy_only_move(evaluator: Evaluator, board: chess.Board) -> chess.Move | None:
    """The single highest-prior legal move (1-playout baseline)."""
    moves = ordered_moves(board)
    if not moves:
        return None
    (_, priors), = evaluator.evaluate_batch([board], need_priors=True)
    if not priors:
        return moves[0]
    return max(moves, key=lambda m: priors.get(m, 0.0))


__all__: Sequence[str] = ["MCTSSearcher", "Node", "ordered_moves", "terminal_value", "policy_only_move"]
