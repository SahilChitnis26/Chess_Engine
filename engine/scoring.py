"""Conversions between centipawns, win probability, network values and search scores.

Conventions used throughout the project:
- ``value`` is the expected game outcome for the side to move, in [-1, 1].
- ``W`` (win probability) is (value + 1) / 2, in [0, 1].
- centipawns relate to W by the logistic W(cp) = 1 / (1 + exp(-k * cp)).
- search scores are values in [-1, 1], or +/-(mate_score - ply) for forced mates.
"""
from __future__ import annotations

import math

import chess.engine

DEFAULT_K: float = 0.00368
MAX_CP: int = 5000


def win_prob(cp: float, k: float = DEFAULT_K) -> float:
    """Logistic win probability for a centipawn score (mover's perspective)."""
    x = -k * cp
    if x > 700:  # avoid overflow in exp
        return 0.0
    return 1.0 / (1.0 + math.exp(x))


def cp_to_value(cp: float, k: float = DEFAULT_K) -> float:
    """Centipawns -> value in [-1, 1]."""
    return 2.0 * win_prob(cp, k) - 1.0


def value_to_cp(value: float, k: float = DEFAULT_K) -> int:
    """Value in [-1, 1] -> centipawns (clipped to +/-MAX_CP)."""
    w = min(max((value + 1.0) / 2.0, 1e-9), 1.0 - 1e-9)
    cp = math.log(w / (1.0 - w)) / k
    return int(round(max(-MAX_CP, min(MAX_CP, cp))))


def is_mate_score(score: float, mate_score: float) -> bool:
    """True if a search score encodes a forced mate."""
    return abs(score) > mate_score / 2.0


def search_score_to_engine_score(score: float, mate_score: float, k: float = DEFAULT_K) -> chess.engine.Score:
    """Convert a search score (side to move) to a python-chess Score (Cp or Mate)."""
    if is_mate_score(score, mate_score):
        plies = int(round(mate_score - abs(score)))
        if score > 0:
            return chess.engine.Mate((plies + 1) // 2)
        return chess.engine.Mate(-(plies // 2))
    return chess.engine.Cp(value_to_cp(score, k))


def engine_score_win_prob(score: chess.engine.Score, k: float = DEFAULT_K) -> float:
    """Win probability for a python-chess Score from its own perspective; mates are 1 or 0."""
    mate = score.mate()
    if mate is not None:
        # Mate(-0) = this side is checkmated; MateGiven (also mate()==0) = this side delivered mate.
        if mate == 0:
            return 1.0 if score > chess.engine.Cp(0) else 0.0
        return 1.0 if mate > 0 else 0.0
    cp = score.score()
    assert cp is not None
    return win_prob(cp, k)


def score_label(score: chess.engine.Score) -> str:
    """Short human label: '+1.3', '-0.4', '#+3' (mating), '#-2' (getting mated), '#' (mate on board)."""
    mate = score.mate()
    if mate is not None:
        if mate == 0:
            return "#"
        return f"#{'+' if mate > 0 else '-'}{abs(mate)}"
    cp = score.score() or 0
    return f"{cp / 100:+.1f}"
