"""Alpha-beta search with the material evaluator, plus the Engine wrapper."""
from __future__ import annotations

import threading

import chess
import chess.engine
import pytest

from engine.player import Engine
from engine.scoring import (cp_to_value, engine_score_win_prob, search_score_to_engine_score,
                            value_to_cp, win_prob)
from engine.search import MaterialEvaluator, Searcher, material_cp


def test_material_cp_perspective():
    b = chess.Board("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")
    assert material_cp(b) > 800
    b.turn = chess.BLACK
    assert material_cp(b) < -800
    assert material_cp(chess.Board()) == 0  # symmetric start position


@pytest.mark.parametrize("fen,expected", [
    ("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "a1a8"),            # back-rank mate (White)
    ("r5k1/8/8/8/8/8/5PPP/6K1 b - - 0 1", "a8a1"),            # back-rank mate (Black)
])
def test_finds_mate_in_one(fen, expected):
    s = Searcher(MaterialEvaluator(), mate_score=100.0)
    r = s.search(chess.Board(fen), depth=2)
    assert r.best_move == chess.Move.from_uci(expected)
    assert r.score == pytest.approx(99.0)
    assert search_score_to_engine_score(r.score, 100.0) == chess.engine.Mate(1)


def test_captures_hanging_queen():
    b = chess.Board("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1")
    r = Searcher(MaterialEvaluator()).search(b, depth=1)
    assert r.best_move == chess.Move.from_uci("d1d5")


def test_avoids_losing_queen():
    # Qxb7?? would be met by ...Rxb7? no rook; position: queen can take a pawn defended by a pawn
    b = chess.Board("4k3/2p5/1p6/8/8/8/8/1Q2K3 w - - 0 1")
    r = Searcher(MaterialEvaluator(quiescence_depth=4)).search(b, depth=2)
    assert r.best_move != chess.Move.from_uci("b1b6")


def test_no_legal_moves():
    mated = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    r = Searcher(MaterialEvaluator()).search(mated, depth=2)
    assert r.best_move is None and r.score == -100.0


def test_stop_event_returns_legal_move():
    stop = threading.Event()
    stop.set()
    b = chess.Board()
    r = Searcher(MaterialEvaluator()).search(b, depth=4, stop_event=stop)
    assert r.best_move in b.legal_moves


def test_time_limit_respected():
    b = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    r = Searcher(MaterialEvaluator()).search(b, depth=8, time_limit=0.5)
    assert r.best_move in b.legal_moves
    assert r.elapsed < 3.0 and r.depth < 8


def test_search_does_not_modify_board():
    b = chess.Board()
    fen = b.fen()
    Searcher(MaterialEvaluator()).search(b, depth=2)
    assert b.fen() == fen and not b.move_stack


def test_engine_choose_move_and_evaluate(cfg):
    eng = Engine(cfg, difficulty="easy")
    b = chess.Board()
    assert eng.choose_move(b) in b.legal_moves
    assert eng.evaluate(chess.Board("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")).white().score() > 500
    mated = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert eng.choose_move(mated) is None
    assert eng.evaluate(mated).white() == chess.engine.Mate(-0)


def test_engine_rejects_bad_difficulty(cfg):
    with pytest.raises(ValueError):
        Engine(cfg, difficulty="impossible")


def test_scoring_conversions():
    assert win_prob(0) == pytest.approx(0.5)
    assert win_prob(10_000_000) == pytest.approx(1.0) and win_prob(-10_000_000) == pytest.approx(0.0)
    for cp in (-900, -150, 0, 37, 400):
        assert value_to_cp(cp_to_value(cp)) == pytest.approx(cp, abs=1)
    assert engine_score_win_prob(chess.engine.Mate(3)) == 1.0
    assert engine_score_win_prob(chess.engine.Mate(-2)) == 0.0
    assert engine_score_win_prob(chess.engine.Mate(-0)) == 0.0
    assert engine_score_win_prob(chess.engine.MateGiven) == 1.0
    assert search_score_to_engine_score(-98.0, 100.0) == chess.engine.Mate(-1)
    assert search_score_to_engine_score(-100.0, 100.0) == chess.engine.Mate(-0)


def test_quiescence_does_not_stand_pat_in_check():
    # White is in check from an undefended rook; the evasion Kxe2 wins it back. Standing pat
    # would return the (much worse) static eval instead of searching the evasion.
    b = chess.Board("4k2q/8/8/8/8/8/4r3/4K3 w - - 0 1")
    assert b.is_check()
    s = Searcher(MaterialEvaluator(quiescence_depth=4))
    static = MaterialEvaluator().evaluate_batch([b])[0][0]
    q = s._quiesce(b.copy(), -float("inf"), float("inf"), 4, 0)
    assert value_to_cp(q) > value_to_cp(static) + 300  # rook won back
    mated = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    mated.push_san("Ra8#")
    assert s._quiesce(mated, -float("inf"), float("inf"), 4, 0) == -100.0
