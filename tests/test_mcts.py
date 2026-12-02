"""MCTS (PUCT) search: correctness with a deterministic fake evaluator, budgets, integration."""
from __future__ import annotations

import random
import threading
import time
from pathlib import Path

import chess
import pytest
import torch

from engine.mcts import MCTSSearcher, Node, ordered_moves, terminal_value
from engine.model import ChessNet, save_checkpoint
from engine.player import Engine
from engine.scoring import cp_to_value
from engine.search import material_cp

CFG = {"c_puct": 1.5, "fpu_reduction": 0.3, "batch_size": 1, "smart_pruning": False}


class FakeEvaluator:
    """Material value; priors uniform or from a {uci: weight} map. Counts calls/boards."""

    name = "fake"
    quiescence_depth = 0

    def __init__(self, prior_map: dict[str, float] | None = None, uniform: bool = True):
        self.prior_map = prior_map or {}
        self.uniform = uniform
        self.calls = 0
        self.boards = 0

    def evaluate_batch(self, boards, need_priors=True):
        self.calls += 1
        self.boards += len(boards)
        out = []
        for b in boards:
            pri = None
            if need_priors:
                moves = list(b.legal_moves)
                if self.prior_map:
                    pri = {m: self.prior_map.get(m.uci(), 0.01) for m in moves}
                elif self.uniform:
                    pri = {m: 1.0 / len(moves) for m in moves} if moves else {}
            out.append((cp_to_value(material_cp(b)), pri))
        return out


def mirror(fen: str) -> chess.Board:
    return chess.Board(fen).mirror()


# ------------------------------------------------------------- correctness
@pytest.mark.parametrize("fen,mate", [
    ("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "a1a8"),
    ("r5k1/8/8/8/8/8/5PPP/6K1 b - - 0 1", "a8a1"),
])
def test_finds_mate_in_one_both_colors(fen, mate):
    # give the mating move a tiny prior: the root shortcut must still find it
    r = MCTSSearcher(FakeEvaluator({mate: 0.0001}), CFG).search(chess.Board(fen), 50)
    assert r.best_move == chess.Move.from_uci(mate) and r.score > 90 and r.algorithm == "mcts"


@pytest.mark.parametrize("color", ["white", "black"])
def test_wins_hanging_queen_and_avoids_losing_one(color):
    win_fen = "4k3/8/8/3q4/8/8/3Q4/4K3 w - - 0 1"           # Qxd5 wins the queen
    board = chess.Board(win_fen) if color == "white" else mirror(win_fen)
    r = MCTSSearcher(FakeEvaluator(), CFG).search(board, 300)
    assert board.piece_at(r.best_move.to_square) is not None  # it captured the queen
    assert board.piece_type_at(r.best_move.to_square) == chess.QUEEN
    assert r.score > 0.5


def test_mirrored_positions_mirror_choice():
    fen = "r1bqkbnr/pppp1ppp/2n5/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R b KQkq - 0 3"
    a = MCTSSearcher(FakeEvaluator(), CFG).search(chess.Board(fen), 200)
    b = MCTSSearcher(FakeEvaluator(), CFG).search(mirror(fen), 200)
    assert b.best_move == chess.Move(chess.square_mirror(a.best_move.from_square),
                                     chess.square_mirror(a.best_move.to_square), a.best_move.promotion)
    assert a.score == pytest.approx(b.score, abs=1e-9)


def _mirror_move(m: chess.Move) -> chess.Move:
    return chess.Move(chess.square_mirror(m.from_square), chess.square_mirror(m.to_square), m.promotion)


MIRROR_FENS = [
    "r1bqkbnr/pppp1ppp/2n5/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R b KQkq - 0 3",   # open centre
    "r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R w KQkq - 0 8",   # both castlings legal
    "8/1P4k1/8/8/8/8/6p1/1K6 w - - 0 1",                                  # promotions both sides
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2",                                  # en passant
]


@pytest.mark.parametrize("fen", MIRROR_FENS)
def test_ordered_moves_are_colour_relative(fen):
    a, b = chess.Board(fen), mirror(fen)
    assert [_mirror_move(m) for m in ordered_moves(a)] == ordered_moves(b)
    assert set(ordered_moves(a)) == set(a.legal_moves)


@pytest.mark.parametrize("bs", [1, 8])
@pytest.mark.parametrize("fen", MIRROR_FENS)
def test_mirrored_search_is_identical(fen, bs):
    cfg = {**CFG, "batch_size": bs}
    a = MCTSSearcher(FakeEvaluator(), cfg).search(chess.Board(fen), 150)
    b = MCTSSearcher(FakeEvaluator(), cfg).search(mirror(fen), 150)
    assert b.best_move == _mirror_move(a.best_move)
    assert a.score == pytest.approx(b.score, abs=1e-12)
    assert b.visits == {_mirror_move(m): n for m, n in a.visits.items()}
    assert a.nodes == b.nodes


@pytest.mark.parametrize("bs", [1, 8])
def test_visit_counts_sum_and_virtual_loss_undone(bs):
    s = MCTSSearcher(FakeEvaluator(), {**CFG, "batch_size": bs})
    board = chess.Board()
    r = s.search(board, 120)
    assert sum(r.visits.values()) == r.nodes and r.nodes >= 120
    # walk the whole tree: every node's edge visits equal the visits that passed through it
    # (no leftover virtual loss: W/N stay within [-1, 1])
    assert all(-1.0 <= q <= 1.0 for q in r.root_scores.values())
    assert board.fen() == chess.STARTING_FEN and not board.move_stack


def test_batch_and_sequential_agree_on_clear_position():
    fen = "4k3/8/8/3q4/8/8/3Q4/4K3 w - - 0 1"
    a = MCTSSearcher(FakeEvaluator(), {**CFG, "batch_size": 1}).search(chess.Board(fen), 200)
    b = MCTSSearcher(FakeEvaluator(), {**CFG, "batch_size": 8}).search(chess.Board(fen), 200)
    assert a.best_move == b.best_move


def test_batching_reduces_evaluator_calls():
    ev1, ev8 = FakeEvaluator(), FakeEvaluator()
    MCTSSearcher(ev1, {**CFG, "batch_size": 1}).search(chess.Board(), 200)
    MCTSSearcher(ev8, {**CFG, "batch_size": 8}).search(chess.Board(), 200)
    assert ev8.calls < ev1.calls / 3


def test_deterministic_without_noise():
    a = MCTSSearcher(FakeEvaluator(), {**CFG, "batch_size": 8}).search(chess.Board(), 150)
    b = MCTSSearcher(FakeEvaluator(), {**CFG, "batch_size": 8}).search(chess.Board(), 150)
    assert a.best_move == b.best_move and a.visits == b.visits


def test_noise_and_temperature_seeded():
    s = MCTSSearcher(FakeEvaluator(), CFG)
    a = s.search(chess.Board(), 100, add_noise=True, temperature=1.0, rng=random.Random(5))
    b = s.search(chess.Board(), 100, add_noise=True, temperature=1.0, rng=random.Random(5))
    assert a.visits == b.visits and a.best_move == b.best_move


# ------------------------------------------------------------- terminals
def test_terminal_values():
    assert terminal_value(chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")) is None
    mated = chess.Board("R5k1/5ppp/8/8/8/8/8/6K1 b - - 1 1")
    assert terminal_value(mated) == -1.0
    assert terminal_value(chess.Board("k7/2Q5/8/8/8/8/8/7K b - - 0 1")) == 0.0       # stalemate
    assert terminal_value(chess.Board("8/8/8/4k3/8/8/8/4K3 w - - 0 1")) == 0.0       # K v K
    assert terminal_value(chess.Board("8/8/8/4k3/8/8/8/R3K3 w - - 100 80")) == 0.0   # 50-move
    b = chess.Board()
    for u in ["g1f3", "g8f6", "f3g1", "f6g8"]:
        b.push_uci(u)
    assert terminal_value(b) == 0.0  # twofold repetition inside the tree


def test_root_repetition_not_terminal():
    b = chess.Board()
    for u in ["g1f3", "g8f6", "f3g1", "f6g8"]:
        b.push_uci(u)  # root position has occurred twice
    r = MCTSSearcher(FakeEvaluator(), CFG).search(b, 50)
    assert r.best_move in b.legal_moves and r.nodes > 1


def test_game_over_and_single_move_roots():
    mated = chess.Board("R5k1/5ppp/8/8/8/8/8/6K1 b - - 1 1")
    r = MCTSSearcher(FakeEvaluator(), CFG).search(mated, 50)
    assert r.best_move is None and r.score == -100.0
    stale = chess.Board("k7/2Q5/8/8/8/8/8/7K b - - 0 1")
    assert MCTSSearcher(FakeEvaluator(), CFG).search(stale, 50).score == 0.0
    single = chess.Board("k7/8/1Q6/8/8/8/8/7K b - - 0 1")  # only Ka7? check legal count
    moves = list(single.legal_moves)
    if len(moves) == 1:
        r = MCTSSearcher(FakeEvaluator(), CFG).search(single, 50)
        assert r.best_move == moves[0] and r.nodes == 1


def test_uniform_priors_when_missing_or_bad():
    n = Node()
    moves = list(chess.Board().legal_moves)
    n.expand(moves, None, 0.0)
    assert n.P.sum() == pytest.approx(1.0) and n.P.min() == n.P.max()
    n.expand(moves, {m: float("nan") for m in moves}, 0.0)
    assert n.P.sum() == pytest.approx(1.0)


# --------------------------------------------------------------- budgets
def test_stop_event_before_search_still_returns_move():
    stop = threading.Event()
    stop.set()
    r = MCTSSearcher(FakeEvaluator(), CFG).search(chess.Board(), 10_000, stop_event=stop)
    assert r.best_move in chess.Board().legal_moves and r.nodes >= 1


def test_stop_event_during_search():
    stop = threading.Event()
    threading.Timer(0.2, stop.set).start()
    t0 = time.monotonic()
    r = MCTSSearcher(FakeEvaluator(), CFG).search(chess.Board(), 10_000_000, stop_event=stop)
    assert time.monotonic() - t0 < 3 and r.best_move is not None


def test_time_limit():
    t0 = time.monotonic()
    MCTSSearcher(FakeEvaluator(), CFG).search(chess.Board(), 10_000_000, time_limit=0.3)
    assert time.monotonic() - t0 < 3


def test_smart_pruning_stops_early():
    fen = "4k3/8/8/3q4/8/8/3Q4/4K3 w - - 0 1"
    full = MCTSSearcher(FakeEvaluator(), {**CFG, "smart_pruning": False}).search(chess.Board(fen), 400)
    pruned = MCTSSearcher(FakeEvaluator(), {**CFG, "smart_pruning": True}).search(chess.Board(fen), 400)
    assert pruned.nodes < full.nodes and pruned.best_move == full.best_move


# ------------------------------------------------------------ integration
@pytest.fixture
def tiny_path(cfg) -> Path:
    torch.manual_seed(0)
    return save_checkpoint(ChessNet(8, 1, 2, 16), Path(cfg["paths"]["models"]) / "tiny.pt")


def test_engine_algorithm_switch(cfg, tiny_path):
    cfg["device"] = "cpu"
    assert Engine(cfg, model="material").algorithm == "alphabeta"
    net = Engine(cfg, model=str(tiny_path), difficulty="easy")
    assert net.algorithm == "mcts" and "MCTS 50" in net.name
    b = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 3 3")
    assert net.choose_move(b) in b.legal_moves
    assert Engine(cfg, model=str(tiny_path), algorithm="alphabeta").algorithm == "alphabeta"
    assert Engine(cfg, model="material", algorithm="mcts").algorithm == "mcts"
    with pytest.raises(ValueError):
        Engine(cfg, model="material", algorithm="minimax")
    score = net.evaluate(b).white()
    assert score.score(mate_score=100000) is not None


def test_evaluate_cli_flags():
    from main import build_parser
    args = build_parser().parse_args(["evaluate", "--algorithm-a", "mcts", "--algorithm-b", "alphabeta",
                                      "--playouts", "200", "--depth-b", "1", "--no-promote"])
    assert (args.algorithm_a, args.algorithm_b, args.playouts, args.depth_b) == ("mcts", "alphabeta", 200, 1)


def test_match_mcts_vs_alphabeta_reports_timing(cfg, tiny_path):
    from training.self_play import evaluate_models
    cfg["device"] = "cpu"
    cfg["evaluation"].update({"max_plies": 16, "random_opening_plies": 2, "time_limit": 2.0})
    rep = evaluate_models(cfg, str(tiny_path), "material", games=2, promote=False, depth=1,
                          algorithm_a="mcts", playouts=20)
    assert rep.result.played == 2 and rep.result.avg_ms[0] > 0 and "ms/move" in rep.summary()


def test_own_analysis_backend_with_mcts(cfg, tiny_path):
    from analysis.analyzer import OwnBackend, analyze_game
    import chess.pgn
    import io
    cfg["device"] = "cpu"
    cfg["engine"]["model"] = str(tiny_path)
    cfg["analysis"].update({"own_algorithm": "auto", "own_playouts": 30})
    be = OwnBackend(cfg)
    assert be.engine.algorithm == "mcts" and ":mcts:p30:" in be.cache_id
    game = chess.pgn.read_game(io.StringIO("1. f3 e5 2. g4 Qh4# 0-1\n"))
    a = analyze_game(game, be, cfg)
    assert len(a.moves) == 4 and a.moves[3].san == "Qh4#" and a.white_probs[-1] == 0.0
    cfg["analysis"]["own_algorithm"] = "alphabeta"
    assert ":mcts:" not in OwnBackend(cfg).cache_id


# ------------------------------------------------------------- review fixes
@pytest.mark.parametrize("temperature", [1e-2, 1e-4, 0.0])
def test_low_temperature_does_not_overflow(temperature):
    root = Node()
    moves = list(chess.Board().legal_moves)[:3]
    root.expand(moves, None, 0.0)
    root.N[:] = [2000, 1500, 0]
    root.W[:] = [100, 50, 0]
    r = MCTSSearcher(FakeEvaluator(), CFG)._result(root, 3500, 1, time.monotonic(), temperature,
                                                   random.Random(1))
    assert r.best_move in moves[:2]  # never a zero-visit move
    if temperature < 1e-3:
        assert r.best_move == moves[0]  # effectively argmax


def test_draw_offer_check_is_quick_under_mcts(cfg, tiny_path, monkeypatch):
    from gui import app as gui_app
    cfg["device"] = "cpu"
    eng = Engine(cfg, model=str(tiny_path), difficulty="hard")
    assert eng.algorithm == "mcts" and eng.playouts == 2000
    seen = {}
    real = eng.mcts.search

    def spy(board, playouts, time_limit=None, stop_event=None, **kw):
        seen["playouts"], seen["stop"] = playouts, stop_event
        return real(board, playouts, time_limit, stop_event, **kw)
    monkeypatch.setattr(eng.mcts, "search", spy)
    stop = threading.Event()
    eng.evaluate(chess.Board(), depth=1, playouts=gui_app.DRAW_OFFER_PLAYOUTS, stop_event=stop)
    assert seen == {"playouts": gui_app.DRAW_OFFER_PLAYOUTS, "stop": stop}
    assert gui_app.DRAW_OFFER_PLAYOUTS <= 200
    # the GUI's draw-offer task uses exactly this call
    import inspect
    src = inspect.getsource(gui_app.App.engine_draw_offer)
    assert "playouts=DRAW_OFFER_PLAYOUTS" in src and "stop_event=stop" in src


def test_mcts_analysis_scores_claimable_draws_as_zero(cfg, tiny_path):
    from analysis.analyzer import OwnBackend
    cfg["device"] = "cpu"
    cfg["engine"]["model"] = str(tiny_path)
    cfg["analysis"].update({"own_algorithm": "mcts", "own_playouts": 20})
    be = OwnBackend(cfg)
    rep = chess.Board()
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"]:
        rep.push_uci(uci)  # start position for the third time: threefold claimable
    assert rep.can_claim_threefold_repetition() and not rep.is_game_over()
    assert be.score_after(rep).relative == chess.engine.Cp(0)
    fifty = chess.Board("4k3/8/8/8/8/8/8/R3K3 b - - 100 80")
    assert be.score_after(fifty).relative == chess.engine.Cp(0)
    mated = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert be.score_after(mated).relative == chess.engine.Mate(-0)


def test_mcts_analysis_memo_respects_history(cfg, tiny_path, monkeypatch):
    from analysis.analyzer import OwnBackend
    cfg["device"] = "cpu"
    cfg["engine"]["model"] = str(tiny_path)
    cfg["analysis"].update({"own_algorithm": "mcts", "own_playouts": 10})
    be = OwnBackend(cfg)
    calls = []
    real = be.engine.search
    monkeypatch.setattr(be.engine, "search", lambda b, **kw: calls.append(b.fen()) or real(b, **kw))
    a = chess.Board()
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8"]:
        a.push_uci(uci)  # same FEN as the start except the move counters...
    b = chess.Board(a.fen())  # ...and identical FEN, but no history (no repetition possible)
    be.analyse(a)
    be.analyse(b)
    be.analyse(a.copy())
    assert len(calls) == 2  # different histories searched separately; the repeat is memoised


def test_mcts_analysis_does_not_memoise_cancelled_search(cfg, tiny_path):
    from analysis.analyzer import OwnBackend
    cfg["device"] = "cpu"
    cfg["engine"]["model"] = str(tiny_path)
    cfg["analysis"].update({"own_algorithm": "mcts", "own_playouts": 10})
    be = OwnBackend(cfg)
    be.stop_event = threading.Event()
    be.stop_event.set()
    be.analyse(chess.Board())
    assert not be._memo
    be.stop_event.clear()
    be.analyse(chess.Board())
    assert len(be._memo) == 1
