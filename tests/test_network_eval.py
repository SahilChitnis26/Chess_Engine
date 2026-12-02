"""Phase 4: the engine uses the neural network (NetworkEvaluator, model resolution, fallbacks)."""
from __future__ import annotations

import logging
import time
from pathlib import Path

import chess
import pytest
import torch

import engine.network_eval as ne
from engine.model import ChessNet, save_checkpoint, select_device
from engine.player import Engine
from engine.search import MaterialEvaluator

POSITIONS = [
    chess.STARTING_FEN,
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 3 3",  # black to move
    "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N w - - 0 1",                            # promotions/underpromotions
    "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
]


def _tiny(seed: int = 0) -> ChessNet:
    torch.manual_seed(seed)
    return ChessNet(channels=8, res_blocks=1, policy_channels=2, value_hidden=16).eval()


@pytest.fixture
def tiny_path(cfg) -> Path:
    path = Path(cfg["paths"]["models"]) / "tiny.pt"
    save_checkpoint(_tiny(), path)
    return path


@pytest.fixture
def net_cfg(cfg):
    cfg["device"] = "cpu"
    return cfg


def _evaluator(cfg, path) -> ne.NetworkEvaluator:
    return ne.load_network_evaluator(cfg, path)


@pytest.mark.parametrize("fen", POSITIONS)
def test_priors_cover_only_legal_moves(net_cfg, tiny_path, fen):
    board = chess.Board(fen)
    (value, priors), = _evaluator(net_cfg, tiny_path).evaluate_batch([board])
    assert -1.0 <= value <= 1.0
    assert set(priors) == set(board.legal_moves)
    assert sum(priors.values()) == pytest.approx(1.0, abs=1e-5)
    assert all(p >= 0 for p in priors.values())


def test_batch_matches_single_and_cache(net_cfg, tiny_path):
    ev = _evaluator(net_cfg, tiny_path)
    boards = [chess.Board(f) for f in POSITIONS]
    batch = ev.evaluate_batch(boards)
    fresh = _evaluator(net_cfg, tiny_path)
    for b, (v, pri) in zip(boards, batch):
        (v1, p1), = fresh.evaluate_batch([b])
        assert v1 == pytest.approx(v, abs=1e-5)
        assert all(p1[m] == pytest.approx(pri[m], abs=1e-5) for m in pri)
    assert ev.evaluate_batch(boards) == batch  # served from cache


def test_need_priors_false_then_true(net_cfg, tiny_path):
    ev = _evaluator(net_cfg, tiny_path)
    b = chess.Board()
    (v0, p0), = ev.evaluate_batch([b], need_priors=False)
    assert p0 is None
    (v1, p1), = ev.evaluate_batch([b], need_priors=True)  # cached entry without priors is recomputed
    assert p1 is not None and v1 == pytest.approx(v0, abs=1e-6)


def test_no_legal_moves_gives_empty_priors(net_cfg, tiny_path):
    mated = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    (_, priors), = _evaluator(net_cfg, tiny_path).evaluate_batch([mated])
    assert priors == {}


def test_cache_eviction(net_cfg, tiny_path):
    ev = _evaluator(net_cfg, tiny_path)
    ev.cache_size = 2
    ev.evaluate_batch([chess.Board(f) for f in POSITIONS])
    assert len(ev._cache) == 2


def test_engine_with_model_path_plays_both_colors(net_cfg, tiny_path):
    eng = Engine(net_cfg, model=str(tiny_path), difficulty="easy")
    assert eng.uses_network and eng.fallback_reason is None
    assert "tiny.pt" in eng.name
    for fen in POSITIONS[:2]:
        b = chess.Board(fen)
        assert eng.choose_move(b) in b.legal_moves
    mated = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert eng.choose_move(mated) is None


@pytest.mark.parametrize("fen,mate", [
    ("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "a1a8"),
    ("r5k1/8/8/8/8/8/5PPP/6K1 b - - 0 1", "a8a1"),
])
def test_network_engine_finds_mate_in_one(net_cfg, tiny_path, fen, mate):
    eng = Engine(net_cfg, model=str(tiny_path), depth=2, time_limit=10)
    assert eng.choose_move(chess.Board(fen)) == chess.Move.from_uci(mate)


def test_auto_without_checkpoint_falls_back(net_cfg):
    eng = Engine(net_cfg, model="auto", difficulty="easy")
    assert not eng.uses_network and isinstance(eng.evaluator, MaterialEvaluator)
    assert eng.fallback_reason == "no promoted model yet"
    assert Engine(net_cfg, model="material").fallback_reason is None


def test_auto_prefers_best_then_latest(net_cfg):
    models = Path(net_cfg["paths"]["models"])
    save_checkpoint(_tiny(1), models / "latest.pt")
    assert ne.resolve_model_path(net_cfg, "auto") is None  # unpromoted latest.pt is not used automatically
    assert not Engine(net_cfg, model="auto", difficulty="easy").uses_network
    assert ne.resolve_model_path(net_cfg, "latest") == models / "latest.pt"
    save_checkpoint(_tiny(2), models / "best.pt")
    assert ne.resolve_model_path(net_cfg, "auto") == models / "best.pt"
    assert "best.pt" in Engine(net_cfg, model="auto", difficulty="easy").name
    assert ne.resolve_model_path(net_cfg, "material") is None


def test_corrupt_or_missing_checkpoint_falls_back(net_cfg, tmp_path, caplog):
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"this is not a checkpoint")
    with caplog.at_level(logging.WARNING):
        eng = Engine(net_cfg, model=str(bad), difficulty="easy")
    assert not eng.uses_network and "bad.pt" in eng.fallback_reason
    assert any("bad.pt" in r.getMessage() for r in caplog.records)
    eng2 = Engine(net_cfg, model=str(tmp_path / "missing.pt"), difficulty="easy")
    assert not eng2.uses_network and "missing.pt" in eng2.fallback_reason
    assert eng.choose_move(chess.Board()) in chess.Board().legal_moves


def test_checkpoint_with_different_hparams(net_cfg, tiny_path):
    assert net_cfg["model"]["channels"] != 8
    ev = _evaluator(net_cfg, tiny_path)
    assert ev.net.hparams["channels"] == 8


def test_model_shared_between_engines(net_cfg, tiny_path):
    a = _evaluator(net_cfg, tiny_path)
    b = _evaluator(net_cfg, tiny_path)
    assert a.net is b.net and a._lock is b._lock and a._cache is not b._cache


def test_mps_unavailable_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert select_device("mps").type == "cpu"
    assert select_device("auto").type == "cpu"


def test_depth_two_search_is_fast_enough(net_cfg, tiny_path):
    eng = Engine(net_cfg, model=str(tiny_path), depth=2, time_limit=None, algorithm="alphabeta")
    start = time.monotonic()
    res = eng.search(chess.Board())
    assert res.depth == 2 and time.monotonic() - start < 5.0


def test_gui_vs_network_engine(net_cfg, tiny_path):
    import pygame

    from gui.app import App

    net_cfg["engine"]["model"] = str(tiny_path)
    app = App(net_cfg)
    try:
        assert "tiny.pt" in app._evaluator_hint()
        app.menu_color, app.menu_difficulty = "White", "easy"
        app.start_hve()
        t0 = time.monotonic()
        app.step([])
        assert time.monotonic() - t0 < 0.1  # model loading must not block the main thread
        deadline = time.time() + 15
        while app.engine is None and time.time() < deadline:
            app.step([])
            time.sleep(0.01)
        assert app.engine.uses_network and "tiny.pt" in app.session.black
        app.session.push(chess.Move.from_uci("e2e4"))
        deadline = time.time() + 15
        while len(app.session.board.move_stack) < 2 and time.time() < deadline:
            app.step([])
            time.sleep(0.02)
        assert len(app.session.board.move_stack) == 2
    finally:
        app._cancel_tasks()
        pygame.quit()


def test_model_cache_evicts_superseded_checkpoint(net_cfg, tiny_path):
    old = _evaluator(net_cfg, tiny_path)
    import os
    save_checkpoint(_tiny(seed=9), tiny_path)
    os.utime(tiny_path, ns=(1, 1))  # force a different mtime even on coarse filesystems
    new = _evaluator(net_cfg, tiny_path)
    resolved = str(tiny_path.resolve())
    assert sum(1 for k in ne._MODEL_CACHE if k[0] == resolved) == 1
    assert new.net is not old.net
    assert old.evaluate_batch([chess.Board()])[0][1]  # engine holding the old net still works


def test_runtime_device_failure_falls_back_to_cpu(net_cfg, tiny_path):
    ev = _evaluator(net_cfg, tiny_path)
    ev.device = torch.device("meta")  # stand-in for an accelerator that fails at inference time
    calls = {"n": 0}
    real_forward = ev.net.forward

    def flaky(x):
        calls["n"] += 1
        if x.device.type != "cpu":
            raise RuntimeError("device failure")
        return real_forward(x)
    ev.net.forward = flaky
    (value, priors), = ev.evaluate_batch([chess.Board()])
    assert ev.device.type == "cpu" and priors and -1 <= value <= 1
