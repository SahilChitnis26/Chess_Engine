"""Phase 5: model-vs-model matches, evaluation and promotion, and the CLI."""
from __future__ import annotations

import random
from pathlib import Path

import chess
import pytest
import torch

import training.self_play as sp
from engine.model import ChessNet, load_checkpoint, save_checkpoint
from engine.player import Engine
from main import build_parser, main
from training.self_play import MatchResult, evaluate_models, make_match_engine, play_game, play_match, random_opening


@pytest.fixture
def mcfg(cfg):
    cfg["device"] = "cpu"
    cfg["evaluation"].update({"games": 2, "depth": 1, "time_limit": 1.0, "max_plies": 30,
                              "random_opening_plies": 4})
    return cfg


def tiny(cfg, name: str, seed: int = 0) -> Path:
    torch.manual_seed(seed)
    return save_checkpoint(ChessNet(8, 1, 2, 16), Path(cfg["paths"]["models"]) / name, {"seed": seed})


def material(cfg) -> Engine:
    return Engine(cfg, model="material", depth=1, time_limit=1.0)


def test_random_opening_legal_reproducible_and_unique():
    a = random_opening(random.Random(3), 6)
    assert a == random_opening(random.Random(3), 6)
    b = chess.Board()
    for m in a:
        assert m in b.legal_moves
        b.push(m)
    assert not b.is_game_over()
    rng = random.Random(0)
    seen: set[str] = set()
    for _ in range(10):
        op = random_opening(rng, 4, seen)
        board = chess.Board()
        for m in op:
            board.push(m)
        assert board.fen() not in seen
        seen.add(board.fen())


def test_adjudicated_draw(mcfg):
    game = play_game(material(mcfg), material(mcfg), [], max_plies=6)
    assert game.headers["Result"] == "1/2-1/2" and game.headers["Termination"] == "adjudicated"
    assert game.end().ply() == 6


def test_play_game_detects_checkmate(mcfg):
    opening = [chess.Move.from_uci(u) for u in ["f2f3", "e7e5", "g2g4"]]
    game = play_game(material(mcfg), material(mcfg), opening, max_plies=50)
    assert game.headers["Result"] == "0-1" and game.end().board().is_checkmate()  # ...Qh4#


def test_match_pairs_colors_and_counts(mcfg):
    a, b = material(mcfg), material(mcfg)
    res = play_match(a, b, games=3, opening_plies=2, max_plies=12, seed=1)
    assert res.played == 4  # rounded up to pairs
    assert res.wins + res.draws + res.losses == 4 and 0.0 <= res.score <= 1.0
    for i in range(0, 4, 2):  # same opening, colors swapped
        w = res.games[i].mainline_moves()
        bl = res.games[i + 1].mainline_moves()
        assert list(w)[:2] == list(bl)[:2]
    again = play_match(material(mcfg), material(mcfg), games=4, opening_plies=2, max_plies=12, seed=1)
    assert [g.headers["Result"] for g in again.games] == [g.headers["Result"] for g in res.games]


def test_match_score_from_a_perspective():
    r = MatchResult(wins=2, draws=1, losses=1)
    assert r.played == 4 and r.score == pytest.approx(0.625)
    assert MatchResult().score == 0.0


def test_same_file_engines_have_separate_evaluators(mcfg):
    path = tiny(mcfg, "a.pt")
    a = make_match_engine(mcfg, str(path), 1, 1.0)
    b = make_match_engine(mcfg, str(path), 1, 1.0)
    assert a.evaluator is not b.evaluator and a.searcher is not b.searcher


def test_make_match_engine_errors(mcfg, tmp_path):
    with pytest.raises(FileNotFoundError):
        make_match_engine(mcfg, str(tmp_path / "nope.pt"), 1, 1.0)
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"junk")
    with pytest.raises(ValueError):
        make_match_engine(mcfg, str(bad), 1, 1.0)
    assert not make_match_engine(mcfg, "material", 1, 1.0).uses_network


def test_missing_best_uses_material_baseline(mcfg):
    a = tiny(mcfg, "latest.pt")
    best = Path(mcfg["paths"]["models"]) / "best.pt"
    report = evaluate_models(mcfg, str(a), str(best), games=2, promote=False)
    assert report.b == "material" and report.result.played == 2 and not report.promoted
    assert not best.exists()


def _fake_match(score_wins: int, draws: int, losses: int):
    def fake(a, b, games, opening_plies, max_plies, seed=0, on_game=None, stop_event=None):
        return MatchResult(wins=score_wins, draws=draws, losses=losses)
    return fake


def test_promotes_above_threshold(mcfg, monkeypatch):
    a = tiny(mcfg, "latest.pt", seed=1)
    best = tiny(mcfg, "best.pt", seed=2)
    monkeypatch.setattr(sp, "play_match", _fake_match(3, 0, 1))  # 75%
    report = evaluate_models(mcfg, str(a), str(best))
    assert report.promoted and load_checkpoint(best)[1]["seed"] == 1
    assert load_checkpoint(best)[1]["match_score"] == pytest.approx(0.75)
    assert len(list(best.parent.glob("best_prev_*.pt"))) == 1


@pytest.mark.parametrize("wins,draws,losses,promote", [
    (11, 0, 9, True),    # exactly 55% == threshold -> not promoted (must be above)
    (3, 0, 1, False),    # --no-promote
    (1, 0, 3, True),     # 25% -> not promoted
])
def test_not_promoted(mcfg, monkeypatch, wins, draws, losses, promote):
    a = tiny(mcfg, "latest.pt", seed=1)
    best = tiny(mcfg, "best.pt", seed=2)
    monkeypatch.setattr(sp, "play_match", _fake_match(wins, draws, losses))
    report = evaluate_models(mcfg, str(a), str(best), promote=promote)
    assert not report.promoted and load_checkpoint(best)[1]["seed"] == 2
    assert not list(best.parent.glob("best_prev_*.pt"))


def test_match_games_not_saved_as_played(mcfg):
    a = tiny(mcfg, "latest.pt")
    evaluate_models(mcfg, str(a), "material", games=2, promote=False)
    played = Path(mcfg["paths"]["played_games"])
    assert not played.exists() or not list(played.glob("*.pgn"))


def test_cli_parsers():
    args = build_parser().parse_args(["evaluate", "--a", "x.pt", "--b", "y.pt", "--games", "4", "--no-promote"])
    assert args.a == "x.pt" and args.b == "y.pt" and args.games == 4 and args.no_promote
    args = build_parser().parse_args(["train", "--played", "--fresh", "--epochs", "2"])
    assert args.played and args.fresh and args.epochs == 2


def test_cli_evaluate_missing_model_returns_1(tmp_path):
    assert main(["evaluate", "--a", str(tmp_path / "missing.pt"), "--b", "material", "--games", "2"]) == 1


# ------------------------------------------------------- review regressions
def test_promotes_the_evaluated_snapshot_even_if_file_changes(mcfg, monkeypatch):
    a = tiny(mcfg, "latest.pt", seed=1)
    best = tiny(mcfg, "best.pt", seed=2)

    def match_while_training(*args, **kw):
        tiny(mcfg, "latest.pt", seed=99)  # training rewrites latest.pt mid-match
        return MatchResult(wins=4)
    monkeypatch.setattr(sp, "play_match", match_while_training)
    assert evaluate_models(mcfg, str(a), str(best)).promoted
    assert load_checkpoint(best)[1]["seed"] == 1  # the evaluated model, not the rewritten one


def test_stopped_game_not_scored(mcfg):
    import threading
    stop = threading.Event()
    stop.set()
    res = play_match(material(mcfg), material(mcfg), games=2, opening_plies=2, max_plies=20, stop_event=stop)
    assert res.played == 0


def test_cli_relative_paths_resolve_from_cwd(mcfg, tmp_path, monkeypatch):
    sub = tmp_path / "elsewhere"
    sub.mkdir()
    torch.manual_seed(0)
    save_checkpoint(ChessNet(8, 1, 2, 16), sub / "cand.pt")
    seen = {}

    def fake_eval(cfg, a, b, **kw):
        seen["a"], seen["b"] = a, b
        raise ValueError("stop here")
    monkeypatch.setattr(sp, "evaluate_models", fake_eval)
    monkeypatch.chdir(sub)
    assert main(["evaluate", "--a", "cand.pt", "--b", "material"]) == 1
    assert seen["a"] == str((sub / "cand.pt").resolve()) and seen["b"] == "material"
