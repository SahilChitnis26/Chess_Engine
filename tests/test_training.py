"""PGN parsing, caching, the shard dataset, and the training loop."""
from __future__ import annotations

import io
import math
import random
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import pytest
import torch

import training.dataset as ds
from engine.encoding import encode_board, move_to_index
from engine.model import load_checkpoint
from main import build_parser
from training.dataset import (PackedArrays, ParseOptions, ParseStats, ShardDataset, build_cache, cache_key,
                              game_positions, iter_games, pack_planes, positions_from_games,
                              sample_positions, unpack_planes)
from training.train import TrainConfig, compute_loss, fit, train_from_datasets

SCHOLAR = """[Event "t"]
[White "A"]
[Black "B"]
[WhiteElo "2000"]
[BlackElo "1900"]
[Result "1-0"]

1. e4 e5 2. Bc4 Nc6 3. Qh5 Nf6 4. Qxf7# 1-0

"""
DRAW = """[Event "t"]
[Result "1/2-1/2"]

1. Nf3 Nf6 2. Ng1 Ng8 1/2-1/2

"""
UNFINISHED = """[Event "t"]
[Result "*"]

1. e4 e5 *

"""
LOW_ELO = """[Event "t"]
[WhiteElo "800"]
[BlackElo "2100"]
[Result "0-1"]

1. f3 e5 2. g4 Qh4# 0-1

"""
ILLEGAL = """[Event "t"]
[Result "1-0"]

1. e4 e5 2. Ke3 Nc6 1-0

"""
NO_MOVES = """[Event "t"]
[Result "1-0"]

1-0

"""
ATOMIC = """[Event "t"]
[Variant "Atomic"]
[Result "1-0"]

1. e4 e5 1-0

"""
FEN_START = """[Event "t"]
[SetUp "1"]
[FEN "8/P6k/8/8/8/8/8/K7 w - - 0 1"]
[Result "1-0"]

1. a8=Q Kg6 1-0

"""


def write(tmp_path: Path, name: str, *games: str) -> Path:
    p = tmp_path / name
    p.write_text("".join(games), encoding="utf-8")
    return p


def random_games_pgn(path: Path, n: int, seed: int = 0, max_plies: int = 60) -> Path:
    rng = random.Random(seed)
    with path.open("w", encoding="utf-8") as fh:
        for g in range(n):
            board = chess.Board()
            while not board.is_game_over() and board.ply() < max_plies:
                board.push(rng.choice(list(board.legal_moves)))
            game = chess.pgn.Game.from_board(board)
            game.headers["Result"] = ["1-0", "0-1", "1/2-1/2"][g % 3]
            print(game, file=fh, end="\n\n")
    return path


def tiny_cfg(cfg: dict) -> dict:
    cfg["model"].update({"channels": 8, "res_blocks": 1, "policy_channels": 2, "value_hidden": 16})
    cfg["training"].update({"batch_size": 32, "epochs": 1, "shard_size": 50, "learning_rate": 0.01,
                            "log_every_batches": 0})
    cfg["device"] = "cpu"
    return cfg


# ------------------------------------------------------------------ packing
@pytest.mark.parametrize("fen", [
    chess.STARTING_FEN,
    "rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b Kq d3 0 3",   # black to move, ep, partial rights
    "r3k2r/8/8/8/8/8/8/R3K2R w Qk - 37 50",
    "4k3/8/8/8/8/8/8/4K2R w K - 150 120",                            # halfmove capped at 100
])
def test_pack_unpack_round_trip(fen):
    planes = encode_board(chess.Board(fen))
    bits, hm = pack_planes(planes)
    assert bits.shape == (1, ds.PACKED_BYTES) and bits.dtype == np.uint8
    assert np.array_equal(unpack_planes(bits, hm)[0], planes)


# ----------------------------------------------------------------- parsing
def test_value_perspective_and_policy():
    game = chess.pgn.read_game(io.StringIO(SCHOLAR))
    rows = list(game_positions(game))
    assert len(rows) == 7
    board = game.board()
    for (planes, idx, value), move in zip(rows, game.mainline_moves()):
        assert value == (1 if board.turn == chess.WHITE else -1)
        assert idx == move_to_index(move, board.turn)
        assert np.array_equal(planes, encode_board(board))
        board.push(move)
    draw = chess.pgn.read_game(io.StringIO(DRAW))
    assert {v for _, _, v in game_positions(draw)} == {0}


def test_filters(tmp_path):
    path = write(tmp_path, "mix.pgn", SCHOLAR, UNFINISHED, LOW_ELO, ILLEGAL, NO_MOVES, ATOMIC, FEN_START, DRAW)
    stats = ParseStats()
    games = list(iter_games(path, ParseOptions(min_elo=1500), stats))
    assert [g.headers["Result"] for g in games] == ["1-0", "1-0", "1/2-1/2"]  # scholar, fen-start, draw
    assert stats.accepted == 3 and stats.skipped_errors == 1 and stats.skipped_empty == 1
    assert stats.skipped_headers == 3  # unfinished, low elo, atomic
    # missing Elo is kept even with a filter; without the filter the low-Elo game is kept
    assert len(list(iter_games(path, ParseOptions()))) == 4
    assert len(list(iter_games(path, ParseOptions(max_games=1)))) == 1


def test_skip_plies_and_fen_start():
    game = chess.pgn.read_game(io.StringIO(SCHOLAR))
    assert len(list(game_positions(game, skip_plies=4))) == 3
    fen_game = chess.pgn.read_game(io.StringIO(FEN_START))
    rows = list(game_positions(fen_game))
    assert len(rows) == 2 and rows[0][2] == 1 and rows[1][2] == -1


def test_empty_and_unsupported_files(tmp_path):
    assert list(iter_games(write(tmp_path, "empty.pgn", ""), ParseOptions())) == []
    assert list(iter_games(write(tmp_path, "x.pgn.zst", SCHOLAR), ParseOptions())) == []
    assert len(positions_from_games([], ParseOptions())) == 0


# ------------------------------------------------------------------- cache
def test_cache_reuse_and_invalidation(tmp_path, monkeypatch):
    pgn = write(tmp_path, "g.pgn", SCHOLAR, DRAW)
    root = tmp_path / "cache"
    shards = build_cache(pgn, ParseOptions(), root, shard_size=5)
    assert len(shards) == 3  # 11 positions / 5
    assert sum(ds.shard_length(s) for s in shards) == 11
    key = cache_key(pgn, ParseOptions())
    assert cache_key(pgn, ParseOptions(skip_plies=2)) != key

    def boom(*a, **k):
        raise AssertionError("should not re-parse")
    monkeypatch.setattr(ds, "iter_games", boom)
    assert build_cache(pgn, ParseOptions(), root, shard_size=5) == shards
    monkeypatch.undo()

    with pgn.open("a", encoding="utf-8") as fh:
        fh.write(SCHOLAR)
    assert cache_key(pgn, ParseOptions()) != key
    new = build_cache(pgn, ParseOptions(), root, shard_size=5)
    assert sum(ds.shard_length(s) for s in new) == 18

    # a directory without a manifest is incomplete and gets rebuilt
    (new[0].parent / "manifest.json").unlink()
    again = build_cache(pgn, ParseOptions(), root, shard_size=5)
    assert sum(ds.shard_length(s) for s in again) == 18


def test_sample_positions(tmp_path):
    pgn = random_games_pgn(tmp_path / "r.pgn", 6, seed=1)
    shards = build_cache(pgn, ParseOptions(), tmp_path / "c", shard_size=40)
    total = sum(ds.shard_length(s) for s in shards)
    sample = sample_positions(shards, 25, seed=0)
    assert len(sample) == 25
    assert len(sample_positions(shards, total + 100)) == total
    assert len(sample_positions([], 10)) == 0


# ----------------------------------------------------------------- dataset
def _collect(dsobj, num_workers=0):
    loader = torch.utils.data.DataLoader(dsobj, batch_size=None, num_workers=num_workers)
    xs, pols, vals = [], [], []
    for x, p, v in loader:
        assert x.dtype == torch.float32 and x.shape[1:] == (19, 8, 8)
        assert p.dtype == torch.int64 and v.dtype == torch.float32
        xs.append(x)
        pols.append(p)
        vals.append(v)
    return torch.cat(xs), torch.cat(pols), torch.cat(vals)


def test_shard_dataset_covers_each_position_once(tmp_path):
    pgn = random_games_pgn(tmp_path / "r.pgn", 4, seed=2, max_plies=20)
    shards = build_cache(pgn, ParseOptions(), tmp_path / "c", shard_size=7)
    assert len(shards) > 3
    d = ShardDataset(shards, batch_size=4, seed=0)
    n = d.num_positions
    x0, p0, _ = _collect(d)
    assert x0.shape[0] == n
    d.set_epoch(1)
    x1, p1, _ = _collect(d)
    assert x1.shape[0] == n and not torch.equal(p0, p1)  # different order
    assert sorted(p0.tolist()) == sorted(p1.tolist())  # same multiset
    x2, p2, _ = _collect(d, num_workers=2)
    assert x2.shape[0] == n and sorted(p2.tolist()) == sorted(p0.tolist())


def test_dataset_accepts_in_memory_chunks():
    game = chess.pgn.read_game(io.StringIO(SCHOLAR))
    arr = positions_from_games([game], ParseOptions())
    d = ShardDataset([arr, PackedArrays.concat([arr, arr])], batch_size=5)
    assert d.num_positions == 21
    assert _collect(d)[0].shape[0] == 21


# ---------------------------------------------------------------- training
def test_one_training_step_finite_and_updates(cfg, tmp_path):
    from engine.model import build_model
    cfg = tiny_cfg(cfg)
    model = build_model(cfg)
    game = chess.pgn.read_game(io.StringIO(SCHOLAR))
    x, p, v = next(iter(ShardDataset([positions_from_games([game], ParseOptions())], batch_size=8)))
    before = [t.detach().clone() for t in model.parameters()]
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss, pl, vl = compute_loss(model, x, p, v)
    assert math.isfinite(loss.item()) and math.isfinite(pl) and math.isfinite(vl)
    loss.backward()
    opt.step()
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_loss_decreases_on_small_sample(cfg, tmp_path):
    from engine.model import build_model
    cfg = tiny_cfg(cfg)
    torch.manual_seed(0)
    pgn = random_games_pgn(tmp_path / "r.pgn", 3, seed=3, max_plies=40)
    shards = build_cache(pgn, ParseOptions(), tmp_path / "c", shard_size=1000)
    tc = TrainConfig.from_config(cfg)
    tc.epochs = 15
    history = fit(build_model(cfg), ShardDataset(shards, 32, seed=0), tc, torch.device("cpu"))
    assert all(math.isfinite(h["loss"]) for h in history)
    assert history[-1]["loss"] < 0.8 * history[0]["loss"]


def test_fit_rejects_empty_dataset(cfg):
    from engine.model import build_model
    cfg = tiny_cfg(cfg)
    with pytest.raises(ValueError):
        fit(build_model(cfg), ShardDataset([], 8), TrainConfig.from_config(cfg), torch.device("cpu"))


def test_train_from_datasets_checkpoints_and_resume(cfg, tmp_path):
    cfg = tiny_cfg(cfg)
    data = tmp_path / "datasets"
    data.mkdir()
    random_games_pgn(data / "a.pgn", 3, seed=4, max_plies=30)
    path = train_from_datasets(data, cfg)
    models = Path(cfg["paths"]["models"])
    assert path.exists() and path.name.startswith("model_") and (models / "latest.pt").exists()
    _, meta = load_checkpoint(models / "latest.pt")
    assert meta["epochs_total"] == 1 and meta["positions"] > 0
    train_from_datasets(data, cfg, epochs=2)
    assert load_checkpoint(models / "latest.pt")[1]["epochs_total"] == 3  # resumed
    train_from_datasets(data, cfg, fresh=True)
    assert load_checkpoint(models / "latest.pt")[1]["epochs_total"] == 1
    assert len(list(models.glob("model_*.pt"))) == 3


def test_train_from_datasets_errors(cfg, tmp_path):
    cfg = tiny_cfg(cfg)
    with pytest.raises(ValueError):
        train_from_datasets(tmp_path / "nothing_here", cfg)
    only_bad = write(tmp_path, "bad.pgn", UNFINISHED, NO_MOVES)
    with pytest.raises(ValueError):
        train_from_datasets(only_bad, cfg)


def test_cli_parser():
    args = build_parser().parse_args(["train", "--data", "x", "--fresh", "--epochs", "3"])
    assert args.data == "x" and args.fresh and args.epochs == 3 and not args.played
    with pytest.raises(SystemExit):
        build_parser().parse_args(["train", "--data", "x", "--played"])


# ------------------------------------------------------- review regressions
NULL_MOVE = """[Event "t"]
[Result "1-0"]

1. e4 -- 2. d4 e5 1-0

"""
CHESS960 = """[Event "t"]
[Variant "Chess960"]
[FEN "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9"]
[SetUp "1"]
[Result "1-0"]

9. g3 Nc7 1-0

"""


def test_null_moves_and_chess960_rejected(tmp_path):
    path = write(tmp_path, "odd.pgn", NULL_MOVE, CHESS960, SCHOLAR)
    stats = ParseStats()
    games = list(iter_games(path, ParseOptions(), stats))
    assert len(games) == 1 and stats.skipped_errors == 1 and stats.skipped_headers == 1


@pytest.mark.parametrize("encoding,newline,prefix", [
    ("utf-8", "\r\n", ""), ("latin-1", "\n", ""), ("utf-8", "\n", "﻿")])
def test_crlf_latin1_bom_files(tmp_path, encoding, newline, prefix):
    text = prefix + SCHOLAR.replace('"B"', '"Bjørn"') + DRAW
    p = tmp_path / "enc.pgn"
    p.write_bytes(text.replace("\n", newline).encode(encoding))
    games = list(iter_games(p, ParseOptions()))
    assert [g.headers["Result"] for g in games] == ["1-0", "1/2-1/2"]


def test_stale_and_tmp_caches_excluded(cfg, tmp_path):
    cfg = tiny_cfg(cfg)
    data = tmp_path / "datasets"
    data.mkdir()
    pgn = write(data, "a.pgn", SCHOLAR)
    root = Path(cfg["paths"]["cache"]) / "datasets"
    ds.prepare_dataset(data, cfg)
    with pgn.open("a", encoding="utf-8") as fh:
        fh.write(DRAW)
    cfg["training"]["skip_opening_moves"] = 1
    ds.prepare_dataset(data, cfg)
    assert len([d for d in root.iterdir() if d.is_dir()]) == 1  # old cache removed
    # simulated crash: a .tmp dir with a manifest must not be used
    crashed = root / "a_deadbeef.tmp"
    crashed.mkdir()
    (crashed / "manifest.json").write_text('{"shards": [{"file": "x.npz", "positions": 5}]}')
    shards = ds.all_cached_shards(cfg)
    assert shards and all(".tmp" not in s.parent.name for s in shards)
    assert sum(ds.shard_length(s) for s in shards) == 6 + 3  # skip 1 ply: scholar 7-1, draw 4-1
    # a source file changed after caching -> that cache is stale and skipped
    with pgn.open("a", encoding="utf-8") as fh:
        fh.write(DRAW)
    assert ds.all_cached_shards(cfg) == []


def test_epochs_must_be_positive(cfg, tmp_path):
    from engine.model import build_model
    cfg = tiny_cfg(cfg)
    tc = TrainConfig.from_config(cfg)
    tc.epochs = 0
    arr = positions_from_games([chess.pgn.read_game(io.StringIO(SCHOLAR))], ParseOptions())
    with pytest.raises(ValueError):
        fit(build_model(cfg), ShardDataset([arr], 8), tc, torch.device("cpu"))
    with pytest.raises(SystemExit):
        build_parser().parse_args(["train", "--data", "x", "--epochs", "0"])


def test_multiworker_positions_exact(tmp_path):
    pgn = random_games_pgn(tmp_path / "r.pgn", 4, seed=5, max_plies=20)
    shards = build_cache(pgn, ParseOptions(), tmp_path / "c", shard_size=7)
    d = ShardDataset(shards, batch_size=3, seed=0)

    def rows(nw):
        x, p, v = _collect(d, nw)
        return sorted((int(pi), float(vi), x[i].numpy().tobytes()) for i, (pi, vi) in enumerate(zip(p, v)))
    assert rows(0) == rows(2)
