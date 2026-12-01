"""Phase 5: trained-games index, fine-tuning on played games, promotion helpers."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import chess
import pytest
import torch

import engine.model as em
import training.train as tr
from engine.model import load_checkpoint, save_checkpoint
from tests.test_training import SCHOLAR, random_games_pgn, tiny_cfg
from training.game_store import (MODE_HVH, game_key, load_trained_index, mark_trained, save_game,
                                 save_trained_index, untrained_games)
from training.train import NoBaseModelError, TrainingCancelled, finetune_on_played_games, promote_to_best


def played_dir(cfg) -> Path:
    return Path(cfg["paths"]["played_games"])


def models_dir(cfg) -> Path:
    return Path(cfg["paths"]["models"])


def save_played(cfg, ucis: list[str], result: str = "1-0") -> Path:
    board = chess.Board()
    for u in ucis:
        board.push_uci(u)
    return save_game(board, MODE_HVH, "A", "B", result, "test", cfg=cfg)


def base_model(cfg) -> Path:
    from engine.model import build_model
    torch.manual_seed(0)
    return save_checkpoint(build_model(cfg), models_dir(cfg) / "latest.pt", {"epochs_total": 1})


@pytest.fixture
def fcfg(cfg):
    c = tiny_cfg(cfg)
    c["training"]["finetune_epochs"] = 1
    c["training"]["finetune_mix_positions"] = 0
    return c


# --------------------------------------------------------------- index
def test_game_key_stable_across_rename_crlf_mtime(tmp_path):
    a = tmp_path / "a.pgn"
    a.write_bytes(SCHOLAR.encode())
    key = game_key(a)
    b = tmp_path / "renamed.pgn"
    b.write_bytes(SCHOLAR.replace("\n", "\r\n").encode() + b"\r\n\r\n")
    os.utime(b, ns=(123, 456))
    assert game_key(b) == key
    c = tmp_path / "c.pgn"
    c.write_bytes(SCHOLAR.replace("Qxf7#", "Qxf7").encode())
    assert game_key(c) != key


def test_index_round_trip_and_untrained(fcfg):
    p1 = save_played(fcfg, ["e2e4", "e7e5"])
    p2 = save_played(fcfg, ["d2d4", "d7d5"])
    pending = untrained_games(fcfg)
    assert [p for p, _ in pending] == [p1, p2]
    mark_trained(fcfg, pending[:1], "model_x.pt", {pending[0][1]: 2})
    index = load_trained_index(fcfg)
    assert index["games"][pending[0][1]]["checkpoint"] == "model_x.pt"
    assert [p for p, _ in untrained_games(fcfg)] == [p2]
    idx_path = Path(fcfg["paths"]["trained_index"])
    assert not idx_path.with_name(idx_path.name + ".tmp").exists()


def test_duplicate_game_files_counted_once(fcfg):
    p1 = save_played(fcfg, ["e2e4", "e7e5"])
    (played_dir(fcfg) / "copy.pgn").write_bytes(p1.read_bytes())
    assert len(untrained_games(fcfg)) == 1


def test_corrupt_index_backed_up(fcfg):
    path = Path(fcfg["paths"]["trained_index"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")
    assert load_trained_index(fcfg)["games"] == {}
    assert path.with_name(path.name + ".corrupt").exists()
    save_trained_index(fcfg, {"version": 1, "games": {"k": {}}})
    assert json.loads(path.read_text())["games"] == {"k": {}}


def test_replace_with_retry(tmp_path, monkeypatch):
    src, dst = tmp_path / "a", tmp_path / "b"
    src.write_text("x")
    real = os.replace
    calls = {"n": 0}

    def flaky(a, b):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError("locked")
        real(a, b)
    monkeypatch.setattr(em.os, "replace", flaky)
    em.replace_with_retry(src, dst, delay=0.0)
    assert dst.read_text() == "x" and calls["n"] == 3
    calls["n"] = -100
    src.write_text("y")
    with pytest.raises(PermissionError):
        em.replace_with_retry(src, dst, attempts=2, delay=0.0)


# ------------------------------------------------------------ fine-tune
def test_no_games_returns_none(fcfg):
    base_model(fcfg)
    assert finetune_on_played_games(fcfg) is None


def test_finetune_changes_weights_and_marks_games(fcfg):
    base = base_model(fcfg)
    before, _ = load_checkpoint(base)
    save_played(fcfg, ["e2e4", "e7e5", "g1f3", "b8c6"])
    path = finetune_on_played_games(fcfg)
    assert path is not None and path.exists()
    after, meta = load_checkpoint(models_dir(fcfg) / "latest.pt")
    assert meta["kind"] == "finetune" and meta["games"] == 1 and meta["positions"] == 4
    assert meta["base"] == "latest.pt" and meta["epochs_total"] == 2
    assert any(not torch.equal(a, b) for a, b in zip(before.state_dict().values(), after.state_dict().values()))
    assert untrained_games(fcfg) == []
    # second call: everything already trained -> nothing new written
    n = len(list(models_dir(fcfg).glob("model_*.pt")))
    assert finetune_on_played_games(fcfg) is None
    assert len(list(models_dir(fcfg).glob("model_*.pt"))) == n


def test_only_valid_games_marked(fcfg):
    base_model(fcfg)
    played_dir(fcfg).mkdir(parents=True, exist_ok=True)
    (played_dir(fcfg) / "corrupt.pgn").write_bytes(b"\xff\xfe garbage [[[ not pgn")
    empty = save_played(fcfg, [], "1/2-1/2")
    good = save_played(fcfg, ["e2e4", "e7e5"])
    path = finetune_on_played_games(fcfg)
    assert path is not None
    assert untrained_games(fcfg) == []  # untrainable files are recorded as skipped, not retried forever
    entries = {e["file"]: e for e in load_trained_index(fcfg)["games"].values()}
    assert entries[good.name]["checkpoint"] == path.name and "skipped" not in entries[good.name]
    assert entries[empty.name]["checkpoint"] is None and entries[empty.name]["skipped"]
    assert entries["corrupt.pgn"]["checkpoint"] is None and entries["corrupt.pgn"]["skipped"]
    assert load_checkpoint(path)[1]["games"] == 1


def test_unfinished_games_not_trained(fcfg):
    base_model(fcfg)
    unfinished = save_played(fcfg, ["e2e4"], "*")
    assert finetune_on_played_games(fcfg) is None
    assert list(Path(fcfg["paths"]["models"]).glob("model_*.pt")) == []
    entry = next(iter(load_trained_index(fcfg)["games"].values()))
    assert entry["file"] == unfinished.name and entry["checkpoint"] is None and entry["skipped"]
    assert untrained_games(fcfg) == []
    # editing the file (e.g. finishing the game) gives it a new key, so it is considered again
    unfinished.write_text(unfinished.read_text().replace("*", "1-0"), encoding="utf-8")
    assert len(untrained_games(fcfg)) == 1


def test_no_base_model_requires_fresh(fcfg):
    save_played(fcfg, ["e2e4", "e7e5"])
    with pytest.raises(NoBaseModelError):
        finetune_on_played_games(fcfg)
    assert len(untrained_games(fcfg)) == 1
    path = finetune_on_played_games(fcfg, fresh=True)
    assert path is not None and load_checkpoint(path)[1]["base"] is None


def test_uses_best_when_no_latest(fcfg):
    from engine.model import build_model
    save_checkpoint(build_model(fcfg), models_dir(fcfg) / "best.pt")
    save_played(fcfg, ["e2e4", "e7e5"])
    path = finetune_on_played_games(fcfg)
    assert load_checkpoint(path)[1]["base"] == "best.pt"
    assert (models_dir(fcfg) / "latest.pt").exists()


def test_mixes_dataset_positions(fcfg):
    base_model(fcfg)
    data = Path(fcfg["paths"]["datasets"])
    data.mkdir(parents=True)
    random_games_pgn(data / "d.pgn", 3, seed=1, max_plies=30)
    from training.dataset import prepare_dataset
    prepare_dataset(data, fcfg)
    fcfg["training"]["finetune_mix_positions"] = 25
    save_played(fcfg, ["e2e4", "e7e5"])
    meta = load_checkpoint(finetune_on_played_games(fcfg))[1]
    assert meta["mixed"] == 25 and meta["positions"] == 2


def test_failed_training_marks_nothing(fcfg, monkeypatch):
    base_model(fcfg)
    save_played(fcfg, ["e2e4", "e7e5"])

    def boom(*a, **k):
        raise RuntimeError("training exploded")
    monkeypatch.setattr(tr, "fit", boom)
    with pytest.raises(RuntimeError):
        finetune_on_played_games(fcfg)
    assert len(untrained_games(fcfg)) == 1


def test_cancelled_training_saves_nothing(fcfg):
    base_model(fcfg)
    save_played(fcfg, ["e2e4", "e7e5"])
    stop = threading.Event()
    stop.set()
    with pytest.raises(TrainingCancelled):
        finetune_on_played_games(fcfg, stop_event=stop)
    assert list(models_dir(fcfg).glob("model_*.pt")) == []
    assert len(untrained_games(fcfg)) == 1


# ------------------------------------------------------------- promotion
def test_promote_backs_up_previous_best(fcfg):
    from engine.model import build_model
    models = models_dir(fcfg)
    save_checkpoint(build_model(fcfg), models / "best.pt", {"tag": "old"})
    new = save_checkpoint(build_model(fcfg), models / "candidate.pt", {"tag": "new"})
    promote_to_best(fcfg, new, {"match_score": 0.7})
    meta = load_checkpoint(models / "best.pt")[1]
    assert meta["tag"] == "new" and meta["promoted_from"] == "candidate.pt" and meta["match_score"] == 0.7
    backups = list(models.glob("best_prev_*.pt"))
    assert len(backups) == 1 and load_checkpoint(backups[0])[1]["tag"] == "old"
    with pytest.raises(ValueError):
        promote_to_best(fcfg, models / "best.pt")


def test_promote_records_dated_checkpoint_name(fcfg):
    from engine.model import build_model
    models = models_dir(fcfg)
    save_checkpoint(build_model(fcfg), models / "latest.pt", {"file": "model_20260101_120000.pt"})
    promote_to_best(fcfg, models / "latest.pt")
    assert load_checkpoint(models / "best.pt")[1]["promoted_from"] == "model_20260101_120000.pt"


# ------------------------------------------------------- review regressions
def test_training_lock_blocks_second_trainer_and_steals_stale(fcfg):
    from training.train import TrainingBusyError, training_lock
    with training_lock(fcfg):
        with pytest.raises(TrainingBusyError):
            with training_lock(fcfg):
                pass
        base_model(fcfg)
        save_played(fcfg, ["e2e4", "e7e5"])
        with pytest.raises(TrainingBusyError):
            finetune_on_played_games(fcfg)
    lock = models_dir(fcfg) / ".training.lock"
    assert not lock.exists()
    lock.write_text("123")
    os.utime(lock, (1, 1))  # ancient -> stale
    with training_lock(fcfg):
        pass
    assert not lock.exists()


def test_stop_after_last_batch_saves_nothing(fcfg, monkeypatch):
    base_model(fcfg)
    save_played(fcfg, ["e2e4", "e7e5"])
    stop = threading.Event()
    real_fit = tr.fit

    def fit_then_stop(*a, **k):
        out = real_fit(*a, **{**k, "stop_event": None})
        stop.set()  # window closed right after training finished
        return out
    monkeypatch.setattr(tr, "fit", fit_then_stop)
    with pytest.raises(TrainingCancelled):
        finetune_on_played_games(fcfg, stop_event=stop)
    assert list(models_dir(fcfg).glob("model_*.pt")) == [] and len(untrained_games(fcfg)) == 1
    assert not (models_dir(fcfg) / ".training.lock").exists()


def test_lock_refreshed_and_not_deleted_if_taken_over(fcfg):
    from training.train import _refresh_training_locks, training_lock
    lock = models_dir(fcfg) / ".training.lock"
    with training_lock(fcfg):
        os.utime(lock, (1, 1))
        _refresh_training_locks()
        assert lock.stat().st_mtime > 1_000_000  # refreshed to now
        lock.write_text("someone-else")  # another run took the lock over
    assert lock.exists() and lock.read_text() == "someone-else"
