"""Live training metrics: the CSV writer and how training uses it."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest
import torch

from engine.model import build_model
from tests.test_training import random_games_pgn, tiny_cfg
from training.dataset import ParseOptions, ShardDataset, build_cache
from training.metrics import FIELDS, POINTER, MetricsWriter
from training.train import TrainConfig, fit, train_from_datasets
from viz.metrics_reader import FIELDS as READER_FIELDS
from viz.metrics_reader import read_metrics, resolve_run


def _tiny_fit(cfg, tmp_path, epochs=2, every=1):
    cfg = tiny_cfg(cfg)
    torch.manual_seed(0)
    pgn = random_games_pgn(tmp_path / "r.pgn", 3, seed=3, max_plies=40)
    shards = build_cache(pgn, ParseOptions(), tmp_path / "c", shard_size=1000)
    tc = TrainConfig.from_config(cfg)
    tc.epochs, tc.metrics_every = epochs, every
    dataset = ShardDataset(shards, 32, seed=0)
    logs = tmp_path / "logs"
    history = fit(build_model(cfg), dataset, tc, torch.device("cpu"), logs_dir=logs)
    return logs, history, dataset


def test_writer_and_reader_agree_on_columns():
    assert FIELDS == READER_FIELDS


def test_fit_writes_interval_and_epoch_rows(cfg, tmp_path):
    logs, history, dataset = _tiny_fit(cfg, tmp_path, epochs=2, every=1)
    path = resolve_run(logs)
    assert path is not None and path.parent == logs and path.name.endswith("_dataset.csv")
    assert (logs / POINTER).read_text().strip() == path.name
    rows = read_metrics(path)
    interval = [r for r in rows if r["row"] == "interval"]
    epochs = [r for r in rows if r["row"] == "epoch"]
    batches = math.ceil(dataset.num_positions / 32)
    # one interval row per batch, steps 1..N continuing across epochs
    assert [r["step"] for r in interval] == list(range(1, 2 * batches + 1))
    assert [r["epoch"] for r in interval] == [1] * batches + [2] * batches
    assert [(r["epoch"], r["step"]) for r in epochs] == [(1, batches), (2, 2 * batches)]
    for r, h in zip(epochs, history):  # epoch rows hold the epoch means
        assert r["loss"] == pytest.approx(h["loss"], abs=1e-5)
        assert r["value_loss"] == pytest.approx(h["value"], abs=1e-5)
    assert all(r["lr"] == pytest.approx(TrainConfig.from_config(cfg).lr) for r in rows)
    assert all(math.isfinite(r["loss"]) and r["timestamp"] for r in rows)
    # the raw file is plain CSV with the documented header
    with path.open(newline="", encoding="utf-8") as fh:
        assert next(csv.reader(fh)) == FIELDS


def test_interval_rows_are_interval_means(cfg, tmp_path):
    logs, _, dataset = _tiny_fit(cfg, tmp_path, epochs=1, every=1)
    per_batch = [r for r in read_metrics(resolve_run(logs)) if r["row"] == "interval"]
    tmp2 = tmp_path / "t2"
    tmp2.mkdir()
    logs2, _, _ = _tiny_fit(cfg, tmp2, epochs=1, every=2)
    paired = [r for r in read_metrics(resolve_run(logs2)) if r["row"] == "interval"]
    # every=2 rows average pairs of the every=1 rows (same seed, same batches; equal batch sizes
    # except possibly the last, which is a partial interval of its own)
    for k, r in enumerate(paired[:-1]):
        a, b = per_batch[2 * k], per_batch[2 * k + 1]
        assert r["step"] == b["step"]
        assert r["loss"] == pytest.approx((a["loss"] + b["loss"]) / 2, rel=1e-4)
    assert paired[-1]["step"] == per_batch[-1]["step"]  # the epoch's last partial interval


def test_metrics_every_zero_writes_epoch_rows_only(cfg, tmp_path):
    logs, _, _ = _tiny_fit(cfg, tmp_path, epochs=2, every=0)
    rows = read_metrics(resolve_run(logs))
    assert [r["row"] for r in rows] == ["epoch", "epoch"]


def test_each_run_gets_its_own_file_and_pointer_follows(cfg, tmp_path):
    logs = tmp_path / "logs"
    a = MetricsWriter(logs, "dataset")
    b = MetricsWriter(logs, "dataset")  # same second: gets a _1 suffix instead of clobbering
    assert a.path != b.path and a.path.exists() and b.path.exists()
    assert resolve_run(logs) == b.path
    a.close(), b.close()


def test_unwritable_logs_dir_does_not_break_training(cfg, tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")  # logs dir path is a file: mkdir fails
    w = MetricsWriter(blocker / "logs")
    assert not w.enabled
    w.write(1, 1, 1.0, 1.0, 1.0, 0.001)  # silently ignored
    w.close()
    cfg2 = tiny_cfg(cfg)
    torch.manual_seed(0)
    pgn = random_games_pgn(tmp_path / "r.pgn", 2, seed=1, max_plies=20)
    shards = build_cache(pgn, ParseOptions(), tmp_path / "c", shard_size=1000)
    tc = TrainConfig.from_config(cfg2)
    tc.epochs, tc.metrics_every = 1, 1
    history = fit(build_model(cfg2), ShardDataset(shards, 32, seed=0), tc, torch.device("cpu"),
                  logs_dir=blocker / "logs")
    assert len(history) == 1 and math.isfinite(history[0]["loss"])


def test_write_after_close_is_ignored(tmp_path):
    w = MetricsWriter(tmp_path / "logs")
    w._fh.close()  # simulate the file vanishing under the writer
    w.write(1, 1, 1.0, 1.0, 1.0, 0.001)
    assert not w.enabled


def test_fit_without_logs_dir_writes_nothing(cfg, tmp_path):
    cfg = tiny_cfg(cfg)
    pgn = random_games_pgn(tmp_path / "r.pgn", 2, seed=1, max_plies=20)
    shards = build_cache(pgn, ParseOptions(), tmp_path / "c", shard_size=1000)
    tc = TrainConfig.from_config(cfg)
    tc.epochs = 1
    fit(build_model(cfg), ShardDataset(shards, 32, seed=0), tc, torch.device("cpu"))
    assert not list(tmp_path.rglob("run_*.csv"))


def test_train_from_datasets_writes_metrics_to_config_logs(cfg, tmp_path):
    cfg = tiny_cfg(cfg)
    cfg["training"]["epochs"] = 1
    data = Path(cfg["paths"]["datasets"])
    data.mkdir(parents=True)
    random_games_pgn(data / "g.pgn", 2, seed=2, max_plies=30)
    train_from_datasets(data, cfg)
    rows = read_metrics(resolve_run(Path(cfg["paths"]["logs"])))
    assert rows and rows[-1]["row"] == "epoch"


def test_pointer_failure_keeps_metrics_on(tmp_path, monkeypatch):
    import training.metrics as tm
    def locked(*a, **k):
        raise PermissionError("pointer open in another process")
    monkeypatch.setattr(tm.os, "replace", locked)
    monkeypatch.setattr(tm.time, "sleep", lambda s: None)
    w = MetricsWriter(tmp_path / "logs")
    assert w.enabled
    w.write(1, 1, 2.0, 1.5, 0.5, 0.001)
    w.close()
    assert len(read_metrics(w.path)) == 1
    assert not list((tmp_path / "logs").glob(".*tmp"))  # no stray temp pointer


def test_pointer_retries_transient_lock(tmp_path, monkeypatch):
    import training.metrics as tm
    real, calls = tm.os.replace, []
    def flaky(src, dst):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("busy")
        real(src, dst)
    monkeypatch.setattr(tm.os, "replace", flaky)
    monkeypatch.setattr(tm.time, "sleep", lambda s: None)
    w = MetricsWriter(tmp_path / "logs")
    w.close()
    assert len(calls) == 3 and resolve_run(tmp_path / "logs") == w.path
