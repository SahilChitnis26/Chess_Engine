"""Training loop: policy cross-entropy + value MSE, Adam, checkpoints in models/."""
from __future__ import annotations

import datetime as dt
import logging
import contextlib
import math
import os
import time
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from engine.config import get_path
from engine.model import ChessNet, build_model, load_checkpoint, save_checkpoint, select_device
from training.metrics import ROW_EPOCH, ROW_INTERVAL, MetricsWriter
from training.dataset import (ParseOptions, ShardDataset, all_cached_shards, find_pgns, iter_games,
                              positions_from_games, prepare_dataset, sample_positions)

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    log_every: int
    num_workers: int
    seed: int
    value_loss_weight: float
    metrics_every: int = 0   # write a metrics row every N batches (0 = only at the end of each epoch)

    @classmethod
    def from_config(cls, cfg: dict[str, Any], finetune: bool = False) -> "TrainConfig":
        t = cfg["training"]
        return cls(
            epochs=int(t["finetune_epochs"] if finetune else t["epochs"]),
            batch_size=int(t["batch_size"]),
            lr=float(t["finetune_learning_rate"] if finetune else t["learning_rate"]),
            weight_decay=float(t["weight_decay"]),
            log_every=int(t.get("log_every_batches", 100)),
            num_workers=int(t.get("num_workers", 0)),
            seed=int(t.get("seed", 0)),
            value_loss_weight=float(t.get("value_loss_weight", 1.0)),
            metrics_every=int(t.get("metrics_every_batches", 50) or 0),
        )


def compute_loss(model: ChessNet, x: torch.Tensor, policy: torch.Tensor, value: torch.Tensor,
                 value_weight: float = 1.0) -> tuple[torch.Tensor, float, float]:
    """Return (total loss tensor, policy loss, value loss)."""
    logits, v = model(x)
    p_loss = F.cross_entropy(logits, policy)
    v_loss = F.mse_loss(v, value)
    return p_loss + value_weight * v_loss, float(p_loss.item()), float(v_loss.item())


class TrainingBusyError(RuntimeError):
    """Another training run (GUI or CLI) holds the models/ training lock."""


@contextlib.contextmanager
def training_lock(cfg: dict[str, Any], stale_after: float = 6 * 3600) -> Iterator[None]:
    """One trainer at a time per models/ dir: an O_EXCL lock file, stolen only if very old."""
    models = get_path(cfg, "models")
    models.mkdir(parents=True, exist_ok=True)
    lock = models / ".training.lock"
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                age = time.time() - lock.stat().st_mtime
            except OSError:
                continue  # vanished between checks: retry
            if age < stale_after:
                raise TrainingBusyError("another training run is in progress "
                                        f"(delete {lock} if that is not true)") from None
            log.warning("removing stale training lock (%.0f h old)", age / 3600)
            lock.unlink(missing_ok=True)
    else:
        raise TrainingBusyError("could not acquire the training lock")
    token = f"{os.getpid()}-{time.time_ns()}"
    try:
        os.write(fd, token.encode())
        os.close(fd)
        _ACTIVE_LOCKS.add(lock)
        yield
    finally:
        _ACTIVE_LOCKS.discard(lock)
        try:
            if lock.read_text() == token:  # never delete a lock another run took over
                lock.unlink()
        except OSError:
            pass


_ACTIVE_LOCKS: set[Path] = set()


def _refresh_training_locks() -> None:
    """Touch held lock files so a long run's lock never looks stale."""
    for lock in list(_ACTIVE_LOCKS):
        try:
            os.utime(lock)
        except OSError:
            pass


class TrainingCancelled(Exception):
    """Raised when a stop event interrupts training (nothing is saved)."""


class NoBaseModelError(ValueError):
    """Fine-tuning needs an existing model (latest.pt or best.pt) unless ``fresh`` is requested."""


ProgressFn = Callable[[float, str], None]


def train_epoch(model: ChessNet, loader: DataLoader, opt: torch.optim.Optimizer, device: torch.device,
                value_weight: float = 1.0, log_every: int = 100,
                stop_event: threading.Event | None = None, metrics: MetricsWriter | None = None,
                epoch: int = 1, step0: int = 0, metrics_every: int = 0) -> dict[str, float]:
    """One pass over ``loader``; returns position-weighted mean losses and the number of steps.

    With ``metrics``, every ``metrics_every`` batches a row with the mean losses of the batches
    since the previous row is written, at global step ``step0 + i``."""
    model.train()
    sums = {"loss": 0.0, "policy": 0.0, "value": 0.0}
    seen = 0
    part = {"loss": 0.0, "policy": 0.0, "value": 0.0}  # since the last metrics row
    part_n = 0
    i = 0
    for i, (x, pol, val) in enumerate(loader, 1):
        if stop_event is not None and stop_event.is_set():
            raise TrainingCancelled
        x, pol, val = x.to(device), pol.to(device), val.to(device)
        loss, pl, vl = compute_loss(model, x, pol, val, value_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        n = x.shape[0]
        seen += n
        loss_v = float(loss.item())
        sums["loss"] += loss_v * n
        sums["policy"] += pl * n
        sums["value"] += vl * n
        if metrics is not None and metrics_every > 0:
            part["loss"] += loss_v * n
            part["policy"] += pl * n
            part["value"] += vl * n
            part_n += n
            if i % metrics_every == 0:
                metrics.write(epoch, step0 + i, part["loss"] / part_n, part["policy"] / part_n,
                              part["value"] / part_n, opt.param_groups[0]["lr"], ROW_INTERVAL)
                part = dict.fromkeys(part, 0.0)
                part_n = 0
        if log_every and i % log_every == 0:
            log.info("  batch %d: loss %.4f (policy %.4f, value %.4f)", i, sums["loss"] / seen,
                     sums["policy"] / seen, sums["value"] / seen)
    if metrics is not None and metrics_every > 0 and part_n:  # the epoch's last partial interval
        metrics.write(epoch, step0 + i, part["loss"] / part_n, part["policy"] / part_n,
                      part["value"] / part_n, opt.param_groups[0]["lr"], ROW_INTERVAL)
    if seen == 0:
        return {k: float("nan") for k in sums} | {"positions": 0.0, "steps": float(i)}
    return {k: v / seen for k, v in sums.items()} | {"positions": float(seen), "steps": float(i)}


def fit(model: ChessNet, dataset: ShardDataset, tc: TrainConfig, device: torch.device,
        stop_event: threading.Event | None = None, progress: ProgressFn | None = None,
        logs_dir: Path | None = None, run_kind: str = "dataset") -> list[dict[str, float]]:
    """Train ``model`` in place for ``tc.epochs`` epochs; returns per-epoch loss dicts.

    With ``logs_dir``, live metrics go to a new CSV there (see training/metrics.py)."""
    if dataset.num_positions == 0:
        raise ValueError("no training positions")
    if tc.epochs < 1:
        raise ValueError(f"epochs must be >= 1 (got {tc.epochs})")
    torch.manual_seed(tc.seed)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    loader = DataLoader(dataset, batch_size=None, num_workers=tc.num_workers,
                        persistent_workers=False)
    history = []
    metrics = MetricsWriter(logs_dir, run_kind) if logs_dir is not None else None
    try:
        _fit_epochs(model, dataset, loader, opt, tc, device, stop_event, progress, metrics, history)
    finally:
        if metrics is not None:
            metrics.close()
    model.eval()
    return history


def _fit_epochs(model: ChessNet, dataset: ShardDataset, loader: DataLoader, opt: torch.optim.Optimizer,
                tc: TrainConfig, device: torch.device, stop_event: threading.Event | None,
                progress: ProgressFn | None, metrics: MetricsWriter | None,
                history: list[dict[str, float]]) -> None:
    step = 0
    for epoch in range(tc.epochs):
        dataset.set_epoch(epoch)
        stats = train_epoch(model, loader, opt, device, tc.value_loss_weight, tc.log_every, stop_event,
                            metrics, epoch + 1, step, tc.metrics_every)
        step += int(stats["steps"])
        if metrics is not None:  # written before the finiteness check, so a NaN shows on the chart
            metrics.write(epoch + 1, step, stats["loss"], stats["policy"], stats["value"],
                          opt.param_groups[0]["lr"], ROW_EPOCH)
        if not math.isfinite(stats["loss"]):
            raise FloatingPointError(f"non-finite loss in epoch {epoch + 1}: {stats}")
        log.info("epoch %d/%d: loss %.4f (policy %.4f, value %.4f) on %d positions", epoch + 1,
                 tc.epochs, stats["loss"], stats["policy"], stats["value"], int(stats["positions"]))
        history.append(stats)
        _refresh_training_locks()
        if progress is not None:
            progress((epoch + 1) / tc.epochs, f"epoch {epoch + 1}/{tc.epochs}, loss {stats['loss']:.3f}")


def load_or_init(cfg: dict[str, Any], device: torch.device, fresh: bool = False,
                 base: Path | None = None) -> tuple[ChessNet, dict]:
    """Resume from ``base`` (default models/latest.pt) unless ``fresh`` or it doesn't exist."""
    base = base or get_path(cfg, "models") / "latest.pt"
    if base.is_file() and not fresh:
        model, meta = load_checkpoint(base, device)
        wanted = build_model(cfg).hparams
        if model.hparams != wanted:
            log.warning("%s architecture %s differs from config %s; keeping the checkpoint's",
                        base.name, model.hparams, wanted)
        log.info("resuming from %s", base)
        return model, meta
    log.info("starting a fresh model")
    return build_model(cfg).to(device), {}


def save_training_checkpoint(model: ChessNet, cfg: dict[str, Any], meta: dict[str, Any]) -> Path:
    """Save models/model_<timestamp>.pt and update models/latest.pt. Returns the dated path."""
    models = get_path(cfg, "models")
    stem = f"model_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    path = models / f"{stem}.pt"
    n = 1
    while path.exists():
        path = models / f"{stem}_{n}.pt"
        n += 1
    save_checkpoint(model, path, meta)
    save_checkpoint(model, models / "latest.pt", meta | {"file": path.name})
    log.info("saved %s and latest.pt", path.name)
    return path


def train_from_datasets(data: Path, cfg: dict[str, Any], fresh: bool = False, epochs: int | None = None,
                        rebuild_cache: bool = False) -> Path:
    """Full pipeline: cache PGNs under ``data``, train, save a checkpoint. Returns its path."""
    with training_lock(cfg):
        return _train_from_datasets(data, cfg, fresh, epochs, rebuild_cache)


def _train_from_datasets(data: Path, cfg: dict[str, Any], fresh: bool, epochs: int | None,
                         rebuild_cache: bool) -> Path:
    pgns = find_pgns(Path(data))
    if not pgns:
        raise ValueError(f"no .pgn files found at {data}")
    shards = prepare_dataset(Path(data), cfg, force=rebuild_cache)
    tc = TrainConfig.from_config(cfg)
    if epochs is not None:
        tc.epochs = int(epochs)
    dataset = ShardDataset(shards, tc.batch_size, shuffle=True, seed=tc.seed)
    if dataset.num_positions == 0:
        raise ValueError(f"no usable training positions in {data} (check filters in config.yaml)")
    device = select_device(cfg.get("device", "auto"))
    log.info("training on %d positions from %d file(s), device %s", dataset.num_positions, len(pgns), device)
    torch.manual_seed(tc.seed)  # seeds a fresh model's initial weights too
    model, prev_meta = load_or_init(cfg, device, fresh)
    history = fit(model, dataset, tc, device, logs_dir=get_path(cfg, "logs"), run_kind="dataset")
    meta = {
        "kind": "dataset",
        "epochs": tc.epochs,
        "epochs_total": int(prev_meta.get("epochs_total", 0)) + tc.epochs,
        "positions": dataset.num_positions,
        "sources": [p.name for p in pgns],
        "final_loss": history[-1],
    }
    return save_training_checkpoint(model, cfg, meta)


# =============================================================== fine-tuning (§5.5)
def finetune_on_played_games(cfg: dict[str, Any], epochs: int | None = None, fresh: bool = False,
                             stop_event: threading.Event | None = None,
                             progress: ProgressFn | None = None) -> Path | None:
    """Fine-tune on games in data/played_games/ not yet trained on. Returns the checkpoint, or None.

    Base model: latest.pt, else best.pt; with neither, raises NoBaseModelError unless ``fresh``.
    Mixes in up to ``training.finetune_mix_positions`` cached dataset positions to limit forgetting.
    Games are marked as trained only after the checkpoint has been saved.
    """
    with training_lock(cfg):
        return _finetune(cfg, epochs, fresh, stop_event, progress)


def _finetune(cfg: dict[str, Any], epochs: int | None, fresh: bool, stop_event: threading.Event | None,
              progress: ProgressFn | None) -> Path | None:
    from training.game_store import mark_skipped, mark_trained, untrained_games

    pending = untrained_games(cfg)
    if not pending:
        log.info("no new played games to train on")
        return None
    opts = ParseOptions(skip_plies=ParseOptions.from_config(cfg).skip_plies)  # no Elo/count filters for own games
    games, used, counts, skipped = [], [], {}, []
    for path, key in pending:
        try:
            found = list(iter_games(path, opts))
        except OSError:
            log.warning("cannot read %s; skipping", path)  # may be transient: not recorded
            continue
        if found:
            games += found
            used.append((path, key))
            counts[key] = sum(max(0, g.end().ply() - g.ply() - opts.skip_plies) for g in found)
        else:
            log.info("%s has no trainable game (unfinished, empty or invalid); skipping", path.name)
            skipped.append((path, key))
    if skipped:
        # Content-keyed: an edited file gets a new key and is considered again.
        mark_skipped(cfg, skipped, "no trainable moves")
    played = positions_from_games(games, opts)
    if len(played) == 0:
        log.info("played games contain no trainable positions")
        return None

    tc = TrainConfig.from_config(cfg, finetune=True)
    if epochs is not None:
        tc.epochs = int(epochs)
    mix_n = int(cfg["training"].get("finetune_mix_positions", 0) or 0)
    mixed = sample_positions(all_cached_shards(cfg), mix_n, seed=tc.seed + len(pending))
    models = get_path(cfg, "models")
    base = next((p for p in (models / "latest.pt", models / "best.pt") if p.is_file()), None)
    if base is None and not fresh:
        raise NoBaseModelError("no trained model to fine-tune (train on a dataset first, or use --fresh)")
    device = select_device(cfg.get("device", "auto"))
    torch.manual_seed(tc.seed)
    model, prev_meta = load_or_init(cfg, device, fresh=fresh, base=base)
    dataset = ShardDataset([played, mixed], tc.batch_size, shuffle=True, seed=tc.seed)
    log.info("fine-tuning on %d positions from %d game(s) + %d dataset positions", len(played),
             len(games), len(mixed))
    history = fit(model, dataset, tc, device, stop_event=stop_event, progress=progress,
                  logs_dir=get_path(cfg, "logs"), run_kind="finetune")
    meta = {
        "kind": "finetune",
        "base": base.name if base is not None and not fresh else None,
        "games": len(games),
        "positions": len(played),
        "mixed": len(mixed),
        "epochs": tc.epochs,
        "epochs_total": int(prev_meta.get("epochs_total", 0)) + tc.epochs,
        "final_loss": history[-1],
    }
    if stop_event is not None and stop_event.is_set():
        raise TrainingCancelled  # e.g. window closed after the last batch: save nothing
    path = save_training_checkpoint(model, cfg, meta)
    try:
        mark_trained(cfg, used, path.name, counts)
    except OSError:
        log.exception("checkpoint saved but the trained-games index could not be updated; "
                      "these games will be trained on again next time")
    return path


def promote_to_best(cfg: dict[str, Any], src: Path, meta: dict[str, Any] | None = None,
                    snapshot: tuple[ChessNet, dict[str, Any]] | None = None) -> Path:
    """Write checkpoint ``src`` (or an already-loaded ``snapshot`` of it) to models/best.pt,
    backing up the previous best.pt first."""
    models = get_path(cfg, "models")
    best = models / "best.pt"
    src = Path(src)
    if src.resolve() == best.resolve():
        raise ValueError("source is already best.pt")
    model, src_meta = snapshot if snapshot is not None else load_checkpoint(src)
    if best.is_file():
        backup = models / f"best_prev_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.pt"
        shutil.copy2(best, backup)
        log.info("backed up previous best.pt to %s", backup.name)
    save_checkpoint(model, best, src_meta | {"promoted_from": src_meta.get("file", src.name), **(meta or {})})
    log.info("promoted %s to best.pt", src.name)
    return best
