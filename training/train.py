"""Training loop: policy cross-entropy + value MSE, Adam, checkpoints in models/."""
from __future__ import annotations

import datetime as dt
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from engine.config import get_path
from engine.model import ChessNet, build_model, load_checkpoint, save_checkpoint, select_device
from training.dataset import ShardDataset, find_pgns, prepare_dataset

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
        )


def compute_loss(model: ChessNet, x: torch.Tensor, policy: torch.Tensor, value: torch.Tensor,
                 value_weight: float = 1.0) -> tuple[torch.Tensor, float, float]:
    """Return (total loss tensor, policy loss, value loss)."""
    logits, v = model(x)
    p_loss = F.cross_entropy(logits, policy)
    v_loss = F.mse_loss(v, value)
    return p_loss + value_weight * v_loss, float(p_loss.item()), float(v_loss.item())


def train_epoch(model: ChessNet, loader: DataLoader, opt: torch.optim.Optimizer, device: torch.device,
                value_weight: float = 1.0, log_every: int = 100) -> dict[str, float]:
    """One pass over ``loader``; returns position-weighted mean losses."""
    model.train()
    sums = {"loss": 0.0, "policy": 0.0, "value": 0.0}
    seen = 0
    for i, (x, pol, val) in enumerate(loader, 1):
        x, pol, val = x.to(device), pol.to(device), val.to(device)
        loss, pl, vl = compute_loss(model, x, pol, val, value_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        n = x.shape[0]
        seen += n
        sums["loss"] += float(loss.item()) * n
        sums["policy"] += pl * n
        sums["value"] += vl * n
        if log_every and i % log_every == 0:
            log.info("  batch %d: loss %.4f (policy %.4f, value %.4f)", i, sums["loss"] / seen,
                     sums["policy"] / seen, sums["value"] / seen)
    if seen == 0:
        return {k: float("nan") for k in sums} | {"positions": 0.0}
    return {k: v / seen for k, v in sums.items()} | {"positions": float(seen)}


def fit(model: ChessNet, dataset: ShardDataset, tc: TrainConfig, device: torch.device) -> list[dict[str, float]]:
    """Train ``model`` in place for ``tc.epochs`` epochs; returns per-epoch loss dicts."""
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
    for epoch in range(tc.epochs):
        dataset.set_epoch(epoch)
        stats = train_epoch(model, loader, opt, device, tc.value_loss_weight, tc.log_every)
        if not math.isfinite(stats["loss"]):
            raise FloatingPointError(f"non-finite loss in epoch {epoch + 1}: {stats}")
        log.info("epoch %d/%d: loss %.4f (policy %.4f, value %.4f) on %d positions", epoch + 1,
                 tc.epochs, stats["loss"], stats["policy"], stats["value"], int(stats["positions"]))
        history.append(stats)
    model.eval()
    return history


def load_or_init(cfg: dict[str, Any], device: torch.device, fresh: bool = False) -> tuple[ChessNet, dict]:
    """Resume from models/latest.pt unless ``fresh`` (or it doesn't exist)."""
    latest = get_path(cfg, "models") / "latest.pt"
    if latest.is_file() and not fresh:
        model, meta = load_checkpoint(latest, device)
        wanted = build_model(cfg).hparams
        if model.hparams != wanted:
            log.warning("latest.pt architecture %s differs from config %s; keeping the checkpoint's",
                        model.hparams, wanted)
        log.info("resuming from %s", latest)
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
    history = fit(model, dataset, tc, device)
    meta = {
        "kind": "dataset",
        "epochs": tc.epochs,
        "epochs_total": int(prev_meta.get("epochs_total", 0)) + tc.epochs,
        "positions": dataset.num_positions,
        "sources": [p.name for p in pgns],
        "final_loss": history[-1],
    }
    return save_training_checkpoint(model, cfg, meta)
