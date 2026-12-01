"""Two-headed residual CNN (policy + value), device selection, checkpoint save/load."""
from __future__ import annotations

import datetime as dt
import logging
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.encoding import NUM_PLANES, POLICY_SIZE

log = logging.getLogger(__name__)


def select_device(preference: str = "auto") -> torch.device:
    """'auto' picks cuda, then mps, then cpu. An unavailable explicit choice falls back to cpu."""
    pref = (preference or "auto").lower()
    if pref in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if pref in ("auto", "mps") and mps is not None and mps.is_available():
        return torch.device("mps")
    if pref not in ("auto", "cpu"):
        log.warning("device %r not available, using cpu", preference)
    return torch.device("cpu")


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class ChessNet(nn.Module):
    """Residual body with a policy head (POLICY_SIZE logits) and a value head (tanh, [-1, 1])."""

    def __init__(self, channels: int = 64, res_blocks: int = 6, policy_channels: int = 4,
                 value_hidden: int = 128) -> None:
        super().__init__()
        self.hparams: dict[str, int] = {
            "channels": channels, "res_blocks": res_blocks,
            "policy_channels": policy_channels, "value_hidden": value_hidden,
        }
        self.stem = nn.Sequential(
            nn.Conv2d(NUM_PLANES, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.body = nn.Sequential(*[ResidualBlock(channels) for _ in range(res_blocks)])
        self.policy_conv = nn.Sequential(
            nn.Conv2d(channels, policy_channels, 1, bias=False),
            nn.BatchNorm2d(policy_channels),
            nn.ReLU(inplace=True),
        )
        self.policy_fc = nn.Linear(policy_channels * 64, POLICY_SIZE)
        self.value_conv = nn.Sequential(
            nn.Conv2d(channels, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(inplace=True),
        )
        self.value_fc1 = nn.Linear(64, value_hidden)
        self.value_fc2 = nn.Linear(value_hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (N, NUM_PLANES, 8, 8) -> (policy logits (N, POLICY_SIZE), value (N,))."""
        h = self.body(self.stem(x))
        p = self.policy_fc(self.policy_conv(h).flatten(1))
        v = F.relu(self.value_fc1(self.value_conv(h).flatten(1)))
        v = torch.tanh(self.value_fc2(v)).squeeze(-1)
        return p, v


def masked_policy(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Softmax over legal moves only. ``mask`` is bool, same shape as ``logits``."""
    masked = logits.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(masked, dim=-1)
    return torch.nan_to_num(probs, nan=0.0)  # rows with no legal moves -> all zeros


def build_model(cfg: dict[str, Any]) -> ChessNet:
    m = cfg["model"]
    return ChessNet(int(m["channels"]), int(m["res_blocks"]), int(m["policy_channels"]),
                    int(m["value_hidden"]))


def save_checkpoint(model: ChessNet, path: Path, meta: dict[str, Any] | None = None) -> Path:
    """Save weights + architecture so the checkpoint can be loaded without the config."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "hparams": model.hparams,
        "meta": {"saved": dt.datetime.now().isoformat(timespec="seconds"), **(meta or {})},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    replace_with_retry(tmp, path)  # atomic on both Windows and POSIX
    return path


def replace_with_retry(src: Path, dst: Path, attempts: int = 5, delay: float = 0.2) -> None:
    """``os.replace`` that retries on PermissionError (Windows antivirus/indexer briefly locking files)."""
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(delay)


def load_checkpoint(path: Path, device: torch.device | None = None) -> tuple[ChessNet, dict[str, Any]]:
    """Load a checkpoint saved by :func:`save_checkpoint`. Returns (model in eval mode, meta)."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = ChessNet(**payload["hparams"])
    model.load_state_dict(payload["model_state"])
    model.to(device or torch.device("cpu"))
    model.eval()
    return model, payload.get("meta", {})
