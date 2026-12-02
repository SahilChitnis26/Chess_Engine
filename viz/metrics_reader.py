"""Read training metrics CSVs written by training/metrics.py, tolerating files still being written.

Standard library only, so the watcher never imports torch or the training code.
"""
from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from typing import Any

# Duplicated from training/metrics.py on purpose (importing it would pull in the training package);
# tests/test_viz.py checks the two stay identical.
FIELDS = ["timestamp", "epoch", "step", "row", "loss", "policy_loss", "value_loss", "lr"]
POINTER = "latest_run.txt"


def resolve_run(logs_dir: Path, run: str | None = None) -> Path | None:
    """The metrics file to show: ``run`` (a file name in ``logs_dir`` or a path), else the latest run.

    Returns None when there is no run yet."""
    logs_dir = Path(logs_dir)
    if run:
        p = Path(run)
        if p.exists() or p.is_absolute() or len(p.parts) > 1:
            return p
        return logs_dir / (run if run.endswith(".csv") else run + ".csv")
    try:
        name = (logs_dir / POINTER).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return logs_dir / name if name else None


def read_metrics(path: Path | None) -> list[dict[str, Any]]:
    """Parsed rows of a metrics file; [] if it doesn't exist (yet) or can't be read.

    A last line without its newline is still being written and is ignored; malformed rows are
    skipped. Loss values may be NaN (a diverged epoch)."""
    if path is None:
        return []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    if not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]  # drop the half-written last line
    rows: list[dict[str, Any]] = []
    reader = csv.reader(io.StringIO(text))
    header = next(reader, None)
    if header != FIELDS:
        return []
    for rec in reader:
        if len(rec) != len(FIELDS):
            continue
        r = dict(zip(FIELDS, rec))
        try:
            rows.append({
                "timestamp": r["timestamp"],
                "epoch": int(r["epoch"]),
                "step": int(r["step"]),
                "row": r["row"],
                "loss": float(r["loss"]),
                "policy_loss": float(r["policy_loss"]),
                "value_loss": float(r["value_loss"]),
                "lr": float(r["lr"]),
            })
        except ValueError:
            continue
    return rows


def finite(x: float) -> bool:
    return isinstance(x, float) and math.isfinite(x)
