"""Training metrics as CSV, written live so ``python main.py watch`` can plot them from another process.

Each training run gets its own ``logs/run_<timestamp>_<kind>.csv``; ``logs/latest_run.txt`` names
the newest one. Rows are flushed as they are written. Metrics are best effort: any I/O error
logs one warning and turns the writer off, and training carries on.

Standard library only: no plotting code lives in training/.
"""
from __future__ import annotations

import csv
import datetime as dt
import logging
import os
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

FIELDS = ["timestamp", "epoch", "step", "row", "loss", "policy_loss", "value_loss", "lr"]
POINTER = "latest_run.txt"
ROW_INTERVAL = "interval"  # mean over the batches since the previous row
ROW_EPOCH = "epoch"        # mean over the whole epoch, written at its end


class MetricsWriter:
    """Appends one CSV row per call to ``write``; use as a context manager."""

    def __init__(self, logs_dir: Path, kind: str = "dataset") -> None:
        self.path: Path | None = None
        self._fh: Any = None
        self._writer: Any = None
        try:
            logs_dir = Path(logs_dir)
            logs_dir.mkdir(parents=True, exist_ok=True)
            stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            path = logs_dir / f"run_{stamp}_{kind}.csv"
            n = 1
            while path.exists():
                path = logs_dir / f"run_{stamp}_{kind}_{n}.csv"
                n += 1
            self._fh = path.open("x", newline="", encoding="utf-8")
            self.path = path
            self._writer = csv.writer(self._fh)
            self._writer.writerow(FIELDS)
            self._fh.flush()
        except OSError as exc:
            self._disable(exc)
            return
        try:
            _write_pointer(logs_dir, path.name)
        except OSError as exc:  # the run is still recorded; `watch --run <name>` can show it
            log.warning("could not update %s (%s); metrics still go to %s", POINTER, exc, path.name)

    @property
    def enabled(self) -> bool:
        return self._writer is not None

    def write(self, epoch: int, step: int, loss: float, policy: float, value: float, lr: float,
              row: str = ROW_INTERVAL) -> None:
        if self._writer is None:
            return
        try:
            self._writer.writerow([dt.datetime.now().isoformat(timespec="seconds"), epoch, step, row,
                                   f"{loss:.6f}", f"{policy:.6f}", f"{value:.6f}", f"{lr:.6g}"])
            self._fh.flush()
        except (OSError, ValueError) as exc:  # ValueError: write to a closed file
            self._disable(exc)

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
        self._fh = self._writer = None

    def _disable(self, exc: Exception) -> None:
        log.warning("training metrics disabled (%s); training continues", exc)
        self.close()

    def __enter__(self) -> "MetricsWriter":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _write_pointer(logs_dir: Path, name: str, attempts: int = 5, delay: float = 0.1) -> None:
    """Point ``latest_run.txt`` at ``name`` atomically (a text file, not a symlink: Windows-safe).

    On Windows the replace fails while another process (the watcher, antivirus) has the pointer
    open, so it is retried briefly."""
    tmp = logs_dir / f".{POINTER}.{os.getpid()}.tmp"
    try:
        tmp.write_text(name + "\n", encoding="utf-8")
        for i in range(attempts):
            try:
                os.replace(tmp, logs_dir / POINTER)
                return
            except PermissionError:
                if i == attempts - 1:
                    raise
                time.sleep(delay)
    finally:
        tmp.unlink(missing_ok=True)
