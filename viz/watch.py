"""``python main.py watch``: live chart of training losses, read from the metrics CSV.

Run training in one terminal and this in another. Every few seconds it re-reads the latest run
(or the one given with ``--run``) and redraws total, policy and value loss against the training
step: raw interval values as faint points, a smoothed line on top, and a dashed line at the end
of each epoch. It only reads files; it never imports torch or the training code.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Sequence

from viz.metrics_reader import finite, read_metrics, resolve_run

log = logging.getLogger(__name__)

SERIES = [("loss", "Total loss"), ("policy_loss", "Policy loss"), ("value_loss", "Value loss")]


def smooth(values: Sequence[float], alpha: float = 0.9) -> list[float]:
    """Bias-corrected exponential moving average (as TensorBoard draws it); NaNs are skipped
    and stay NaN in the output."""
    out: list[float] = []
    avg, weight = 0.0, 0.0
    for v in values:
        if not (isinstance(v, (int, float)) and math.isfinite(v)):
            out.append(float("nan"))
            continue
        avg = alpha * avg + (1 - alpha) * v
        weight = alpha * weight + (1 - alpha)
        out.append(avg / weight)
    return out


def draw(fig: Any, rows: list[dict[str, Any]], title: str, alpha: float = 0.9) -> None:
    """Redraw ``fig`` (3 stacked axes) from parsed metric rows."""
    axes = fig.axes
    interval = [r for r in rows if r["row"] == "interval"]
    epochs = [r for r in rows if r["row"] == "epoch"]
    points = interval or epochs  # with metrics_every_batches: 0 only epoch rows exist
    for ax, (key, label) in zip(axes, SERIES):
        ax.clear()
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        if not points:
            continue
        xs = [r["step"] for r in points]
        ys = [r[key] for r in points]
        sm = smooth(ys, alpha)
        ax.plot(xs, ys, ".", color="tab:blue", alpha=0.25, markersize=3, label="raw")
        ax.plot(xs, sm, "-", color="tab:blue", linewidth=1.6, label="smoothed")
        for r in epochs:
            ax.axvline(r["step"], color="gray", linestyle="--", linewidth=0.8)
        # the smoothed value: a single raw point (e.g. an epoch's small last batch) can be far off
        # the EMA lags on short runs, so the last epoch's mean is shown too when there is one
        finite_sm = [y for y in sm if finite(y)]
        parts = [f"{finite_sm[-1]:.4f} (smoothed)"] if finite_sm else []
        if epochs and finite(epochs[-1][key]):
            parts.append(f"epoch {epochs[-1]['epoch']} mean {epochs[-1][key]:.4f}")
        if parts:
            ax.set_title(f"{label}: " + ", ".join(parts), fontsize=9, loc="right")
    if points:
        axes[0].legend(loc="upper right", fontsize=8)
        last = points[-1]
        status = f"epoch {last['epoch']}, step {last['step']}, lr {last['lr']:g}"
    else:
        axes[1].text(0.5, 0.5, "waiting for data...", ha="center", va="center",
                     transform=axes[1].transAxes, color="gray")
        status = "no rows yet"
    axes[-1].set_xlabel("training step (batches)")
    fig.suptitle(f"{title}\n{status}", fontsize=10)


def run_watch(logs_dir: Path, run: str | None = None, interval: float = 3.0, save: Path | None = None,
              alpha: float = 0.9) -> int:
    """Show the live chart (or, with ``save``, write one PNG and exit). Returns an exit code."""
    import matplotlib

    if save is not None:
        matplotlib.use("Agg")  # no window needed; must happen before pyplot is imported
    import matplotlib.pyplot as plt

    fig, _ = plt.subplots(3, 1, sharex=True, figsize=(9, 8))
    if save is not None:
        path = resolve_run(logs_dir, run)
        rows = read_metrics(path)
        draw(fig, rows, path.name if path else "no training run yet", alpha)
        save = Path(save)
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=110)
        plt.close(fig)
        print(f"saved {save} ({len(rows)} rows from {path.name if path else 'no run'})")
        return 0

    if matplotlib.get_backend().lower() == "agg":  # no display / GUI toolkit: a window can't open
        plt.close(fig)
        print("matplotlib can't open a window here (non-interactive backend). "
              "Use `python main.py watch --save chart.png` instead.")
        return 2
    plt.ion()
    shown = None
    print(f"watching {Path(logs_dir) if run is None else run} (close the window or Ctrl+C to stop)")
    try:
        while True:
            path = resolve_run(logs_dir, run)  # re-read every tick: a new run takes over the chart
            if path != shown:
                print(f"showing {path.name if path else 'nothing yet (waiting for a training run)'}")
                shown = path
            rows = read_metrics(path)
            draw(fig, rows, path.name if path else "waiting for a training run", alpha)
            fig.canvas.draw_idle()
            plt.pause(interval)
            if not plt.fignum_exists(fig.number):
                break
    except KeyboardInterrupt:
        pass
    plt.close("all")
    return 0
