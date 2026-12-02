"""viz/: the metrics reader, the watch chart and the model graph."""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pytest

from viz.metrics_reader import FIELDS, POINTER, read_metrics, resolve_run
from viz.watch import smooth

ROOT = Path(__file__).resolve().parent.parent
HEADER = ",".join(FIELDS) + "\n"


def row(epoch, step, loss, kind="interval"):
    return f"2026-12-01T12:00:00,{epoch},{step},{kind},{loss},{loss * 0.7},{loss * 0.3},0.001\n"


def make_run(logs: Path, name: str, text: str, point=True) -> Path:
    logs.mkdir(parents=True, exist_ok=True)
    p = logs / name
    p.write_text(text, encoding="utf-8")
    if point:
        (logs / POINTER).write_text(name + "\n", encoding="utf-8")
    return p


# ------------------------------------------------------------- reader
def test_missing_file_and_missing_pointer(tmp_path):
    assert resolve_run(tmp_path / "logs") is None
    assert read_metrics(None) == []
    assert read_metrics(tmp_path / "nope.csv") == []


def test_pointer_to_missing_file_waits(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / POINTER).write_text("run_x.csv\n")
    assert read_metrics(resolve_run(logs)) == []


@pytest.mark.parametrize("text", ["", HEADER, HEADER[:20]])
def test_empty_header_only_and_half_header(tmp_path, text):
    assert read_metrics(make_run(tmp_path, "r.csv", text)) == []


def test_half_written_last_line_is_ignored(tmp_path):
    full = HEADER + row(1, 1, 3.0) + row(1, 2, 2.5)
    half = row(1, 3, 2.0)[:25]  # writer caught mid-line
    rows = read_metrics(make_run(tmp_path, "r.csv", full + half))
    assert [r["step"] for r in rows] == [1, 2]
    # once the line is complete it shows up
    rows = read_metrics(make_run(tmp_path, "r.csv", full + row(1, 3, 2.0)))
    assert [r["step"] for r in rows] == [1, 2, 3] and rows[-1]["loss"] == 2.0


def test_malformed_rows_skipped_and_nan_kept(tmp_path):
    text = HEADER + row(1, 1, 3.0) + "garbage\n" + "x,1,2,interval,a,b,c,d\n" + row(1, 2, float("nan"))
    rows = read_metrics(make_run(tmp_path, "r.csv", text))
    assert [r["step"] for r in rows] == [1, 2] and math.isnan(rows[1]["loss"])


def test_wrong_header_is_not_parsed(tmp_path):
    assert read_metrics(make_run(tmp_path, "r.csv", "a,b,c\n1,2,3\n")) == []


def test_new_run_switches_via_pointer_and_explicit_run(tmp_path):
    logs = tmp_path / "logs"
    first = make_run(logs, "run_1.csv", HEADER + row(1, 1, 3.0))
    assert resolve_run(logs) == first
    second = make_run(logs, "run_2.csv", HEADER)
    assert resolve_run(logs) == second and read_metrics(second) == []
    assert resolve_run(logs, "run_1") == first and resolve_run(logs, "run_1.csv") == first
    assert resolve_run(logs, str(first)) == first


def test_reader_matches_real_writer_output(tmp_path):
    from training.metrics import MetricsWriter
    with MetricsWriter(tmp_path / "logs", "finetune") as w:
        w.write(1, 10, 2.5, 2.0, 0.5, 1e-4)
        rows = read_metrics(resolve_run(tmp_path / "logs"))  # readable while still open
    assert rows == [{"timestamp": rows[0]["timestamp"], "epoch": 1, "step": 10, "row": "interval",
                     "loss": 2.5, "policy_loss": 2.0, "value_loss": 0.5, "lr": 1e-4}]


# ------------------------------------------------------------- chart
def test_smooth():
    assert smooth([]) == []
    assert smooth([2.0, 2.0, 2.0]) == pytest.approx([2.0, 2.0, 2.0])  # bias-corrected: no ramp from 0
    out = smooth([1.0, float("nan"), 3.0], alpha=0.5)
    assert out[0] == 1.0 and math.isnan(out[1]) and 1.0 < out[2] < 3.0


def test_watch_save_writes_png(tmp_path):
    from viz.watch import run_watch
    logs = tmp_path / "logs"
    text = HEADER + "".join(row(1, s, 3.0 - s * 0.1) for s in range(1, 6)) + row(1, 5, 2.6, "epoch")
    text += "".join(row(2, s, 2.5 - s * 0.05) for s in range(6, 11)) + row(2, 10, 2.2, "epoch")
    make_run(logs, "run_a.csv", text)
    out = tmp_path / "chart.png"
    assert run_watch(logs, save=out) == 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_watch_save_with_no_run_yet(tmp_path):
    from viz.watch import run_watch
    out = tmp_path / "empty.png"
    assert run_watch(tmp_path / "logs", save=out) == 0 and out.exists()


def test_watch_epoch_only_rows(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from viz.watch import draw
    fig, _ = plt.subplots(3, 1)
    draw(fig, read_metrics(make_run(tmp_path, "r.csv", HEADER + row(1, 5, 2.0, "epoch"))), "t")
    assert len(fig.axes[0].lines) >= 2  # raw + smoothed (+ epoch marker)
    plt.close(fig)


def test_watch_never_imports_torch_or_training():
    code = ("import sys; import main; from viz import watch, metrics_reader; "
            "assert 'torch' not in sys.modules, 'torch'; "
            "assert not any(m.startswith('training') for m in sys.modules), 'training'")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def test_watch_cli_flags():
    from main import build_parser
    a = build_parser().parse_args(["watch", "--run", "run_x", "--save", "c.png", "--interval", "1.5"])
    assert (a.run, a.save, a.interval) == ("run_x", "c.png", 1.5)
    with pytest.raises(SystemExit):
        build_parser().parse_args(["watch", "--interval", "0"])


# ------------------------------------------------------------- model graph
def test_viz_model_without_graphviz_prints_install_steps(cfg, tmp_path, monkeypatch, capsys):
    import viz.model_graph as mg
    monkeypatch.setattr(mg.shutil, "which", lambda name: None)
    assert mg.render_model_graph(cfg, tmp_path / "g", "png") == 2
    out = capsys.readouterr().out
    assert "brew install graphviz" in out and "Windows" in out and "PATH" in out
    assert not list(tmp_path.glob("g*"))


def test_viz_model_rejects_bad_format(cfg, tmp_path, capsys):
    from viz.model_graph import render_model_graph
    assert render_model_graph(cfg, tmp_path / "g", "jpg") == 2


def test_viz_model_renders_graph(cfg, tmp_path):
    from viz.model_graph import ensure_distutils_shim, graphviz_available, remove_distutils_shim, render_model_graph
    added = ensure_distutils_shim()
    try:
        pytest.importorskip("torchviz")
    finally:
        remove_distutils_shim(added)
    if not graphviz_available():
        pytest.skip("Graphviz `dot` not installed")
    cfg["model"].update({"channels": 8, "res_blocks": 1})
    for fmt, magic in (("png", b"\x89PNG"), ("svg", b"<?xml")):
        assert render_model_graph(cfg, tmp_path / "graph", fmt) == 0
        out = tmp_path / f"graph.{fmt}"
        assert out.read_bytes()[:len(magic)] == magic
        assert not (tmp_path / "graph").exists()  # dot source cleaned up
    assert "value" in (tmp_path / "graph.svg").read_text()


def test_viz_model_cli(cfg):
    from main import build_parser
    a = build_parser().parse_args(["viz-model", "--format", "svg", "--out", "x"])
    assert (a.format, a.out) == ("svg", "x")


def test_distutils_shim_compares_versions_and_is_removed():
    import importlib.util
    from viz.model_graph import _LooseVersion, ensure_distutils_shim, remove_distutils_shim
    real = importlib.util.find_spec("distutils") is not None
    added = ensure_distutils_shim()
    from distutils.version import LooseVersion
    assert not LooseVersion("2.15.0") < LooseVersion("1.9")
    a, b = _LooseVersion("1.8.1+cpu"), _LooseVersion("1.9")
    assert a < b and b > a and b >= a and a <= b and a != b and str(b) == "1.9" and len({a, b}) == 2
    remove_distutils_shim(added)
    if not real:
        assert "distutils" not in sys.modules and "distutils.version" not in sys.modules
        with pytest.raises(ImportError):
            import distutils  # noqa: F401



def test_watch_title_shows_smoothed_value_not_last_outlier(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from viz.watch import draw
    text = HEADER + "".join(row(1, s, 1.0) for s in range(1, 30)) + row(1, 30, 0.01)  # outlier last
    fig, _ = plt.subplots(3, 1)
    draw(fig, read_metrics(make_run(tmp_path, "r.csv", text)), "t")
    title = fig.axes[0].get_title(loc="right")
    assert "(smoothed)" in title and float(title.split(":")[1].split()[0]) > 0.8
    plt.close(fig)


def test_watch_title_includes_last_epoch_mean(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from viz.watch import draw
    text = HEADER + "".join(row(1, s, 9.0 - s) for s in range(1, 6)) + row(1, 5, 6.17, "epoch")
    fig, _ = plt.subplots(3, 1)
    draw(fig, read_metrics(make_run(tmp_path, "r.csv", text)), "t")
    assert "epoch 1 mean 6.1700" in fig.axes[0].get_title(loc="right")
    plt.close(fig)


def test_watch_window_mode_refuses_without_display(tmp_path, capsys):
    import matplotlib
    matplotlib.use("Agg")
    from viz.watch import run_watch
    assert run_watch(tmp_path / "logs") == 2
    assert "--save" in capsys.readouterr().out
