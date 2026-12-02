"""``python main.py viz-model``: render the network's computation graph with torchviz.

torchviz draws through the Graphviz ``dot`` program, which is a system install (not a pip
package). Without it this prints install steps instead of crashing.
"""
from __future__ import annotations

import functools
import re
import shutil
import sys
import types
from pathlib import Path
from typing import Any

GRAPHVIZ_HELP = """Graphviz (the `dot` program) is not installed or not on PATH; torchviz needs it to draw the graph.

  Mac:      brew install graphviz
  Windows:  1. Download and run the installer from https://graphviz.org/download/
            2. Add its bin folder (usually C:\\Program Files\\Graphviz\\bin) to PATH
               (Settings > System > About > Advanced system settings > Environment Variables)
            3. Open a new terminal and check with:  dot -V
"""

TORCHVIZ_HELP = "torchviz is not installed. Run:  pip install -r requirements.txt"


@functools.total_ordering
class _LooseVersion:
    """Minimal stand-in for ``distutils.version.LooseVersion`` (numeric parts only)."""

    def __init__(self, v: str) -> None:
        self.vstring = str(v)
        self.parts = tuple(int(n) for n in re.findall(r"\d+", self.vstring))

    def __str__(self) -> str:
        return self.vstring

    def __hash__(self) -> int:
        return hash(self.parts)

    def __lt__(self, other: "_LooseVersion") -> bool:
        return self.parts < other.parts

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _LooseVersion) and self.parts == other.parts


def ensure_distutils_shim() -> list[str]:
    """torchviz 0.0.3 (the latest release) does ``from distutils.version import LooseVersion``,
    but distutils was removed in Python 3.12. Register a tiny replacement if it's missing.

    Returns the module names it added, for ``remove_distutils_shim`` once torchviz is imported."""
    try:
        import distutils.version  # noqa: F401
        return []
    except ImportError:
        pass
    added = []
    pkg = sys.modules.get("distutils")
    if pkg is None:
        pkg = types.ModuleType("distutils")
        pkg.__path__ = []  # type: ignore[attr-defined]  # a package, so other submodules fail normally
        sys.modules["distutils"] = pkg
        added.append("distutils")
    mod = types.ModuleType("distutils.version")
    mod.LooseVersion = _LooseVersion  # type: ignore[attr-defined]
    pkg.version = mod  # type: ignore[attr-defined]
    sys.modules["distutils.version"] = mod
    added.append("distutils.version")
    return added


def remove_distutils_shim(added: list[str]) -> None:
    """Unregister the shim so later imports of distutils behave as without it."""
    for name in reversed(added):
        sys.modules.pop(name, None)
    if "distutils" not in added and "distutils.version" in added and "distutils" in sys.modules:
        sys.modules["distutils"].__dict__.pop("version", None)


def graphviz_available() -> bool:
    return shutil.which("dot") is not None


def render_model_graph(cfg: dict[str, Any], out: Path, fmt: str = "png") -> int:
    """Build the model from ``cfg``, run the encoded start position through it and render both
    outputs' graph to ``out`` (suffix replaced by ``fmt``). Returns an exit code."""
    if fmt not in ("png", "svg"):
        print(f"unsupported format {fmt!r} (use png or svg)")
        return 2
    if not graphviz_available():
        print(GRAPHVIZ_HELP)
        return 2
    added = ensure_distutils_shim()
    try:
        import graphviz
        from torchviz import make_dot
    except ImportError as exc:
        print(f"{TORCHVIZ_HELP}\n({exc})")
        return 2
    finally:
        remove_distutils_shim(added)  # torchviz has bound LooseVersion already
    import chess
    import torch

    from engine.encoding import encode_board
    from engine.model import build_model

    model = build_model(cfg)
    model.eval()  # BatchNorm with a batch of one
    x = torch.from_numpy(encode_board(chess.Board())).unsqueeze(0)
    policy, value = model(x)  # gradients stay on: torchviz follows the autograd graph
    dot = make_dot((policy, value), params=dict(model.named_parameters()))
    dot.attr(label=f"ChessNet {model.hparams}\noutputs: policy logits {tuple(policy.shape)}, "
                   f"value {tuple(value.shape)}", labelloc="t")
    out = Path(out).with_suffix("." + fmt)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        written = dot.render(str(out.with_suffix("")), format=fmt, cleanup=True)
    except graphviz.ExecutableNotFound:
        print(GRAPHVIZ_HELP)
        return 2
    print(f"saved {Path(written)}")
    return 0
