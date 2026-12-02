"""Shared pytest fixtures."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from engine.config import load_config  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture
def cfg(tmp_path: Path) -> dict:
    """Config with every writable path redirected into a temp dir."""
    c = load_config()
    c["paths"]["played_games"] = str(tmp_path / "played_games")
    c["paths"]["cache"] = str(tmp_path / "cache")
    c["paths"]["analysis_cache"] = str(tmp_path / "cache" / "analysis")
    c["paths"]["trained_index"] = str(tmp_path / "cache" / "trained_index.json")
    c["paths"]["models"] = str(tmp_path / "models")
    c["paths"]["datasets"] = str(tmp_path / "datasets")
    c["paths"]["logs"] = str(tmp_path / "logs")
    c["engine"]["model"] = "material"
    c["analysis"]["stockfish_path"] = None
    c["analysis"]["backend"] = "own"
    return c
