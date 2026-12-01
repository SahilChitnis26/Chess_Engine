"""Load config.yaml, merged with the optional per-machine config.local.yaml."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

_cache: dict[str, Any] | None = None


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data or {}


def load_config(root: Path | None = None, reload: bool = False) -> dict[str, Any]:
    """Return the merged configuration dict (cached after the first call)."""
    global _cache
    if _cache is not None and not reload and root is None:
        return copy.deepcopy(_cache)
    root = root or PROJECT_ROOT
    cfg = _deep_merge(_read_yaml(root / "config.yaml"), _read_yaml(root / "config.local.yaml"))
    if root == PROJECT_ROOT:
        _cache = cfg
    return copy.deepcopy(cfg)


def project_path(relative: str | Path) -> Path:
    """Resolve a config path (relative to the project root) to an absolute Path."""
    p = Path(relative).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def get_path(cfg: dict[str, Any], key: str) -> Path:
    """Return ``cfg['paths'][key]`` as an absolute Path."""
    return project_path(cfg["paths"][key])


def resolve_model_path(cfg: dict[str, Any], model: str | None) -> Path | None:
    """'material' -> None; 'auto' -> models/best.pt if it exists, else None (material);
    'latest' -> models/latest.pt; anything else is a checkpoint path.

    Only a promoted model (best.pt) is used automatically: a freshly trained latest.pt has to
    beat the current best (or the material engine) in `main.py evaluate` first.
    """
    model = (model or "auto").strip()
    if model.lower() == "material":
        return None
    models = get_path(cfg, "models")
    if model.lower() == "auto":
        best = models / "best.pt"
        return best if best.is_file() else None
    if model.lower() == "latest":
        return models / "latest.pt"
    return project_path(model)
