"""Neural-network leaf evaluator for the search, plus checkpoint resolution and caching."""
from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Sequence

import chess
import chess.polyglot
import numpy as np
import torch

from engine.config import resolve_model_path  # noqa: F401 - re-exported
from engine.encoding import encode_board, legal_move_mask, move_to_index
from engine.model import ChessNet, build_model, load_checkpoint, masked_policy, select_device
from engine.search import Priors

log = logging.getLogger(__name__)

_MODEL_CACHE: dict[tuple, tuple[ChessNet, threading.Lock]] = {}
_MODEL_CACHE_LOCK = threading.Lock()


class NetworkEvaluator:
    """Batched value/policy evaluation with an LRU cache keyed by (Zobrist hash, halfmove clock)."""

    def __init__(self, net: ChessNet, device: torch.device, quiescence_depth: int = 0,
                 cache_size: int = 50_000, label: str = "", lock: threading.Lock | None = None) -> None:
        self.net = net
        self.device = device
        self.quiescence_depth = quiescence_depth
        self.cache_size = cache_size
        self.name = f"network ({label})" if label else "network"
        self._lock = lock or threading.Lock()
        self._cache: OrderedDict[tuple[int, int], tuple[float, Priors | None]] = OrderedDict()

    @staticmethod
    def _key(board: chess.Board) -> tuple[int, int]:
        return chess.polyglot.zobrist_hash(board), min(board.halfmove_clock, 100)

    def evaluate_batch(self, boards: Sequence[chess.Board],
                       need_priors: bool = True) -> list[tuple[float, Priors | None]]:
        results: list[tuple[float, Priors | None] | None] = [None] * len(boards)
        misses: list[int] = []
        for i, b in enumerate(boards):
            hit = self._cache.get(self._key(b))
            if hit is not None and (hit[1] is not None or not need_priors):
                self._cache.move_to_end(self._key(b))
                results[i] = hit
            else:
                misses.append(i)
        if misses:
            x = torch.from_numpy(np.stack([encode_board(boards[i]) for i in misses]))
            logits, values = self._forward(x)
            values = torch.nan_to_num(values).clamp(-1.0, 1.0)
            probs = None
            if need_priors:
                masks = torch.from_numpy(np.stack([legal_move_mask(boards[i]) for i in misses]))
                probs = masked_policy(logits, masks).numpy()
            for row, i in enumerate(misses):
                b = boards[i]
                priors: Priors | None = None
                if probs is not None:
                    priors = {m: float(probs[row, move_to_index(m, b.turn)]) for m in b.legal_moves}
                entry = (float(values[row]), priors)
                results[i] = entry
                self._store(self._key(b), entry)
        return [r for r in results if r is not None]

    def _forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the net; if the accelerator fails at runtime, move to CPU once and retry."""
        with self._lock, torch.inference_mode():
            try:
                logits, values = self.net(x.to(self.device))
            except RuntimeError:
                if self.device.type == "cpu":
                    raise
                log.warning("inference on %s failed; switching to cpu", self.device, exc_info=True)
                self.device = torch.device("cpu")
                self.net.to(self.device)
                logits, values = self.net(x)
            return logits.float().cpu(), values.float().cpu()

    def _store(self, key: tuple[int, int], entry: tuple[float, Priors | None]) -> None:
        if self.cache_size <= 0:
            return
        self._cache[key] = entry
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)


def _load_model(path: Path, device: torch.device) -> tuple[ChessNet, threading.Lock]:
    """Load (or reuse) a checkpoint on ``device`` and sanity-check one forward pass."""
    st = path.stat()
    key = (str(path.resolve()), st.st_mtime_ns, st.st_size, str(device))
    with _MODEL_CACHE_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        for old in [k for k in _MODEL_CACHE if k[0] == key[0] and k[3] == key[3]]:
            del _MODEL_CACHE[old]  # superseded version of the same checkpoint (engines holding it keep working)
        net, _ = load_checkpoint(path, device)
        with torch.inference_mode():
            p, v = net(torch.from_numpy(encode_board(chess.Board())).unsqueeze(0).to(device))
        if not (torch.isfinite(p).all() and torch.isfinite(v).all()):
            raise ValueError(f"{path.name} produces non-finite outputs")
        entry = (net, threading.Lock())
        _MODEL_CACHE[key] = entry
        return entry


def load_network_evaluator(cfg: dict[str, Any], path: Path) -> NetworkEvaluator:
    """Build a NetworkEvaluator for checkpoint ``path`` (raises on missing/corrupt files)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    eng = cfg.get("engine", {})
    device = select_device(eng.get("device") or cfg.get("device", "auto"))
    try:
        net, lock = _load_model(path, device)
    except Exception:
        if device.type == "cpu":
            raise
        log.warning("loading %s on %s failed; retrying on cpu", path.name, device, exc_info=True)
        device = torch.device("cpu")
        net, lock = _load_model(path, device)
    wanted = build_model(cfg).hparams if "model" in cfg else None
    if wanted is not None and net.hparams != wanted:
        log.info("%s architecture %s differs from config %s; using the checkpoint's", path.name,
                 net.hparams, wanted)
    return NetworkEvaluator(net, device, int(cfg["search"].get("network_quiescence_depth", 0)),
                            int(eng.get("eval_cache_size", 50_000)), label=path.name, lock=lock)
