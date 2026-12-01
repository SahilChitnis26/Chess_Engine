"""PGN streaming, position extraction, .npz shard caching and a batched PyTorch dataset.

Storage format: planes 0-17 of :func:`engine.encoding.encode_board` are all 0/1, so they are
bit-packed (18 * 64 bits = 144 bytes); plane 18 (halfmove clock / 100) is stored as the raw
clock in a uint8 (capped at 100). Unpacking reproduces ``encode_board`` exactly.
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import chess
import chess.pgn
import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from engine.config import get_path
from engine.encoding import NUM_PLANES, encode_board, move_to_index

log = logging.getLogger(__name__)
_MANIFEST_CACHE: dict[tuple[str, int], dict[str, Any]] = {}

ENCODING_VERSION = 1           # bump whenever encoding.py changes -> invalidates caches
BIT_PLANES = NUM_PLANES - 1    # planes 0..17 are binary
PACKED_BYTES = BIT_PLANES * 64 // 8  # 144
_PACK_BLOCK = 1000             # positions encoded as float32 before being bit-packed
_STANDARD_VARIANTS = {"standard", "chess", "from position"}
_RESULT_WHITE_VALUE = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}


# ===================================================================== options
@dataclass(frozen=True)
class ParseOptions:
    """Filters applied while turning PGN games into positions."""

    min_elo: int = 0
    skip_plies: int = 0
    max_games: int | None = None

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "ParseOptions":
        t = cfg["training"]
        mg = t.get("max_games")
        return cls(int(t.get("min_elo") or 0), int(t.get("skip_opening_moves") or 0),
                   int(mg) if mg is not None else None)


# ============================================================= packed arrays
@dataclass
class PackedArrays:
    """A set of positions in compact form."""

    bits: np.ndarray      # (N, 144) uint8
    halfmove: np.ndarray  # (N,) uint8
    policy: np.ndarray    # (N,) int16
    value: np.ndarray     # (N,) int8

    def __len__(self) -> int:
        return int(self.value.shape[0])

    @staticmethod
    def empty() -> "PackedArrays":
        return PackedArrays(np.zeros((0, PACKED_BYTES), np.uint8), np.zeros(0, np.uint8),
                            np.zeros(0, np.int16), np.zeros(0, np.int8))

    @staticmethod
    def concat(parts: Sequence["PackedArrays"]) -> "PackedArrays":
        parts = [p for p in parts if len(p)]
        if not parts:
            return PackedArrays.empty()
        return PackedArrays(np.concatenate([p.bits for p in parts]),
                            np.concatenate([p.halfmove for p in parts]),
                            np.concatenate([p.policy for p in parts]),
                            np.concatenate([p.value for p in parts]))

    def subset(self, idx: np.ndarray) -> "PackedArrays":
        return PackedArrays(self.bits[idx], self.halfmove[idx], self.policy[idx], self.value[idx])

    def save(self, path: Path) -> None:
        with Path(path).open("wb") as fh:
            np.savez(fh, bits=self.bits, halfmove=self.halfmove, policy=self.policy, value=self.value)

    @staticmethod
    def load(path: Path) -> "PackedArrays":
        with np.load(Path(path)) as z:
            return PackedArrays(z["bits"], z["halfmove"], z["policy"], z["value"])


def pack_planes(planes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 19, 8, 8) float planes -> (bits (N, 144) uint8, halfmove (N,) uint8)."""
    planes = np.asarray(planes)
    if planes.ndim == 3:
        planes = planes[None]
    n = planes.shape[0]
    bits = np.packbits(planes[:, :BIT_PLANES].reshape(n, -1).astype(np.uint8), axis=1)
    halfmove = np.rint(planes[:, BIT_PLANES, 0, 0] * 100).astype(np.uint8)
    return bits, halfmove


def unpack_planes(bits: np.ndarray, halfmove: np.ndarray) -> np.ndarray:
    """Inverse of :func:`pack_planes`: float32 array (N, 19, 8, 8)."""
    n = bits.shape[0]
    out = np.empty((n, NUM_PLANES, 8, 8), dtype=np.float32)
    out[:, :BIT_PLANES] = np.unpackbits(bits, axis=1)[:, : BIT_PLANES * 64].reshape(n, BIT_PLANES, 8, 8)
    out[:, BIT_PLANES] = (halfmove.astype(np.float32) / 100.0)[:, None, None]
    return out


# ================================================================= PGN parsing
def _elo(headers: chess.pgn.Headers, key: str) -> int | None:
    try:
        return int(headers.get(key, ""))
    except ValueError:
        return None


def _headers_ok(headers: chess.pgn.Headers, opts: ParseOptions) -> bool:
    if headers.get("Result") not in _RESULT_WHITE_VALUE:
        return False
    if headers.get("Variant", "Standard").strip().lower() not in _STANDARD_VARIANTS:
        return False
    if opts.min_elo > 0:
        for key in ("WhiteElo", "BlackElo"):
            elo = _elo(headers, key)
            if elo is not None and elo < opts.min_elo:
                return False
    return True


class ParseStats:
    """Counts of accepted/skipped games (for logging and tests)."""

    def __init__(self) -> None:
        self.accepted = 0
        self.skipped_headers = 0
        self.skipped_errors = 0
        self.skipped_empty = 0

    def as_dict(self) -> dict[str, int]:
        return dict(vars(self))


def iter_games(path: Path, opts: ParseOptions, stats: ParseStats | None = None,
               log_every: int = 1000) -> Iterator[chess.pgn.Game]:
    """Stream games from a PGN file that pass the filters (never loads the whole file)."""
    stats = stats or ParseStats()
    path = Path(path)
    if path.suffix.lower() != ".pgn":
        log.warning("skipping %s: only plain .pgn files are supported", path)
        return
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        while opts.max_games is None or stats.accepted < opts.max_games:
            offset = fh.tell()
            headers = chess.pgn.read_headers(fh)
            if headers is None:
                break
            if not _headers_ok(headers, opts):
                stats.skipped_headers += 1
                continue
            fh.seek(offset)
            game = chess.pgn.read_game(fh)
            if game is None:
                break
            if game.errors:
                stats.skipped_errors += 1
                log.debug("skipping game with parse errors: %s", game.errors[0])
                continue
            if game.board().chess960:
                stats.skipped_headers += 1
                continue
            if game.next() is None:
                stats.skipped_empty += 1
                continue
            if any(not m for m in game.mainline_moves()):  # null moves ("--")
                stats.skipped_errors += 1
                continue
            stats.accepted += 1
            if log_every and stats.accepted % log_every == 0:
                log.info("%s: %d games read", path.name, stats.accepted)
            yield game


def game_positions(game: chess.pgn.Game, skip_plies: int = 0) -> Iterator[tuple[np.ndarray, int, int]]:
    """Yield (planes, policy index, value target) for each move of ``game``.

    The value target is the final result from the side to move's perspective (+1/0/-1).
    """
    white_value = _RESULT_WHITE_VALUE[game.headers.get("Result", "*")]
    board = game.board()
    for ply, move in enumerate(game.mainline_moves()):
        if ply >= skip_plies:
            value = white_value if board.turn == chess.WHITE else -white_value
            yield encode_board(board), move_to_index(move, board.turn), value
        board.push(move)


def positions_from_games(games: Iterable[chess.pgn.Game], opts: ParseOptions) -> PackedArrays:
    """Convert games into an in-memory PackedArrays (used for small sets, e.g. played games)."""
    planes, pol, val = [], [], []
    for game in games:
        for p, i, v in game_positions(game, opts.skip_plies):
            planes.append(p)
            pol.append(i)
            val.append(v)
    if not planes:
        return PackedArrays.empty()
    bits, hm = pack_planes(np.stack(planes))
    return PackedArrays(bits, hm, np.asarray(pol, np.int16), np.asarray(val, np.int8))


# ===================================================================== caching
def cache_key(path: Path, opts: ParseOptions) -> str:
    """Hash of the file identity + filters + encoding version."""
    path = Path(path).resolve()
    st = path.stat()
    ident = json.dumps([str(path), st.st_size, st.st_mtime_ns, opts.min_elo, opts.skip_plies,
                        opts.max_games, ENCODING_VERSION])
    return f"{path.stem}_{hashlib.sha1(ident.encode()).hexdigest()[:16]}"


def build_cache(path: Path, opts: ParseOptions, cache_root: Path, shard_size: int,
                force: bool = False, log_every: int = 1000) -> list[Path]:
    """Parse ``path`` into .npz shards under ``cache_root/<key>/`` (reused if already built)."""
    final = Path(cache_root) / cache_key(path, opts)
    manifest = final / "manifest.json"
    if manifest.is_file() and not force:
        return shards_from_manifest(manifest)
    if final.exists():
        shutil.rmtree(final)  # incomplete or forced rebuild
    tmp = final.with_name(final.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    stats = ParseStats()
    shards: list[dict[str, Any]] = []
    packed: list[PackedArrays] = []   # packed blocks waiting to form a shard
    packed_n = 0
    block: list[tuple[np.ndarray, int, int]] = []

    def pack_block() -> None:
        nonlocal packed_n
        if block:
            bits, hm = pack_planes(np.stack([b[0] for b in block]))
            packed.append(PackedArrays(bits, hm, np.asarray([b[1] for b in block], np.int16),
                                       np.asarray([b[2] for b in block], np.int8)))
            packed_n += len(block)
            block.clear()

    def flush() -> None:
        nonlocal packed_n
        pack_block()
        if not packed_n:
            return
        arr = PackedArrays.concat(packed)
        name = f"shard_{len(shards):05d}.npz"
        arr.save(tmp / name)
        shards.append({"file": name, "positions": len(arr)})
        packed.clear()
        packed_n = 0

    for game in iter_games(path, opts, stats, log_every):
        for row in game_positions(game, opts.skip_plies):
            block.append(row)
            if len(block) >= _PACK_BLOCK:
                pack_block()
            if packed_n + len(block) >= shard_size:
                flush()
    flush()
    src_stat = Path(path).stat()
    info = {"source": str(Path(path).resolve()), "source_size": src_stat.st_size,
            "source_mtime_ns": src_stat.st_mtime_ns, "encoding_version": ENCODING_VERSION,
            "options": asdict(opts),
            "stats": stats.as_dict(), "positions": sum(s["positions"] for s in shards), "shards": shards}
    with (tmp / "manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)
    tmp.rename(final)
    _remove_stale_siblings(final, info["source"])
    log.info("cached %s: %d games, %d positions, %d shards (skipped: %s)", Path(path).name,
             stats.accepted, info["positions"], len(shards),
             {k: v for k, v in stats.as_dict().items() if k != "accepted"})
    return shards_from_manifest(final / "manifest.json")


def _read_manifest(manifest: Path) -> dict[str, Any]:
    manifest = Path(manifest)
    key = (str(manifest), manifest.stat().st_mtime_ns)
    info = _MANIFEST_CACHE.get(key)
    if info is None:
        with manifest.open("r", encoding="utf-8") as fh:
            info = json.load(fh)
        _MANIFEST_CACHE[key] = info
    return info


def _manifest_is_current(info: dict[str, Any]) -> bool:
    """False for caches built with an old encoding or from a source file that has since changed."""
    if info.get("encoding_version") != ENCODING_VERSION:
        return False
    src = Path(info.get("source", ""))
    if src.is_file():
        st = src.stat()
        return st.st_size == info.get("source_size") and st.st_mtime_ns == info.get("source_mtime_ns")
    return True  # source deleted: the cached positions are still valid training data


def _remove_stale_siblings(final: Path, source: str) -> None:
    """Delete other caches of the same source file (older versions/filters) and stray .tmp dirs."""
    for d in final.parent.iterdir():
        if d == final or not d.is_dir():
            continue
        if d.name.endswith(".tmp"):
            shutil.rmtree(d, ignore_errors=True)
            continue
        m = d / "manifest.json"
        try:
            if m.is_file() and _read_manifest(m).get("source") == source:
                shutil.rmtree(d, ignore_errors=True)
        except (OSError, ValueError):
            continue


def shards_from_manifest(manifest: Path) -> list[Path]:
    info = _read_manifest(manifest)
    return [Path(manifest).parent / s["file"] for s in info["shards"]]


def shard_length(shard: Path) -> int:
    """Number of positions in a shard (read from its manifest)."""
    info = _read_manifest(Path(shard).parent / "manifest.json")
    for s in info["shards"]:
        if s["file"] == Path(shard).name:
            return int(s["positions"])
    raise KeyError(shard)


def find_pgns(data: Path) -> list[Path]:
    """A single PGN file, or every *.pgn (any case) under a directory, sorted."""
    data = Path(data)
    if data.is_file():
        return [data]
    if not data.is_dir():
        return []
    return sorted(p for p in data.rglob("*") if p.is_file() and p.suffix.lower() == ".pgn")


def prepare_dataset(data: Path, cfg: dict[str, Any], force: bool = False) -> list[Path]:
    """Build (or reuse) caches for every PGN under ``data``; return all shard paths."""
    opts = ParseOptions.from_config(cfg)
    t = cfg["training"]
    shards: list[Path] = []
    for pgn in find_pgns(data):
        shards += build_cache(pgn, opts, get_path(cfg, "cache") / "datasets", int(t["shard_size"]),
                              force=force, log_every=int(t.get("log_every_games", 1000)))
    return shards


def all_cached_shards(cfg: dict[str, Any]) -> list[Path]:
    """Every complete dataset shard currently in the cache (for mixing during fine-tuning)."""
    root = get_path(cfg, "cache") / "datasets"
    if not root.is_dir():
        return []
    out: list[Path] = []
    for manifest in sorted(root.glob("*/manifest.json")):
        if manifest.parent.name.endswith(".tmp"):
            continue
        try:
            if not _manifest_is_current(_read_manifest(manifest)):
                continue
        except (OSError, ValueError):
            continue
        out += shards_from_manifest(manifest)
    return out


def sample_positions(shards: Sequence[Path], n: int, seed: int = 0) -> PackedArrays:
    """Uniformly sample up to ``n`` positions from cached shards."""
    if n <= 0 or not shards:
        return PackedArrays.empty()
    lengths = [shard_length(s) for s in shards]
    total = sum(lengths)
    if total == 0:
        return PackedArrays.empty()
    rng = np.random.default_rng(seed)
    picks = np.sort(rng.choice(total, size=min(n, total), replace=False))
    parts, start = [], 0
    for shard, length in zip(shards, lengths):
        local = picks[(picks >= start) & (picks < start + length)] - start
        if len(local):
            parts.append(PackedArrays.load(shard).subset(local))
        start += length
    return PackedArrays.concat(parts)


# ===================================================================== dataset
class ShardDataset(IterableDataset):
    """Yields shuffled batches (x float32 (B,19,8,8), policy int64 (B,), value float32 (B,)).

    ``chunks`` are shard paths and/or in-memory PackedArrays. Each epoch shuffles chunk order
    and positions within each chunk; with several DataLoader workers, chunks are split between
    them. Use with ``DataLoader(ds, batch_size=None)``.
    """

    def __init__(self, chunks: Sequence[Path | PackedArrays], batch_size: int, shuffle: bool = True,
                 seed: int = 0) -> None:
        super().__init__()
        self.chunks = list(chunks)
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    @property
    def num_positions(self) -> int:
        return sum(len(c) if isinstance(c, PackedArrays) else shard_length(c) for c in self.chunks)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        order = list(range(len(self.chunks)))
        rng = random.Random(self.seed + self.epoch)
        if self.shuffle:
            rng.shuffle(order)
        info = get_worker_info()
        if info is not None:
            order = order[info.id::info.num_workers]
        np_rng = np.random.default_rng(self.seed + self.epoch * 1000 + (info.id if info else 0))
        for ci in order:
            chunk = self.chunks[ci]
            arr = chunk if isinstance(chunk, PackedArrays) else PackedArrays.load(chunk)
            n = len(arr)
            idx = np_rng.permutation(n) if self.shuffle else np.arange(n)
            for s in range(0, n, self.batch_size):
                b = idx[s: s + self.batch_size]
                x = torch.from_numpy(unpack_planes(arr.bits[b], arr.halfmove[b]))
                pol = torch.from_numpy(arr.policy[b].astype(np.int64))
                val = torch.from_numpy(arr.value[b].astype(np.float32))
                yield x, pol, val
