"""Save games played in the app as PGN files in data/played_games/."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import chess
import chess.pgn

from engine.config import get_path, load_config

log = logging.getLogger(__name__)

MODE_HVE = "Human vs Engine"
MODE_HVH = "Human vs Human"


def build_game(board: chess.Board, mode: str, white: str, black: str, result: str,
               termination: str | None = None, when: dt.datetime | None = None) -> chess.pgn.Game:
    """Build a PGN game (with headers) from a board's move stack."""
    when = when or dt.datetime.now()
    game = chess.pgn.Game.from_board(board)
    game.headers["Event"] = mode
    game.headers["Site"] = "Chess Engine app"
    game.headers["Date"] = when.strftime("%Y.%m.%d")
    game.headers["Time"] = when.strftime("%H:%M:%S")
    game.headers["Round"] = "-"
    game.headers["White"] = white
    game.headers["Black"] = black
    game.headers["Result"] = result
    game.headers["Mode"] = mode
    if termination:
        game.headers["Termination"] = termination
    return game


def save_game(board: chess.Board, mode: str, white: str, black: str, result: str,
              termination: str | None = None, directory: Path | None = None,
              cfg: dict[str, Any] | None = None) -> Path:
    """Write the game to ``directory`` (default: config played_games) and return its path."""
    cfg = cfg or load_config()
    directory = directory or get_path(cfg, "played_games")
    directory.mkdir(parents=True, exist_ok=True)
    when = dt.datetime.now()
    game = build_game(board, mode, white, black, result, termination, when)
    slug = "hvh" if mode == MODE_HVH else "hve"
    stem = f"{when.strftime('%Y%m%d_%H%M%S')}_{slug}"
    path = directory / f"{stem}.pgn"
    n = 1
    while path.exists():
        path = directory / f"{stem}_{n}.pgn"
        n += 1
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        print(game, file=fh, end="\n\n")
    log.info("saved game to %s", path)
    return path


def list_played_games(directory: Path | None = None, cfg: dict[str, Any] | None = None) -> list[Path]:
    """All saved game files, oldest first."""
    cfg = cfg or load_config()
    directory = directory or get_path(cfg, "played_games")
    if not directory.is_dir():
        return []
    def sort_key(p: Path) -> tuple[int, str]:
        try:
            return p.stat().st_mtime_ns, p.name
        except OSError:
            return 0, p.name
    return sorted(directory.glob("*.pgn"), key=sort_key)


def load_game(path: Path) -> chess.pgn.Game | None:
    """Read the first game from a PGN file (None if the file has no game)."""
    with Path(path).open("r", encoding="utf-8", errors="replace") as fh:
        return chess.pgn.read_game(fh)


# ------------------------------------------------------------ trained-games index
# The index is per machine (data/cache/, gitignored) because checkpoints are not shared between
# machines. Games are keyed by a hash of their text with line endings normalised, so renames,
# git checkouts (new mtimes) and Windows autocrlf don't make a game look new.
INDEX_VERSION = 1


def game_key(path: Path) -> str:
    """sha256 of the PGN text with CRLF/CR normalised to LF and trailing whitespace stripped."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n").rstrip()
    return hashlib.sha256(data).hexdigest()


def load_trained_index(cfg: dict[str, Any]) -> dict[str, Any]:
    """Load the index; a missing file is empty, a corrupt one is backed up and treated as empty."""
    path = get_path(cfg, "trained_index")
    if not path.is_file():
        return {"version": INDEX_VERSION, "games": {}}
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict) or not isinstance(data.get("games"), dict):
            raise ValueError("unexpected index format")
        return data
    except (OSError, ValueError) as exc:
        backup = path.with_name(path.name + ".corrupt")
        log.error("trained-games index %s is unreadable (%s); backing up to %s", path, exc, backup.name)
        try:
            os.replace(path, backup)
        except OSError:
            log.exception("could not back up the corrupt index")
        return {"version": INDEX_VERSION, "games": {}}


def save_trained_index(cfg: dict[str, Any], index: dict[str, Any]) -> None:
    """Write the index atomically (tmp file + fsync + replace)."""
    from engine.model import replace_with_retry

    path = get_path(cfg, "trained_index")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    replace_with_retry(tmp, path)


def untrained_games(cfg: dict[str, Any], directory: Path | None = None) -> list[tuple[Path, str]]:
    """(path, key) for every saved game not yet in the index (unreadable files are skipped)."""
    trained = load_trained_index(cfg)["games"]
    out: list[tuple[Path, str]] = []
    seen: set[str] = set()
    for path in list_played_games(directory, cfg):
        try:
            key = game_key(path)
        except OSError:
            log.warning("cannot read %s; skipping", path)
            continue
        if key not in trained and key not in seen:
            seen.add(key)
            out.append((path, key))
    return out


def mark_trained(cfg: dict[str, Any], items: list[tuple[Path, str]], checkpoint: str,
                 positions: dict[str, int] | None = None) -> None:
    """Record games as trained on (call only after the checkpoint has been saved)."""
    index = load_trained_index(cfg)
    now = dt.datetime.now().isoformat(timespec="seconds")
    for path, key in items:
        index["games"][key] = {"file": Path(path).name, "trained_at": now, "checkpoint": checkpoint,
                               "positions": (positions or {}).get(key, 0)}
    index["version"] = INDEX_VERSION
    save_trained_index(cfg, index)


def mark_skipped(cfg: dict[str, Any], items: list[tuple[Path, str]], reason: str) -> None:
    """Record games that can never be trained (no moves, unfinished, invalid) so they aren't retried."""
    index = load_trained_index(cfg)
    now = dt.datetime.now().isoformat(timespec="seconds")
    for path, key in items:
        index["games"][key] = {"file": Path(path).name, "checked_at": now, "checkpoint": None,
                               "skipped": reason, "positions": 0}
    index["version"] = INDEX_VERSION
    save_trained_index(cfg, index)
