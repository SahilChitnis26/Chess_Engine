"""Save games played in the app as PGN files in data/played_games/."""
from __future__ import annotations

import datetime as dt
import logging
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
    return sorted(directory.glob("*.pgn"), key=lambda p: (p.stat().st_mtime_ns, p.name))


def load_game(path: Path) -> chess.pgn.Game | None:
    """Read the first game from a PGN file (None if the file has no game)."""
    with Path(path).open("r", encoding="utf-8", errors="replace") as fh:
        return chess.pgn.read_game(fh)
