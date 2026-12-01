"""Command-line entry point.

    python main.py play                       # launch GUI (start menu)
    python main.py train --data data/datasets # train from PGN datasets
    python main.py train --played             # fine-tune on games played in the app
    python main.py analyze path/to/game.pgn   # print analysis report in terminal
    python main.py evaluate --a X --b Y       # model vs. model match
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def cmd_play(args: argparse.Namespace) -> int:
    from gui.app import App

    App().run()
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from engine.config import load_config

    cfg = load_config()
    log = logging.getLogger("train")
    if args.played:
        log.error("fine-tuning on played games arrives in Phase 5")
        return 2
    from training.train import train_from_datasets

    try:
        path = train_from_datasets(Path(args.data), cfg, fresh=args.fresh, epochs=args.epochs,
                                   rebuild_cache=args.rebuild_cache)
    except (ValueError, OSError, RuntimeError) as exc:  # bad data, unreadable files, corrupt checkpoint
        log.error("%s", exc)
        return 1
    log.info("model saved to %s (and models/latest.pt)", path)
    return 0


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chess engine with a learning neural network")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("play", help="launch the GUI")
    p.set_defaults(func=cmd_play)

    p = sub.add_parser("train", help="train from PGN datasets or fine-tune on played games")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", help="PGN file or directory (e.g. data/datasets)")
    src.add_argument("--played", action="store_true", help="fine-tune on games played in the app")
    p.add_argument("--epochs", type=_positive_int, default=None, help="override training.epochs")
    p.add_argument("--fresh", action="store_true", help="start from a new model instead of models/latest.pt")
    p.add_argument("--rebuild-cache", action="store_true", help="re-parse PGNs even if cached")
    p.set_defaults(func=cmd_train)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
