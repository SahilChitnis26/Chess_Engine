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


def cmd_play(args: argparse.Namespace) -> int:
    from gui.app import App

    App().run()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chess engine with a learning neural network")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("play", help="launch the GUI")
    p.set_defaults(func=cmd_play)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
