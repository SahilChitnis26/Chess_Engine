"""Command-line entry point.

    python main.py play                       # launch GUI (start menu)
    python main.py train --data data/datasets # train from PGN datasets
    python main.py train --played             # fine-tune on games played in the app
    python main.py analyze path/to/game.pgn   # print analysis report in terminal
    python main.py evaluate --a X --b Y       # model vs. model match
    python main.py watch                      # live training-loss chart (run while training)
    python main.py viz-model                  # draw the network graph to logs/model_graph.png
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
        from training.train import finetune_on_played_games

        try:
            path = finetune_on_played_games(cfg, epochs=args.epochs, fresh=args.fresh)
        except (ValueError, OSError, RuntimeError) as exc:  # includes NoBaseModelError
            log.error("%s", exc)
            return 1
        if path is None:
            log.info("nothing to do: no new played games with trainable moves")
        else:
            log.info("fine-tuned model saved to %s (and models/latest.pt); run "
                     "`python main.py evaluate` to decide whether it becomes best.pt", path)
        return 0
    from training.train import train_from_datasets

    try:
        path = train_from_datasets(Path(args.data), cfg, fresh=args.fresh, epochs=args.epochs,
                                   rebuild_cache=args.rebuild_cache)
    except (ValueError, OSError, RuntimeError) as exc:  # bad data, unreadable files, corrupt checkpoint
        log.error("%s", exc)
        return 1
    log.info("model saved to %s (and models/latest.pt)", path)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from engine.config import load_config
    from training.self_play import default_model_paths, evaluate_models

    cfg = load_config()
    log = logging.getLogger("evaluate")
    default_a, default_b = default_model_paths(cfg)

    def cli_path(arg: str | None, default: str) -> str:
        if arg is None:
            return default
        if arg.strip().lower() == "material":
            return "material"
        return str(Path(arg).expanduser().resolve())  # relative to the current directory
    try:
        report = evaluate_models(cfg, cli_path(args.a, default_a), cli_path(args.b, default_b), games=args.games,
                                 promote=not args.no_promote, seed=args.seed, depth=args.depth,
                                 time_limit=args.time_limit, algorithm_a=args.algorithm_a,
                                 algorithm_b=args.algorithm_b, playouts=args.playouts, depth_b=args.depth_b)
    except (ValueError, OSError, RuntimeError) as exc:
        log.error("%s", exc)
        return 1
    print(report.summary())
    return 0


def run_analyze(cfg: dict, path: str, backend: str | None = None, depth: int | None = None,
                use_cache: bool = True) -> tuple[int, str]:
    """Analyse the first game in ``path``; returns (exit code, report or error text)."""
    from analysis.analyzer import BackendError, analyze_game_cached, select_backend
    from analysis.report import text_report
    from training.game_store import load_game

    log = logging.getLogger("analyze")
    p = Path(path).expanduser()
    if not p.is_file():
        return 1, f"file not found: {p}"
    try:
        game = load_game(p)
    except OSError as exc:
        return 1, f"cannot read {p}: {exc}"
    if game is None:
        return 1, f"no game found in {p}"
    try:
        be = select_backend(cfg, backend, depth)
    except (BackendError, ValueError) as exc:
        return 1, str(exc)

    def progress(i: int, n: int) -> None:
        if i % 10 == 0 or i == n:
            log.info("analysed %d/%d moves", i, n)
    try:
        analysis = analyze_game_cached(game, be, cfg, use_cache=use_cache, progress=progress)
    except (BackendError, ValueError) as exc:
        return 1, str(exc)
    finally:
        be.close()
    return 0, text_report(analysis)


def cmd_analyze(args: argparse.Namespace) -> int:
    from engine.config import load_config

    code, text = run_analyze(load_config(), args.path, args.backend, args.depth, not args.no_cache)
    if code:
        logging.getLogger("analyze").error("%s", text)
    else:
        print(text)
    return code


def cmd_watch(args: argparse.Namespace) -> int:
    from engine.config import get_path, load_config  # torch-free
    from viz.watch import run_watch

    save = Path(args.save) if args.save else None
    return run_watch(get_path(load_config(), "logs"), run=args.run, interval=args.interval, save=save)


def cmd_viz_model(args: argparse.Namespace) -> int:
    from engine.config import get_path, load_config
    from viz.model_graph import render_model_graph

    cfg = load_config()
    out = Path(args.out) if args.out else get_path(cfg, "logs") / "model_graph"
    return render_model_graph(cfg, out, args.format)


def _positive_float(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be > 0 (got {text})")
    return value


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

    p = sub.add_parser("evaluate", help="play model A vs model B; promote A to best.pt if it wins enough")
    p.add_argument("--a", help="model A (default models/latest.pt); 'material' for the fallback engine")
    p.add_argument("--b", help="model B (default models/best.pt; material if best.pt doesn't exist)")
    p.add_argument("--games", type=_positive_int, default=None, help="override evaluation.games")
    p.add_argument("--depth", type=_positive_int, default=None, help="override evaluation.depth")
    p.add_argument("--time-limit", type=float, default=None, help="seconds per move")
    p.add_argument("--seed", type=int, default=0, help="seed for the random openings")
    p.add_argument("--no-promote", action="store_true", help="report only; never touch best.pt")
    p.add_argument("--algorithm-a", choices=["auto", "alphabeta", "mcts"], default=None,
                   help="search for A (auto: MCTS for a network, alpha-beta for material)")
    p.add_argument("--algorithm-b", choices=["auto", "alphabeta", "mcts"], default=None, help="search for B")
    p.add_argument("--playouts", type=_positive_int, default=None, help="MCTS playouts per move")
    p.add_argument("--depth-b", type=_positive_int, default=None, help="alpha-beta depth for B (default --depth)")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("analyze", help="label every move of a game (Best ... Blunder) and print a report")
    p.add_argument("path", help="PGN file (the first game is analysed)")
    p.add_argument("--backend", choices=["auto", "own", "stockfish"], default=None,
                   help="override analysis.backend")
    p.add_argument("--depth", type=_positive_int, default=None, help="search depth for the backend")
    p.add_argument("--no-cache", action="store_true", help="ignore and don't write the analysis cache")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("watch", help="live chart of training losses (run in a second terminal while training)")
    p.add_argument("--run", help="metrics file to show (name in logs/ or a path); default: the latest run")
    p.add_argument("--save", metavar="PNG", help="write the chart to this PNG once instead of opening a window")
    p.add_argument("--interval", type=_positive_float, default=3.0, help="seconds between redraws")
    p.set_defaults(func=cmd_watch)

    p = sub.add_parser("viz-model", help="draw the network's computation graph with torchviz (needs Graphviz)")
    p.add_argument("--format", choices=["png", "svg"], default="png")
    p.add_argument("--out", help="output file (default logs/model_graph.<format>)")
    p.set_defaults(func=cmd_viz_model)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
