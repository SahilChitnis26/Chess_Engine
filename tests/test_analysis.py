"""Phase 6: move classification, mate handling, accuracy, backends, cache, report, CLI and GUI."""
from __future__ import annotations

import io
import os
import shutil
import stat
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import pytest

from analysis.analyzer import (AnalysisCancelled, BackendError, GameAnalysis, Label, OwnBackend, analyze_game,
                               analyze_game_cached, classify, move_accuracy, select_backend)
from analysis.report import summarize, text_report
from main import build_parser, run_analyze

THRESH = {"excellent": 0.02, "good": 0.05, "inaccuracy": 0.10, "mistake": 0.20}
Cp, Mate, MateGiven = chess.engine.Cp, chess.engine.Mate, chess.engine.MateGiven


@pytest.fixture
def acfg(cfg):
    cfg["analysis"].update({"own_depth": 2, "own_time_limit": None, "backend": "own"})
    return cfg


@pytest.fixture
def backend(acfg):
    return OwnBackend(acfg, depth=2)


def one_move_game(fen: str, san: str) -> chess.pgn.Game:
    game = chess.pgn.Game()
    game.setup(chess.Board(fen))
    game.add_main_variation(game.board().parse_san(san))
    return game


def pgn(text: str) -> chess.pgn.Game:
    return chess.pgn.read_game(io.StringIO(text))


FOOLS = '[White "A"]\n[Black "B"]\n[Result "0-1"]\n\n1. f3 e5 2. g4 Qh4# 0-1\n'


# ------------------------------------------------------- known positions
def test_best_and_blunder(acfg, backend):
    best = analyze_game(one_move_game("4k3/8/8/3q4/8/8/3Q4/4K3 w - - 0 1", "Qxd5"), backend, acfg).moves[0]
    assert best.label == Label.BEST and best.is_best and best.accuracy == pytest.approx(100.0)
    bad = analyze_game(one_move_game("4k3/8/8/3q4/8/8/3Q4/4K3 w - - 0 1", "Qd4"), backend, acfg).moves[0]
    assert bad.label == Label.BLUNDER and bad.best_san == "Qxd5" and bad.delta_w > 0.2


def test_delivering_mate_is_best(acfg, backend):
    a = analyze_game(one_move_game("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "Ra8#"), backend, acfg)
    m = a.moves[0]
    assert m.label == Label.BEST and m.eval_after == MateGiven
    assert a.white_probs[-1] == 1.0


def test_missed_mate_at_least_mistake(acfg, backend):
    m = analyze_game(one_move_game("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "Kf1"), backend, acfg).moves[0]
    assert m.missed_mate and m.label in (Label.MISTAKE, Label.BLUNDER) and m.best_san == "Ra8#"


def test_walking_into_mate_is_blunder_for_black(acfg, backend):
    a = analyze_game(one_move_game("r5k1/5ppp/8/8/8/8/5PPP/1R4K1 b - - 0 1", "Ra2"), backend, acfg)
    m = a.moves[0]
    assert m.color == chess.BLACK and m.walked_into_mate and m.label == Label.BLUNDER
    assert a.white_probs[-1] == 1.0  # white_probs are from White's view: White now mates


def test_fools_mate_full_game(acfg, backend):
    a = analyze_game(pgn(FOOLS), backend, acfg)
    labels = [m.label for m in a.moves]
    assert labels[2] == Label.BLUNDER and a.moves[2].walked_into_mate  # 2. g4??
    assert labels[3] == Label.BEST  # 2... Qh4#
    assert len(a.white_probs) == 5 and a.white_probs[-1] == 0.0
    assert a.accuracy(chess.BLACK) > a.accuracy(chess.WHITE)


# --------------------------------------------------------- pure functions
def test_move_accuracy_values():
    assert move_accuracy(0.0) == pytest.approx(100.0, abs=0.05)
    assert move_accuracy(0.05) == pytest.approx(79.82, abs=0.05)
    assert move_accuracy(0.20) == pytest.approx(40.02, abs=0.05)
    assert move_accuracy(1.0) == 0.0
    assert move_accuracy(-0.3) == pytest.approx(100.0, abs=0.05)


@pytest.mark.parametrize("before,after,label", [
    (Cp(0), Cp(-10), Label.EXCELLENT),
    (Cp(0), Cp(-30), Label.GOOD),
    (Cp(0), Cp(-80), Label.INACCURACY),
    (Cp(0), Cp(-150), Label.MISTAKE),
    (Cp(0), Cp(-400), Label.BLUNDER),
    (Mate(3), Mate(5), Label.EXCELLENT),          # slower mate: no loss
    (Mate(2), Cp(900), Label.MISTAKE),            # missed mate but still winning -> at least Mistake
    (Cp(-900), Mate(-2), Label.BLUNDER),          # walked into mate even though already lost
    (Mate(-3), Mate(-1), Label.EXCELLENT),        # already getting mated: not a new blunder
])
def test_classify_rules(before, after, label):
    assert classify(before, after, False, False, THRESH).label == label


def test_best_overrides_noise_and_mating_move_is_best():
    c = classify(Cp(50), Cp(-200), True, False, THRESH)
    assert c.label == Label.BEST and c.delta_w == 0.0
    assert classify(Cp(300), MateGiven, False, True, THRESH).label == Label.BEST


# ----------------------------------------------------------- edge cases
def test_zero_move_game(acfg, backend):
    a = analyze_game(pgn('[Result "*"]\n\n*\n'), backend, acfg)
    assert a.moves == [] and len(a.white_probs) == 1
    assert "no moves" in text_report(a)


def test_fen_start_black_to_move(acfg, backend):
    g = pgn('[SetUp "1"]\n[FEN "4k3/8/8/3Q4/8/8/3q4/4K3 b - - 0 1"]\n[Result "*"]\n\n1... Qxd5 *\n')
    a = analyze_game(g, backend, acfg)
    assert a.moves[0].color == chess.BLACK and a.moves[0].label == Label.BEST
    assert "Start position" in text_report(a)


def test_illegal_move_pgn_warns_and_keeps_prefix(acfg, backend):
    g = pgn('[Result "*"]\n\n1. e4 e5 2. Ke3 Nc6 *\n')
    a = analyze_game(g, backend, acfg)
    assert a.warnings and len(a.moves) == 2


def test_stalemating_move(acfg, backend):
    a = analyze_game(one_move_game("k7/8/2Q5/8/8/8/8/7K w - - 0 1", "Qc7"), backend, acfg)
    assert a.moves[0].eval_after == Cp(0) and a.white_probs[-1] == pytest.approx(0.5)
    assert a.moves[0].label in (Label.MISTAKE, Label.BLUNDER)  # threw away a won position


def test_cancelled(acfg, backend):
    import threading
    stop = threading.Event()
    stop.set()
    with pytest.raises(AnalysisCancelled):
        analyze_game(pgn(FOOLS), backend, acfg, stop_event=stop)


# ----------------------------------------------------------- backends
class CountingBackend:
    """Fake backend: material search at depth 1, counts calls."""

    def __init__(self, cfg, cache_id="fake:1"):
        self.inner = OwnBackend(cfg, depth=1)
        self.name, self.cache_id, self.calls = "fake", cache_id, 0

    def analyse(self, board):
        self.calls += 1
        return self.inner.analyse(board)

    def score_after(self, board):
        self.calls += 1
        return self.inner.score_after(board)

    def close(self):
        pass


def test_cache_hit_miss_and_corrupt(acfg):
    game = pgn(FOOLS)
    be = CountingBackend(acfg)
    first = analyze_game_cached(game, be, acfg)
    n = be.calls
    assert n > 0 and not first.from_cache
    second = analyze_game_cached(game, be, acfg)
    assert be.calls == n and second.from_cache
    assert [m.label for m in second.moves] == [m.label for m in first.moves]
    other = CountingBackend(acfg, cache_id="fake:depth2")
    analyze_game_cached(game, other, acfg)
    assert other.calls > 0  # different backend id -> cache miss
    for f in Path(acfg["paths"]["analysis_cache"]).glob("*.json"):
        f.write_text("{broken")
    third = analyze_game_cached(game, be, acfg)
    assert be.calls > n and not third.from_cache


def test_threshold_change_applies_without_reanalysis(acfg):
    game = pgn(FOOLS)
    be = CountingBackend(acfg)
    analyze_game_cached(game, be, acfg)
    n = be.calls
    acfg["analysis"]["thresholds"]["mistake"] = 0.9  # 2. g4 now only a Mistake by delta-W... but walked into mate
    again = analyze_game_cached(game, be, acfg)
    assert be.calls == n and again.moves[2].label == Label.BLUNDER  # mate rule still applies


def test_own_cache_id_changes_with_depth(acfg):
    assert OwnBackend(acfg, depth=1).cache_id != OwnBackend(acfg, depth=2).cache_id


def test_select_backend(acfg, tmp_path):
    assert isinstance(select_backend(acfg, "own"), OwnBackend)
    acfg["analysis"]["backend"] = "auto"
    acfg["analysis"]["stockfish_path"] = None
    assert isinstance(select_backend(acfg), OwnBackend)
    acfg["analysis"]["stockfish_path"] = str(tmp_path / "missing")
    assert isinstance(select_backend(acfg), OwnBackend)  # auto falls back
    noexec = tmp_path / "sf"
    noexec.write_text("not a program")
    noexec.chmod(0o644)
    acfg["analysis"]["stockfish_path"] = str(noexec)
    if os.name != "nt":
        assert isinstance(select_backend(acfg), OwnBackend)
        with pytest.raises(BackendError):
            select_backend(acfg, "stockfish")
    acfg["analysis"]["stockfish_path"] = None
    with pytest.raises(BackendError):
        select_backend(acfg, "stockfish")
    with pytest.raises(ValueError):
        select_backend(acfg, "bogus")


@pytest.mark.skipif(os.name == "nt", reason="uses a POSIX shell script")
def test_stockfish_that_crashes_is_backend_error(acfg, tmp_path):
    fake = tmp_path / "fake_sf"
    fake.write_text("#!/bin/sh\nexit 1\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    acfg["analysis"]["stockfish_path"] = str(fake)
    with pytest.raises(BackendError):
        select_backend(acfg, "stockfish")


@pytest.mark.skipif(shutil.which("stockfish") is None, reason="Stockfish not installed")
def test_real_stockfish_labels(acfg):
    acfg["analysis"]["stockfish_path"] = shutil.which("stockfish")
    be = select_backend(acfg, "stockfish", depth=10)
    try:
        a = analyze_game(pgn(FOOLS), be, acfg)
    finally:
        be.close()
    assert a.moves[2].label == Label.BLUNDER and a.moves[3].label == Label.BEST


# ------------------------------------------------------------- report
def test_summary_counts(acfg, backend):
    a = analyze_game(pgn(FOOLS), backend, acfg)
    s = summarize(a)
    assert s[chess.WHITE].name == "A" and s[chess.WHITE].moves == 2 and s[chess.BLACK].moves == 2
    assert s[chess.WHITE].counts[Label.BLUNDER] == 1 and s[chess.BLACK].counts[Label.BEST] >= 1
    assert sum(s[chess.WHITE].counts.values()) == 2
    report = text_report(a)
    report.encode("ascii")  # ASCII only
    assert "2. g4" in report and "walked into mate" in report


def test_empty_analysis_accuracy_none():
    a = GameAnalysis(chess.STARTING_FEN, {}, [], [0.5], [Cp(0)], "x")
    assert a.accuracy(chess.WHITE) is None and summarize(a)[chess.BLACK].accuracy is None


# ---------------------------------------------------------------- CLI
def test_cli(acfg, tmp_path):
    args = build_parser().parse_args(["analyze", "g.pgn", "--backend", "own", "--depth", "2", "--no-cache"])
    assert args.path == "g.pgn" and args.backend == "own" and args.depth == 2 and args.no_cache
    with pytest.raises(SystemExit):
        build_parser().parse_args(["analyze", "g.pgn", "--backend", "bogus"])
    f = tmp_path / "f.pgn"
    f.write_text(FOOLS)
    code, text = run_analyze(acfg, str(f), "own", 2)
    assert code == 0 and "Blunder" in text
    assert run_analyze(acfg, str(tmp_path / "missing.pgn"))[0] == 1
    empty = tmp_path / "e.pgn"
    empty.write_text("")
    assert run_analyze(acfg, str(empty))[0] == 1
    acfg["analysis"]["stockfish_path"] = None
    assert run_analyze(acfg, str(f), "stockfish")[0] == 1


# ---------------------------------------------------------------- GUI
def test_gui_analysis_screen(acfg, tmp_path):
    import pygame

    from gui.app import App
    f = tmp_path / "f.pgn"
    f.write_text(FOOLS)
    app = App(acfg)
    try:
        app.backend_factory = lambda cfg: CountingBackend(cfg)
        t0 = time.monotonic()
        app.open_analysis_file(f)
        app.step([])
        assert time.monotonic() - t0 < 0.2 and app.screen_name == "analysis"
        scr = app.analysis_screen
        deadline = time.time() + 20
        while scr.task is not None and time.time() < deadline:
            app.step([])
            time.sleep(0.01)
        assert scr.analysis is not None and len(scr.analysis.moves) == 4
        key = lambda k: pygame.event.Event(pygame.KEYDOWN, key=k, mod=0, unicode="")  # noqa: E731
        app.step([key(pygame.K_RIGHT), key(pygame.K_RIGHT)])
        assert scr.pos == 2
        app.step([key(pygame.K_END)])
        assert scr.pos == 4 and scr.board_at(4).is_checkmate()
        app.step([key(pygame.K_LEFT)])
        assert scr.pos == 3
        g = scr.graph.rect
        app.step([pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(g.x + 1, g.centery), button=1)])
        assert scr.pos == 0
        row = scr.move_list.rect
        app.step([pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(row.x + 45, row.y + 25), button=1)])
        assert scr.pos == 3  # move 2. g4 (ply index 2)
        back = next(b for b in scr.buttons if b.label == "Back")
        back.on_click()
        assert app.screen_name == "menu" and app.analysis_screen is None
    finally:
        app._cancel_tasks()
        pygame.quit()


def test_gui_analyze_current_game_and_back(acfg):
    import pygame

    from gui.app import App
    app = App(acfg)
    try:
        app.backend_factory = lambda cfg: CountingBackend(cfg)
        app.start_hvh()
        for u in ["e2e4", "e7e5"]:
            app.session.push(chess.Move.from_uci(u))
        app.analyze_current()
        assert app.screen_name == "analysis"
        scr = app.analysis_screen
        deadline = time.time() + 20
        while scr.task is not None and time.time() < deadline:
            app.step([])
            time.sleep(0.01)
        assert len(scr.analysis.moves) == 2
        assert list(Path(acfg["paths"]["played_games"]).glob("*.pgn")) == [] \
            if Path(acfg["paths"]["played_games"]).exists() else True  # not saved
        scr.leave()
        assert app.screen_name == "game" and len(app.session.board.move_stack) == 2
    finally:
        app._cancel_tasks()
        pygame.quit()


def test_gui_leaving_cancels_analysis(acfg, tmp_path):
    import pygame

    from gui.app import App

    class Slow(CountingBackend):
        def analyse(self, board):
            time.sleep(0.2)
            return super().analyse(board)
    f = tmp_path / "f.pgn"
    f.write_text(FOOLS)
    app = App(acfg)
    try:
        app.backend_factory = lambda cfg: Slow(cfg)
        app.open_analysis_file(f)
        scr = app.analysis_screen
        task = scr.task
        scr.leave()
        task.join(timeout=5)
        assert task.done and isinstance(task.error, AnalysisCancelled)
        assert not list(Path(acfg["paths"]["analysis_cache"]).glob("*.json")) \
            if Path(acfg["paths"]["analysis_cache"]).exists() else True
    finally:
        pygame.quit()


# ------------------------------------------------------- review regressions
def test_own_backend_has_no_time_limit(acfg):
    be = OwnBackend(acfg, depth=3)
    assert be.engine.time_limit == 0.0  # not the difficulty's limit
    res = be.engine.search(chess.Board())
    assert res.depth == 3


def test_eval_series_matches_move_evals(acfg, backend):
    a = analyze_game(pgn(FOOLS), backend, acfg)
    for i, m in enumerate(a.moves):
        white_after = m.eval_after if m.color == chess.WHITE else -m.eval_after
        assert a.white_scores[i + 1] == white_after


def test_cached_analysis_uses_current_headers(acfg):
    be = CountingBackend(acfg)
    analyze_game_cached(pgn(FOOLS), be, acfg)
    renamed = pgn(FOOLS.replace('"A"', '"Carol"'))
    again = analyze_game_cached(renamed, be, acfg)
    assert again.from_cache and again.headers["White"] == "Carol"


def test_null_move_game_truncated_in_gui(acfg):
    import pygame

    from gui.analysis_view import AnalysisScreen
    from gui.app import App
    app = App(acfg)
    try:
        app.backend_factory = lambda cfg: CountingBackend(cfg)
        g = pgn('[Result "*"]\n\n1. e4 -- 2. d4 e5 *\n')
        scr = AnalysisScreen(app, g, back=lambda: None)
        assert [m.uci() for m in scr.moves] == ["e2e4"] and scr.sans == ["e4"]
        scr.task.join(timeout=10)
        app.analysis_screen = scr
        app.screen_name = "analysis"
        app.step([])
        assert len(scr.analysis.moves) == 1 and scr.analysis.warnings
    finally:
        pygame.quit()


def test_analyze_during_engine_load_keeps_loading(acfg, monkeypatch):
    import pygame

    import gui.app as ga
    from gui.app import App
    real_engine = ga.Engine

    def slow_engine(*a, **k):
        time.sleep(0.5)
        return real_engine(*a, **k)
    monkeypatch.setattr(ga, "Engine", slow_engine)
    app = App(acfg)
    try:
        app.backend_factory = lambda cfg: CountingBackend(cfg)
        app.menu_color, app.menu_difficulty = "White", "easy"
        app.start_hve()
        app.session.push(chess.Move.from_uci("e2e4"))
        app.analyze_current()
        assert app.engine_loading is not None
        app.analysis_screen.leave()
        deadline = time.time() + 10
        while len(app.session.board.move_stack) < 2 and time.time() < deadline:
            app.step([])
            time.sleep(0.02)
        assert app.engine is not None and len(app.session.board.move_stack) == 2
    finally:
        app._cancel_tasks()
        pygame.quit()


def test_move_list_wheel_scroll_not_undone(acfg):
    import pygame

    from gui.app import App
    from gui.panels import MoveList
    app = App(acfg)
    try:
        ml = MoveList((0, 0, 300, 110))  # 5 visible rows
        sans = ["e4"] * 40
        labels = [("*", (0, 200, 0))] * 40
        ml.draw(app.screen, app.theme, sans, labels, current=0)
        assert ml.scroll == 0
        ml.scroll = 10  # user scrolled with the wheel
        ml.draw(app.screen, app.theme, sans, labels, current=0)
        assert ml.scroll == 10  # cursor didn't move -> keep the user's scroll
        ml.draw(app.screen, app.theme, sans, labels, current=1)
        assert ml.scroll == 0  # cursor moved -> bring it into view
    finally:
        pygame.quit()


def test_report_no_best_suggestion_for_best_labelled_mate():
    from analysis.analyzer import MoveAnalysis
    m = MoveAnalysis(0, chess.Move.from_uci("a1a8"), "Ra8#", chess.WHITE, 1, Mate(1),
                     chess.Move.from_uci("e1e8"), "Re8#", MateGiven, Label.BEST)
    a = GameAnalysis(chess.STARTING_FEN, {}, [m], [1.0, 1.0], [Mate(1), MateGiven], "x")
    assert "best Re8#" not in text_report(a)
