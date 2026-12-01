"""Headless GUI smoke tests (SDL dummy driver): menu, click/drag moves, promotion, engine reply."""
from __future__ import annotations

import time

import chess
import pygame
import pytest

from gui.app import App
from training.game_store import MODE_HVE


@pytest.fixture
def app(cfg):
    a = App(cfg)
    yield a
    a._cancel_tasks()
    pygame.quit()


def click(app: App, pos, up=True):
    events = [pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=pos, button=1)]
    if up:
        events.append(pygame.event.Event(pygame.MOUSEBUTTONUP, pos=pos, button=1))
    app.step(events)


def center(app: App, sq: chess.Square):
    return app.view.square_rect(sq).center


def test_square_mapping_both_orientations(app):
    for flipped in (False, True):
        app.view.flipped = flipped
        for sq in chess.SQUARES:
            assert app.view.square_at(center(app, sq)) == sq
    app.view.flipped = False
    assert app.view.square_rect(chess.A1).y > app.view.square_rect(chess.A8).y
    app.view.flipped = True
    assert app.view.square_rect(chess.A1).y < app.view.square_rect(chess.A8).y


def test_hvh_click_and_drag(app):
    app.start_hvh()
    assert app.screen_name == "game"
    # click-to-move e2e4
    click(app, center(app, chess.E2))
    assert app.selected == chess.E2
    click(app, center(app, chess.E4))
    assert app.session.board.peek() == chess.Move.from_uci("e2e4")
    # drag-and-drop e7e5
    app.step([pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=center(app, chess.E7), button=1),
              pygame.event.Event(pygame.MOUSEMOTION, pos=center(app, chess.E6), rel=(0, 0), buttons=(1, 0, 0)),
              pygame.event.Event(pygame.MOUSEBUTTONUP, pos=center(app, chess.E5), button=1)])
    assert app.session.board.peek() == chess.Move.from_uci("e7e5")
    # cannot move the opponent's piece
    click(app, center(app, chess.D7))
    assert app.selected is None
    # illegal destination does nothing
    click(app, center(app, chess.G1))
    click(app, center(app, chess.G4))
    assert len(app.session.board.move_stack) == 2


def test_promotion_picker(app):
    app.start_hvh()
    app.session.board.set_fen("8/P6k/8/8/8/8/8/K7 w - - 0 1")
    click(app, center(app, chess.A7))
    click(app, center(app, chess.A8))
    assert app.pending_promotion == (chess.A7, chess.A8)
    knight_rect = app.view.promotion_rects(chess.A8)[3]
    click(app, knight_rect.center)
    assert app.session.board.piece_at(chess.A8) == chess.Piece(chess.KNIGHT, chess.WHITE)


def test_hve_engine_replies_and_undo(app):
    app.menu_color = "White"
    app.menu_difficulty = "easy"
    app.start_hve()
    assert app.session.mode == MODE_HVE
    click(app, center(app, chess.E2))
    click(app, center(app, chess.E4))
    deadline = time.time() + 10
    while len(app.session.board.move_stack) < 2 and time.time() < deadline:
        app.step([])
        time.sleep(0.02)
    assert len(app.session.board.move_stack) == 2
    app.undo()
    assert app.session.board.fen() == chess.STARTING_FEN


def test_hve_play_as_black_engine_moves_first(app):
    app.menu_color = "Black"
    app.menu_difficulty = "easy"
    app.start_hve()
    assert app.view.flipped
    deadline = time.time() + 10
    while not app.session.board.move_stack and time.time() < deadline:
        app.step([])
        time.sleep(0.02)
    assert app.session.board.turn == chess.BLACK


def test_resign_saves_game(app, cfg):
    app.start_hvh()
    click(app, center(app, chess.E2))
    click(app, center(app, chess.E4))
    app.session.resign(chess.BLACK)
    app.step([])
    assert app.session.saved_path is not None and app.session.saved_path.exists()


def _wait_thinking(app, timeout=5.0):
    deadline = time.time() + timeout
    while app.engine_task is None and time.time() < deadline:
        app.step([])


def test_resign_while_engine_thinking_clears_task(app, monkeypatch):
    app.menu_color = "White"
    app.start_hve()
    def slow(board, stop=None):
        stop.wait(5)
        return None
    monkeypatch.setattr(app.engine, "choose_move", slow)
    click(app, center(app, chess.E2))
    click(app, center(app, chess.E4))
    _wait_thinking(app)
    assert app.engine_task is not None
    draw_btn = next(b for b in app.game_buttons if b.label in ("Offer draw", "Claim draw"))
    assert not draw_btn.enabled  # can't offer a draw (blocking eval) while the engine thinks
    app.session.resign(chess.WHITE)
    app.step([])
    assert app.engine_task is None


def test_engine_error_is_not_retried_every_frame(app, monkeypatch):
    app.menu_color = "White"
    app.start_hve()
    calls = []
    def boom(board, stop=None):
        calls.append(1)
        raise RuntimeError("boom")
    monkeypatch.setattr(app.engine, "choose_move", boom)
    click(app, center(app, chess.E2))
    click(app, center(app, chess.E4))
    for _ in range(30):
        app.step([])
        time.sleep(0.01)
    assert len(calls) == 1 and app.engine_failed and "boom" in app.message


def test_score_labels():
    import chess.engine
    from gui.app import _score_label
    assert _score_label(chess.engine.Mate(3)) == "#+3"
    assert _score_label(chess.engine.Mate(-2)) == "#-2"
    assert _score_label(chess.engine.Cp(-150)) == "-1.5"
