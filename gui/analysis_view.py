"""Analysis screen: review a game move by move with labels, eval bar, eval graph and best-move arrows."""
from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any, Callable

import chess
import chess.pgn
import pygame

from analysis.analyzer import LABEL_SYMBOLS, GameAnalysis, Label
from engine.scoring import score_label
from gui.panels import Button, EvalGraph, MoveList, draw_progress, draw_text

if TYPE_CHECKING:
    from gui.app import App, BackgroundTask

log = logging.getLogger(__name__)


def label_color(theme_colors: dict[str, tuple[int, ...]], label: Label) -> tuple[int, ...]:
    return theme_colors.get(f"label_{label.name.lower()}", (180, 180, 180))


class AnalysisScreen:
    """Owns one game's analysis task and the review UI. ``pos`` = number of plies shown (0..n)."""

    def __init__(self, app: "App", game: chess.pgn.Game, back: Callable[[], None]) -> None:
        from gui.app import BackgroundTask

        self.app = app
        self.game = game
        self.back = back
        self.base_board = game.board()
        from analysis.analyzer import game_moves

        self.moves, _ = game_moves(game)  # stops at a null move, like the analyzer
        # Precompute boards and SAN once (replaying every frame is slow for long games).
        self.boards = [self.base_board.copy()]
        self.sans: list[str] = []
        for move in self.moves:
            b = self.boards[-1].copy()
            self.sans.append(b.san(move))
            b.push(move)
            self.boards.append(b)
        self.pos = 0
        self.analysis: GameAnalysis | None = None
        self.error = ""
        self.status = "Starting analysis..."
        self.progress = 0.0   # written by the worker thread (single float assignment)
        x, y = app.panel_x, app.margin
        pw = int(app.cfg["gui"]["panel_width"])
        self.pw = pw
        self.graph = EvalGraph((x, y + 92, pw, 80))
        self.move_list = MoveList((x, y + 180, pw, 220))
        bw = (pw - 3 * 8) // 4
        self.buttons = [
            Button((x, y + 470, bw, 34), "|<", lambda: self.goto(0)),
            Button((x + (bw + 8), y + 470, bw, 34), "<", lambda: self.goto(self.pos - 1)),
            Button((x + 2 * (bw + 8), y + 470, bw, 34), ">", lambda: self.goto(self.pos + 1)),
            Button((x + 3 * (bw + 8), y + 470, bw, 34), ">|", lambda: self.goto(len(self.moves))),
            Button((x, y + 514, (pw - 10) // 2, 34), "Flip board", app.flip),
            Button((x + (pw - 10) // 2 + 10, y + 514, (pw - 10) // 2, 34), "Back", self.leave),
        ]
        cfg, factory, game_ = app.cfg, app.backend_factory, game

        def job(stop: threading.Event) -> Any:
            from analysis.analyzer import analyze_game_cached

            self.status = "Loading analysis engine..."
            backend = factory(cfg)
            try:
                self.status = f"Analysing with {backend.name}..."

                def progress(i: int, n: int) -> None:
                    self.progress = i / n if n else 1.0
                    self.status = f"Analysing move {i}/{n} ({backend.name})"
                return analyze_game_cached(game_, backend, cfg, progress=progress, stop_event=stop)
            finally:
                backend.close()
        self.task: BackgroundTask | None = None
        self.task = BackgroundTask(job)

    # ------------------------------------------------------------ navigation
    def goto(self, pos: int) -> None:
        self.pos = max(0, min(len(self.moves), pos))

    def board_at(self, pos: int) -> chess.Board:
        return self.boards[max(0, min(len(self.moves), pos))]

    def leave(self) -> None:
        self.cancel()
        self.back()

    def cancel(self) -> None:
        if self.task is not None:
            self.task.cancel()

    # ---------------------------------------------------------------- events
    def handle(self, event: pygame.event.Event) -> None:
        for b in self.buttons:
            if b.handle(event):
                return
        n = len(self.moves)
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_LEFT:
                self.goto(self.pos - 1)
            elif event.key == pygame.K_RIGHT:
                self.goto(self.pos + 1)
            elif event.key in (pygame.K_HOME, pygame.K_UP):
                self.goto(0)
            elif event.key in (pygame.K_END, pygame.K_DOWN):
                self.goto(n)
            elif event.key == pygame.K_ESCAPE:
                self.leave()
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            ply = self.move_list.ply_at(event.pos, n)
            if ply is not None:
                self.goto(ply + 1)
                return
            if self.analysis is not None:
                g = self.graph.ply_at(event.pos, len(self.analysis.white_probs))
                if g is not None:
                    self.goto(g)
        elif event.type == pygame.MOUSEWHEEL:
            self.move_list.handle(event, (n + 1) // 2)

    def update(self) -> None:
        task = self.task
        if task is None or not task.done:
            return
        self.task = None
        if task.error is not None:
            self.error = f"Analysis failed: {task.error}"
            log.error("analysis failed: %s", task.error)
        else:
            self.analysis = task.result
            self.status = ""
            if self.analysis.warnings:
                self.error = self.analysis.warnings[0]

    # ------------------------------------------------------------------ draw
    def draw(self, surface: pygame.Surface) -> None:
        app, t, a = self.app, self.app.theme, self.analysis
        board = self.board_at(self.pos)
        last = self.moves[self.pos - 1] if self.pos > 0 else None
        arrow = None
        current = a.moves[self.pos - 1] if a is not None and self.pos > 0 and self.pos - 1 < len(a.moves) else None
        if current is not None and current.label != Label.BEST and current.best_move is not None:
            arrow = current.best_move
        app.view.draw(surface, t, board, last_move=last, arrow=arrow)
        prob = a.white_probs[self.pos] if a is not None and self.pos < len(a.white_probs) else None
        label = score_label(a.white_scores[self.pos]) if prob is not None else ""
        app.eval_bar.draw(surface, t, prob, label, app.view.flipped)

        x, y, pw = app.panel_x, app.margin, self.pw
        h = self.game.headers
        draw_text(surface, f"{h.get('White', '?')} vs {h.get('Black', '?')}  {h.get('Result', '*')}",
                  (x, y), t.small, t.c["text"], max_width=pw)
        if a is not None:
            draw_text(surface, f"Analysis: {a.backend_name}" + (" (cached)" if a.from_cache else ""),
                      (x, y + 20), t.small, (170, 190, 230), max_width=pw)
        if current is not None:
            prefix = f"{current.move_number}." if current.color == chess.WHITE else f"{current.move_number}..."
            col = label_color(t.c, current.label)
            draw_text(surface, f"{prefix} {current.san}: {current.label.value}  "
                      f"({score_label(current.eval_before)} -> {score_label(current.eval_after)})",
                      (x, y + 42), t.font, col, max_width=pw)
            note = ""
            if current.label != Label.BEST and current.best_san:
                note = f"Best was {current.best_san}"
            if current.missed_mate:
                note += " - missed a forced mate"
            elif current.walked_into_mate:
                note += " - allows a forced mate"
            if note:
                draw_text(surface, note.strip(" -"), (x, y + 66), t.small, (200, 200, 200), max_width=pw)
        elif self.pos == 0:
            draw_text(surface, "Start position - use the arrow keys", (x, y + 42), t.small, (200, 200, 200))
        self.graph.draw(surface, t, a.white_probs if a else [], self.pos if a else None)

        sans = self.sans
        labels = None
        if a is not None:
            labels = [(LABEL_SYMBOLS[m.label], label_color(t.c, m.label)) for m in a.moves]
        self.move_list.draw(surface, t, sans, labels, self.pos - 1 if self.pos > 0 else None)

        if a is not None:
            from analysis.report import summarize

            for i, (color, s) in enumerate(summarize(a).items()):
                acc = f"{s.accuracy:.1f}%" if s.accuracy is not None else "-"
                counts = " ".join(f"{LABEL_SYMBOLS[lab]}{n}" for lab, n in s.counts.items())
                draw_text(surface, f"{'White' if color == chess.WHITE else 'Black'} {acc}  {counts}",
                          (x, y + 410 + 22 * i), t.small, t.c["text"], max_width=pw)
        for b in self.buttons:
            b.draw(surface, t)
        if self.task is not None:
            draw_progress(surface, t, pygame.Rect(x, y + 560, pw, 22), self.progress, self.status)
        if self.error:
            draw_text(surface, self.error, (x, app.height - app.margin - 4), t.small, (255, 180, 120),
                      max_width=pw)
