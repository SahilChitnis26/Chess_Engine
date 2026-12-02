"""Main pygame application: start menu, game screen, mode switching."""
from __future__ import annotations

import logging
import random
import threading
from pathlib import Path
from typing import Any, Callable

import chess
import pygame

from engine.config import get_path, load_config
from engine.player import Engine
from engine.scoring import engine_score_win_prob, score_label
from analysis.analyzer import select_backend
from gui.analysis_view import AnalysisScreen
from gui.board_view import BoardView
from gui.panels import Button, EvalBar, MoveList, TextInput, Theme, draw_text
from gui.session import GameSession
from training.game_store import MODE_HVE, MODE_HVH, build_game, list_played_games, load_game

log = logging.getLogger(__name__)

EVAL_BAR_W = 22
DRAW_OFFER_PLAYOUTS = 100  # MCTS budget for deciding on a draw offer (alpha-beta uses depth 1)


class BackgroundTask:
    """Runs ``fn(stop_event)`` in a daemon thread; poll ``done``/``result``/``error`` from the GUI loop."""

    def __init__(self, fn: Callable[[threading.Event], Any], tag: Any = None) -> None:
        self.tag = tag
        self.result: Any = None
        self.error: BaseException | None = None
        self.done = False
        self.progress = 0.0
        self.stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(fn,), daemon=True)
        self._thread.start()

    def _run(self, fn: Callable[[threading.Event], Any]) -> None:
        try:
            self.result = fn(self.stop_event)
        except BaseException as exc:  # noqa: BLE001 - report any failure to the GUI
            if type(exc).__name__ in ("AnalysisCancelled", "TrainingCancelled"):
                log.debug("background task cancelled")
            else:
                log.exception("background task failed")
            self.error = exc
        finally:
            self.done = True

    def cancel(self) -> None:
        self.stop_event.set()

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout)


class App:
    """Top-level application. Screens: 'menu', 'game'."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or load_config()
        g = self.cfg["gui"]
        pygame.init()
        pygame.display.set_caption("Chess Engine")
        self.sq = int(g["square_size"])
        self.margin = int(g["margin"])
        board_px = 8 * self.sq
        self.board_origin = (self.margin + EVAL_BAR_W + 10, self.margin)
        self.panel_x = self.board_origin[0] + board_px + self.margin
        self.width = self.panel_x + int(g["panel_width"]) + self.margin
        self.height = board_px + 2 * self.margin
        self.screen = pygame.display.set_mode((self.width, self.height))
        self.clock = pygame.time.Clock()
        self.theme = Theme(g["colors"])
        self.view = BoardView(self.board_origin, self.sq, get_path(self.cfg, "assets"), self.theme.c)
        self.eval_bar = EvalBar((self.margin, self.margin, EVAL_BAR_W, board_px))
        self.running = True
        self.screen_name = "menu"
        self.message = ""

        # menu state
        self.menu_color = "White"
        self.menu_difficulty = self.cfg["search"]["default_difficulty"]
        self.name_white = TextInput((0, 0, 200, 30), "White", "White player")
        self.name_black = TextInput((0, 0, 200, 30), "Black", "Black player")
        self.pgn_path = TextInput((0, 0, 420, 30), "", "path/to/game.pgn")
        self.menu_buttons: list[Button] = []
        self.recent_buttons: list[Button] = []

        # game state
        self.session: GameSession | None = None
        self.engine: Engine | None = None
        self.engine_task: BackgroundTask | None = None
        self.eval_engine: Engine | None = None
        self.eval_task: BackgroundTask | None = None
        self.eval_white_prob: float | None = None
        self.eval_label = ""
        self.eval_for_fen: str | None = None
        self.show_eval = bool(g["hvh_show_eval"])
        self.auto_flip = bool(g["hvh_auto_flip"])
        self.selected: chess.Square | None = None
        self.dragging = False
        self.drag_pos: tuple[int, int] | None = None
        self.pending_promotion: tuple[chess.Square, chess.Square] | None = None
        self.game_buttons: list[Button] = []
        self.engine_failed = False
        self.engine_loading: BackgroundTask | None = None   # Engine construction (may load a model)
        self.eval_loading: BackgroundTask | None = None
        self.draw_task: BackgroundTask | None = None
        self.train_task: BackgroundTask | None = None        # survives game/menu changes
        self.analysis_screen: AnalysisScreen | None = None
        self.backend_factory = select_backend                 # replaceable in tests
        self.train_status = ""
        self.engine_notice = ""                             # persistent note, e.g. fallback reason
        self._claim_cache: tuple[Any, bool] = (None, False)
        self.move_list = MoveList((self.panel_x, self.margin + 116, int(g["panel_width"]), 288))
        self._build_menu()

    # =================================================================== menu
    def _build_menu(self) -> None:
        x = self.panel_x - 8 * self.sq - 10
        x = max(self.margin, x)
        y0 = 120
        cycle_color = lambda: setattr(self, "menu_color",  # noqa: E731
                                      {"White": "Black", "Black": "Random", "Random": "White"}[self.menu_color])
        diffs = list(self.cfg["search"]["difficulties"])
        cycle_diff = lambda: setattr(self, "menu_difficulty",  # noqa: E731
                                     diffs[(diffs.index(self.menu_difficulty) + 1) % len(diffs)])
        self.menu_buttons = [
            Button((x, y0 + 40, 220, 36), "Human vs Engine", self.start_hve),
            Button((x + 240, y0 + 40, 160, 36), lambda: f"Play as: {self.menu_color}", cycle_color),
            Button((x + 420, y0 + 40, 180, 36), lambda: f"Difficulty: {self.menu_difficulty}", cycle_diff),
            Button((x, y0 + 170, 220, 36), "Human vs Human", self.start_hvh),
            Button((x + 660, y0 + 300, 100, 30), "Open PGN", self.open_pgn_from_input),
        ]
        self.name_white.rect.topleft = (x + 240, y0 + 173)
        self.name_black.rect.topleft = (x + 460, y0 + 173)
        self.pgn_path.rect.topleft = (x + 230, y0 + 300)
        self.evaluator_hint = self._evaluator_hint()  # computed once per menu visit, not per frame
        self.recent_buttons = []
        recent = list(reversed(list_played_games(cfg=self.cfg)))[:6]
        for i, path in enumerate(recent):
            self.recent_buttons.append(
                Button((x, y0 + 345 + i * 34, 420, 30), path.name, lambda p=path: self.open_analysis_file(p))
            )
        self.menu_buttons.append(
            Button((x, y0 + 300, 220, 30), "Analyze last game", self.open_last_game,
                   enabled=bool(recent))
        )

    def _evaluator_hint(self) -> str:
        """Which evaluator a new engine would use (cheap: does not load the model)."""
        from engine.config import resolve_model_path

        path = resolve_model_path(self.cfg, self.cfg["engine"]["model"])
        if path is None:
            return "material (no promoted model yet)"
        if not path.is_file():
            return f"material ({path.name} not found)"
        return f"network ({path.name}, loaded when the game starts)"

    def draw_menu(self) -> None:
        t = self.theme
        x = max(self.margin, self.panel_x - 8 * self.sq - 10)
        draw_text(self.screen, "Chess Engine", (x, 40), t.big, t.c["text"])
        draw_text(self.screen, "1. Human vs Engine", (x, 130), t.font, t.c["text"])
        draw_text(self.screen, f"Evaluator: {self.evaluator_hint}", (x + 240, 205), t.small, (170, 190, 230))
        draw_text(self.screen, "2. Human vs Human (names below)", (x, 260), t.font, t.c["text"])
        draw_text(self.screen, "3. Analysis - load the last game, a recent game, or any PGN", (x, 390),
                  t.font, t.c["text"])
        for b in self.menu_buttons + self.recent_buttons:
            b.draw(self.screen, t)
        for ti in (self.name_white, self.name_black, self.pgn_path):
            ti.draw(self.screen, t)
        if self.message:
            draw_text(self.screen, self.message, (x, self.height - 26), t.small, (255, 180, 120))
        elif self.train_status:
            draw_text(self.screen, self.train_status, (x, self.height - 26), t.small, (150, 220, 150))

    def handle_menu_event(self, event: pygame.event.Event) -> None:
        for ti in (self.name_white, self.name_black, self.pgn_path):
            ti.handle(event)
        if event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) \
                and self.pgn_path.text:
            self.open_pgn_from_input()
            return
        for b in self.menu_buttons + self.recent_buttons:
            if b.handle(event):
                return

    # ======================================================== starting games
    def _make_engine(self, difficulty: str | None = None) -> Engine | None:
        try:
            return Engine(self.cfg, difficulty=difficulty)
        except Exception as exc:  # noqa: BLE001
            log.exception("could not create engine")
            self.message = f"Engine error: {exc}"
            return None

    def start_hve(self) -> None:
        color_name = self.menu_color if self.menu_color != "Random" else random.choice(["White", "Black"])
        human = chess.WHITE if color_name == "White" else chess.BLACK
        self.engine = None
        white, black = ("Human", "Engine") if human == chess.WHITE else ("Engine", "Human")
        self.session = GameSession(MODE_HVE, white, black, {human}, cfg=self.cfg)
        self.view.flipped = human == chess.BLACK
        self._enter_game()
        cfg, diff, session = self.cfg, self.menu_difficulty, self.session
        # Building the engine may import torch and load a checkpoint: keep it off the main thread.
        self.engine_loading = BackgroundTask(lambda stop: Engine(cfg, difficulty=diff), tag=session)

    def start_hvh(self) -> None:
        white = self.name_white.text.strip() or "White"
        black = self.name_black.text.strip() or "Black"
        self.engine = None
        self.session = GameSession(MODE_HVH, white, black, {chess.WHITE, chess.BLACK}, cfg=self.cfg)
        self.view.flipped = False
        self._enter_game()

    def new_game(self) -> None:
        """Restart with the same mode and settings."""
        if self.session is None:
            return
        if self.session.mode == MODE_HVE:
            self.start_hve()
        else:
            self.start_hvh()

    def _enter_game(self) -> None:
        self._cancel_tasks()
        self.selected = None
        self.dragging = False
        self.pending_promotion = None
        self.eval_white_prob = None
        self.eval_for_fen = None
        self.message = ""
        self.engine_failed = False
        self.engine_notice = ""
        self.engine_loading = None
        self.draw_task = None
        self.eval_engine = None   # rebuilt per game so a newly trained model is picked up
        self.eval_loading = None
        self.screen_name = "game"
        self._build_game_buttons()

    def _cancel_tasks(self) -> None:
        for task in (self.engine_task, self.eval_task, self.draw_task):
            if task is not None:
                task.cancel()
        self.engine_task = None
        self.eval_task = None
        self.draw_task = None
        self.engine_loading = None  # a load still running is simply ignored

    def to_menu(self) -> None:
        self._cancel_tasks()
        self.screen_name = "menu"
        self.message = ""
        self._build_menu()

    # ============================================================ game screen
    def _build_game_buttons(self) -> None:
        s = self.session
        assert s is not None
        x = self.panel_x
        w = (int(self.cfg["gui"]["panel_width"]) - 10) // 2
        y = self.margin + 410
        hve = s.mode == MODE_HVE
        resign_color = lambda: (next(iter(s.human_colors)) if hve else s.board.turn)  # noqa: E731

        def draw_action() -> None:
            if self._claimable():
                s.claim_draw()
            elif hve:
                self.engine_draw_offer()
            else:
                s.offer_draw(s.board.turn)

        self.game_buttons = [
            Button((x, y, w, 34), "New Game", self.new_game),
            Button((x + w + 10, y, w, 34), "Menu", self.to_menu),
            Button((x, y + 42, w, 34), "Undo", self.undo, enabled=lambda: hve and s.can_undo()),
            Button((x + w + 10, y + 42, w, 34), "Resign", lambda: s.resign(resign_color()),
                   enabled=lambda: not s.is_over),
            Button((x, y + 84, w, 34),
                   lambda: "Claim draw" if self._claimable() else "Offer draw", draw_action,
                   enabled=lambda: not s.is_over and (self._claimable() or (
                       s.draw_offer_by is None and self.engine_task is None and self.draw_task is None
                       and not (hve and self.engine is None)))),
            Button((x + w + 10, y + 84, w, 34), "Flip board", self.flip),
            Button((x, y + 126, w, 34), "Analyze Game", self.analyze_current,
                   enabled=lambda: len(s.board.move_stack) > 0),
            Button((x + w + 10, y + 168, w, 34),
                   lambda: "Training..." if self.train_task is not None else "Train on my games",
                   self.start_training, enabled=lambda: self.train_task is None,
                   visible=lambda: s.is_over),
        ]
        if not hve:
            self.game_buttons += [
                Button((x + w + 10, y + 126, w, 34),
                       lambda: f"Eval bar: {'on' if self.show_eval else 'off'}", self.toggle_eval),
                Button((x, y + 168, w, 34), lambda: f"Auto-flip: {'on' if self.auto_flip else 'off'}",
                       self.toggle_auto_flip),
                Button((x, self.margin + 80, w, 26), "Accept draw", s.accept_draw,
                       visible=lambda: s.draw_offer_by is not None),
                Button((x + w + 10, self.margin + 80, w, 26), "Decline", s.decline_draw,
                       visible=lambda: s.draw_offer_by is not None),
            ]

    def _claimable(self) -> bool:
        """Cached ``can_claim_draw`` (it is expensive and button lambdas run every frame)."""
        s = self.session
        if s is None or s.is_over:
            return False
        key = (s.generation, s.board.fen(), len(s.board.move_stack))
        if self._claim_cache[0] != key:
            self._claim_cache = (key, s.can_claim_draw())
        return self._claim_cache[1]

    def start_training(self) -> None:
        """Fine-tune on saved games in a background thread (the GUI keeps running)."""
        if self.train_task is not None:
            return
        cfg = self.cfg
        self.train_status = "Preparing training..."

        def job(stop: threading.Event) -> Any:
            # Imports torch and hashes every saved game: keep it all off the main thread.
            from training.game_store import untrained_games
            from training.train import finetune_on_played_games

            n = len(untrained_games(cfg))  # untrainable games are recorded as skipped after one attempt
            if n == 0:
                return "no-games"
            self.train_status = f"Training on {n} new game(s)..."

            def progress(frac: float, text: str) -> None:
                self.train_status = f"Training: {text}"
            return finetune_on_played_games(cfg, stop_event=stop, progress=progress)
        self.train_task = BackgroundTask(job)

    def _poll_training(self) -> None:
        task = self.train_task
        if task is None or not task.done:
            return
        self.train_task = None
        from engine.config import get_path

        if task.error is not None:
            self.train_status = f"Training failed: {task.error}"
        elif task.result == "no-games":
            self.train_status = "No new games to train on."
        elif task.result is None:
            self.train_status = "No trainable moves in the new games."
        elif str(self.cfg["engine"]["model"]).lower() == "auto":
            self.train_status = "Saved latest.pt. Run evaluate to promote it."
        else:
            self.train_status = "Saved latest.pt."
            self.eval_engine = None  # next engines pick up the new model
        self.evaluator_hint = self._evaluator_hint()

    def _engine_ready(self, engine: Engine) -> None:
        """Attach a freshly built engine to the current game (called on the main thread)."""
        s = self.session
        assert s is not None
        self.engine = engine
        if chess.WHITE in s.human_colors:
            s.black = engine.name
        else:
            s.white = engine.name
        if engine.fallback_reason and engine.fallback_reason != "no promoted model yet":
            self.engine_notice = _short_notice(engine.fallback_reason)

    def flip(self) -> None:
        self.view.flipped = not self.view.flipped

    def toggle_eval(self) -> None:
        self.show_eval = not self.show_eval
        self.eval_for_fen = None

    def toggle_auto_flip(self) -> None:
        self.auto_flip = not self.auto_flip

    def undo(self) -> None:
        if self.session and self.session.undo():
            if self.engine_task is not None:
                self.engine_task.cancel()
                self.engine_task = None
            self.selected = None
            self.pending_promotion = None

    def engine_draw_offer(self) -> None:
        """Engine accepts a draw if it evaluates its own position below the configured threshold."""
        s, eng = self.session, self.engine
        if s is None or eng is None or self.draw_task is not None:
            return
        board = s.board.copy()
        self.message = "Engine is considering the draw offer..."
        # a quick look, not a full move search (MCTS ignores depth, so cap its playouts too)
        self.draw_task = BackgroundTask(
            lambda stop: eng.evaluate(board, depth=1, playouts=DRAW_OFFER_PLAYOUTS, stop_event=stop),
            tag=(s, s.generation, board.fen()))

    def _finish_draw_offer(self, task: BackgroundTask) -> None:
        s = self.session
        if s is None or task.tag != (s, s.generation, s.board.fen()) or s.is_over:
            self.message = ""
            return  # position changed meanwhile: the offer lapses
        if task.error is not None:
            self.message = f"Engine error: {task.error}"
            return
        engine_color = not next(iter(s.human_colors))
        threshold = int(self.cfg["engine"]["draw_accept_below_cp"])
        if task.result.pov(engine_color).score(mate_score=100000) < threshold:
            s.offer_draw(not engine_color)
            s.accept_draw()
            self.message = "Engine accepted the draw."
        else:
            self.message = "Engine declined the draw."

    def analyze_current(self) -> None:
        """Review the current game (finished or not) without saving it; Back returns to the game."""
        s = self.session
        if s is None or not s.board.move_stack:
            return
        game = build_game(s.board.copy(), s.mode, s.white, s.black, s.result or "*", s.termination)
        # Stop a running engine search (it restarts on its turn when we come back) but keep an
        # engine that is still loading, a pending draw offer, and the eval-bar engine.
        if self.engine_task is not None:
            self.engine_task.cancel()
            self.engine_task = None
        self.eval_for_fen = None  # re-request the eval bar on return
        self._open_analysis(game, back=self._back_to_game)

    def _back_to_game(self) -> None:
        self.analysis_screen = None
        self.screen_name = "game"
        self.selected = None
        self.pending_promotion = None

    def _open_analysis(self, game: chess.pgn.Game, back: Callable[[], None]) -> None:
        if self.analysis_screen is not None:
            self.analysis_screen.cancel()
        self.analysis_screen = AnalysisScreen(self, game, back)
        self.screen_name = "analysis"

    def open_last_game(self) -> None:
        games = list_played_games(cfg=self.cfg)
        if games:
            self.open_analysis_file(games[-1])

    def open_pgn_from_input(self) -> None:
        text = self.pgn_path.text.strip().strip('"').strip("'")
        if text:
            self.open_analysis_file(Path(text).expanduser())

    def open_analysis_file(self, path: Path) -> None:
        path = Path(path)
        if not path.is_file():
            self.message = f"File not found: {path}"
            return
        try:
            game = load_game(path)
        except OSError as exc:
            self.message = f"Cannot read {path.name}: {exc}"
            return
        if game is None or not any(True for _ in game.mainline_moves()):
            self.message = f"No moves to analyse in {path.name}"
            return
        self.message = ""
        self._open_analysis(game, back=self._analysis_to_menu)

    def _analysis_to_menu(self) -> None:
        self.analysis_screen = None
        self.to_menu()

    # ------------------------------------------------------------- input
    def _try_move(self, from_sq: chess.Square, to_sq: chess.Square) -> bool:
        s = self.session
        assert s is not None
        if s.needs_promotion(from_sq, to_sq):
            self.pending_promotion = (from_sq, to_sq)
            return True
        move = chess.Move(from_sq, to_sq)
        if s.push(move):
            self._after_move()
            return True
        return False

    def _after_move(self) -> None:
        self.selected = None
        self.message = ""
        s = self.session
        if s and s.mode == MODE_HVH and self.auto_flip and not s.is_over:
            self.view.flipped = s.board.turn == chess.BLACK

    def handle_game_event(self, event: pygame.event.Event) -> None:
        s = self.session
        assert s is not None
        for b in self.game_buttons:
            if b.handle(event):
                return
        self.move_list.handle(event, (len(s.board.move_stack) + 1) // 2)

        if self.pending_promotion is not None:
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                from_sq, to_sq = self.pending_promotion
                choice = self.view.promotion_choice(event.pos, to_sq)
                self.pending_promotion = None
                if choice is not None and s.push(chess.Move(from_sq, to_sq, promotion=choice)):
                    self._after_move()
                else:
                    self.selected = None
            return

        if not s.is_human_turn():
            return
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            sq = self.view.square_at(event.pos)
            if sq is None:
                self.selected = None
                return
            piece = s.board.piece_at(sq)
            if self.selected is not None and sq != self.selected and \
                    any(m.to_square == sq for m in s.legal_targets(self.selected)):
                self._try_move(self.selected, sq)  # click-to-move
                return
            if piece is not None and piece.color == s.board.turn:
                self.selected = sq
                self.dragging = True
                self.drag_pos = event.pos
            else:
                self.selected = None
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self.drag_pos = event.pos
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1 and self.dragging:
            self.dragging = False
            self.drag_pos = None
            sq = self.view.square_at(event.pos)
            if self.selected is not None and sq is not None and sq != self.selected:
                if any(m.to_square == sq for m in s.legal_targets(self.selected)):
                    self._try_move(self.selected, sq)  # drag-and-drop

    # ------------------------------------------------------------- update
    def update_game(self) -> None:
        s = self.session
        assert s is not None
        if self.engine_loading is not None and self.engine_loading.done:
            task, self.engine_loading = self.engine_loading, None
            if task.tag is s:
                if task.error is not None:
                    self.engine_failed = True
                    self.message = f"Engine error: {task.error}"
                else:
                    self._engine_ready(task.result)
        if self.draw_task is not None and self.draw_task.done:
            task, self.draw_task = self.draw_task, None
            self._finish_draw_offer(task)
        # Engine move (vs. engine mode)
        if s.is_over and self.engine_task is not None:  # resign/draw while the engine was thinking
            self.engine_task.cancel()
            self.engine_task = None
        if s.mode == MODE_HVE and self.engine is not None and not s.is_over and not self.engine_failed:
            if self.engine_task is None and not s.is_human_turn():
                board, eng = s.board.copy(), self.engine
                self.engine_task = BackgroundTask(lambda stop: eng.choose_move(board, stop), tag=s.generation)
            elif self.engine_task is not None and self.engine_task.done:
                task, self.engine_task = self.engine_task, None
                if task.error is not None:
                    self.engine_failed = True  # don't retry every frame; New Game resets this
                    self.message = f"Engine error: {task.error}"
                elif task.tag == s.generation and task.result is not None:
                    if s.push(task.result):
                        self._after_move()
        # Live eval bar (human vs human, toggle)
        if s.mode == MODE_HVH and self.show_eval and not s.is_over:
            fen = s.board.fen()
            if self.eval_task is None and self.eval_for_fen != fen:
                if self.eval_engine is None:
                    if self.eval_loading is None:
                        cfg = self.cfg
                        self.eval_loading = BackgroundTask(lambda stop: Engine(cfg, difficulty="easy"))
                    elif self.eval_loading.done:
                        task, self.eval_loading = self.eval_loading, None
                        if task.error is None:
                            self.eval_engine = task.result
                        else:
                            self.show_eval = False
                            self.message = f"Eval bar unavailable: {task.error}"
                if self.eval_engine is not None:
                    board, eng = s.board.copy(), self.eval_engine
                    self.eval_for_fen = fen
                    self.eval_task = BackgroundTask(lambda stop: eng.evaluate(board), tag=fen)
            elif self.eval_task is not None and self.eval_task.done:
                task, self.eval_task = self.eval_task, None
                if task.error is None and task.result is not None and task.tag == s.board.fen():
                    white = task.result.white()
                    self.eval_white_prob = engine_score_win_prob(white)
                    self.eval_label = _score_label(white)

    def draw_game(self) -> None:
        s = self.session
        assert s is not None
        t = self.theme
        targets = [m.to_square for m in s.legal_targets(self.selected)] if self.selected is not None else []
        last = s.board.move_stack[-1] if s.board.move_stack else None
        self.view.draw(self.screen, t, s.board, self.selected, targets, last,
                       self.selected if self.dragging else None, self.drag_pos)
        if self.pending_promotion is not None:
            self.view.draw_promotion(self.screen, self.pending_promotion[1], s.board.turn)
        if s.mode == MODE_HVH and self.show_eval:
            self.eval_bar.draw(self.screen, t, self.eval_white_prob, self.eval_label, self.view.flipped)

        x, y = self.panel_x, self.margin
        pw = int(self.cfg["gui"]["panel_width"])
        white = "Engine" if s.mode == MODE_HVE and chess.WHITE not in s.human_colors else s.white
        black = "Engine" if s.mode == MODE_HVE and chess.BLACK not in s.human_colors else s.black
        draw_text(self.screen, f"{white} (W) vs {black} (B)", (x, y), t.small, t.c["text"], max_width=pw)
        draw_text(self.screen, s.status_text(), (x, y + 26), t.font, t.c["text"], max_width=pw)
        if s.mode == MODE_HVE:
            if self.engine is not None:
                label = f"Engine: {self.engine.evaluator.name}, {self.engine.difficulty}"
            elif self.engine_loading is not None:
                label = "Loading engine..."
            else:
                label = "Engine unavailable"
            draw_text(self.screen, label, (x, y + 76), t.small, (170, 190, 230), max_width=pw)
            if self.engine_notice:
                draw_text(self.screen, self.engine_notice, (x, y + 94), t.small, (255, 180, 120), max_width=pw)
        if self.engine_task is not None:
            dots = "." * (1 + (pygame.time.get_ticks() // 400) % 3)
            draw_text(self.screen, f"Engine thinking{dots}", (x, y + 54), t.small, (160, 200, 255))
        if s.draw_offer_by is not None:
            who = "White" if s.draw_offer_by == chess.WHITE else "Black"
            draw_text(self.screen, f"{who} offers a draw:", (x, y + 56), t.small, (255, 220, 120))
        if s.is_over and s.saved_path is not None:
            draw_text(self.screen, f"Saved: {s.saved_path.name}", (x, y + 54), t.small, (150, 220, 150),
                      max_width=pw)
        self.move_list.draw(self.screen, t, s.san_moves())
        for b in self.game_buttons:
            b.draw(self.screen, t)
        if self.train_status:
            draw_text(self.screen, self.train_status, (x, self.height - self.margin - 21), t.small,
                      (150, 220, 150), max_width=pw)
        if self.message:
            draw_text(self.screen, self.message, (x, self.height - self.margin - 4), t.small, (255, 180, 120),
                      max_width=pw)

    # ============================================================ main loop
    def step(self, events: list[pygame.event.Event] | None = None) -> None:
        """Process one frame (events, update, draw). Exposed for tests/automation."""
        for event in events if events is not None else pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif self.screen_name == "menu":
                self.handle_menu_event(event)
            elif self.screen_name == "game":
                self.handle_game_event(event)
            elif self.screen_name == "analysis" and self.analysis_screen is not None:
                self.analysis_screen.handle(event)
        self._poll_training()
        if self.screen_name == "game":
            self.update_game()
        elif self.screen_name == "analysis" and self.analysis_screen is not None:
            self.analysis_screen.update()
        self.screen.fill(self.theme.c["background"])
        if self.screen_name == "menu":
            self.draw_menu()
        elif self.screen_name == "game":
            self.draw_game()
        elif self.screen_name == "analysis" and self.analysis_screen is not None:
            self.analysis_screen.draw(self.screen)
        pygame.display.flip()

    def run(self) -> None:
        fps = int(self.cfg["gui"]["fps"])
        while self.running:
            self.step()
            self.clock.tick(fps)
        self._cancel_tasks()
        if self.analysis_screen is not None and self.analysis_screen.task is not None:
            self.analysis_screen.cancel()
            self.analysis_screen.task.join(timeout=5.0)  # don't leave Stockfish running
        if self.train_task is not None:
            self.train_task.cancel()  # unsaved training is discarded; nothing is marked as trained
            self.train_task.join(timeout=15.0)  # let it stop cleanly (releases the training lock)
        pygame.quit()


def _short_notice(reason: str, max_name: int = 12) -> str:
    """Compact fallback note that keeps the exception type and shortens only the filename."""
    import re

    def short(name: str) -> str:
        return name if len(name) <= max_name else name[: max_name - 3] + "..."

    m = re.match(r"failed to load (.+?) \((\w+)\)$", reason)
    if m:
        return f"Using material: {short(m.group(1))} ({m.group(2)})"
    m = re.match(r"model not found: (.+)$", reason)
    if m:
        return f"Using material: {short(m.group(1))} not found"
    return f"Using material: {reason}"


def _score_label(score: chess.engine.Score) -> str:
    return score_label(score)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    App().run()


if __name__ == "__main__":
    main()
