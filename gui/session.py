"""Game session logic (no pygame): moves, undo, resign, draws, result, PGN saving."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import chess

from training.game_store import MODE_HVE, MODE_HVH, save_game

log = logging.getLogger(__name__)

_TERMINATION_TEXT: dict[chess.Termination, str] = {
    chess.Termination.CHECKMATE: "checkmate",
    chess.Termination.STALEMATE: "stalemate",
    chess.Termination.INSUFFICIENT_MATERIAL: "insufficient material",
    chess.Termination.SEVENTYFIVE_MOVES: "75-move rule",
    chess.Termination.FIVEFOLD_REPETITION: "fivefold repetition",
    chess.Termination.FIFTY_MOVES: "50-move rule",
    chess.Termination.THREEFOLD_REPETITION: "threefold repetition",
}


class GameSession:
    """One game. ``human_colors`` lists the colors controlled by clicks."""

    def __init__(self, mode: str, white: str, black: str, human_colors: set[chess.Color],
                 save_dir: Path | None = None, cfg: dict[str, Any] | None = None) -> None:
        if mode not in (MODE_HVE, MODE_HVH):
            raise ValueError(f"unknown mode {mode!r}")
        self.mode = mode
        self.white = white
        self.black = black
        self.human_colors = set(human_colors)
        self.save_dir = save_dir
        self.cfg = cfg
        self.board = chess.Board()
        self.result: str | None = None          # "1-0", "0-1", "1/2-1/2"
        self.termination: str | None = None
        self.saved_path: Path | None = None
        self.draw_offer_by: chess.Color | None = None
        self.generation = 0                      # bumps on undo/new game so stale engine replies are ignored

    # --------------------------------------------------------------- queries
    @property
    def is_over(self) -> bool:
        return self.result is not None

    def is_human_turn(self) -> bool:
        return not self.is_over and self.board.turn in self.human_colors

    def legal_targets(self, square: chess.Square) -> list[chess.Move]:
        """Legal moves starting on ``square`` for the side to move."""
        return [m for m in self.board.legal_moves if m.from_square == square]

    def needs_promotion(self, from_sq: chess.Square, to_sq: chess.Square) -> bool:
        """True if moving from->to is a legal pawn promotion (so a piece must be chosen)."""
        return chess.Move(from_sq, to_sq, promotion=chess.QUEEN) in self.board.legal_moves

    def status_text(self) -> str:
        if self.is_over:
            winner = {"1-0": "White wins", "0-1": "Black wins"}.get(self.result or "", "Draw")
            return f"{winner} ({self.termination})"
        side = "White" if self.board.turn == chess.WHITE else "Black"
        return f"{side} to move" + (" - check!" if self.board.is_check() else "")

    def san_moves(self) -> list[str]:
        """Move list in SAN."""
        replay = self.board.root()
        out = []
        for move in self.board.move_stack:
            out.append(replay.san(move))
            replay.push(move)
        return out

    # --------------------------------------------------------------- actions
    def push(self, move: chess.Move) -> bool:
        """Play ``move`` if legal and the game is not over. Returns True on success."""
        if self.is_over or move not in self.board.legal_moves:
            return False
        self.board.push(move)
        self.draw_offer_by = None
        self._check_game_over()
        return True

    def can_undo(self) -> bool:
        return self.mode == MODE_HVE and not self.is_over and len(self.board.move_stack) > 0

    def undo(self) -> bool:
        """Vs. engine only: take back moves until it is the human's turn again."""
        if not self.can_undo():
            return False
        self.board.pop()
        while self.board.move_stack and self.board.turn not in self.human_colors:
            self.board.pop()
        self.generation += 1
        return True

    def resign(self, color: chess.Color) -> None:
        if self.is_over:
            return
        self._finish("0-1" if color == chess.WHITE else "1-0", "resignation")

    def can_claim_draw(self) -> bool:
        return not self.is_over and self.board.can_claim_draw()

    def claim_draw(self) -> bool:
        if not self.can_claim_draw():
            return False
        reason = "threefold repetition" if self.board.can_claim_threefold_repetition() else "50-move rule"
        self._finish("1/2-1/2", reason)
        return True

    def offer_draw(self, color: chess.Color) -> None:
        if not self.is_over:
            self.draw_offer_by = color

    def accept_draw(self) -> bool:
        if self.is_over or self.draw_offer_by is None:
            return False
        self._finish("1/2-1/2", "draw agreed")
        return True

    def decline_draw(self) -> None:
        self.draw_offer_by = None

    # -------------------------------------------------------------- internals
    def _check_game_over(self) -> None:
        """End the game on mate/stalemate/insufficient material/75-move/fivefold, and also when
        threefold repetition or the 50-move rule has actually occurred on the board."""
        outcome = self.board.outcome(claim_draw=False)
        if outcome is not None:
            self._finish(outcome.result(), _TERMINATION_TEXT.get(outcome.termination, outcome.termination.name))
        elif self.board.is_repetition(3):
            self._finish("1/2-1/2", "threefold repetition")
        elif self.board.halfmove_clock >= 100:
            self._finish("1/2-1/2", "50-move rule")

    def _finish(self, result: str, termination: str) -> None:
        self.result = result
        self.termination = termination
        self.draw_offer_by = None
        self.generation += 1
        try:
            self.saved_path = save_game(self.board, self.mode, self.white, self.black, result,
                                        termination, directory=self.save_dir, cfg=self.cfg)
        except OSError:
            log.exception("could not save game")
