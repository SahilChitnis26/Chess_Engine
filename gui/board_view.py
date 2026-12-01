"""Draws the board, pieces, highlights, arrows and the promotion picker."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import chess
import pygame

from gui.panels import Color, Theme

PROMOTION_PIECES: list[int] = [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]


def piece_filename(piece: chess.Piece) -> str:
    """e.g. White knight -> 'wN.png', black pawn -> 'bP.png'."""
    return ("w" if piece.color == chess.WHITE else "b") + piece.symbol().upper() + ".png"


class BoardView:
    """Renders a chess.Board at ``origin`` with squares of ``square_size`` pixels."""

    def __init__(self, origin: tuple[int, int], square_size: int, assets_dir: Path,
                 colors: dict[str, Color]) -> None:
        self.x, self.y = origin
        self.sq = square_size
        self.colors = colors
        self.flipped = False  # False = White at the bottom
        self.rect = pygame.Rect(self.x, self.y, 8 * square_size, 8 * square_size)
        self.images: dict[str, pygame.Surface] = {}
        for color in chess.COLORS:
            for ptype in chess.PIECE_TYPES:
                name = piece_filename(chess.Piece(ptype, color))
                img = pygame.image.load(str(assets_dir / name))
                if pygame.display.get_surface() is not None:
                    img = img.convert_alpha()
                self.images[name] = pygame.transform.smoothscale(img, (square_size, square_size))

    # ------------------------------------------------------------- geometry
    def square_rect(self, square: chess.Square) -> pygame.Rect:
        file, rank = chess.square_file(square), chess.square_rank(square)
        col = 7 - file if self.flipped else file
        row = rank if self.flipped else 7 - rank
        return pygame.Rect(self.x + col * self.sq, self.y + row * self.sq, self.sq, self.sq)

    def square_at(self, pos: tuple[int, int]) -> chess.Square | None:
        if not self.rect.collidepoint(pos):
            return None
        col = (pos[0] - self.x) // self.sq
        row = (pos[1] - self.y) // self.sq
        file = 7 - col if self.flipped else col
        rank = row if self.flipped else 7 - row
        return chess.square(file, rank)

    # -------------------------------------------------------------- drawing
    def _overlay(self, surface: pygame.Surface, rect: pygame.Rect, color: Color) -> None:
        s = pygame.Surface(rect.size, pygame.SRCALPHA)
        s.fill(color)
        surface.blit(s, rect.topleft)

    def draw(self, surface: pygame.Surface, theme: Theme, board: chess.Board,
             selected: chess.Square | None = None, targets: Sequence[chess.Square] = (),
             last_move: chess.Move | None = None, drag_square: chess.Square | None = None,
             drag_pos: tuple[int, int] | None = None, arrow: chess.Move | None = None) -> None:
        c = self.colors
        for square in chess.SQUARES:
            rect = self.square_rect(square)
            light = (chess.square_file(square) + chess.square_rank(square)) % 2 == 1
            pygame.draw.rect(surface, c["light_square"] if light else c["dark_square"], rect)
        if last_move is not None:
            for sq in (last_move.from_square, last_move.to_square):
                self._overlay(surface, self.square_rect(sq), c["last_move"])
        if selected is not None:
            self._overlay(surface, self.square_rect(selected), c["selected"])
        if board.is_check():
            king = board.king(board.turn)
            if king is not None:
                self._overlay(surface, self.square_rect(king), c["check"])
        self._draw_coords(surface, theme)

        for square, piece in board.piece_map().items():
            if square == drag_square and drag_pos is not None:
                continue
            surface.blit(self.images[piece_filename(piece)], self.square_rect(square))

        for sq in targets:
            rect = self.square_rect(sq)
            dot = pygame.Surface(rect.size, pygame.SRCALPHA)
            if board.piece_at(sq) is not None:
                pygame.draw.circle(dot, c["legal_dot"], (self.sq // 2, self.sq // 2), self.sq // 2 - 2, 6)
            else:
                pygame.draw.circle(dot, c["legal_dot"], (self.sq // 2, self.sq // 2), self.sq // 7)
            surface.blit(dot, rect.topleft)

        if arrow is not None:
            self.draw_arrow(surface, arrow, c["arrow"])

        if drag_square is not None and drag_pos is not None:
            piece = board.piece_at(drag_square)
            if piece is not None:
                img = self.images[piece_filename(piece)]
                surface.blit(img, img.get_rect(center=drag_pos))

    def _draw_coords(self, surface: pygame.Surface, theme: Theme) -> None:
        for i in range(8):
            file_sq = chess.square(i, 0 if not self.flipped else 7)
            rank_sq = chess.square(0 if not self.flipped else 7, i)
            fr = self.square_rect(file_sq)
            rr = self.square_rect(rank_sq)
            light_f = (chess.square_file(file_sq) + chess.square_rank(file_sq)) % 2 == 1
            light_r = (chess.square_file(rank_sq) + chess.square_rank(rank_sq)) % 2 == 1
            col_f = self.colors["dark_square"] if light_f else self.colors["light_square"]
            col_r = self.colors["dark_square"] if light_r else self.colors["light_square"]
            img = theme.small.render(chess.FILE_NAMES[i], True, col_f)
            surface.blit(img, (fr.right - img.get_width() - 3, fr.bottom - img.get_height() - 1))
            img = theme.small.render(chess.RANK_NAMES[i], True, col_r)
            surface.blit(img, (rr.x + 3, rr.y + 2))

    def draw_arrow(self, surface: pygame.Surface, move: chess.Move, color: Color) -> None:
        a = self.square_rect(move.from_square).center
        b = self.square_rect(move.to_square).center
        layer = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        ang = math.atan2(b[1] - a[1], b[0] - a[0])
        head = self.sq * 0.38
        end = (b[0] - head * 0.8 * math.cos(ang), b[1] - head * 0.8 * math.sin(ang))
        pygame.draw.line(layer, color, a, end, max(4, self.sq // 8))
        left = (b[0] - head * math.cos(ang - 0.5), b[1] - head * math.sin(ang - 0.5))
        right = (b[0] - head * math.cos(ang + 0.5), b[1] - head * math.sin(ang + 0.5))
        pygame.draw.polygon(layer, color, [b, left, right])
        surface.blit(layer, (0, 0))

    # ------------------------------------------------------ promotion picker
    def promotion_rects(self, to_square: chess.Square) -> list[pygame.Rect]:
        """Four picker squares stacked from the promotion square toward the board centre."""
        base = self.square_rect(to_square)
        step = self.sq if base.y == self.y else -self.sq
        return [pygame.Rect(base.x, base.y + i * step, self.sq, self.sq) for i in range(4)]

    def draw_promotion(self, surface: pygame.Surface, to_square: chess.Square, color: chess.Color) -> None:
        self._overlay(surface, self.rect, (0, 0, 0, 120))
        for rect, ptype in zip(self.promotion_rects(to_square), PROMOTION_PIECES):
            pygame.draw.rect(surface, (235, 235, 235), rect)
            pygame.draw.rect(surface, (60, 60, 60), rect, 2)
            surface.blit(self.images[piece_filename(chess.Piece(ptype, color))], rect)

    def promotion_choice(self, pos: tuple[int, int], to_square: chess.Square) -> int | None:
        for rect, ptype in zip(self.promotion_rects(to_square), PROMOTION_PIECES):
            if rect.collidepoint(pos):
                return ptype
        return None
