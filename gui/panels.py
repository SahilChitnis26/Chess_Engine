"""Reusable pygame widgets: buttons, text inputs, move list, eval bar, eval graph, progress bar."""
from __future__ import annotations

from typing import Callable, Sequence

import pygame

Color = tuple[int, ...]


class Theme:
    """Colors and fonts shared by all widgets."""

    def __init__(self, colors: dict[str, Sequence[int]]) -> None:
        self.c: dict[str, Color] = {k: tuple(v) for k, v in colors.items()}
        self.font = pygame.font.SysFont(None, 26)
        self.small = pygame.font.SysFont(None, 21)
        self.big = pygame.font.SysFont(None, 44)
        self.mono = pygame.font.SysFont("menlo,consolas,couriernew,monospace", 16)


def fit_text(text: str, font: pygame.font.Font, max_width: int) -> str:
    """Shorten ``text`` with an ellipsis so it renders no wider than ``max_width`` pixels."""
    if font.size(text)[0] <= max_width:
        return text
    while text and font.size(text + "...")[0] > max_width:
        text = text[:-1]
    return text + "..."


def draw_text(surface: pygame.Surface, text: str, pos: tuple[int, int], font: pygame.font.Font,
              color: Color, center: bool = False, max_width: int | None = None) -> pygame.Rect:
    if max_width is not None:
        text = fit_text(text, font, max_width)
    img = font.render(text, True, color)
    rect = img.get_rect(center=pos) if center else img.get_rect(topleft=pos)
    surface.blit(img, rect)
    return rect


class Button:
    """Clickable button. ``enabled`` may be a bool or a zero-argument callable."""

    def __init__(self, rect: pygame.Rect | tuple[int, int, int, int], label: str | Callable[[], str],
                 on_click: Callable[[], None], enabled: bool | Callable[[], bool] = True,
                 visible: bool | Callable[[], bool] = True) -> None:
        self.rect = pygame.Rect(rect)
        self._label = label
        self.on_click = on_click
        self._enabled = enabled
        self._visible = visible

    @property
    def label(self) -> str:
        return self._label() if callable(self._label) else self._label

    @property
    def enabled(self) -> bool:
        return bool(self._enabled() if callable(self._enabled) else self._enabled) and self.visible

    @property
    def visible(self) -> bool:
        return bool(self._visible() if callable(self._visible) else self._visible)

    def handle(self, event: pygame.event.Event) -> bool:
        """Run the callback if this event clicks the button. Returns True if consumed."""
        if (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                and self.enabled and self.rect.collidepoint(event.pos)):
            self.on_click()
            return True
        return False

    def draw(self, surface: pygame.Surface, theme: Theme) -> None:
        if not self.visible:
            return
        hover = self.rect.collidepoint(pygame.mouse.get_pos())
        key = "button_disabled" if not self.enabled else ("button_hover" if hover else "button")
        pygame.draw.rect(surface, theme.c[key], self.rect, border_radius=6)
        color = theme.c["text"] if self.enabled else (130, 130, 130)
        draw_text(surface, self.label, self.rect.center, theme.small, color, center=True)


class TextInput:
    """Single-line text field."""

    def __init__(self, rect: tuple[int, int, int, int], text: str = "", placeholder: str = "",
                 max_len: int = 200) -> None:
        self.rect = pygame.Rect(rect)
        self.text = text
        self.placeholder = placeholder
        self.max_len = max_len
        self.active = False

    def handle(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.active = self.rect.collidepoint(event.pos)
            return self.active
        if event.type == pygame.KEYDOWN and self.active:
            if event.key == pygame.K_BACKSPACE:
                self.text = self.text[:-1]
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_ESCAPE, pygame.K_TAB):
                self.active = False
            elif event.key == pygame.K_v and (event.mod & (pygame.KMOD_CTRL | pygame.KMOD_META)):
                self._paste()
            elif event.unicode and event.unicode.isprintable() and len(self.text) < self.max_len:
                self.text += event.unicode
            return True
        return False

    def _paste(self) -> None:
        try:
            if not pygame.scrap.get_init():
                pygame.scrap.init()
            raw = pygame.scrap.get(pygame.SCRAP_TEXT)
            if raw:
                pasted = raw.decode("utf-8", errors="ignore").replace("\x00", "").strip()
                self.text = (self.text + pasted)[: self.max_len]
        except pygame.error:
            pass

    def draw(self, surface: pygame.Surface, theme: Theme) -> None:
        pygame.draw.rect(surface, (30, 30, 34), self.rect, border_radius=4)
        pygame.draw.rect(surface, (120, 160, 255) if self.active else (90, 90, 100), self.rect, 2,
                         border_radius=4)
        shown = self.text or self.placeholder
        color = theme.c["text"] if self.text else (120, 120, 120)
        img = theme.small.render(shown + ("|" if self.active else ""), True, color)
        # keep the end of long text visible
        clip = max(0, img.get_width() - (self.rect.width - 12))
        surface.blit(img, (self.rect.x + 6, self.rect.centery - img.get_height() // 2),
                     area=pygame.Rect(clip, 0, self.rect.width - 12, img.get_height()))


class MoveList:
    """Scrollable two-column move list. Optional per-ply labels/colours and a highlighted ply."""

    ROW_H = 22

    def __init__(self, rect: tuple[int, int, int, int]) -> None:
        self.rect = pygame.Rect(rect)
        self.scroll = 0          # first visible row
        self._follow = True
        self._last_current: int | None = -2

    def handle(self, event: pygame.event.Event, n_rows: int) -> bool:
        if event.type == pygame.MOUSEWHEEL and self.rect.collidepoint(pygame.mouse.get_pos()):
            visible = self.rect.height // self.ROW_H
            self.scroll = max(0, min(max(0, n_rows - visible), self.scroll - event.y))
            self._follow = self.scroll >= max(0, n_rows - visible)
            return True
        return False

    def ply_at(self, pos: tuple[int, int], n_moves: int) -> int | None:
        """Index of the move clicked at ``pos`` (0-based ply), or None."""
        if not self.rect.collidepoint(pos):
            return None
        row = (pos[1] - self.rect.y) // self.ROW_H + self.scroll
        col = 0 if pos[0] < self.rect.x + 40 + (self.rect.width - 40) // 2 else 1
        ply = row * 2 + col
        return ply if ply < n_moves else None

    def draw(self, surface: pygame.Surface, theme: Theme, sans: list[str],
             labels: list[tuple[str, Color]] | None = None, current: int | None = None) -> None:
        pygame.draw.rect(surface, (35, 35, 40), self.rect, border_radius=4)
        n_rows = (len(sans) + 1) // 2
        visible = self.rect.height // self.ROW_H
        if labels is not None or current is not None:  # review mode: follow the cursor when it moves
            if current != self._last_current:
                self._last_current = current
                row = (current // 2) if current is not None else 0
                if row < self.scroll:
                    self.scroll = row
                elif row >= self.scroll + visible:
                    self.scroll = row - visible + 1
        elif self._follow:
            self.scroll = max(0, n_rows - visible)
        col_w = (self.rect.width - 40) // 2
        for r in range(self.scroll, min(n_rows, self.scroll + visible)):
            y = self.rect.y + (r - self.scroll) * self.ROW_H + 3
            draw_text(surface, f"{r + 1}.", (self.rect.x + 6, y), theme.small, (150, 150, 150))
            for c in range(2):
                ply = r * 2 + c
                if ply >= len(sans):
                    break
                x = self.rect.x + 40 + c * col_w
                if ply == current:
                    pygame.draw.rect(surface, (80, 90, 130), (x - 3, y - 2, col_w - 4, self.ROW_H - 2),
                                     border_radius=3)
                draw_text(surface, sans[ply], (x, y), theme.small, theme.c["text"])
                if labels and ply < len(labels):
                    sym, color = labels[ply]
                    if sym:
                        img = theme.mono.render(sym, True, (15, 15, 15))
                        w = max(18, img.get_width() + 8)
                        pill = pygame.Rect(0, 0, w, 17)
                        pill.center = (x + col_w - 20, y + 8)
                        pygame.draw.rect(surface, color, pill, border_radius=8)
                        surface.blit(img, img.get_rect(center=pill.center))


class EvalBar:
    """Vertical evaluation bar. ``white_prob`` is White's win probability in [0, 1]."""

    def __init__(self, rect: tuple[int, int, int, int]) -> None:
        self.rect = pygame.Rect(rect)

    def draw(self, surface: pygame.Surface, theme: Theme, white_prob: float | None,
             label: str = "", flipped: bool = False) -> None:
        pygame.draw.rect(surface, (60, 60, 60), self.rect)
        if white_prob is None:
            return
        p = min(1.0, max(0.0, white_prob))
        white_h = int(self.rect.height * p)
        if flipped:  # White at the top
            pygame.draw.rect(surface, (240, 240, 240), (self.rect.x, self.rect.y, self.rect.width, white_h))
            pygame.draw.rect(surface, (30, 30, 30), (self.rect.x, self.rect.y + white_h, self.rect.width,
                                                     self.rect.height - white_h))
        else:
            pygame.draw.rect(surface, (30, 30, 30), (self.rect.x, self.rect.y, self.rect.width,
                                                     self.rect.height - white_h))
            pygame.draw.rect(surface, (240, 240, 240), (self.rect.x, self.rect.bottom - white_h,
                                                        self.rect.width, white_h))
        if label:
            img = theme.mono.render(label, True, (200, 60, 60))
            img = pygame.transform.rotate(img, 90)
            surface.blit(img, img.get_rect(center=self.rect.center))


class EvalGraph:
    """Line graph of White's win probability across the game."""

    def __init__(self, rect: tuple[int, int, int, int]) -> None:
        self.rect = pygame.Rect(rect)

    def ply_at(self, pos: tuple[int, int], n_points: int) -> int | None:
        if not self.rect.collidepoint(pos) or n_points < 2:
            return None
        frac = (pos[0] - self.rect.x) / max(1, self.rect.width)
        return int(round(frac * (n_points - 1)))

    def draw(self, surface: pygame.Surface, theme: Theme, white_probs: list[float],
             current: int | None = None) -> None:
        pygame.draw.rect(surface, (35, 35, 40), self.rect)
        mid = self.rect.y + self.rect.height // 2
        pygame.draw.line(surface, (90, 90, 90), (self.rect.x, mid), (self.rect.right, mid))
        if len(white_probs) < 2:
            return
        n = len(white_probs)
        pts = [
            (self.rect.x + int(i * (self.rect.width - 1) / (n - 1)),
             self.rect.bottom - 1 - int(p * (self.rect.height - 2)))
            for i, p in enumerate(white_probs)
        ]
        poly = [(self.rect.x, self.rect.bottom)] + pts + [(self.rect.right - 1, self.rect.bottom)]
        pygame.draw.polygon(surface, (200, 200, 200), poly)
        pygame.draw.lines(surface, (255, 255, 255), False, pts, 2)
        if current is not None and 0 <= current < n:
            x = pts[current][0]
            pygame.draw.line(surface, (120, 160, 255), (x, self.rect.y), (x, self.rect.bottom), 2)


def draw_progress(surface: pygame.Surface, theme: Theme, rect: pygame.Rect, fraction: float,
                  text: str = "") -> None:
    """Horizontal progress bar."""
    pygame.draw.rect(surface, (35, 35, 40), rect, border_radius=4)
    inner = pygame.Rect(rect.x, rect.y, int(rect.width * max(0.0, min(1.0, fraction))), rect.height)
    pygame.draw.rect(surface, (90, 150, 240), inner, border_radius=4)
    if text:
        draw_text(surface, text, rect.center, theme.small, theme.c["text"], center=True,
                  max_width=rect.width - 8)
