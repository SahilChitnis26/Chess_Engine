"""Summary and plain-text report for a GameAnalysis (accuracy %, counts per label)."""
from __future__ import annotations

from dataclasses import dataclass, field

import chess

from analysis.analyzer import LABEL_ORDER, LABEL_SYMBOLS, GameAnalysis, Label
from engine.scoring import score_label


@dataclass
class PlayerSummary:
    name: str
    moves: int
    accuracy: float | None
    counts: dict[Label, int] = field(default_factory=dict)


def summarize(analysis: GameAnalysis) -> dict[chess.Color, PlayerSummary]:
    """Accuracy and label counts for each player."""
    out: dict[chess.Color, PlayerSummary] = {}
    for color, header in ((chess.WHITE, "White"), (chess.BLACK, "Black")):
        mine = [m for m in analysis.moves if m.color == color]
        counts = {label: sum(1 for m in mine if m.label == label) for label in LABEL_ORDER}
        out[color] = PlayerSummary(analysis.headers.get(header, header), len(mine), analysis.accuracy(color),
                                   counts)
    return out


def _move_prefix(m) -> str:
    return f"{m.move_number}." if m.color == chess.WHITE else f"{m.move_number}..."


def text_report(analysis: GameAnalysis) -> str:
    """ASCII report (safe in a Windows console): header, one line per move, summary table."""
    h = analysis.headers
    lines = [
        f"{h.get('White', 'White')} vs {h.get('Black', 'Black')}  result {h.get('Result', '*')}",
        f"Backend: {analysis.backend_name}" + ("  (cached)" if analysis.from_cache else ""),
    ]
    if analysis.start_fen != chess.STARTING_FEN:
        lines.append(f"Start position: {analysis.start_fen}")
    for w in analysis.warnings:
        lines.append(f"Warning: {w}")
    lines.append("")
    for m in analysis.moves:
        best = "" if m.label == Label.BEST or m.best_san is None else f"  best {m.best_san}"
        note = "  (missed mate)" if m.missed_mate else ("  (walked into mate)" if m.walked_into_mate else "")
        lines.append(f"{_move_prefix(m):>6} {m.san:<8} {LABEL_SYMBOLS[m.label]:<2} {m.label.value:<10} "
                     f"dW {m.delta_w:.2f}  eval {score_label(m.eval_before)} -> {score_label(m.eval_after)}"
                     f"{best}{note}")
    if not analysis.moves:
        lines.append("(no moves to analyse)")
    lines.append("")
    summary = summarize(analysis)
    header = f"{'Player':<24}{'Accuracy':>9}  " + " ".join(f"{l.value[:5]:>5}" for l in LABEL_ORDER)
    lines.append(header)
    for color in (chess.WHITE, chess.BLACK):
        s = summary[color]
        acc = f"{s.accuracy:.1f}%" if s.accuracy is not None else "-"
        name = s.name.encode("ascii", "replace").decode()[:23]
        lines.append(f"{name:<24}{acc:>9}  " + " ".join(f"{s.counts[l]:>5}" for l in LABEL_ORDER))
    return "\n".join(lines).encode("ascii", "replace").decode()
