"""Rules: castling, en passant, promotion, game-over conditions, PGN saving, session logic."""
from __future__ import annotations

from pathlib import Path

import chess
import chess.pgn
import pytest

from gui.session import GameSession
from training.game_store import MODE_HVE, MODE_HVH, load_game


def hvh(cfg: dict, tmp_path: Path, fen: str | None = None) -> GameSession:
    s = GameSession(MODE_HVH, "Alice", "Bob", {chess.WHITE, chess.BLACK},
                    save_dir=tmp_path / "games", cfg=cfg)
    if fen:
        s.board.set_fen(fen)
    return s


def play(s: GameSession, *ucis: str) -> None:
    for u in ucis:
        assert s.push(chess.Move.from_uci(u)), f"move {u} rejected in {s.board.fen()}"


# ------------------------------------------------------------------ castling
@pytest.mark.parametrize("fen,move,king_to,rook_to", [
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1", chess.G1, chess.F1),
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1", chess.C1, chess.D1),
    ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8g8", chess.G8, chess.F8),
    ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8c8", chess.C8, chess.D8),
])
def test_castling_both_colors(cfg, tmp_path, fen, move, king_to, rook_to):
    s = hvh(cfg, tmp_path, fen)
    play(s, move)
    assert s.board.piece_type_at(king_to) == chess.KING
    assert s.board.piece_type_at(rook_to) == chess.ROOK


def test_castling_illegal_through_check(cfg, tmp_path):
    s = hvh(cfg, tmp_path, "r3k2r/8/8/8/8/5r2/8/R3K2R w KQkq - 0 1")  # black rook attacks f1
    assert not s.push(chess.Move.from_uci("e1g1"))
    assert s.push(chess.Move.from_uci("e1c1"))


def test_castling_illegal_out_of_check(cfg, tmp_path):
    s = hvh(cfg, tmp_path, "r3k2r/8/8/8/8/4r3/8/R3K2R w KQkq - 0 1")  # white king in check
    assert not s.push(chess.Move.from_uci("e1g1"))
    assert not s.push(chess.Move.from_uci("e1c1"))


def test_castling_rights_lost_after_king_move(cfg, tmp_path):
    s = hvh(cfg, tmp_path, "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    play(s, "e1f1", "a8b8", "f1e1", "b8a8")
    assert not s.push(chess.Move.from_uci("e1g1"))


# ---------------------------------------------------------------- en passant
def test_en_passant_white(cfg, tmp_path):
    s = hvh(cfg, tmp_path)
    play(s, "e2e4", "a7a6", "e4e5", "d7d5", "e5d6")
    assert s.board.piece_at(chess.D5) is None
    assert s.board.piece_type_at(chess.D6) == chess.PAWN


def test_en_passant_black(cfg, tmp_path):
    s = hvh(cfg, tmp_path)
    play(s, "a2a3", "e7e5", "a3a4", "e5e4", "d2d4", "e4d3")
    assert s.board.piece_at(chess.D4) is None
    assert s.board.piece_at(chess.D3) == chess.Piece(chess.PAWN, chess.BLACK)


def test_en_passant_expires(cfg, tmp_path):
    s = hvh(cfg, tmp_path)
    play(s, "e2e4", "a7a6", "e4e5", "d7d5", "h2h3", "h7h6")
    assert not s.push(chess.Move.from_uci("e5d6"))


# ----------------------------------------------------------------- promotion
@pytest.mark.parametrize("piece", [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT])
def test_promotion_white(cfg, tmp_path, piece):
    s = hvh(cfg, tmp_path, "8/P6k/8/8/8/8/8/K7 w - - 0 1")
    assert s.needs_promotion(chess.A7, chess.A8)
    assert not s.push(chess.Move(chess.A7, chess.A8))  # must choose a piece
    assert s.push(chess.Move(chess.A7, chess.A8, promotion=piece))
    assert s.board.piece_at(chess.A8) == chess.Piece(piece, chess.WHITE)


@pytest.mark.parametrize("piece", [chess.QUEEN, chess.KNIGHT])
def test_promotion_black_with_capture(cfg, tmp_path, piece):
    s = hvh(cfg, tmp_path, "7k/8/8/8/8/8/1p6/R6K b - - 0 1")
    assert s.needs_promotion(chess.B2, chess.A1)
    assert s.push(chess.Move(chess.B2, chess.A1, promotion=piece))
    assert s.board.piece_at(chess.A1) == chess.Piece(piece, chess.BLACK)


def test_needs_promotion_false_for_normal_move(cfg, tmp_path):
    s = hvh(cfg, tmp_path)
    assert not s.needs_promotion(chess.E2, chess.E4)


# ---------------------------------------------------------- game-over cases
def test_checkmate_saves_pgn(cfg, tmp_path):
    s = hvh(cfg, tmp_path)
    play(s, "f2f3", "e7e5", "g2g4", "d8h4")  # fool's mate
    assert s.is_over and s.result == "0-1" and s.termination == "checkmate"
    assert s.saved_path is not None and s.saved_path.exists()
    game = load_game(s.saved_path)
    assert game is not None
    h = game.headers
    assert h["White"] == "Alice" and h["Black"] == "Bob" and h["Result"] == "0-1"
    assert h["Mode"] == MODE_HVH and h["Date"].count(".") == 2
    assert [m.uci() for m in game.mainline_moves()] == ["f2f3", "e7e5", "g2g4", "d8h4"]
    assert not s.push(chess.Move.from_uci("e1f2"))  # no moves after game end


def test_stalemate(cfg, tmp_path):
    s = hvh(cfg, tmp_path, "k7/2Q5/8/8/8/8/8/7K w - - 0 1")
    play(s, "h1g1")  # black king on a8 has no moves and is not in check
    assert s.result == "1/2-1/2" and s.termination == "stalemate"


def test_insufficient_material(cfg, tmp_path):
    s = hvh(cfg, tmp_path, "7k/8/8/8/3r4/4K3/8/8 w - - 0 1")
    play(s, "e3d4")  # captures the last rook -> K vs K
    assert s.result == "1/2-1/2" and s.termination == "insufficient material"


def test_sufficient_material_continues(cfg, tmp_path):
    s = hvh(cfg, tmp_path, "7k/8/8/8/3r4/4K3/8/8 w - - 0 1")
    play(s, "e3e2")
    assert s.result is None


def test_threefold_repetition(cfg, tmp_path):
    s = hvh(cfg, tmp_path)
    play(s, "g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8")
    assert s.result == "1/2-1/2" and s.termination == "threefold repetition"


def test_threefold_not_ended_early_but_claimable(cfg, tmp_path):
    s = hvh(cfg, tmp_path)
    play(s, "g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1")
    assert s.result is None  # black *could* repeat, but it hasn't happened yet
    assert s.can_claim_draw() and s.claim_draw()
    assert s.result == "1/2-1/2" and s.termination == "threefold repetition"


def test_fifty_move_rule(cfg, tmp_path):
    s = hvh(cfg, tmp_path, "8/8/8/4k3/8/8/8/R3K3 w - - 99 80")
    play(s, "a1a2")
    assert s.result == "1/2-1/2" and s.termination == "50-move rule"


def test_resign_and_draw_agreement(cfg, tmp_path):
    s = hvh(cfg, tmp_path)
    play(s, "e2e4")
    s.resign(chess.BLACK)
    assert s.result == "1-0" and s.termination == "resignation"
    s2 = hvh(cfg, tmp_path)
    s2.offer_draw(chess.WHITE)
    assert s2.draw_offer_by == chess.WHITE
    s2.decline_draw()
    assert s2.draw_offer_by is None and not s2.accept_draw()
    s2.offer_draw(chess.WHITE)
    assert s2.accept_draw() and s2.result == "1/2-1/2"


def test_illegal_moves_rejected(cfg, tmp_path):
    s = hvh(cfg, tmp_path)
    assert not s.push(chess.Move.from_uci("e2e5"))
    assert not s.push(chess.Move.from_uci("e7e5"))  # wrong side to move
    assert not s.push(chess.Move.from_uci("a1a2"))  # blocked by own pawn
    assert s.board.fen() == chess.STARTING_FEN


def test_every_legal_move_accepted(cfg, tmp_path):
    for fen in [chess.STARTING_FEN,
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8"]:
        base = chess.Board(fen)
        for move in base.legal_moves:
            s = hvh(cfg, tmp_path, fen)
            assert s.push(move)


# ------------------------------------------------------------- undo (HvE)
def test_undo_vs_engine(cfg, tmp_path):
    s = GameSession(MODE_HVE, "Human", "Engine", {chess.WHITE}, save_dir=tmp_path, cfg=cfg)
    play(s, "e2e4", "e7e5")  # human + engine reply
    gen = s.generation
    assert s.undo()
    assert s.board.fen() == chess.STARTING_FEN and s.generation == gen + 1
    play(s, "d2d4")  # engine still thinking -> undo takes back just the human move
    assert s.undo() and s.board.fen() == chess.STARTING_FEN
    assert not s.undo()


def test_undo_not_allowed_in_hvh(cfg, tmp_path):
    s = hvh(cfg, tmp_path)
    play(s, "e2e4")
    assert not s.undo()


def test_san_moves(cfg, tmp_path):
    s = hvh(cfg, tmp_path)
    play(s, "e2e4", "e7e5", "g1f3")
    assert s.san_moves() == ["e4", "e5", "Nf3"]


def test_san_moves_from_custom_start(cfg, tmp_path):
    s = hvh(cfg, tmp_path, "8/P6k/8/8/8/8/8/K7 w - - 0 1")
    play(s, "a7a8q")
    assert s.san_moves() == ["a8=Q"]
