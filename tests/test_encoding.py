"""Board encoding shape/perspective and move <-> index round trips."""
from __future__ import annotations

import random

import chess
import numpy as np
import pytest

from engine.encoding import (NUM_PLANES, POLICY_SIZE, encode_board, index_to_move, legal_move_mask,
                             move_to_index)

POSITIONS = [
    chess.STARTING_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",   # castling-heavy
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",           # en passant
    "rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 3",            # en passant (Black)
    "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N w - - 0 1",                                  # promotions
    "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
]


def test_shape_and_dtype():
    x = encode_board(chess.Board())
    assert x.shape == (NUM_PLANES, 8, 8) and x.dtype == np.float32
    assert x[:12].sum() == 32
    assert x[0].sum() == 8 and x[6].sum() == 8  # our pawns / their pawns


def test_perspective_flip_is_symmetric():
    # After 1.e4 e5 the position is mirror-symmetric, so both sides' encodings
    # (ignoring the side-to-move plane) must be identical.
    b = chess.Board()
    b.push_san("e4")
    b.push_san("e5")
    white_view = encode_board(b)
    b2 = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2")
    black_view = encode_board(b2)
    assert np.array_equal(np.delete(white_view, 12, 0), np.delete(black_view, 12, 0))
    assert white_view[12].all() and not black_view[12].any()


def test_black_to_move_pieces_oriented():
    b = chess.Board()
    b.push_san("e4")  # black to move: black's pawns should be on (oriented) rank 1
    x = encode_board(b)
    assert x[0, 1].sum() == 8           # our (black) pawns on oriented rank 2
    assert x[5, 0, 4] == 1.0            # our king on oriented e1
    assert x[6, 4, 4] == 1.0            # their (white) e4 pawn mirrors to e5 (rank index 4)


def test_castling_and_ep_planes():
    x = encode_board(chess.Board(POSITIONS[3]))
    assert x[13:17].min() == 1.0
    assert x[17].sum() == 1 and x[17, 5, 5] == 1.0  # f6
    no_rights = encode_board(chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 50 60"))
    assert no_rights[13:18].sum() == 0
    assert no_rights[18, 0, 0] == pytest.approx(0.5)


@pytest.mark.parametrize("fen", POSITIONS)
def test_round_trip_every_legal_move(fen):
    board = chess.Board(fen)
    seen = set()
    for move in board.legal_moves:
        idx = move_to_index(move, board.turn)
        assert 0 <= idx < POLICY_SIZE
        assert idx not in seen, f"collision for {move}"
        seen.add(idx)
        assert index_to_move(idx, board) == move


def test_round_trip_random_games():
    rng = random.Random(0)
    for _ in range(20):
        board = chess.Board()
        while not board.is_game_over() and board.ply() < 200:
            moves = list(board.legal_moves)
            for move in moves:
                assert index_to_move(move_to_index(move, board.turn), board) == move
            board.push(rng.choice(moves))


def test_mask_matches_legal_moves():
    for fen in POSITIONS:
        board = chess.Board(fen)
        mask = legal_move_mask(board)
        assert mask.sum() == board.legal_moves.count()


def test_index_out_of_range():
    with pytest.raises(ValueError):
        index_to_move(POLICY_SIZE, chess.Board())
    with pytest.raises(ValueError):
        index_to_move(-1, chess.Board())


def test_off_board_underpromotion_indices_raise():
    board = chess.Board("n1n5/PPPk4/8/8/8/8/4Kppp/5N1N w - - 0 1")
    for idx in (4096, 4097, 4098, 4165, 4166, 4167):  # a-file capture-left / h-file capture-right
        with pytest.raises(ValueError):
            index_to_move(idx, board)


def test_every_index_decodes_or_raises_valueerror():
    for board in (chess.Board(), chess.Board("n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1")):
        for idx in range(POLICY_SIZE):
            try:
                move = index_to_move(idx, board)
            except ValueError:
                continue
            _ = move in board.legal_moves  # must not raise IndexError
            move.uci()
