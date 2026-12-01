"""Board -> tensor and move <-> index encoding.

Perspective: every position is encoded from the side to move's point of view. When Black is
to move, the board is mirrored vertically (square ^ 56) and colours are swapped, so "our"
pieces always move up the board. Moves are mirrored the same way.

Input planes (19 x 8 x 8), indexed [plane, rank, file] in the oriented frame:
    0-5   our pawns, knights, bishops, rooks, queens, king
    6-11  their pawns, knights, bishops, rooks, queens, king
    12    side to move (all ones if White to move, zeros if Black)
    13    we may castle kingside       14  we may castle queenside
    15    they may castle kingside     16  they may castle queenside
    17    en passant target square (one-hot)
    18    halfmove clock / 100 (all squares)

Move index (POLICY_SIZE = 4168 outputs), in the oriented frame:
    from_square * 64 + to_square                      for all normal moves and queen promotions
    4096 + (from_file * 3 + (to_file - from_file + 1)) * 3 + p
                                                      for underpromotions, p = 0 knight, 1 bishop, 2 rook
"""
from __future__ import annotations

import chess
import numpy as np

NUM_PLANES: int = 19
POLICY_SIZE: int = 4096 + 8 * 3 * 3  # 4168
_UNDERPROMOS: list[int] = [chess.KNIGHT, chess.BISHOP, chess.ROOK]


def _orient(square: chess.Square, turn: chess.Color) -> chess.Square:
    return square if turn == chess.WHITE else chess.square_mirror(square)


def encode_board(board: chess.Board) -> np.ndarray:
    """Encode ``board`` as a float32 array of shape (NUM_PLANES, 8, 8)."""
    planes = np.zeros((NUM_PLANES, 8, 8), dtype=np.float32)
    us = board.turn
    for square, piece in board.piece_map().items():
        sq = _orient(square, us)
        offset = 0 if piece.color == us else 6
        planes[offset + piece.piece_type - 1, chess.square_rank(sq), chess.square_file(sq)] = 1.0
    if us == chess.WHITE:
        planes[12] = 1.0
    them = not us
    planes[13] = float(board.has_kingside_castling_rights(us))
    planes[14] = float(board.has_queenside_castling_rights(us))
    planes[15] = float(board.has_kingside_castling_rights(them))
    planes[16] = float(board.has_queenside_castling_rights(them))
    if board.ep_square is not None and board.has_legal_en_passant():
        ep = _orient(board.ep_square, us)
        planes[17, chess.square_rank(ep), chess.square_file(ep)] = 1.0
    planes[18] = min(board.halfmove_clock, 100) / 100.0
    return planes


def move_to_index(move: chess.Move, turn: chess.Color) -> int:
    """Index of ``move`` (played by side ``turn``) in the policy vector."""
    f = _orient(move.from_square, turn)
    t = _orient(move.to_square, turn)
    if move.promotion is not None and move.promotion != chess.QUEEN:
        from_file = chess.square_file(f)
        direction = chess.square_file(t) - from_file + 1  # 0, 1, 2
        if not (0 <= direction <= 2):
            raise ValueError(f"invalid promotion move {move}")
        return 4096 + (from_file * 3 + direction) * 3 + _UNDERPROMOS.index(move.promotion)
    return f * 64 + t


def index_to_move(index: int, board: chess.Board) -> chess.Move:
    """Inverse of :func:`move_to_index` for the side to move in ``board``.

    The result is not guaranteed to be legal; check ``move in board.legal_moves``.
    Raises ValueError for indices that cannot be a move (out of range or off the board).
    """
    if not 0 <= index < POLICY_SIZE:
        raise ValueError(f"policy index out of range: {index}")
    turn = board.turn
    if index >= 4096:
        rest = index - 4096
        piece = _UNDERPROMOS[rest % 3]
        rest //= 3
        direction, from_file = rest % 3, rest // 3
        to_file = from_file + direction - 1
        if not 0 <= to_file <= 7:
            raise ValueError(f"policy index {index} points off the board")
        f = chess.square(from_file, 6)
        t = chess.square(to_file, 7)
        return chess.Move(_orient(f, turn), _orient(t, turn), promotion=piece)
    f, t = divmod(index, 64)
    from_sq, to_sq = _orient(f, turn), _orient(t, turn)
    promotion = None
    piece = board.piece_at(from_sq)
    if (piece is not None and piece.piece_type == chess.PAWN and piece.color == turn
            and chess.square_rank(t) == 7):
        promotion = chess.QUEEN
    return chess.Move(from_sq, to_sq, promotion=promotion)


def legal_move_mask(board: chess.Board) -> np.ndarray:
    """Boolean array (POLICY_SIZE,) that is True for every legal move's index."""
    mask = np.zeros(POLICY_SIZE, dtype=bool)
    for move in board.legal_moves:
        mask[move_to_index(move, board.turn)] = True
    return mask
