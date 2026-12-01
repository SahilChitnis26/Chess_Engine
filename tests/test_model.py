"""Model forward pass, illegal-move masking, device selection, checkpoints."""
from __future__ import annotations

import chess
import torch

from engine.encoding import NUM_PLANES, POLICY_SIZE, encode_board, legal_move_mask, move_to_index
from engine.model import ChessNet, build_model, load_checkpoint, masked_policy, save_checkpoint, select_device


def small_net() -> ChessNet:
    return ChessNet(channels=16, res_blocks=2, policy_channels=2, value_hidden=32)


def test_forward_shapes_random_board():
    net = small_net().eval()
    x = torch.from_numpy(encode_board(chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")))
    p, v = net(x.unsqueeze(0))
    assert p.shape == (1, POLICY_SIZE) and v.shape == (1,)
    assert -1.0 <= v.item() <= 1.0
    p, v = net(torch.randn(5, NUM_PLANES, 8, 8))
    assert p.shape == (5, POLICY_SIZE) and v.shape == (5,)


def test_default_config_model(cfg):
    net = build_model(cfg).eval()
    p, v = net(torch.zeros(2, NUM_PLANES, 8, 8))
    assert p.shape == (2, POLICY_SIZE)


def test_illegal_moves_masked():
    board = chess.Board()
    mask = torch.from_numpy(legal_move_mask(board)).unsqueeze(0)
    logits = torch.randn(1, POLICY_SIZE) * 5
    logits[0, 0] = 1000.0  # huge logit on an illegal move (a1a1)
    probs = masked_policy(logits, mask)
    assert probs[~mask].sum().item() == 0.0
    assert torch.isclose(probs.sum(), torch.tensor(1.0))
    e4 = move_to_index(chess.Move.from_uci("e2e4"), chess.WHITE)
    assert probs[0, e4] > 0


def test_masking_no_legal_moves_gives_zeros():
    mask = torch.zeros(1, POLICY_SIZE, dtype=torch.bool)
    probs = masked_policy(torch.randn(1, POLICY_SIZE), mask)
    assert probs.sum().item() == 0.0


def test_select_device():
    assert select_device("cpu").type == "cpu"
    assert select_device("auto").type in ("cpu", "cuda", "mps")
    assert select_device("bogus").type == "cpu"


def test_checkpoint_round_trip(tmp_path):
    net = small_net().eval()
    path = save_checkpoint(net, tmp_path / "sub" / "m.pt", {"note": "x"})
    loaded, meta = load_checkpoint(path)
    assert meta["note"] == "x" and loaded.hparams == net.hparams
    x = torch.randn(3, NUM_PLANES, 8, 8)
    with torch.no_grad():
        a, b = net(x), loaded(x)
    assert torch.allclose(a[0], b[0]) and torch.allclose(a[1], b[1])
