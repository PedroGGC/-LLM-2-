"""Deterministic CPU unit tests for Onda 2 (Lab 2B) Principia Lumina modules."""

from __future__ import annotations

import torch

from llm2.research.principia_lab2b import (
    HaarWaveletFFN,
    IPFrameLinear,
    MonarchLinear,
    MorphoChebyFusedBank,
    MorphoChebyFusedLinear,
    RevNetCouplingBlock,
    SinglePassMHC,
    SpineAstrocyticMLP,
    babbage_diff_depth_weights,
    sinkhorn_doubly_stochastic,
    topk_sparsify_innovation,
)


def test_morpho_fused_and_babbage_diff_exact_equivalence() -> None:
    torch.manual_seed(0)
    bank = MorphoChebyFusedBank(32, 48, order=2)
    b0, b1 = bank.bases[0], bank.bases[1]
    ws_babbage = babbage_diff_depth_weights(b0, b1, n_layers=8)
    for l_idx in range(8):
        z = -1.0 + 2.0 * (l_idx / 7.0)
        lin = MorphoChebyFusedLinear(bank, depth_z=z)
        w_cheby = bank.effective_weight(lin.coeffs)
        assert torch.allclose(w_cheby, ws_babbage[l_idx], atol=1e-5)

    x = torch.randn(2, 8, 32, requires_grad=True)
    y = MorphoChebyFusedLinear(bank, depth_z=0.5)(x)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_monarch_linear_shape_and_grad() -> None:
    torch.manual_seed(1)
    m = MonarchLinear(64, 128, n_blocks=8)
    x = torch.randn(2, 6, 64, requires_grad=True)
    y = m(x)
    assert y.shape == (2, 6, 128)
    y.pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_pc_sparse_innovation_and_mhc_doubly_stochastic() -> None:
    torch.manual_seed(2)
    d = torch.randn(2, 4, 32, requires_grad=True)
    s = topk_sparsify_innovation(d, keep_frac=0.25)
    assert (s.detach() != 0).float().mean().item() == 0.25
    s.sum().backward()
    assert d.grad is not None and torch.isfinite(d.grad).all()

    mhc = SinglePassMHC(32, n_streams=4)
    mat = sinkhorn_doubly_stochastic(mhc.h_logits, n_iters=6)
    assert torch.allclose(mat.sum(dim=-1), torch.ones(4), atol=1e-3)
    assert torch.allclose(mat.sum(dim=-2), torch.ones(4), atol=1e-3)


def test_ipframe_and_spine_astrocytic_causality() -> None:
    torch.manual_seed(3)
    kf = torch.nn.Parameter(torch.randn(32, 32) * 0.05)
    pf = IPFrameLinear(kf)
    x = torch.randn(2, 16, 32, requires_grad=True)
    y = pf(x)
    (y.pow(2).mean() + 0.01 * pf.delta_l1_loss()).backward()
    assert pf.delta.grad is not None and torch.isfinite(pf.delta.grad).all()

    astro = SpineAstrocyticMLP(32, 64, n_routed=7, block_size=8)
    x1 = torch.randn(2, 16, 32)
    x2 = x1.clone()
    x2[:, 8:, :] += 5.0
    y1 = astro(x1)
    y2 = astro(x2)
    assert astro.last_block_union_fraction == 0.25
    assert torch.allclose(y1[:, :8, :], y2[:, :8, :], atol=1e-5)


def test_haar_ffn_causal_and_revnet_exact_inverse() -> None:
    torch.manual_seed(4)
    haar = HaarWaveletFFN(32, 64)
    x1 = torch.randn(2, 10, 32)
    x2 = x1.clone()
    x2[:, 5:, :] += 4.0
    assert torch.allclose(haar(x1)[:, :5, :], haar(x2)[:, :5, :], atol=1e-5)

    rev = RevNetCouplingBlock(half_dim=16, n_heads=2, hidden_dim=32)
    a = torch.randn(2, 8, 16)
    b = torch.randn(2, 8, 16)
    y1, y2 = rev(a, b)
    a_rec, b_rec = rev.inverse(y1, y2)
    assert torch.allclose(a, a_rec, atol=1e-5)
    assert torch.allclose(b, b_rec, atol=1e-5)
