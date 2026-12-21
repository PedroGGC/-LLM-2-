"""Deterministic CPU unit tests for Principia Lumina primitives."""

from __future__ import annotations

import torch

from llm2.research.principia_primitives import (
    DASCAMLP,
    MorphoChebyBank,
    MorphoChebyLinear,
    SignedResidualBitPlaneLinear,
    SlowAstrocyticMLP,
    SymplecticCKDALayer,
    hadamard_transform_last_dim,
)


def test_hadamard_is_orthogonal_involution() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 128)
    hx = hadamard_transform_last_dim(x, block_size=64)
    hhx = hadamard_transform_last_dim(hx, block_size=64)
    assert torch.allclose(x, hhx, atol=1e-5)
    assert torch.allclose(x.norm(dim=-1), hx.norm(dim=-1), atol=1e-5)


def test_signed_residual_bitplane_monotonic_error_and_hadamard() -> None:
    torch.manual_seed(1)
    w = torch.randn(32, 64)
    x = torch.randn(3, 64)
    y_ref = torch.nn.functional.linear(x, w)

    ref_power = float(y_ref.pow(2).mean().item())
    for use_had in (False, True):
        layer = SignedResidualBitPlaneLinear(64, 32, n_planes=4, group_size=32, use_hadamard=use_had)
        layer.pack_from_float_weight(w)
        errs = []
        for k in (1, 2, 3, 4):
            yk = layer(x, planes=k)
            assert torch.isfinite(yk).all()
            errs.append(float((yk - y_ref).pow(2).mean().item()) / ref_power)
        # Residual planes must strictly reduce relative MSE as more planes are read
        assert errs[0] > errs[1] > errs[2] > errs[3], f"non-monotonic rel MSE: {errs}"
        assert errs[3] < 0.05


def test_morpho_cheby_zero_materialization_and_grad() -> None:
    torch.manual_seed(2)
    bank = MorphoChebyBank(32, 48, order=3)
    l0 = MorphoChebyLinear(bank, depth_z=-1.0)
    l1 = MorphoChebyLinear(bank, depth_z=1.0)
    x = torch.randn(2, 8, 32, requires_grad=True)
    y = l0(x) + l1(x)
    assert y.shape == (2, 8, 48)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in bank.bases)


def test_dasca_mlp_forward_backward() -> None:
    torch.manual_seed(3)
    mlp = DASCAMLP(32, 64)
    x = torch.randn(2, 6, 32, requires_grad=True)
    y = mlp(x)
    assert y.shape == x.shape
    y.pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_slow_astrocytic_causality_and_weight_union() -> None:
    torch.manual_seed(4)
    astro = SlowAstrocyticMLP(32, 64, n_experts=8, top_k=2, block_size=16, mode="astrocytic")
    x1 = torch.randn(2, 32, 32)
    x2 = x1.clone()
    x2[:, 16:, :] = torch.randn(2, 16, 32)  # modify future block only

    y1 = astro(x1)
    assert astro.last_block_union_fraction == 0.25  # exactly top_k/n_experts = 2/8
    y2 = astro(x2)
    # First block output must be strictly identical (no future leakage)
    assert torch.allclose(y1[:, :16, :], y2[:, :16, :], atol=1e-5)

    # Per-token routing over 16 tokens should touch strictly more than 25% of experts
    per_tok = SlowAstrocyticMLP(32, 64, n_experts=8, top_k=2, block_size=16, mode="per_token")
    _ = per_tok(x1)
    assert per_tok.last_block_union_fraction > 0.25


def test_symplectic_ckda_causality_and_grad() -> None:
    torch.manual_seed(5)
    layer = SymplecticCKDALayer(32, n_heads=4, use_so2_binding=True, action_heads=1)
    x1 = torch.randn(2, 10, 32, requires_grad=True)
    y1 = layer(x1)
    assert y1.shape == x1.shape
    y1.sum().backward()
    assert x1.grad is not None and torch.isfinite(x1.grad).all()

    # Causality check: perturbing t>=5 must not change t<5
    with torch.no_grad():
        x2 = x1.detach().clone()
        x2[:, 5:, :] += 3.0
        y1_eval = layer(x1.detach())
        y2_eval = layer(x2)
        assert torch.allclose(y1_eval[:, :5, :], y2_eval[:, :5, :], atol=1e-5)
