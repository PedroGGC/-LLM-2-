"""CPU unit tests for Onda 5 (Lab 4A) QAT, SinkLoop, DEQ, Tropical & Kaleidoscope primitives."""

from __future__ import annotations

import torch

from llm2.research.principia_lab2b import MorphoChebyFusedBank
from llm2.research.principia_lab4a import (
    GivensButterflyRotation,
    HybridTropicalFFN,
    KaleidoscopeLinear,
    MatryoshkaMorphoLinear,
    VIBBottleneck,
    anderson_step_m2,
    quantize_activation_2bit_ste,
    ying_buzu_secant_step,
)


def test_matryoshka_morpho_and_gb_orthogonality() -> None:
    bank = MorphoChebyFusedBank(64, 64, order=2)
    lyr = MatryoshkaMorphoLinear(bank, depth_z=0.5, group_size=64)
    x = torch.randn(2, 8, 64, requires_grad=True)
    for k in (1, 2, 4):
        lyr.active_planes = k
        y = lyr(x)
        assert y.shape == x.shape and torch.isfinite(y).all()
    y.pow(2).mean().backward()
    assert bank.bases.grad is not None and torch.isfinite(bank.bases.grad).all()

    gb = GivensButterflyRotation(block_size=64)
    z = torch.randn(4, 64)
    rot = gb(z)
    inv = gb(rot, inverse=True)
    # Exact orthogonality: Q^T Q = I
    assert torch.allclose(z, inv, atol=1e-5)
    assert torch.allclose(z.norm(dim=-1), rot.norm(dim=-1), atol=1e-5)


def test_vib_anderson_yingbuzu_trop_and_kfft() -> None:
    vib = VIBBottleneck(64)
    x = torch.randn(2, 8, 64)
    y = vib(x)
    assert y.shape == x.shape and vib.last_kl.item() >= 0.0
    q2 = quantize_activation_2bit_ste(y, group_size=64)
    assert q2.shape == x.shape and torch.isfinite(q2).all()

    x0 = torch.randn(2, 8, 32)
    f0 = 0.5 * x0 + 0.1
    x1 = f0
    f1 = 0.5 * x1 + 0.1
    xa = anderson_step_m2(x0, f0, x1, f1)
    xy = ying_buzu_secant_step(x0, f0, x1, f1)
    assert torch.isfinite(xa).all() and torch.isfinite(xy).all()

    trop = HybridTropicalFFN(32, 64)
    yt = trop(torch.randn(2, 6, 32))
    assert yt.shape == (2, 6, 32) and torch.isfinite(yt).all()

    kfft = KaleidoscopeLinear(48, 64, n_blocks=2)
    yk = kfft(torch.randn(2, 6, 48))
    assert yk.shape == (2, 6, 64) and torch.isfinite(yk).all()
