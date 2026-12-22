"""CPU unit tests for Onda 3 (Lab 3A) memory & O(1) architecture primitives."""

from __future__ import annotations

import torch

from llm2.research.principia_lab3a import (
    AntikytheraCKDALayer,
    DifferentialCKDALayer,
    ECCStateLayer,
    KoopmanCKDALayer,
    WelchDAMLayer,
    benchmark_long_context_routing,
    poincare_distance_fp32,
)


def test_ckda_variants_shapes_and_finite_grads() -> None:
    x = torch.randn(2, 16, 64, requires_grad=True)
    for cls in (AntikytheraCKDALayer, WelchDAMLayer, ECCStateLayer, DifferentialCKDALayer):
        layer = cls(dim=64, n_heads=4, action_heads=1)
        y = layer(x)
        assert y.shape == x.shape
        assert torch.isfinite(y).all()
        loss = y.pow(2).mean()
        if isinstance(layer, WelchDAMLayer):
            loss = loss + 0.01 * layer.last_welch_loss
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        x.grad.zero_()


def test_koopman_and_poincare_stability() -> None:
    x = torch.randn(2, 32, 32)
    koop = KoopmanCKDALayer(dim=32)
    y = koop(x)
    assert y.shape == x.shape and torch.isfinite(y).all()

    # Extreme near-boundary points must stay finite in FP32 Poincare distance
    u = torch.ones(4, 16) * 5.0
    v = -torch.ones(4, 16) * 5.0
    d = poincare_distance_fp32(u, v)
    assert d.shape == (4,) and torch.isfinite(d).all() and (d > 0).all()


def test_long_context_routing_smoke_cpu() -> None:
    res = benchmark_long_context_routing(512, n_heads=2, head_dim=32, page_size=32, top_pages=4, device=torch.device("cpu"))
    assert res["qsa_needle_cos"] > 0.8
    assert res["mapped_loci_ms"] >= 0.0
