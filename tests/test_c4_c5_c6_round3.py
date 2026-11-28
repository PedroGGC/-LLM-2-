"""CPU unit tests for C4 (Engram multi-head + prefetch), C5 (Polar Express + NorMuon), C6 (INT4 u32/SwiGLU), and Round 3 (E5/E7)."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from llm2.architectures.engram_offload import EngramTableCPU
from llm2.architectures.round3_experiments import Round3MiniLM
from llm2.architectures.triton_quarot import (
    quarot_int4_linear,
    quarot_int4_linear_u32,
    quarot_int4_swiglu_linear,
)
from llm2.optim import MuonAdamW, _zeropower_via_newtonschulz5


def test_c4_engram_multihead_canonical_causality_and_prefetch():
    torch.manual_seed(0)
    canon = torch.arange(64, dtype=torch.int64)
    canon[10] = 5  # token 10 canonicalizes to 5
    engram = EngramTableCPU(
        num_entries=128,
        engram_dim=16,
        d_model=32,
        pin_memory=False,
        dtype=torch.float32,
        num_heads=4,
        use_trigram=True,
        canonical_map=canon,
    )
    ids_a = torch.tensor([[1, 5, 7, 12, 20]], dtype=torch.long)
    ids_b = torch.tensor([[1, 10, 7, 12, 33]], dtype=torch.long)  # pos 1 equivalent via canon; pos 4 differs
    h_a = engram.hash_ngrams(ids_a)
    h_b = engram.hash_ngrams(ids_b)
    assert h_a.shape == (1, 5, 4)
    # Causal + canonical: positions 0..3 must match identically even though pos 4 differs
    assert torch.equal(h_a[:, :4], h_b[:, :4])

    hidden = torch.randn(1, 5, 32)
    out_sync = engram(hidden, ids_a)
    handle = engram.prefetch_async(ids_a, hidden.device)
    out_async = engram.consume_prefetch(hidden, handle)
    assert torch.allclose(out_sync, out_async, atol=1e-6)


def test_c5_polar_express_and_normuon_converge():
    torch.manual_seed(42)
    g = torch.randn(32, 64)
    u_ns = _zeropower_via_newtonschulz5(g, steps=5, polar_express=False)
    u_pe = _zeropower_via_newtonschulz5(g, steps=5, polar_express=True)
    # Polar Express singular values should be tightly clustered near 1.0
    sv_pe = torch.linalg.svdvals(u_pe)
    assert torch.isfinite(u_pe).all() and sv_pe.min() > 0.7 and sv_pe.max() < 1.3
    assert u_ns.shape == u_pe.shape == g.shape

    w = torch.nn.Parameter(torch.randn(32, 32) * 0.2)
    target = torch.eye(32)
    opt = MuonAdamW(
        [{"params": [w], "use_muon": True, "weight_decay": 0.0}],
        lr=0.05,
        betas=(0.9, 0.95),
        eps=1e-8,
        polar_express=True,
        normuon=True,
    )
    loss0 = F.mse_loss(w, target).item()
    for _ in range(15):
        opt.zero_grad()
        loss = F.mse_loss(w, target)
        loss.backward()
        opt.step()
    assert F.mse_loss(w, target).item() < loss0 * 0.5


def test_c6_quarot_u32_and_swiglu_cpu_parity():
    torch.manual_seed(7)
    N, K, G = 32, 64, 32
    x = torch.randn(1, K)
    wg = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8)
    sg = torch.randn(N, K // G).abs() * 0.1
    wu = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8)
    su = torch.randn(N, K // G).abs() * 0.1

    y_ref = quarot_int4_linear(x, wg, sg, None, G, use_triton=False)
    y_u32 = quarot_int4_linear_u32(x, wg, sg, None, G, use_triton=False)
    assert torch.allclose(y_ref, y_u32, atol=1e-5)

    g_ref = quarot_int4_linear(x, wg, sg, None, G, use_triton=False)
    u_ref = quarot_int4_linear(x, wu, su, None, G, use_triton=False)
    swiglu_ref = F.silu(g_ref) * u_ref
    swiglu_fused = quarot_int4_swiglu_linear(x, wg, sg, wu, su, G, use_triton=False)
    assert torch.allclose(swiglu_ref, swiglu_fused, atol=1e-5)


def test_round3_e5_and_e7_strict_causality_and_grad():
    torch.manual_seed(123)
    for cfg in (
        {"use_mhc": True, "use_post_sdpa_gate": True, "use_canon_conv": True, "fenwick_stride": 0, "activation": "silu"},
        {"use_mhc": False, "use_post_sdpa_gate": False, "use_canon_conv": False, "fenwick_stride": 2, "activation": "relu2"},
    ):
        model = Round3MiniLM(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, hidden_dim=64, **cfg)
        ids_a = torch.randint(0, 64, (2, 12))
        ids_b = ids_a.clone()
        ids_b[:, 7:] = (ids_b[:, 7:] + 1) % 64  # perturb future tokens only

        out_a = model(ids_a)
        out_b = model(ids_b)
        assert torch.allclose(out_a[:, :7], out_b[:, :7], atol=1e-5), f"Causality leak in {cfg}"

        loss = F.cross_entropy(out_a[:, :-1].reshape(-1, 64), ids_a[:, 1:].reshape(-1))
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        if cfg["activation"] == "relu2":
            assert model.mean_ffn_zero_frac() > 0.2
