"""Unit tests for Tier 2 Modal GPU modules (2KB-KV int4 Fusion, SU2-Chunk SO(4), H2-9 Dendritic-Cone)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from llm2.research.tier2_moonshot_gpu import (
    DASCATransformerLM,
    DendriticConeKaczmarzGPU,
    E7ReLU2GQA2LM,
    Fusion2KBKVTop3LM,
    FusionGateRQ2BitLM,
    FusionMarlinPhiLM,
    FusionSuperV1LM,
    MLAInt4InterleavedLM,
    MonarchSwiGLULM,
    MorphoChebyK2SwiGLULM,
    SU2ChunkLayer,
    SU2TopGlobalLM,
    count_unique_params,
    fake_quant_int2_sym_ste,
    fake_quant_int4_sym_ste,
    quat_to_so4_adjoint,
)


def test_quat_so4_homomorphism_and_orthogonality() -> None:
    torch.manual_seed(42)
    q1 = F.normalize(torch.randn(5, 4), dim=-1)
    q2 = F.normalize(torch.randn(5, 4), dim=-1)
    # Hamilton product q1 * q2
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    q12 = torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )
    L1 = quat_to_so4_adjoint(q1)
    L2 = quat_to_so4_adjoint(q2)
    L12 = quat_to_so4_adjoint(q12)
    # Non-abelian homomorphism: Lambda(q1*q2) == Lambda(q1) @ Lambda(q2)
    assert torch.allclose(L12, L1 @ L2, atol=1e-5)
    # Double-cover invariance: Lambda(-q) == Lambda(q)
    assert torch.allclose(quat_to_so4_adjoint(-q1), L1, atol=1e-6)
    # Orthogonality: L^T L == I_4
    eye = torch.eye(4).unsqueeze(0).expand_as(L1)
    assert torch.allclose(L1.transpose(-1, -2) @ L1, eye, atol=1e-5)


def test_su2_chunk_parity_and_causality() -> None:
    torch.manual_seed(7)
    layer = SU2ChunkLayer(dim=32, n_heads=4, action_heads=1, chunk_size=8).eval()
    x = torch.randn(2, 20, 32)  # non-multiple of chunk_size=8 to test padding
    y_chunk = layer(x, use_sequential=False)
    y_seq = layer(x, use_sequential=True)
    max_err = float((y_chunk - y_seq).abs().max().item())
    assert max_err < 1e-5, f"SU2 WY-chunk parity failed: {max_err}"

    # Strict causality: perturbing token t=10 must not affect outputs at t < 10
    x2 = x.clone()
    x2[:, 10:, :] += 3.0
    y2 = layer(x2, use_sequential=False)
    assert torch.allclose(y_chunk[:, :10], y2[:, :10], atol=1e-6)


def test_fusion_2kb_kv_and_su2_lm_causality_and_backward() -> None:
    torch.manual_seed(11)
    m_kv = Fusion2KBKVTop3LM(
        vocab_size=64,
        dim=32,
        n_heads=4,
        hidden_dim=64,
        core_layers=1,
        n_loops=2,
        coda_layers=2,
        action_heads=1,
        chunk_size=8,
        kv_latent_dim=16,
        num_entries=128,
        engram_dim=16,
        d_gate=16,
        dropout=0.0,
        max_seq_len=32,
        resident_gpu=False,
    ).eval()
    tot_p, bb_p = count_unique_params(m_kv)
    assert tot_p > bb_p > 0
    assert m_kv.kv_bytes_per_tok == 12  # 16/2 + 4

    ids = torch.randint(0, 64, (2, 16))
    ids2 = ids.clone()
    ids2[:, 8:] = (ids2[:, 8:] + 7) % 64
    with torch.no_grad():
        o1 = m_kv(ids)
        o2 = m_kv(ids2)
    assert torch.allclose(o1[:, :8], o2[:, :8], atol=1e-5)

    # Forward/backward finiteness
    m_kv.train()
    lg = m_kv(ids[:, :-1])
    loss = F.cross_entropy(lg.float().reshape(-1, 64), ids[:, 1:].reshape(-1))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in m_kv.parameters() if p.grad is not None)

    # SU2TopGlobalLM forward/backward + causality
    m_su2 = SU2TopGlobalLM(vocab_size=64, dim=32, n_layers=4, n_heads=4, hidden_dim=64, action_heads=1, chunk_size=8)
    m_su2.eval()
    with torch.no_grad():
        s1 = m_su2(ids)
        s2 = m_su2(ids2)
    assert torch.allclose(s1[:, :8], s2[:, :8], atol=1e-5)
    m_su2.train()
    loss2 = F.cross_entropy(m_su2(ids[:, :-1]).float().reshape(-1, 64), ids[:, 1:].reshape(-1))
    loss2.backward()
    assert torch.isfinite(loss2)


def test_fake_quant_int4_ste_grad_flow() -> None:
    x = torch.randn(2, 8, 16, requires_grad=True)
    y = fake_quant_int4_sym_ste(x)
    y.sum().backward()
    assert x.grad is not None and torch.allclose(x.grad, torch.ones_like(x))


def test_dendritic_cone_kaczmarz_zero_grad_and_retention() -> None:
    g = torch.Generator().manual_seed(42)
    bank = DendriticConeKaczmarzGPU(d_in=16, d_out=8, rank=8, max_branches=8)
    assert all(not p.requires_grad for p in bank.parameters())
    assert all(not b.requires_grad for b in bank.buffers())

    # Two orthogonal skill cones
    c0 = F.normalize(torch.tensor([1.0] * 4 + [0.0] * 12), dim=0)
    c1 = F.normalize(torch.tensor([0.0] * 4 + [1.0] * 4 + [0.0] * 8), dim=0)
    xs0 = c0.unsqueeze(0) + 0.05 * torch.randn(24, 16, generator=g)
    ys0 = torch.sin(xs0[:, :8])
    for _ in range(8):
        for i in range(24):
            bank.local_step(xs0[i], ys0[i], rng=g)
    bank.consolidate_plastic_branches(xs0, ys0, refine_epochs=2)
    pred0_before, _ = bank.predict_delta(xs0)

    xs1 = c1.unsqueeze(0) + 0.05 * torch.randn(24, 16, generator=g)
    ys1 = torch.cos(xs1[:, 8:])
    for _ in range(8):
        for i in range(24):
            bank.local_step(xs1[i], ys1[i], rng=g)
    bank.consolidate_plastic_branches(xs1, ys1, refine_epochs=2)
    pred0_after, _ = bank.predict_delta(xs0)

    # Frozen branch must remain bit-exact on skill 0 (zero forgetting!)
    assert torch.allclose(pred0_before, pred0_after, atol=1e-6)
    assert bank.n_active == 2


def test_wave_a_and_wave_b_models_causality_and_backward() -> None:
    torch.manual_seed(19)
    ids = torch.randint(0, 64, (2, 16))
    ids2 = ids.clone()
    ids2[:, 8:] = (ids2[:, 8:] + 5) % 64

    models = [
        MLAInt4InterleavedLM(vocab_size=64, dim=32, n_layers=4, n_heads=4, hidden_dim=64, action_heads=1, chunk_size=8, kv_latent_dim=16, max_seq_len=32),
        FusionGateRQ2BitLM(vocab_size=64, dim=32, n_heads=4, hidden_dim=64, core_layers=1, n_loops=2, coda_layers=2, action_heads=1, chunk_size=8, num_entries=128, engram_dim=16, d_gate=16, dropout=0.0, max_seq_len=32, resident_gpu=False),
        FusionMarlinPhiLM(vocab_size=64, dim=32, n_heads=4, hidden_dim=64, core_layers=1, n_loops=2, coda_layers=2, action_heads=1, chunk_size=8, num_entries=128, engram_dim=16, d_gate=16, dropout=0.0, max_seq_len=32, resident_gpu=False, phi_rank=8),
        FusionSuperV1LM(vocab_size=64, dim=32, n_heads=4, hidden_dim=64, core_layers=1, n_loops=2, coda_layers=2, action_heads=1, chunk_size=8, kv_latent_dim=16, num_entries=128, engram_dim=16, d_gate=16, dropout=0.0, max_seq_len=32, resident_gpu=False, phi_rank=8),
        E7ReLU2GQA2LM(vocab_size=64, dim=32, n_layers=4, n_heads=4, hidden_dim=96, action_heads=1, chunk_size=8, max_seq_len=32),
        MorphoChebyK2SwiGLULM(vocab_size=64, dim=32, n_layers=4, n_heads=4, hidden_dim=64, order=2),
        MonarchSwiGLULM(vocab_size=64, dim=32, n_layers=4, n_heads=4, hidden_dim=64, n_blocks=4),
        DASCATransformerLM(vocab_size=64, dim=32, n_layers=4, n_heads=4, hidden_dim=64),
    ]
    for m in models:
        m.eval()
        with torch.no_grad():
            o1 = m(ids)
            o2 = m(ids2)
        assert torch.allclose(o1[:, :8], o2[:, :8], atol=1e-5), f"Causality failed on {type(m).__name__}"
        m.train()
        loss = F.cross_entropy(m(ids[:, :-1]).float().reshape(-1, 64), ids[:, 1:].reshape(-1))
        loss.backward()
        assert torch.isfinite(loss), f"Non-finite loss on {type(m).__name__}"
    x = torch.randn(2, 8, 16, requires_grad=True)
    fake_quant_int2_sym_ste(x).sum().backward()
    assert x.grad is not None and torch.allclose(x.grad, torch.ones_like(x))
