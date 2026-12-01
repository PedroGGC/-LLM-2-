"""CPU verification suite for Lumina 2 Onda 1 isolated architectural probes."""

from __future__ import annotations

import torch
from torch import nn

from llm2.architectures.lumina2_wave1_probes import (
    BlockAttnRes,
    CanonConv1D,
    Qwen35MLACompressor,
    Qwen35MLASpec,
    ScalarCKDASignGauge,
    apply_sign_gauge_to_qk,
    attach_mlafication_to_global_layer,
    attach_teal_to_mlp_down_projs,
)


def test_exp_a_scalar_ckda_identity_causality_and_exact_recurrence_equivalence():
    torch.manual_seed(0)
    b, t, h, d = 2, 12, 4, 8
    x = torch.randn(b, t, 32)
    q = torch.randn(b, t, h, d)
    k = torch.randn(b, t, h, d)

    # 1. Step-0 exact identity
    gauge = ScalarCKDASignGauge(32, h)
    s0 = gauge(x)
    q0, k0, last0 = apply_sign_gauge_to_qk(q, k, s0)
    assert torch.allclose(q0, q, atol=1e-6)
    assert torch.allclose(k0, k, atol=1e-6)
    assert torch.allclose(last0, torch.ones_like(last0), atol=1e-6)

    # 2. Strict causality
    s_rand = torch.randn(b, t, h)
    s_pert = s_rand.clone()
    s_pert[:, 6:, :] *= -1.0
    qa, ka, _ = apply_sign_gauge_to_qk(q, k, s_rand)
    qb, kb, _ = apply_sign_gauge_to_qk(q, k, s_pert)
    assert torch.equal(qa[:, :6], qb[:, :6])
    assert torch.equal(ka[:, :6], kb[:, :6])

    # 3. Exact algebraic equivalence: signed decay (s_t * alpha_t) == positive decay with sign-gauged (q, k)
    alpha = torch.rand(b, t, h) * 0.5 + 0.4  # positive decay in (0.4, 0.9)
    v = torch.randn(b, t, h, d)
    hard_s = torch.where(s_rand >= 0, 1.0, -1.0)

    # Reference signed recurrence: H_t = (s_t * alpha_t) * H_{t-1} + k_t v_t^T ; y_t = q_t^T H_t
    h_ref = torch.zeros(b, h, d, d)
    y_ref = []
    for ti in range(t):
        h_ref = (hard_s[:, ti, :, None, None] * alpha[:, ti, :, None, None]) * h_ref + torch.einsum(
            "bhd,bhe->bhde", k[:, ti], v[:, ti]
        )
        y_ref.append(torch.einsum("bhd,bhde->bhe", q[:, ti], h_ref))
    y_ref = torch.stack(y_ref, dim=1)

    # Positive-decay recurrence using sign-gauged (q_g, k_g)
    qg, kg, _ = apply_sign_gauge_to_qk(q, k, hard_s)
    h_pos = torch.zeros(b, h, d, d)
    y_pos = []
    for ti in range(t):
        h_pos = alpha[:, ti, :, None, None] * h_pos + torch.einsum("bhd,bhe->bhde", kg[:, ti], v[:, ti])
        y_pos.append(torch.einsum("bhd,bhde->bhe", qg[:, ti], h_pos))
    y_pos = torch.stack(y_pos, dim=1)

    assert torch.allclose(y_ref, y_pos, atol=1e-5, rtol=1e-5)


def test_exp_b_mlafication_preserves_mrope_exact_and_calibrated_svd_improves_error():
    torch.manual_seed(42)
    d_in = 64
    spec_qwen = Qwen35MLASpec(num_kv_heads=4, head_dim=256, rotary_dim=64, c_kv=512)
    assert spec_qwen.kv_compression_ratio == 0.375  # -62.5% KV VRAM!

    spec = Qwen35MLASpec(num_kv_heads=2, head_dim=16, rotary_dim=4, c_kv=12)
    attn = nn.Module()
    attn.k_proj = nn.Linear(d_in, 32, bias=False)
    attn.v_proj = nn.Linear(d_in, 32, bias=False)

    # Correlated calibration activations (low-rank subspace)
    basis = torch.randn(d_in, 8)
    x_calib = torch.randn(256, 8) @ basis.T + 0.05 * torch.randn(256, d_in)
    cov = (x_calib.T @ x_calib) / x_calib.shape[0]

    comp_uncalib = Qwen35MLACompressor.from_kv_linears(attn.k_proj, attn.v_proj, spec=spec, calib_cov=None)
    comp_calib = Qwen35MLACompressor.from_kv_linears(attn.k_proj, attn.v_proj, spec=spec, calib_cov=cov)

    x_test = (torch.randn(1, 32, 8) @ basis.T + 0.05 * torch.randn(1, 32, d_in))
    k_true = attn.k_proj(x_test)
    v_true = attn.v_proj(x_test)
    k_u, v_u = comp_uncalib.project_kv(x_test)
    k_c, v_c = comp_calib.project_kv(x_test)

    # mRoPE slice (first 4 dims of each of 2 KV heads) MUST be 100% intact
    k_true_h = k_true.view(1, 32, 2, 16)
    k_c_h = k_c.view(1, 32, 2, 16)
    assert torch.allclose(k_true_h[..., :4], k_c_h[..., :4], atol=1e-5)

    # Calibrated SVDLLM whitening must beat uncalibrated SVD on correlated activations
    err_u = (k_true - k_u).pow(2).mean() + (v_true - v_u).pow(2).mean()
    err_c = (k_true - k_c).pow(2).mean() + (v_true - v_c).pow(2).mean()
    assert err_c < err_u

    # Drop-in attachment preserves shapes
    attach_mlafication_to_global_layer(attn, spec=spec, calib_cov=cov)
    assert attn.k_proj(x_test).shape == k_true.shape
    assert attn.v_proj(x_test).shape == v_true.shape


def test_exp_c_teal_sparsity_calibration_and_realized_ratio():
    torch.manual_seed(7)

    class _TinyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(128, 32, bias=False)

        def forward(self, x):
            return self.mlp.down_proj(x)

    m = _TinyMLP()
    hooks, handles = attach_teal_to_mlp_down_projs(m, sparsity=0.35)
    assert len(hooks) == 1
    for _ in range(4):
        m(torch.randn(8, 16, 128))
    tau = hooks[0].finalize_calibration()
    assert tau > 0.0

    y = m(torch.randn(8, 16, 128))
    assert torch.isfinite(y).all()
    assert 0.30 <= hooks[0].realized_sparsity <= 0.40
    for h in handles:
        h.remove()


def test_exp_d_block_attnres_and_canon_identity_causality_and_grads():
    torch.manual_seed(3)
    b, t, d = 2, 10, 32
    x = torch.randn(b, t, d, requires_grad=True)
    prev = [torch.randn(b, t, d) for _ in range(4)]

    # BlockAttnRes Step-0 identity + gradient flow
    bar = BlockAttnRes(d, num_blocks=8)
    y_bar = bar(x, prev)
    assert torch.equal(y_bar, x)
    y_bar.sum().backward()
    assert bar.out_scale.grad is not None and bar.out_scale.grad.abs().item() > 0.0

    # CanonConv1D Step-0 identity + strict causality + gradient flow
    canon = CanonConv1D(d, kernel_size=4)
    x2 = torch.randn(b, t, d, requires_grad=True)
    y_c0 = canon(x2)
    assert torch.equal(y_c0, x2)
    with torch.no_grad():
        canon.gate.fill_(1.0)
    x_pert = x2.detach().clone()
    x_pert[:, 5:, :] += 10.0
    assert torch.allclose(canon(x2.detach())[:, :5], canon(x_pert)[:, :5], atol=1e-6)
    canon(x2).sum().backward()
    assert canon.gate.grad is not None and canon.conv.weight.grad is not None
