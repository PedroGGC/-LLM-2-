"""Unit tests for Onda 8 (H3) — BPMQ-4/2 bit-plane split packing, byte accounting, and parity."""

from __future__ import annotations

import torch

from llm2.research.onda8_bpmq_triton import (
    _pack_signs_to_u8,
    _unpack_u8_to_signs,
    bpmq_gemv_2b,
    bpmq_gemv_4b_b1,
    bpmq_reference_linear,
    bpmq_verify_4b_b5,
    dequantize_bpmq,
    pack_signed_bitplanes,
)


def test_sign_bit_pack_unpack_exact() -> None:
    torch.manual_seed(0)
    signs = torch.where(torch.randn(16, 256) >= 0.0, 1.0, -1.0)
    u8 = _pack_signs_to_u8(signs)
    assert u8.shape == (16, 32) and u8.dtype == torch.uint8
    rec = _unpack_u8_to_signs(u8)
    assert torch.equal(signs, rec)


def test_bpmq_byte_accounting_and_additivity() -> None:
    torch.manual_seed(7)
    w = torch.randn(128, 512) * 0.02
    pw = pack_signed_bitplanes(w, group_size=128)

    # Exact bit accounting: 2 planes * (1 bit + 16/128 scale bit) = 2.25 bpw for P_hi, 4.50 bpw total
    assert abs(pw.bpw_hi() - 2.25) < 1e-6
    assert abs(pw.bpw_total() - 4.50) < 1e-6

    w2 = dequantize_bpmq(pw, n_planes=2)
    w4 = dequantize_bpmq(pw, n_planes=4)
    # 4-plane residual strictly reduces reconstruction error vs 2-plane
    assert (w - w4).pow(2).mean() < (w - w2).pow(2).mean()

    # Exact additivity: W_4b = W_2b + W_lo
    s2 = _unpack_u8_to_signs(pw.s2_u8).view(128, 4, 128) * pw.a2.float().unsqueeze(-1)
    s3 = _unpack_u8_to_signs(pw.s3_u8).view(128, 4, 128) * pw.a3.float().unsqueeze(-1)
    w_lo = (s2 + s3).view(128, 512)
    assert (w4 - (w2 + w_lo)).abs().max().item() < 1e-6


def test_bpmq_2b_4b_b1_and_b5_cpu_parity() -> None:
    torch.manual_seed(11)
    w = torch.randn(64, 256) * 0.02
    pw = pack_signed_bitplanes(w, group_size=128)

    x1 = torch.randn(1, 256)
    x5 = torch.randn(5, 256)
    y2 = bpmq_gemv_2b(x1, pw)
    y4_b1 = bpmq_gemv_4b_b1(x1, pw)
    y4_b5 = bpmq_verify_4b_b5(x5, pw)

    assert (y2 - bpmq_reference_linear(x1, pw, n_planes=2)).abs().max().item() < 1e-5
    assert (y4_b1 - bpmq_reference_linear(x1, pw, n_planes=4)).abs().max().item() < 1e-5
    assert (y4_b5 - bpmq_reference_linear(x5, pw, n_planes=4)).abs().max().item() < 1e-5
    assert y4_b5.shape == (5, 64)
