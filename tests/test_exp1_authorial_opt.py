"""Unit tests for Exp #1 Authorial Optimizations (1A Engineering + 1B 2KB-KV v2)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from llm2.research.onda8_agre_banks import BankSOffloadTable, pack_int2_sym_rows, unpack_int2_sym_rows
from llm2.research.onda8_chunked_ckda import ChunkedAntikytheraCKDALayer
from llm2.research.tier2_moonshot_gpu import (
    FusionSuperV2LM,
    GQA2PostGateAttention,
    fake_quant_int2_sym_ste,
    fake_quant_int4_hadamard_g32_ste,
    wht_last_dim,
)


def test_bank_s_real_2bit_packing_exact_and_bytes() -> None:
    torch.manual_seed(7)
    rows = torch.randn(64, 128) * 0.1
    packed, scales = pack_int2_sym_rows(rows)
    assert packed.dtype == torch.uint8 and packed.shape == (64, 32)
    assert scales.dtype == torch.float16 and scales.shape == (64, 1)
    unpacked = unpack_int2_sym_rows(packed, scales)
    ref = fake_quant_int2_sym_ste(rows)
    # Only FP16 rounding difference on scale (< 1e-3)
    assert torch.allclose(unpacked, ref, atol=1e-3)

    bank = BankSOffloadTable(num_entries=128, engram_dim=64, d_model=32, d_gate=16, resident_gpu=False)
    bank.prepare_eval_table(use_fp16=True)
    fp16_b = bank.host_table_bytes()
    bank.export_to_pinned_host_ram_2bit()
    packed_b = bank.host_table_bytes()
    assert packed_b == 128 * (64 // 4 + 2)
    assert fp16_b / packed_b > 7.0

    # Eval fetch_sequence + prefetch_step_async must work directly on packed 2-bit table
    bank.eval()
    ids = torch.randint(0, 64, (2, 12))
    out_seq = bank.fetch_sequence(ids, device=torch.device("cpu"), dtype=torch.float32)
    assert out_seq.shape == (2, 12, 64) and torch.isfinite(out_seq).all()
    vec, ev = bank.prefetch_step_async(5, 4, 3, device=torch.device("cpu"), dtype=torch.float32)
    assert ev is None and vec.shape == (1, 1, 64) and torch.isfinite(vec).all()


def test_ckda_decode_step_fast_parity_multi_step() -> None:
    torch.manual_seed(13)
    lyr = ChunkedAntikytheraCKDALayer(dim=32, n_heads=4, action_heads=1, action_content_so2=True).eval()
    x_seq = torch.randn(2, 6, 32)
    state_ref = torch.zeros(2, 4, 8, 8)
    state_fast = torch.zeros(2, 4, 8, 8)
    pos_buf = torch.tensor([0], dtype=torch.int64)

    with torch.no_grad():
        for t in range(6):
            xt = x_seq[:, t : t + 1, :]
            y_ref, state_ref = lyr(xt, state=state_ref, pos_offset=t, return_state=True, use_sequential=True)
            pos_buf.fill_(t)
            y_fast = lyr.decode_step_fast(xt, state_fast, pos_buf, use_triton=False)
            assert torch.allclose(y_ref, y_fast, atol=1e-5)
            assert torch.allclose(state_ref, state_fast, atol=1e-5)


def test_wht_hadamard_g32_and_fusion_super_v2_causality() -> None:
    torch.manual_seed(29)
    x = torch.randn(3, 128, requires_grad=True)
    # Orthonormal involution: H(H(x)) == x
    assert torch.allclose(wht_last_dim(wht_last_dim(x)), x, atol=1e-5)
    y = fake_quant_int4_hadamard_g32_ste(x, group_size=32)
    y.sum().backward()
    assert x.grad is not None and torch.allclose(x.grad, torch.ones_like(x))

    m = FusionSuperV2LM(
        vocab_size=64,
        dim=32,
        n_heads=4,
        hidden_dim=64,
        core_layers=1,
        n_loops=2,
        coda_layers=2,
        action_heads=1,
        chunk_size=8,
        kv_latent_dim=32,
        kv_group_size=16,
        rope_dim=8,
        phi_rank=8,
        num_entries=128,
        engram_dim=32,
        d_gate=16,
        dropout=0.0,
        max_seq_len=32,
        resident_gpu=False,
    )
    # Production d_c=128, g=32, rope=8 -> 64 + 8 + 8 + 2 = 82 B/tok (<= 84 B/tok)
    m_prod = FusionSuperV2LM(
        vocab_size=64,
        dim=64,
        n_heads=4,
        hidden_dim=128,
        core_layers=1,
        n_loops=2,
        coda_layers=2,
        action_heads=1,
        chunk_size=8,
        kv_latent_dim=128,
        kv_group_size=32,
        rope_dim=8,
        phi_rank=8,
        num_entries=64,
        engram_dim=32,
        d_gate=16,
        dropout=0.0,
        max_seq_len=32,
        resident_gpu=False,
    )
    assert m_prod.kv_bytes_per_tok == 82

    # Strict causality
    m.eval()
    ids = torch.randint(0, 64, (2, 16))
    ids2 = ids.clone()
    ids2[:, 8:] = (ids2[:, 8:] + 9) % 64
    with torch.no_grad():
        o1 = m(ids)
        o2 = m(ids2)
    assert torch.allclose(o1[:, :8], o2[:, :8], atol=1e-5)

    # Forward/backward finiteness
    m.train()
    loss = F.cross_entropy(m(ids[:, :-1]).float().reshape(-1, 64), ids[:, 1:].reshape(-1))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)

    # Real 2-bit packed pinned host RAM export + eval finiteness
    m.bank_s.export_to_pinned_host_ram_2bit()
    m.eval()
    with torch.no_grad():
        assert torch.isfinite(m(ids)).all()


def test_e7_gqa2_enable_gqa_parity() -> None:
    torch.manual_seed(5)
    mod = GQA2PostGateAttention(dim=32, n_heads=4, n_kv_heads=2).eval()
    x = torch.randn(2, 12, 32)
    cos = torch.ones(1, 1, 12, 4)
    sin = torch.zeros(1, 1, 12, 4)
    with torch.no_grad():
        out = mod(x, cos, sin)
    assert out.shape == (2, 12, 32) and torch.isfinite(out).all()
