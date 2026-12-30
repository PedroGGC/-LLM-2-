"""Unit tests for Onda 8 (H2) — AGRE-Offload Bank S (Host RAM + Async Prefetch + Sparse CPU Adagrad)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from llm2.research.onda8_agre_banks import AGREBankSLM, count_unique_params
from llm2.research.onda8_sandwich import DenseRoPELM


def test_bank_s_uses_zero_gpu_param_table_bytes() -> None:
    dense = DenseRoPELM(vocab_size=256, dim=64, n_layers=6, n_heads=4, hidden_dim=128)
    agre = AGREBankSLM(
        vocab_size=256,
        dim=64,
        n_layers=6,
        n_heads=4,
        hidden_dim=128,
        inject_layer=3,
        num_entries=4096,
        engram_dim=32,
        d_gate=16,
    )
    d_tot, d_bb = count_unique_params(dense)
    a_tot, a_bb = count_unique_params(agre)
    # Huge host_table (4096 * 32 = 131,072 floats) MUST NOT be counted as GPU model parameters!
    extra_gpu_params = a_bb - d_bb
    assert extra_gpu_params < 5000, f"Host table leaked into GPU params: extra={extra_gpu_params}"
    assert agre.bank_s.host_table_bytes() == 4096 * 32 * 4
    assert a_tot - a_bb == 256 * 64


def test_agre_strict_causality() -> None:
    torch.manual_seed(13)
    m = AGREBankSLM(
        vocab_size=128, dim=64, n_layers=6, n_heads=4, hidden_dim=128, inject_layer=3, num_entries=1024, engram_dim=32, d_gate=16
    ).eval()
    x = torch.randint(0, 128, (2, 16))
    x_pert = x.clone()
    x_pert[:, 10:] = (x_pert[:, 10:] + 1) % 128
    with torch.no_grad():
        y1 = m(x)
        y2 = m(x_pert)
    assert (y1[:, :10, :] - y2[:, :10, :]).abs().max().item() < 1e-5


def test_async_decode_step_matches_full_forward() -> None:
    torch.manual_seed(21)
    m = AGREBankSLM(
        vocab_size=128,
        dim=64,
        n_layers=6,
        n_heads=4,
        hidden_dim=128,
        inject_layer=3,
        num_entries=1024,
        engram_dim=32,
        d_gate=16,
        max_seq_len=32,
    ).eval()
    m.bank_s.prepare_eval_table(use_fp16=False)
    tokens = torch.randint(1, 128, (1, 12))
    kv = m.allocate_kv_cache(max_seq_len=32, device=torch.device("cpu"), dtype=torch.float32)
    pos_buf = torch.zeros((1,), dtype=torch.long)

    with torch.no_grad():
        full_lg = m(tokens)
        steps = []
        p1, p2 = 0, 0
        for t in range(tokens.shape[1]):
            tok_i = int(tokens[0, t].item())
            pos_buf.fill_(t)
            steps.append(m.decode_step(tokens[:, t : t + 1], tok_i, p1, p2, pos_buf, kv))
            p2, p1 = p1, tok_i
        inc_lg = torch.cat(steps, dim=1)
    err = (full_lg - inc_lg).abs().max().item()
    assert err < 1e-4, f"AGRE decode_step mismatch vs forward: {err}"


def test_sparse_cpu_adagrad_updates_only_touched_rows() -> None:
    torch.manual_seed(31)
    m = AGREBankSLM(
        vocab_size=128, dim=64, n_layers=4, n_heads=4, hidden_dim=128, inject_layer=2, num_entries=2048, engram_dim=32, d_gate=16
    ).train()
    before = m.bank_s.host_table.clone()
    x = torch.randint(1, 128, (2, 10))
    touched = torch.unique(m.bank_s.hash_sequence_cpu(x[:, :-1]).reshape(-1))

    lg = m(x[:, :-1])
    loss = F.cross_entropy(lg.float().reshape(-1, 128), x[:, 1:].reshape(-1))
    loss.backward()
    m.bank_s.capture_microbatch_grad()
    updated = m.bank_s.sparse_adagrad_step(lr=2e-2, weight_decay=0.05, grad_scale=1.0)
    assert updated

    diff_rows = (m.bank_s.host_table - before).abs().max(dim=-1).values
    touched_mask = torch.zeros(2048, dtype=torch.bool)
    touched_mask[touched] = True
    assert diff_rows[touched_mask].max().item() > 1e-5
    assert diff_rows[~touched_mask].max().item() == 0.0
    assert 0.0 < m.bank_s.last_gate_mean < 0.1
