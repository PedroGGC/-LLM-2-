"""Unit tests for Onda 8 (H1) — SL-ReLU2-DEQ SandwichLoopLM, StaticKVCache, and Int8GroupLinear."""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from llm2.research.onda8_sandwich import (
    DenseRoPELM,
    Int8GroupLinear,
    SandwichLoopLM,
    convert_module_linears_to_int8,
    count_unique_params,
)


def test_unique_param_count_no_double_counting() -> None:
    dense = DenseRoPELM(vocab_size=256, dim=64, n_layers=12, n_heads=4, hidden_dim=128)
    sand = SandwichLoopLM(
        vocab_size=256,
        dim=64,
        n_heads=4,
        hidden_dim=128,
        core_layers=2,
        n_loops=5,
        kv_refresh_every=0,
    )
    d_tot, d_bb = count_unique_params(dense)
    s_tot, s_bb = count_unique_params(sand)

    # Tied embeddings counted once: total - backbone == vocab_size * dim
    assert d_tot - d_bb == 256 * 64
    assert s_tot - s_bb == 256 * 64
    assert sand.effective_layers == 12
    # 4 stored layers (1 pre + 2 core + 1 coda) vs 12 dense -> ~3x smaller backbone
    assert d_bb / s_bb > 2.8


def test_strict_causality_kv0_and_kv2() -> None:
    torch.manual_seed(7)
    for kv_ref in (0, 2):
        m = SandwichLoopLM(
            vocab_size=128,
            dim=64,
            n_heads=4,
            hidden_dim=128,
            core_layers=2,
            n_loops=4,
            kv_refresh_every=kv_ref,
        ).eval()
        x = torch.randint(0, 128, (2, 16))
        x_pert = x.clone()
        x_pert[:, 10:] = (x_pert[:, 10:] + 1) % 128
        with torch.no_grad():
            y1 = m(x)
            y2 = m(x_pert)
        max_diff = (y1[:, :10, :] - y2[:, :10, :]).abs().max().item()
        assert max_diff < 1e-5, f"Causality broken for kv_refresh_every={kv_ref}: {max_diff}"


def test_static_kv_decode_matches_full_forward_with_mutated_pos_buf() -> None:
    """Proves pos_buf-indexed StaticKVCache matches full forward exactly (CUDA-Graph contract)."""
    torch.manual_seed(11)
    tokens = torch.randint(0, 128, (1, 12))
    pos_buf = torch.zeros((1,), dtype=torch.long)

    models = [
        DenseRoPELM(vocab_size=128, dim=64, n_layers=4, n_heads=4, hidden_dim=128, max_seq_len=32).eval(),
        SandwichLoopLM(
            vocab_size=128, dim=64, n_heads=4, hidden_dim=128, core_layers=1, n_loops=4, kv_refresh_every=0, max_seq_len=32
        ).eval(),
        SandwichLoopLM(
            vocab_size=128, dim=64, n_heads=4, hidden_dim=128, core_layers=2, n_loops=4, kv_refresh_every=2, max_seq_len=32
        ).eval(),
    ]

    for m in models:
        kv = m.allocate_kv_cache(max_seq_len=32, device=torch.device("cpu"), dtype=torch.float32)
        with torch.no_grad():
            full_logits = m(tokens)
            step_logits = []
            for t in range(tokens.shape[1]):
                pos_buf.fill_(t)
                step_logits.append(m.decode_step(tokens[:, t : t + 1], pos_buf, kv))
            inc_logits = torch.cat(step_logits, dim=1)
        err = (full_logits - inc_logits).abs().max().item()
        assert err < 1e-4, f"Incremental KV decode mismatch ({type(m).__name__}): {err}"


def test_kv_slot_counts_and_backward_finiteness() -> None:
    torch.manual_seed(3)
    m0 = SandwichLoopLM(vocab_size=128, dim=64, n_heads=4, hidden_dim=128, core_layers=2, n_loops=5, kv_refresh_every=0)
    m2 = SandwichLoopLM(vocab_size=128, dim=64, n_heads=4, hidden_dim=128, core_layers=2, n_loops=5, kv_refresh_every=2)
    assert m0.num_kv_slots == 1 + 1 * 2 + 1  # 4 slots
    assert m2.num_kv_slots == 1 + 3 * 2 + 1  # phases at r=0,2,4 -> 8 slots

    x = torch.randint(0, 128, (2, 16))
    for m in (m0, m2):
        logits = m(x[:, :-1])
        loss = F.cross_entropy(logits.float().reshape(-1, 128), x[:, 1:].reshape(-1))
        loss.backward()
        assert torch.isfinite(loss)
        for name, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"


def test_int8_group_linear_wrapper_parity_and_conversion() -> None:
    torch.manual_seed(5)
    lin = torch.nn.Linear(128, 64, bias=False)
    q_lin = Int8GroupLinear.from_linear(lin, group_size=64)
    x = torch.randn(1, 1, 128)
    with torch.no_grad():
        y_fp = lin(x)
        y_q = q_lin(x)
    cos = F.cosine_similarity(y_fp.flatten(), y_q.flatten(), dim=0).item()
    assert cos > 0.999

    sand = SandwichLoopLM(vocab_size=128, dim=64, n_heads=4, hidden_dim=128, core_layers=1, n_loops=3, max_seq_len=16).eval()
    sand_q = copy.deepcopy(sand)
    replaced = convert_module_linears_to_int8(sand_q, group_size=64, exclude_names={"lm_head"})
    # 3 blocks (prelude, 1 core, coda) * 6 linears each = 18 linears
    assert replaced == 18
    kv = sand_q.allocate_kv_cache(max_seq_len=16, device=torch.device("cpu"), dtype=torch.float32)
    pos_buf = torch.zeros((1,), dtype=torch.long)
    with torch.no_grad():
        out = sand_q.decode_hidden_step(torch.randn(1, 1, 64), pos_buf, kv)
    assert out.shape == (1, 1, 64) and torch.isfinite(out).all()
