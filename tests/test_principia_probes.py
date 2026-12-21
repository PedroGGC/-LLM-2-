"""Deterministic CPU unit tests for Onda 1 (Lab 2A) Principia Lumina probes."""

from __future__ import annotations

import torch

from llm2.research.principia_probes import (
    LSHVocabHead,
    allocate_waterfill_planes,
    analyze_weight_entropy,
    apply_cumulative_event_delta,
    compress_llull_volvelle_embedding,
    factorize_binary_variable_rank,
    hdc_hamming_similarity,
    hdc_pack_bipolar,
    leibniz_subsumption_query,
    measure_shannon_entropy_bits,
    quantize_weight_waterfill_planes,
)


def test_waterfill_allocates_more_bits_to_higher_hessian_and_accounts_scales() -> None:
    torch.manual_seed(0)
    w = torch.randn(32, 128)
    # Second half of input channels has 100x larger Hessian
    h = torch.cat([torch.ones(64), torch.full((64,), 100.0)])
    imp = torch.cat([torch.ones(16), torch.full((16,), 100.0)])
    alloc = allocate_waterfill_planes(imp, target_avg_planes=2.5)
    assert alloc[16:].float().mean() > alloc[:16].float().mean()

    w_hat_2, st2 = quantize_weight_waterfill_planes(w, h, target_avg_planes=2.0, group_size=64, use_hadamard=True)
    w_hat_4, st4 = quantize_weight_waterfill_planes(w, h, target_avg_planes=4.0, group_size=64, use_hadamard=True)
    # True total bpw must strictly include FP16 scales (+0.25 bpw/plane) + metadata
    assert st2["true_total_bpw"] > st2["raw_plane_bpw"]
    assert st4["true_total_bpw"] > st2["true_total_bpw"]
    # Weighted Hessian MSE must drop at higher bit budget
    err2 = float(((w_hat_2 - w).pow(2) * h.unsqueeze(0)).mean().item())
    err4 = float(((w_hat_4 - w).pow(2) * h.unsqueeze(0)).mean().item())
    assert err4 < err2


def test_variable_rank_binary_sub1bit_monotonic() -> None:
    torch.manual_seed(1)
    w = torch.randn(64, 128)
    _, s_low = factorize_binary_variable_rank(w, target_bpw=0.35)
    _, s_hi = factorize_binary_variable_rank(w, target_bpw=0.80)
    assert s_low["true_total_bpw"] < 0.5
    assert s_hi["true_total_bpw"] < 1.0
    assert s_hi["rel_mse"] < s_low["rel_mse"]


def test_shannon_entropy_and_weight_analysis() -> None:
    # Uniform 4-symbol stream has exact H = 2.0 bits
    sym = torch.tensor([0, 1, 2, 3] * 64)
    assert abs(measure_shannon_entropy_bits(sym) - 2.0) < 1e-5
    torch.manual_seed(2)
    w = torch.randn(64, 128) * 0.02
    stats = analyze_weight_entropy(w)
    assert 0.0 < stats["bf16_exp_entropy_bits"] < 8.0
    assert stats["bf16_lossless_savings_pct"] > 10.0


def test_lsh_vocab_head_recovers_exact_top1() -> None:
    torch.manual_seed(3)
    w = torch.randn(256, 32)
    head = LSHVocabHead(w, n_clusters=16, n_kmeans_iters=8)
    # Query exact row 42 -> must recover 42
    q = w[42] * 3.0
    pred, scanned = head.predict_top1(q, top_b=4)
    assert pred == 42
    assert scanned <= 256


def test_cumulative_event_delta_causal_and_skips() -> None:
    torch.manual_seed(4)
    # Smooth slowly-varying sequence should skip most channels at tau=0.2
    base = torch.randn(2, 1, 64)
    x = base + 0.02 * torch.randn(2, 16, 64)
    x_hat, skip = apply_cumulative_event_delta(x, rel_threshold=0.2)
    assert skip > 0.7
    # Causality: modifying t>=8 must not affect t<8
    x2 = x.clone()
    x2[:, 8:, :] += 5.0
    x_hat2, _ = apply_cumulative_event_delta(x2, rel_threshold=0.2)
    assert torch.allclose(x_hat[:, :8, :], x_hat2[:, :8, :], atol=1e-6)


def test_leibniz_subsumption_and_llull_volvelle() -> None:
    # Concepts: bit 0=mammal, bit 1=winged, bit 2=carnivore
    db = torch.tensor([0b001, 0b011, 0b101, 0b111], dtype=torch.int64)
    matches = leibniz_subsumption_query(db, 0b101)  # mammal AND carnivore
    assert matches.tolist() == [False, False, True, True]

    torch.manual_seed(5)
    emb = torch.randn(128, 32)
    rec, st = compress_llull_volvelle_embedding(emb, n_disks=4, codebook_size=16, n_iters=6)
    assert rec.shape == emb.shape
    assert st["compression_x"] > 1.5
    assert st["rel_mse"] < 0.7


def test_hdc_pack_and_hamming_exact_bipolar_cosine() -> None:
    torch.manual_seed(6)
    a = torch.randn(4, 256)
    b = torch.randn(4, 256)
    a_bip = torch.where(a >= 0, 1.0, -1.0)
    b_bip = torch.where(b >= 0, 1.0, -1.0)
    expected_cos = (a_bip * b_bip).mean(dim=-1)

    ap = hdc_pack_bipolar(a)
    bp = hdc_pack_bipolar(b)
    got_cos = hdc_hamming_similarity(ap, bp)
    assert torch.allclose(got_cos, expected_cos, atol=1e-5)
