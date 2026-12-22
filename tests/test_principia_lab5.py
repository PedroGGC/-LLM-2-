"""CPU unit tests for Onda 7 (Lab 5) Principia-Core BPE fusion variants."""

from __future__ import annotations

import torch

from llm2.research.principia_lab5 import PrincipiaCoreBPE, count_unique_params


def test_all_onda7_variants_causal_and_unique_params() -> None:
    variants = (
        "baseline_dense_bpe",
        "haar_only_bpe",
        "monarch_haar_bpe",
        "morpho_haar_bpe",
        "revnet_haar_bpe",
        "deq_anderson_bpe",
        "principia_core_hybrid_bpe",
        "principia_core_qat2b_bpe",
    )
    x = torch.randint(0, 128, (2, 12))
    for v in variants:
        m = PrincipiaCoreBPE(v, vocab_size=128, dim=64, n_layers=4, n_heads=4, hidden_dim=128)
        tot, bb = count_unique_params(m)
        assert tot > bb > 0
        # Tied embeddings must NOT be double-counted
        assert tot - bb == 128 * 64
        m.eval()
        with torch.no_grad():
            y1 = m(x)
            assert y1.shape == (2, 12, 128) and torch.isfinite(y1).all()
            # Strict causality check: modifying the last token must NOT change logits at t=0..10
            x2 = x.clone()
            x2[:, -1] = (x2[:, -1] + 1) % 128
            y2 = m(x2)
            assert torch.allclose(y1[:, :-1, :], y2[:, :-1, :], atol=1e-4), f"Causality violation in {v}!"
