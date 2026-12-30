"""Onda 8 Fusion (H1 + H4 + H2) — Compact O(1) Sandwich-CKDA + Bank S + Top-Global RoPE Coda.

Exact agreed topology (L_eff = 12 using only 6 unique backbone layers = ~2.0x smaller backbone):
  - L_eff = 0:         1L Prelude  — ChunkedAntikytheraCKDA (action_content_so2=True, chunk=64, SwiGLU)
  - L_eff = 1..8:      2L Core x 4 — Shared ChunkedAntikytheraCKDA (input injection alpha_r*h0 + FiLM gamma_r)
  - Entry to L_eff=9:  Bank S      — Static multi-n-gram factual table (VRAM during Modal training, pinned RAM at B=1)
  - L_eff = 9, 10, 11: 3L Coda     — Global RoPE TransformerBlocks (preserving H4 top_global OOD winner)

Preserves all AGENTS.md invariants: tied embeddings counted once, FP32 RoPE/RMSNorm/loss,
strict causality, and zero dropout in eval.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from llm2.research.onda8_agre_banks import BankSOffloadTable
from llm2.research.onda8_chunked_ckda import ChunkedAntikytheraCKDALayer
from llm2.research.onda8_sandwich import TransformerBlock, build_rope_tables
from llm2.research.principia_lab5 import SwiGLUFFN, count_unique_params
from llm2.research.principia_primitives import RMSNormFP32


class ChunkedCKDABlock(nn.Module):
    """Pre-norm recurrent block: RMSNormFP32 + ChunkedAntikytheraCKDALayer + pure SwiGLU."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        hidden_dim: int,
        *,
        action_heads: int = 2,
        chunk_size: int = 64,
        action_content_so2: bool = True,
    ) -> None:
        super().__init__()
        self.n1 = RMSNormFP32(dim)
        self.mixer = ChunkedAntikytheraCKDALayer(
            dim,
            n_heads=n_heads,
            action_heads=action_heads,
            chunk_size=chunk_size,
            action_content_so2=action_content_so2,
        )
        self.n2 = RMSNormFP32(dim)
        self.ffn = SwiGLUFFN(dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.n1(x))
        x = x + self.ffn(self.n2(x))
        return x


class FusionH1H4H2LM(nn.Module):
    """Unified Onda 8 Fusion: 1L Prelude (CKDA) + 2L Core (CKDA) x 4 + Bank S @ l_inj=9 + 3L Coda (RoPE)."""

    def __init__(
        self,
        *,
        vocab_size: int = 50257,
        dim: int = 512,
        n_heads: int = 8,
        hidden_dim: int = 1536,
        core_layers: int = 2,
        n_loops: int = 4,
        coda_layers: int = 3,
        action_heads: int = 2,
        chunk_size: int = 64,
        action_content_so2: bool = True,
        num_entries: int = 1 << 20,
        engram_dim: int = 128,
        d_gate: int = 64,
        dropout: float = 0.15,
        max_seq_len: int = 1024,
        resident_gpu: bool = False,
    ) -> None:
        super().__init__()
        if core_layers < 1 or n_loops < 1 or coda_layers < 1:
            raise ValueError("core_layers, n_loops, and coda_layers must be >= 1")
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.core_layers = int(core_layers)
        self.n_loops = int(n_loops)
        self.coda_layers = int(coda_layers)
        self.max_seq_len = int(max_seq_len)
        self.inject_layer = 1 + self.core_layers * self.n_loops  # 9 for 1 + 2*4
        self.effective_layers = self.inject_layer + self.coda_layers  # 12 for 9 + 3
        self.unique_layers = 1 + self.core_layers + self.coda_layers  # 6 unique layers
        self.global_layer_indices = list(range(self.inject_layer, self.effective_layers))

        self.embed = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)

        # 1L Prelude (CKDA O(1))
        self.prelude = ChunkedCKDABlock(
            dim,
            n_heads,
            hidden_dim,
            action_heads=action_heads,
            chunk_size=chunk_size,
            action_content_so2=action_content_so2,
        )
        # 2L Shared Recurrent Core x 4 (CKDA O(1))
        self.core = nn.ModuleList(
            [
                ChunkedCKDABlock(
                    dim,
                    n_heads,
                    hidden_dim,
                    action_heads=action_heads,
                    chunk_size=chunk_size,
                    action_content_so2=action_content_so2,
                )
                for _ in range(self.core_layers)
            ]
        )
        # Lightweight per-iteration modulation (same clean Sandwich-Loop recipe as H1)
        self.step_norms = nn.ModuleList([RMSNormFP32(dim) for _ in range(self.n_loops)])
        self.alpha_inj = nn.Parameter(torch.full((self.n_loops,), 0.1))
        self.gamma_step = nn.Parameter(torch.ones(self.n_loops, dim) / math.sqrt(float(self.n_loops)))

        # Bank S factual n-gram table injected right before the 3L Global Coda (l_inj = 9)
        self.bank_s = BankSOffloadTable(
            num_entries=num_entries,
            engram_dim=engram_dim,
            d_model=dim,
            d_gate=d_gate,
            num_heads=4,
            dropout=dropout,
            gate_bias_init=-4.0,
            resident_gpu=resident_gpu,
        )

        # 3L Coda (Global RoPE Attention at L_eff = 9, 10, 11 -> top_global)
        self.coda = nn.ModuleList(
            [TransformerBlock(dim, n_heads, hidden_dim, ffn_type="swiglu") for _ in range(self.coda_layers)]
        )

        self.final_norm = RMSNormFP32(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

        cos, sin = build_rope_tables(max_seq_len, self.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        t = input_ids.shape[1]
        cos = self.rope_cos[:t][None, None, :, :]
        sin = self.rope_sin[:t][None, None, :, :]

        x = self.embed(input_ids)
        e_s = self.bank_s.fetch_sequence(input_ids, device=x.device, dtype=x.dtype)

        # 1L Prelude (CKDA)
        h0 = self.prelude(x)
        h = h0

        # 2L Core (CKDA) x 4
        for r in range(self.n_loops):
            inp = self.step_norms[r](h + self.alpha_inj[r] * h0)
            cur = inp
            for blk in self.core:
                cur = blk(cur)
            h = h + self.gamma_step[r] * (cur - inp)

        # Bank S injection at entry to 3L Global Coda (l_inj = 9)
        h = self.bank_s.fuse_residual(h, e_s, record_gate_stats=True)

        # 3L Coda (Global RoPE)
        for blk in self.coda:
            h, _ = blk.forward_full(h, cos, sin)

        return self.lm_head(self.final_norm(h))


__all__ = [
    "ChunkedCKDABlock",
    "FusionH1H4H2LM",
    "count_unique_params",
]
