"""Onda 7 (Lab 5) — Principia-Core Unified BPE Architecture Fusion (Survivors Only).

Combines all validated architectural survivors from Waves 1-6:
  - T34b: HaarWaveletFFN (strictly causal 2-tap Haar lifting)
  - T7:   MonarchLinear & MorphoChebyFusedBank (K=2) + T50 Babbage-Diff
  - T31:  RevNetCouplingBlock (with FP32 RoPE)
  - T20:  DEQ-Anderson (m=2) looped core
  - T45:  AntikytheraCKDALayer (O(1) Action-Angle + 1-param/head eccentric phase warp)
  - T18:  RG-Stride2 causal 2x coarsening
  - T3:   Matryoshka 2/4-bit QAT (BP-SSD + H-Aut 1 EA-BP)
  - T27:  ANS-Weights exact Shannon entropy audit on trained weights

Enforces AGENTS.md invariants: unique parameter counting (no double-counting tied embeddings),
FP32 RoPE, FP32 RMSNorm, FP32 loss, zero dropout in eval.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm2.research.principia_lab2b import (
    HaarWaveletFFN,
    MonarchLinear,
    MorphoChebyFusedBank,
    MorphoChebyFusedLinear,
)
from llm2.research.principia_lab3a import AntikytheraCKDALayer
from llm2.research.principia_lab4a import (
    MatryoshkaMorphoLinear,
    anderson_step_m2,
)
from llm2.research.principia_primitives import RMSNormFP32


def apply_rope_fp32(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 Rotary Positional Embeddings for [B, H, T, D] tensors."""
    _, _, seqlen, d = q.shape
    half = d // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half))
    pos = torch.arange(seqlen, device=q.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    c = torch.cos(freqs)[None, None, :, :]
    s = torch.sin(freqs)[None, None, :, :]

    def _rot(t: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        t1, t2 = tf[..., 0::2], tf[..., 1::2]
        out = torch.empty_like(tf)
        out[..., 0::2] = t1 * c - t2 * s
        out[..., 1::2] = t1 * s + t2 * c
        return out.to(t.dtype)

    return _rot(q), _rot(k)


class RoPEAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope_fp32(q, k)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        return self.o_proj(y.transpose(1, 2).contiguous().view(b, t, d))


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.g = nn.Linear(dim, hidden_dim, bias=False)
        self.u = nn.Linear(dim, hidden_dim, bias=False)
        self.d = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.d(F.silu(self.g(x)) * self.u(x))


class MonarchHaarFFN(nn.Module):
    """Fuses T7 MonarchLinear (2.78x B=1 CUDA speedup) with T34b causal 2-tap Haar lifting."""

    def __init__(self, dim: int, hidden_dim: int, n_blocks: int = 8) -> None:
        super().__init__()
        h_a = max(16, hidden_dim // 4)
        h_d = max(16, (hidden_dim * 3) // 4)
        self.a_g = MonarchLinear(dim, h_a, n_blocks=n_blocks)
        self.a_u = MonarchLinear(dim, h_a, n_blocks=n_blocks)
        self.a_d = MonarchLinear(h_a, dim, n_blocks=n_blocks)
        self.d_g = MonarchLinear(dim, h_d, n_blocks=n_blocks)
        self.d_u = MonarchLinear(dim, h_d, n_blocks=n_blocks)
        self.d_d = MonarchLinear(h_d, dim, n_blocks=n_blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_prev = torch.cat([x[:, :1, :], x[:, :-1, :]], dim=1)
        inv_s2 = 1.0 / math.sqrt(2.0)
        approx = (x + x_prev) * inv_s2
        detail = (x - x_prev) * inv_s2
        ya = self.a_d(F.silu(self.a_g(approx)) * self.a_u(approx))
        yd = self.d_d(F.silu(self.d_g(detail)) * self.d_u(detail))
        return (ya + yd) * inv_s2


class MorphoHaarFFN(nn.Module):
    """Fuses T7 Morpho-Cheby K=2 (or T3 Matryoshka QAT) with T34b causal 2-tap Haar lifting."""

    def __init__(self, banks: nn.ModuleDict, depth_z: float, *, use_qat: bool = False) -> None:
        super().__init__()
        cls = MatryoshkaMorphoLinear if use_qat else MorphoChebyFusedLinear
        self.a_g = cls(banks["a_g"], depth_z)  # type: ignore[arg-type]
        self.a_u = cls(banks["a_u"], depth_z)  # type: ignore[arg-type]
        self.a_d = cls(banks["a_d"], depth_z)  # type: ignore[arg-type]
        self.d_g = cls(banks["d_g"], depth_z)  # type: ignore[arg-type]
        self.d_u = cls(banks["d_u"], depth_z)  # type: ignore[arg-type]
        self.d_d = cls(banks["d_d"], depth_z)  # type: ignore[arg-type]
        self.qat_layers: list[MatryoshkaMorphoLinear] = (
            [self.a_g, self.a_u, self.a_d, self.d_g, self.d_u, self.d_d] if use_qat else []  # type: ignore[list-item]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_prev = torch.cat([x[:, :1, :], x[:, :-1, :]], dim=1)
        inv_s2 = 1.0 / math.sqrt(2.0)
        approx = (x + x_prev) * inv_s2
        detail = (x - x_prev) * inv_s2
        ya = self.a_d(F.silu(self.a_g(approx)) * self.a_u(approx))
        yd = self.d_d(F.silu(self.d_g(detail)) * self.d_u(detail))
        return (ya + yd) * inv_s2


class RevNetHaarRoPEBlock(nn.Module):
    """T31 Invertible RevNet coupling block with FP32 RoPE attention + T34b Haar FFN."""

    def __init__(self, half_dim: int, n_heads: int, hidden_dim: int) -> None:
        super().__init__()
        self.n1 = RMSNormFP32(half_dim)
        self.attn = RoPEAttention(half_dim, n_heads)
        self.n2 = RMSNormFP32(half_dim)
        self.ffn = HaarWaveletFFN(half_dim, hidden_dim)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y1 = x1 + self.attn(self.n1(x2))
        y2 = x2 + self.ffn(self.n2(y1))
        return y1, y2


def count_unique_params(model: nn.Module) -> tuple[int, int]:
    """Return (total_unique_params, backbone_unique_params_excluding_embed) without double-counting."""
    seen: set[int] = set()
    total = 0
    embed_ids: set[int] = set()
    for name, p in model.named_parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        total += p.numel()
        if "embed" in name or "lm_head" in name:
            embed_ids.add(pid)
    embed_n = sum(p.numel() for p in model.parameters() if id(p) in embed_ids)
    # Deduplicate embed_n too
    seen_e: set[int] = set()
    embed_unique = 0
    for p in model.parameters():
        if id(p) in embed_ids and id(p) not in seen_e:
            seen_e.add(id(p))
            embed_unique += p.numel()
    return total, total - embed_unique


class PrincipiaCoreBPE(nn.Module):
    """Unified BPE Language Model supporting all 8 Onda 7 (Lab 5) survivor ablations & fusions."""

    def __init__(
        self,
        variant: str,
        *,
        vocab_size: int = 50257,
        dim: int = 384,
        n_layers: int = 8,
        n_heads: int = 6,
        hidden_dim: int = 1024,
        deq_iters: int = 3,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.dim = dim
        self.n_layers = n_layers
        self.deq_iters = int(deq_iters)
        self.embed = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)
        self.qat_layers: list[MatryoshkaMorphoLinear] = []

        if variant == "revnet_haar_bpe":
            half = dim // 2
            rev_heads = max(1, n_heads // 2)
            self.rev_blocks = nn.ModuleList([RevNetHaarRoPEBlock(half, rev_heads, hidden_dim // 2) for _ in range(n_layers)])
        elif variant == "deq_anderson_bpe":
            self.n1_shared = RMSNormFP32(dim)
            self.attn_shared = RoPEAttention(dim, n_heads)
            self.n2_shared = RMSNormFP32(dim)
            self.ffn_shared = HaarWaveletFFN(dim, hidden_dim)
        else:
            self.n1 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
            self.n2 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
            self.mixers = nn.ModuleList()
            self.ffns = nn.ModuleList()

            banks: nn.ModuleDict | None = None
            if variant in ("morpho_haar_bpe", "principia_core_qat2b_bpe"):
                h_a, h_d = max(16, hidden_dim // 4), max(16, (hidden_dim * 3) // 4)
                banks = nn.ModuleDict(
                    {
                        "a_g": MorphoChebyFusedBank(dim, h_a, order=2),
                        "a_u": MorphoChebyFusedBank(dim, h_a, order=2),
                        "a_d": MorphoChebyFusedBank(h_a, dim, order=2),
                        "d_g": MorphoChebyFusedBank(dim, h_d, order=2),
                        "d_u": MorphoChebyFusedBank(dim, h_d, order=2),
                        "d_d": MorphoChebyFusedBank(h_d, dim, order=2),
                    }
                )
                self.morpho_banks = banks

            for l_idx in range(n_layers):
                z = -1.0 + 2.0 * l_idx / max(1, n_layers - 1)
                # Mixer selection
                if variant == "principia_core_hybrid_bpe" and (l_idx % 4 != 3):
                    # 3:1 Hybrid: 3 Antikythera Action-Angle CKDA (O(1)) + 1 RoPE Attention!
                    self.mixers.append(AntikytheraCKDALayer(dim, n_heads=n_heads, action_heads=max(1, n_heads // 3)))
                else:
                    self.mixers.append(RoPEAttention(dim, n_heads))

                # FFN selection
                if variant == "baseline_dense_bpe":
                    self.ffns.append(SwiGLUFFN(dim, hidden_dim))
                elif variant == "haar_only_bpe":
                    self.ffns.append(HaarWaveletFFN(dim, hidden_dim))
                elif variant in ("monarch_haar_bpe", "principia_core_hybrid_bpe"):
                    self.ffns.append(MonarchHaarFFN(dim, hidden_dim, n_blocks=8))
                elif variant in ("morpho_haar_bpe", "principia_core_qat2b_bpe"):
                    assert banks is not None
                    ffn = MorphoHaarFFN(banks, z, use_qat=(variant == "principia_core_qat2b_bpe"))
                    self.ffns.append(ffn)
                    self.qat_layers.extend(ffn.qat_layers)
                else:
                    raise ValueError(f"Unknown variant: {variant}")

        self.final_norm = RMSNormFP32(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        # Tied embeddings (counted once by count_unique_params)
        self.lm_head.weight = self.embed.weight

    def set_qat_planes(self, k: int) -> None:
        for lyr in self.qat_layers:
            lyr.active_planes = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        if self.variant == "revnet_haar_bpe":
            x1, x2 = h.chunk(2, dim=-1)
            for blk in self.rev_blocks:
                x1, x2 = blk(x1, x2)
            h = torch.cat([x1, x2], dim=-1)
            return self.lm_head(self.final_norm(h))

        if self.variant == "deq_anderson_bpe":
            prev_x: torch.Tensor | None = None
            prev_f: torch.Tensor | None = None
            for it in range(self.deq_iters):
                f_h = h + self.attn_shared(self.n1_shared(h))
                f_h = f_h + self.ffn_shared(self.n2_shared(f_h))
                if prev_x is not None and prev_f is not None and it >= 1:
                    h_next = anderson_step_m2(prev_x, prev_f, h, f_h)
                else:
                    h_next = f_h
                prev_x, prev_f = h, f_h
                h = h_next
            return self.lm_head(self.final_norm(h))

        # RG-Stride2 causal 2x coarsening for the two unified Principia-Core fusions
        if self.variant in ("principia_core_hybrid_bpe", "principia_core_qat2b_bpe") and self.n_layers >= 4:
            # Fine encoder (layer 0)
            h = h + self.mixers[0](self.n1[0](h))
            h = h + self.ffns[0](self.n2[0](h))
            # Causal 2x coarsening (strictly looks at [t-1, t])
            t_orig = h.size(1)
            h_prev = torch.cat([h[:, :1, :], h[:, :-1, :]], dim=1)
            hc = 0.5 * (h[:, ::2, :] + h_prev[:, ::2, :])
            for idx in range(1, self.n_layers - 1):
                hc = hc + self.mixers[idx](self.n1[idx](hc))
                hc = hc + self.ffns[idx](self.n2[idx](hc))
            h = h + hc.repeat_interleave(2, dim=1)[:, :t_orig, :]
            # Fine decoder (last layer)
            h = h + self.mixers[-1](self.n1[-1](h))
            h = h + self.ffns[-1](self.n2[-1](h))
            return self.lm_head(self.final_norm(h))

        for n1, mx, n2, ffn in zip(self.n1, self.mixers, self.n2, self.ffns):
            h = h + mx(n1(h))
            h = h + ffn(n2(h))
        return self.lm_head(self.final_norm(h))
