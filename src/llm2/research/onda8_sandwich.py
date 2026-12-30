"""Onda 8 (H1) — SL-ReLU2-DEQ: L2-Resident Sandwich-Loop LM with Static KV-Cache & INT8 Wrapper.

Implements:
  - CachedRoPEAttention: separate q_proj / kv_proj so non-refresh loop passes skip kv_proj,
    FP32 precomputed RoPE tables, and CUDA-Graph-safe static KV-cache indexed by a GPU pos tensor.
  - Pure SwiGLU or ReLU^2 FFN (zero Haar-FFN).
  - DenseRoPELM: exact apples-to-apples 12L dense baseline sharing identical blocks/KV-cache.
  - SandwichLoopLM: Prelude (1L) + SharedCore (core_layers in {1,2} x R) + Coda (1L),
    with input injection (alpha_r * h0), per-step FiLM scales (gamma_r),
    and kv_refresh_every in {0, 2} (0 = fixed KV from h0; 2 = refresh every 2 core loops).
  - Int8GroupLinear: weight-only INT8 wrapper delegating directly to triton_quarot.int8_group_linear.

Preserves all AGENTS.md invariants: unique parameter counting (tied embeddings counted once),
FP32 RoPE, FP32 RMSNorm, FP32 loss, zero dropout in eval.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm2.architectures.triton_quarot import int8_group_linear
from llm2.research.principia_lab5 import SwiGLUFFN, count_unique_params
from llm2.research.principia_primitives import RMSNormFP32


def build_rope_tables(max_seq_len: int, head_dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute FP32 RoPE cos/sin tables of shape [max_seq_len, head_dim // 2]."""
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope_with_tables(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply FP32 RoPE to [B, H, T, D] given cos/sin broadcastable to [1, 1, T, D//2]."""
    tf = t.float()
    t1 = tf[..., 0::2]
    t2 = tf[..., 1::2]
    out = torch.empty_like(tf)
    out[..., 0::2] = t1 * cos - t2 * sin
    out[..., 1::2] = t1 * sin + t2 * cos
    return out.to(t.dtype)


class ReLU2FFN(nn.Module):
    """Pure ReLU^2 gated-free FFN (2 matrices, matched param budget option)."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.up = nn.Linear(dim, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.up(x))
        return self.down(h * h)


class Int8GroupLinear(nn.Module):
    """Weight-only per-group INT8 linear using llm2.architectures.triton_quarot.int8_group_linear."""

    def __init__(self, qweight: torch.Tensor, weight_scale: torch.Tensor, group_size: int = 64) -> None:
        super().__init__()
        self.in_features = int(qweight.shape[1])
        self.out_features = int(qweight.shape[0])
        self.group_size = int(group_size)
        self.register_buffer("qweight", qweight.contiguous())
        self.register_buffer("weight_scale", weight_scale.contiguous())

    @classmethod
    def from_linear(cls, linear: nn.Linear, group_size: int = 64) -> Int8GroupLinear:
        w = linear.weight.detach().to(torch.float32)
        out_f, in_f = w.shape
        if in_f % group_size != 0:
            raise ValueError(f"in_features={in_f} must be divisible by group_size={group_size}")
        n_groups = in_f // group_size
        wg = w.view(out_f, n_groups, group_size)
        scale = wg.abs().amax(dim=-1).clamp_min(1e-8) / 127.0
        q = torch.clamp(torch.round(wg / scale.unsqueeze(-1)), -127.0, 127.0).to(torch.int8).view(out_f, in_f)
        return cls(q, scale.to(torch.float16), group_size=group_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # keep_weights_in_l2=True uses eviction_policy="evict_last" for both Dense and Sandwich (fair L2 residency test)
        return int8_group_linear(
            x, self.qweight, self.weight_scale, None, self.group_size, use_triton=True, keep_weights_in_l2=True
        )


def convert_module_linears_to_int8(module: nn.Module, *, group_size: int = 64, exclude_names: set[str] | None = None) -> int:
    """In-place replace nn.Linear children (excluding exclude_names) with Int8GroupLinear."""
    excl = exclude_names or set()
    replaced = 0
    for name, child in list(module.named_children()):
        if name in excl:
            continue
        if isinstance(child, nn.Linear):
            if child.in_features % group_size == 0:
                setattr(module, name, Int8GroupLinear.from_linear(child, group_size=group_size))
                replaced += 1
        else:
            replaced += convert_module_linears_to_int8(child, group_size=group_size, exclude_names=excl)
    return replaced


class CachedRoPEAttention(nn.Module):
    """Causal attention with split q_proj/kv_proj and CUDA-Graph-safe static KV-cache."""

    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        # Split q_proj and kv_proj so non-refresh loop passes skip kv_proj cleanly (same 3*d^2 params).
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def compute_kv(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = x.shape
        k, v = self.kv_proj(x).chunk(2, dim=-1)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = apply_rope_with_tables(k, cos, sin)
        return k, v

    def forward_full(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cached_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope_with_tables(q, cos, sin)
        if cached_kv is None:
            k, v = self.compute_kv(x, cos, sin)
        else:
            k, v = cached_kv
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        return self.o_proj(y.transpose(1, 2).contiguous().view(b, t, d)), (k, v)

    def decode_step(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_slot: torch.Tensor,
        v_slot: torch.Tensor,
        pos_buf: torch.Tensor,
        attn_mask: torch.Tensor,
        *,
        update_kv: bool = True,
    ) -> torch.Tensor:
        """Single-token decode [1, 1, D] using pre-allocated [1, H, max_seq, Dh] static KV buffers."""
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope_with_tables(q, cos, sin)
        if update_kv:
            k, v = self.compute_kv(x, cos, sin)
            # In-place GPU scatter at pos_buf: zero host sync, 100% CUDA-Graph safe.
            k_slot.index_copy_(2, pos_buf, k)
            v_slot.index_copy_(2, pos_buf, v)
        y = F.scaled_dot_product_attention(q, k_slot, v_slot, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        return self.o_proj(y.transpose(1, 2).contiguous().view(b, t, d))


class TransformerBlock(nn.Module):
    """Standard pre-norm block with FP32 RMSNorm + CachedRoPEAttention + pure SwiGLU/ReLU^2."""

    def __init__(self, dim: int, n_heads: int, hidden_dim: int, ffn_type: Literal["swiglu", "relu2"] = "swiglu") -> None:
        super().__init__()
        self.n1 = RMSNormFP32(dim)
        self.attn = CachedRoPEAttention(dim, n_heads)
        self.n2 = RMSNormFP32(dim)
        self.ffn: nn.Module = SwiGLUFFN(dim, hidden_dim) if ffn_type == "swiglu" else ReLU2FFN(dim, hidden_dim)

    def forward_full(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cached_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, kv = self.attn.forward_full(self.n1(x), cos, sin, cached_kv=cached_kv)
        x = x + attn_out
        x = x + self.ffn(self.n2(x))
        return x, kv

    def decode_step(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_slot: torch.Tensor,
        v_slot: torch.Tensor,
        pos_buf: torch.Tensor,
        attn_mask: torch.Tensor,
        *,
        update_kv: bool = True,
    ) -> torch.Tensor:
        x = x + self.attn.decode_step(self.n1(x), cos, sin, k_slot, v_slot, pos_buf, attn_mask, update_kv=update_kv)
        x = x + self.ffn(self.n2(x))
        return x


class StaticKVCache:
    """Pre-allocated static KV-cache with GPU pos_buf for zero-sync CUDA Graph replay."""

    def __init__(self, n_slots: int, n_heads: int, max_seq_len: int, head_dim: int, *, device: torch.device, dtype: torch.dtype) -> None:
        self.n_slots = n_slots
        self.max_seq_len = max_seq_len
        self.k = torch.zeros((n_slots, 1, n_heads, max_seq_len, head_dim), device=device, dtype=dtype)
        self.v = torch.zeros((n_slots, 1, n_heads, max_seq_len, head_dim), device=device, dtype=dtype)
        self.pos_arange = torch.arange(max_seq_len, device=device, dtype=torch.long)

    def zero_(self) -> None:
        self.k.zero_()
        self.v.zero_()

    def mask_for_pos(self, pos_buf: torch.Tensor) -> torch.Tensor:
        return (self.pos_arange <= pos_buf).view(1, 1, 1, self.max_seq_len)


class DenseRoPELM(nn.Module):
    """Exact apples-to-apples dense baseline (same CachedRoPEAttention/SwiGLU/StaticKVCache)."""

    def __init__(
        self,
        *,
        vocab_size: int = 50257,
        dim: int = 512,
        n_layers: int = 12,
        n_heads: int = 8,
        hidden_dim: int = 1536,
        max_seq_len: int = 1024,
        ffn_type: Literal["swiglu", "relu2"] = "swiglu",
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.max_seq_len = max_seq_len
        self.embed = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(dim, n_heads, hidden_dim, ffn_type=ffn_type) for _ in range(n_layers)])
        self.final_norm = RMSNormFP32(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

        cos, sin = build_rope_tables(max_seq_len, self.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    @property
    def num_kv_slots(self) -> int:
        return self.n_layers

    def allocate_kv_cache(self, max_seq_len: int | None = None, *, device: torch.device, dtype: torch.dtype) -> StaticKVCache:
        return StaticKVCache(self.num_kv_slots, self.n_heads, max_seq_len or self.max_seq_len, self.head_dim, device=device, dtype=dtype)

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        t = input_ids.shape[1]
        cos = self.rope_cos[:t][None, None, :, :]
        sin = self.rope_sin[:t][None, None, :, :]
        x = self.embed(input_ids)
        for blk in self.blocks:
            x, _ = blk.forward_full(x, cos, sin)
        return self.final_norm(x)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.forward_hidden(input_ids))

    def decode_hidden_step(self, x: torch.Tensor, pos_buf: torch.Tensor, kv_cache: StaticKVCache) -> torch.Tensor:
        cos = self.rope_cos.index_select(0, pos_buf).view(1, 1, 1, -1)
        sin = self.rope_sin.index_select(0, pos_buf).view(1, 1, 1, -1)
        mask = kv_cache.mask_for_pos(pos_buf)
        for i, blk in enumerate(self.blocks):
            x = blk.decode_step(x, cos, sin, kv_cache.k[i], kv_cache.v[i], pos_buf, mask, update_kv=True)
        return self.final_norm(x)

    def decode_step(self, token_id: torch.Tensor, pos_buf: torch.Tensor, kv_cache: StaticKVCache) -> torch.Tensor:
        return self.lm_head(self.decode_hidden_step(self.embed(token_id), pos_buf, kv_cache))


class SandwichLoopLM(nn.Module):
    """H1 SL-ReLU2-DEQ: 1L Prelude + (core_layers x n_loops) Shared Core + 1L Coda.

    kv_refresh_every:
      - 0: compute Core (K, V) ONCE on loop r=0 and reuse across r=1..R-1 (minimum KV).
      - k > 0 (e.g. 2): recompute Core (K, V) whenever r % k == 0 into distinct phase KV slots.
    """

    def __init__(
        self,
        *,
        vocab_size: int = 50257,
        dim: int = 512,
        n_heads: int = 8,
        hidden_dim: int = 1536,
        core_layers: int = 2,
        n_loops: int = 5,
        kv_refresh_every: int = 0,
        max_seq_len: int = 1024,
        ffn_type: Literal["swiglu", "relu2"] = "swiglu",
    ) -> None:
        super().__init__()
        if core_layers < 1 or n_loops < 1:
            raise ValueError("core_layers and n_loops must be >= 1")
        if kv_refresh_every < 0:
            raise ValueError("kv_refresh_every must be >= 0")
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.core_layers = core_layers
        self.n_loops = n_loops
        self.kv_refresh_every = kv_refresh_every
        self.max_seq_len = max_seq_len
        self.effective_layers = 1 + core_layers * n_loops + 1

        self.embed = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)

        self.prelude = TransformerBlock(dim, n_heads, hidden_dim, ffn_type=ffn_type)
        self.core = nn.ModuleList([TransformerBlock(dim, n_heads, hidden_dim, ffn_type=ffn_type) for _ in range(core_layers)])
        self.coda = TransformerBlock(dim, n_heads, hidden_dim, ffn_type=ffn_type)

        # Lightweight per-iteration modulation: input injection alpha_r and residual FiLM gamma_r (O(R*d) params).
        self.step_norms = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_loops)])
        self.alpha_inj = nn.Parameter(torch.full((n_loops,), 0.1))
        self.gamma_step = nn.Parameter(torch.ones(n_loops, dim) / math.sqrt(float(n_loops)))

        self.final_norm = RMSNormFP32(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

        cos, sin = build_rope_tables(max_seq_len, self.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    @property
    def num_kv_phases(self) -> int:
        if self.kv_refresh_every == 0:
            return 1
        return math.ceil(self.n_loops / self.kv_refresh_every)

    @property
    def num_kv_slots(self) -> int:
        return 1 + self.num_kv_phases * self.core_layers + 1

    def allocate_kv_cache(self, max_seq_len: int | None = None, *, device: torch.device, dtype: torch.dtype) -> StaticKVCache:
        return StaticKVCache(self.num_kv_slots, self.n_heads, max_seq_len or self.max_seq_len, self.head_dim, device=device, dtype=dtype)

    def _should_refresh_kv(self, loop_idx: int) -> bool:
        if loop_idx == 0:
            return True
        if self.kv_refresh_every == 0:
            return False
        return (loop_idx % self.kv_refresh_every) == 0

    def _kv_slot(self, loop_idx: int, sub_idx: int) -> int:
        phase = 0 if self.kv_refresh_every == 0 else (loop_idx // self.kv_refresh_every)
        return 1 + phase * self.core_layers + sub_idx

    def forward_hidden(self, input_ids: torch.Tensor, *, n_loops_override: int | None = None) -> torch.Tensor:
        t = input_ids.shape[1]
        cos = self.rope_cos[:t][None, None, :, :]
        sin = self.rope_sin[:t][None, None, :, :]
        n_loops = self.n_loops if n_loops_override is None else int(n_loops_override)

        h0, _ = self.prelude.forward_full(self.embed(input_ids), cos, sin)
        h = h0
        phase_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * self.core_layers

        for r in range(n_loops):
            refresh = self._should_refresh_kv(r)
            inp = self.step_norms[r](h + self.alpha_inj[r] * h0)
            cur = inp
            for j, blk in enumerate(self.core):
                if refresh:
                    cur, kv = blk.forward_full(cur, cos, sin, cached_kv=None)
                    phase_kvs[j] = kv
                else:
                    cur, _ = blk.forward_full(cur, cos, sin, cached_kv=phase_kvs[j])
            # Residual delta scaled by per-step gamma_r
            h = h + self.gamma_step[r] * (cur - inp)

        out, _ = self.coda.forward_full(h, cos, sin)
        return self.final_norm(out)

    def forward(self, input_ids: torch.Tensor, *, n_loops_override: int | None = None) -> torch.Tensor:
        return self.lm_head(self.forward_hidden(input_ids, n_loops_override=n_loops_override))

    def decode_hidden_step(self, x: torch.Tensor, pos_buf: torch.Tensor, kv_cache: StaticKVCache) -> torch.Tensor:
        """CUDA-Graph-safe single-token decode [1, 1, D] using static KV slots and GPU pos_buf."""
        cos = self.rope_cos.index_select(0, pos_buf).view(1, 1, 1, -1)
        sin = self.rope_sin.index_select(0, pos_buf).view(1, 1, 1, -1)
        mask = kv_cache.mask_for_pos(pos_buf)

        h0 = self.prelude.decode_step(x, cos, sin, kv_cache.k[0], kv_cache.v[0], pos_buf, mask, update_kv=True)
        h = h0
        for r in range(self.n_loops):
            refresh = self._should_refresh_kv(r)
            inp = self.step_norms[r](h + self.alpha_inj[r] * h0)
            cur = inp
            for j, blk in enumerate(self.core):
                slot = self._kv_slot(r, j)
                cur = blk.decode_step(cur, cos, sin, kv_cache.k[slot], kv_cache.v[slot], pos_buf, mask, update_kv=refresh)
            h = h + self.gamma_step[r] * (cur - inp)

        coda_slot = self.num_kv_slots - 1
        out = self.coda.decode_step(h, cos, sin, kv_cache.k[coda_slot], kv_cache.v[coda_slot], pos_buf, mask, update_kv=True)
        return self.final_norm(out)

    def decode_step(self, token_id: torch.Tensor, pos_buf: torch.Tensor, kv_cache: StaticKVCache) -> torch.Tensor:
        return self.lm_head(self.decode_hidden_step(self.embed(token_id), pos_buf, kv_cache))


__all__ = [
    "CachedRoPEAttention",
    "DenseRoPELM",
    "Int8GroupLinear",
    "ReLU2FFN",
    "SandwichLoopLM",
    "StaticKVCache",
    "TransformerBlock",
    "build_rope_tables",
    "convert_module_linears_to_int8",
    "count_unique_params",
]
