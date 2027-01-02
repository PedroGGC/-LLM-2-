"""Tier 2 Modal L4 BF16 — 2KB-KV int4 Fusion, SU2-Chunk Non-Abelian Hybrid, and H-P5/H2-9 GPU Kill-Switches.

All models preserve AGENTS.md invariants:
  - Tied embeddings counted once (count_unique_params)
  - FP32 RoPE / RMSNorm / loss / quaternion transport
  - Strict causality and zero dropout in eval
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm2.research.onda8_agre_banks import BankSOffloadTable
from llm2.research.onda8_chunked_ckda import ChunkedAntikytheraCKDALayer
from llm2.research.onda8_fusion import ChunkedCKDABlock, FusionH1H4H2LM
from llm2.research.onda8_sandwich import ReLU2FFN, apply_rope_with_tables as apply_rope, build_rope_tables
from llm2.research.principia_lab2b import MonarchLinear, MorphoChebyFusedBank, MorphoChebyFusedLinear
from llm2.research.principia_lab5 import RoPEAttention, SwiGLUFFN, count_unique_params
from llm2.research.principia_primitives import DASCAMLP, RMSNormFP32


# ---------------------------------------------------------------------------
# 1. Shared 2KB-KV int4 (The 2KB Token) vs Per-Layer MLA int4
# ---------------------------------------------------------------------------


def wht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Exact orthonormal Walsh-Hadamard Transform along last dim (power of 2, H^T H = I, H = H^T)."""
    n = x.shape[-1]
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"wht_last_dim requires power-of-2 last dim, got {n}")
    h = x
    step = 1
    while step < n:
        h = h.view(*x.shape[:-1], n // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.cat([a + b, a - b], dim=-1)
        step *= 2
    return h.view_as(x) / math.sqrt(float(n))


def fake_quant_int4_hadamard_g32_ste(x: torch.Tensor, group_size: int = 32, eps: float = 1e-6) -> torch.Tensor:
    """2KB-KV v2: Orthonormal Hadamard rotation + group-32 symmetric int4 [-7, 7] fake-QAT with STE."""
    xf = x.float()
    d = xf.shape[-1]
    if (d % group_size) != 0:
        raise ValueError(f"Last dim {d} must be divisible by group_size {group_size}")
    x_rot = wht_last_dim(xf)
    g = x_rot.view(*xf.shape[:-1], d // group_size, group_size)
    scale = g.abs().amax(dim=-1, keepdim=True).clamp_min(eps) / 7.0
    q = torch.clamp(torch.round(g / scale), -7.0, 7.0)
    deq_rot = (q * scale).view_as(xf)
    deq = wht_last_dim(deq_rot)
    return (xf + (deq - xf).detach()).to(x.dtype)


def fake_quant_int8_sym_ste(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Symmetric per-token int8 [-127, 127] fake-QAT with STE (for decoupled k_RoPE phase vector)."""
    xf = x.float()
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(eps) / 127.0
    q = torch.clamp(torch.round(xf / scale), -127.0, 127.0)
    deq = q * scale
    return (xf + (deq - xf).detach()).to(x.dtype)


class SharedLatentKVAttentionV2(nn.Module):
    """2KB-KV v2 Attention: content K,V from Hadamard-128 group-32 int4 c_kv + decoupled shared k_RoPE (int8).

    Total KV cache across ALL top global layers = (d_c/2 + 2*(d_c/32)) + (d_rope + 2) bytes/tok.
    For d_c=128, d_rope=8: (64 + 8) + (8 + 2) = 82 B/tok (<= 84 B/tok, 300x smaller than dense 24,576 B/tok).
    """

    def __init__(self, dim: int, n_heads: int, kv_latent_dim: int = 128, rope_dim: int = 8) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.kv_latent_dim = int(kv_latent_dim)
        self.rope_dim = int(rope_dim)
        self.q_nope_proj = nn.Linear(dim, dim, bias=False)
        self.q_rope_proj = nn.Linear(dim, n_heads * rope_dim, bias=False)
        self.k_up = nn.Linear(kv_latent_dim, dim, bias=False)
        self.v_up = nn.Linear(kv_latent_dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        c_kv: torch.Tensor,
        k_rope: torch.Tensor,
        cos_r: torch.Tensor,
        sin_r: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q_nope = self.q_nope_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        q_rope = self.q_rope_proj(x).view(bsz, seqlen, self.n_heads, self.rope_dim).transpose(1, 2)
        q_rope = apply_rope(q_rope, cos_r, sin_r)

        k_nope = self.k_up(c_kv).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        # k_rope is [B, 1, T, rope_dim] already RoPE-rotated and shared across heads (DeepSeek MLA style)
        k_r = k_rope.expand(bsz, self.n_heads, seqlen, self.rope_dim)
        v = self.v_up(c_kv).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)

        q = torch.cat([q_nope, q_rope], dim=-1)
        k = torch.cat([k_nope, k_r], dim=-1)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(bsz, seqlen, self.dim))


class SharedLatentKVBlockV2(nn.Module):
    def __init__(self, dim: int, n_heads: int, hidden_dim: int, kv_latent_dim: int = 128, rope_dim: int = 8) -> None:
        super().__init__()
        self.n1 = RMSNormFP32(dim)
        self.attn = SharedLatentKVAttentionV2(dim, n_heads, kv_latent_dim=kv_latent_dim, rope_dim=rope_dim)
        self.n2 = RMSNormFP32(dim)
        self.ffn = SwiGLUFFN(dim, hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        c_kv: torch.Tensor,
        k_rope: torch.Tensor,
        cos_r: torch.Tensor,
        sin_r: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.n1(x), c_kv, k_rope, cos_r, sin_r)
        x = x + self.ffn(self.n2(x))
        return x


class FusionSuperV2LM(nn.Module):
    """Super-Fusion v2: Marlin Phi_k + GateRQ 2-bit Bank S + 2KB-KV v2 (Hadamard-128 + Group-32 + decoupled k_RoPE).

    Global KV footprint = 82 B/tok (d_c=128 int4 g32 [72 B] + d_rope=8 int8 [10 B] <= 84 B/tok).
    """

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
        kv_latent_dim: int = 128,
        kv_group_size: int = 32,
        rope_dim: int = 8,
        phi_rank: int = 32,
        num_entries: int = 1 << 20,
        engram_dim: int = 128,
        d_gate: int = 64,
        dropout: float = 0.15,
        max_seq_len: int = 1024,
        resident_gpu: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.n_loops = int(n_loops)
        self.kv_latent_dim = int(kv_latent_dim)
        self.kv_group_size = int(kv_group_size)
        self.rope_dim = int(rope_dim)
        # (d_c/2 int4 + 2*(d_c/g) fp16 scales) + (d_rope int8 + 2 fp16 scale) = 72 + 10 = 82 B/tok
        self.kv_bytes_per_tok = (kv_latent_dim // 2) + 2 * (kv_latent_dim // kv_group_size) + rope_dim + 2

        self.embed = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)

        self.prelude = ChunkedCKDABlock(
            dim, n_heads, hidden_dim, action_heads=action_heads, chunk_size=chunk_size, action_content_so2=True
        )
        self.core = nn.ModuleList(
            [
                ChunkedCKDABlock(
                    dim, n_heads, hidden_dim, action_heads=action_heads, chunk_size=chunk_size, action_content_so2=True
                )
                for _ in range(core_layers)
            ]
        )
        self.step_norms = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_loops)])
        self.alpha_inj = nn.Parameter(torch.full((n_loops,), 0.1))
        self.gamma_step = nn.Parameter(torch.ones(n_loops, dim) / math.sqrt(float(n_loops)))
        self.phi_down = nn.ModuleList([nn.Linear(dim, phi_rank, bias=False) for _ in range(n_loops)])
        self.phi_up = nn.ModuleList([nn.Linear(phi_rank, dim, bias=False) for _ in range(n_loops)])
        for up in self.phi_up:
            nn.init.zeros_(up.weight)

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

        self.kv_anchor_norm = RMSNormFP32(dim)
        self.kv_down = nn.Linear(dim, kv_latent_dim, bias=False)
        self.k_rope_down = nn.Linear(dim, rope_dim, bias=False)
        self.coda = nn.ModuleList(
            [
                SharedLatentKVBlockV2(dim, n_heads, hidden_dim, kv_latent_dim=kv_latent_dim, rope_dim=rope_dim)
                for _ in range(coda_layers)
            ]
        )

        self.final_norm = RMSNormFP32(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

        cos_r, sin_r = build_rope_tables(max_seq_len, rope_dim)
        self.register_buffer("rope_cos_r", cos_r, persistent=False)
        self.register_buffer("rope_sin_r", sin_r, persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        t = input_ids.shape[1]
        cos_r = self.rope_cos_r[:t][None, None, :, :]
        sin_r = self.rope_sin_r[:t][None, None, :, :]

        x = self.embed(input_ids)
        e_s = fake_quant_int2_sym_ste(self.bank_s.fetch_sequence(input_ids, device=x.device, dtype=x.dtype))

        h0 = self.prelude(x)
        h = h0
        for r in range(self.n_loops):
            inp = self.step_norms[r](h + self.alpha_inj[r] * h0)
            inp = inp + self.phi_up[r](F.silu(self.phi_down[r](inp)))
            cur = inp
            for blk in self.core:
                cur = blk(cur)
            h = h + self.gamma_step[r] * (cur - inp)

        h = self.bank_s.fuse_residual(h, e_s, record_gate_stats=True)
        h_anc = self.kv_anchor_norm(h)
        c_kv = fake_quant_int4_hadamard_g32_ste(self.kv_down(h_anc), group_size=self.kv_group_size)
        k_rope_raw = fake_quant_int8_sym_ste(self.k_rope_down(h_anc)).unsqueeze(1)  # [B, 1, T, rope_dim]
        k_rope = apply_rope(k_rope_raw, cos_r, sin_r)

        for blk in self.coda:
            h = blk(h, c_kv, k_rope, cos_r, sin_r)
        return self.lm_head(self.final_norm(h))


def fake_quant_int4_sym_ste(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Symmetric per-token int4 [-7, 7] fake quantization with Straight-Through Estimator (FP32 internal)."""
    xf = x.float()
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(eps) / 7.0
    q = torch.clamp(torch.round(xf / scale), -7.0, 7.0)
    deq = q * scale
    return (xf + (deq - xf).detach()).to(x.dtype)


class SharedLatentKVAttention(nn.Module):
    """Causal global attention reading K,V decoded from a shared int4-compressed latent c_t."""

    def __init__(self, dim: int, n_heads: int, kv_latent_dim: int = 64) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.kv_latent_dim = int(kv_latent_dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_up = nn.Linear(kv_latent_dim, dim, bias=False)
        self.v_up = nn.Linear(kv_latent_dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        c_kv: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_up(c_kv).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_up(c_kv).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(bsz, seqlen, self.dim))


class SharedLatentKVBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, hidden_dim: int, kv_latent_dim: int = 64) -> None:
        super().__init__()
        self.n1 = RMSNormFP32(dim)
        self.attn = SharedLatentKVAttention(dim, n_heads, kv_latent_dim=kv_latent_dim)
        self.n2 = RMSNormFP32(dim)
        self.ffn = SwiGLUFFN(dim, hidden_dim)

    def forward(self, x: torch.Tensor, c_kv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.n1(x), c_kv, cos, sin)
        x = x + self.ffn(self.n2(x))
        return x


class Fusion2KBKVTop3LM(nn.Module):
    """Onda 8 Fusion (H1+H4+H2) + Shared Cross-Layer int4 2KB-KV anchored at entry to 3L Global Coda (L=9).

    Compresses all 3 global layers' KV cache into a single int4 latent vector c_t in R^{kv_latent_dim}
    (64 * 0.5B + 4B = 36 B/tok vs 6,144 B/tok FP16 across 3 global layers = 170.7x KV compression).
    """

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
        kv_latent_dim: int = 64,
        num_entries: int = 1 << 20,
        engram_dim: int = 128,
        d_gate: int = 64,
        dropout: float = 0.15,
        max_seq_len: int = 1024,
        resident_gpu: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.n_loops = int(n_loops)
        self.kv_latent_dim = int(kv_latent_dim)
        self.kv_bytes_per_tok = (kv_latent_dim // 2) + 4  # int4 payload + FP32 scale

        self.embed = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)

        self.prelude = ChunkedCKDABlock(
            dim, n_heads, hidden_dim, action_heads=action_heads, chunk_size=chunk_size, action_content_so2=True
        )
        self.core = nn.ModuleList(
            [
                ChunkedCKDABlock(
                    dim, n_heads, hidden_dim, action_heads=action_heads, chunk_size=chunk_size, action_content_so2=True
                )
                for _ in range(core_layers)
            ]
        )
        self.step_norms = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_loops)])
        self.alpha_inj = nn.Parameter(torch.full((n_loops,), 0.1))
        self.gamma_step = nn.Parameter(torch.ones(n_loops, dim) / math.sqrt(float(n_loops)))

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

        # Single cross-layer KV bottleneck anchored at L=9 (shared by L=9, 10, 11)
        self.kv_anchor_norm = RMSNormFP32(dim)
        self.kv_down = nn.Linear(dim, kv_latent_dim, bias=False)
        self.coda = nn.ModuleList(
            [SharedLatentKVBlock(dim, n_heads, hidden_dim, kv_latent_dim=kv_latent_dim) for _ in range(coda_layers)]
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

        h0 = self.prelude(x)
        h = h0
        for r in range(self.n_loops):
            inp = self.step_norms[r](h + self.alpha_inj[r] * h0)
            cur = inp
            for blk in self.core:
                cur = blk(cur)
            h = h + self.gamma_step[r] * (cur - inp)

        h = self.bank_s.fuse_residual(h, e_s, record_gate_stats=True)
        c_kv = fake_quant_int4_sym_ste(self.kv_down(self.kv_anchor_norm(h)))

        for blk in self.coda:
            h = blk(h, c_kv, cos, sin)
        return self.lm_head(self.final_norm(h))


# ---------------------------------------------------------------------------
# 2. Moonshot R1 (H-P2) — SU2-Chunk Non-Abelian SO(4) WY-Chunked Attention
# ---------------------------------------------------------------------------


def quat_to_so4_adjoint(q: torch.Tensor) -> torch.Tensor:
    """Map unit quaternions q[..., 4] -> bilateral adjoint SO(4) matrices [..., 4, 4] in FP32.

    Lambda(q) = rho_L(q) @ rho_R(q^dagger) satisfies:
      - Lambda(q1 * q2) = Lambda(q1) @ Lambda(q2)  (exact non-abelian homomorphism)
      - Lambda(q)^T Lambda(q) = I_4, det = +1      (exact orthogonality, bounded norm)
      - Lambda(-q) = Lambda(q)                     (eliminates double-cover sign flip)
    """
    w, x, y, z = q.unbind(dim=-1)
    # Closed-form adjoint SO(3) embedded in SO(4): block_diag(1, R(q))
    # Saves 4x4 matmul overhead while remaining algebraically identical to rho_L(q) rho_R(q^dagger)!
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    ones = torch.ones_like(w)
    zeros = torch.zeros_like(w)

    r0 = torch.stack([ones, zeros, zeros, zeros], dim=-1)
    r1 = torch.stack([zeros, 1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1)
    r2 = torch.stack([zeros, 2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1)
    r3 = torch.stack([zeros, 2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1)
    return torch.stack([r0, r1, r2, r3], dim=-2)


def _hillis_steele_chunk_scan(
    lam_c: torch.Tensor,
    u_c: torch.Tensor,
    s0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact associative parallel prefix scan inside a chunk of size B (power of 2, e.g. 16).

    lam_c: [N, B, 4, 4] (scaled orthogonal transitions gamma_t * Lambda_t)
    u_c:   [N, B, 4, Dv] (rank-1 state updates)
    s0:    [N, 4, Dv] (incoming state before chunk)
    Returns:
      states: [N, B, 4, Dv]
      s_end:  [N, 4, Dv]
    """
    b = lam_c.shape[1]
    p = lam_c
    acc = u_c
    stride = 1
    while stride < b:
        p_prev = p[:, :-stride]
        acc_prev = acc[:, :-stride]
        p_cur = p[:, stride:]
        acc_cur = acc[:, stride:]
        new_p = torch.matmul(p_cur, p_prev)
        new_acc = torch.matmul(p_cur, acc_prev) + acc_cur
        p = torch.cat([p[:, :stride], new_p], dim=1)
        acc = torch.cat([acc[:, :stride], new_acc], dim=1)
        stride *= 2
    states = torch.matmul(p, s0.unsqueeze(1)) + acc
    return states, states[:, -1]


class SU2ChunkLayer(nn.Module):
    """Non-abelian SU(2) -> SO(4) WY-Chunked Recurrent Mixer (O(1) state, parallel intra-chunk scan).

    Operates block-diagonally on d_s = head_dim // 4 quaternion 4-blocks per head, keeping
    exact non-commutative transport (AB != BA) with strictly bounded state norm (gamma in (0, 1],
    Action heads pinned to gamma == 1.0).
    """

    def __init__(
        self,
        dim: int,
        n_heads: int = 8,
        *,
        action_heads: int = 2,
        chunk_size: int = 16,
    ) -> None:
        super().__init__()
        if (dim // n_heads) % 4 != 0:
            raise ValueError("head_dim must be divisible by 4 for SU2ChunkLayer")
        if (chunk_size & (chunk_size - 1)) != 0:
            raise ValueError("chunk_size must be a power of 2 for Hillis-Steele scan")
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.d_s = self.head_dim // 4
        self.action_heads = int(action_heads)
        self.chunk_size = int(chunk_size)

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        # Compact quaternion generator: 4 params per 4-block (= dim total)
        self.quat_proj = nn.Linear(dim, dim, bias=True)
        self.gamma_proj = nn.Linear(dim, n_heads, bias=True)
        self.beta_proj = nn.Linear(dim, n_heads, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.norm = RMSNormFP32(dim)

        # Initialize close to identity rotation (w=1, x=y=z=0) and slow decay
        nn.init.zeros_(self.quat_proj.bias)
        with torch.no_grad():
            self.quat_proj.bias.view(n_heads, self.d_s, 4)[..., 0] = 2.0
        nn.init.constant_(self.gamma_proj.bias, 2.5)
        nn.init.constant_(self.beta_proj.bias, -1.5)

    def forward(
        self,
        x: torch.Tensor,
        *,
        use_sequential: bool = False,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        H, D, ds = self.n_heads, self.head_dim, self.d_s

        q = F.normalize(self.q_proj(x).float().view(bsz, seqlen, H, ds, 4), dim=-1)
        k = F.normalize(self.k_proj(x).float().view(bsz, seqlen, H, ds, 4), dim=-1)
        v = self.v_proj(x).float().view(bsz, seqlen, H, ds, 4)

        quat_raw = self.quat_proj(x).float().view(bsz, seqlen, H, ds, 4)
        quat = quat_raw / torch.sqrt((quat_raw * quat_raw).sum(dim=-1, keepdim=True) + 1e-8)
        lam = quat_to_so4_adjoint(quat)  # [B, T, H, ds, 4, 4]

        gamma = torch.sigmoid(self.gamma_proj(x).float())  # [B, T, H]
        if self.action_heads > 0:
            gamma = torch.cat(
                [torch.ones_like(gamma[:, :, : self.action_heads]), gamma[:, :, self.action_heads :]], dim=-1
            )
        beta = torch.sigmoid(self.beta_proj(x).float())  # [B, T, H]

        # Scale transitions and build block-local 4x4 state updates u_t = beta_t * k_t v_t^T
        # Each 4-block tracks a 4x4 state (total state = H * ds * 16 = 4 * dim floats, ultra-fast in SRAM!)
        lam_scaled = lam * gamma[:, :, :, None, None, None]  # [B, T, H, ds, 4, 4]
        u = (beta[:, :, :, None, None, None]) * torch.einsum("bthdi,bthdj->bthdij", k, v)  # [B, T, H, ds, 4, 4]

        # Flatten [B, H, ds] -> N for batched scan
        N = bsz * H * ds
        lam_n = lam_scaled.permute(0, 2, 3, 1, 4, 5).reshape(N, seqlen, 4, 4)
        u_n = u.permute(0, 2, 3, 1, 4, 5).reshape(N, seqlen, 4, 4)
        q_n = q.permute(0, 2, 3, 1, 4).reshape(N, seqlen, 4)

        s = torch.zeros((N, 4, 4), device=x.device, dtype=torch.float32)
        if use_sequential or seqlen == 1:
            outs = []
            for t in range(seqlen):
                s = torch.matmul(lam_n[:, t], s) + u_n[:, t]
                outs.append(torch.einsum("nij,ni->nj", s, q_n[:, t]))
            y_n = torch.stack(outs, dim=1)
        else:
            cs = self.chunk_size
            pad = (cs - (seqlen % cs)) % cs
            if pad > 0:
                eye_pad = torch.eye(4, device=x.device, dtype=torch.float32).view(1, 1, 4, 4).expand(N, pad, 4, 4)
                lam_p = torch.cat([lam_n, eye_pad], dim=1)
                u_p = torch.cat([u_n, torch.zeros((N, pad, 4, 4), device=x.device, dtype=torch.float32)], dim=1)
            else:
                lam_p, u_p = lam_n, u_n
            n_chunks = lam_p.shape[1] // cs
            lam_chunks = lam_p.view(N, n_chunks, cs, 4, 4)
            u_chunks = u_p.view(N, n_chunks, cs, 4, 4)
            all_states = []
            for c_idx in range(n_chunks):
                st_c, s = _hillis_steele_chunk_scan(lam_chunks[:, c_idx], u_chunks[:, c_idx], s)
                all_states.append(st_c)
            states = torch.cat(all_states, dim=1)[:, :seqlen]  # [N, T, 4, 4]
            y_n = torch.einsum("ntij,nti->ntj", states, q_n)

        y = y_n.view(bsz, H, ds, seqlen, 4).permute(0, 3, 1, 2, 4).contiguous().view(bsz, seqlen, self.dim)
        return self.out_proj(self.norm(y.to(x.dtype)))


class SU2TopGlobalLM(nn.Module):
    """3:1 Hybrid LM: 9L SU2ChunkLayer (non-abelian SO(4)) + 3L Top Global RoPE + pure SwiGLU."""

    def __init__(
        self,
        *,
        vocab_size: int = 50257,
        dim: int = 512,
        n_layers: int = 12,
        n_heads: int = 8,
        hidden_dim: int = 1536,
        action_heads: int = 2,
        chunk_size: int = 16,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_layers = n_layers
        self.embed = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)

        n_global = max(1, n_layers // 4)
        global_set = set(range(n_layers - n_global, n_layers))
        self.global_layer_indices = sorted(global_set)

        self.n1 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.n2 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.mixers = nn.ModuleList()
        self.ffns = nn.ModuleList()
        for l_idx in range(n_layers):
            if l_idx in global_set:
                self.mixers.append(RoPEAttention(dim, n_heads))
            else:
                self.mixers.append(SU2ChunkLayer(dim, n_heads=n_heads, action_heads=action_heads, chunk_size=chunk_size))
            self.ffns.append(SwiGLUFFN(dim, hidden_dim))

        self.final_norm = RMSNormFP32(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for n1, mix, n2, ffn in zip(self.n1, self.mixers, self.n2, self.ffns):
            x = x + mix(n1(x))
            x = x + ffn(n2(x))
        return self.lm_head(self.final_norm(x))


# ---------------------------------------------------------------------------
# 3. Moonshot R2 (H2-9) — GPU-Ready Dendritic-Cone-Kaczmarz (Zero .backward())
# ---------------------------------------------------------------------------


class DendriticConeKaczmarzGPU(nn.Module):
    """Local 3-factor Oja + Normalized Kaczmarz skill bank with rigid angular cones (requires_grad=False)."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        *,
        rank: int = 32,
        max_branches: int = 16,
        tau_min: float = 0.34,
        tau_new: float = 0.15,
        delta_margin: float = 0.28,
        delta_sep: float = 0.12,
        eta_u: float = 0.004,
        eta_v: float = 0.35,
        eta_k: float = 0.05,
        c0_mod: float = 0.5,
        rho_max: float = 12.0,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.rank = int(rank)
        self.max_branches = int(max_branches)
        self.tau_min = float(tau_min)
        self.tau_new = float(tau_new)
        self.delta_margin = float(delta_margin)
        self.delta_sep = float(delta_sep)
        self.eta_u = float(eta_u)
        self.eta_v = float(eta_v)
        self.eta_k = float(eta_k)
        self.c0_mod = float(c0_mod)
        self.rho_max = float(rho_max)

        # All tensors strictly non-differentiable buffers (zero autograd tape!)
        self.register_buffer("prototypes", torch.zeros(max_branches, d_in, dtype=torch.float32))
        self.register_buffer("taus", torch.full((max_branches,), 2.0, dtype=torch.float32))
        self.register_buffer("U", torch.zeros(max_branches, d_in, rank, dtype=torch.float32))
        self.register_buffer("V", torch.zeros(max_branches, d_out, 3 * rank, dtype=torch.float32))
        self.register_buffer("active", torch.zeros(max_branches, dtype=torch.bool))
        self.register_buffer("frozen", torch.zeros(max_branches, dtype=torch.bool))
        self.n_active = 0

    @staticmethod
    def _rmsnorm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)

    @staticmethod
    def _psi(z: torch.Tensor) -> torch.Tensor:
        th = torch.tanh(z)
        return torch.cat([F.relu(z), F.relu(-z), th * th], dim=-1)

    @torch.no_grad()
    def predict_delta(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute sparse dendritic residual delta_y for x [B, d_in] (or [d_in])."""
        squeeze = x.ndim == 1
        if squeeze:
            x = x.unsqueeze(0)
        xf = x.float()
        bsz = xf.shape[0]
        if self.n_active == 0:
            dy = torch.zeros(bsz, self.d_out, device=xf.device, dtype=torch.float32)
            al = torch.zeros(bsz, 0, device=xf.device, dtype=torch.float32)
            return (dy.squeeze(0), al.squeeze(0)) if squeeze else (dy, al)

        k_act = self.prototypes[: self.n_active]  # [M, d_in]
        t_act = self.taus[: self.n_active]  # [M]
        x_hat = xf / (xf.norm(dim=-1, keepdim=True) + 1e-6)
        cos = x_hat @ k_act.T  # [B, M]
        alphas = torch.clamp((cos - t_act.unsqueeze(0)) / (1.0 - t_act.unsqueeze(0) + 1e-6), 0.0, 1.0)

        x_tilde = self._rmsnorm(xf)  # [B, d_in]
        dy = torch.zeros(bsz, self.d_out, device=xf.device, dtype=torch.float32)
        active_mask = alphas > 0.0
        for b_idx in range(self.n_active):
            rows = active_mask[:, b_idx]
            if not bool(rows.any()):
                continue
            z = x_tilde[rows] @ self.U[b_idx]  # [n, r]
            psi = self._psi(z)  # [n, 3r]
            dy[rows] += alphas[rows, b_idx].unsqueeze(-1) * (psi @ self.V[b_idx].T)
        return (dy.squeeze(0), alphas.squeeze(0)) if squeeze else (dy, alphas)

    @torch.no_grad()
    def local_step(
        self,
        x: torch.Tensor,
        target_residual: torch.Tensor,
        *,
        allow_recruit: bool = True,
        update_prototype: bool = True,
        rng: torch.Generator | None = None,
    ) -> float:
        """One local 3-factor Oja + Normalized Kaczmarz update on a single sample (zero .backward())."""
        xf = x.float()
        yf = target_residual.float()
        dy, alphas = self.predict_delta(xf)
        err = yf - dy
        err_norm = float(err.norm().item())

        # Find highest-activation plastic (unfrozen) branch
        best_b = -1
        best_a = 0.0
        for b_idx in range(self.n_active):
            if not bool(self.frozen[b_idx]):
                a_val = float(alphas[b_idx].item())
                if a_val > best_a:
                    best_a = a_val
                    best_b = b_idx

        x_hat = xf / (xf.norm() + 1e-6)
        if best_b < 0 and allow_recruit and err_norm > self.tau_new and self.n_active < self.max_branches:
            b_new = self.n_active
            self.n_active += 1
            self.active[b_new] = True
            self.frozen[b_new] = False
            self.prototypes[b_new].copy_(x_hat)
            raw = torch.randn(self.d_in, self.rank, generator=rng, device="cpu", dtype=torch.float32).to(xf.device)
            q_mat, _ = torch.linalg.qr(raw, mode="reduced")
            self.U[b_new].copy_(q_mat)
            self.V[b_new].zero_()
            max_frz = -1.0
            for bf in range(b_new):
                if bool(self.frozen[bf]):
                    max_frz = max(max_frz, float(torch.dot(self.prototypes[bf], x_hat).item()))
            self.taus[b_new] = min(0.95, max(self.tau_min, max_frz + self.delta_sep))
            best_b = b_new
            best_a = 1.0

        if best_b < 0:
            return err_norm

        x_tilde = self._rmsnorm(xf)
        z = x_tilde @ self.U[best_b]  # [r]
        psi = self._psi(z)  # [3r]
        m_mod = err_norm / (err_norm + self.c0_mod)

        # 3-factor Oja update on U
        dU = torch.outer(x_tilde, z) - self.U[best_b] @ torch.outer(z, z)
        self.U[best_b].add_(dU, alpha=self.eta_u * m_mod)

        # Normalized Kaczmarz update on V with Frobenius cap
        denom = 1e-4 + float((best_a * psi).pow(2).sum().item())
        self.V[best_b].add_(torch.outer(err, psi), alpha=self.eta_v * best_a / denom)
        v_norm = float(self.V[best_b].norm().item())
        if v_norm > self.rho_max:
            self.V[best_b].mul_(self.rho_max / (v_norm + 1e-6))

        if update_prototype:
            new_k = (1.0 - self.eta_k) * self.prototypes[best_b] + self.eta_k * x_hat
            self.prototypes[best_b].copy_(new_k / (new_k.norm() + 1e-6))
        return err_norm

    @torch.no_grad()
    def consolidate_plastic_branches(self, xs: torch.Tensor, ys: torch.Tensor, refine_epochs: int = 3) -> None:
        """Calibrate rigid angular cone thresholds against all frozen branches, refine V, then freeze."""
        x_hat = xs.float() / (xs.float().norm(dim=-1, keepdim=True) + 1e-6)
        plastic_ids = [b for b in range(self.n_active) if not bool(self.frozen[b])]
        if not plastic_ids:
            return
        for b in plastic_ids:
            min_cos = float((x_hat @ self.prototypes[b]).min().item())
            max_frz = -1.0
            for bf in range(self.n_active):
                if bool(self.frozen[bf]):
                    max_frz = max(max_frz, float(torch.dot(self.prototypes[bf], self.prototypes[b]).item()))
            self.taus[b] = min(0.92, max(self.tau_min, min_cos - self.delta_margin, max_frz + self.delta_sep))
        for _ in range(refine_epochs):
            for i in range(xs.shape[0]):
                self.local_step(xs[i], ys[i], allow_recruit=False, update_prototype=False)
        for b in plastic_ids:
            self.frozen[b] = True


def fake_quant_int2_sym_ste(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Symmetric 2-bit ({-1.5, -0.5, +0.5, +1.5} * scale) fake-QAT with STE (GateRQ Bank S 8x RAM compression)."""
    xf = x.float()
    scale = (xf.abs().amax(dim=-1, keepdim=True).clamp_min(eps)) / 1.5
    q = torch.clamp(torch.round(xf / scale - 0.5) + 0.5, -1.5, 1.5)
    deq = q * scale
    return (xf + (deq - xf).detach()).to(x.dtype)


class MLAInt4InterleavedLM(nn.Module):
    """3:1 Hybrid (9L CKDA + 3L Interleaved Global @ L=3,7,11) with independent per-layer int4 MLA KV."""

    def __init__(
        self,
        *,
        vocab_size: int = 50257,
        dim: int = 512,
        n_layers: int = 12,
        n_heads: int = 8,
        hidden_dim: int = 1536,
        action_heads: int = 2,
        chunk_size: int = 64,
        kv_latent_dim: int = 128,
        max_seq_len: int = 1024,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_layers = n_layers
        self.head_dim = dim // n_heads
        self.embed = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)
        global_set = {l for l in range(n_layers) if (l % 4 == 3)}
        self.global_layer_indices = sorted(global_set)
        self.kv_bytes_per_tok = len(global_set) * ((kv_latent_dim // 2) + 4)

        self.blocks = nn.ModuleList()
        self.kv_downs = nn.ModuleDict()
        for l_idx in range(n_layers):
            if l_idx in global_set:
                self.kv_downs[str(l_idx)] = nn.Sequential(RMSNormFP32(dim), nn.Linear(dim, kv_latent_dim, bias=False))
                self.blocks.append(SharedLatentKVBlock(dim, n_heads, hidden_dim, kv_latent_dim=kv_latent_dim))
            else:
                self.blocks.append(
                    ChunkedCKDABlock(dim, n_heads, hidden_dim, action_heads=action_heads, chunk_size=chunk_size)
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
        for l_idx, blk in enumerate(self.blocks):
            key = str(l_idx)
            if key in self.kv_downs:
                c_kv = fake_quant_int4_sym_ste(self.kv_downs[key](x))
                x = blk(x, c_kv, cos, sin)
            else:
                x = blk(x)
        return self.lm_head(self.final_norm(x))


class FusionGateRQ2BitLM(FusionH1H4H2LM):
    """Onda 8 Fusion with GateRQ 2-bit symmetric fake-QAT on Bank S embeddings (8x host RAM compression)."""

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        t = input_ids.shape[1]
        cos = self.rope_cos[:t][None, None, :, :]
        sin = self.rope_sin[:t][None, None, :, :]
        x = self.embed(input_ids)
        e_s = fake_quant_int2_sym_ste(self.bank_s.fetch_sequence(input_ids, device=x.device, dtype=x.dtype))
        h0 = self.prelude(x)
        h = h0
        for r in range(self.n_loops):
            inp = self.step_norms[r](h + self.alpha_inj[r] * h0)
            cur = inp
            for blk in self.core:
                cur = blk(cur)
            h = h + self.gamma_step[r] * (cur - inp)
        h = self.bank_s.fuse_residual(h, e_s, record_gate_stats=True)
        for blk in self.coda:
            h, _ = blk.forward_full(h, cos, sin)
        return self.lm_head(self.final_norm(h))


class FusionMarlinPhiLM(FusionH1H4H2LM):
    """Onda 8 Fusion + Marlin Phi_k per-loop low-rank state adapters (rank=32) over the shared 2L Core."""

    def __init__(self, *args, phi_rank: int = 32, **kwargs) -> None:  # type: ignore[no-untyped-def]
        super().__init__(*args, **kwargs)
        self.phi_down = nn.ModuleList([nn.Linear(self.dim, phi_rank, bias=False) for _ in range(self.n_loops)])
        self.phi_up = nn.ModuleList([nn.Linear(phi_rank, self.dim, bias=False) for _ in range(self.n_loops)])
        for up in self.phi_up:
            nn.init.zeros_(up.weight)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        t = input_ids.shape[1]
        cos = self.rope_cos[:t][None, None, :, :]
        sin = self.rope_sin[:t][None, None, :, :]
        x = self.embed(input_ids)
        e_s = self.bank_s.fetch_sequence(input_ids, device=x.device, dtype=x.dtype)
        h0 = self.prelude(x)
        h = h0
        for r in range(self.n_loops):
            inp = self.step_norms[r](h + self.alpha_inj[r] * h0)
            inp = inp + self.phi_up[r](F.silu(self.phi_down[r](inp)))
            cur = inp
            for blk in self.core:
                cur = blk(cur)
            h = h + self.gamma_step[r] * (cur - inp)
        h = self.bank_s.fuse_residual(h, e_s, record_gate_stats=True)
        for blk in self.coda:
            h, _ = blk.forward_full(h, cos, sin)
        return self.lm_head(self.final_norm(h))


class FusionSuperV1LM(Fusion2KBKVTop3LM):
    """Super-Fusion v1: Marlin Phi_k (rank=32) + GateRQ 2-bit Bank S (8x RAM) + Shared int4 2KB-KV dc128 (68 B/tok)."""

    def __init__(self, *args, phi_rank: int = 32, **kwargs) -> None:  # type: ignore[no-untyped-def]
        super().__init__(*args, **kwargs)
        self.phi_down = nn.ModuleList([nn.Linear(self.dim, phi_rank, bias=False) for _ in range(self.n_loops)])
        self.phi_up = nn.ModuleList([nn.Linear(phi_rank, self.dim, bias=False) for _ in range(self.n_loops)])
        for up in self.phi_up:
            nn.init.zeros_(up.weight)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        t = input_ids.shape[1]
        cos = self.rope_cos[:t][None, None, :, :]
        sin = self.rope_sin[:t][None, None, :, :]
        x = self.embed(input_ids)
        e_s = fake_quant_int2_sym_ste(self.bank_s.fetch_sequence(input_ids, device=x.device, dtype=x.dtype))
        h0 = self.prelude(x)
        h = h0
        for r in range(self.n_loops):
            inp = self.step_norms[r](h + self.alpha_inj[r] * h0)
            inp = inp + self.phi_up[r](F.silu(self.phi_down[r](inp)))
            cur = inp
            for blk in self.core:
                cur = blk(cur)
            h = h + self.gamma_step[r] * (cur - inp)
        h = self.bank_s.fuse_residual(h, e_s, record_gate_stats=True)
        c_kv = fake_quant_int4_sym_ste(self.kv_down(self.kv_anchor_norm(h)))
        for blk in self.coda:
            h = blk(h, c_kv, cos, sin)
        return self.lm_head(self.final_norm(h))


class GQA2PostGateAttention(nn.Module):
    """E7 Global Attention: 2 KV heads (4x less KV-cache) + Post-SDPA sigmoid gate."""

    def __init__(self, dim: int, n_heads: int = 8, n_kv_heads: int = 2) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.gate_proj = nn.Linear(dim, dim, bias=True)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        nn.init.constant_(self.gate_proj.bias, 1.0)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        try:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True, enable_gqa=True)
        except TypeError:
            rep = self.n_heads // self.n_kv_heads
            out = F.scaled_dot_product_attention(
                q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), dropout_p=0.0, is_causal=True
            )
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.dim)
        return self.o_proj(out * torch.sigmoid(self.gate_proj(x)))


class E7ReLU2GQA2LM(nn.Module):
    """E7 Candidate at 100M tok: 3:1 (9L CKDA + 3L GQA-2 Post-SDPA Gate) + native ReLU^2 FFN."""

    def __init__(
        self,
        *,
        vocab_size: int = 50257,
        dim: int = 512,
        n_layers: int = 12,
        n_heads: int = 8,
        hidden_dim: int = 2048,
        action_heads: int = 2,
        chunk_size: int = 64,
        max_seq_len: int = 1024,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.head_dim = dim // n_heads
        self.embed = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)
        n_global = max(1, n_layers // 4)
        global_set = set(range(n_layers - n_global, n_layers))
        self.n1 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.n2 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.mixers = nn.ModuleList()
        self.is_global: list[bool] = []
        self.ffns = nn.ModuleList([ReLU2FFN(dim, hidden_dim) for _ in range(n_layers)])
        for l_idx in range(n_layers):
            if l_idx in global_set:
                self.mixers.append(GQA2PostGateAttention(dim, n_heads=n_heads, n_kv_heads=min(2, n_heads)))
                self.is_global.append(True)
            else:
                self.mixers.append(ChunkedAntikytheraCKDALayer(dim, n_heads=n_heads, action_heads=action_heads, chunk_size=chunk_size))
                self.is_global.append(False)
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
        for n1, mix, is_g, n2, ffn in zip(self.n1, self.mixers, self.is_global, self.n2, self.ffns):
            x = x + (mix(n1(x), cos, sin) if is_g else mix(n1(x)))
            x = x + ffn(n2(x))
        return self.lm_head(self.final_norm(x))


class MorphoChebyK2SwiGLULM(nn.Module):
    """Clean 100M-tok re-test of T7 Morpho-Cheby (K=2) with PURE SwiGLU (no Haar-FFN)."""

    def __init__(
        self,
        *,
        vocab_size: int = 50257,
        dim: int = 512,
        n_layers: int = 12,
        n_heads: int = 8,
        hidden_dim: int = 1536,
        order: int = 2,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)
        self.bank_w1 = MorphoChebyFusedBank(dim, hidden_dim, order=order)
        self.bank_w3 = MorphoChebyFusedBank(dim, hidden_dim, order=order)
        self.bank_w2 = MorphoChebyFusedBank(hidden_dim, dim, order=order)
        self.n1 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.n2 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.attns = nn.ModuleList([RoPEAttention(dim, n_heads) for _ in range(n_layers)])
        self.w1s = nn.ModuleList()
        self.w3s = nn.ModuleList()
        self.w2s = nn.ModuleList()
        for l_idx in range(n_layers):
            z = -1.0 + 2.0 * (l_idx / max(1, n_layers - 1))
            self.w1s.append(MorphoChebyFusedLinear(self.bank_w1, z))
            self.w3s.append(MorphoChebyFusedLinear(self.bank_w3, z))
            self.w2s.append(MorphoChebyFusedLinear(self.bank_w2, z))
        self.final_norm = RMSNormFP32(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for n1, attn, n2, w1, w3, w2 in zip(self.n1, self.attns, self.n2, self.w1s, self.w3s, self.w2s):
            x = x + attn(n1(x))
            h = n2(x)
            x = x + w2(F.silu(w1(h)) * w3(h))
        return self.lm_head(self.final_norm(x))


class MonarchSwiGLULM(nn.Module):
    """Clean 100M-tok test of T7 MonarchLinear FFN with pure SwiGLU."""

    def __init__(
        self,
        *,
        vocab_size: int = 50257,
        dim: int = 512,
        n_layers: int = 12,
        n_heads: int = 8,
        hidden_dim: int = 1536,
        n_blocks: int = 8,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)
        self.n1 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.n2 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.attns = nn.ModuleList([RoPEAttention(dim, n_heads) for _ in range(n_layers)])
        self.w1s = nn.ModuleList([MonarchLinear(dim, hidden_dim, n_blocks=n_blocks) for _ in range(n_layers)])
        self.w3s = nn.ModuleList([MonarchLinear(dim, hidden_dim, n_blocks=n_blocks) for _ in range(n_layers)])
        self.w2s = nn.ModuleList([MonarchLinear(hidden_dim, dim, n_blocks=n_blocks) for _ in range(n_layers)])
        self.final_norm = RMSNormFP32(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for n1, attn, n2, w1, w3, w2 in zip(self.n1, self.attns, self.n2, self.w1s, self.w3s, self.w2s):
            x = x + attn(n1(x))
            h = n2(x)
            x = x + w2(F.silu(w1(h)) * w3(h))
        return self.lm_head(self.final_norm(x))


class DASCATransformerLM(nn.Module):
    """Clean 100M-tok test of Pillar 2 DASCA + RMSNorm MLP vs dense SwiGLU."""

    def __init__(
        self,
        *,
        vocab_size: int = 50257,
        dim: int = 512,
        n_layers: int = 12,
        n_heads: int = 8,
        hidden_dim: int = 1536,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)
        self.n1 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.n2 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.attns = nn.ModuleList([RoPEAttention(dim, n_heads) for _ in range(n_layers)])
        self.ffns = nn.ModuleList([DASCAMLP(dim, hidden_dim) for _ in range(n_layers)])
        self.final_norm = RMSNormFP32(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for n1, attn, n2, ffn in zip(self.n1, self.attns, self.n2, self.ffns):
            x = x + attn(n1(x))
            x = x + ffn(n2(x))
        return self.lm_head(self.final_norm(x))


__all__ = [
    "DASCATransformerLM",
    "DendriticConeKaczmarzGPU",
    "E7ReLU2GQA2LM",
    "Fusion2KBKVTop3LM",
    "FusionGateRQ2BitLM",
    "FusionMarlinPhiLM",
    "MLAInt4InterleavedLM",
    "MonarchSwiGLULM",
    "MorphoChebyK2SwiGLULM",
    "SU2ChunkLayer",
    "SU2TopGlobalLM",
    "SharedLatentKVAttention",
    "SharedLatentKVBlock",
    "count_unique_params",
    "fake_quant_int2_sym_ste",
    "fake_quant_int4_sym_ste",
    "quat_to_so4_adjoint",
]
