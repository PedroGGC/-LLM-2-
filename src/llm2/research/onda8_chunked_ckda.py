"""Onda 8 (H4) — WY-Chunked Antikythera Action-Angle CKDA & 3:1 Hybrid LM (Pure SwiGLU).

Algebraic identity with AntikytheraCKDALayer (principia_lab3a.py):
    S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) k_t^T
        = S_{t-1} (alpha_t I) + (S_{t-1} (-beta_t k_t)) k_t^T + (beta_t v_t) k_t^T

Because beta_t = sigmoid(beta_proj(x)) is strictly in (0, 1) and alpha_t is in (0, 1]
(with Action heads pinned to alpha_t == 1.0 exact), the eigenvalue along unit key k_t is
alpha_t - beta_t in (-1, 1) — strictly contractive without needing alpha*beta factorization.

Delegates the chunked triangular solve + inter-chunk matmul directly to our validated
llm2.architectures.state_kernels.dplr_chunked (use_triton=False, cuBLAS FP32 internal).
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

from llm2.architectures.state_kernels import dplr_chunked, dplr_sequential
from llm2.research.principia_lab3a import antikythera_warp_angles
from llm2.research.principia_lab5 import RoPEAttention, SwiGLUFFN, count_unique_params
from llm2.research.principia_primitives import RMSNormFP32, apply_so2_binding


if _HAS_TRITON:

    @triton.jit
    def _ckda_b1_state_step_kernel(
        state_ptr,
        q_ptr,
        k_ptr,
        v_ptr,
        alpha_ptr,
        beta_ptr,
        out_ptr,
        stride_sh,
        stride_sv,
        stride_sk,
        stride_vh,
        D: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Fused in-place B=1 Action-Angle CKDA state update + read (1 program per head, FP32 state)."""
        pid_h = tl.program_id(0)
        offs_k = tl.arange(0, D)
        vh_base = pid_h * stride_vh
        q = tl.load(q_ptr + vh_base + offs_k).to(tl.float32)
        k = tl.load(k_ptr + vh_base + offs_k).to(tl.float32)
        alpha = tl.load(alpha_ptr + pid_h).to(tl.float32)
        beta = tl.load(beta_ptr + pid_h).to(tl.float32)

        sh_base = pid_h * stride_sh
        for v_start in range(0, D, BLOCK_V):
            offs_v = v_start + tl.arange(0, BLOCK_V)
            v_vec = tl.load(v_ptr + vh_base + offs_v).to(tl.float32)
            s_ptrs = state_ptr + sh_base + offs_v[:, None] * stride_sv + offs_k[None, :] * stride_sk
            s_tile = tl.load(s_ptrs).to(tl.float32)
            sk = tl.sum(s_tile * k[None, :], axis=1)
            delta = beta * (v_vec - sk)
            s_new = alpha * s_tile + delta[:, None] * k[None, :]
            tl.store(s_ptrs, s_new)
            y_tile = tl.sum(s_new * q[None, :], axis=1)
            tl.store(out_ptr + vh_base + offs_v, y_tile)


def ckda_b1_state_step(
    state: torch.Tensor,
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    *,
    use_triton: bool = True,
) -> torch.Tensor:
    """In-place B=1 CKDA state update + read: S <- alpha*S + beta*(v - S@k)k^T; y = S@q.

    Shapes: state [B, H, D, D] FP32 (updated in-place), q_rot/k_rot/v [B, H, D] FP32, alpha/beta [B, H] FP32.
    Returns y [B, H, D] FP32. Zero dynamic allocation of state copy; CUDA-Graph capturable.
    """
    bsz, n_heads, head_dim = q_rot.shape
    if use_triton and _HAS_TRITON and state.is_cuda and (head_dim & (head_dim - 1)) == 0 and head_dim <= 128:
        q_c = q_rot.contiguous()
        k_c = k_rot.contiguous()
        v_c = v.contiguous()
        a_c = alpha.contiguous()
        b_c = beta.contiguous()
        out = torch.empty_like(v_c)
        n_progs = bsz * n_heads
        block_v = 16 if head_dim >= 32 else head_dim
        _ckda_b1_state_step_kernel[(n_progs,)](
            state,
            q_c,
            k_c,
            v_c,
            a_c,
            b_c,
            out,
            state.stride(1),
            state.stride(2),
            state.stride(3),
            head_dim,
            D=head_dim,
            BLOCK_V=block_v,
            num_warps=4,
        )
        return out

    # Pure PyTorch in-place fallback (CPU or non-pow2 D), also CUDA-Graph capturable
    sk = torch.matmul(state, k_rot.unsqueeze(-1)).squeeze(-1)
    delta = beta.unsqueeze(-1) * (v - sk)
    state.mul_(alpha.unsqueeze(-1).unsqueeze(-1))
    state.add_(delta.unsqueeze(-1) * k_rot.unsqueeze(-2))
    return torch.matmul(state, q_rot.unsqueeze(-1)).squeeze(-1)


class ChunkedAntikytheraCKDALayer(nn.Module):
    """Exact WY-chunked Symplectic Action-Angle CKDA (O(1) state, zero Python token loop).

    Symplectic separation:
      - Action heads ([:action_heads], 25%, alpha == 1.0 exact): NO positional phase warp
        (position-invariant content addressing; optional tiny content-only SO(2) binding).
      - Angle heads ([action_heads:], 75%, learned alpha in (0,1)): Antikythera positional
        phase warp theta(pos, ecc_h) for high-precision language modeling.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int = 8,
        *,
        action_heads: int = 2,
        chunk_size: int = 64,
        action_content_so2: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.action_heads = action_heads
        self.chunk_size = int(chunk_size)
        self.action_content_so2 = bool(action_content_so2)

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.beta_proj = nn.Linear(dim, n_heads, bias=True)
        self.alpha_proj = nn.Linear(dim, n_heads, bias=True)
        # 1 scalar eccentricity parameter per head for Angle heads' positional Antikythera warp
        self.ecc_raw = nn.Parameter(torch.linspace(-0.4, 0.4, n_heads))
        if self.action_heads > 0 and self.action_content_so2:
            # Tiny position-invariant content SO(2) binding strictly for Action heads
            self.action_theta_proj = nn.Linear(dim, self.action_heads * (self.head_dim // 2), bias=False)
        else:
            self.action_theta_proj = None
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.norm = RMSNormFP32(dim)
        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.constant_(self.beta_proj.bias, -1.0)

    def _build_theta(self, x: torch.Tensor, bsz: int, seqlen: int, pos_offset: int) -> torch.Tensor:
        pos = torch.arange(pos_offset, pos_offset + seqlen, device=x.device, dtype=torch.float32)
        ecc = 0.8 * torch.tanh(self.ecc_raw.float()).unsqueeze(-1)
        theta_pos = antikythera_warp_angles(pos, ecc, self.inv_freq).expand(bsz, -1, -1, -1)
        if self.action_heads <= 0:
            return theta_pos
        if self.action_theta_proj is not None:
            theta_act = self.action_theta_proj(x).float().view(bsz, seqlen, self.action_heads, self.head_dim // 2)
        else:
            theta_act = torch.zeros(
                (bsz, seqlen, self.action_heads, self.head_dim // 2), device=x.device, dtype=torch.float32
            )
        return torch.cat([theta_act, theta_pos[:, :, self.action_heads :, :]], dim=2)

    def forward(
        self,
        x: torch.Tensor,
        *,
        state: torch.Tensor | None = None,
        pos_offset: int = 0,
        return_state: bool = False,
        use_sequential: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen, _ = x.shape
        q = F.normalize(self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).float(), dim=-1)
        k = F.normalize(self.k_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).float(), dim=-1)
        v = self.v_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).float()

        # beta strictly in (0, 1) via sigmoid; alpha in (0, 1] with Action heads pinned to 1.0 exact.
        beta = torch.sigmoid(self.beta_proj(x).float())
        alpha = torch.sigmoid(self.alpha_proj(x).float())
        if self.action_heads > 0:
            alpha = torch.cat(
                [torch.ones_like(alpha[:, :, : self.action_heads]), alpha[:, :, self.action_heads :]], dim=-1
            )

        theta = self._build_theta(x, bsz, seqlen, pos_offset)
        k_rot = apply_so2_binding(k, theta)
        q_rot = apply_so2_binding(q, theta)

        # Layout [B, H, T, D] for dplr_chunked / dplr_sequential
        q_h = q_rot.transpose(1, 2)
        k_h = k_rot.transpose(1, 2)
        v_h = v.transpose(1, 2)
        beta_h = beta.transpose(1, 2).unsqueeze(-1)
        alpha_h = alpha.transpose(1, 2).unsqueeze(-1)

        log_w = torch.log(alpha_h.clamp_min(1e-6))
        if self.action_heads > 0:
            # Guarantee exact 0.0 (exp(0)=1.0) on Action heads without rounding noise
            log_w = torch.cat([torch.zeros_like(log_w[:, : self.action_heads]), log_w[:, self.action_heads :]], dim=1)
        a_h = -beta_h * k_h
        v_in = beta_h * v_h

        if seqlen == 1 or use_sequential:
            out_h, new_state = dplr_sequential(q_h, k_h, v_in, log_w, a_h, k_h, state=state)
        else:
            out_h, new_state = dplr_chunked(
                q_h,
                k_h,
                v_in,
                log_w,
                a_h,
                k_h,
                state=state,
                chunk_size=self.chunk_size,
                use_triton=False,
            )

        out = out_h.transpose(1, 2).contiguous().view(bsz, seqlen, self.dim).to(x.dtype)
        y = self.out_proj(self.norm(out))
        if return_state:
            return y, new_state
        return y

    def decode_step_fast(
        self,
        x: torch.Tensor,
        state: torch.Tensor,
        pos_buf: torch.Tensor,
        *,
        use_triton: bool = True,
    ) -> torch.Tensor:
        """CUDA-Graph-capturable B=1 decode step (in-place FP32 state update, zero Python pos sync).

        x: [B, 1, dim], state: [B, H, D, D] FP32 (mutated in-place), pos_buf: [1] int64/float32 tensor on x.device.
        """
        bsz = x.shape[0]
        q = F.normalize(self.q_proj(x).view(bsz, 1, self.n_heads, self.head_dim).float(), dim=-1)
        k = F.normalize(self.k_proj(x).view(bsz, 1, self.n_heads, self.head_dim).float(), dim=-1)
        v = self.v_proj(x).view(bsz, self.n_heads, self.head_dim).float()

        beta = torch.sigmoid(self.beta_proj(x).squeeze(1).float())
        alpha = torch.sigmoid(self.alpha_proj(x).squeeze(1).float())
        if self.action_heads > 0:
            alpha = torch.cat(
                [torch.ones_like(alpha[:, : self.action_heads]), alpha[:, self.action_heads :]], dim=-1
            )

        ecc = 0.8 * torch.tanh(self.ecc_raw.float()).unsqueeze(-1)
        theta_pos = antikythera_warp_angles(pos_buf.float(), ecc, self.inv_freq).expand(bsz, -1, -1, -1)
        if self.action_heads > 0:
            if self.action_theta_proj is not None:
                theta_act = self.action_theta_proj(x).float().view(bsz, 1, self.action_heads, self.head_dim // 2)
            else:
                theta_act = torch.zeros(
                    (bsz, 1, self.action_heads, self.head_dim // 2), device=x.device, dtype=torch.float32
                )
            theta = torch.cat([theta_act, theta_pos[:, :, self.action_heads :, :]], dim=2)
        else:
            theta = theta_pos

        k_rot = apply_so2_binding(k, theta).squeeze(1)  # [B, H, D]
        q_rot = apply_so2_binding(q, theta).squeeze(1)  # [B, H, D]
        out_h = ckda_b1_state_step(state, q_rot, k_rot, v, alpha, beta, use_triton=use_triton)
        out = out_h.reshape(bsz, 1, self.dim).to(x.dtype)
        return self.out_proj(self.norm(out))


class HybridAntikytheraLM(nn.Module):
    """3:1 Hybrid LM: 9L ChunkedAntikytheraCKDA + 3L RoPEAttention + pure SwiGLU (no Haar-FFN).

    Supports two clean global-layer placements to test before Modal int4 KV compression:
      - "interleaved": global attention at layers (l % 4 == 3), i.e., L = 3, 7, 11 for L=12.
      - "top_global":  9L recurrent followed by 3L global clustered at L = 9, 10, 11 (for shared 2KB-KV).
    """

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
        layout: Literal["interleaved", "top_global"] = "interleaved",
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_layers = n_layers
        self.layout = layout
        self.chunk_size = int(chunk_size)

        self.embed = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)

        n_global = max(1, n_layers // 4)
        if layout == "interleaved":
            global_set = {l for l in range(n_layers) if (l % 4 == 3)}
        elif layout == "top_global":
            global_set = set(range(n_layers - n_global, n_layers))
        else:
            raise ValueError(f"Unknown layout: {layout}")
        self.global_layer_indices = sorted(global_set)

        self.n1 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.n2 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.mixers = nn.ModuleList()
        self.ffns = nn.ModuleList()
        for l_idx in range(n_layers):
            if l_idx in global_set:
                self.mixers.append(RoPEAttention(dim, n_heads))
            else:
                self.mixers.append(
                    ChunkedAntikytheraCKDALayer(
                        dim, n_heads=n_heads, action_heads=action_heads, chunk_size=chunk_size
                    )
                )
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


__all__ = [
    "ChunkedAntikytheraCKDALayer",
    "HybridAntikytheraLM",
    "count_unique_params",
]
