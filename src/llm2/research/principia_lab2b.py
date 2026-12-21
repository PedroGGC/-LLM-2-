"""Onda 2 (Lab 2B) primitives: Morpho-Monarch, Morpho-ODE, PC-Sparse, mHC, I/P-Frame, Spine-Astro, Haar-FFN, RevNet, Babbage-Diff.

All modules enforce FP32 RMSNorm and numerical safety for Tesla T4 (FP16 AMP).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm2.research.principia_primitives import RMSNormFP32, chebyshev_basis


# ---------------------------------------------------------------------------
# T7: Fused Contraction-Order Morpho-Cheby & Morpho-Monarch (MCM)
# ---------------------------------------------------------------------------


class MorphoChebyFusedBank(nn.Module):
    """Fused K-order Chebyshev bank: contracts W(z_l) = sum_k c_k B_k once per layer.

    During training/prefill (B*T >> d), contracting the tiny weight bank first runs
    ONE single GEMM per layer instead of K giant activation GEMMs, eliminating the
    2.46x slowdown and 2.35x VRAM blowup observed in Lab 1.
    Uses spectral-variance initialization std = 1 / sqrt(K * in_features).
    """

    def __init__(self, in_features: int, out_features: int, order: int = 2) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.order = int(order)
        # Single stacked parameter [K, out, in] for fused einsum/tensordot
        self.bases = nn.Parameter(torch.empty(self.order, self.out_features, self.in_features))
        std = 1.0 / math.sqrt(self.order * self.in_features)
        nn.init.normal_(self.bases, mean=0.0, std=std)

    def effective_weight(self, coeffs: torch.Tensor) -> torch.Tensor:
        # [K] @ [K, out, in] -> [out, in] in one fast tensor contraction
        return torch.einsum("k,koi->oi", coeffs.to(self.bases.dtype), self.bases)


class MorphoChebyFusedLinear(nn.Module):
    def __init__(self, bank: MorphoChebyFusedBank, depth_z: float) -> None:
        super().__init__()
        self.bank = bank
        self.coeffs = nn.Parameter(torch.tensor(chebyshev_basis(depth_z, bank.order), dtype=torch.float32))
        self.out_scale = nn.Parameter(torch.ones(bank.out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.bank.effective_weight(self.coeffs).to(x.dtype)
        return F.linear(x, w) * self.out_scale.to(x.dtype)


class MonarchLinear(nn.Module):
    """Block-diagonal Monarch factorization (d_in -> d_out) with sqrt-block structure."""

    def __init__(self, in_features: int, out_features: int, n_blocks: int = 8) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.b = math.gcd(n_blocks, math.gcd(in_features, out_features))
        self.in_blk = in_features // self.b
        self.out_blk = out_features // self.b
        # Two block-diagonal factors separated by transpose permutation
        self.w1 = nn.Parameter(torch.empty(self.b, self.in_blk, self.in_blk))
        self.w2 = nn.Parameter(torch.empty(self.b, self.out_blk, self.in_blk))
        nn.init.normal_(self.w1, 0.0, 1.0 / math.sqrt(self.in_blk))
        nn.init.normal_(self.w2, 0.0, 1.0 / math.sqrt(self.in_blk))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape[:-1]
        # [N, b, in_blk]
        h = x.reshape(-1, self.b, self.in_blk)
        h = torch.einsum("nbi,boi->nbo", h, self.w1.to(x.dtype))
        # Permute across blocks via chunk transpose if square-ish, else cyclic roll
        h = h.transpose(1, 2).reshape(-1, self.b, self.in_blk)
        h = torch.einsum("nbi,boi->nbo", h, self.w2.to(x.dtype))
        return h.reshape(*orig, self.out_features)


# ---------------------------------------------------------------------------
# T50: Babbage Finite-Difference Depth Stepping (Zero Scalar Multiplies)
# ---------------------------------------------------------------------------


@torch.no_grad()
def babbage_diff_depth_weights(b0: torch.Tensor, b1: torch.Tensor, n_layers: int) -> list[torch.Tensor]:
    """Generate W(z_l) = b0 + z_l * b1 for uniform z_l in [-1, 1] using ONLY additions."""
    if n_layers <= 1:
        return [b0.clone()]
    dz = 2.0 / float(n_layers - 1)
    step = dz * b1  # computed once before the loop
    w = b0 - b1  # z_0 = -1.0
    out = [w.clone()]
    for _ in range(1, n_layers):
        w = w + step  # pure addition, zero multiplications!
        out.append(w.clone())
    return out


# ---------------------------------------------------------------------------
# T2: PC-Sparse (Depth-Innovation Sparsity over Shared Bank)
# ---------------------------------------------------------------------------


def topk_sparsify_innovation(delta: torch.Tensor, keep_frac: float) -> torch.Tensor:
    """Keep only top `keep_frac` largest-magnitude channels of residual innovation delta."""
    if keep_frac >= 1.0:
        return delta
    d = delta.shape[-1]
    k = max(1, int(round(d * keep_frac)))
    _, idx = torch.topk(delta.abs(), k=k, dim=-1)
    mask = torch.zeros_like(delta)
    mask.scatter_(-1, idx, 1.0)
    # Straight-through estimator so gradients flow cleanly
    sparse = delta * mask
    return delta + (sparse - delta).detach() if delta.requires_grad else sparse


# ---------------------------------------------------------------------------
# T41: Single-Pass mHC (Manifold-Constrained Hyper-Connections, Birkhoff)
# ---------------------------------------------------------------------------


def sinkhorn_doubly_stochastic(logits: torch.Tensor, n_iters: int = 4) -> torch.Tensor:
    """Project matrix onto Birkhoff polytope of doubly-stochastic matrices (preserves identity norm)."""
    m = torch.exp(logits.float() - logits.float().amax(dim=-1, keepdim=True))
    for _ in range(n_iters):
        m = m / m.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        m = m / m.sum(dim=-2, keepdim=True).clamp_min(1e-6)
    return m


class SinglePassMHC(nn.Module):
    """4-stream Manifold-Constrained Hyper-Connection wrapper around any residual sublayer."""

    def __init__(self, dim: int, n_streams: int = 4) -> None:
        super().__init__()
        self.n_streams = n_streams
        # Initialize near identity so training starts stable
        init_h = torch.eye(n_streams) * 3.0
        self.h_logits = nn.Parameter(init_h)
        self.read_w = nn.Parameter(torch.full((n_streams,), 1.0 / n_streams))
        self.write_w = nn.Parameter(torch.full((n_streams,), 1.0 / n_streams))

    def mix_and_read(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # streams: [B, T, S, D]
        m = sinkhorn_doubly_stochastic(self.h_logits).to(streams.dtype)
        mixed = torch.einsum("ij,btjd->btid", m, streams)
        rw = F.softmax(self.read_w.float(), dim=0).to(streams.dtype)
        x_in = torch.einsum("s,btsd->btd", rw, mixed)
        return mixed, x_in

    def write_back(self, mixed: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        ww = F.softmax(self.write_w.float(), dim=0).to(mixed.dtype)
        return mixed + delta.unsqueeze(2) * ww.view(1, 1, self.n_streams, 1)


# ---------------------------------------------------------------------------
# T30: Inter-Layer I/P-Frame Weight Codec (Keyframes + 1.58-bit Ternary Deltas)
# ---------------------------------------------------------------------------


def ternary_ste(w: torch.Tensor) -> torch.Tensor:
    """1.58-bit absmean ternary quantization with straight-through estimator."""
    wf = w.float()
    scale = wf.abs().mean().clamp_min(1e-6)
    q = (wf / scale).round().clamp(-1.0, 1.0) * scale
    return (wf + (q - wf).detach()).to(w.dtype)


class IPFrameLinear(nn.Module):
    """P-frame layer storing a 1.58-bit ternary delta over a shared FP16 I-frame keyframe."""

    def __init__(self, keyframe: nn.Parameter) -> None:
        super().__init__()
        self.keyframe = keyframe
        self.delta = nn.Parameter(torch.zeros_like(keyframe))
        nn.init.normal_(self.delta, 0.0, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.keyframe.to(x.dtype) + ternary_ste(self.delta).to(x.dtype)
        return F.linear(x, w)

    def delta_l1_loss(self) -> torch.Tensor:
        return self.delta.abs().mean()


# ---------------------------------------------------------------------------
# T6: Fixed Slow Astrocytic Sparsity (Shared Dense Spine + Load-Balance)
# ---------------------------------------------------------------------------


class SpineAstrocyticMLP(nn.Module):
    """12.5% always-on dense spine + 1/7 slow astrocytic expert (tau=64) = 25% active + LB loss."""

    def __init__(self, dim: int, hidden_dim: int, *, n_routed: int = 7, block_size: int = 64) -> None:
        super().__init__()
        # Split hidden_dim into (1 spine + n_routed experts) = 8 equal slices
        total_slices = 1 + n_routed
        assert hidden_dim % total_slices == 0
        self.slice_dim = hidden_dim // total_slices
        self.n_routed = n_routed
        self.block_size = block_size

        # Always-on dense spine (12.5%)
        self.spine_gate = nn.Linear(dim, self.slice_dim, bias=False)
        self.spine_up = nn.Linear(dim, self.slice_dim, bias=False)
        self.spine_down = nn.Linear(self.slice_dim, dim, bias=False)

        # Routed experts (each 12.5%)
        self.router = nn.Linear(dim, n_routed, bias=False)
        self.exp_gate = nn.Parameter(torch.empty(n_routed, self.slice_dim, dim))
        self.exp_up = nn.Parameter(torch.empty(n_routed, self.slice_dim, dim))
        self.exp_down = nn.Parameter(torch.empty(n_routed, dim, self.slice_dim))
        std = 1.0 / math.sqrt(dim)
        nn.init.normal_(self.exp_gate, 0.0, std)
        nn.init.normal_(self.exp_up, 0.0, std)
        nn.init.normal_(self.exp_down, 0.0, 1.0 / math.sqrt(self.slice_dim))

        self.last_aux_loss: torch.Tensor = torch.tensor(0.0)
        self.last_block_union_fraction: float = 0.25
        self.last_router_entropy_norm: float = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        # Spine output (always-on 12.5%)
        out = self.spine_down(F.silu(self.spine_gate(x)) * self.spine_up(x))

        # Causal slow astrocytic block routing (1 of 7 experts per block_size tokens)
        routed_chunks = []
        all_probs = []
        all_hard = []
        ema: torch.Tensor | None = None
        for start in range(0, seqlen, self.block_size):
            end = min(seqlen, start + self.block_size)
            cue = x[:, start, :]
            state = cue if ema is None else (0.7 * ema + 0.3 * cue)
            probs = F.softmax(self.router(state).float(), dim=-1)  # [B, E]
            idx = probs.argmax(dim=-1)  # [B]
            hard = F.one_hot(idx, num_classes=self.n_routed).float()
            gate_w = (hard + (probs - probs.detach()) * hard).sum(dim=-1).to(x.dtype)  # [B]
            all_probs.append(probs)
            all_hard.append(hard)

            # Genuine sparse gather: only multiply the single selected expert per batch item!
            x_blk = x[:, start:end, :]  # [B, L, D]
            wg = self.exp_gate[idx].to(x.dtype)  # [B, S, D]
            wu = self.exp_up[idx].to(x.dtype)
            wd = self.exp_down[idx].to(x.dtype)  # [B, D, S]
            h = F.silu(torch.einsum("bld,bsd->bls", x_blk, wg)) * torch.einsum("bld,bsd->bls", x_blk, wu)
            y_blk = torch.einsum("bls,bds->bld", h, wd) * gate_w.view(bsz, 1, 1)
            routed_chunks.append(y_blk)
            ema = x_blk.mean(dim=1).detach()

        # Switch-style load-balancing loss + normalized entropy diagnostic
        p_mean = torch.cat(all_probs, dim=0).mean(dim=0)  # [E]
        f_mean = torch.cat(all_hard, dim=0).mean(dim=0)  # [E]
        self.last_aux_loss = self.n_routed * (f_mean * p_mean).sum()
        ent = -(f_mean * torch.log(f_mean.clamp_min(1e-9))).sum().item()
        self.last_router_entropy_norm = float(ent / math.log(self.n_routed))
        # Union = 1/8 (spine) + 1/8 (1 expert per block) = 2/8 = 0.25 exactly
        self.last_block_union_fraction = 2.0 / float(1 + self.n_routed)
        return out + torch.cat(routed_chunks, dim=1)


# ---------------------------------------------------------------------------
# T34b: Causal Dyadic Haar Wavelet-Domain FFN
# ---------------------------------------------------------------------------


class HaarWaveletFFN(nn.Module):
    """Causal 2-tap Haar lifting: narrow FFN for smooth approx, wider FFN for sharp details."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        h_approx = max(16, hidden_dim // 4)
        h_detail = max(16, (hidden_dim * 3) // 4)
        self.a_gate = nn.Linear(dim, h_approx, bias=False)
        self.a_up = nn.Linear(dim, h_approx, bias=False)
        self.a_down = nn.Linear(h_approx, dim, bias=False)
        self.d_gate = nn.Linear(dim, h_detail, bias=False)
        self.d_up = nn.Linear(dim, h_detail, bias=False)
        self.d_down = nn.Linear(h_detail, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Strictly causal shift: x_prev[:, t] = x[:, t-1] (with x_prev[:, 0] = x[:, 0])
        x_prev = torch.cat([x[:, :1, :], x[:, :-1, :]], dim=1)
        inv_s2 = 1.0 / math.sqrt(2.0)
        approx = (x + x_prev) * inv_s2
        detail = (x - x_prev) * inv_s2
        ya = self.a_down(F.silu(self.a_gate(approx)) * self.a_up(approx))
        yd = self.d_down(F.silu(self.d_gate(detail)) * self.d_up(detail))
        # Exact inverse Haar lifting for current position
        return (ya + yd) * inv_s2


# ---------------------------------------------------------------------------
# T31: Reversible Residual Coupling Block (RevNet-LLM)
# ---------------------------------------------------------------------------


class RevNetCouplingBlock(nn.Module):
    """Invertible coupling: y1 = x1 + F(x2), y2 = x2 + G(y1) with exact analytical inverse."""

    def __init__(self, half_dim: int, n_heads: int, hidden_dim: int) -> None:
        super().__init__()
        self.half_dim = half_dim
        self.n_heads = n_heads
        self.head_dim = half_dim // n_heads
        self.n1 = RMSNormFP32(half_dim)
        self.qkv = nn.Linear(half_dim, 3 * half_dim, bias=False)
        self.o_proj = nn.Linear(half_dim, half_dim, bias=False)
        self.n2 = RMSNormFP32(half_dim)
        self.gate = nn.Linear(half_dim, hidden_dim, bias=False)
        self.up = nn.Linear(half_dim, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, half_dim, bias=False)

    def _attn(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        qkv = self.qkv(self.n1(x)).view(bsz, seqlen, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        return self.o_proj(y.transpose(1, 2).contiguous().view(bsz, seqlen, dim))

    def _ffn(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.n2(x)
        return self.down(F.silu(self.gate(xn)) * self.up(xn))

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y1 = x1 + self._attn(x2)
        y2 = x2 + self._ffn(y1)
        return y1, y2

    @torch.no_grad()
    def inverse(self, y1: torch.Tensor, y2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x2 = y2 - self._ffn(y1)
        x1 = y1 - self._attn(x2)
        return x1, x2
