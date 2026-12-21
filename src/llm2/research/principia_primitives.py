"""Compact PyTorch primitives for Principia Lumina empirical GPU falsification.

Implements five experimental building blocks for controlled A/B tests:
  1. SignedResidualBitPlaneLinear (Pillar 3 / BP-SSD & H-Aut 1 / EA-BP):
     Progressive signed residual 1-bit planes W ~= sum_{b=0}^{B-1} alpha_b * S_b,
     with optional block-Hadamard (QuaRot-style) weight rotation.
  2. MorphoChebyBank + MorphoChebyLinear (Pillar 1):
     Depth-continuous Chebyshev weight field W(z_l) = sum_k T_k(z_l) B_k
     computed without materializing W(z_l) (y = sum_k T_k(z_l) (B_k x)).
  3. DASCAMLP (Pillar 2):
     Degree-4 dendritic multiplicative branch MLP with RMSNorm stabilization.
  4. SlowAstrocyticMLP (Pillar 2):
     Block-level slow-timescale (tau >= 64) sparse FFN preserving weight-union
     savings across prefill and batching, paired with per-token baseline mode.
  5. SymplecticCKDALayer (Pillar 5):
     Real-valued DeltaNet / CKDA recurrence with optional SO(2)^{d/2} orthogonal
     key binding and Symplectic Action-Angle conserved channels (alpha == 1.0).
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Pillar 3 (BP-SSD) & H-Aut 1 (EA-BP): Signed Residual Bit-Planes
# ---------------------------------------------------------------------------


def hadamard_transform_last_dim(x: torch.Tensor, block_size: int = 64) -> torch.Tensor:
    """Fast orthogonal Walsh-Hadamard transform along last dim in power-of-2 blocks."""
    orig_shape = x.shape
    d = orig_shape[-1]
    bs = block_size
    while bs > 1 and (d % bs != 0):
        bs //= 2
    if bs <= 1:
        return x
    h = x.reshape(-1, d // bs, bs)
    step = 1
    while step < bs:
        h = h.view(-1, d // bs, bs // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.cat([a + b, a - b], dim=-1)
        step *= 2
    h = h.reshape(orig_shape) * (1.0 / math.sqrt(bs))
    return h


class SignedResidualBitPlaneLinear(nn.Module):
    """Progressive signed-residual 1-bit planes: W ~= sum_{b=0}^{B-1} alpha_b * S_b.

    Each plane b stores S_b in {-1, +1} packed 8 bits per uint8 plus per-group FP16
    scale alpha_b = mean(|R_b|). Reading k planes gives an unbiased progressive
    approximation without extra VRAM for a separate draft model.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        n_planes: int = 4,
        group_size: int = 64,
        use_hadamard: bool = False,
        hadamard_block: int = 64,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if in_features % 8 != 0:
            raise ValueError("in_features must be divisible by 8")
        if not (1 <= n_planes <= 6):
            raise ValueError("n_planes must be in [1, 6]")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.n_planes = int(n_planes)
        self.group_size = math.gcd(self.in_features, max(8, int(group_size)))
        self.n_groups = self.in_features // self.group_size
        self.use_hadamard = bool(use_hadamard)
        self.hadamard_block = int(hadamard_block)
        self.active_planes = self.n_planes

        self.register_buffer(
            "planes",
            torch.zeros((self.n_planes, self.out_features, self.in_features // 8), dtype=torch.uint8),
        )
        self.register_buffer(
            "scales",
            torch.zeros((self.n_planes, self.out_features, self.n_groups), dtype=torch.float16),
        )
        self.bias = nn.Parameter(torch.zeros(self.out_features)) if bias else None

    @torch.no_grad()
    def pack_from_float_weight(self, weight: torch.Tensor, bias: torch.Tensor | None = None) -> None:
        w = weight.detach().float()
        if self.use_hadamard:
            w = hadamard_transform_last_dim(w, self.hadamard_block)
        res = w.view(self.out_features, self.n_groups, self.group_size).clone()
        shifts = torch.arange(8, device=w.device, dtype=torch.uint8)
        for p in range(self.n_planes):
            alpha = res.abs().mean(dim=-1).clamp_min(1e-7)  # [out, n_groups]
            signs = torch.where(res >= 0, 1.0, -1.0)
            res = res - signs * alpha.unsqueeze(-1)
            bits01 = (signs > 0).to(torch.uint8).view(self.out_features, self.in_features // 8, 8)
            packed = (bits01 << shifts).sum(dim=-1).to(torch.uint8)
            self.planes[p].copy_(packed)
            self.scales[p].copy_(alpha.to(torch.float16))
        if bias is not None and self.bias is not None:
            self.bias.copy_(bias.detach())

    def dequantize_planes(self, k: int | None = None, dtype: torch.dtype = torch.float16) -> torch.Tensor:
        n = self.active_planes if k is None else int(k)
        if not (1 <= n <= self.n_planes):
            raise ValueError(f"k={n} out of [1, {self.n_planes}]")
        shifts = torch.arange(8, device=self.planes.device, dtype=torch.uint8)
        acc = torch.zeros((self.out_features, self.n_groups, self.group_size), device=self.planes.device, dtype=torch.float32)
        for p in range(n):
            bits = ((self.planes[p].unsqueeze(-1) >> shifts) & 1).float()
            signs = (bits * 2.0 - 1.0).view(self.out_features, self.n_groups, self.group_size)
            acc = acc + signs * self.scales[p].float().unsqueeze(-1)
        return acc.view(self.out_features, self.in_features).to(dtype)

    def forward(self, x: torch.Tensor, *, planes: int | None = None) -> torch.Tensor:
        x_in = hadamard_transform_last_dim(x, self.hadamard_block) if self.use_hadamard else x
        w = self.dequantize_planes(k=planes, dtype=x_in.dtype)
        b = None if self.bias is None else self.bias.to(x_in.dtype)
        return F.linear(x_in, w, b)


# ---------------------------------------------------------------------------
# 2. Pillar 1: Morpho-Cheby (Depth-Continuous Chebyshev Weight Fields)
# ---------------------------------------------------------------------------


def chebyshev_basis(z: float, order: int) -> list[float]:
    """Evaluate T_0(z), ..., T_{order-1}(z) for z in [-1, 1]."""
    if order <= 0:
        return []
    vals = [1.0]
    if order > 1:
        vals.append(float(z))
    for _ in range(2, order):
        vals.append(2.0 * float(z) * vals[-1] - vals[-2])
    return vals


class MorphoChebyBank(nn.Module):
    """Shared K-order Chebyshev weight basis across layers (zero weight materialization)."""

    def __init__(self, in_features: int, out_features: int, order: int = 2) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.order = int(order)
        self.bases = nn.ParameterList(
            [nn.Parameter(torch.empty(out_features, in_features)) for _ in range(self.order)]
        )
        std = 1.0 / math.sqrt(in_features)
        for k, p in enumerate(self.bases):
            # Decay higher Chebyshev orders so initialization matches standard variance
            nn.init.normal_(p, mean=0.0, std=std / (1.0 + 0.5 * k))

    def project(self, x: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
        # Compute y = sum_k c_k * (B_k x) directly without materializing W(z_l)
        out = coeffs[0] * F.linear(x, self.bases[0])
        for k in range(1, self.order):
            out = out + coeffs[k] * F.linear(x, self.bases[k])
        return out


class MorphoChebyLinear(nn.Module):
    """Layer-specific view into a shared MorphoChebyBank at depth coordinate z_l."""

    def __init__(self, bank: MorphoChebyBank, depth_z: float) -> None:
        super().__init__()
        self.bank = bank
        init_c = torch.tensor(chebyshev_basis(depth_z, bank.order), dtype=torch.float32)
        self.coeffs = nn.Parameter(init_c)
        self.out_scale = nn.Parameter(torch.ones(bank.out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.bank.project(x, self.coeffs.to(x.dtype))
        return y * self.out_scale.to(x.dtype)


# ---------------------------------------------------------------------------
# 3. Pillar 2a: DASCA (Degree-4 Dendritic MLP with RMSNorm)
# ---------------------------------------------------------------------------


class RMSNormFP32(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(x.dtype) * self.weight.to(x.dtype)


class DASCAMLP(nn.Module):
    """Degree-4 dendritic tree: SiLU(W1 x) * SiLU(W2 x) -> RMSNorm -> W_out."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.b1 = nn.Linear(dim, hidden_dim, bias=False)
        self.b2 = nn.Linear(dim, hidden_dim, bias=False)
        self.norm = RMSNormFP32(hidden_dim)
        self.down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.b1(x)) * F.silu(self.b2(x))
        return self.down(self.norm(h))


# ---------------------------------------------------------------------------
# 4. Pillar 2b: Slow Astrocytic Sparsity (Block-Level tau >= 64)
# ---------------------------------------------------------------------------


class SlowAstrocyticMLP(nn.Module):
    """Sparse-branch MLP comparing slow block-level astrocytic routing vs per-token routing.

    Splits hidden_dim into `n_experts` contiguous branches and activates `top_k` of them.
    In `mode='astrocytic'`, routing decisions are held constant across blocks of `block_size`
    tokens (simulating slow astrocytic modulation tau >= 64), keeping DRAM weight-union bounded.
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        *,
        n_experts: int = 8,
        top_k: int = 2,
        block_size: int = 64,
        mode: Literal["astrocytic", "per_token"] = "astrocytic",
    ) -> None:
        super().__init__()
        if hidden_dim % n_experts != 0:
            raise ValueError("hidden_dim must be divisible by n_experts")
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim)
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)
        self.block_size = int(block_size)
        self.mode = mode
        self.expert_dim = hidden_dim // n_experts

        self.router = nn.Linear(dim, n_experts, bias=False)
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.last_block_union_fraction: float = 1.0

    def _compute_masks(self, x: torch.Tensor) -> tuple[torch.Tensor, float]:
        bsz, seqlen, _ = x.shape
        if self.mode == "per_token":
            logits = self.router(x)  # [B, T, E]
            probs = F.softmax(logits.float(), dim=-1)
            _, idx = torch.topk(probs, k=self.top_k, dim=-1)
            hard = torch.zeros_like(probs).scatter_(-1, idx, 1.0)
            # Straight-through estimator so router learns cleanly
            weights = hard + (probs - probs.detach()) * hard
            # Measure actual weight union over chunks of block_size tokens
            unions = []
            for start in range(0, seqlen, self.block_size):
                chunk = hard[:, start : start + self.block_size, :]
                active_any = (chunk.sum(dim=1) > 0).float().mean().item()
                unions.append(active_any)
            union_frac = sum(unions) / max(1, len(unions))
            return weights.to(x.dtype), union_frac

        # Astrocytic slow-timescale routing: causal block mean with EMA carry
        out_weights = []
        unions = []
        ema: torch.Tensor | None = None
        for start in range(0, seqlen, self.block_size):
            end = min(seqlen, start + self.block_size)
            # Causal: use first token of block + EMA of previous blocks (no future leakage!)
            block_cue = x[:, start, :]
            state = block_cue if ema is None else (0.7 * ema + 0.3 * block_cue)
            logits = self.router(state)  # [B, E]
            probs = F.softmax(logits.float(), dim=-1)
            _, idx = torch.topk(probs, k=self.top_k, dim=-1)
            hard = torch.zeros_like(probs).scatter_(-1, idx, 1.0)
            w_blk = hard + (probs - probs.detach()) * hard  # [B, E]
            out_weights.append(w_blk.unsqueeze(1).expand(bsz, end - start, self.n_experts))
            unions.append(hard.mean().item())
            ema = x[:, start:end, :].mean(dim=1).detach()
        weights = torch.cat(out_weights, dim=1)
        union_frac = sum(unions) / max(1, len(unions))
        return weights.to(x.dtype), union_frac

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_exp, union_frac = self._compute_masks(x)
        self.last_block_union_fraction = float(union_frac)
        h = F.silu(self.gate_proj(x)) * self.up_proj(x)  # [B, T, H]
        h = h.view(x.shape[0], x.shape[1], self.n_experts, self.expert_dim)
        h = (h * w_exp.unsqueeze(-1)).reshape(x.shape[0], x.shape[1], self.hidden_dim)
        return self.down_proj(h)


# ---------------------------------------------------------------------------
# 5. Pillar 5: Real CKDA + SO(2)^{d/2} Key Binding + Symplectic Action-Angle
# ---------------------------------------------------------------------------


def apply_so2_binding(k: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Apply pairwise 2x2 orthogonal SO(2) rotation to key vectors [B, T, H, D]."""
    d = k.shape[-1]
    assert d % 2 == 0, "head_dim must be even for SO(2) binding"
    k_even = k[..., 0::2]
    k_odd = k[..., 1::2]
    c = torch.cos(theta)
    s = torch.sin(theta)
    out = torch.empty_like(k)
    out[..., 0::2] = c * k_even - s * k_odd
    out[..., 1::2] = s * k_even + c * k_odd
    return out


class SymplecticCKDALayer(nn.Module):
    """Real Delta-rule recurrent memory with optional SO(2) binding & Action-Angle channels.

    When `action_ratio > 0`, the first `n_action` heads/channels have decay strictly
    pinned to alpha == 1.0 (symplectic conserved Action variables) and only write via
    a surprise-gated beta_t; remaining heads use fast learned decay (Angle variables).
    """

    def __init__(
        self,
        dim: int,
        n_heads: int = 8,
        *,
        use_so2_binding: bool = False,
        action_heads: int = 0,
    ) -> None:
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = dim // n_heads
        self.use_so2_binding = bool(use_so2_binding)
        self.action_heads = int(action_heads)

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.beta_proj = nn.Linear(dim, n_heads, bias=True)
        self.alpha_proj = nn.Linear(dim, n_heads, bias=True)
        if self.use_so2_binding:
            self.theta_proj = nn.Linear(dim, n_heads * (self.head_dim // 2), bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.norm = RMSNormFP32(dim)
        nn.init.constant_(self.alpha_proj.bias, 2.0)  # start near slow retention
        nn.init.constant_(self.beta_proj.bias, -1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = F.normalize(self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).float(), dim=-1)
        k = F.normalize(self.k_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).float(), dim=-1)
        v = self.v_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).float()
        beta = torch.sigmoid(self.beta_proj(x).float())  # [B, T, H]
        alpha = torch.sigmoid(self.alpha_proj(x).float())  # [B, T, H]

        if self.action_heads > 0:
            # Pin Action heads to exact alpha == 1.0 (zero forgetting)
            ones = torch.ones_like(alpha[:, :, : self.action_heads])
            alpha = torch.cat([ones, alpha[:, :, self.action_heads :]], dim=-1)

        if self.use_so2_binding:
            theta = self.theta_proj(x).float().view(bsz, seqlen, self.n_heads, self.head_dim // 2)
            k = apply_so2_binding(k, theta)
            q = apply_so2_binding(q, theta)

        # Real delta-rule recurrence in FP32 for numerical exactness
        state = torch.zeros((bsz, self.n_heads, self.head_dim, self.head_dim), device=x.device, dtype=torch.float32)
        outs = []
        for t in range(seqlen):
            kt = k[:, t]  # [B, H, D]
            vt = v[:, t]
            qt = q[:, t]
            at = alpha[:, t].unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
            bt = beta[:, t].unsqueeze(-1)  # [B, H, 1]

            pred = torch.einsum("bhij,bhj->bhi", state, kt)
            delta = bt * (vt - pred)
            state = at * state + torch.einsum("bhi,bhj->bhij", delta, kt)
            yt = torch.einsum("bhij,bhj->bhi", state, qt)
            outs.append(yt)

        out = torch.stack(outs, dim=1).reshape(bsz, seqlen, self.dim).to(x.dtype)
        return self.out_proj(self.norm(out))
