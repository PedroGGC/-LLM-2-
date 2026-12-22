"""Onda 5 (Lab 4A) primitives: Matryoshka Bit-Plane QAT, GB-Basis, VIB-Bits, SinkLoop, DEQ/Ying-Buzu, RG-Flow, Trop-Branch, K-FFT.

All modules enforce FP32 norms, STE, and loss for numerical exactness on Tesla T4 (FP16 AMP).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm2.research.principia_lab2b import MorphoChebyFusedBank
from llm2.research.principia_primitives import RMSNormFP32, chebyshev_basis, hadamard_transform_last_dim


# ---------------------------------------------------------------------------
# T3: Matryoshka Signed Residual Bit-Plane QAT + Morpho-Cheby
# ---------------------------------------------------------------------------


def quantize_signed_residual_ste(w: torch.Tensor, n_planes: int, *, group_size: int = 64, use_hadamard: bool = True) -> torch.Tensor:
    """Differentiable STE forward for n_planes signed residual bit-planes (1, 2, or 4 bits)."""
    wf = w.float()
    orig_shape = wf.shape
    in_f = orig_shape[-1]
    pad = (group_size - (in_f % group_size)) % group_size
    if pad > 0:
        wf = F.pad(wf, (0, pad))
    if use_hadamard:
        # Apply orthogonal FWHT per group_size=64 block
        wf = hadamard_transform_last_dim(wf, block_size=group_size)
    g = wf.view(-1, wf.shape[-1] // group_size, group_size)
    res = g.clone()
    recon = torch.zeros_like(g)
    for _ in range(n_planes):
        alpha = res.abs().mean(dim=-1, keepdim=True).clamp_min(1e-6)
        s = torch.where(res >= 0, torch.ones_like(res), -torch.ones_like(res))
        step = alpha * s
        recon = recon + step
        res = res - step
    recon = recon.view_as(wf)
    if use_hadamard:
        recon = hadamard_transform_last_dim(recon, block_size=group_size)
    if pad > 0:
        recon = recon[..., :in_f]
    # Straight-through estimator
    q = w.float() + (recon - w.float()).detach()
    return q.to(w.dtype)


class MatryoshkaMorphoLinear(nn.Module):
    """Morpho-Cheby K=2 linear layer supporting runtime 1-bit / 2-bit / 4-bit QAT bit-planes."""

    def __init__(self, bank: MorphoChebyFusedBank, depth_z: float, *, group_size: int = 64) -> None:
        super().__init__()
        self.bank = bank
        self.group_size = group_size
        self.coeffs = nn.Parameter(torch.tensor(chebyshev_basis(depth_z, bank.order), dtype=torch.float32))
        self.out_scale = nn.Parameter(torch.ones(bank.out_features))
        self.active_planes: int = 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.bank.effective_weight(self.coeffs)
        wq = quantize_signed_residual_ste(w, self.active_planes, group_size=self.group_size, use_hadamard=True).to(x.dtype)
        return F.linear(x, wq) * self.out_scale.to(x.dtype)


# ---------------------------------------------------------------------------
# T11: GB-Basis (Learned Orthogonal Givens-Butterfly Rotation)
# ---------------------------------------------------------------------------


class GivensButterflyRotation(nn.Module):
    """Exact orthogonal butterfly rotation Q(theta) over blocks of size B=64 (log2(64)=6 stages)."""

    def __init__(self, block_size: int = 64) -> None:
        super().__init__()
        assert block_size > 0 and (block_size & (block_size - 1)) == 0
        self.block_size = block_size
        self.n_stages = int(math.log2(block_size))
        # Start near Hadamard angle (pi/4) so training improves strictly from Hadamard
        self.angles = nn.Parameter(torch.full((self.n_stages, block_size // 2), math.pi / 4.0, dtype=torch.float32))

    def forward(self, x: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
        orig_shape = x.shape
        xf = x.float().reshape(-1, self.block_size)
        stages = range(self.n_stages - 1, -1, -1) if inverse else range(self.n_stages)
        for s in stages:
            stride = 1 << s
            theta = -self.angles[s] if inverse else self.angles[s]
            c = torch.cos(theta)
            sn = torch.sin(theta)
            # Reshape into pairs separated by stride
            v = xf.view(-1, self.block_size // (2 * stride), 2, stride)
            a, b = v[:, :, 0, :], v[:, :, 1, :]
            c_b = c.view(1, self.block_size // (2 * stride), stride)
            s_b = sn.view(1, self.block_size // (2 * stride), stride)
            na = c_b * a - s_b * b
            nb = s_b * a + c_b * b
            xf = torch.stack([na, nb], dim=2).reshape(-1, self.block_size)
        return xf.reshape(orig_shape).to(x.dtype)


# ---------------------------------------------------------------------------
# T36: VIB-Bits (Variational Information Bottleneck in Residual Stream)
# ---------------------------------------------------------------------------


class VIBBottleneck(nn.Module):
    """Adds a KL-regularized Gaussian bottleneck to compress residual states for 2-bit robustness."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.logvar_proj = nn.Linear(dim, dim, bias=True)
        nn.init.constant_(self.logvar_proj.bias, -4.0)
        self.last_kl: torch.Tensor = torch.tensor(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.float()
        logvar = self.logvar_proj(x).float().clamp(-8.0, 2.0)
        self.last_kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).mean()
        if self.training:
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(mu)
            return z.to(x.dtype)
        return x


def quantize_activation_2bit_ste(x: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    """Symmetric 2-bit activation quantization probe (4 levels) for VIB-Bits evaluation."""
    xf = x.float()
    orig = xf.shape
    pad = (group_size - (orig[-1] % group_size)) % group_size
    if pad > 0:
        xf = F.pad(xf, (0, pad))
    g = xf.view(-1, xf.shape[-1] // group_size, group_size)
    scale = (g.abs().amax(dim=-1, keepdim=True) / 1.5).clamp_min(1e-6)
    q = (g / scale).round().clamp(-1.5, 1.5) * scale
    q = q.view_as(xf)
    if pad > 0:
        q = q[..., : orig[-1]]
    return q.to(x.dtype)


# ---------------------------------------------------------------------------
# T20 + T48b: Anderson(m=2) & Ying-Buzu (Secant) Fixed-Point Accelerators
# ---------------------------------------------------------------------------


def anderson_step_m2(x_prev: torch.Tensor, f_prev: torch.Tensor, x_curr: torch.Tensor, f_curr: torch.Tensor) -> torch.Tensor:
    """1-step Anderson Acceleration (m=2, damped) for residual fixed point x* = F(x*)."""
    g0 = (f_prev - x_prev).float()
    g1 = (f_curr - x_curr).float()
    dg = g1 - g0
    denom = (dg * dg).sum(dim=-1, keepdim=True).clamp_min(1e-6)
    alpha = ((g1 * dg).sum(dim=-1, keepdim=True) / denom).clamp(-0.5, 1.5)
    out = (1.0 - alpha) * f_curr.float() + alpha * f_prev.float()
    return out.to(x_curr.dtype)


def ying_buzu_secant_step(x0: torch.Tensor, f0: torch.Tensor, x1: torch.Tensor, f1: torch.Tensor) -> torch.Tensor:
    """Ancient Chinese Double False Position (Ying Buzu) per-channel secant acceleration."""
    e0 = (f0 - x0).float()
    e1 = (f1 - x1).float()
    denom = (e1 - e0)
    safe_denom = torch.where(denom.abs() < 1e-4, torch.ones_like(denom), denom)
    # Weight w = e1 / (e1 - e0), clamped for strict stability
    w = torch.where(denom.abs() < 1e-4, torch.zeros_like(denom), (e1 / safe_denom).clamp(-0.5, 1.2))
    out = f1.float() - w * (f1.float() - f0.float())
    return out.to(x1.dtype)


# ---------------------------------------------------------------------------
# T10: Trop-Branch (Max-Plus Tropical FFN Branch — Zero Multiplications)
# ---------------------------------------------------------------------------


class TropicalMaxPlusLinear(nn.Module):
    """Max-Plus semiring layer y_i = max_j(W_{ij} + x_j) using smooth LSE_beta -> hard max STE."""

    def __init__(self, in_features: int, out_features: int, beta: float = 8.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=-0.5, std=0.25)
        self.beta = float(beta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute in chunks along out_features if large; for moderate dims broadcast directly in FP32
        xf = x.float()  # [B, T, D_in]
        wf = self.weight.float()  # [D_out, D_in]
        # [B, T, D_out, D_in]
        s = xf.unsqueeze(-2) + wf.unsqueeze(0).unsqueeze(0)
        hard = s.amax(dim=-1)
        if self.training:
            soft = torch.logsumexp(self.beta * s, dim=-1) / self.beta
            out = soft + (hard - soft).detach()
        else:
            out = hard
        return out.to(x.dtype)


class HybridTropicalFFN(nn.Module):
    """25% Max-Plus Tropical branch + 75% SwiGLU branch."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        h_trop = max(16, hidden_dim // 8)
        h_swi = max(16, (hidden_dim * 3) // 4)
        self.trop_up = TropicalMaxPlusLinear(dim, h_trop, beta=6.0)
        self.trop_down = nn.Linear(h_trop, dim, bias=False)
        self.gate = nn.Linear(dim, h_swi, bias=False)
        self.up = nn.Linear(dim, h_swi, bias=False)
        self.down = nn.Linear(h_swi, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_swi = self.down(F.silu(self.gate(x)) * self.up(x))
        y_trop = self.trop_down(self.trop_up(x))
        return y_swi + 0.25 * y_trop


# ---------------------------------------------------------------------------
# T37: K-FFT-Linear (Kaleidoscope O(d log d) Structured Linear Layer)
# ---------------------------------------------------------------------------


class KaleidoscopeLinear(nn.Module):
    """O(d log d) Kaleidoscope butterfly linear layer (power-of-2 padded)."""

    def __init__(self, in_features: int, out_features: int, n_blocks: int = 2) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dim = 1 << (max(in_features, out_features) - 1).bit_length()
        self.n_stages = int(math.log2(self.dim))
        self.n_blocks = n_blocks
        # Each stage has 2x2 butterflies across dim//2 pairs: [blocks, stages, dim//2, 2, 2]
        w = torch.zeros(n_blocks, self.n_stages, self.dim // 2, 2, 2)
        nn.init.normal_(w, 0.0, 1.0 / math.sqrt(2.0))
        self.factors = nn.Parameter(w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape[:-1]
        h = x.reshape(-1, self.in_features)
        if self.in_features < self.dim:
            h = F.pad(h, (0, self.dim - self.in_features))
        f = self.factors.to(x.dtype)
        for blk in range(self.n_blocks):
            for s in range(self.n_stages):
                stride = 1 << s
                v = h.view(-1, self.dim // (2 * stride), 2, stride)
                a, b = v[:, :, 0, :], v[:, :, 1, :]
                mat = f[blk, s].view(1, self.dim // (2 * stride), stride, 2, 2)
                na = mat[..., 0, 0] * a + mat[..., 0, 1] * b
                nb = mat[..., 1, 0] * a + mat[..., 1, 1] * b
                h = torch.stack([na, nb], dim=2).reshape(-1, self.dim)
        return h[:, : self.out_features].reshape(*orig, self.out_features)
