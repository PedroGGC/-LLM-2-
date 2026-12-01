"""Lumina 2 Onda 1 — 4 Isolated Architectural Probes (Strict Step-0 Identity & Causality).

Each probe can be enabled independently over `ornith-ai/Ornith-1.5-9B` (or `Qwen/Qwen3.5-9B`):
  - Exp A: `ScalarCKDASignGauge` — exact algebraic sign gauge P_t = prod_{u<=t} s_u in {-1, +1}
    enabling negative eigenvalues on upstream FLA Gated DeltaNet with zero custom Triton kernels.
  - Exp B: `Qwen35MLACompressor` — adapted MLAfication on the 8 global attention layers that keeps
    the 64-dim 3D mRoPE slice (`k_R`) 100% intact and `attn_output_gate` untouched, compressing only
    `K_nope (192) + V (256)` via calibrated SVD (SVDLLM / KNorm whitening).
  - Exp C: `TEALSparsityGate` — training-free magnitude activation sparsity (arXiv:2408.14690)
    calibrated per layer on FFN `down_proj` inputs.
  - Exp D: `BlockAttnRes` (N=8 depth attention, arXiv:2603.15031) and `CanonConv1D` (causal k=4
    residual conv), both strictly zero-initialized for exact Step-0 identity.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


# ---------------------------------------------------------------------------
# Exp A — Scalar-CKDA Sign Gauge (zero custom Triton kernel, upstream FLA)
# ---------------------------------------------------------------------------

def apply_sign_gauge_to_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    signs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply causal cumulative sign gauge P_t = prod_{u<=t} sign(s_u) to (q, k).

    Shapes:
      q, k:  (B, T, H, D)
      signs: (B, T, H) in {-1, +1} (or continuous with STE)
    Returns (q_gauged, k_gauged, last_gauge_sign) where last_gauge_sign is (B, 1, H, 1).
    """
    if q.ndim != 4 or k.ndim != 4 or signs.ndim != 3:
        raise ValueError(f"Expected q,k (B,T,H,D) and signs (B,T,H), got {q.shape}, {k.shape}, {signs.shape}")
    # Strictly causal cumulative product along sequence dimension T=1
    hard_s = torch.where(signs >= 0.0, torch.ones_like(signs), -torch.ones_like(signs))
    # Straight-through estimator preserves gradient flow through continuous sign logits
    ste_s = hard_s + (signs - signs.detach())
    p_t = torch.cumprod(ste_s.float(), dim=1).to(dtype=q.dtype).unsqueeze(-1)  # (B, T, H, 1)
    return q * p_t, k * p_t, p_t[:, -1:, :, :]


class ScalarCKDASignGauge(nn.Module):
    """Per-head learned sign predictor initialized to +1 (exact identity at Step 0)."""

    def __init__(self, d_model: int, num_heads: int, *, init_bias: float = 4.0):
        super().__init__()
        self.proj = nn.Linear(int(d_model), int(num_heads), bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, float(init_bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return soft signs in (-1, +1) with shape (B, T, H)."""
        return torch.tanh(self.proj(x.float()))


# ---------------------------------------------------------------------------
# Exp B — Adapted Qwen3.5 MLAfication (k_R=64 mRoPE intact + gate-safe)
# ---------------------------------------------------------------------------

@dataclass
class Qwen35MLASpec:
    num_kv_heads: int = 4
    head_dim: int = 256
    rotary_dim: int = 64  # partial_rotary_factor=0.25 -> 64 dims 3D mRoPE kept 100% intact
    c_kv: int = 512

    @property
    def nope_dim(self) -> int:
        return self.head_dim - self.rotary_dim

    @property
    def kv_compression_ratio(self) -> float:
        orig = 2 * self.num_kv_heads * self.head_dim
        comp = self.num_kv_heads * self.rotary_dim + self.c_kv
        return round(comp / orig, 4)


class Qwen35MLACompressor(nn.Module):
    """Compresses K_nope + V of a Qwen3.5 global attention layer into a shared latent c_KV.

    Crucial invariants:
      1. The 64-dim `k_R` (3D mRoPE visual/text positional slice) is NEVER compressed or rotated.
      2. `q_proj` (which packs both query and `attn_output_gate`) is NEVER altered.
      3. Calibrated SVD whitening (SVDLLM-style) minimizes output error E[||W X - U V X||_F^2].
    """

    def __init__(self, d_model: int, spec: Qwen35MLASpec):
        super().__init__()
        self.d_model = int(d_model)
        self.spec = spec
        self.k_rope_out = spec.num_kv_heads * spec.rotary_dim
        self.k_nope_out = spec.num_kv_heads * spec.nope_dim
        self.v_out = spec.num_kv_heads * spec.head_dim

        self.w_k_rope = nn.Linear(self.d_model, self.k_rope_out, bias=False)
        self.w_dkv = nn.Linear(self.d_model, spec.c_kv, bias=False)
        self.w_uk_nope = nn.Linear(spec.c_kv, self.k_nope_out, bias=False)
        self.w_uv = nn.Linear(spec.c_kv, self.v_out, bias=False)

    @classmethod
    @torch.no_grad()
    def from_kv_linears(
        cls,
        k_proj: nn.Linear,
        v_proj: nn.Linear,
        *,
        spec: Qwen35MLASpec,
        calib_cov: torch.Tensor | None = None,
        ridge: float = 1e-4,
    ) -> Qwen35MLACompressor:
        """Build calibrated low-rank MLA compressor from existing (k_proj, v_proj)."""
        d_in = k_proj.in_features
        h_kv = spec.num_kv_heads
        hd = spec.head_dim
        r_dim = spec.rotary_dim
        n_dim = spec.nope_dim
        if k_proj.out_features != h_kv * hd or v_proj.out_features != h_kv * hd:
            raise ValueError(
                f"Expected k/v out_features={h_kv * hd}, got {k_proj.out_features} and {v_proj.out_features}"
            )

        mod = cls(d_in, spec).to(device=k_proj.weight.device, dtype=k_proj.weight.dtype)
        w_k = k_proj.weight.detach().float().view(h_kv, hd, d_in)
        w_k_rope = w_k[:, :r_dim, :].reshape(h_kv * r_dim, d_in)
        w_k_nope = w_k[:, r_dim:, :].reshape(h_kv * n_dim, d_in)
        w_v = v_proj.weight.detach().float()  # (h_kv * hd, d_in)

        mod.w_k_rope.weight.copy_(w_k_rope.to(dtype=k_proj.weight.dtype))

        # Joint compression of [W_K_nope ; W_V] -> (k_nope_out + v_out, d_in)
        w_joint = torch.cat([w_k_nope, w_v], dim=0)
        rank = min(spec.c_kv, w_joint.shape[0], w_joint.shape[1])

        if calib_cov is not None:
            # SVDLLM / KNorm activation-aware whitening: L L^T = C + ridge * I
            cov = calib_cov.detach().float().to(w_joint.device)
            eye = torch.eye(d_in, device=cov.device, dtype=torch.float32)
            scale = max(float(cov.diagonal().mean().item()), 1e-6)
            chol = torch.linalg.cholesky(cov + (ridge * scale) * eye)
            w_white = w_joint @ chol
            u, s, vh = torch.linalg.svd(w_white, full_matrices=False)
            sqrt_s = s[:rank].clamp_min(1e-12).sqrt()
            u_r = u[:, :rank] * sqrt_s.unsqueeze(0)
            v_r = sqrt_s.unsqueeze(1) * vh[:rank, :]
            w_down = torch.linalg.solve_triangular(chol.T, v_r.T, upper=True).T
        else:
            u, s, vh = torch.linalg.svd(w_joint, full_matrices=False)
            sqrt_s = s[:rank].clamp_min(1e-12).sqrt()
            u_r = u[:, :rank] * sqrt_s.unsqueeze(0)
            w_down = sqrt_s.unsqueeze(1) * vh[:rank, :]

        mod.w_dkv.weight.zero_()
        mod.w_uk_nope.weight.zero_()
        mod.w_uv.weight.zero_()
        mod.w_dkv.weight[:rank].copy_(w_down.to(dtype=k_proj.weight.dtype))
        mod.w_uk_nope.weight[:, :rank].copy_(u_r[: h_kv * n_dim, :].to(dtype=k_proj.weight.dtype))
        mod.w_uv.weight[:, :rank].copy_(u_r[h_kv * n_dim :, :].to(dtype=v_proj.weight.dtype))
        return mod

    def project_kv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct full (K, V) tensors with exact intact `k_R` and compressed `c_KV` latent."""
        b, t, _ = x.shape
        h_kv = self.spec.num_kv_heads
        r_dim = self.spec.rotary_dim
        n_dim = self.spec.nope_dim

        k_rope = self.w_k_rope(x).view(b, t, h_kv, r_dim)
        latent = self.w_dkv(x)
        k_nope = self.w_uk_nope(latent).view(b, t, h_kv, n_dim)
        k_full = torch.cat([k_rope, k_nope], dim=-1).reshape(b, t, h_kv * self.spec.head_dim)
        v_full = self.w_uv(latent)
        return k_full, v_full


class _MLAProjectedLinear(nn.Module):
    """Drop-in replacement for `k_proj` / `v_proj` backed by a shared `Qwen35MLACompressor`."""

    def __init__(self, compressor: Qwen35MLACompressor, mode: str):
        super().__init__()
        self.compressor = compressor
        self.mode = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k_full, v_full = self.compressor.project_kv(x)
        return k_full if self.mode == "k" else v_full


def attach_mlafication_to_global_layer(
    attn_module: nn.Module,
    *,
    spec: Qwen35MLASpec,
    calib_cov: torch.Tensor | None = None,
) -> Qwen35MLACompressor:
    """Replace `(k_proj, v_proj)` of one Qwen3.5 global attention layer with `Qwen35MLACompressor`."""
    comp = Qwen35MLACompressor.from_kv_linears(attn_module.k_proj, attn_module.v_proj, spec=spec, calib_cov=calib_cov)
    attn_module.k_proj = _MLAProjectedLinear(comp, "k")
    attn_module.v_proj = _MLAProjectedLinear(comp, "v")
    return comp


# ---------------------------------------------------------------------------
# Exp C — TEAL Training-Free Activation Sparsity (arXiv:2408.14690)
# ---------------------------------------------------------------------------

class TEALSparsityHook:
    """Calibrates per-layer magnitude threshold tau for exact target activation sparsity."""

    def __init__(self, sparsity: float = 0.35):
        if not 0.0 <= float(sparsity) < 1.0:
            raise ValueError("sparsity must be in [0.0, 1.0)")
        self.sparsity = float(sparsity)
        self.threshold: float = 0.0
        self._calib_samples: list[torch.Tensor] = []
        self._mode: str = "calibrate"
        self.total_elems: int = 0
        self.zero_elems: int = 0

    def __call__(self, module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...] | None:
        x = inputs[0]
        if self._mode == "calibrate":
            flat = x.detach().abs().float().reshape(-1)
            if flat.numel() > 16384:
                step = max(flat.numel() // 16384, 1)
                flat = flat[::step]
            self._calib_samples.append(flat.cpu())
            return None
        if self._mode == "active" and self.threshold > 0.0:
            mask = x.abs() >= self.threshold
            self.total_elems += int(mask.numel())
            self.zero_elems += int((~mask).sum().item())
            return (x * mask.to(dtype=x.dtype),) + inputs[1:]
        return None

    def finalize_calibration(self) -> float:
        if not self._calib_samples or self.sparsity <= 0.0:
            self.threshold = 0.0
        else:
            all_vals = torch.cat(self._calib_samples, dim=0)
            self.threshold = float(torch.quantile(all_vals, self.sparsity).item())
        self._calib_samples.clear()
        self._mode = "active"
        return self.threshold

    @property
    def realized_sparsity(self) -> float:
        return 0.0 if self.total_elems == 0 else round(self.zero_elems / self.total_elems, 4)


def attach_teal_to_mlp_down_projs(model: nn.Module, *, sparsity: float = 0.35) -> tuple[list[TEALSparsityHook], list[Any]]:
    """Attach TEAL pre-hooks to every `mlp.down_proj` in the language backbone."""
    hooks: list[TEALSparsityHook] = []
    handles: list[Any] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name.endswith("mlp.down_proj") and "visual" not in name:
            h = TEALSparsityHook(sparsity=sparsity)
            handles.append(mod.register_forward_pre_hook(h))
            hooks.append(h)
    return hooks, handles


# ---------------------------------------------------------------------------
# Exp D — Block AttnRes (N=8) & CanonConv1D (Strict Step-0 Identity Init)
# ---------------------------------------------------------------------------

class BlockAttnRes(nn.Module):
    """Depth-wise attention over N block summaries (arXiv:2603.15031), zero-init for Step-0 identity."""

    def __init__(self, d_model: int, num_blocks: int = 8, eps: float = 1e-6):
        super().__init__()
        self.d_model = int(d_model)
        self.num_blocks = int(num_blocks)
        self.eps = float(eps)
        self.query = nn.Parameter(torch.zeros(self.d_model))
        self.out_scale = nn.Parameter(torch.zeros(1))

    def forward(self, current: torch.Tensor, block_states: list[torch.Tensor]) -> torch.Tensor:
        if not block_states:
            return current
        stacked = torch.stack(block_states[-self.num_blocks :], dim=0)  # (K, B, T, D)
        # FP32 RMSNorm over depth states for numerical stability
        s_fp32 = stacked.float()
        rms = s_fp32.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        normed = s_fp32 * rms
        logits = torch.einsum("kbtd,d->kbt", normed, self.query.float()) / math.sqrt(self.d_model)
        weights = F.softmax(logits, dim=0).unsqueeze(-1)  # (K, B, T, 1)
        agg = (weights * s_fp32).sum(dim=0).to(dtype=current.dtype)
        return current + self.out_scale.to(dtype=current.dtype) * agg


class CanonConv1D(nn.Module):
    """Strictly causal depthwise Conv1D residual adapter with zero-init gate (Step-0 identity)."""

    def __init__(self, d_model: int, kernel_size: int = 4):
        super().__init__()
        self.d_model = int(d_model)
        self.kernel_size = int(kernel_size)
        self.conv = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=self.kernel_size,
            groups=self.d_model,
            bias=False,
        )
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D) -> causal left-padding of (kernel_size - 1)
        t_len = x.shape[1]
        x_t = x.transpose(1, 2)  # (B, D, T)
        x_pad = F.pad(x_t, (self.kernel_size - 1, 0))
        y = self.conv(x_pad)[..., :t_len].transpose(1, 2)
        return x + self.gate.to(dtype=x.dtype) * y
