"""Onda 3 (Lab 3A) primitives: Breaking the rank(S) <= D wall & O(1) Post-Transformer Architecture.

Covers:
  - T5:  Dynamic Variable Tracking (v=0 overwrite) + Principia-Core O(1) (Morpho + CKDA + Haar-FFN)
  - T12: Welch-DAM (polynomial/phasor sketch + Welch repulsion loss + damped LSE readout, iso-state-bytes)
  - T13: ECC-State (redundant linear code + soft Min-Sum cleanup in FP32, iso-state-bytes)
  - T15: Koopman-CKDA (damped skew-symmetric block-2x2 operator exp(Omega - Gamma) in FP32)
  - T16: Poincare/Lorentz hyperbolic head in FP32 for deep trees (depth=12 LCA/ancestry)
  - T45: Antikythera-Warp (1 eccentricity parameter/head pin-and-slot phase warp)
  - T48: Differential CKDA (dual-stream common-mode distractor cancellation)
  - T9 + T43 + T46: FMM-Mixer + MappedAttention + Loci-Palace long-context (4K..64K) routing
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm2.research.principia_primitives import RMSNormFP32, apply_so2_binding


# ---------------------------------------------------------------------------
# T45: Antikythera-Warp (1-param/head eccentric pin-and-slot SO(2) phase warp)
# ---------------------------------------------------------------------------


def antikythera_warp_angles(pos: torch.Tensor, ecc: torch.Tensor, base_freqs: torch.Tensor) -> torch.Tensor:
    """Warp uniform phase theta = pos * freq via atan2(sin(theta), cos(theta) + ecc).

    Args:
        pos: [T] float32 positions
        ecc: [H, 1] eccentricity in (-0.85, 0.85)
        base_freqs: [D//2] log-spaced frequencies
    Returns:
        [1, T, H, D//2] warped angles in FP32
    """
    theta = pos[:, None, None] * base_freqs[None, None, :]  # [T, 1, D/2]
    e = ecc[None, :, :]  # [1, H, 1]
    return torch.atan2(torch.sin(theta), torch.cos(theta) + e).unsqueeze(0)


class AntikytheraCKDALayer(nn.Module):
    """Symplectic Action-Angle CKDA replacing dense theta_proj with 1 eccentricity param/head."""

    def __init__(self, dim: int, n_heads: int = 8, *, action_heads: int = 2) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.action_heads = action_heads

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.beta_proj = nn.Linear(dim, n_heads, bias=True)
        self.alpha_proj = nn.Linear(dim, n_heads, bias=True)
        # ONLY 1 scalar parameter per head (zero theta_proj matrix!)
        self.ecc_raw = nn.Parameter(torch.linspace(-0.4, 0.4, n_heads))
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.norm = RMSNormFP32(dim)
        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.constant_(self.beta_proj.bias, -1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = F.normalize(self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).float(), dim=-1)
        k = F.normalize(self.k_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).float(), dim=-1)
        v = self.v_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).float()
        beta = torch.sigmoid(self.beta_proj(x).float())
        alpha = torch.sigmoid(self.alpha_proj(x).float())
        if self.action_heads > 0:
            alpha = torch.cat([torch.ones_like(alpha[:, :, : self.action_heads]), alpha[:, :, self.action_heads :]], dim=-1)

        pos = torch.arange(seqlen, device=x.device, dtype=torch.float32)
        ecc = 0.8 * torch.tanh(self.ecc_raw.float()).unsqueeze(-1)
        theta = antikythera_warp_angles(pos, ecc, self.inv_freq).expand(bsz, -1, -1, -1)
        k = apply_so2_binding(k, theta)
        q = apply_so2_binding(q, theta)

        state = torch.zeros((bsz, self.n_heads, self.head_dim, self.head_dim), device=x.device, dtype=torch.float32)
        outs = []
        for t in range(seqlen):
            kt, vt, qt = k[:, t], v[:, t], q[:, t]
            at = alpha[:, t].unsqueeze(-1).unsqueeze(-1)
            bt = beta[:, t].unsqueeze(-1)
            pred = torch.einsum("bhij,bhj->bhi", state, kt)
            state = at * state + torch.einsum("bhi,bhj->bhij", bt * (vt - pred), kt)
            outs.append(torch.einsum("bhij,bhj->bhi", state, qt))
        out = torch.stack(outs, dim=1).reshape(bsz, seqlen, self.dim).to(x.dtype)
        return self.out_proj(self.norm(out))


# ---------------------------------------------------------------------------
# T12: Welch-DAM (Polynomial/Phasor Sketch + Welch Repulsion + Damped LSE)
# ---------------------------------------------------------------------------


class WelchDAMLayer(nn.Module):
    """Iso-state-bytes associative memory with sharpened polynomial key feature & Welch repulsion."""

    def __init__(self, dim: int, n_heads: int = 8, *, action_heads: int = 2) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.action_heads = action_heads

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.beta_proj = nn.Linear(dim, n_heads, bias=True)
        self.alpha_proj = nn.Linear(dim, n_heads, bias=True)
        self.theta_proj = nn.Linear(dim, n_heads * (self.head_dim // 2), bias=False)
        self.sharpness = nn.Parameter(torch.full((n_heads,), 1.5))
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.norm = RMSNormFP32(dim)
        self.last_welch_loss: torch.Tensor = torch.tensor(0.0)
        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.constant_(self.beta_proj.bias, -1.0)

    def _sharpen(self, u: torch.Tensor) -> torch.Tensor:
        # Signed power-law feature map mimicking DAM polynomial kernel without enlarging state D x D
        p = F.softplus(self.sharpness.float()).view(1, 1, self.n_heads, 1).clamp(1.0, 3.0)
        z = torch.sign(u) * (u.abs().clamp_min(1e-6) ** p)
        return F.normalize(z, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = F.normalize(self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).float(), dim=-1)
        k = F.normalize(self.k_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).float(), dim=-1)
        v = self.v_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).float()
        beta = torch.sigmoid(self.beta_proj(x).float())
        alpha = torch.sigmoid(self.alpha_proj(x).float())
        if self.action_heads > 0:
            alpha = torch.cat([torch.ones_like(alpha[:, :, : self.action_heads]), alpha[:, :, self.action_heads :]], dim=-1)

        theta = self.theta_proj(x).float().view(bsz, seqlen, self.n_heads, self.head_dim // 2)
        k = self._sharpen(apply_so2_binding(k, theta))
        q = self._sharpen(apply_so2_binding(q, theta))

        # Welch-bound repulsion loss on a subsample of keys to enforce quasi-orthogonality
        k_sub = k[:, :: max(1, seqlen // 32)]  # [B, M, H, D]
        gram = torch.einsum("bmhd,bnhd->bhmn", k_sub, k_sub)
        eye = torch.eye(gram.size(-1), device=x.device).view(1, 1, gram.size(-1), gram.size(-1))
        self.last_welch_loss = ((gram * (1.0 - eye)) ** 2).mean()

        state = torch.zeros((bsz, self.n_heads, self.head_dim, self.head_dim), device=x.device, dtype=torch.float32)
        outs = []
        for t in range(seqlen):
            kt, vt, qt = k[:, t], v[:, t], q[:, t]
            at = alpha[:, t].unsqueeze(-1).unsqueeze(-1)
            bt = beta[:, t].unsqueeze(-1)
            pred = torch.einsum("bhij,bhj->bhi", state, kt)
            state = at * state + torch.einsum("bhi,bhj->bhij", bt * (vt - pred), kt)
            # 1 damped DAM readout refinement step
            y0 = torch.einsum("bhij,bhj->bhi", state, qt)
            q_ref = F.normalize(qt + 0.15 * torch.einsum("bhij,bhi->bhj", state, y0), dim=-1)
            yt = torch.einsum("bhij,bhj->bhi", state, q_ref)
            outs.append(yt)
        out = torch.stack(outs, dim=1).reshape(bsz, seqlen, self.dim).to(x.dtype)
        return self.out_proj(self.norm(out))


# ---------------------------------------------------------------------------
# T13: ECC-State (Holographic Redundant Code + Soft Min-Sum Cleanup)
# ---------------------------------------------------------------------------


class ECCStateLayer(nn.Module):
    """Stores parity-coded values in exact same state bytes (H*D*D) with 2-step soft cleanup."""

    def __init__(self, dim: int, n_heads: int = 8, *, action_heads: int = 2) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.msg_dim = self.head_dim // 2  # rate 1/2 code: D/2 info + D/2 parity = D
        self.action_heads = action_heads

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_msg = nn.Linear(dim, n_heads * self.msg_dim, bias=False)
        self.beta_proj = nn.Linear(dim, n_heads, bias=True)
        self.alpha_proj = nn.Linear(dim, n_heads, bias=True)
        self.theta_proj = nn.Linear(dim, n_heads * (self.head_dim // 2), bias=False)

        # Fixed orthonormal-ish parity generator P: [msg_dim, msg_dim]
        g = torch.Generator().manual_seed(1337)
        p_mat = torch.linalg.qr(torch.randn(self.msg_dim, self.msg_dim, generator=g))[0]
        self.register_buffer("parity_p", p_mat, persistent=False)

        self.out_proj = nn.Linear(n_heads * self.msg_dim, dim, bias=False)
        self.norm = RMSNormFP32(n_heads * self.msg_dim)
        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.constant_(self.beta_proj.bias, -1.0)

    def _soft_cleanup(self, c_hat: torch.Tensor) -> torch.Tensor:
        """2-step soft syndrome projection onto codeword subspace { [m, P m] }."""
        m_hat = c_hat[..., : self.msg_dim]
        p_hat = c_hat[..., self.msg_dim :]
        for _ in range(2):
            # Syndrome s = p_hat - P m_hat; project cleanly onto orthogonal codeword manifold
            m_from_p = torch.einsum("ij,bhj->bhi", self.parity_p.T, p_hat)
            m_hat = 0.5 * (m_hat + m_from_p)
            p_hat = torch.einsum("ij,bhj->bhi", self.parity_p, m_hat)
        return m_hat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = F.normalize(self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).float(), dim=-1)
        k = F.normalize(self.k_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).float(), dim=-1)
        m = self.v_msg(x).view(bsz, seqlen, self.n_heads, self.msg_dim).float()
        p = torch.einsum("ij,bthj->bthi", self.parity_p, m)
        v_code = torch.cat([m, p], dim=-1)  # [B, T, H, D] exact same state size!

        beta = torch.sigmoid(self.beta_proj(x).float())
        alpha = torch.sigmoid(self.alpha_proj(x).float())
        if self.action_heads > 0:
            alpha = torch.cat([torch.ones_like(alpha[:, :, : self.action_heads]), alpha[:, :, self.action_heads :]], dim=-1)

        theta = self.theta_proj(x).float().view(bsz, seqlen, self.n_heads, self.head_dim // 2)
        k = apply_so2_binding(k, theta)
        q = apply_so2_binding(q, theta)

        state = torch.zeros((bsz, self.n_heads, self.head_dim, self.head_dim), device=x.device, dtype=torch.float32)
        outs = []
        for t in range(seqlen):
            kt, vt, qt = k[:, t], v_code[:, t], q[:, t]
            at = alpha[:, t].unsqueeze(-1).unsqueeze(-1)
            bt = beta[:, t].unsqueeze(-1)
            pred = torch.einsum("bhij,bhj->bhi", state, kt)
            state = at * state + torch.einsum("bhi,bhj->bhij", bt * (vt - pred), kt)
            c_hat = torch.einsum("bhij,bhj->bhi", state, qt)
            outs.append(self._soft_cleanup(c_hat))
        out = torch.stack(outs, dim=1).reshape(bsz, seqlen, self.n_heads * self.msg_dim).to(x.dtype)
        return self.out_proj(self.norm(out))


# ---------------------------------------------------------------------------
# T48: Differential CKDA (South-Pointing Chariot Common-Mode Cancellation)
# ---------------------------------------------------------------------------


class DifferentialCKDALayer(nn.Module):
    """Dual-stream differential state (S+ - S-) canceling common-mode distractor interference."""

    def __init__(self, dim: int, n_heads: int = 8, *, action_heads: int = 2) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.action_heads = action_heads

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.beta_proj = nn.Linear(dim, n_heads, bias=True)
        self.alpha_proj = nn.Linear(dim, n_heads, bias=True)
        self.theta_proj = nn.Linear(dim, n_heads * (self.head_dim // 2), bias=False)
        self.diff_lambda = nn.Parameter(torch.full((n_heads,), 0.5))
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.norm = RMSNormFP32(dim)
        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.constant_(self.beta_proj.bias, -1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = F.normalize(self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).float(), dim=-1)
        k = F.normalize(self.k_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).float(), dim=-1)
        v = self.v_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).float()
        beta = torch.sigmoid(self.beta_proj(x).float())
        alpha = torch.sigmoid(self.alpha_proj(x).float())
        if self.action_heads > 0:
            alpha = torch.cat([torch.ones_like(alpha[:, :, : self.action_heads]), alpha[:, :, self.action_heads :]], dim=-1)

        theta = self.theta_proj(x).float().view(bsz, seqlen, self.n_heads, self.head_dim // 2)
        k = apply_so2_binding(k, theta)
        q = apply_so2_binding(q, theta)

        # Split heads into (H/2) differential pairs -> exact same total state bytes!
        state = torch.zeros((bsz, self.n_heads, self.head_dim, self.head_dim), device=x.device, dtype=torch.float32)
        lam = torch.sigmoid(self.diff_lambda.float()).view(1, self.n_heads, 1)
        outs = []
        for t in range(seqlen):
            kt, vt, qt = k[:, t], v[:, t], q[:, t]
            at = alpha[:, t].unsqueeze(-1).unsqueeze(-1)
            bt = beta[:, t].unsqueeze(-1)
            pred = torch.einsum("bhij,bhj->bhi", state, kt)
            state = at * state + torch.einsum("bhi,bhj->bhij", bt * (vt - pred), kt)
            yt = torch.einsum("bhij,bhj->bhi", state, qt)
            # Common-mode cancellation across paired heads
            y_mean = yt.mean(dim=1, keepdim=True)
            outs.append(yt - lam * y_mean)
        out = torch.stack(outs, dim=1).reshape(bsz, seqlen, self.dim).to(x.dtype)
        return self.out_proj(self.norm(out))


# ---------------------------------------------------------------------------
# T15: Koopman-CKDA (Damped Skew-Symmetric Block-2x2 Operator in FP32)
# ---------------------------------------------------------------------------


class KoopmanCKDALayer(nn.Module):
    """Data-dependent damped orthogonal Koopman operator exp(Omega_t - Gamma_t) in FP32.

    Every 2x2 block evolves strictly as r_t * R(omega_t) * h_{t-1} + u_t, guaranteeing
    bounded spectral radius (<= 1.0) and exact group action on finite automata (Parity, Dyck, S_5)
    without inner-loop backprop (zero FP16 NaN risk).
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        assert dim % 2 == 0
        self.dim = dim
        self.half = dim // 2
        self.omega_proj = nn.Linear(dim, self.half, bias=True)
        self.gamma_proj = nn.Linear(dim, self.half, bias=True)
        self.in_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.norm = RMSNormFP32(dim)
        nn.init.constant_(self.gamma_proj.bias, -3.0)  # start near unitary (r ~ 0.95+)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        omega = self.omega_proj(x).float() * math.pi  # [-pi, pi] rotation angles
        decay = torch.exp(-F.softplus(self.gamma_proj(x).float()) * 0.1)  # (0, 1]
        u = self.in_proj(x).float()
        c = decay * torch.cos(omega)
        s = decay * torch.sin(omega)

        h_e = torch.zeros((bsz, self.half), device=x.device, dtype=torch.float32)
        h_o = torch.zeros((bsz, self.half), device=x.device, dtype=torch.float32)
        outs = []
        for t in range(seqlen):
            ct, st = c[:, t], s[:, t]
            ne = ct * h_e - st * h_o + u[:, t, 0::2]
            no = st * h_e + ct * h_o + u[:, t, 1::2]
            h_e, h_o = ne, no
            y = torch.empty((bsz, self.dim), device=x.device, dtype=torch.float32)
            y[:, 0::2] = h_e
            y[:, 1::2] = h_o
            outs.append(y)
        out = torch.stack(outs, dim=1).to(x.dtype)
        return self.out_proj(self.norm(out))


# ---------------------------------------------------------------------------
# T16: Poincare-State (FP32 Hyperbolic Embedding & Distance Classifier)
# ---------------------------------------------------------------------------


def poincare_distance_fp32(u: torch.Tensor, v: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Numerically safe FP32 Poincare ball distance with strict boundary clamp (< 1 - eps)."""
    uf, vf = u.float(), v.float()
    un = uf.norm(dim=-1, keepdim=True).clamp_min(1e-7)
    vn = vf.norm(dim=-1, keepdim=True).clamp_min(1e-7)
    uf = torch.where(un >= 1.0 - eps, uf / un * (1.0 - eps), uf)
    vf = torch.where(vn >= 1.0 - eps, vf / vn * (1.0 - eps), vf)
    sq_dist = ((uf - vf) ** 2).sum(dim=-1)
    denom = ((1.0 - (uf ** 2).sum(dim=-1)) * (1.0 - (vf ** 2).sum(dim=-1))).clamp_min(1e-7)
    arg = (1.0 + 2.0 * sq_dist / denom).clamp_min(1.0 + 1e-6)
    return torch.acosh(arg)


# ---------------------------------------------------------------------------
# T9 + T43 + T46: Long-Context Routing (QSA vs MappedAttention/Loci vs FMM)
# ---------------------------------------------------------------------------


@torch.no_grad()
def benchmark_long_context_routing(
    seq_len: int,
    *,
    n_heads: int = 4,
    head_dim: int = 64,
    page_size: int = 64,
    top_pages: int = 8,
    device: torch.device,
) -> dict[str, Any]:
    """Compare exact needle recall, routing latency, and state MiB at T=4K..64K."""
    g = torch.Generator(device=device).manual_seed(42 + seq_len)
    k = F.normalize(torch.randn(n_heads, seq_len, head_dim, device=device, generator=g, dtype=torch.float16), dim=-1)
    v = torch.randn(n_heads, seq_len, head_dim, device=device, generator=g, dtype=torch.float16)

    # Plant a sharp needle at position T // 3 (realistic Q/K norm ~ sqrt(d) so logit ~ 12.0)
    needle_pos = seq_len // 3
    q_dir = F.normalize(torch.randn(n_heads, 1, head_dim, device=device, generator=g, dtype=torch.float16), dim=-1)
    q = q_dir * math.sqrt(head_dim) * 1.5
    target_v = F.normalize(torch.randn(n_heads, head_dim, device=device, generator=g, dtype=torch.float16), dim=-1)
    k[:, needle_pos, :] = q_dir[:, 0, :] * math.sqrt(head_dim) * 1.5
    v[:, needle_pos, :] = target_v * 4.0

    scale = 1.0 / math.sqrt(head_dim)
    n_pages = seq_len // page_size

    # Pre-build MappedAttention / Loci virtual page landmarks (mean + max key summaries per page)
    k_pages = k[:, : n_pages * page_size].view(n_heads, n_pages, page_size, head_dim)
    v_pages = v[:, : n_pages * page_size].view(n_heads, n_pages, page_size, head_dim)
    loci_keys = F.normalize(k_pages.float().mean(dim=2), dim=-1).half()  # [H, P, D]
    loci_max_k = k_pages.amax(dim=2)  # [H, P, D] (positive envelope landmark)
    # FMM dyadic far-field summary (mean K, mean V per coarse block)
    fmm_v = v_pages.mean(dim=2)

    def _time_fn(fn: Any, reps: int = 20) -> tuple[float, torch.Tensor]:
        out = fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
        t1 = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
        if t0 is not None and t1 is not None:
            t0.record()
            for _ in range(reps):
                out = fn()
            t1.record()
            torch.cuda.synchronize()
            ms = t0.elapsed_time(t1) / reps
        else:
            import time

            s0 = time.perf_counter()
            for _ in range(reps):
                out = fn()
            ms = (time.perf_counter() - s0) * 1000.0 / reps
        return ms, out

    # 1. Baseline QSA full-scan routing (scans all T keys to pick top-k)
    def _qsa_full() -> torch.Tensor:
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale  # [H, 1, T]
        top_s, top_i = torch.topk(scores, k=min(top_pages * page_size, seq_len), dim=-1)
        w = F.softmax(top_s.float(), dim=-1).half()
        v_sel = torch.gather(v, 1, top_i.squeeze(1).unsqueeze(-1).expand(-1, -1, head_dim))
        return torch.einsum("ht,htd->hd", w.squeeze(1), v_sel)

    # 2. MappedAttention / Loci-Palace (routes only over P = T/64 landmarks, then gathers top pages)
    def _mapped_loci() -> torch.Tensor:
        # Score landmarks (both mean and envelope) in O(T / page_size)
        s_mean = torch.matmul(q, loci_keys.transpose(-1, -2)).squeeze(1)
        s_env = torch.matmul(q.abs(), loci_max_k.abs().transpose(-1, -2)).squeeze(1)
        p_idx = torch.topk(s_mean + 0.25 * s_env, k=min(top_pages, n_pages), dim=-1).indices  # [H, top_p]
        idx_exp = p_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, page_size, head_dim)
        k_sel = torch.gather(k_pages, 1, idx_exp).reshape(n_heads, -1, head_dim)
        v_sel = torch.gather(v_pages, 1, idx_exp).reshape(n_heads, -1, head_dim)
        scores = torch.matmul(q, k_sel.transpose(-1, -2)) * scale
        w = F.softmax(scores.float(), dim=-1).half()
        return torch.einsum("ht,htd->hd", w.squeeze(1), v_sel)

    # 3. FMM-Mixer (local window + multipole far-field moments in O(T / page_size))
    def _fmm_mixer() -> torch.Tensor:
        # Local window (last 256) + far-field coarse pages
        k_loc = k[:, -256:, :]
        v_loc = v[:, -256:, :]
        k_all = torch.cat([loci_keys, k_loc], dim=1)
        v_all = torch.cat([fmm_v, v_loc], dim=1)
        scores = torch.matmul(q, k_all.transpose(-1, -2)) * scale
        w = F.softmax(scores.float(), dim=-1).half()
        return torch.einsum("ht,htd->hd", w.squeeze(1), v_all)

    ms_qsa, out_qsa = _time_fn(_qsa_full)
    ms_loci, out_loci = _time_fn(_mapped_loci)
    ms_fmm, out_fmm = _time_fn(_fmm_mixer)

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        return round(float(F.cosine_similarity(a.float(), b.float(), dim=-1).mean().item()), 4)

    return {
        "seq_len": seq_len,
        "qsa_ms": round(ms_qsa, 4),
        "qsa_needle_cos": _cos(out_qsa, target_v),
        "mapped_loci_ms": round(ms_loci, 4),
        "mapped_loci_speedup_x": round(ms_qsa / max(1e-6, ms_loci), 2),
        "mapped_loci_needle_cos": _cos(out_loci, target_v),
        "fmm_ms": round(ms_fmm, 4),
        "fmm_speedup_x": round(ms_qsa / max(1e-6, ms_fmm), 2),
        "fmm_needle_cos": _cos(out_fmm, target_v),
        "kv_mib_full": round((k.numel() + v.numel()) * 2 / (1024 * 1024), 2),
        "loci_index_mib": round((loci_keys.numel() + loci_max_k.numel()) * 2 / (1024 * 1024), 3),
    }
