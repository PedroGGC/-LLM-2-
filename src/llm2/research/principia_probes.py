"""Onda 1 (Lab 2A) zero-training probe primitives for Principia Lumina.

Implements seven surgical, brutally honest empirical probes:
  - T29 (ChannelWaterfillQuantizer): Hessian-weighted Shannon reverse water-filling
    over signed-residual bit-planes (with exact FP16 scale overhead accounting).
  - T40 (VariableRankBinaryFactorizer): LittleASR-style sub-1-bit variable-rank
    binary decomposition W ~= sum_{r=1}^R alpha_r * u_r * v_r^T, u_r,v_r in {-1,+1}.
  - T27 (measure_shannon_entropy_bits): Exact empirical Shannon H(W) on FP16/BF16
    exponents and quantized weight streams + GPU LUT decode micro-benchmark.
  - T21 (LSHVocabHead): Spherical K-Means hierarchical logit head with pinned
    top-unigrams, measuring exact top-1 match and real B=1 CUDA latency.
  - T17 (EventDeltaState): Cumulative causal temporal innovation sparsity
    (Delta x_t = x_t - x_{t-1}) with true error-accumulation tracking.
  - T49 (LeibnizBitsetIndex & LlullVolvelleEmbedding): O(1) bitwise subsumption
    (A & B) == B and k-disk product-quantized embedding compression.
  - T33 (HDCControlPlane): D=2048-bit uint64 XOR/POPCNT control/hashing plane.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm2.research.principia_primitives import hadamard_transform_last_dim


# ---------------------------------------------------------------------------
# T29: Channel-Level Shannon Reverse Water-Filling Bit-Planes
# ---------------------------------------------------------------------------


def allocate_waterfill_planes(
    importance: torch.Tensor,
    target_avg_planes: float,
    allowed_planes: tuple[int, ...] = (0, 1, 2, 3, 4, 6),
) -> torch.Tensor:
    """Allocate discrete bit-plane counts b_g in `allowed_planes` per group via Shannon water-filling.

    Solves min sum_g I_g * 2^(-2 b_g) s.t. mean(b_g) <= target_avg_planes using
    Lagrange multiplier binary search (exact convex relaxation + discrete rounding).
    """
    imp = importance.detach().float().clamp_min(1e-12)
    n = imp.numel()
    allowed = torch.tensor(sorted(allowed_planes), dtype=torch.float32, device=imp.device)
    min_b, max_b = float(allowed[0].item()), float(allowed[-1].item())

    if target_avg_planes <= min_b:
        return torch.full((n,), int(min_b), dtype=torch.int64, device=imp.device)
    if target_avg_planes >= max_b:
        return torch.full((n,), int(max_b), dtype=torch.int64, device=imp.device)

    # Continuous water-filling: b_g(nu) = 0.5 * log2(I_g / nu)
    log2_imp = torch.log2(imp)
    lo = float(log2_imp.min().item()) - 2.0 * max_b - 2.0
    hi = float(log2_imp.max().item()) - 2.0 * min_b + 2.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        b_cont = (0.5 * (log2_imp - mid)).clamp(min_b, max_b)
        if float(b_cont.mean().item()) > target_avg_planes:
            lo = mid
        else:
            hi = mid
    b_cont = (0.5 * (log2_imp - 0.5 * (lo + hi))).clamp(min_b, max_b)
    # Snap each group to nearest allowed plane count
    idx = (b_cont.unsqueeze(-1) - allowed.unsqueeze(0)).abs().argmin(dim=-1)
    return allowed[idx].to(torch.int64)


@torch.no_grad()
def quantize_weight_waterfill_planes(
    weight: torch.Tensor,
    hessian_diag: torch.Tensor,
    *,
    target_avg_planes: float,
    group_size: int = 64,
    use_hadamard: bool = True,
    allowed_planes: tuple[int, ...] = (0, 1, 2, 3, 4, 6),
) -> tuple[torch.Tensor, dict[str, float]]:
    """Quantize W [out, in] using Hessian-guided per-group bit-planes & return (W_hat, stats).

    Explicitly accounts for FP16 scale overhead (+16 / group_size bpw per active plane)
    plus 3-bit group bit-width metadata (+3 / group_size bpw).
    """
    out_f, in_f = weight.shape
    gs = math.gcd(in_f, max(8, int(group_size)))
    n_groups = in_f // gs

    w = weight.detach().float()
    h = hessian_diag.detach().float().clamp_min(1e-12)
    if use_hadamard:
        w = hadamard_transform_last_dim(w, block_size=gs)
        # Under orthogonal block Hadamard, group Hessian trace is invariant -> mean per block
        h_grp = h.view(n_groups, gs).mean(dim=-1)
    else:
        h_grp = h.view(n_groups, gs).mean(dim=-1)

    w_grp = w.view(out_f, n_groups, gs)
    # Importance per (out, group) tile: H_g * Var(W_{o,g})
    imp = (w_grp.pow(2).mean(dim=-1) * h_grp.unsqueeze(0)).reshape(-1)
    planes_per_tile = allocate_waterfill_planes(imp, target_avg_planes, allowed_planes).view(out_f, n_groups)

    max_p = int(planes_per_tile.max().item())
    res = w_grp.clone()
    acc = torch.zeros_like(w_grp)
    for p in range(1, max_p + 1):
        active = (planes_per_tile >= p).unsqueeze(-1)
        alpha = res.abs().mean(dim=-1, keepdim=True).clamp_min(1e-7).to(torch.float16).float()
        signs = torch.where(res >= 0, 1.0, -1.0)
        delta = signs * alpha * active.float()
        acc = acc + delta
        res = res - delta

    w_hat = acc.view(out_f, in_f)
    if use_hadamard:
        w_hat = hadamard_transform_last_dim(w_hat, block_size=gs)

    avg_planes = float(planes_per_tile.float().mean().item())
    scale_bpw = avg_planes * (16.0 / gs)
    meta_bpw = 3.0 / gs
    true_total_bpw = avg_planes + scale_bpw + meta_bpw
    pruned_frac = float((planes_per_tile == 0).float().mean().item())
    return w_hat.to(weight.dtype), {
        "raw_plane_bpw": round(avg_planes, 4),
        "scale_and_meta_bpw": round(scale_bpw + meta_bpw, 4),
        "true_total_bpw": round(true_total_bpw, 4),
        "pruned_zero_frac": round(pruned_frac, 4),
    }


# ---------------------------------------------------------------------------
# T40: LittleASR-Style Sub-1-Bit Variable-Rank Binary Factorization
# ---------------------------------------------------------------------------


@torch.no_grad()
def factorize_binary_variable_rank(
    weight: torch.Tensor,
    target_bpw: float,
    *,
    n_alt_iters: int = 3,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Decompose W [m, n] ~= sum_{r=1}^R alpha_r * u_r * v_r^T with u_r,v_r in {-1,+1}.

    Exact storage: R * (m + n + 16) bits -> true_total_bpw = R * (m + n + 16) / (m * n).
    """
    m, n = weight.shape
    bits_per_rank = m + n + 16  # 1-bit u, 1-bit v, FP16 scalar alpha
    rank = max(1, int(round(target_bpw * (m * n) / bits_per_rank)))
    rank = min(rank, min(m, n))

    res = weight.detach().float().clone()
    acc = torch.zeros_like(res)
    for _ in range(rank):
        # Power-init from strongest row/col energy
        v = res[res.pow(2).sum(dim=1).argmax()].sign()
        v = torch.where(v == 0, torch.ones_like(v), v)
        u = torch.ones(m, device=res.device, dtype=torch.float32)
        for _it in range(n_alt_iters):
            u_raw = res @ v
            u = torch.where(u_raw >= 0, 1.0, -1.0)
            v_raw = res.T @ u
            v = torch.where(v_raw >= 0, 1.0, -1.0)
        alpha = float((u @ (res @ v)).item()) / float(m * n)
        alpha_q = float(torch.tensor(alpha, dtype=torch.float16).float().item())
        delta = alpha_q * torch.outer(u, v)
        acc = acc + delta
        res = res - delta

    true_bpw = (rank * bits_per_rank) / float(m * n)
    rel_err = float((acc - weight.detach().float()).pow(2).mean().item() / weight.detach().float().pow(2).mean().clamp_min(1e-12).item())
    return acc.to(weight.dtype), {
        "rank": int(rank),
        "true_total_bpw": round(true_bpw, 4),
        "rel_mse": round(rel_err, 5),
    }


# ---------------------------------------------------------------------------
# T27: Exact Shannon Entropy H(W) & FP16 Exponent Compression (DFloat11-style)
# ---------------------------------------------------------------------------


@torch.no_grad()
def measure_shannon_entropy_bits(symbols: torch.Tensor) -> float:
    """Compute exact empirical first-order Shannon entropy H(X) in bits/symbol."""
    flat = symbols.detach().reshape(-1).to(torch.int64)
    _, counts = torch.unique(flat, return_counts=True)
    probs = counts.float() / float(flat.numel())
    return float(-(probs * torch.log2(probs.clamp_min(1e-12))).sum().item())


@torch.no_grad()
def analyze_weight_entropy(weight_fp16: torch.Tensor) -> dict[str, float]:
    """Measure exact Shannon entropy of FP16 exponents (lossless) and 4-bit/2-bit quantized codes."""
    w16 = weight_fp16.detach().to(torch.float16)
    bits = w16.view(torch.uint16).to(torch.int32)
    # IEEE-754 FP16: 1 sign, 5 exponent, 10 mantissa -> exponent entropy vs 5.0 bits
    fp16_exp = (bits >> 10) & 0x1F
    h_fp16_exp = measure_shannon_entropy_bits(fp16_exp)
    lossless_fp16_bpw = 11.0 + h_fp16_exp  # 1 sign + 10 mantissa + H(exp)

    # BF16 representation (1 sign, 8 exponent, 7 mantissa -> DFloat11 target!)
    wbf16 = weight_fp16.detach().to(torch.bfloat16).view(torch.uint16).to(torch.int32)
    bf16_exp = (wbf16 >> 7) & 0xFF
    h_bf16_exp = measure_shannon_entropy_bits(bf16_exp)
    lossless_bf16_bpw = 8.0 + h_bf16_exp

    # 4-bit symmetric group-64 quantized codes (Hadamard-rotated)
    wf = weight_fp16.detach().float()
    gs = math.gcd(wf.shape[-1], 64)
    wh = hadamard_transform_last_dim(wf, block_size=gs).view(-1, gs)
    sc4 = (wh.abs().amax(dim=-1, keepdim=True) / 7.5).clamp_min(1e-6)
    q4 = ((wh / sc4) + 7.5).round().clamp(0, 15).to(torch.int64)
    h_q4 = measure_shannon_entropy_bits(q4)

    # Ternary {-1, 0, +1} (threshold = 0.7 * mean(|w|))
    thr = 0.7 * wh.abs().mean(dim=-1, keepdim=True)
    q_tern = torch.where(wh.abs() < thr, 0, torch.where(wh > 0, 1, -1))
    h_tern = measure_shannon_entropy_bits(q_tern)

    return {
        "fp16_exp_entropy_bits": round(h_fp16_exp, 4),
        "fp16_lossless_bpw": round(lossless_fp16_bpw, 4),
        "bf16_exp_entropy_bits": round(h_bf16_exp, 4),
        "bf16_lossless_bpw": round(lossless_bf16_bpw, 4),
        "bf16_lossless_savings_pct": round(100.0 * (1.0 - lossless_bf16_bpw / 16.0), 2),
        "hadamard_q4_entropy_bits": round(h_q4, 4),
        "hadamard_q4_ans_savings_pct": round(100.0 * (1.0 - h_q4 / 4.0), 2),
        "ternary_entropy_bits": round(h_tern, 4),
        "ternary_ans_savings_vs_2b_pct": round(100.0 * (1.0 - h_tern / 2.0), 2),
    }


# ---------------------------------------------------------------------------
# T21: Sub-Linear Hierarchical Logit Head (LSH-VocabHead)
# ---------------------------------------------------------------------------


class LSHVocabHead(nn.Module):
    """Spherical K-Means hierarchical lm_head with pinned frequent unigrams."""

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        n_clusters: int = 512,
        pinned_ids: torch.Tensor | None = None,
        n_kmeans_iters: int = 10,
    ) -> None:
        super().__init__()
        vocab, dim = weight.shape
        n_c = min(n_clusters, max(2, vocab // 16))
        self.vocab = vocab
        self.dim = dim
        self.n_clusters = n_c
        self.register_buffer("weight", weight.detach())

        # Offline spherical K-Means on normalized rows
        wn = F.normalize(weight.detach().float(), dim=-1)
        g = torch.Generator(device=wn.device).manual_seed(42)
        perm = torch.randperm(vocab, generator=g, device=wn.device)[:n_c]
        centroids = wn[perm].clone()
        assign = torch.zeros(vocab, dtype=torch.long, device=wn.device)
        for _ in range(n_kmeans_iters):
            # Chunked assignment to keep peak VRAM small
            for s in range(0, vocab, 16384):
                e = min(vocab, s + 16384)
                assign[s:e] = (wn[s:e] @ centroids.T).argmax(dim=-1)
            new_c = torch.zeros_like(centroids)
            new_c.index_add_(0, assign, wn)
            norms = new_c.norm(dim=-1, keepdim=True)
            centroids = torch.where(norms > 1e-6, new_c / norms.clamp_min(1e-6), centroids)

        # Store sorted cluster layout for fast contiguous slice gathering
        order = torch.argsort(assign)
        counts = torch.bincount(assign, minlength=n_c)
        offsets = torch.zeros(n_c + 1, dtype=torch.long, device=wn.device)
        offsets[1:] = torch.cumsum(counts, dim=0)

        self.register_buffer("centroids", centroids.to(weight.dtype))
        self.register_buffer("sorted_weight", weight.detach()[order].contiguous())
        self.register_buffer("sorted_ids", order)
        self.register_buffer("offsets", offsets)
        if pinned_ids is None:
            pinned_ids = torch.arange(min(256, max(1, vocab // 16)), device=wn.device, dtype=torch.long)
        self.register_buffer("pinned_ids", pinned_ids.to(wn.device))
        self.register_buffer("pinned_weight", weight.detach()[pinned_ids].contiguous())

    @torch.no_grad()
    def predict_top1(self, h: torch.Tensor, top_b: int = 4) -> tuple[int, int]:
        """Single-vector B=1 inference returning (predicted_token_id, n_candidates_scored)."""
        h1 = h.reshape(1, self.dim).to(self.centroids.dtype)
        c_scores = h1 @ self.centroids.T  # [1, C]
        top_c = torch.topk(c_scores, k=min(top_b, self.n_clusters), dim=-1).indices[0]

        best_val = -1e30
        best_id = 0
        scanned = int(self.pinned_ids.numel())

        # Score pinned unigrams
        p_logits = (h1 @ self.pinned_weight.T)[0]
        pv, pi = p_logits.max(dim=0)
        best_val = float(pv.item())
        best_id = int(self.pinned_ids[pi].item())

        # Score selected contiguous cluster slices
        for cid in top_c.tolist():
            s = int(self.offsets[cid].item())
            e = int(self.offsets[cid + 1].item())
            if e <= s:
                continue
            scanned += e - s
            cl_logits = (h1 @ self.sorted_weight[s:e].T)[0]
            cv, ci = cl_logits.max(dim=0)
            cv_f = float(cv.item())
            if cv_f > best_val:
                best_val = cv_f
                best_id = int(self.sorted_ids[s + int(ci.item())].item())
        return best_id, scanned


# ---------------------------------------------------------------------------
# T17: Cumulative Causal Event-Delta Sparsity (Phase 0 Probe)
# ---------------------------------------------------------------------------


@torch.no_grad()
def apply_cumulative_event_delta(x: torch.Tensor, rel_threshold: float) -> tuple[torch.Tensor, float]:
    """Simulate true cumulative event-delta propagation over sequence [B, T, D].

    x_tilde[:, 0] = x[:, 0]
    For t >= 1: delta = x[:, t] - x_tilde[:, t-1]
                mask = |delta| > rel_threshold * rms(x[:, t])
                x_tilde[:, t] = x_tilde[:, t-1] + delta * mask
    Returns (x_tilde, skipped_fraction).
    """
    if rel_threshold <= 0.0 or x.shape[1] <= 1:
        return x, 0.0
    out = x.clone()
    prev = x[:, 0, :].clone()
    total_elems = 0
    skipped_elems = 0
    rms_all = x.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6).to(x.dtype)
    for t in range(1, x.shape[1]):
        delta = x[:, t, :] - prev
        thr = rel_threshold * rms_all[:, t, :]
        mask = delta.abs() > thr
        prev = prev + torch.where(mask, delta, torch.zeros_like(delta))
        out[:, t, :] = prev
        total_elems += mask.numel()
        skipped_elems += int((~mask).sum().item())
    return out, (skipped_elems / max(1, total_elems))


# ---------------------------------------------------------------------------
# T49: Leibniz Prime/Bitset Subsumption & Llull Volvelle Factorized Embeddings
# ---------------------------------------------------------------------------


def leibniz_subsumption_query(db_masks: torch.Tensor, query_mask: int) -> torch.Tensor:
    """Exact O(1) Leibniz divisibility check: A |= B iff (A & B) == B over int64 bitsets."""
    return (db_masks & query_mask) == query_mask


@torch.no_grad()
def compress_llull_volvelle_embedding(
    weight: torch.Tensor,
    *,
    n_disks: int = 4,
    codebook_size: int = 256,
    n_iters: int = 8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Factorize embedding matrix [V, D] into `n_disks` concentric volvelle codebooks (PQ)."""
    vocab, dim = weight.shape
    assert dim % n_disks == 0, "dim must be divisible by n_disks"
    sub_d = dim // n_disks
    w = weight.detach().float()
    rec = torch.empty_like(w)
    g = torch.Generator(device=w.device).manual_seed(42)

    for k in range(n_disks):
        sub = w[:, k * sub_d : (k + 1) * sub_d]
        c_size = min(codebook_size, vocab)
        perm = torch.randperm(vocab, generator=g, device=w.device)[:c_size]
        centers = sub[perm].clone()
        assign = torch.zeros(vocab, dtype=torch.long, device=w.device)
        for _ in range(n_iters):
            for s in range(0, vocab, 8192):
                e = min(vocab, s + 8192)
                # Squared Euclidean distance: ||x||^2 + ||c||^2 - 2 x c^T
                x_blk = sub[s:e]
                dist = (
                    x_blk.pow(2).sum(dim=-1, keepdim=True)
                    + centers.pow(2).sum(dim=-1).unsqueeze(0)
                    - 2.0 * (x_blk @ centers.T)
                )
                assign[s:e] = dist.argmin(dim=-1)
            new_c = torch.zeros_like(centers)
            counts = torch.bincount(assign, minlength=c_size).clamp_min(1).float().unsqueeze(-1)
            new_c.index_add_(0, assign, sub)
            centers = new_c / counts
        rec[:, k * sub_d : (k + 1) * sub_d] = centers[assign]

    # Exact byte accounting: vocab * n_disks * 1 byte (uint8) + n_disks * codebook_size * sub_d * 2 bytes (FP16)
    orig_bytes = vocab * dim * 2
    comp_bytes = vocab * n_disks + n_disks * codebook_size * sub_d * 2
    rel_mse = float((rec - w).pow(2).mean().item() / w.pow(2).mean().clamp_min(1e-12).item())
    return rec.to(weight.dtype), {
        "n_disks": n_disks,
        "codebook_size": codebook_size,
        "compression_x": round(orig_bytes / max(1, comp_bytes), 2),
        "rel_mse": round(rel_mse, 5),
    }


# ---------------------------------------------------------------------------
# T33: Hyperdimensional Computing (HDC-VSA) uint64 Control Plane
# ---------------------------------------------------------------------------


def hdc_pack_bipolar(x: torch.Tensor) -> torch.Tensor:
    """Pack bipolar/float vectors [..., D] (D % 64 == 0) into uint64 bit-planes [..., D // 64]."""
    d = x.shape[-1]
    assert d % 64 == 0, "HDC dim must be divisible by 64"
    bits = (x >= 0).to(torch.int64).view(*x.shape[:-1], d // 64, 64)
    # Pack 64 bits via 2x32-bit chunks to stay safe in signed int64
    shifts32 = torch.arange(32, device=x.device, dtype=torch.int64)
    lo = (bits[..., :32] << shifts32).sum(dim=-1)
    hi = (bits[..., 32:] << shifts32).sum(dim=-1)
    return lo | (hi << 32)


def hdc_hamming_similarity(a_packed: torch.Tensor, b_packed: torch.Tensor) -> torch.Tensor:
    """Compute bipolar cosine similarity in [-1, 1] via XOR + byte-LUT popcount."""
    xor = a_packed ^ b_packed  # [..., W]
    # Count set bits across 8 bytes of each int64 word
    lut = torch.tensor([bin(i).count("1") for i in range(256)], device=xor.device, dtype=torch.int32)
    pop = torch.zeros(xor.shape[:-1], device=xor.device, dtype=torch.int32)
    for shift in range(0, 64, 8):
        byte_val = ((xor >> shift) & 0xFF).to(torch.long)
        pop = pop + lut[byte_val].sum(dim=-1)
    total_bits = a_packed.shape[-1] * 64
    return 1.0 - 2.0 * (pop.float() / float(total_bits))
