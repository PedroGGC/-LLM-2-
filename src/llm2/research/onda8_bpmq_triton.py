"""Onda 8 (H3) — BPMQ-4/2: Bit-Plane Split Packed Triton GEMV Kernels for Exact BP-SSD.

Physical layout (group_size=128, zero register spilling on sm_75):
  - P_hi (2.25 bpw): s0_u8, s1_u8 ([N, K//8] uint8, 8 weights/byte) + a0, a1 ([N, K//128] fp16)
  - P_lo (2.25 bpw): s2_u8, s3_u8 ([N, K//8] uint8, 8 weights/byte) + a2, a3 ([N, K//128] fp16)
  - Exact additive decomposition: W_2b = a0*S0 + a1*S1; W_4b = W_2b + a2*S2 + a3*S3, S_b in {-1, +1}.

Kernels provided (pure GEMV without Hadamard, apples-to-apples with triton_quarot.quarot_int4_linear):
  - bpmq_gemv_2b (B=1): reads ONLY P_hi (2.25 bpw), supports u8 and u32 vectorized loads + tile sweep.
  - bpmq_gemv_4b_b1 (B=1): reads P_hi + P_lo (4.50 bpw) for direct 4-bit baseline.
  - bpmq_verify_4b_b5 (B=5): reads P_hi + P_lo ONCE from DRAM for all 5 parallel BP-SSD verify vectors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


@dataclass
class BPMQPackedWeight:
    out_features: int
    in_features: int
    group_size: int
    s0_u8: torch.Tensor
    s1_u8: torch.Tensor
    s2_u8: torch.Tensor
    s3_u8: torch.Tensor
    a0: torch.Tensor
    a1: torch.Tensor
    a2: torch.Tensor
    a3: torch.Tensor

    def to(self, device: torch.device) -> BPMQPackedWeight:
        return BPMQPackedWeight(
            out_features=self.out_features,
            in_features=self.in_features,
            group_size=self.group_size,
            s0_u8=self.s0_u8.to(device).contiguous(),
            s1_u8=self.s1_u8.to(device).contiguous(),
            s2_u8=self.s2_u8.to(device).contiguous(),
            s3_u8=self.s3_u8.to(device).contiguous(),
            a0=self.a0.to(device).contiguous(),
            a1=self.a1.to(device).contiguous(),
            a2=self.a2.to(device).contiguous(),
            a3=self.a3.to(device).contiguous(),
        )

    def p_hi_bytes(self) -> int:
        return int(
            self.s0_u8.numel()
            + self.s1_u8.numel()
            + (self.a0.numel() + self.a1.numel()) * self.a0.element_size()
        )

    def p_lo_bytes(self) -> int:
        return int(
            self.s2_u8.numel()
            + self.s3_u8.numel()
            + (self.a2.numel() + self.a3.numel()) * self.a2.element_size()
        )

    def bpw_hi(self) -> float:
        return (self.p_hi_bytes() * 8.0) / float(self.out_features * self.in_features)

    def bpw_total(self) -> float:
        return ((self.p_hi_bytes() + self.p_lo_bytes()) * 8.0) / float(self.out_features * self.in_features)


def _pack_signs_to_u8(signs_pm1: torch.Tensor) -> torch.Tensor:
    """Pack [N, K] tensor in {-1, +1} into [N, K//8] uint8 (little-endian bit j = col k*8 + j)."""
    n, k = signs_pm1.shape
    bits = (signs_pm1 > 0).to(torch.uint8).view(n, k // 8, 8)
    shifts = torch.arange(8, device=signs_pm1.device, dtype=torch.uint8)
    return (bits << shifts).sum(dim=-1, dtype=torch.uint8).contiguous()


def _unpack_u8_to_signs(packed_u8: torch.Tensor) -> torch.Tensor:
    """Unpack [N, K//8] uint8 back to [N, K] float32 in {-1.0, +1.0}."""
    shifts = torch.arange(8, device=packed_u8.device, dtype=torch.uint8)
    bits = ((packed_u8.unsqueeze(-1) >> shifts) & 1).to(torch.float32)
    return (bits * 2.0 - 1.0).flatten(-2)


def pack_signed_bitplanes(weight: torch.Tensor, *, group_size: int = 128) -> BPMQPackedWeight:
    """Residual 4-plane signed decomposition W ~= sum_{b=0..3} a_b * S_b, packed into P_hi & P_lo."""
    w = weight.detach().to(torch.float32)
    n, k = w.shape
    if k % group_size != 0 or group_size % 32 != 0:
        raise ValueError(f"K={k} must be divisible by group_size={group_size} (multiple of 32)")
    n_groups = k // group_size
    res = w.view(n, n_groups, group_size).clone()

    planes_u8: list[torch.Tensor] = []
    scales: list[torch.Tensor] = []
    for _ in range(4):
        s = torch.where(res >= 0.0, 1.0, -1.0)
        a = res.abs().mean(dim=-1).to(torch.float16)
        res = res - s * a.float().unsqueeze(-1)
        planes_u8.append(_pack_signs_to_u8(s.view(n, k)))
        scales.append(a.contiguous())

    return BPMQPackedWeight(
        out_features=n,
        in_features=k,
        group_size=group_size,
        s0_u8=planes_u8[0],
        s1_u8=planes_u8[1],
        s2_u8=planes_u8[2],
        s3_u8=planes_u8[3],
        a0=scales[0],
        a1=scales[1],
        a2=scales[2],
        a3=scales[3],
    )


def dequantize_bpmq(pw: BPMQPackedWeight, *, n_planes: int = 4) -> torch.Tensor:
    """Exact FP32 reconstruction of 2-bit (P_hi) or 4-bit (P_hi + P_lo) weight matrix."""
    n, k, g = pw.out_features, pw.in_features, pw.group_size
    ng = k // g
    pairs = [(pw.s0_u8, pw.a0), (pw.s1_u8, pw.a1), (pw.s2_u8, pw.a2), (pw.s3_u8, pw.a3)][:n_planes]
    out = torch.zeros((n, ng, g), device=pw.s0_u8.device, dtype=torch.float32)
    for su8, a in pairs:
        s = _unpack_u8_to_signs(su8).view(n, ng, g)
        out = out + s * a.float().unsqueeze(-1)
    return out.view(n, k)


def bpmq_reference_linear(x: torch.Tensor, pw: BPMQPackedWeight, *, n_planes: int = 4) -> torch.Tensor:
    w = dequantize_bpmq(pw, n_planes=n_planes).to(dtype=x.dtype)
    return torch.nn.functional.linear(x, w)


if HAS_TRITON:

    @triton.jit
    def _bpmq_2b_u8_kernel(
        x_ptr,
        s0_ptr,
        s1_ptr,
        a0_ptr,
        a1_ptr,
        out_ptr,
        N: tl.constexpr,
        K: tl.constexpr,
        G: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Low-register 2-bit P_hi GEMV (B=1): unpacks 1 bit-slice at a time -> zero spilling on sm_75."""
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        n_groups: tl.constexpr = K // G
        k_bytes: tl.constexpr = K // 8
        g_bytes: tl.constexpr = G // 8
        groups_per_tile: tl.constexpr = BLOCK_K // G

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        offs_b_local = tl.arange(0, g_bytes)

        for g0 in range(0, n_groups, groups_per_tile):
            for gs in tl.static_range(0, groups_per_tile):
                g_idx = g0 + gs
                offs_b = g_idx * g_bytes + offs_b_local
                b0 = tl.load(
                    s0_ptr + offs_n[:, None] * k_bytes + offs_b[None, :],
                    mask=mask_n[:, None],
                    other=0,
                    eviction_policy="evict_first",
                )
                b1 = tl.load(
                    s1_ptr + offs_n[:, None] * k_bytes + offs_b[None, :],
                    mask=mask_n[:, None],
                    other=0,
                    eviction_policy="evict_first",
                )
                sc0 = tl.load(
                    a0_ptr + offs_n * n_groups + g_idx, mask=mask_n, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
                sc1 = tl.load(
                    a1_ptr + offs_n * n_groups + g_idx, mask=mask_n, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)

                dot0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
                dot1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
                base_x = g_idx * G + offs_b_local * 8
                for bit in tl.static_range(0, 8):
                    xb = tl.load(x_ptr + base_x + bit, eviction_policy="evict_last").to(tl.float32)
                    m0 = ((b0 >> bit) & 1).to(tl.float32) * 2.0 - 1.0
                    m1 = ((b1 >> bit) & 1).to(tl.float32) * 2.0 - 1.0
                    dot0 += tl.sum(m0 * xb[None, :], axis=1)
                    dot1 += tl.sum(m1 * xb[None, :], axis=1)
                acc += dot0 * sc0 + dot1 * sc1

        tl.store(out_ptr + offs_n, acc, mask=mask_n)

    @triton.jit
    def _bpmq_2b_u32_kernel(
        x_ptr,
        s0_i32_ptr,
        s1_i32_ptr,
        a0_ptr,
        a1_ptr,
        out_ptr,
        N: tl.constexpr,
        K: tl.constexpr,
        G: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Vectorized 32-bit ld.global.u32 P_hi GEMV (B=1): 4 bytes/thread coalesced loads on sm_75."""
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        n_groups: tl.constexpr = K // G
        k_words: tl.constexpr = K // 32
        g_words: tl.constexpr = G // 32
        groups_per_tile: tl.constexpr = BLOCK_K // G

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        offs_w_local = tl.arange(0, g_words)

        for g0 in range(0, n_groups, groups_per_tile):
            for gs in tl.static_range(0, groups_per_tile):
                g_idx = g0 + gs
                offs_w = g_idx * g_words + offs_w_local
                w0 = tl.load(
                    s0_i32_ptr + offs_n[:, None] * k_words + offs_w[None, :],
                    mask=mask_n[:, None],
                    other=0,
                    eviction_policy="evict_first",
                )
                w1 = tl.load(
                    s1_i32_ptr + offs_n[:, None] * k_words + offs_w[None, :],
                    mask=mask_n[:, None],
                    other=0,
                    eviction_policy="evict_first",
                )
                sc0 = tl.load(
                    a0_ptr + offs_n * n_groups + g_idx, mask=mask_n, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
                sc1 = tl.load(
                    a1_ptr + offs_n * n_groups + g_idx, mask=mask_n, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)

                dot0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
                dot1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
                base_x = g_idx * G + offs_w_local * 32
                for bit in tl.static_range(0, 32):
                    xb = tl.load(x_ptr + base_x + bit, eviction_policy="evict_last").to(tl.float32)
                    m0 = ((w0 >> bit) & 1).to(tl.float32) * 2.0 - 1.0
                    m1 = ((w1 >> bit) & 1).to(tl.float32) * 2.0 - 1.0
                    dot0 += tl.sum(m0 * xb[None, :], axis=1)
                    dot1 += tl.sum(m1 * xb[None, :], axis=1)
                acc += dot0 * sc0 + dot1 * sc1

        tl.store(out_ptr + offs_n, acc, mask=mask_n)

    @triton.jit
    def _bpmq_4b_b1_u8_kernel(
        x_ptr,
        s0_ptr,
        s1_ptr,
        s2_ptr,
        s3_ptr,
        a0_ptr,
        a1_ptr,
        a2_ptr,
        a3_ptr,
        out_ptr,
        N: tl.constexpr,
        K: tl.constexpr,
        G: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Direct 4-bit (P_hi + P_lo) GEMV (B=1) for baseline comparison."""
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        n_groups: tl.constexpr = K // G
        k_bytes: tl.constexpr = K // 8
        g_bytes: tl.constexpr = G // 8
        groups_per_tile: tl.constexpr = BLOCK_K // G

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        offs_b_local = tl.arange(0, g_bytes)

        for g0 in range(0, n_groups, groups_per_tile):
            for gs in tl.static_range(0, groups_per_tile):
                g_idx = g0 + gs
                offs_b = g_idx * g_bytes + offs_b_local
                b0 = tl.load(s0_ptr + offs_n[:, None] * k_bytes + offs_b[None, :], mask=mask_n[:, None], other=0, eviction_policy="evict_first")
                b1 = tl.load(s1_ptr + offs_n[:, None] * k_bytes + offs_b[None, :], mask=mask_n[:, None], other=0, eviction_policy="evict_first")
                b2 = tl.load(s2_ptr + offs_n[:, None] * k_bytes + offs_b[None, :], mask=mask_n[:, None], other=0, eviction_policy="evict_first")
                b3 = tl.load(s3_ptr + offs_n[:, None] * k_bytes + offs_b[None, :], mask=mask_n[:, None], other=0, eviction_policy="evict_first")
                sc0 = tl.load(a0_ptr + offs_n * n_groups + g_idx, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)
                sc1 = tl.load(a1_ptr + offs_n * n_groups + g_idx, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)
                sc2 = tl.load(a2_ptr + offs_n * n_groups + g_idx, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)
                sc3 = tl.load(a3_ptr + offs_n * n_groups + g_idx, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)

                d0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
                d1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
                d2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
                d3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
                base_x = g_idx * G + offs_b_local * 8
                for bit in tl.static_range(0, 8):
                    xb = tl.load(x_ptr + base_x + bit, eviction_policy="evict_last").to(tl.float32)
                    d0 += tl.sum((((b0 >> bit) & 1).to(tl.float32) * 2.0 - 1.0) * xb[None, :], axis=1)
                    d1 += tl.sum((((b1 >> bit) & 1).to(tl.float32) * 2.0 - 1.0) * xb[None, :], axis=1)
                    d2 += tl.sum((((b2 >> bit) & 1).to(tl.float32) * 2.0 - 1.0) * xb[None, :], axis=1)
                    d3 += tl.sum((((b3 >> bit) & 1).to(tl.float32) * 2.0 - 1.0) * xb[None, :], axis=1)
                acc += d0 * sc0 + d1 * sc1 + d2 * sc2 + d3 * sc3

        tl.store(out_ptr + offs_n, acc, mask=mask_n)

    @triton.jit
    def _bpmq_4b_verify_b5_u8_kernel(
        x_ptr,
        s0_ptr,
        s1_ptr,
        s2_ptr,
        s3_ptr,
        a0_ptr,
        a1_ptr,
        a2_ptr,
        a3_ptr,
        out_ptr,
        N: tl.constexpr,
        K: tl.constexpr,
        G: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Parallel BP-SSD verify kernel (B=5): reads P_hi + P_lo ONCE from DRAM for all 5 tokens."""
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        n_groups: tl.constexpr = K // G
        k_bytes: tl.constexpr = K // 8
        g_bytes: tl.constexpr = G // 8

        acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc4 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        offs_b_local = tl.arange(0, g_bytes)

        for g_idx in range(0, n_groups):
            offs_b = g_idx * g_bytes + offs_b_local
            b0 = tl.load(s0_ptr + offs_n[:, None] * k_bytes + offs_b[None, :], mask=mask_n[:, None], other=0, eviction_policy="evict_first")
            b1 = tl.load(s1_ptr + offs_n[:, None] * k_bytes + offs_b[None, :], mask=mask_n[:, None], other=0, eviction_policy="evict_first")
            b2 = tl.load(s2_ptr + offs_n[:, None] * k_bytes + offs_b[None, :], mask=mask_n[:, None], other=0, eviction_policy="evict_first")
            b3 = tl.load(s3_ptr + offs_n[:, None] * k_bytes + offs_b[None, :], mask=mask_n[:, None], other=0, eviction_policy="evict_first")
            sc0 = tl.load(a0_ptr + offs_n * n_groups + g_idx, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)[:, None]
            sc1 = tl.load(a1_ptr + offs_n * n_groups + g_idx, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)[:, None]
            sc2 = tl.load(a2_ptr + offs_n * n_groups + g_idx, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)[:, None]
            sc3 = tl.load(a3_ptr + offs_n * n_groups + g_idx, mask=mask_n, other=0.0, eviction_policy="evict_first").to(tl.float32)[:, None]

            base_x = g_idx * G + offs_b_local * 8
            for bit in tl.static_range(0, 8):
                # Reconstruct exact 4-bit weight slice [BLOCK_N, 16] once and dot with all 5 input vectors!
                w_sl = (
                    (((b0 >> bit) & 1).to(tl.float32) * 2.0 - 1.0) * sc0
                    + (((b1 >> bit) & 1).to(tl.float32) * 2.0 - 1.0) * sc1
                    + (((b2 >> bit) & 1).to(tl.float32) * 2.0 - 1.0) * sc2
                    + (((b3 >> bit) & 1).to(tl.float32) * 2.0 - 1.0) * sc3
                )
                col = base_x + bit
                x0 = tl.load(x_ptr + 0 * K + col, eviction_policy="evict_last").to(tl.float32)
                x1 = tl.load(x_ptr + 1 * K + col, eviction_policy="evict_last").to(tl.float32)
                x2 = tl.load(x_ptr + 2 * K + col, eviction_policy="evict_last").to(tl.float32)
                x3 = tl.load(x_ptr + 3 * K + col, eviction_policy="evict_last").to(tl.float32)
                x4 = tl.load(x_ptr + 4 * K + col, eviction_policy="evict_last").to(tl.float32)
                acc0 += tl.sum(w_sl * x0[None, :], axis=1)
                acc1 += tl.sum(w_sl * x1[None, :], axis=1)
                acc2 += tl.sum(w_sl * x2[None, :], axis=1)
                acc3 += tl.sum(w_sl * x3[None, :], axis=1)
                acc4 += tl.sum(w_sl * x4[None, :], axis=1)

        tl.store(out_ptr + 0 * N + offs_n, acc0, mask=mask_n)
        tl.store(out_ptr + 1 * N + offs_n, acc1, mask=mask_n)
        tl.store(out_ptr + 2 * N + offs_n, acc2, mask=mask_n)
        tl.store(out_ptr + 3 * N + offs_n, acc3, mask=mask_n)
        tl.store(out_ptr + 4 * N + offs_n, acc4, mask=mask_n)


def extract_compiled_reg_stats(compiled_kernel: Any) -> dict[str, int | None]:
    """Read exact n_regs and n_spills from a Triton CompiledKernel object."""
    n_regs = getattr(compiled_kernel, "n_regs", None)
    n_spills = getattr(compiled_kernel, "n_spills", None)
    if n_regs is None and hasattr(compiled_kernel, "metadata"):
        n_regs = getattr(compiled_kernel.metadata, "n_regs", None)
    if n_spills is None and hasattr(compiled_kernel, "metadata"):
        n_spills = getattr(compiled_kernel.metadata, "n_spills", None)
    return {
        "n_regs": int(n_regs) if n_regs is not None else None,
        "n_spills": int(n_spills) if n_spills is not None else None,
    }


def bpmq_gemv_2b(
    x: torch.Tensor,
    pw: BPMQPackedWeight,
    *,
    mode: str = "u8",
    block_n: int = 8,
    block_k: int = 128,
    num_warps: int = 4,
    return_compiled: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, Any]:
    if not (HAS_TRITON and x.is_cuda):
        out = bpmq_reference_linear(x, pw, n_planes=2)
        return (out, None) if return_compiled else out
    x_c = x.reshape(1, pw.in_features).contiguous()
    out = torch.empty((1, pw.out_features), device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(pw.out_features, block_n),)
    with torch.cuda.device(x.device):
        if mode == "u32":
            compiled = _bpmq_2b_u32_kernel[grid](
                x_c,
                pw.s0_u8.view(torch.int32),
                pw.s1_u8.view(torch.int32),
                pw.a0,
                pw.a1,
                out,
                N=pw.out_features,
                K=pw.in_features,
                G=pw.group_size,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=num_warps,
            )
        else:
            compiled = _bpmq_2b_u8_kernel[grid](
                x_c,
                pw.s0_u8,
                pw.s1_u8,
                pw.a0,
                pw.a1,
                out,
                N=pw.out_features,
                K=pw.in_features,
                G=pw.group_size,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=num_warps,
            )
    out = out.reshape(*x.shape[:-1], pw.out_features)
    return (out, compiled) if return_compiled else out


def bpmq_gemv_4b_b1(
    x: torch.Tensor,
    pw: BPMQPackedWeight,
    *,
    block_n: int = 8,
    block_k: int = 128,
    num_warps: int = 4,
    return_compiled: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, Any]:
    if not (HAS_TRITON and x.is_cuda):
        out = bpmq_reference_linear(x, pw, n_planes=4)
        return (out, None) if return_compiled else out
    x_c = x.reshape(1, pw.in_features).contiguous()
    out = torch.empty((1, pw.out_features), device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(pw.out_features, block_n),)
    with torch.cuda.device(x.device):
        compiled = _bpmq_4b_b1_u8_kernel[grid](
            x_c,
            pw.s0_u8,
            pw.s1_u8,
            pw.s2_u8,
            pw.s3_u8,
            pw.a0,
            pw.a1,
            pw.a2,
            pw.a3,
            out,
            N=pw.out_features,
            K=pw.in_features,
            G=pw.group_size,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=num_warps,
        )
    out = out.reshape(*x.shape[:-1], pw.out_features)
    return (out, compiled) if return_compiled else out


def bpmq_verify_4b_b5(
    x: torch.Tensor,
    pw: BPMQPackedWeight,
    *,
    block_n: int = 8,
    num_warps: int = 4,
    return_compiled: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, Any]:
    """Parallel verify pass for exactly B=5 vectors (K=4 draft + 1 anchor) reading weights once."""
    if x.shape[0] != 5:
        raise ValueError(f"bpmq_verify_4b_b5 expects B=5, got {x.shape}")
    if not (HAS_TRITON and x.is_cuda):
        out = bpmq_reference_linear(x, pw, n_planes=4)
        return (out, None) if return_compiled else out
    x_c = x.reshape(5, pw.in_features).contiguous()
    out = torch.empty((5, pw.out_features), device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(pw.out_features, block_n),)
    with torch.cuda.device(x.device):
        compiled = _bpmq_4b_verify_b5_u8_kernel[grid](
            x_c,
            pw.s0_u8,
            pw.s1_u8,
            pw.s2_u8,
            pw.s3_u8,
            pw.a0,
            pw.a1,
            pw.a2,
            pw.a3,
            out,
            N=pw.out_features,
            K=pw.in_features,
            G=pw.group_size,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
    return (out, compiled) if return_compiled else out


__all__ = [
    "BPMQPackedWeight",
    "HAS_TRITON",
    "bpmq_gemv_2b",
    "bpmq_gemv_4b_b1",
    "bpmq_reference_linear",
    "bpmq_verify_4b_b5",
    "dequantize_bpmq",
    "extract_compiled_reg_stats",
    "pack_signed_bitplanes",
]
