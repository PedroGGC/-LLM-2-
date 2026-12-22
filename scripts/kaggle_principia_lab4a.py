"""Principia Lumina — Onda 5 (Lab 4A): Sub-2-Bit QAT, SinkLoop, DEQ/Ying-Buzu, RG-Flow, Trop, K-FFT.

Tests all 8 Onda 5 theories on Tesla T4 (FP32 RoPE/RMSNorm/STE/loss + FP16 AMP):
  1. T3:        Matryoshka Bit-Plane QAT (1/2/4-bit) + Morpho-Cheby K=2 (BP-SSD alpha & EA-BP curve)
  2. T11:       GB-Basis (Learned Givens-Butterfly vs Hadamard-64 & Raw STE on real Qwen2.5-0.5B 2b/3b)
  3. T36:       VIB-Bits (KL bottleneck beta sweep + 2-bit activation quantization resilience)
  4. T39:       SinkLoop-Morpho (4-token full-depth sink vs shallow 2-step prefill on looped model)
  5. T20+T48b:  DEQ-Anderson (m=2) vs Ying-Buzu (Secant) on SharedRecursiveCore (K=6 vs K=3)
  6. T18:       RG-Flow-LM (causal entropy-based coarsening vs stride-2 & dense iso-wallclock)
  7. T10 + T37: Trop-Branch (25% Max-Plus FFN) & K-FFT-Linear (Kaleidoscope + CUDA B=1 d=1024 bench)

Saves atomic JSON incrementally to /kaggle/working/principia_lab4a_report.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from llm2.research.principia_lab2b import MorphoChebyFusedBank, MorphoChebyFusedLinear  # noqa: E402
from llm2.research.principia_lab4a import (  # noqa: E402
    GivensButterflyRotation,
    HybridTropicalFFN,
    KaleidoscopeLinear,
    MatryoshkaMorphoLinear,
    VIBBottleneck,
    anderson_step_m2,
    quantize_activation_2bit_ste,
    quantize_signed_residual_ste,
    ying_buzu_secant_step,
)
from llm2.research.principia_primitives import RMSNormFP32  # noqa: E402

OUT_REPORT = Path("/kaggle/working/principia_lab4a_report.json")


def save_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# RoPE Attention & Shared ByteLM Helpers (FP32 RoPE + RMSNorm)
# ---------------------------------------------------------------------------


def apply_rope_fp32(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: [B, H, T, D]
    bsz, n_heads, seqlen, d = q.shape
    half = d // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half))
    pos = torch.arange(seqlen, device=q.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, half]
    c = torch.cos(freqs)[None, None, :, :]
    s = torch.sin(freqs)[None, None, :, :]

    def _rot(t: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        t1, t2 = tf[..., 0::2], tf[..., 1::2]
        out = torch.empty_like(tf)
        out[..., 0::2] = t1 * c - t2 * s
        out[..., 1::2] = t1 * s + t2 * c
        return out.to(t.dtype)

    return _rot(q), _rot(k)


class RoPEAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope_fp32(q, k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).contiguous().view(b, t, d))


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.g = nn.Linear(dim, hidden, bias=False)
        self.u = nn.Linear(dim, hidden, bias=False)
        self.d = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.d(F.silu(self.g(x)) * self.u(x))


def load_wikitext_bytes(smoke: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if smoke:
        g = torch.Generator().manual_seed(42)
        return torch.randint(32, 122, (4096,), dtype=torch.uint8, generator=g), torch.randint(32, 122, (1024,), dtype=torch.uint8, generator=g)
    from datasets import load_dataset  # type: ignore

    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:80000]")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    tr_b = "\n".join(x for x in ds_tr["text"] if x).encode("utf-8")
    va_b = "\n".join(x for x in ds_va["text"] if x).encode("utf-8")
    return torch.tensor(list(tr_b), dtype=torch.uint8), torch.tensor(list(va_b), dtype=torch.uint8)


# ---------------------------------------------------------------------------
# Block 1: T3 — Matryoshka Bit-Plane QAT (1/2/4-bit) + Morpho-Cheby K=2
# ---------------------------------------------------------------------------


class MatryoshkaMorphoLM(nn.Module):
    def __init__(self, dim: int, n_layers: int, n_heads: int, hidden: int, *, use_qat: bool = True) -> None:
        super().__init__()
        self.embed = nn.Embedding(256, dim)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)
        self.n1 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.n2 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.attns = nn.ModuleList([RoPEAttention(dim, n_heads) for _ in range(n_layers)])
        self.banks = nn.ModuleDict(
            {
                "g": MorphoChebyFusedBank(dim, hidden, order=2),
                "u": MorphoChebyFusedBank(dim, hidden, order=2),
                "d": MorphoChebyFusedBank(hidden, dim, order=2),
            }
        )
        cls = MatryoshkaMorphoLinear if use_qat else MorphoChebyFusedLinear
        self.ffns = nn.ModuleList()
        self.qat_layers: list[MatryoshkaMorphoLinear] = []
        for l_idx in range(n_layers):
            z = -1.0 + 2.0 * l_idx / max(1, n_layers - 1)
            g, u, d = cls(self.banks["g"], z), cls(self.banks["u"], z), cls(self.banks["d"], z)
            if use_qat:
                self.qat_layers.extend([g, u, d])  # type: ignore[arg-type]
            self.ffns.append(nn.ModuleList([g, u, d]))
        self.final_norm = RMSNormFP32(dim)
        self.lm_head = nn.Linear(dim, 256, bias=False)
        self.lm_head.weight = self.embed.weight

    def set_planes(self, k: int) -> None:
        for lyr in self.qat_layers:
            lyr.active_planes = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        for n1, att, n2, ffn in zip(self.n1, self.attns, self.n2, self.ffns):
            h = h + att(n1(h))
            xn = n2(h)
            g, u, d = ffn
            h = h + d(F.silu(g(xn)) * u(xn))
        return self.lm_head(self.final_norm(h))


def run_block1_t3_matryoshka(device: torch.device, tr_b: torch.Tensor, va_b: torch.Tensor, *, smoke: bool) -> dict[str, Any]:
    print("\n=== Block 1: T3 Matryoshka Bit-Plane QAT (1/2/4-bit) + Morpho-Cheby K=2 ===", flush=True)
    dim = 64 if smoke else 384
    n_layers = 2 if smoke else 8
    n_heads = 4 if smoke else 6
    hidden = 128 if smoke else 1024
    seq_len = 32 if smoke else 256
    bsz = 8 if smoke else 32
    steps = 12 if smoke else 650
    use_amp = device.type == "cuda"

    seed_all(42)
    m = MatryoshkaMorphoLM(dim, n_layers, n_heads, hidden, use_qat=True).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    t0 = time.perf_counter()
    max_start = len(tr_b) - seq_len - 1
    m.train()
    for _ in range(steps):
        starts = torch.randint(0, max_start, (bsz,))
        batch = torch.stack([tr_b[s : s + seq_len + 1] for s in starts]).long().to(device)
        inp, tgt = batch[:, :-1], batch[:, 1:]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            m.set_planes(4)
            l4 = F.cross_entropy(m(inp).float().reshape(-1, 256), tgt.reshape(-1))
            m.set_planes(2)
            l2 = F.cross_entropy(m(inp).float().reshape(-1, 256), tgt.reshape(-1))
            m.set_planes(1)
            l1 = F.cross_entropy(m(inp).float().reshape(-1, 256), tgt.reshape(-1))
            loss = 0.5 * l4 + 0.3 * l2 + 0.2 * l1
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    m.eval()
    n_eval = 4 if smoke else 24
    logits_by_k: dict[int, list[torch.Tensor]] = {1: [], 2: [], 4: []}
    bpb_by_k: dict[str, float] = {}
    with torch.no_grad():
        for k in (1, 2, 4):
            m.set_planes(k)
            losses = []
            for i in range(n_eval):
                s = (i * seq_len) % max(1, len(va_b) - seq_len - 1)
                chunk = va_b[s : s + seq_len + 1].long().unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lg = m(chunk[:, :-1]).float()
                    losses.append(float(F.cross_entropy(lg.reshape(-1, 256), chunk[:, 1:].reshape(-1)).item()))
                    logits_by_k[k].append(lg.cpu())
            bpb_by_k[f"{k}bit_bpb"] = round((sum(losses) / len(losses)) / math.log(2.0), 4)

    lg2 = torch.cat(logits_by_k[2], dim=0)
    lg4 = torch.cat(logits_by_k[4], dim=0)
    p2, p4 = F.softmax(lg2, dim=-1), F.softmax(lg4, dim=-1)
    alpha_stoch = float(torch.minimum(p2, p4).sum(dim=-1).mean().item())
    top1_2, top1_4 = lg2.argmax(dim=-1), lg4.argmax(dim=-1)
    alpha_greedy = float((top1_2 == top1_4).float().mean().item())
    k_draft = 4
    exp_toks = (1.0 - alpha_stoch ** (k_draft + 1)) / max(1e-6, 1.0 - alpha_stoch)
    # Full bit accounting: each plane = 1.0 bit + 0.25 bpw FP16 scale (group_size=64) = 1.25 bpw/plane
    eff_bpw_4b = 4.0 * 1.25
    eff_bpw_bpssd = (2.0 * 1.25 * k_draft + 2.0 * 1.25) / exp_toks
    bw_speedup = eff_bpw_4b / eff_bpw_bpssd

    # EA-BP margin sweep (with full +0.25 bpw/plane scale accounting!)
    top2 = torch.topk(lg2, k=2, dim=-1).values
    margin2 = top2[..., 0] - top2[..., 1]
    eabp = []
    for tau in (0.5, 1.0, 2.0, 3.0):
        stay = margin2 >= tau
        frac = float(stay.float().mean().item())
        match = float((torch.where(stay, top1_2, top1_4) == top1_4).float().mean().item())
        eabp.append(
            {
                "tau": tau,
                "stay_2bit_pct": round(100.0 * frac, 2),
                "eff_bpw_with_scales": round(frac * 2.5 + (1.0 - frac) * 5.0, 3),
                "match_4bit_pct": round(100.0 * match, 2),
            }
        )

    res = {
        "params": sum(p.numel() for p in m.parameters()),
        "train_sec": round(dt, 2),
        **bpb_by_k,
        "alpha_stoch_2b_to_4b": round(alpha_stoch, 4),
        "alpha_greedy_2b_to_4b": round(alpha_greedy, 4),
        "bp_ssd_expected_toks_k4": round(exp_toks, 3),
        "bp_ssd_bw_speedup_vs_4b": round(bw_speedup, 3),
        "ea_bp_sweep": eabp,
    }
    print(f"[Block 1 T3] {json.dumps(res)}", flush=True)
    del m, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------------------
# Block 2: T11 — GB-Basis (Learned Givens-Butterfly vs Hadamard-64 on Qwen2.5-0.5B)
# ---------------------------------------------------------------------------


def run_block2_t11_gb_basis(device: torch.device, *, smoke: bool) -> dict[str, Any]:
    print("\n=== Block 2: T11 GB-Basis (Learned Givens-Butterfly vs Hadamard-64 in 2-bit / 3-bit) ===", flush=True)
    if smoke:
        weights = [torch.randn(128, 128, device=device) for _ in range(4)]
        # Inject realistic outlier channels
        for w in weights:
            w[:, 0] *= 8.0
            w[:, 7] *= 6.0
    else:
        from transformers import AutoModelForCausalLM  # type: ignore

        token = os.environ.get("HF_TOKEN") or None
        model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", torch_dtype=torch.float16, token=token).eval()
        # Sample 12 real MLP/Attention projection matrices across depth
        weights = []
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and "lm_head" not in name and mod.in_features % 64 == 0:
                if any(k in name for k in ("layers.0.", "layers.6.", "layers.12.", "layers.18.", "layers.23.")) and "down_proj" in name:
                    weights.append(mod.weight.detach().float().to(device))
        del model
        gc.collect()

    # Train shared Givens-Butterfly rotation Q(theta) minimizing kurtosis + 2-bit MSE
    gb = GivensButterflyRotation(block_size=64).to(device)
    opt = torch.optim.Adam(gb.parameters(), lr=5e-2)
    t0 = time.perf_counter()
    for _ in range(25 if smoke else 180):
        opt.zero_grad(set_to_none=True)
        loss = torch.tensor(0.0, device=device)
        for w in weights:
            # Subsample rows for fast calibration
            idx = torch.randint(0, w.size(0), (min(256, w.size(0)),), device=device)
            ws = w[idx]
            rot = gb(ws)
            kurt = (rot.pow(4).mean() / (rot.pow(2).mean().clamp_min(1e-6).pow(2)))
            # Quantize in rotated basis & invert
            q_rot = quantize_signed_residual_ste(rot, n_planes=2, group_size=64, use_hadamard=False)
            rec = gb(q_rot, inverse=True)
            loss = loss + F.mse_loss(rec, ws) / ws.pow(2).mean().clamp_min(1e-6) + 0.01 * kurt
        loss.backward()
        opt.step()
    dt = time.perf_counter() - t0

    # Evaluate relative reconstruction MSE & kurtosis across all real weights for 2-bit and 3-bit
    out: dict[str, Any] = {"n_layers": len(weights), "calib_sec": round(dt, 2), "modes": {}}
    with torch.no_grad():
        for mode in ("raw_ste", "hadamard_64", "gb_basis_learned"):
            m_res: dict[str, float] = {}
            for bits in (2, 3):
                mses = []
                for w in weights:
                    if mode == "raw_ste":
                        rec = quantize_signed_residual_ste(w, n_planes=bits, group_size=64, use_hadamard=False)
                    elif mode == "hadamard_64":
                        rec = quantize_signed_residual_ste(w, n_planes=bits, group_size=64, use_hadamard=True)
                    else:
                        rot = gb(w)
                        q_rot = quantize_signed_residual_ste(rot, n_planes=bits, group_size=64, use_hadamard=False)
                        rec = gb(q_rot, inverse=True)
                    mses.append(float(F.mse_loss(rec, w).item() / max(1e-8, w.pow(2).mean().item())))
                m_res[f"{bits}bit_rel_mse"] = round(sum(mses) / len(mses), 5)
            out["modes"][mode] = m_res
    print(f"[Block 2 T11] {json.dumps(out)}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Block 3: T36 — VIB-Bits (KL Bottleneck & 2-Bit Activation Resilience)
# ---------------------------------------------------------------------------


class VIBByteLM(nn.Module):
    def __init__(self, dim: int, n_layers: int, n_heads: int, hidden: int, *, use_vib: bool = True) -> None:
        super().__init__()
        self.embed = nn.Embedding(256, dim)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)
        self.n1 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.attns = nn.ModuleList([RoPEAttention(dim, n_heads) for _ in range(n_layers)])
        self.n2 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.ffns = nn.ModuleList([SwiGLU(dim, hidden) for _ in range(n_layers)])
        self.vibs = nn.ModuleList([VIBBottleneck(dim) if use_vib else nn.Identity() for _ in range(n_layers)])
        self.final_norm = RMSNormFP32(dim)
        self.lm_head = nn.Linear(dim, 256, bias=False)
        self.lm_head.weight = self.embed.weight
        self.quant_act_2bit: bool = False

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.embed(x)
        kl = torch.tensor(0.0, device=x.device)
        for n1, att, n2, ffn, vib in zip(self.n1, self.attns, self.n2, self.ffns, self.vibs):
            h = h + att(n1(h))
            h = h + ffn(n2(h))
            h = vib(h)
            if isinstance(vib, VIBBottleneck):
                kl = kl + vib.last_kl
            if self.quant_act_2bit:
                h = quantize_activation_2bit_ste(h, group_size=64)
        return self.lm_head(self.final_norm(h)), kl


def run_block3_t36_vib(device: torch.device, tr_b: torch.Tensor, va_b: torch.Tensor, *, smoke: bool) -> dict[str, Any]:
    print("\n=== Block 3: T36 VIB-Bits (2-Bit Activation Quantization Resilience) ===", flush=True)
    dim = 64 if smoke else 256
    n_layers = 2 if smoke else 6
    n_heads = 4
    hidden = 128 if smoke else 768
    seq_len = 32 if smoke else 256
    bsz = 8 if smoke else 32
    steps = 12 if smoke else 450
    use_amp = device.type == "cuda"

    out: dict[str, Any] = {}
    for beta in (0.0, 1e-4, 1e-3):
        seed_all(42)
        m = VIBByteLM(dim, n_layers, n_heads, hidden, use_vib=(beta > 0)).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        max_start = len(tr_b) - seq_len - 1
        m.train()
        for _ in range(steps):
            starts = torch.randint(0, max_start, (bsz,))
            batch = torch.stack([tr_b[s : s + seq_len + 1] for s in starts]).long().to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                lg, kl = m(batch[:, :-1])
                loss = F.cross_entropy(lg.float().reshape(-1, 256), batch[:, 1:].reshape(-1)) + beta * kl
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        m.eval()
        bpbs = {}
        with torch.no_grad():
            for q2 in (False, True):
                m.quant_act_2bit = q2
                ls = []
                for i in range(4 if smoke else 20):
                    s = (i * seq_len) % max(1, len(va_b) - seq_len - 1)
                    ch = va_b[s : s + seq_len + 1].long().unsqueeze(0).to(device)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        lg, _ = m(ch[:, :-1])
                        ls.append(float(F.cross_entropy(lg.float().reshape(-1, 256), ch[:, 1:].reshape(-1)).item()))
                bpbs["q2_bpb" if q2 else "fp16_bpb"] = round((sum(ls) / len(ls)) / math.log(2.0), 4)
        bpbs["q2_degradation_bpb"] = round(bpbs["q2_bpb"] - bpbs["fp16_bpb"], 4)
        out[f"beta_{beta}"] = bpbs
        print(f"[Block 3 T36] beta={beta} -> {json.dumps(bpbs)}", flush=True)
        del m, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Block 4 & 5: T39 (SinkLoop) & T20+T48b (DEQ-Anderson vs Ying-Buzu)
# ---------------------------------------------------------------------------


class LoopedCoreLM(nn.Module):
    def __init__(self, dim: int, n_heads: int, hidden: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(256, dim)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)
        self.n1 = RMSNormFP32(dim)
        self.attn = RoPEAttention(dim, n_heads)
        self.n2 = RMSNormFP32(dim)
        self.ffn = SwiGLU(dim, hidden)
        self.sink_scale = nn.Parameter(torch.ones(dim))
        self.sink_shift = nn.Parameter(torch.zeros(dim))
        self.final_norm = RMSNormFP32(dim)
        self.lm_head = nn.Linear(dim, 256, bias=False)
        self.lm_head.weight = self.embed.weight

    def step_core(self, h: torch.Tensor) -> torch.Tensor:
        h = h + self.attn(self.n1(h))
        return h + self.ffn(self.n2(h))

    def forward(self, x: torch.Tensor, *, n_loops: int = 6, accel: str = "none", sinkloop_shallow: int = 0) -> torch.Tensor:
        h = self.embed(x)
        if sinkloop_shallow > 0:
            # T39: Keep first 4 sink tokens at full depth (n_loops), remaining tokens at shallow depth!
            h_full = h
            for _ in range(n_loops):
                h_full = self.step_core(h_full)
            h_sh = h
            for _ in range(sinkloop_shallow):
                h_sh = self.step_core(h_sh)
            # Combine 4 full-depth sink tokens (with scale-and-shift) + shallow tail
            sink = h_full[:, :4, :] * self.sink_scale.to(h.dtype) + self.sink_shift.to(h.dtype)
            h = torch.cat([sink, h_sh[:, 4:, :]], dim=1)
            return self.lm_head(self.final_norm(h))

        prev_x: torch.Tensor | None = None
        prev_f: torch.Tensor | None = None
        for it in range(n_loops):
            f_h = self.step_core(h)
            if accel == "anderson" and prev_x is not None and prev_f is not None and it >= 1:
                h_next = anderson_step_m2(prev_x, prev_f, h, f_h)
            elif accel == "ying_buzu" and prev_x is not None and prev_f is not None and it >= 1:
                h_next = ying_buzu_secant_step(prev_x, prev_f, h, f_h)
            else:
                h_next = f_h
            prev_x, prev_f = h, f_h
            h = h_next
        return self.lm_head(self.final_norm(h))


def run_block4_5_sinkloop_deq(device: torch.device, tr_b: torch.Tensor, va_b: torch.Tensor, *, smoke: bool) -> dict[str, Any]:
    print("\n=== Blocks 4 & 5: T39 (SinkLoop) & T20+T48b (DEQ-Anderson vs Ying-Buzu) ===", flush=True)
    dim = 64 if smoke else 256
    n_heads = 4
    hidden = 128 if smoke else 768
    seq_len = 32 if smoke else 256
    bsz = 8 if smoke else 32
    steps = 12 if smoke else 450
    use_amp = device.type == "cuda"

    res: dict[str, Any] = {}
    for name, n_loops, accel in (
        ("loop_k6_fixed", 6, "none"),
        ("loop_k3_fixed", 3, "none"),
        ("loop_k3_anderson", 3, "anderson"),
        ("loop_k3_ying_buzu", 3, "ying_buzu"),
    ):
        seed_all(42)
        m = LoopedCoreLM(dim, n_heads, hidden).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        max_start = len(tr_b) - seq_len - 1
        t0 = time.perf_counter()
        m.train()
        for _ in range(steps):
            starts = torch.randint(0, max_start, (bsz,))
            batch = torch.stack([tr_b[s : s + seq_len + 1] for s in starts]).long().to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                lg = m(batch[:, :-1], n_loops=n_loops, accel=accel)
                loss = F.cross_entropy(lg.float().reshape(-1, 256), batch[:, 1:].reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        dt = time.perf_counter() - t0
        m.eval()

        def _eval(loops: int, sl: int = 0) -> float:
            ls = []
            with torch.no_grad():
                for i in range(4 if smoke else 20):
                    s = (i * seq_len) % max(1, len(va_b) - seq_len - 1)
                    ch = va_b[s : s + seq_len + 1].long().unsqueeze(0).to(device)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        lg = m(ch[:, :-1], n_loops=loops, accel=accel, sinkloop_shallow=sl)
                        ls.append(float(F.cross_entropy(lg.float().reshape(-1, 256), ch[:, 1:].reshape(-1)).item()))
            return round((sum(ls) / len(ls)) / math.log(2.0), 4)

        entry: dict[str, Any] = {"val_bpb": _eval(n_loops), "train_sec": round(dt, 2)}
        if name == "loop_k6_fixed":
            # Evaluate T39 SinkLoop on the trained K=6 looped model!
            entry["t39_shallow2_bpb"] = _eval(2, sl=0)
            entry["t39_sinkloop_4tok_bpb"] = _eval(6, sl=2)
        res[name] = entry
        print(f"[Block 4/5] {name:18s} -> {json.dumps(entry)}", flush=True)
        del m, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------------------
# Block 6 & 7: T18 (RG-Flow), T10 (Trop-Branch) & T37 (K-FFT-Linear)
# ---------------------------------------------------------------------------


class GenericByteLM(nn.Module):
    def __init__(self, variant: str, dim: int, n_layers: int, n_heads: int, hidden: int) -> None:
        super().__init__()
        self.variant = variant
        self.embed = nn.Embedding(256, dim)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)
        self.n1 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.attns = nn.ModuleList([RoPEAttention(dim, n_heads) for _ in range(n_layers)])
        self.n2 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.ffns = nn.ModuleList()
        for _ in range(n_layers):
            if variant == "trop_branch":
                self.ffns.append(HybridTropicalFFN(dim, hidden))
            elif variant == "k_fft_linear":
                self.ffns.append(
                    nn.Sequential(
                        KaleidoscopeLinear(dim, hidden, n_blocks=2),
                        nn.SiLU(),
                        KaleidoscopeLinear(hidden, dim, n_blocks=2),
                    )
                )
            else:
                self.ffns.append(SwiGLU(dim, hidden))
        self.final_norm = RMSNormFP32(dim)
        self.lm_head = nn.Linear(dim, 256, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        n_l = len(self.attns)
        if self.variant in ("rg_stride2", "rg_flow_causal") and n_l >= 4:
            # Fine encoder (layer 0)
            h = h + self.attns[0](self.n1[0](h))
            h = h + self.ffns[0](self.n2[0](h))
            # Causal coarsening by 2x (even-odd causal pair merge: only looks at [t-1, t])
            b, t, d = h.shape
            h_prev = torch.cat([h[:, :1, :], h[:, :-1, :]], dim=1)
            if self.variant == "rg_stride2":
                h_coarse = 0.5 * (h[:, ::2, :] + h_prev[:, ::2, :])
            else:
                # Causal innovation-weighted coarsening (preserves high-delta tokens)
                delta_mag = (h - h_prev).norm(dim=-1, keepdim=True)
                w_cur = torch.sigmoid(delta_mag[:, ::2, :])
                h_coarse = w_cur * h[:, ::2, :] + (1.0 - w_cur) * h_prev[:, ::2, :]
            for idx in range(1, n_l - 1):
                h_coarse = h_coarse + self.attns[idx](self.n1[idx](h_coarse))
                h_coarse = h_coarse + self.ffns[idx](self.n2[idx](h_coarse))
            # Causal upsample (repeat_interleave -> zero future leakage, residual skip from fine h)
            h_up = h_coarse.repeat_interleave(2, dim=1)[:, :t, :]
            h = h + h_up
            h = h + self.attns[-1](self.n1[-1](h))
            h = h + self.ffns[-1](self.n2[-1](h))
            return self.lm_head(self.final_norm(h))

        for n1, att, n2, ffn in zip(self.n1, self.attns, self.n2, self.ffns):
            h = h + att(n1(h))
            h = h + ffn(n2(h))
        return self.lm_head(self.final_norm(h))


def run_block6_7_rg_trop_kfft(device: torch.device, tr_b: torch.Tensor, va_b: torch.Tensor, *, smoke: bool) -> dict[str, Any]:
    print("\n=== Blocks 6 & 7: T18 (RG-Flow), T10 (Trop-Branch), T37 (K-FFT-Linear) ===", flush=True)
    dim = 64 if smoke else 256
    n_layers = 4 if smoke else 6
    n_heads = 4
    hidden = 128 if smoke else 768
    seq_len = 32 if smoke else 256
    bsz = 8 if smoke else 32
    steps = 12 if smoke else 450
    use_amp = device.type == "cuda"

    out: dict[str, Any] = {}
    for variant in ("dense_rope", "rg_stride2", "rg_flow_causal", "trop_branch", "k_fft_linear"):
        seed_all(42)
        m = GenericByteLM(variant, dim, n_layers, n_heads, hidden).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        max_start = len(tr_b) - seq_len - 1
        t0 = time.perf_counter()
        m.train()
        for _ in range(steps):
            starts = torch.randint(0, max_start, (bsz,))
            batch = torch.stack([tr_b[s : s + seq_len + 1] for s in starts]).long().to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                lg = m(batch[:, :-1])
                loss = F.cross_entropy(lg.float().reshape(-1, 256), batch[:, 1:].reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        m.eval()
        ls = []
        with torch.no_grad():
            for i in range(4 if smoke else 20):
                s = (i * seq_len) % max(1, len(va_b) - seq_len - 1)
                ch = va_b[s : s + seq_len + 1].long().unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lg = m(ch[:, :-1])
                    ls.append(float(F.cross_entropy(lg.float().reshape(-1, 256), ch[:, 1:].reshape(-1)).item()))
        bpb = round((sum(ls) / len(ls)) / math.log(2.0), 4)
        out[variant] = {
            "params": sum(p.numel() for p in m.parameters()),
            "val_bpb": bpb,
            "train_sec": round(dt, 2),
            "train_tok_s": round((steps * bsz * seq_len) / max(1e-6, dt), 1),
        }
        print(f"[Block 6/7] {variant:16s} | params={out[variant]['params']:9,d} | bpb={bpb:.4f} | {dt:.1f}s", flush=True)
        del m, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # T37 micro-bench: K-FFT-Linear vs Dense at B=1, d=1024
    d_bench = 128 if smoke else 1024
    lin_d = nn.Linear(d_bench, d_bench, bias=False).to(device).to(torch.float16 if use_amp else torch.float32)
    lin_k = KaleidoscopeLinear(d_bench, d_bench, n_blocks=2).to(device).to(torch.float16 if use_amp else torch.float32)
    x_b1 = torch.randn(1, 1, d_bench, device=device, dtype=torch.float16 if use_amp else torch.float32)
    with torch.no_grad():
        for _ in range(10):
            _ = lin_d(x_b1)
            _ = lin_k(x_b1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            _ = lin_d(x_b1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        us_d = (time.perf_counter() - t0) * 1e6 / 100.0
        t0 = time.perf_counter()
        for _ in range(100):
            _ = lin_k(x_b1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        us_k = (time.perf_counter() - t0) * 1e6 / 100.0
    out["t37_microbench_b1"] = {
        "dim": d_bench,
        "dense_us": round(us_d, 2),
        "k_fft_us": round(us_k, 2),
        "k_fft_speedup_vs_dense": round(us_d / max(1e-6, us_k), 3),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-cpu", action="store_true", help="Fast CPU dry-run verifying all Onda 5 blocks")
    args = parser.parse_args()

    device = torch.device("cpu" if args.smoke_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    tr_b, va_b = load_wikitext_bytes(args.smoke_cpu)
    report: dict[str, Any] = {
        "suite": "principia_lumina_onda5_lab4a",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    report["block1_t3_matryoshka_qat"] = run_block1_t3_matryoshka(device, tr_b, va_b, smoke=args.smoke_cpu)
    if not args.smoke_cpu:
        save_json_atomic(OUT_REPORT, report)

    report["block2_t11_gb_basis"] = run_block2_t11_gb_basis(device, smoke=args.smoke_cpu)
    if not args.smoke_cpu:
        save_json_atomic(OUT_REPORT, report)

    report["block3_t36_vib_bits"] = run_block3_t36_vib(device, tr_b, va_b, smoke=args.smoke_cpu)
    if not args.smoke_cpu:
        save_json_atomic(OUT_REPORT, report)

    report["block4_5_t39_t20_t48b"] = run_block4_5_sinkloop_deq(device, tr_b, va_b, smoke=args.smoke_cpu)
    if not args.smoke_cpu:
        save_json_atomic(OUT_REPORT, report)

    report["block6_7_t18_t10_t37"] = run_block6_7_rg_trop_kfft(device, tr_b, va_b, smoke=args.smoke_cpu)
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if args.smoke_cpu:
        print("[SMOKE-CPU] Onda 5 (Lab 4A) passed all blocks!", flush=True)
    else:
        save_json_atomic(OUT_REPORT, report)
        print(f"\n[DONE] Saved Onda 5 Lab 4A report to {OUT_REPORT}", flush=True)


if __name__ == "__main__":
    main()
