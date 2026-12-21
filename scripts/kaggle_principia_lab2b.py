"""Principia Lumina — Onda 2 (Lab 2B): Morpho-Monarch, Morpho-ODE, PC-Sparse, mHC, I/P-Frame, Spine-Astro, Haar-FFN, RevNet, Babbage-Diff.

Runs controlled A/B experiments on exact Lab 1 WikiText-103 byte-level geometry
(dim=384, n_layers=8, n_heads=6, hidden_dim=1024, seq_len=256, batch=32, steps=650, seed=42)
plus L=16 virtual depth / RevNet scaling and d=1024 B=1 decode micro-benchmark.

Saves incremental results after every variant to:
  /kaggle/working/principia_lab2b_report.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from llm2.research.principia_lab2b import (  # noqa: E402
    HaarWaveletFFN,
    IPFrameLinear,
    MonarchLinear,
    MorphoChebyFusedBank,
    MorphoChebyFusedLinear,
    RevNetCouplingBlock,
    SinglePassMHC,
    SpineAstrocyticMLP,
    babbage_diff_depth_weights,
    topk_sparsify_innovation,
)
from llm2.research.principia_primitives import RMSNormFP32  # noqa: E402

OUT_REPORT = Path("/kaggle/working/principia_lab2b_report.json")


def save_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_wikitext_bytes(smoke: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    if smoke:
        raw = ("The quick brown fox jumps over the lazy dog. " * 2000).encode("utf-8")
        arr = torch.tensor(list(raw), dtype=torch.uint8)
        return arr[:40000], arr[40000:50000]
    from datasets import load_dataset  # type: ignore

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
    train_txt = "\n".join(x for x in ds["train"]["text"][:80000] if x.strip())
    val_txt = "\n".join(x for x in ds["validation"]["text"] if x.strip())
    tr = torch.frombuffer(bytearray(train_txt.encode("utf-8", errors="ignore")), dtype=torch.uint8)
    va = torch.frombuffer(bytearray(val_txt.encode("utf-8", errors="ignore")), dtype=torch.uint8)
    print(f"[Lab 2B] Loaded WikiText-103 bytes: train={len(tr):,}, val={len(va):,}", flush=True)
    return tr, va


# ---------------------------------------------------------------------------
# Unified Lab 2B ByteLM supporting all Onda 2 architectures
# ---------------------------------------------------------------------------


class SwiGLUMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate = nn.Linear(dim, hidden_dim, bias=False)
        self.up = nn.Linear(dim, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MonarchMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate = MonarchLinear(dim, hidden_dim, n_blocks=8)
        self.up = MonarchLinear(dim, hidden_dim, n_blocks=8)
        self.down = MonarchLinear(hidden_dim, dim, n_blocks=8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MorphoFusedMLP(nn.Module):
    def __init__(self, banks: nn.ModuleDict, z: float) -> None:
        super().__init__()
        self.gate = MorphoChebyFusedLinear(banks["gate"], z)
        self.up = MorphoChebyFusedLinear(banks["up"], z)
        self.down = MorphoChebyFusedLinear(banks["down"], z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class IPFrameMLP(nn.Module):
    def __init__(self, keyframes: dict[str, nn.Parameter] | None, dim: int, hidden_dim: int) -> None:
        super().__init__()
        if keyframes is None:
            self.gate: nn.Module = nn.Linear(dim, hidden_dim, bias=False)
            self.up: nn.Module = nn.Linear(dim, hidden_dim, bias=False)
            self.down: nn.Module = nn.Linear(hidden_dim, dim, bias=False)
            self.is_pframe = False
        else:
            self.gate = IPFrameLinear(keyframes["gate"])
            self.up = IPFrameLinear(keyframes["up"])
            self.down = IPFrameLinear(keyframes["down"])
            self.is_pframe = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))

    def l1_loss(self) -> torch.Tensor:
        if not self.is_pframe:
            return torch.tensor(0.0, device=self.gate.weight.device)
        return self.gate.delta_l1_loss() + self.up.delta_l1_loss() + self.down.delta_l1_loss()


class CausalAttn(nn.Module):
    def __init__(self, dim: int, n_heads: int, *, banks: nn.ModuleDict | None = None, z: float = 0.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        if banks is not None:
            self.qkv: nn.Module = MorphoChebyFusedLinear(banks["qkv"], z)
            self.o_proj: nn.Module = MorphoChebyFusedLinear(banks["o"], z)
        else:
            self.qkv = nn.Linear(dim, 3 * dim, bias=False)
            self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        qkv = self.qkv(x).view(bsz, seqlen, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        return self.o_proj(y.transpose(1, 2).contiguous().view(bsz, seqlen, dim))


class Lab2BBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        n_heads: int,
        variant: str,
        *,
        banks: nn.ModuleDict | None,
        z: float,
        keyframes: dict[str, nn.Parameter] | None = None,
        ode_scale: float = 1.0,
        use_mhc: bool = False,
    ) -> None:
        super().__init__()
        self.ode_scale = ode_scale
        self.use_mhc = use_mhc
        self.n1 = RMSNormFP32(dim)
        self.attn = CausalAttn(dim, n_heads, banks=banks, z=z)
        self.n2 = RMSNormFP32(dim)
        if use_mhc:
            self.mhc1 = SinglePassMHC(dim, n_streams=4)
            self.mhc2 = SinglePassMHC(dim, n_streams=4)

        if banks is not None:
            self.mlp: nn.Module = MorphoFusedMLP(banks, z)
        elif variant == "monarch_ffn":
            self.mlp = MonarchMLP(dim, hidden_dim)
        elif variant == "ipframe_g4":
            self.mlp = IPFrameMLP(keyframes, dim, hidden_dim)
        elif variant == "spine_astro_lb":
            self.mlp = SpineAstrocyticMLP(dim, hidden_dim, n_routed=7, block_size=64)
        elif variant == "haar_ffn":
            self.mlp = HaarWaveletFFN(dim, hidden_dim)
        else:
            self.mlp = SwiGLUMLP(dim, hidden_dim)

    def forward(self, x: torch.Tensor, *, pc_keep_frac: float = 1.0) -> torch.Tensor:
        if self.use_mhc:
            m1, xin1 = self.mhc1.mix_and_read(x)
            x = self.mhc1.write_back(m1, self.ode_scale * self.attn(self.n1(xin1)))
            m2, xin2 = self.mhc2.mix_and_read(x)
            x = self.mhc2.write_back(m2, self.ode_scale * self.mlp(self.n2(xin2)))
            return x
        d1 = self.ode_scale * self.attn(self.n1(x))
        if pc_keep_frac < 1.0:
            d1 = topk_sparsify_innovation(d1, pc_keep_frac)
        x = x + d1
        d2 = self.ode_scale * self.mlp(self.n2(x))
        if pc_keep_frac < 1.0:
            d2 = topk_sparsify_innovation(d2, pc_keep_frac)
        return x + d2


class Lab2BModel(nn.Module):
    def __init__(
        self,
        variant: str,
        *,
        vocab: int = 256,
        dim: int = 384,
        n_layers: int = 8,
        n_heads: int = 6,
        hidden_dim: int = 1024,
        max_seq: int = 256,
        pc_keep_frac: float = 1.0,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.n_layers = n_layers
        self.pc_keep_frac = pc_keep_frac
        self.use_mhc = variant == "mhc_morpho_k2"
        self.is_revnet = variant.startswith("revnet")
        self.is_ode = variant == "morpho_ode_l16"

        self.tok_emb = nn.Embedding(vocab, dim)
        self.pos_emb = nn.Embedding(max_seq, dim)
        nn.init.normal_(self.tok_emb.weight, 0.0, 0.02)
        nn.init.normal_(self.pos_emb.weight, 0.0, 0.02)

        self.banks: nn.ModuleDict | None = None
        if any(tag in variant for tag in ("mcm_fused", "morpho_ode", "pc_sparse", "mhc_morpho")):
            order = 3 if "_k3" in variant else 2
            self.banks = nn.ModuleDict(
                {
                    "qkv": MorphoChebyFusedBank(dim, 3 * dim, order=order),
                    "o": MorphoChebyFusedBank(dim, dim, order=order),
                    "gate": MorphoChebyFusedBank(dim, hidden_dim, order=order),
                    "up": MorphoChebyFusedBank(dim, hidden_dim, order=order),
                    "down": MorphoChebyFusedBank(hidden_dim, dim, order=order),
                }
            )

        if self.is_revnet:
            self.blocks = nn.ModuleList(
                [RevNetCouplingBlock(dim // 2, max(1, n_heads // 2), hidden_dim // 2) for _ in range(n_layers)]
            )
        else:
            ode_scale = (8.0 / float(n_layers)) if self.is_ode else 1.0
            blocks: list[nn.Module] = []
            cur_kf: dict[str, nn.Parameter] | None = None
            for i in range(n_layers):
                z = -1.0 + 2.0 * (i / max(1, n_layers - 1))
                kf_arg = None
                if variant == "ipframe_g4":
                    if i % 4 != 0:
                        kf_arg = cur_kf
                blk = Lab2BBlock(
                    dim,
                    hidden_dim,
                    n_heads,
                    variant,
                    banks=self.banks,
                    z=z,
                    keyframes=kf_arg,
                    ode_scale=ode_scale,
                    use_mhc=self.use_mhc,
                )
                if variant == "ipframe_g4" and i % 4 == 0:
                    assert isinstance(blk.mlp, IPFrameMLP)
                    cur_kf = {"gate": blk.mlp.gate.weight, "up": blk.mlp.up.weight, "down": blk.mlp.down.weight}
                blocks.append(blk)
            self.blocks = nn.ModuleList(blocks)

        self.norm = RMSNormFP32(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(idx.shape[1], device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        if self.is_revnet:
            x1, x2 = x.chunk(2, dim=-1)
            for blk in self.blocks:
                x1, x2 = blk(x1, x2)
            x = torch.cat([x1, x2], dim=-1)
        elif self.use_mhc:
            streams = x.unsqueeze(2).expand(-1, -1, 4, -1).contiguous()
            for blk in self.blocks:
                streams = blk(streams)
            x = streams.mean(dim=2)
        else:
            for blk in self.blocks:
                x = blk(x, pc_keep_frac=self.pc_keep_frac)
        return self.lm_head(self.norm(x))

    def aux_loss(self) -> torch.Tensor:
        loss = torch.tensor(0.0, device=self.tok_emb.weight.device)
        for blk in self.blocks:
            mlp = getattr(blk, "mlp", None)
            if isinstance(mlp, SpineAstrocyticMLP):
                loss = loss + 0.02 * mlp.last_aux_loss
            elif isinstance(mlp, IPFrameMLP):
                loss = loss + 1e-4 * mlp.l1_loss()
        return loss

    def unique_param_count(self) -> int:
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                total += p.numel()
        return total


def train_and_eval_variant(
    variant: str,
    tr_bytes: torch.Tensor,
    va_bytes: torch.Tensor,
    device: torch.device,
    *,
    smoke: bool = False,
    n_layers: int = 8,
    pc_keep_frac: float = 1.0,
) -> tuple[dict[str, Any], Lab2BModel]:
    dim = 64 if smoke else 384
    n_heads = 4 if smoke else 6
    hidden = 128 if smoke else 1024
    seq_len = 64 if smoke else 256
    batch_size = 4 if smoke else 32
    steps = 4 if smoke else 650
    eval_batches = 2 if smoke else 40
    use_amp = device.type == "cuda"

    set_seed(42)
    model = Lab2BModel(
        variant,
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        hidden_dim=hidden,
        max_seq=seq_len,
        pc_keep_frac=pc_keep_frac,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    model.train()
    for _ in range(steps):
        starts = torch.randint(0, len(tr_bytes) - seq_len - 1, (batch_size,))
        x = torch.stack([tr_bytes[s : s + seq_len] for s in starts]).long().to(device)
        y = torch.stack([tr_bytes[s + 1 : s + seq_len + 1] for s in starts]).long().to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x)
            ce = F.cross_entropy(logits.float().view(-1, 256), y.view(-1))
            loss = ce + model.aux_loss()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    peak_vram = (torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else None

    model.eval()
    val_losses = []
    unions = []
    entropies = []
    with torch.no_grad():
        for i in range(eval_batches):
            off = (i * batch_size * seq_len) % max(1, len(va_bytes) - batch_size * (seq_len + 1))
            x = torch.stack([va_bytes[off + b * seq_len : off + (b + 1) * seq_len] for b in range(batch_size)]).long().to(device)
            y = torch.stack([va_bytes[off + b * seq_len + 1 : off + (b + 1) * seq_len + 1] for b in range(batch_size)]).long().to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                vloss = F.cross_entropy(logits.float().view(-1, 256), y.view(-1))
            val_losses.append(float(vloss.item()))
            for blk in model.blocks:
                mlp = getattr(blk, "mlp", None)
                if isinstance(mlp, SpineAstrocyticMLP):
                    unions.append(mlp.last_block_union_fraction)
                    entropies.append(mlp.last_router_entropy_norm)

    mean_vloss = sum(val_losses) / len(val_losses)
    rec: dict[str, Any] = {
        "n_layers": n_layers,
        "params": model.unique_param_count(),
        "val_loss": round(mean_vloss, 4),
        "val_bpb": round(mean_vloss / math.log(2.0), 4),
        "train_sec": round(dt, 2),
        "train_tok_s": round((steps * batch_size * seq_len) / max(dt, 1e-6), 1),
        "peak_vram_mib": round(peak_vram, 1) if peak_vram is not None else None,
        "block64_union": round(sum(unions) / len(unions), 4) if unions else 1.0,
    }
    if entropies:
        rec["router_entropy_norm"] = round(sum(entropies) / len(entropies), 4)

    # Extra exact inverse drift check for RevNet
    if model.is_revnet:
        with torch.no_grad():
            x_test = torch.randn(2, 32, dim, device=device, dtype=torch.float32)
            x1, x2 = x_test.chunk(2, dim=-1)
            y1, y2 = x1, x2
            for blk in model.blocks:
                y1, y2 = blk(y1, y2)
            r1, r2 = y1, y2
            for blk in reversed(model.blocks):
                r1, r2 = blk.inverse(r1, r2)
            rec["revnet_max_inv_err_fp32"] = round(float((torch.cat([r1, r2], dim=-1) - x_test).abs().max().item()), 6)

    print(
        f"[Lab 2B] {variant:18s} L={n_layers:2d} | params={rec['params']:9,d} | bpb={rec['val_bpb']:.4f} | "
        f"{rec['train_tok_s']:7.1f} tok/s | vram={rec['peak_vram_mib']} MiB",
        flush=True,
    )
    return rec, model


def run_micro_benchmarks(device: torch.device, smoke: bool = False) -> dict[str, Any]:
    """T50 Babbage-Diff exactness/speed + T7 Monarch B=1 decode speed at d=1024."""
    d = 128 if smoke else 1024
    # T50: Babbage finite-difference weight stepping (L=16)
    b0 = torch.randn(d, d, device=device, dtype=torch.float32) * 0.02
    b1 = torch.randn(d, d, device=device, dtype=torch.float32) * 0.02
    ws_bab = babbage_diff_depth_weights(b0, b1, n_layers=16)
    max_err = 0.0
    for i in range(16):
        z = -1.0 + 2.0 * (i / 15.0)
        w_ref = b0 + z * b1
        max_err = max(max_err, float((ws_bab[i] - w_ref).abs().max().item()))

    # T7: B=1 decode speed at d=1024 -> Dense vs Monarch
    dense = nn.Linear(d, d * 4, bias=False).to(device, dtype=torch.float16 if device.type == "cuda" else torch.float32)
    monarch = MonarchLinear(d, d * 4, n_blocks=8).to(device, dtype=torch.float16 if device.type == "cuda" else torch.float32)
    x = torch.randn(1, d, device=device, dtype=dense.weight.dtype)

    n_iters = 20 if smoke else 200
    with torch.no_grad():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = dense(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dense_us = 1e6 * (time.perf_counter() - t0) / n_iters

        t1 = time.perf_counter()
        for _ in range(n_iters):
            _ = monarch(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        monarch_us = 1e6 * (time.perf_counter() - t1) / n_iters

    return {
        "t50_babbage_diff_l16_max_abs_err": round(max_err, 8),
        "t7_decode_b1_d": d,
        "dense_us": round(dense_us, 2),
        "monarch_us": round(monarch_us, 2),
        "monarch_speedup_vs_dense": round(dense_us / max(1e-6, monarch_us), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-cpu", action="store_true", help="Fast CPU dry-run of Onda 2 (Lab 2B)")
    args = parser.parse_args()

    device = torch.device("cpu" if args.smoke_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    tr_bytes, va_bytes = load_wikitext_bytes(smoke=args.smoke_cpu)

    report: dict[str, Any] = {
        "suite": "principia_lumina_onda2_lab2b",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "micro_benchmarks": run_micro_benchmarks(device, smoke=args.smoke_cpu),
        "variants": {},
    }
    if not args.smoke_cpu:
        save_json_atomic(OUT_REPORT, report)

    schedule = [
        ("dense_swiglu", 8, 1.0),
        ("mcm_fused_k2", 8, 1.0),
        ("mcm_fused_k3", 8, 1.0),
        ("monarch_ffn", 8, 1.0),
        ("morpho_ode_l16", 16, 1.0),
        ("pc_sparse_k25", 8, 0.25),
        ("pc_sparse_k15", 8, 0.15),
        ("mhc_morpho_k2", 8, 1.0),
        ("ipframe_g4", 8, 1.0),
        ("spine_astro_lb", 8, 1.0),
        ("haar_ffn", 8, 1.0),
        ("revnet_l8", 8, 1.0),
        ("revnet_l16", 16, 1.0),
    ]
    if args.smoke_cpu:
        schedule = schedule[:5] + [("spine_astro_lb", 8, 1.0), ("revnet_l8", 8, 1.0)]

    for name, nl, keep in schedule:
        try:
            rec, model = train_and_eval_variant(
                name, tr_bytes, va_bytes, device, smoke=args.smoke_cpu, n_layers=nl, pc_keep_frac=keep
            )
            report["variants"][name] = rec
            del model
        except Exception as e:
            report["variants"][name] = {"error": f"{type(e).__name__}: {e}"}
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if not args.smoke_cpu:
            save_json_atomic(OUT_REPORT, report)

    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if args.smoke_cpu:
        print("\n[SMOKE CPU LAB 2B OK]", json.dumps(report, indent=2), flush=True)
    else:
        save_json_atomic(OUT_REPORT, report)
        print(f"\n[DONE] Saved Onda 2 Lab 2B report to {OUT_REPORT}", flush=True)


if __name__ == "__main__":
    main()
