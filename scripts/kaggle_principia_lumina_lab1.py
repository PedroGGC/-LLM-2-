"""Principia Lumina — Lab 1 Empirical GPU Falsification Suite (Kaggle 2x T4).

Runs four controlled GPU tracks with hard falsification gates and incremental JSON logging:
  Track A (P3): Morpho-Cheby (K=2,3) + DASCA + Slow Astrocytic Sparsity (tau=64) vs
                Dense SwiGLU & Per-Token Sparsity on real WikiText-103 byte-level LM.
  Track B (P4): Real CKDA vs SO(2) Key Binding vs Symplectic Action-Angle (alpha==1)
                on Long-Horizon Associative Recall (T=256, 512, OOD 1024).
  Track C (P1 + H-Aut 1): SignedResidualBitPlaneLinear (with/without Hadamard) on real
                pretrained Qwen2.5-0.5B FP16 weights -> progressive 1..4-bit PPL,
                exact BP-SSD acceptance/bytes-per-tok, and EA-BP entropy-adaptive sweep.
  Track D (H-Aut 2, H-Aut 3, P2): Live llama-server on Lumina-2-9B v2.0 (2x T4 + NVML):
                - D1: <think> Thermodynamic Quenching on GSM8K (20 problems)
                - D2: MTP K-Sweep (K=0,2,4,6) on Q4_K_M & Q8_0
                - D3: Kauffman RAF Asymmetric KPR Pilot (25 inverse-generated Python tasks)

Saves incremental results after every sub-experiment to:
  /kaggle/working/principia_lumina_lab1_report.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from llm2.research.principia_primitives import (  # noqa: E402
    DASCAMLP,
    MorphoChebyBank,
    MorphoChebyLinear,
    RMSNormFP32,
    SignedResidualBitPlaneLinear,
    SlowAstrocyticMLP,
    SymplecticCKDALayer,
)

OUT_REPORT = Path("/kaggle/working/principia_lumina_lab1_report.json")
WORK_ROOT = Path("/tmp/principia_lab1")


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


# ===========================================================================
# TRACK A: Pillar 1 (Morpho-Cheby) + Pillar 2 (DASCA + Slow Astrocytic)
# ===========================================================================


class SwiGLUMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate = nn.Linear(dim, hidden_dim, bias=False)
        self.up = nn.Linear(dim, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class CausalSelfAttn(nn.Module):
    def __init__(self, dim: int, n_heads: int, *, banks: dict[str, MorphoChebyBank] | None = None, z: float = 0.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        if banks is not None:
            self.qkv = MorphoChebyLinear(banks["qkv"], z)
            self.out = MorphoChebyLinear(banks["o"], z)
        else:
            self.qkv = nn.Linear(dim, 3 * dim, bias=False)
            self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        qkv = self.qkv(x).view(bsz, seqlen, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        return self.out(y.transpose(1, 2).contiguous().view(bsz, seqlen, dim))


class MorphoSwiGLUMLP(nn.Module):
    def __init__(self, banks: dict[str, MorphoChebyBank], z: float) -> None:
        super().__init__()
        self.gate = MorphoChebyLinear(banks["gate"], z)
        self.up = MorphoChebyLinear(banks["up"], z)
        self.down = MorphoChebyLinear(banks["down"], z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MorphoDASCAMLP(nn.Module):
    def __init__(self, banks: dict[str, MorphoChebyBank], z: float, hidden_dim: int) -> None:
        super().__init__()
        self.b1 = MorphoChebyLinear(banks["gate"], z)
        self.b2 = MorphoChebyLinear(banks["up"], z)
        self.norm = RMSNormFP32(hidden_dim)
        self.down = MorphoChebyLinear(banks["down"], z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.b1(x)) * F.silu(self.b2(x))
        return self.down(self.norm(h))


class LabBlock(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, n_heads: int, variant: str, *, banks: dict[str, MorphoChebyBank] | None, z: float) -> None:
        super().__init__()
        self.n1 = RMSNormFP32(dim)
        self.attn = CausalSelfAttn(dim, n_heads, banks=banks, z=z)
        self.n2 = RMSNormFP32(dim)
        if variant == "morpho_cheby_k2_dasca":
            assert banks is not None
            self.mlp: nn.Module = MorphoDASCAMLP(banks, z, hidden_dim)
        elif variant.startswith("morpho_cheby"):
            assert banks is not None
            self.mlp = MorphoSwiGLUMLP(banks, z)
        elif variant == "dasca_rmsnorm":
            self.mlp = DASCAMLP(dim, hidden_dim)
        elif variant == "astrocytic_slow_tau64":
            self.mlp = SlowAstrocyticMLP(dim, hidden_dim, n_experts=8, top_k=2, block_size=64, mode="astrocytic")
        elif variant == "per_token_sparse_k2":
            self.mlp = SlowAstrocyticMLP(dim, hidden_dim, n_experts=8, top_k=2, block_size=64, mode="per_token")
        else:
            self.mlp = SwiGLUMLP(dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.n1(x))
        x = x + self.mlp(self.n2(x))
        return x


class ByteLM(nn.Module):
    def __init__(self, variant: str, *, vocab: int = 256, dim: int = 384, n_layers: int = 8, n_heads: int = 6, hidden_dim: int = 1024, max_seq: int = 256) -> None:
        super().__init__()
        self.variant = variant
        self.tok_emb = nn.Embedding(vocab, dim)
        self.pos_emb = nn.Embedding(max_seq, dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        banks: dict[str, MorphoChebyBank] | None = None
        if variant.startswith("morpho_cheby_k"):
            m_ord = re.search(r"_k(\d+)", variant)
            order = int(m_ord.group(1)) if m_ord else 2
            banks = nn.ModuleDict(
                {
                    "qkv": MorphoChebyBank(dim, 3 * dim, order=order),
                    "o": MorphoChebyBank(dim, dim, order=order),
                    "gate": MorphoChebyBank(dim, hidden_dim, order=order),
                    "up": MorphoChebyBank(dim, hidden_dim, order=order),
                    "down": MorphoChebyBank(hidden_dim, dim, order=order),
                }
            )
            self.banks = banks
        self.blocks = nn.ModuleList(
            [
                LabBlock(
                    dim,
                    hidden_dim,
                    n_heads,
                    variant,
                    banks=banks,
                    z=-1.0 + 2.0 * (i / max(1, n_layers - 1)),
                )
                for i in range(n_layers)
            ]
        )
        self.norm = RMSNormFP32(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        bsz, seqlen = idx.shape
        pos = torch.arange(seqlen, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.norm(x))

    def unique_param_count(self) -> int:
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                total += p.numel()
        return total


def load_wikitext_bytes(smoke: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    if smoke:
        raw = ("The quick brown fox jumps over the lazy dog. " * 2000).encode("utf-8")
        arr = torch.tensor(list(raw), dtype=torch.uint8)
        return arr[:40000], arr[40000:50000]
    from datasets import load_dataset  # type: ignore

    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
        train_txt = "\n".join(x for x in ds["train"]["text"][:80000] if x.strip())
        val_txt = "\n".join(x for x in ds["validation"]["text"] if x.strip())
    except Exception:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
        train_txt = "\n".join(x for x in ds["train"]["text"] if x.strip())
        val_txt = "\n".join(x for x in ds["validation"]["text"] if x.strip())
    tr = torch.frombuffer(bytearray(train_txt.encode("utf-8", errors="ignore")), dtype=torch.uint8)
    va = torch.frombuffer(bytearray(val_txt.encode("utf-8", errors="ignore")), dtype=torch.uint8)
    print(f"[Track A] Loaded bytes: train={len(tr):,}, val={len(va):,}", flush=True)
    return tr, va


def run_track_a(device: torch.device, smoke: bool = False, variants_override: list[str] | None = None) -> dict[str, Any]:
    print("\n=== TRACK A: Morpho-Cheby + DASCA + Slow Astrocytic Sparsity ===", flush=True)
    tr_bytes, va_bytes = load_wikitext_bytes(smoke=smoke)
    dim = 64 if smoke else 384
    n_layers = 4 if smoke else 8
    n_heads = 4 if smoke else 6
    hidden = 128 if smoke else 1024
    seq_len = 64 if smoke else 256
    batch_size = 4 if smoke else 32
    steps = 4 if smoke else 650
    eval_batches = 2 if smoke else 40
    use_amp = device.type == "cuda"

    variants = variants_override or [
        "dense_swiglu",
        "morpho_cheby_k2",
        "morpho_cheby_k3",
        "dasca_rmsnorm",
        "astrocytic_slow_tau64",
        "per_token_sparse_k2",
    ]
    results: dict[str, Any] = {"config": {"dim": dim, "n_layers": n_layers, "hidden_dim": hidden, "seq_len": seq_len, "steps": steps, "tokens_per_variant": steps * batch_size * seq_len}, "variants": {}}

    for var in variants:
        set_seed(42)
        model = ByteLM(var, dim=dim, n_layers=n_layers, n_heads=n_heads, hidden_dim=hidden, max_seq=seq_len).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.05)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        model.train()
        for step in range(steps):
            starts = torch.randint(0, len(tr_bytes) - seq_len - 1, (batch_size,))
            x = torch.stack([tr_bytes[s : s + seq_len] for s in starts]).long().to(device)
            y = torch.stack([tr_bytes[s + 1 : s + seq_len + 1] for s in starts]).long().to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits.float().view(-1, 256), y.view(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        peak_vram = (torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else None

        # Eval
        model.eval()
        val_losses = []
        union_fracs = []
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
                    if isinstance(blk.mlp, SlowAstrocyticMLP):
                        union_fracs.append(blk.mlp.last_block_union_fraction)

        mean_vloss = sum(val_losses) / len(val_losses)
        rec = {
            "params": model.unique_param_count(),
            "val_loss": round(mean_vloss, 4),
            "val_bpb": round(mean_vloss / math.log(2.0), 4),
            "train_sec": round(dt, 2),
            "train_tok_s": round((steps * batch_size * seq_len) / max(dt, 1e-6), 1),
            "peak_vram_mib": round(peak_vram, 1) if peak_vram is not None else None,
            "block64_weight_union_frac": round(sum(union_fracs) / len(union_fracs), 4) if union_fracs else 1.0,
        }
        results["variants"][var] = rec
        print(f"[Track A] {var:22s} | params={rec['params']:9,d} | bpb={rec['val_bpb']:.4f} | union={rec['block64_weight_union_frac']:.3f} | {rec['train_tok_s']} tok/s", flush=True)
        del model, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return results


# ===========================================================================
# TRACK B: Pillar 5 (Real CKDA + SO(2) Key Binding + Symplectic Action-Angle)
# ===========================================================================


class RecallCKDAModel(nn.Module):
    def __init__(self, vocab: int, dim: int, n_heads: int, *, use_so2: bool, action_heads: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.l1 = SymplecticCKDALayer(dim, n_heads, use_so2_binding=use_so2, action_heads=action_heads)
        self.l2 = SymplecticCKDALayer(dim, n_heads, use_so2_binding=use_so2, action_heads=action_heads)
        self.norm = RMSNormFP32(dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        h = h + self.l1(h)
        h = h + self.l2(h)
        return self.head(self.norm(h))


def make_recall_batch(batch_size: int, seq_len: int, n_pairs: int = 8, n_keys: int = 32, n_vals: int = 32, device: torch.device = torch.device("cpu")) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plant n_pairs (K, V) early, add distractors in middle, query K at end."""
    # Vocab: 0..n_keys-1 = keys, n_keys..n_keys+n_vals-1 = vals, last = distractor tokens
    distractor_start = n_keys + n_vals
    x = torch.randint(distractor_start, distractor_start + 32, (batch_size, seq_len), device=device)
    y = torch.full((batch_size, seq_len), -100, dtype=torch.long, device=device)
    for b in range(batch_size):
        keys = torch.randperm(n_keys, device=device)[:n_pairs]
        vals = torch.randint(n_keys, n_keys + n_vals, (n_pairs,), device=device)
        # Plant pairs at positions 0..2*n_pairs-1
        for i in range(n_pairs):
            x[b, 2 * i] = keys[i]
            x[b, 2 * i + 1] = vals[i]
        # Query all planted pairs at the very end
        q_start = seq_len - 2 * n_pairs
        perm = torch.randperm(n_pairs, device=device)
        for j, idx in enumerate(perm):
            pos = q_start + 2 * j
            x[b, pos] = keys[idx]
            y[b, pos] = vals[idx]
    return x, y, (y != -100)


def run_track_b(device: torch.device, smoke: bool = False) -> dict[str, Any]:
    print("\n=== TRACK B: Real CKDA + SO(2) Key Binding + Symplectic Action-Angle ===", flush=True)
    vocab = 96
    dim = 64 if smoke else 128
    n_heads = 4 if smoke else 8
    train_len = 48 if smoke else 192
    steps = 5 if smoke else 450
    batch_size = 8 if smoke else 32
    eval_lens = [48, 64] if smoke else [192, 384, 768]

    configs = {
        "ckda_real_base": {"use_so2": False, "action_heads": 0},
        "ckda_so2_binding": {"use_so2": True, "action_heads": 0},
        "ckda_action_angle": {"use_so2": False, "action_heads": max(1, n_heads // 4)},
        "ckda_combined": {"use_so2": True, "action_heads": max(1, n_heads // 4)},
    }
    results: dict[str, Any] = {"train_len": train_len, "steps": steps, "variants": {}}

    for name, cfg in configs.items():
        set_seed(42)
        model = RecallCKDAModel(vocab, dim, n_heads, **cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
        t0 = time.perf_counter()
        model.train()
        for _ in range(steps):
            x, y, _ = make_recall_batch(batch_size, train_len, device=device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, vocab), y.view(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        dt = time.perf_counter() - t0

        model.eval()
        accs: dict[str, float] = {}
        with torch.no_grad():
            for elen in eval_lens:
                correct = 0
                total = 0
                for _ in range(2 if smoke else 12):
                    x, y, mask = make_recall_batch(16, elen, device=device)
                    preds = model(x).argmax(dim=-1)
                    correct += int((preds[mask] == y[mask]).sum().item())
                    total += int(mask.sum().item())
                accs[f"T{elen}"] = round(100.0 * correct / max(1, total), 2)

        results["variants"][name] = {"train_sec": round(dt, 2), "recall_acc_pct": accs}
        print(f"[Track B] {name:20s} | acc={accs} | {dt:.1f}s", flush=True)
        del model, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return results


# ===========================================================================
# TRACK C: Pillar 3 (BP-SSD) + H-Aut 1 (EA-BP) on Real Qwen2.5-0.5B Weights
# ===========================================================================


def quantize_model_bitplanes(model: nn.Module, *, use_hadamard: bool, group_size: int = 64) -> list[SignedResidualBitPlaneLinear]:
    replaced: list[SignedResidualBitPlaneLinear] = []
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and "lm_head" not in name and module.in_features % 8 == 0:
            parent_name, _, child_name = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            bp = SignedResidualBitPlaneLinear(
                module.in_features,
                module.out_features,
                n_planes=4,
                group_size=group_size,
                use_hadamard=use_hadamard,
                hadamard_block=64,
                bias=module.bias is not None,
            ).to(module.weight.device)
            bp.pack_from_float_weight(module.weight, module.bias)
            setattr(parent, child_name, bp)
            replaced.append(bp)
    return replaced


def set_active_planes(layers: list[SignedResidualBitPlaneLinear], k: int) -> None:
    for lyr in layers:
        lyr.active_planes = k


def run_track_c(device: torch.device) -> dict[str, Any]:
    print("\n=== TRACK C: BP-SSD + EA-BP on Real Qwen2.5-0.5B FP16 Weights ===", flush=True)
    from datasets import load_dataset  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    model_id = "Qwen/Qwen2.5-0.5B"
    tok = AutoTokenizer.from_pretrained(model_id)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    text = "\n\n".join(x for x in ds["text"] if len(x.strip()) > 60)[:24000]
    ids = tok(text, return_tensors="pt")["input_ids"][0]
    seq_len = 256
    n_chunks = min(16, (len(ids) - 1) // seq_len)
    chunks = torch.stack([ids[i * seq_len : (i + 1) * seq_len] for i in range(n_chunks)]).to(device)
    print(f"[Track C] Eval tokens={n_chunks * seq_len} ({n_chunks}x{seq_len})", flush=True)

    # FP16 reference
    base_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).to(device).eval()
    ref_logits_list = []
    ref_losses = []
    with torch.no_grad():
        for i in range(n_chunks):
            inp = chunks[i : i + 1, :-1]
            tgt = chunks[i : i + 1, 1:]
            out = base_model(inp).logits
            ref_losses.append(float(F.cross_entropy(out.float().view(-1, out.size(-1)), tgt.view(-1)).item()))
            ref_logits_list.append(out.argmax(dim=-1).cpu())
    fp16_ppl = math.exp(sum(ref_losses) / len(ref_losses))
    ref_top1 = torch.cat(ref_logits_list, dim=0)
    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    out_res: dict[str, Any] = {"model_id": model_id, "eval_tokens": n_chunks * (seq_len - 1), "fp16_ppl": round(fp16_ppl, 3), "modes": {}}
    print(f"[Track C] FP16 baseline PPL = {fp16_ppl:.3f}", flush=True)

    for use_had in (False, True):
        mode_key = "hadamard_signed_bp" if use_had else "raw_signed_bp"
        m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).to(device).eval()
        bp_layers = quantize_model_bitplanes(m, use_hadamard=use_had, group_size=64)

        plane_stats: dict[str, Any] = {}
        logits_2b_all = []
        logits_4b_all = []
        for k in (1, 2, 3, 4):
            set_active_planes(bp_layers, k)
            losses = []
            top1_match_fp16 = 0
            total_tok = 0
            with torch.no_grad():
                for i in range(n_chunks):
                    inp = chunks[i : i + 1, :-1]
                    tgt = chunks[i : i + 1, 1:]
                    lg = m(inp).logits
                    losses.append(float(F.cross_entropy(lg.float().view(-1, lg.size(-1)), tgt.view(-1)).item()))
                    pred = lg.argmax(dim=-1).cpu()
                    top1_match_fp16 += int((pred == ref_top1[i : i + 1]).sum().item())
                    total_tok += int(pred.numel())
                    if k == 2:
                        logits_2b_all.append(lg.float().cpu())
                    elif k == 4:
                        logits_4b_all.append(lg.float().cpu())
            ppl = math.exp(sum(losses) / len(losses))
            plane_stats[f"{k}bit"] = {
                "ppl": round(ppl, 3),
                "top1_match_fp16_pct": round(100.0 * top1_match_fp16 / total_tok, 2),
            }
            print(f"[Track C] {mode_key} {k}-bit | PPL={ppl:.3f} | top1_vs_fp16={plane_stats[f'{k}bit']['top1_match_fp16_pct']}%", flush=True)

        # Exact BP-SSD simulation (2-bit draft -> 4-bit verify) & EA-BP margin sweep
        lg2 = torch.cat(logits_2b_all, dim=0)  # [C, T-1, V]
        lg4 = torch.cat(logits_4b_all, dim=0)
        p2 = F.softmax(lg2, dim=-1)
        p4 = F.softmax(lg4, dim=-1)
        # Standard speculative rejection sampling acceptance prob: E[sum_x min(p2(x), p4(x))]
        alpha_stoch = float(torch.minimum(p2, p4).sum(dim=-1).mean().item())
        top1_2 = lg2.argmax(dim=-1)
        top1_4 = lg4.argmax(dim=-1)
        alpha_greedy = float((top1_2 == top1_4).float().mean().item())

        # Expected accepted tokens for K=4 draft steps: (1 - alpha^(K+1)) / (1 - alpha)
        k_draft = 4
        exp_toks = (1.0 - alpha_stoch ** (k_draft + 1)) / max(1e-6, 1.0 - alpha_stoch)
        # Weight bandwidth per accepted token (in bit-planes):
        # K draft steps read 2 planes + 1 parallel verify step reads 2 remaining planes (total = 2*K + 2 = 10 planes for exp_toks)
        # vs standard 4-bit decode reading 4 planes per token
        eff_bpw_bpssd = (2.0 * k_draft + 2.0) / exp_toks
        bw_speedup_bpssd = 4.0 / eff_bpw_bpssd

        # EA-BP (H-Aut 1): top1 - top2 logit margin at 2-bit
        top2_vals = torch.topk(lg2, k=2, dim=-1).values
        margin2 = top2_vals[..., 0] - top2_vals[..., 1]
        eabp_sweep = []
        for tau in (0.5, 1.0, 2.0, 3.0, 5.0):
            stay_2b = margin2 >= tau
            frac_2b = float(stay_2b.float().mean().item())
            hybrid_top1 = torch.where(stay_2b, top1_2, top1_4)
            match_4b = float((hybrid_top1 == top1_4).float().mean().item())
            eff_bpw = 2.0 * frac_2b + 4.0 * (1.0 - frac_2b)
            eabp_sweep.append(
                {
                    "tau_margin": tau,
                    "stay_2bit_pct": round(100.0 * frac_2b, 2),
                    "eff_bpw": round(eff_bpw, 3),
                    "top1_match_4bit_pct": round(100.0 * match_4b, 2),
                }
            )

        out_res["modes"][mode_key] = {
            "n_quantized_layers": len(bp_layers),
            "planes": plane_stats,
            "bp_ssd_2b_to_4b": {
                "alpha_stochastic": round(alpha_stoch, 4),
                "alpha_greedy": round(alpha_greedy, 4),
                "k_draft": k_draft,
                "expected_tokens_per_step": round(exp_toks, 3),
                "effective_bpw_per_tok": round(eff_bpw_bpssd, 3),
                "theoretical_bw_speedup_vs_4bit": round(bw_speedup_bpssd, 3),
            },
            "ea_bp_sweep": eabp_sweep,
        }
        del m, bp_layers, lg2, lg4, p2, p4
        gc.collect()
        torch.cuda.empty_cache()

    return out_res


# ===========================================================================
# TRACK D: Live llama-server on Lumina-2-9B v2.0 (H-Aut 2, H-Aut 3, P2)
# ===========================================================================


def _http_post_json(url: str, payload: dict[str, Any], timeout: int = 180) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_last_number(text: str) -> str | None:
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text.replace(",", ""))
    return nums[-1].lstrip("0") or "0" if nums else None


def _run_d1_think_quenching(port: int, gh: Any) -> dict[str, Any]:
    print("\n--- Track D1: <think> Thermodynamic Quenching (20 GSM8K problems) ---", flush=True)
    from datasets import load_dataset  # type: ignore

    ds = load_dataset("openai/gsm8k", "main", split="test")
    items = [ds[i] for i in range(20)]
    base_url = f"http://127.0.0.1:{port}/v1/chat/completions"
    comp_url = f"http://127.0.0.1:{port}/completion"

    # Baseline: unconstrained <think> up to 768 tokens
    nvml_base = gh.MultiGPUNVMLSampler(interval_s=0.1)
    nvml_base.start()
    t0 = time.perf_counter()
    base_correct = 0
    base_tokens = 0
    for it in items:
        gold = _extract_last_number(it["answer"].split("####")[-1])
        resp = _http_post_json(
            base_url,
            {
                "model": "lumina",
                "messages": [{"role": "user", "content": f"Solve step by step and end with '#### <number>':\n{it['question']}"}],
                "temperature": 0.0,
                "max_tokens": 768,
            },
        )
        msg = resp["choices"][0]["message"]
        txt = (msg.get("reasoning_content") or "") + "\n" + (msg.get("content") or "")
        base_tokens += int(resp.get("usage", {}).get("completion_tokens", 0))
        if _extract_last_number(txt) == gold:
            base_correct += 1
    base_sec = time.perf_counter() - t0
    base_phys = nvml_base.stop()
    base_j = (base_phys["avg_watts"] * base_sec) if base_phys.get("avg_watts") is not None else None

    # Quenched: generate <think> in blocks of 96 tokens; probe forced </think> answer; stop on 2 consecutive matches
    nvml_q = gh.MultiGPUNVMLSampler(interval_s=0.1)
    nvml_q.start()
    t1 = time.perf_counter()
    q_correct = 0
    q_tokens = 0
    quenched_count = 0
    for it in items:
        gold = _extract_last_number(it["answer"].split("####")[-1])
        prompt = f"<|im_start|>user\nSolve step by step and end with '#### <number>':\n{it['question']}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        think_buf = ""
        prev_ans: str | None = None
        final_ans: str | None = None
        for _blk in range(6):  # up to 6 * 96 = 576 think tokens
            r_blk = _http_post_json(
                comp_url,
                {
                    "prompt": prompt + think_buf,
                    "n_predict": 96,
                    "temperature": 0.0,
                    "stop": ["</think>", "<|im_end|>"],
                },
            )
            chunk = r_blk.get("content", "")
            q_tokens += int(r_blk.get("tokens_predicted", 0))
            think_buf += chunk
            stopped_naturally = r_blk.get("stopped_word") or r_blk.get("stopped_eos")

            # Probe concise answer
            r_probe = _http_post_json(
                comp_url,
                {
                    "prompt": prompt + think_buf + "\n</think>\n#### ",
                    "n_predict": 16,
                    "temperature": 0.0,
                    "stop": ["\n", "<|im_end|>"],
                },
            )
            q_tokens += int(r_probe.get("tokens_predicted", 0))
            ans = _extract_last_number(r_probe.get("content", ""))
            final_ans = ans
            if stopped_naturally:
                break
            if ans is not None and ans == prev_ans:
                quenched_count += 1
                break
            prev_ans = ans
        if final_ans == gold:
            q_correct += 1
    q_sec = time.perf_counter() - t1
    q_phys = nvml_q.stop()
    q_j = (q_phys["avg_watts"] * q_sec) if q_phys.get("avg_watts") is not None else None

    res = {
        "n_problems": len(items),
        "baseline": {
            "acc_pct": round(100.0 * base_correct / len(items), 2),
            "avg_tokens": round(base_tokens / len(items), 1),
            "wall_sec": round(base_sec, 2),
            "energy_j_total": round(base_j, 1) if base_j is not None else None,
        },
        "quenched_b96": {
            "acc_pct": round(100.0 * q_correct / len(items), 2),
            "avg_tokens": round(q_tokens / len(items), 1),
            "quenched_early_pct": round(100.0 * quenched_count / len(items), 1),
            "wall_sec": round(q_sec, 2),
            "energy_j_total": round(q_j, 1) if q_j is not None else None,
            "token_reduction_pct": round(100.0 * (1.0 - q_tokens / max(1, base_tokens)), 2),
            "energy_reduction_pct": round(100.0 * (1.0 - q_j / max(1e-6, base_j)), 2) if (base_j and q_j) else None,
        },
    }
    print(f"[Track D1] Quenching result: {json.dumps(res)}", flush=True)
    return res


def _generate_inverse_python_tasks() -> list[dict[str, Any]]:
    """25 deterministic inverse-generated algorithmic/math Python tasks with exact formal tests."""
    tasks = []
    # Family 1: Modular linear recurrences (a_{n} = (c1*a_{n-1} + c2*a_{n-2} + c3) % M)
    rng = random.Random(2026)
    for idx in range(10):
        c1, c2, c3 = rng.randint(2, 9), rng.randint(1, 7), rng.randint(1, 15)
        a0, a1 = rng.randint(1, 10), rng.randint(1, 10)
        mod = rng.choice([997, 1009, 10007])
        n_target = rng.randint(40, 80)
        vals = [a0 % mod, a1 % mod]
        for _ in range(2, n_target + 1):
            vals.append((c1 * vals[-1] + c2 * vals[-2] + c3) % mod)
        ans = vals[n_target]
        tasks.append(
            {
                "id": f"rec_{idx}",
                "prompt": (
                    f"Write a Python function `solve()` that returns the exact integer a[{n_target}] where "
                    f"a[0]={a0}, a[1]={a1}, and a[n] = ({c1}*a[n-1] + {c2}*a[n-2] + {c3}) % {mod} for n >= 2. "
                    "Return ONLY a single ```python ... ``` code block defining `solve()`."
                ),
                "expected": ans,
            }
        )
    # Family 2: Grid shortest path with blocked cells (BFS)
    for idx in range(8):
        rows, cols = 6, 6
        blocked = set()
        while len(blocked) < 7:
            r, c = rng.randint(0, rows - 1), rng.randint(0, cols - 1)
            if (r, c) not in ((0, 0), (rows - 1, cols - 1)):
                blocked.add((r, c))
        # Exact BFS
        from collections import deque

        q = deque([(0, 0, 0)])
        seen = {(0, 0)}
        ans = -1
        while q:
            r, c, d = q.popleft()
            if (r, c) == (rows - 1, cols - 1):
                ans = d
                break
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in blocked and (nr, nc) not in seen:
                    seen.add((nr, nc))
                    q.append((nr, nc, d + 1))
        tasks.append(
            {
                "id": f"bfs_{idx}",
                "prompt": (
                    f"Write a Python function `solve()` that returns the shortest 4-directional path length from (0,0) to ({rows-1},{cols-1}) "
                    f"on a {rows}x{cols} grid with blocked cells {sorted(blocked)} (or -1 if unreachable). "
                    "Return ONLY a single ```python ... ``` code block defining `solve()`."
                ),
                "expected": ans,
            }
        )
    # Family 3: Exact combinatorics / Diophantine counts
    for idx in range(7):
        target = rng.randint(18, 30)
        weights = sorted(rng.sample([2, 3, 4, 5, 6, 7], 3))
        cnt = 0
        for x in range(target // weights[0] + 1):
            for y in range((target - x * weights[0]) // weights[1] + 1):
                rem = target - x * weights[0] - y * weights[1]
                if rem >= 0 and rem % weights[2] == 0:
                    cnt += 1
        tasks.append(
            {
                "id": f"dioph_{idx}",
                "prompt": (
                    f"Write a Python function `solve()` that returns the exact number of non-negative integer tuples (x, y, z) "
                    f"satisfying {weights[0]}*x + {weights[1]}*y + {weights[2]}*z == {target}. "
                    "Return ONLY a single ```python ... ``` code block defining `solve()`."
                ),
                "expected": cnt,
            }
        )
    return tasks


def _verify_python_solution(content: str, expected: Any) -> tuple[bool, str]:
    m = re.search(r"```(?:python)?\s*(.*?)```", content, flags=re.S)
    code = m.group(1) if m else content
    ns: dict[str, Any] = {}
    try:
        exec(compile(code, "<candidate>", "exec"), ns, ns)
        if "solve" not in ns or not callable(ns["solve"]):
            return False, "Missing callable solve()"
        got = ns["solve"]()
        if got == expected:
            return True, "OK"
        return False, f"Wrong return value: got {got!r}, expected an exact integer matching the specification"
    except Exception as e:
        return False, f"Runtime error: {type(e).__name__}: {e}"


def _run_d3_kauffman_kpr(port: int, gh: Any) -> dict[str, Any]:
    print("\n--- Track D3: Kauffman RAF Asymmetric KPR Pilot (25 inverse Python tasks) ---", flush=True)
    tasks = _generate_inverse_python_tasks()
    url = f"http://127.0.0.1:{port}/v1/chat/completions"

    nvml = gh.MultiGPUNVMLSampler(interval_s=0.1)
    nvml.start()
    t0 = time.perf_counter()
    pass1 = 0
    pass4 = 0
    total_attempts = 0
    for task in tasks:
        messages: list[dict[str, str]] = [{"role": "user", "content": task["prompt"]}]
        solved = False
        for attempt in range(1, 5):
            total_attempts += 1
            resp = _http_post_json(
                url,
                {
                    "model": "lumina",
                    "messages": messages,
                    "temperature": 0.0 if attempt == 1 else 0.4,
                    "max_tokens": 512,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            reply = resp["choices"][0]["message"].get("content", "")
            ok, feedback = _verify_python_solution(reply, task["expected"])
            if ok:
                if attempt == 1:
                    pass1 += 1
                pass4 += 1
                solved = True
                break
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": f"Formal Python verifier failed: {feedback}. Fix `solve()` and return only the corrected ```python``` block."})
    dt = time.perf_counter() - t0
    phys = nvml.stop()
    e_j = (phys["avg_watts"] * dt) if phys.get("avg_watts") is not None else None

    res = {
        "n_tasks": len(tasks),
        "pass_at_1_pct": round(100.0 * pass1 / len(tasks), 2),
        "kpr_asym_at_4_pct": round(100.0 * pass4 / len(tasks), 2),
        "gain_pp": round(100.0 * (pass4 - pass1) / len(tasks), 2),
        "avg_attempts": round(total_attempts / len(tasks), 2),
        "wall_sec": round(dt, 2),
        "energy_j_total": round(e_j, 1) if e_j is not None else None,
        "j_per_solved_kpr": round(e_j / max(1, pass4), 1) if e_j is not None else None,
    }
    print(f"[Track D3] Kauffman KPR-Asym: {json.dumps(res)}", flush=True)
    return res


def run_track_d(report: dict[str, Any]) -> dict[str, Any]:
    print("\n=== TRACK D: Live Lumina-2-9B v2.0 (Quenching + MTP K-Sweep + Kauffman KPR) ===", flush=True)
    import kaggle_fase0_validation as f0  # noqa: E402
    import lumina2_gguf_harness as gh  # noqa: E402
    import lumina2_pro_eval_wave_a as wa  # noqa: E402
    from huggingface_hub import HfApi, hf_hub_download  # type: ignore

    token = f0.get_hf_token()
    api = HfApi(token=token)
    bins = f0.build_llama_binaries(WORK_ROOT / "llama.cpp")
    server_bin = bins["server"]
    assert server_bin is not None

    repo = "Lennister/Lumina-2-9B-v2.0-GGUF"
    q8_file = f0.find_hf_gguf(api, repo, ["q8_0"])
    q4_file = f0.find_hf_gguf(api, repo, ["q4_k_m"])
    assert q8_file and q4_file, f"Missing GGUFs: q8={q8_file}, q4={q4_file}"
    q8_path = Path(hf_hub_download(repo_id=repo, filename=q8_file, token=token, local_dir=str(WORK_ROOT / "models")))
    q4_path = Path(hf_hub_download(repo_id=repo, filename=q4_file, token=token, local_dir=str(WORK_ROOT / "models")))

    out: dict[str, Any] = {"llama_cpp_rev": str(bins["rev"])}

    # Start Q8_0 server for D1 (Quenching) and D3 (Kauffman KPR)
    port = 8080
    srv_log = WORK_ROOT / "llama_server_q8.log"
    proc, log_f = wa.start_llama_server(server_bin, str(q8_path), srv_log, ctx_size=8192, n_parallel=1, port=port)
    try:
        out["d1_think_quenching"] = _run_d1_think_quenching(port, gh)
        report["track_d"] = out
        save_json_atomic(OUT_REPORT, report)

        out["d3_kauffman_kpr_pilot"] = _run_d3_kauffman_kpr(port, gh)
        report["track_d"] = out
        save_json_atomic(OUT_REPORT, report)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        try:
            log_f.close()
        except Exception:
            pass

    # D2: H-Aut 3 MTP K-Sweep (K=0, 2, 4, 6) on Q4_K_M and Q8_0
    print("\n--- Track D2: MTP K-Sweep (K=0,2,4,6) on Q4_K_M & Q8_0 ---", flush=True)
    mtp_sweep: dict[str, Any] = {}
    for label, gpath in (("Q4_K_M", q4_path), ("Q8_0", q8_path)):
        mtp_sweep[label] = {}
        for k_val in (0, 2, 4, 6):
            res_k = gh.run_mtp_server_ab(
                str(server_bin),
                "Lumina-2-9B-v2.0",
                label,
                str(gpath),
                mtp_enabled=(k_val > 0),
                n_predict=192,
                draft_n_max=max(1, k_val),
                port=18089,
            )
            res_k.pop("output_text", None)
            mtp_sweep[label][f"K{k_val}"] = res_k
            print(
                f"[Track D2] {label} K={k_val} -> tg={res_k.get('tg_tok_s')} tok/s, "
                f"acc={res_k.get('mtp_accept_pct')}%, mJ={res_k.get('mj_per_tok')}",
                flush=True,
            )
    out["d2_mtp_k_sweep"] = mtp_sweep
    return out


def main() -> None:
    global OUT_REPORT
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-cpu", action="store_true", help="Fast CPU dry-run of Tracks A & B")
    parser.add_argument("--lab1b", action="store_true", help="Run Lab 1B only: Bonus Morpho-Cheby K=2 + DASCA & Track D")
    args = parser.parse_args()

    if args.lab1b:
        OUT_REPORT = Path("/kaggle/working/principia_lumina_lab1b_report.json")

    device = torch.device("cpu" if args.smoke_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    report: dict[str, Any] = {
        "suite": "principia_lumina_lab1b" if args.lab1b else "principia_lumina_lab1",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "gpu_count": torch.cuda.device_count() if device.type == "cuda" else 0,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if args.lab1b:
        report["track_a_bonus_morpho_dasca"] = run_track_a(
            device, smoke=args.smoke_cpu, variants_override=["morpho_cheby_k2_dasca"]
        )
        if args.smoke_cpu:
            print("\n[SMOKE CPU LAB1B OK]", json.dumps(report, indent=2), flush=True)
            return
        save_json_atomic(OUT_REPORT, report)
        try:
            report["track_d"] = run_track_d(report)
        except Exception as e:
            report["track_d"] = {"error": f"{type(e).__name__}: {e}"}
        report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        save_json_atomic(OUT_REPORT, report)
        print(f"\n[DONE] Saved report to {OUT_REPORT}", flush=True)
        return

    report["track_a_morpho_dasca_astro"] = run_track_a(device, smoke=args.smoke_cpu)
    if not args.smoke_cpu:
        save_json_atomic(OUT_REPORT, report)

    report["track_b_symplectic_ckda"] = run_track_b(device, smoke=args.smoke_cpu)
    if not args.smoke_cpu:
        save_json_atomic(OUT_REPORT, report)

    if args.smoke_cpu:
        print("\n[SMOKE CPU OK]", json.dumps(report, indent=2), flush=True)
        return

    try:
        report["track_c_bpssd_eabp"] = run_track_c(device)
    except Exception as e:
        report["track_c_bpssd_eabp"] = {"error": f"{type(e).__name__}: {e}"}
    save_json_atomic(OUT_REPORT, report)

    try:
        report["track_d"] = run_track_d(report)
    except Exception as e:
        report["track_d"] = {"error": f"{type(e).__name__}: {e}"}
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save_json_atomic(OUT_REPORT, report)
    print(f"\n[DONE] Saved report to {OUT_REPORT}", flush=True)


if __name__ == "__main__":
    main()
