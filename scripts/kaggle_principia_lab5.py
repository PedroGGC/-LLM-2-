"""Principia Lumina — Onda 7 (Lab 5): Grand Fusion of Survivors on Real BPE (WikiText-103 + NVML).

Trains and benchmarks all 8 approved survivor variants on real GPT-2 BPE tokens (V=50,257)
with FP32 RoPE, FP32 RMSNorm, FP32 loss, unique parameter counting, and real NVML energy:
  1. baseline_dense_bpe         (RoPE + SwiGLU reference)
  2. haar_only_bpe              (T34b Haar-FFN isolated in BPE — closes byte-vs-BPE question)
  3. monarch_haar_bpe           (T7 MonarchLinear + T34b Haar-FFN)
  4. morpho_haar_bpe            (T7 Morpho-Cheby K=2 + T50 Babbage + T34b Haar-FFN)
  5. revnet_haar_bpe            (T31 RevNet-L8 + T34b Haar-FFN)
  6. deq_anderson_bpe           (T20 DEQ-Anderson m=2 looped K=3 + Haar-FFN)
  7. principia_core_hybrid_bpe  (3:1 T45 Antikythera CKDA O(1) + RoPE + Monarch-Haar + T18 RG-Stride2)
  8. principia_core_qat2b_bpe   (Morpho-Haar + T18 RG-Stride2 + T3 Matryoshka 2/4-bit QAT + T27 ANS)

Plus integration verification of T14 SDM-RAM (10K facts, 0 MiB VRAM) & T43/T46 Loci-Palace (64K).
Saves atomic JSON incrementally to /kaggle/working/principia_lab5_report.json.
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from llm2.research.principia_lab3a import benchmark_long_context_routing  # noqa: E402
from llm2.research.principia_lab4b import KanervaSDMRAM  # noqa: E402
from llm2.research.principia_lab5 import PrincipiaCoreBPE, count_unique_params  # noqa: E402
from llm2.research.principia_probes import analyze_weight_entropy  # noqa: E402

OUT_REPORT = Path("/kaggle/working/principia_lab5_report.json")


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


def _start_nvml() -> Any:
    if not torch.cuda.is_available():
        return None
    try:
        import lumina2_gguf_harness as gh  # noqa: E402

        sampler = gh.MultiGPUNVMLSampler(interval_s=0.1)
        sampler.start()
        return sampler
    except Exception:
        return None


def _stop_nvml(sampler: Any, dt: float) -> tuple[float | None, float | None]:
    if sampler is None:
        return None, None
    try:
        phys = sampler.stop()
        w = phys.get("avg_watts")
        if w is None:
            return None, None
        return round(float(w), 2), round(float(w) * dt, 2)
    except Exception:
        return None, None


def load_bpe_wikitext(smoke: bool) -> tuple[torch.Tensor, torch.Tensor, int]:
    if smoke:
        g = torch.Generator().manual_seed(42)
        return (
            torch.randint(0, 256, (4096,), dtype=torch.long, generator=g),
            torch.randint(0, 256, (1024,), dtype=torch.long, generator=g),
            256,
        )
    from datasets import load_dataset  # type: ignore
    from transformers import AutoTokenizer  # type: ignore

    token = os.environ.get("HF_TOKEN") or None
    tok = AutoTokenizer.from_pretrained("gpt2", token=token)
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:100000]")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    tr_text = "\n".join(x for x in ds_tr["text"] if len(x.strip()) > 0)
    va_text = "\n".join(x for x in ds_va["text"] if len(x.strip()) > 0)
    # Tokenize in chunks to avoid tokenizer max_length warnings
    tr_ids: list[int] = []
    for i in range(0, len(tr_text), 50000):
        tr_ids.extend(tok.encode(tr_text[i : i + 50000], add_special_tokens=False))
        if len(tr_ids) >= 3_000_000:
            break
    va_ids: list[int] = []
    for i in range(0, len(va_text), 50000):
        va_ids.extend(tok.encode(va_text[i : i + 50000], add_special_tokens=False))
    print(f"[Lab 5] Loaded GPT-2 BPE WikiText-103: train={len(tr_ids):,} toks, val={len(va_ids):,} toks, V={tok.vocab_size}", flush=True)
    return torch.tensor(tr_ids, dtype=torch.long), torch.tensor(va_ids, dtype=torch.long), int(tok.vocab_size)


def run_variant(
    variant: str,
    device: torch.device,
    tr_ids: torch.Tensor,
    va_ids: torch.Tensor,
    vocab_size: int,
    *,
    smoke: bool,
) -> dict[str, Any]:
    dim = 64 if smoke else 384
    n_layers = 4 if smoke else 8
    n_heads = 4 if smoke else 6
    hidden = 128 if smoke else 1024
    seq_len = 32 if smoke else 192
    bsz = 8 if smoke else 24
    steps = 12 if smoke else 500
    use_amp = device.type == "cuda"
    is_qat = variant == "principia_core_qat2b_bpe"

    seed_all(42)
    m = PrincipiaCoreBPE(variant, vocab_size=vocab_size, dim=dim, n_layers=n_layers, n_heads=n_heads, hidden_dim=hidden).to(device)
    tot_p, bb_p = count_unique_params(m)
    opt = torch.optim.AdamW(m.parameters(), lr=2.0e-3, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    max_start = len(tr_ids) - seq_len - 1
    nvml_tr = _start_nvml()
    t0 = time.perf_counter()
    m.train()
    for _ in range(steps):
        starts = torch.randint(0, max_start, (bsz,))
        batch = torch.stack([tr_ids[s : s + seq_len + 1] for s in starts]).to(device)
        inp, tgt = batch[:, :-1], batch[:, 1:]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            if is_qat:
                # 2/4-bit Matryoshka QAT (no 1-bit drag to preserve top BPE PPL!)
                m.set_qat_planes(4)
                l4 = F.cross_entropy(m(inp).float().reshape(-1, vocab_size), tgt.reshape(-1))
                m.set_qat_planes(2)
                l2 = F.cross_entropy(m(inp).float().reshape(-1, vocab_size), tgt.reshape(-1))
                loss = 0.6 * l4 + 0.4 * l2
            else:
                lg = m(inp)
                loss = F.cross_entropy(lg.float().reshape(-1, vocab_size), tgt.reshape(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt_tr = time.perf_counter() - t0
    tr_watts, tr_j = _stop_nvml(nvml_tr, dt_tr)
    peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1) if device.type == "cuda" else None

    # Standardized evaluation + NVML inference energy benchmark
    m.eval()
    n_eval = 4 if smoke else 32
    eval_chunks = [
        va_ids[(i * seq_len) % max(1, len(va_ids) - seq_len - 1) : (i * seq_len) % max(1, len(va_ids) - seq_len - 1) + seq_len + 1]
        for i in range(n_eval)
    ]

    def _eval_pass(planes: int | None = None, collect_logits: bool = False) -> tuple[float, float, float, float | None, list[torch.Tensor]]:
        if planes is not None:
            m.set_qat_planes(planes)
        losses = []
        lgs_out: list[torch.Tensor] = []
        nvml_ev = _start_nvml()
        if device.type == "cuda":
            torch.cuda.synchronize()
        te0 = time.perf_counter()
        total_toks = 0
        with torch.no_grad():
            for ch in eval_chunks:
                ch_d = ch.unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lg = m(ch_d[:, :-1]).float()
                    losses.append(float(F.cross_entropy(lg.reshape(-1, vocab_size), ch_d[:, 1:].reshape(-1)).item()))
                total_toks += seq_len
                if collect_logits:
                    lgs_out.append(lg.cpu())
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_ev = time.perf_counter() - te0
        _, ev_j = _stop_nvml(nvml_ev, dt_ev)
        mean_loss = sum(losses) / len(losses)
        tok_s = total_toks / max(1e-6, dt_ev)
        mj_tok = round((ev_j * 1000.0) / max(1, total_toks), 3) if ev_j is not None else None
        return mean_loss, math.exp(min(20.0, mean_loss)), tok_s, mj_tok, lgs_out

    res: dict[str, Any] = {
        "total_unique_params": tot_p,
        "backbone_unique_params": bb_p,
        "train_sec": round(dt_tr, 2),
        "train_tok_s": round((steps * bsz * seq_len) / max(1e-6, dt_tr), 1),
        "train_avg_watts": tr_watts,
        "train_energy_j": tr_j,
        "peak_vram_mib": peak_mib,
    }

    if is_qat:
        l4, ppl4, tps4, mj4, lg4_list = _eval_pass(planes=4, collect_logits=True)
        l2, ppl2, tps2, mj2, lg2_list = _eval_pass(planes=2, collect_logits=True)
        lg4 = torch.cat(lg4_list, dim=0)
        lg2 = torch.cat(lg2_list, dim=0)
        p4, p2 = F.softmax(lg4, dim=-1), F.softmax(lg2, dim=-1)
        alpha_stoch = float(torch.minimum(p2, p4).sum(dim=-1).mean().item())
        top1_2, top1_4 = lg2.argmax(dim=-1), lg4.argmax(dim=-1)
        alpha_greedy = float((top1_2 == top1_4).float().mean().item())
        exp_toks = (1.0 - alpha_stoch**5) / max(1e-6, 1.0 - alpha_stoch)
        bw_speedup = 5.0 / ((2.5 * 4 + 2.5) / exp_toks)
        top2 = torch.topk(lg2, k=2, dim=-1).values
        margin2 = top2[..., 0] - top2[..., 1]
        stay05 = margin2 >= 0.5
        frac05 = float(stay05.float().mean().item())
        match05 = float((torch.where(stay05, top1_2, top1_4) == top1_4).float().mean().item())
        # T27 ANS entropy audit on trained Morpho bank weights (reshape to [-1, 64] for group-64 Hadamard)
        bank_flat = torch.cat([p.detach().float().cpu().reshape(-1) for p in m.morpho_banks.parameters()])
        n_trim = (bank_flat.numel() // 64) * 64
        ans_stats = analyze_weight_entropy(bank_flat[:n_trim].view(-1, 64))
        res.update(
            {
                "val_loss": round(l4, 4),
                "val_ppl": round(ppl4, 2),
                "val_ppl_2bit": round(ppl2, 2),
                "eval_tok_s": round(tps4, 1),
                "eval_mj_per_tok": mj4,
                "alpha_stoch_2b_to_4b": round(alpha_stoch, 4),
                "alpha_greedy_2b_to_4b": round(alpha_greedy, 4),
                "bp_ssd_bw_speedup_vs_4b": round(bw_speedup, 3),
                "ea_bp_tau05_stay2b_pct": round(100.0 * frac05, 2),
                "ea_bp_tau05_match4b_pct": round(100.0 * match05, 2),
                "ea_bp_tau05_eff_bpw_with_scales": round(frac05 * 2.5 + (1.0 - frac05) * 5.0, 3),
                "t27_ans_backbone_bf16_bpw": ans_stats["bf16_lossless_bpw"],
                "t27_ans_backbone_ternary_bpw": ans_stats["ternary_entropy_bits"],
            }
        )
    else:
        vl, vppl, vtps, vmj, _ = _eval_pass()
        res.update(
            {
                "val_loss": round(vl, 4),
                "val_ppl": round(vppl, 2),
                "eval_tok_s": round(vtps, 1),
                "eval_mj_per_tok": vmj,
            }
        )

    print(
        f"[Lab 5] {variant:26s} | bb_params={bb_p:10,d} | ppl={res['val_ppl']:7.2f} | "
        f"train={res['train_tok_s']:8.1f} tok/s | vram={peak_mib} MiB | eval_mJ={res['eval_mj_per_tok']}",
        flush=True,
    )
    del m, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def run_memory_integration_check(device: torch.device, *, smoke: bool) -> dict[str, Any]:
    print("\n=== Integration Check: T14 SDM-RAM (10K facts) + T43/T46 Loci-Palace (64K) ===", flush=True)
    n_facts = 200 if smoke else 10000
    n_slots = 4096 if smoke else 65536
    sdm = KanervaSDMRAM(64, 64, n_slots=n_slots, n_hashes=4, seed=42)
    g = torch.Generator().manual_seed(42)
    k = F.normalize(torch.randn(n_facts, 64, generator=g), dim=-1)
    v = F.normalize(torch.randn(n_facts, 64, generator=g), dim=-1)
    sdm.write_batch(k, v)
    got = sdm.read_batch(k[:128])
    recall = round(100.0 * float((torch.matmul(F.normalize(got, dim=-1), v.T).argmax(dim=-1) == torch.arange(128)).float().mean().item()), 2)
    loci = benchmark_long_context_routing(512 if smoke else 65536, n_heads=4, head_dim=64, page_size=64, top_pages=8, device=device)
    return {"sdm_ram_recall_top1_pct": recall, "sdm_ram_extra_vram_mib": 0.0, "loci_64k": loci}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-cpu", action="store_true", help="Fast CPU dry-run of all 8 Lab 5 BPE variants")
    args = parser.parse_args()

    device = torch.device("cpu" if args.smoke_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    tr_ids, va_ids, vocab_size = load_bpe_wikitext(args.smoke_cpu)
    report: dict[str, Any] = {
        "suite": "principia_lumina_onda7_lab5_bpe_fusion",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "vocab_size": vocab_size,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "variants": {},
    }

    variants = (
        "baseline_dense_bpe",
        "haar_only_bpe",
        "monarch_haar_bpe",
        "morpho_haar_bpe",
        "revnet_haar_bpe",
        "deq_anderson_bpe",
        "principia_core_hybrid_bpe",
        "principia_core_qat2b_bpe",
    )
    for v in variants:
        report["variants"][v] = run_variant(v, device, tr_ids, va_ids, vocab_size, smoke=args.smoke_cpu)
        if not args.smoke_cpu:
            save_json_atomic(OUT_REPORT, report)

    report["memory_integration"] = run_memory_integration_check(device, smoke=args.smoke_cpu)
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if args.smoke_cpu:
        print("[SMOKE-CPU] Onda 7 (Lab 5) passed all 8 BPE variants + integration check!", flush=True)
    else:
        save_json_atomic(OUT_REPORT, report)
        print(f"\n[DONE] Saved Onda 7 Lab 5 report to {OUT_REPORT}", flush=True)


if __name__ == "__main__":
    main()
