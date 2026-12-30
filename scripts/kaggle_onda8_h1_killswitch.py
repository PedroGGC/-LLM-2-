"""Onda 8 (H1 Kill-Switch) — SL-ReLU2-DEQ L2-Residency & 15M-Token FineWeb-Edu Gate (2x T4).

Phase A (~4 min, GPU 0, batch=1, static KV-cache + GPU pos_buf + CUDA Graph after Triton warmup):
  - Fair apples-to-apples INT8 duel (identical triton_quarot.int8_group_linear kernel, group_size=64):
      * 12L Dense INT8        (~41.5 MiB backbone > 4 MiB T4 L2 -> guaranteed DRAM misses)
      * Sandwich-1L-Core INT8 (1L Pre + 1L Core x 10 + 1L Coda; Core ~3.51 MiB < 4 MiB T4 L2 -> L2 hits!)
        tested with kv_refresh_every=0 and kv_refresh_every=2, both backbone-only AND end-to-end.
  - Negative control in FP16 (cuBLAS):
      * 12L Dense FP16 vs Sandwich-1L-Core FP16 (Core ~6.82 MiB > 4 MiB T4 L2) to expose the 4 MiB cliff.

Phase B (~16 min, GPU 0 & GPU 1 in parallel, 15M unique FineWeb-Edu GPT-2 BPE tokens, seed=42):
  - Exact same shard/hyperparams as Onda 7B (step=915 references: baseline_dense_bpe=251.94, deq_anderson_bpe=262.02):
      * GPU 0: sl_swiglu_kv0 (1L Pre + 2L Core x 5 + 1L Coda, L_eff=12, SwiGLU, kv_refresh_every=0)
      * GPU 1: sl_swiglu_kv2 (1L Pre + 2L Core x 5 + 1L Coda, L_eff=12, SwiGLU, kv_refresh_every=2)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from kaggle_principia_lab5b_scaling import (  # noqa: E402
    SingleGPUNVMLSampler,
    prepare_token_shards,
    save_json_atomic,
    seed_all,
)
from llm2.research.onda8_sandwich import (  # noqa: E402
    DenseRoPELM,
    SandwichLoopLM,
    convert_module_linears_to_int8,
    count_unique_params,
)

OUT_DIR = Path("/kaggle/working")
OUT_REPORT = OUT_DIR / "onda8_h1_killswitch_report.json"

# Exact Onda 7B references at 14.99M tokens (step=915, FineWeb-Edu seed=42)
ONDA7B_REF_15M = {
    "baseline_dense_bpe_fw_ppl": 251.94,
    "deq_anderson_bpe_fw_ppl": 262.02,
    "target_60pct_gap_close_fw_ppl": 255.97,  # 262.02 - 0.60 * (262.02 - 251.94)
}


def module_weight_bytes(mod: nn.Module, *, exclude_embed: bool = True) -> int:
    seen: set[int] = set()
    total = 0
    for name, p in mod.named_parameters():
        if exclude_embed and ("embed" in name or "lm_head" in name):
            continue
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel() * p.element_size()
    for name, b in mod.named_buffers():
        if exclude_embed and ("embed" in name or "lm_head" in name or "rope_" in name):
            continue
        if id(b) not in seen:
            seen.add(id(b))
            total += b.numel() * b.element_size()
    return total


def bench_decode_case(
    label: str,
    model: nn.Module,
    *,
    device: torch.device,
    dtype: torch.dtype,
    prefill_len: int,
    gen_steps: int,
    use_cuda_graph: bool,
    backbone_only: bool,
    gpu_idx: int = 0,
) -> dict[str, Any]:
    """Benchmark batch=1 decode with static KV-cache, GPU pos_buf, Triton warmup, and optional CUDA Graph."""
    model.eval()
    max_seq = prefill_len + gen_steps + 16
    kv = model.allocate_kv_cache(max_seq_len=max_seq, device=device, dtype=dtype)  # type: ignore[operator]
    pos_buf = torch.zeros((1,), device=device, dtype=torch.long)

    if backbone_only:
        in_buf = torch.randn((1, 1, model.dim), device=device, dtype=dtype)  # type: ignore[attr-defined]
        step_fn = lambda: model.decode_hidden_step(in_buf, pos_buf, kv)  # type: ignore[operator]
    else:
        in_buf = torch.tensor([[42]], device=device, dtype=torch.long)
        step_fn = lambda: model.decode_step(in_buf, pos_buf, kv)  # type: ignore[operator]

    # 1. Eager prefill (also warms up Triton int8_group_linear JIT kernels across all shapes!)
    with torch.no_grad():
        for t in range(prefill_len):
            pos_buf.fill_(t)
            _ = step_fn()

    # 2. Extra stream warmup & CUDA Graph capture (if CUDA + enabled)
    graph: torch.cuda.CUDAGraph | None = None
    out_buf: torch.Tensor | None = None
    if use_cuda_graph and device.type == "cuda":
        torch.cuda.synchronize(device)
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s), torch.no_grad():
            for w in range(3):
                pos_buf.fill_(prefill_len + w)
                _ = step_fn()
        torch.cuda.current_stream(device).wait_stream(s)
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        pos_buf.fill_(prefill_len)
        with torch.no_grad(), torch.cuda.graph(graph):
            out_buf = step_fn()
        torch.cuda.synchronize(device)

    # 3. Timed + NVML-measured decode over gen_steps advancing GPU pos_buf (never frozen!)
    # Run multiple reps on short CPU smoke or fast CUDA to get stable NVML wattage window (>1.5s on GPU)
    reps = 1 if device.type == "cpu" else 6
    nvml = SingleGPUNVMLSampler(gpu_idx, interval_s=0.1) if device.type == "cuda" else None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if nvml is not None:
        nvml.start()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _rep in range(reps):
            for step in range(gen_steps):
                pos_buf.fill_(prefill_len + step)
                if graph is not None:
                    graph.replay()
                else:
                    out_buf = step_fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    avg_w = nvml.stop() if nvml is not None else None

    assert out_buf is not None and torch.isfinite(out_buf).all(), f"Non-finite output in {label}"
    total_toks = reps * gen_steps
    tok_s = total_toks / max(1e-6, dt)
    ms_per_tok = (dt * 1000.0) / total_toks
    mj_per_tok = (avg_w * dt * 1000.0) / total_toks if avg_w is not None else None
    edp = (mj_per_tok / 1000.0) / tok_s if mj_per_tok is not None else None

    bb_mib = module_weight_bytes(model, exclude_embed=True) / (1024 * 1024)
    core_mib = (
        module_weight_bytes(model.core, exclude_embed=False) / (1024 * 1024)
        if isinstance(model, SandwichLoopLM)
        else bb_mib
    )
    kv_mib = (kv.k.numel() + kv.v.numel()) * kv.k.element_size() / (1024 * 1024)

    res = {
        "label": label,
        "backbone_only": backbone_only,
        "cuda_graph": graph is not None,
        "backbone_mib": round(bb_mib, 3),
        "core_mib": round(core_mib, 3),
        "kv_cache_mib": round(kv_mib, 3),
        "kv_slots": int(model.num_kv_slots),  # type: ignore[attr-defined]
        "tok_s": round(tok_s, 2),
        "ms_per_tok": round(ms_per_tok, 4),
        "avg_watts": avg_w,
        "mj_per_tok": round(mj_per_tok, 3) if mj_per_tok is not None else None,
        "edp": round(edp, 6) if edp is not None else None,
        "wall_sec": round(dt, 3),
    }
    print(
        f"[Phase A | {label:32s}] core={core_mib:5.2f}MiB bb={bb_mib:5.2f}MiB | "
        f"{tok_s:7.1f} tok/s ({ms_per_tok:5.2f} ms) | W={avg_w} | mJ/tok={res['mj_per_tok']}",
        flush=True,
    )
    del kv, graph, out_buf
    return res


def run_phase_a(*, smoke: bool) -> dict[str, Any]:
    """Phase A: Fair INT8-vs-INT8 L2 residency duel + FP16 negative control."""
    device = torch.device("cpu" if smoke or not torch.cuda.is_available() else "cuda:0")
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    dim = 128 if smoke else 512
    n_heads = 4 if smoke else 8
    hidden = 256 if smoke else 1536
    vocab = 256 if smoke else 50257
    prefill = 16 if smoke else 512
    gen = 8 if smoke else 256
    max_seq = prefill + gen + 32

    results: dict[str, Any] = {}

    def _build_and_bench(
        label: str,
        kind: str,
        *,
        quant_int8: bool,
        kv_refresh_every: int = 0,
        backbone_only: bool = True,
    ) -> dict[str, Any]:
        seed_all(42)
        if kind == "dense":
            m: nn.Module = DenseRoPELM(
                vocab_size=vocab, dim=dim, n_layers=12, n_heads=n_heads, hidden_dim=hidden, max_seq_len=max_seq
            )
        else:
            m = SandwichLoopLM(
                vocab_size=vocab,
                dim=dim,
                n_heads=n_heads,
                hidden_dim=hidden,
                core_layers=1,
                n_loops=10,
                kv_refresh_every=kv_refresh_every,
                max_seq_len=max_seq,
            )
        if quant_int8:
            excl = {"lm_head"} if backbone_only else set()
            convert_module_linears_to_int8(m, group_size=64, exclude_names=excl)
        m = m.to(device=device)
        if dtype == torch.float16:
            m = m.half()
        res = bench_decode_case(
            label,
            m,
            device=device,
            dtype=dtype,
            prefill_len=prefill,
            gen_steps=gen,
            use_cuda_graph=(device.type == "cuda"),
            backbone_only=backbone_only,
            gpu_idx=0,
        )
        del m
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return res

    # 1. Core L2 residency duel: INT8 vs INT8 (same triton_quarot kernel, backbone-only -> isolates 3.51 MiB vs 41.5 MiB)
    results["dense_12l_int8_bb"] = _build_and_bench("dense_12l_int8_bb", "dense", quant_int8=True, backbone_only=True)
    results["sandwich_1l_int8_kv0_bb"] = _build_and_bench(
        "sandwich_1l_int8_kv0_bb", "sandwich", quant_int8=True, kv_refresh_every=0, backbone_only=True
    )
    results["sandwich_1l_int8_kv2_bb"] = _build_and_bench(
        "sandwich_1l_int8_kv2_bb", "sandwich", quant_int8=True, kv_refresh_every=2, backbone_only=True
    )

    # 2. End-to-end (including lm_head INT8) for full honesty
    results["dense_12l_int8_e2e"] = _build_and_bench("dense_12l_int8_e2e", "dense", quant_int8=True, backbone_only=False)
    results["sandwich_1l_int8_kv0_e2e"] = _build_and_bench(
        "sandwich_1l_int8_kv0_e2e", "sandwich", quant_int8=True, kv_refresh_every=0, backbone_only=False
    )

    # 3. Negative control: FP16 cuBLAS (1L Core = 6.82 MiB > 4 MiB T4 L2 cliff!)
    results["dense_12l_fp16_bb"] = _build_and_bench("dense_12l_fp16_bb", "dense", quant_int8=False, backbone_only=True)
    results["sandwich_1l_fp16_kv0_bb"] = _build_and_bench(
        "sandwich_1l_fp16_kv0_bb", "sandwich", quant_int8=False, kv_refresh_every=0, backbone_only=True
    )

    # Summary ratios
    d_i8 = results["dense_12l_int8_bb"]
    s_i8 = results["sandwich_1l_int8_kv0_bb"]
    d_fp = results["dense_12l_fp16_bb"]
    s_fp = results["sandwich_1l_fp16_kv0_bb"]
    int8_speedup = round(s_i8["tok_s"] / max(1e-6, d_i8["tok_s"]), 3)
    fp16_speedup = round(s_fp["tok_s"] / max(1e-6, d_fp["tok_s"]), 3)
    int8_mj_delta_pct = (
        round(100.0 * (s_i8["mj_per_tok"] - d_i8["mj_per_tok"]) / max(1e-6, d_i8["mj_per_tok"]), 2)
        if (s_i8["mj_per_tok"] is not None and d_i8["mj_per_tok"] is not None)
        else None
    )
    results["summary"] = {
        "int8_bb_speedup_x": int8_speedup,
        "fp16_bb_speedup_x": fp16_speedup,
        "l2_cliff_ratio_int8_over_fp16": round(int8_speedup / max(1e-6, fp16_speedup), 3),
        "int8_bb_mj_delta_pct": int8_mj_delta_pct,
        "e2e_int8_speedup_x": round(
            results["sandwich_1l_int8_kv0_e2e"]["tok_s"] / max(1e-6, results["dense_12l_int8_e2e"]["tok_s"]), 3
        ),
    }
    return results


def train_sandwich_worker(
    label: str,
    kv_refresh_every: int,
    gpu_idx: int,
    shards: dict[str, Any],
    *,
    max_steps: int,
    eval_every: int,
    smoke: bool,
) -> dict[str, Any]:
    """Phase B worker: 15M unique FineWeb-Edu tokens with exact Onda 7B hyperparams."""
    device = torch.device(f"cuda:{gpu_idx}" if (not smoke and torch.cuda.is_available()) else "cpu")
    use_amp = device.type == "cuda"
    seed_all(42)

    dim = 64 if smoke else 512
    n_heads = 4 if smoke else 8
    hidden = 128 if smoke else 1536
    seq_len = 32 if smoke else 512
    micro_bsz = 4 if smoke else 8
    grad_accum = 2 if smoke else 4  # 16,384 tok/step (identical to Onda 7B)
    vocab_size = int(shards["vocab_size"])

    tr_mm = np.memmap(shards["train_path"], dtype=np.uint16, mode="r")
    va_fw = np.fromfile(shards["val_fw_path"], dtype=np.uint16)
    va_wt = np.fromfile(shards["val_wt_path"], dtype=np.uint16)

    m = SandwichLoopLM(
        vocab_size=vocab_size,
        dim=dim,
        n_heads=n_heads,
        hidden_dim=hidden,
        core_layers=2,
        n_loops=5,  # 1L Pre + 2L Core x 5 + 1L Coda = 12 effective layers
        kv_refresh_every=kv_refresh_every,
        max_seq_len=seq_len + 16,
        ffn_type="swiglu",
    ).to(device)
    tot_p, bb_p = count_unique_params(m)

    # Identical LR schedule to Onda 7B (scaled to 6100 total steps so step 915 matches Onda 7B step 915!)
    base_lr = 6.0e-4
    min_lr = 6.0e-5
    schedule_total = 6 if smoke else 6100
    warmup_steps = min(250, max(2, schedule_total // 20))
    opt = torch.optim.AdamW(m.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def _lr_for_step(step: int) -> float:
        if step < warmup_steps:
            return base_lr * float(step + 1) / float(warmup_steps)
        prog = min(1.0, float(step - warmup_steps) / float(max(1, schedule_total - warmup_steps)))
        return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))

    def _eval_array(arr: np.ndarray, max_chunks: int) -> tuple[float, float, float]:
        m.eval()
        n_ch = min(max_chunks, (len(arr) - 1) // seq_len)
        losses = []
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_e0 = time.perf_counter()
        with torch.no_grad():
            for i in range(n_ch):
                seg = torch.from_numpy(arr[i * seq_len : (i + 1) * seq_len + 1].astype(np.int64)).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lg = m(seg[:, :-1]).float()
                    losses.append(float(F.cross_entropy(lg.reshape(-1, vocab_size), seg[:, 1:].reshape(-1)).item()))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_e = time.perf_counter() - t_e0
        mean_l = sum(losses) / max(1, len(losses))
        m.train()
        return round(mean_l, 4), round(math.exp(min(20.0, mean_l)), 2), round((n_ch * seq_len) / max(1e-6, dt_e), 1)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    nvml = SingleGPUNVMLSampler(gpu_idx) if device.type == "cuda" else None
    if nvml is not None:
        nvml.start()

    tok_per_step = micro_bsz * grad_accum * seq_len
    n_seq_total = (len(tr_mm) - 1) // seq_len
    seq_cursor = 0
    curve: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    m.train()

    for step in range(1, max_steps + 1):
        lr = _lr_for_step(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            rows = []
            for _b in range(micro_bsz):
                idx = (seq_cursor % n_seq_total) * seq_len
                seq_cursor += 1
                rows.append(tr_mm[idx : idx + seq_len + 1].astype(np.int64))
            batch = torch.from_numpy(np.stack(rows, axis=0)).to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                lg = m(batch[:, :-1])
                loss = F.cross_entropy(lg.float().reshape(-1, vocab_size), batch[:, 1:].reshape(-1)) / float(grad_accum)
            scaler.scale(loss).backward()

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if (step % eval_every == 0) or (step == max_steps):
            elapsed = time.perf_counter() - t_start
            fw_l, fw_ppl, ev_tps = _eval_array(va_fw, max_chunks=4 if smoke else 64)
            wt_l, wt_ppl, _ = _eval_array(va_wt, max_chunks=4 if smoke else 64)
            toks_seen = step * tok_per_step
            pt = {
                "step": step,
                "tokens_seen_m": round(toks_seen / 1e6, 2),
                "elapsed_sec": round(elapsed, 1),
                "train_tok_s": round(toks_seen / max(1e-6, elapsed), 1),
                "val_fw_loss": fw_l,
                "val_fw_ppl": fw_ppl,
                "val_wt_loss": wt_l,
                "val_wt_ppl": wt_ppl,
                "eval_tok_s": ev_tps,
            }
            curve.append(pt)
            print(
                f"[GPU {gpu_idx} | {label:16s}] step={step:4d} ({pt['tokens_seen_m']:5.2f}M tok) | "
                f"FW_PPL={fw_ppl:6.2f} | WT_PPL={wt_ppl:6.2f} | {pt['train_tok_s']:7.1f} tok/s | {elapsed/60:.1f}m",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_dt = time.perf_counter() - t_start
    avg_w = nvml.stop() if nvml is not None else None
    total_toks = max_steps * tok_per_step
    peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1) if device.type == "cuda" else None
    energy_j = round(avg_w * total_dt, 1) if avg_w is not None else None
    mj_per_tok = round((energy_j * 1000.0) / max(1, total_toks), 4) if energy_j is not None else None

    return {
        "label": label,
        "kv_refresh_every": kv_refresh_every,
        "kv_slots": int(m.num_kv_slots),
        "gpu_idx": gpu_idx,
        "total_unique_params": tot_p,
        "backbone_unique_params": bb_p,
        "steps_done": max_steps,
        "tokens_seen_m": round(total_toks / 1e6, 2),
        "train_sec": round(total_dt, 1),
        "train_tok_s": round(total_toks / max(1e-6, total_dt), 1),
        "avg_watts": avg_w,
        "train_mj_per_tok": mj_per_tok,
        "peak_vram_mib": peak_mib,
        "final_fw_ppl": curve[-1]["val_fw_ppl"],
        "final_wt_ppl": curve[-1]["val_wt_ppl"],
        "final_eval_tok_s": curve[-1]["eval_tok_s"],
        "curve": curve,
    }


def _mp_entry(label: str, kv_ref: int, gpu_idx: int, shards: dict[str, Any], max_steps: int, eval_every: int, smoke: bool, out_q: Any) -> None:
    res = train_sandwich_worker(label, kv_ref, gpu_idx, shards, max_steps=max_steps, eval_every=eval_every, smoke=smoke)
    out_q.put((label, res))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-cpu", action="store_true", help="Fast CPU smoke test of Phase A and Phase B")
    args = parser.parse_args()
    smoke = args.smoke_cpu

    report: dict[str, Any] = {
        "suite": "onda8_h1_sl_relu2_deq_killswitch",
        "device": "cpu" if smoke else ("cuda" if torch.cuda.is_available() else "cpu"),
        "gpu_count": 0 if smoke else torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0) if (not smoke and torch.cuda.is_available()) else None,
        "onda7b_ref_15m": ONDA7B_REF_15M,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    print("\n=== PHASE A: Fair INT8-vs-INT8 L2 Residency Duel (Static KV + GPU pos_buf + CUDA Graph) ===", flush=True)
    report["phase_a"] = run_phase_a(smoke=smoke)
    if not smoke:
        save_json_atomic(OUT_REPORT, report)

    print("\n=== PHASE B: 15M-Token FineWeb-Edu Parallel Control (kv_refresh_every=0 vs 2) ===", flush=True)
    target_tokens = 16384 if smoke else 16_000_000
    val_tokens = 1024 if smoke else 131_072
    max_steps = 6 if smoke else 915  # 915 * 16,384 = 14.99M tokens -> exact match to Onda 7B step=915!
    eval_every = 3 if smoke else 305  # 5M, 10M, 15M curve points
    shards = prepare_token_shards(target_train_tokens=target_tokens, val_tokens=val_tokens, smoke=smoke)

    phase_b: dict[str, Any] = {}
    if smoke or torch.cuda.device_count() < 2:
        phase_b["sl_swiglu_kv0"] = train_sandwich_worker("sl_swiglu_kv0", 0, 0, shards, max_steps=max_steps, eval_every=eval_every, smoke=smoke)
        phase_b["sl_swiglu_kv2"] = train_sandwich_worker("sl_swiglu_kv2", 2, 0, shards, max_steps=max_steps, eval_every=eval_every, smoke=smoke)
    else:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        p0 = ctx.Process(target=_mp_entry, args=("sl_swiglu_kv0", 0, 0, shards, max_steps, eval_every, False, q))
        p1 = ctx.Process(target=_mp_entry, args=("sl_swiglu_kv2", 2, 1, shards, max_steps, eval_every, False, q))
        p0.start()
        p1.start()
        p0.join()
        p1.join()
        if p0.exitcode != 0 or p1.exitcode != 0:
            raise RuntimeError(f"Phase B worker failed: kv0={p0.exitcode}, kv2={p1.exitcode}")
        while not q.empty():
            k, v = q.get()
            phase_b[k] = v

    report["phase_b"] = phase_b

    # Binary Kill-Switch verdict
    pa_sum = report["phase_a"]["summary"]
    best_ppl = min(phase_b["sl_swiglu_kv0"]["final_fw_ppl"], phase_b["sl_swiglu_kv2"]["final_fw_ppl"])
    pass_a = (
        pa_sum["int8_bb_speedup_x"] >= 1.35
        and (pa_sum["int8_bb_mj_delta_pct"] is not None and pa_sum["int8_bb_mj_delta_pct"] <= -20.0)
        and pa_sum["l2_cliff_ratio_int8_over_fp16"] > 1.0
    )
    pass_b = best_ppl <= ONDA7B_REF_15M["target_60pct_gap_close_fw_ppl"]
    report["verdict"] = {
        "phase_a_pass": bool(pass_a),
        "phase_b_pass": bool(pass_b),
        "best_15m_fw_ppl": best_ppl,
        "overall_killswitch": "PASS" if (pass_a and pass_b) else "KILL",
    }
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if smoke:
        print(f"[SMOKE-CPU] Onda 8 H1 Kill-Switch smoke passed! Phase A summary={pa_sum}", flush=True)
    else:
        save_json_atomic(OUT_REPORT, report)
        print(f"\n[DONE] Saved Onda 8 H1 Kill-Switch report to {OUT_REPORT} | verdict={report['verdict']}", flush=True)


if __name__ == "__main__":
    main()
