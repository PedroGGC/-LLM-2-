"""Onda 8 (H4 Kill-Switch) — WY-Chunked Antikythera Action-Angle CKDA (2x T4).

Part 1 (~2 min, GPU 0):
  - Exact CUDA forward/backward parity vs sequential AntikytheraCKDALayer (max_abs_err < 1e-4).
  - Real 65M 3:1 Hybrid (dim=512, L=12, H=8, hidden=1536, pure SwiGLU) training throughput sweep
    for chunk_size in {32, 64} (AMP FP16 + FP32 recurrence state) vs 824 tok/s (Onda 7 Python loop)
    and 15,799 tok/s (baseline_dense_bpe).

Part 2 (~2 min, GPU 0):
  - Exact Lab 1 Track B 4x OOD Associative Recall (vocab=96, dim=128, H=8, action_heads=2,
    train_len=192, steps=450, eval T=192/384/768) verifying >= 95% at T=768.

Part 3 (~16-20 min, GPU 0 & GPU 1 in parallel, 15M unique FineWeb-Edu tokens, step=915):
  - GPU 0: h4_sack_interleaved (9L ChunkedAntikytheraCKDA + 3L RoPE at L=3,7,11; pure SwiGLU)
  - GPU 1: h4_sack_top3        (9L ChunkedAntikytheraCKDA + 3L RoPE at L=9,10,11; pure SwiGLU)
  Compares both against Onda 7B step=915 refs (baseline_dense_bpe=251.94, sl_swiglu_kv2=239.89).
"""

from __future__ import annotations

import argparse
import gc
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any, Literal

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
from kaggle_principia_lumina_lab1 import make_recall_batch  # noqa: E402
from llm2.research.onda8_chunked_ckda import (  # noqa: E402
    ChunkedAntikytheraCKDALayer,
    HybridAntikytheraLM,
    count_unique_params,
)
from llm2.research.principia_lab3a import AntikytheraCKDALayer  # noqa: E402
from llm2.research.principia_primitives import RMSNormFP32  # noqa: E402

OUT_DIR = Path("/kaggle/working")
OUT_REPORT = OUT_DIR / "onda8_h4_killswitch_report.json"

ONDA7B_H1_REF_15M = {
    "baseline_dense_bpe_fw_ppl": 251.94,
    "baseline_dense_bpe_wt_ppl": 1250.21,
    "sl_swiglu_kv2_fw_ppl": 239.89,
    "sl_swiglu_kv2_wt_ppl": 1165.46,
    "onda7_python_loop_tok_s": 824.0,
    "baseline_dense_train_tok_s": 15799.4,
}


def run_part1_parity_and_throughput(*, smoke: bool) -> dict[str, Any]:
    """Part 1: Exact numerical parity vs sequential + 65M chunk_size={32, 64} throughput sweep."""
    device = torch.device("cpu" if smoke or not torch.cuda.is_available() else "cuda:0")
    use_amp = device.type == "cuda"

    # 1A. Forward & backward parity vs sequential AntikytheraCKDALayer
    seed_all(42)
    p_dim = 64 if smoke else 512
    p_heads = 4 if smoke else 8
    p_act = 1 if smoke else 2
    p_bsz = 2 if smoke else 4
    p_seq = 32 if smoke else 256

    seq_layer = AntikytheraCKDALayer(p_dim, n_heads=p_heads, action_heads=p_act).to(device)
    parity: dict[str, Any] = {}
    for cs in (32, 64):
        chk_layer = ChunkedAntikytheraCKDALayer(p_dim, n_heads=p_heads, action_heads=p_act, chunk_size=cs).to(device)
        chk_layer.load_state_dict(seq_layer.state_dict())
        x1 = torch.randn(p_bsz, p_seq, p_dim, device=device, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        seq_layer.zero_grad(set_to_none=True)
        chk_layer.zero_grad(set_to_none=True)

        y1 = seq_layer(x1)
        y2 = chk_layer(x2)
        fwd_err = float((y1 - y2).abs().max().item())
        y1.sum().backward()
        y2.sum().backward()
        assert x1.grad is not None and x2.grad is not None
        grad_err = float((x1.grad - x2.grad).abs().max().item())
        finite = bool(torch.isfinite(y2).all() and torch.isfinite(x2.grad).all())
        parity[f"chunk_{cs}"] = {
            "fwd_max_abs_err": round(fwd_err, 8),
            "grad_max_abs_err": round(grad_err, 8),
            "finite": finite,
        }
        print(f"[Part 1A | chunk={cs}] fwd_err={fwd_err:.2e} | grad_err={grad_err:.2e} | finite={finite}", flush=True)
        del chk_layer, x1, x2, y1, y2
    del seq_layer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 1B. Full 65M 3:1 Hybrid training throughput sweep (chunk_size=32 vs 64)
    dim = 64 if smoke else 512
    n_layers = 4 if smoke else 12
    n_heads = 4 if smoke else 8
    hidden = 128 if smoke else 1536
    vocab = 256 if smoke else 50257
    seq_len = 32 if smoke else 512
    micro_bsz = 4 if smoke else 8
    grad_accum = 2 if smoke else 4
    bench_steps = 2 if smoke else 12

    sweep: dict[str, Any] = {}
    best_cs = 64
    best_tps = -1.0
    for cs in (32, 64):
        seed_all(42)
        m = HybridAntikytheraLM(
            vocab_size=vocab,
            dim=dim,
            n_layers=n_layers,
            n_heads=n_heads,
            hidden_dim=hidden,
            action_heads=max(1, n_heads // 4),
            chunk_size=cs,
            layout="interleaved",
        ).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        batch = torch.randint(0, vocab, (micro_bsz, seq_len + 1), device=device)

        # Warmup 2 steps
        m.train()
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                lg = m(batch[:, :-1])
                loss = F.cross_entropy(lg.float().reshape(-1, vocab), batch[:, 1:].reshape(-1))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        nan_seen = False
        for _ in range(bench_steps):
            opt.zero_grad(set_to_none=True)
            for _a in range(grad_accum):
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lg = m(batch[:, :-1])
                    loss = F.cross_entropy(lg.float().reshape(-1, vocab), batch[:, 1:].reshape(-1)) / float(grad_accum)
                if not torch.isfinite(loss):
                    nan_seen = True
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        toks = bench_steps * grad_accum * micro_bsz * seq_len
        tps = toks / max(1e-6, dt)
        peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1) if device.type == "cuda" else None
        tot_p, bb_p = count_unique_params(m)
        sweep[f"chunk_{cs}"] = {
            "train_tok_s": round(tps, 1),
            "speedup_vs_onda7_loop_x": round(tps / ONDA7B_H1_REF_15M["onda7_python_loop_tok_s"], 2),
            "ratio_vs_dense_baseline": round(tps / ONDA7B_H1_REF_15M["baseline_dense_train_tok_s"], 3),
            "peak_vram_mib": peak_mib,
            "nan_seen": nan_seen,
            "total_unique_params": tot_p,
            "backbone_unique_params": bb_p,
        }
        print(
            f"[Part 1B | chunk={cs}] 65M 3:1 train={tps:.1f} tok/s "
            f"({sweep[f'chunk_{cs}']['speedup_vs_onda7_loop_x']}x vs Onda 7) | peak={peak_mib} MiB | nan={nan_seen}",
            flush=True,
        )
        if tps > best_tps and not nan_seen:
            best_tps = tps
            best_cs = cs
        del m, opt, scaler, batch
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "parity": parity,
        "throughput_sweep": sweep,
        "best_chunk_size": best_cs,
        "best_train_tok_s": round(best_tps, 1),
        "max_fwd_err": max(v["fwd_max_abs_err"] for v in parity.values()),
    }


class ChunkedRecallModel(nn.Module):
    def __init__(self, vocab: int, dim: int, n_heads: int, action_heads: int, chunk_size: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.l1 = ChunkedAntikytheraCKDALayer(dim, n_heads=n_heads, action_heads=action_heads, chunk_size=chunk_size)
        self.l2 = ChunkedAntikytheraCKDALayer(dim, n_heads=n_heads, action_heads=action_heads, chunk_size=chunk_size)
        self.norm = RMSNormFP32(dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        h = h + self.l1(h)
        h = h + self.l2(h)
        return self.head(self.norm(h))


def run_part2_ood_recall(chunk_size: int, *, smoke: bool) -> dict[str, Any]:
    """Part 2: Exact Lab 1 Track B 4x OOD Associative Recall (T=192 -> 384 -> 768)."""
    device = torch.device("cpu" if smoke or not torch.cuda.is_available() else "cuda:0")
    seed_all(42)

    vocab = 96
    dim = 64 if smoke else 128
    n_heads = 4 if smoke else 8
    action_heads = max(1, n_heads // 4)
    train_len = 48 if smoke else 192
    steps = 5 if smoke else 450
    batch_size = 8 if smoke else 32
    eval_lens = [48, 64] if smoke else [192, 384, 768]

    model = ChunkedRecallModel(vocab, dim, n_heads, action_heads, chunk_size=chunk_size).to(device)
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
    if device.type == "cuda":
        torch.cuda.synchronize(device)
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

    print(f"[Part 2 | 4x OOD Recall chunk={chunk_size}] acc={accs} | train_sec={dt:.1f}s (vs 213.5s Lab 1 loop)", flush=True)
    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "chunk_size": chunk_size,
        "train_sec": round(dt, 2),
        "speedup_vs_lab1_loop_x": round(213.54 / max(0.1, dt), 2),
        "recall_acc_pct": accs,
    }


def train_hybrid_worker(
    label: str,
    layout: Literal["interleaved", "top_global"],
    chunk_size: int,
    gpu_idx: int,
    shards: dict[str, Any],
    *,
    max_steps: int,
    eval_every: int,
    max_wall_sec: float,
    smoke: bool,
) -> dict[str, Any]:
    """Part 3 worker: 15M unique FineWeb-Edu tokens (exact Onda 7B step=915 protocol)."""
    device = torch.device(f"cuda:{gpu_idx}" if (not smoke and torch.cuda.is_available()) else "cpu")
    use_amp = device.type == "cuda"
    seed_all(42)

    dim = 64 if smoke else 512
    n_layers = 4 if smoke else 12
    n_heads = 4 if smoke else 8
    hidden = 128 if smoke else 1536
    seq_len = 32 if smoke else 512
    micro_bsz = 4 if smoke else 8
    grad_accum = 2 if smoke else 4
    vocab_size = int(shards["vocab_size"])

    tr_mm = np.memmap(shards["train_path"], dtype=np.uint16, mode="r")
    va_fw = np.fromfile(shards["val_fw_path"], dtype=np.uint16)
    va_wt = np.fromfile(shards["val_wt_path"], dtype=np.uint16)

    m = HybridAntikytheraLM(
        vocab_size=vocab_size,
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        hidden_dim=hidden,
        action_heads=max(1, n_heads // 4),
        chunk_size=chunk_size,
        layout=layout,
    ).to(device)
    tot_p, bb_p = count_unique_params(m)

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
    steps_done = 0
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
        steps_done = step

        elapsed = time.perf_counter() - t_start
        is_last = (step == max_steps) or (elapsed >= max_wall_sec)
        if (step % eval_every == 0) or is_last:
            fw_l, fw_ppl, ev_tps = _eval_array(va_fw, max_chunks=4 if smoke else 64)
            wt_l, wt_ppl, _ = _eval_array(va_wt, max_chunks=4 if smoke else 64)
            toks_seen = steps_done * tok_per_step
            pt = {
                "step": steps_done,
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
                f"[GPU {gpu_idx} | {label:20s}] step={steps_done:4d} ({pt['tokens_seen_m']:5.2f}M tok) | "
                f"FW_PPL={fw_ppl:6.2f} | WT_PPL={wt_ppl:6.2f} | {pt['train_tok_s']:7.1f} tok/s | {elapsed/60:.1f}m",
                flush=True,
            )
        if is_last:
            break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_dt = time.perf_counter() - t_start
    avg_w = nvml.stop() if nvml is not None else None
    total_toks = steps_done * tok_per_step
    peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1) if device.type == "cuda" else None
    energy_j = round(avg_w * total_dt, 1) if avg_w is not None else None
    mj_per_tok = round((energy_j * 1000.0) / max(1, total_toks), 4) if energy_j is not None else None

    return {
        "label": label,
        "layout": layout,
        "global_layers": m.global_layer_indices,
        "chunk_size": chunk_size,
        "gpu_idx": gpu_idx,
        "total_unique_params": tot_p,
        "backbone_unique_params": bb_p,
        "steps_done": steps_done,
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


def _mp_entry(
    label: str,
    layout: Literal["interleaved", "top_global"],
    chunk_size: int,
    gpu_idx: int,
    shards: dict[str, Any],
    max_steps: int,
    eval_every: int,
    max_wall_sec: float,
    smoke: bool,
    out_q: Any,
) -> None:
    res = train_hybrid_worker(
        label,
        layout,
        chunk_size,
        gpu_idx,
        shards,
        max_steps=max_steps,
        eval_every=eval_every,
        max_wall_sec=max_wall_sec,
        smoke=smoke,
    )
    out_q.put((label, res))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-cpu", action="store_true", help="Fast CPU smoke test of Parts 1, 2, and 3")
    args = parser.parse_args()
    smoke = args.smoke_cpu

    report: dict[str, Any] = {
        "suite": "onda8_h4_wy_chunked_antikythera_ckda_killswitch",
        "device": "cpu" if smoke else ("cuda" if torch.cuda.is_available() else "cpu"),
        "gpu_count": 0 if smoke else torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0) if (not smoke and torch.cuda.is_available()) else None,
        "refs_15m": ONDA7B_H1_REF_15M,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    print("\n=== PART 1: Exact Parity vs Sequential + 65M 3:1 Chunk Throughput Sweep (32 vs 64) ===", flush=True)
    p1 = run_part1_parity_and_throughput(smoke=smoke)
    report["part1"] = p1
    if not smoke:
        save_json_atomic(OUT_REPORT, report)

    best_cs = int(p1["best_chunk_size"])
    print(f"\n=== PART 2: 4x OOD Associative Recall (T=192 -> 384 -> 768, chunk_size={best_cs}) ===", flush=True)
    p2 = run_part2_ood_recall(best_cs, smoke=smoke)
    report["part2"] = p2
    if not smoke:
        save_json_atomic(OUT_REPORT, report)

    err_ok = p1["max_fwd_err"] < 1e-4
    ood_key = "T64" if smoke else "T768"
    ood_acc = float(p2["recall_acc_pct"][ood_key])
    ood_ok = ood_acc >= 95.0
    tps = float(p1["best_train_tok_s"])

    if not smoke and not err_ok:
        report["verdict"] = {"overall_killswitch": "KILL", "reason": f"parity_err={p1['max_fwd_err']} >= 1e-4"}
        save_json_atomic(OUT_REPORT, report)
        print(f"[KILL] Aborted before Part 3: {report['verdict']}", flush=True)
        return

    print(f"\n=== PART 3: 15M-Token FineWeb-Edu Parallel Control (interleaved vs top_global, chunk={best_cs}) ===", flush=True)
    target_tokens = 16384 if smoke else 16_000_000
    val_tokens = 1024 if smoke else 131_072
    max_steps = 6 if smoke else 915
    eval_every = 3 if smoke else 305
    max_wall_sec = 30.0 if smoke else 2400.0
    shards = prepare_token_shards(target_train_tokens=target_tokens, val_tokens=val_tokens, smoke=smoke)

    p3: dict[str, Any] = {}
    if smoke or torch.cuda.device_count() < 2:
        p3["h4_sack_interleaved"] = train_hybrid_worker(
            "h4_sack_interleaved", "interleaved", best_cs, 0, shards, max_steps=max_steps, eval_every=eval_every, max_wall_sec=max_wall_sec, smoke=smoke
        )
        p3["h4_sack_top3"] = train_hybrid_worker(
            "h4_sack_top3", "top_global", best_cs, 0, shards, max_steps=max_steps, eval_every=eval_every, max_wall_sec=max_wall_sec, smoke=smoke
        )
    else:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        p_a = ctx.Process(
            target=_mp_entry,
            args=("h4_sack_interleaved", "interleaved", best_cs, 0, shards, max_steps, eval_every, max_wall_sec, False, q),
        )
        p_b = ctx.Process(
            target=_mp_entry,
            args=("h4_sack_top3", "top_global", best_cs, 1, shards, max_steps, eval_every, max_wall_sec, False, q),
        )
        p_a.start()
        p_b.start()
        p_a.join()
        p_b.join()
        if p_a.exitcode != 0 or p_b.exitcode != 0:
            raise RuntimeError(f"Part 3 worker failed: interleaved={p_a.exitcode}, top3={p_b.exitcode}")
        while not q.empty():
            k, v = q.get()
            p3[k] = v

    report["part3"] = p3

    if err_ok and ood_ok and tps >= 11000.0:
        status = "PASS"
    elif err_ok and ood_ok and tps >= 8000.0:
        status = "CANDIDATE_MODAL_L4_A100"
    else:
        status = "KILL"

    report["verdict"] = {
        "parity_ok": err_ok,
        "ood_4x_ok": ood_ok,
        "ood_4x_acc_pct": ood_acc,
        "best_chunk_size": best_cs,
        "best_train_tok_s": tps,
        "interleaved_15m_fw_ppl": p3["h4_sack_interleaved"]["final_fw_ppl"],
        "top3_15m_fw_ppl": p3["h4_sack_top3"]["final_fw_ppl"],
        "overall_killswitch": status,
    }
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if smoke:
        print(f"[SMOKE-CPU] Onda 8 H4 Kill-Switch smoke passed! verdict={report['verdict']}", flush=True)
    else:
        save_json_atomic(OUT_REPORT, report)
        print(f"\n[DONE] Saved Onda 8 H4 Kill-Switch report to {OUT_REPORT} | verdict={report['verdict']}", flush=True)


if __name__ == "__main__":
    main()
