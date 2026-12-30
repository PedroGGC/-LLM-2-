"""Onda 8 (H2 Kill-Switch + H4 4x OOD Fix Verification) — AGRE-Offload Bank S (2x T4).

Header (~50s, GPU 0):
  - Re-verifies H4 ChunkedAntikytheraCKDALayer (Action 25% without positional warp / Angle 75%
    with Antikythera-Warp) on exact Lab 1 Track B 4x OOD Recall (T=192 -> 384 -> 768) for both
    action_content_so2=False (0 extra params) and action_content_so2=True (+32K params at d=512).

Phase A (~3 min, GPU 0, batch=1, NVML):
  - Measures real inference overhead of Bank S (256 MiB fp16 pinned Host RAM, 134.2M factual params,
    0 MiB VRAM table) with async PCIe DMA prefetch overlapped with layers 0..5 vs DenseRoPELM pure.

Phase B (~18 min, GPU 0 & GPU 1 in parallel, 15M unique FineWeb-Edu tokens, step=915, 2 threads/worker):
  - GPU 0: agre_65m_134m_ram (d=512, L=12, h=1536, ~66.8M GPU + 134.2M Bank S Host RAM)
  - GPU 1: agre_35m_134m_ram (d=384, L=12, h=1024, ~34M GPU + 134.2M Bank S Host RAM)
  - Dedicated sparse CPU Adagrad LR (1.5e-2) + decoupled WD (0.05) on touched rows + Dropout(0.15).
  - Logs gpu_step_ms, cpu_opt_ms, gate_mean, gate_std, gate_bias, FW_PPL, and WT_PPL (OOD gate!).
"""

from __future__ import annotations

import argparse
import gc
import math
import multiprocessing as mp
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
from kaggle_principia_lumina_lab1 import make_recall_batch  # noqa: E402
from llm2.research.onda8_agre_banks import AGREBankSLM, count_unique_params  # noqa: E402
from llm2.research.onda8_chunked_ckda import ChunkedAntikytheraCKDALayer  # noqa: E402
from llm2.research.onda8_sandwich import DenseRoPELM  # noqa: E402
from llm2.research.principia_primitives import RMSNormFP32  # noqa: E402

OUT_DIR = Path("/kaggle/working")
OUT_REPORT = OUT_DIR / "onda8_h2_killswitch_report.json"

ONDA7B_REF_15M = {
    "baseline_dense_bpe_fw_ppl": 251.94,
    "baseline_dense_bpe_wt_ppl": 1250.21,
    "target_minus_8pct_fw_ppl": 231.78,
}


# ---------------------------------------------------------------------------
# Header: 30-50s verification of H4 Action/Angle 4x OOD fix
# ---------------------------------------------------------------------------


class _H4FixedRecallModel(nn.Module):
    def __init__(self, vocab: int, dim: int, n_heads: int, action_heads: int, *, action_content_so2: bool) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.l1 = ChunkedAntikytheraCKDALayer(
            dim, n_heads=n_heads, action_heads=action_heads, chunk_size=64, action_content_so2=action_content_so2
        )
        self.l2 = ChunkedAntikytheraCKDALayer(
            dim, n_heads=n_heads, action_heads=action_heads, chunk_size=64, action_content_so2=action_content_so2
        )
        self.norm = RMSNormFP32(dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        h = h + self.l1(h)
        h = h + self.l2(h)
        return self.head(self.norm(h))


def run_h4_ood_fix_check(*, smoke: bool) -> dict[str, Any]:
    device = torch.device("cpu" if smoke or not torch.cuda.is_available() else "cuda:0")
    vocab = 96
    dim = 64 if smoke else 128
    n_heads = 4 if smoke else 8
    action_heads = max(1, n_heads // 4)
    train_len = 48 if smoke else 192
    steps = 5 if smoke else 450
    batch_size = 8 if smoke else 32
    eval_lens = [48, 64] if smoke else [192, 384, 768]

    out: dict[str, Any] = {}
    for content_so2 in (False, True):
        key = "action_content_so2_true" if content_so2 else "action_content_so2_false"
        seed_all(42)
        m = _H4FixedRecallModel(vocab, dim, n_heads, action_heads, action_content_so2=content_so2).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
        t0 = time.perf_counter()
        m.train()
        for _ in range(steps):
            x, y, _ = make_recall_batch(batch_size, train_len, device=device)
            opt.zero_grad(set_to_none=True)
            lg = m(x)
            loss = F.cross_entropy(lg.view(-1, vocab), y.view(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0

        m.eval()
        accs: dict[str, float] = {}
        with torch.no_grad():
            for elen in eval_lens:
                correct, total = 0, 0
                for _ in range(2 if smoke else 12):
                    x, y, mask = make_recall_batch(16, elen, device=device)
                    preds = m(x).argmax(dim=-1)
                    correct += int((preds[mask] == y[mask]).sum().item())
                    total += int(mask.sum().item())
                accs[f"T{elen}"] = round(100.0 * correct / max(1, total), 2)
        out[key] = {"train_sec": round(dt, 2), "recall_acc_pct": accs}
        print(f"[Header H4 Fix | {key:24s}] acc={accs} | {dt:.1f}s", flush=True)
        del m, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Phase A: Real batch=1 inference overhead of Bank S async PCIe prefetch
# ---------------------------------------------------------------------------


def run_phase_a_inference_overhead(*, smoke: bool) -> dict[str, Any]:
    device = torch.device("cpu" if smoke or not torch.cuda.is_available() else "cuda:0")
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    dim = 64 if smoke else 512
    n_layers = 4 if smoke else 12
    n_heads = 4 if smoke else 8
    hidden = 128 if smoke else 1536
    vocab = 256 if smoke else 50257
    num_entries = 4096 if smoke else (1 << 20)  # 1,048,576 x 128 fp16 = 256 MiB Host RAM
    engram_dim = 32 if smoke else 128
    prefill = 16 if smoke else 512
    gen = 8 if smoke else 256
    reps = 1 if device.type == "cpu" else 4
    max_seq = prefill + gen + 32

    def _bench(label: str, is_agre: bool) -> dict[str, Any]:
        seed_all(42)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        if is_agre:
            m: nn.Module = AGREBankSLM(
                vocab_size=vocab,
                dim=dim,
                n_layers=n_layers,
                n_heads=n_heads,
                hidden_dim=hidden,
                inject_layer=n_layers // 2,
                num_entries=num_entries,
                engram_dim=engram_dim,
                d_gate=64 if not smoke else 16,
                dropout=0.0,
                max_seq_len=max_seq,
            )
            m.bank_s.prepare_eval_table(use_fp16=(device.type == "cuda"))
        else:
            m = DenseRoPELM(
                vocab_size=vocab,
                dim=dim,
                n_layers=n_layers,
                n_heads=n_heads,
                hidden_dim=hidden,
                max_seq_len=max_seq,
            )
        m = m.to(device)
        if dtype == torch.float16:
            m = m.half()
        m.eval()

        kv = m.allocate_kv_cache(max_seq_len=max_seq, device=device, dtype=dtype)  # type: ignore[operator]
        pos_buf = torch.zeros((1,), device=device, dtype=torch.long)
        tok_buf = torch.tensor([[42]], device=device, dtype=torch.long)

        # Warmup & prefill
        p1, p2 = 0, 0
        with torch.no_grad():
            for t in range(prefill):
                tok_i = (t % (vocab - 1)) + 1
                tok_buf.fill_(tok_i)
                pos_buf.fill_(t)
                if is_agre:
                    _ = m.decode_step(tok_buf, tok_i, p1, p2, pos_buf, kv)  # type: ignore[operator]
                else:
                    _ = m.decode_step(tok_buf, pos_buf, kv)  # type: ignore[operator]
                p2, p1 = p1, tok_i

        nvml = SingleGPUNVMLSampler(0, interval_s=0.1) if device.type == "cuda" else None
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if nvml is not None:
            nvml.start()
        t0 = time.perf_counter()
        out_lg = None
        with torch.no_grad():
            for rep in range(reps):
                for step in range(gen):
                    tok_i = ((prefill + rep * gen + step) % (vocab - 1)) + 1
                    tok_buf.fill_(tok_i)
                    pos_buf.fill_(prefill + step)
                    if is_agre:
                        out_lg = m.decode_step(tok_buf, tok_i, p1, p2, pos_buf, kv)  # type: ignore[operator]
                    else:
                        out_lg = m.decode_step(tok_buf, pos_buf, kv)  # type: ignore[operator]
                    p2, p1 = p1, tok_i
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        avg_w = nvml.stop() if nvml is not None else None
        assert out_lg is not None and torch.isfinite(out_lg).all()

        total_toks = reps * gen
        tok_s = total_toks / max(1e-6, dt)
        ms_tok = (dt * 1000.0) / total_toks
        mj_tok = (avg_w * dt * 1000.0) / total_toks if avg_w is not None else None
        peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else None
        host_mib = round(m.bank_s.host_table_bytes() / (1024 * 1024), 2) if is_agre else 0.0  # type: ignore[union-attr]
        tot_p, bb_p = count_unique_params(m)
        res = {
            "label": label,
            "gpu_total_params": tot_p,
            "gpu_backbone_params": bb_p,
            "host_ram_table_mib": host_mib,
            "peak_vram_mib": peak_vram,
            "tok_s": round(tok_s, 2),
            "ms_per_tok": round(ms_tok, 4),
            "avg_watts": avg_w,
            "mj_per_tok": round(mj_tok, 3) if mj_tok is not None else None,
        }
        print(
            f"[Phase A | {label:22s}] {tok_s:6.1f} tok/s ({ms_tok:5.2f} ms) | "
            f"VRAM={peak_vram} MiB | HostRAM={host_mib} MiB | mJ/tok={res['mj_per_tok']}",
            flush=True,
        )
        del m, kv
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return res

    dense_r = _bench("dense_12l_fp16", is_agre=False)
    agre_r = _bench("agre_12l_banks_fp16", is_agre=True)
    speed_ratio = round(agre_r["tok_s"] / max(1e-6, dense_r["tok_s"]), 4)
    lat_overhead_pct = round(100.0 * (agre_r["ms_per_tok"] - dense_r["ms_per_tok"]) / max(1e-6, dense_r["ms_per_tok"]), 2)
    extra_vram = (
        round(agre_r["peak_vram_mib"] - dense_r["peak_vram_mib"], 2)
        if (agre_r["peak_vram_mib"] is not None and dense_r["peak_vram_mib"] is not None)
        else 0.0
    )
    mj_overhead_pct = (
        round(100.0 * (agre_r["mj_per_tok"] - dense_r["mj_per_tok"]) / max(1e-6, dense_r["mj_per_tok"]), 2)
        if (agre_r["mj_per_tok"] is not None and dense_r["mj_per_tok"] is not None)
        else None
    )
    return {
        "dense": dense_r,
        "agre_bank_s": agre_r,
        "summary": {
            "tok_s_ratio": speed_ratio,
            "latency_overhead_pct": lat_overhead_pct,
            "mj_overhead_pct": mj_overhead_pct,
            "extra_vram_mib": extra_vram,
        },
    }


# ---------------------------------------------------------------------------
# Phase B: 15M-Token FineWeb-Edu Parallel Control (65M + 35M with 134M Bank S)
# ---------------------------------------------------------------------------


def train_agre_worker(
    label: str,
    dim: int,
    n_heads: int,
    hidden_dim: int,
    gpu_idx: int,
    shards: dict[str, Any],
    *,
    max_steps: int,
    eval_every: int,
    smoke: bool,
) -> dict[str, Any]:
    # Pin 2 threads per worker (2 workers x 2 threads = 4 Kaggle vCPUs -> zero thread thrashing!)
    torch.set_num_threads(2)
    device = torch.device(f"cuda:{gpu_idx}" if (not smoke and torch.cuda.is_available()) else "cpu")
    use_amp = device.type == "cuda"
    seed_all(42)

    n_layers = 4 if smoke else 12
    seq_len = 32 if smoke else 512
    micro_bsz = 4 if smoke else 8
    grad_accum = 2 if smoke else 4
    vocab_size = int(shards["vocab_size"])
    num_entries = 4096 if smoke else (1 << 20)  # 1,048,576 x 128 = 134.2M factual params in Host RAM
    engram_dim = 32 if smoke else 128

    tr_mm = np.memmap(shards["train_path"], dtype=np.uint16, mode="r")
    va_fw = np.fromfile(shards["val_fw_path"], dtype=np.uint16)
    va_wt = np.fromfile(shards["val_wt_path"], dtype=np.uint16)

    m = AGREBankSLM(
        vocab_size=vocab_size,
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        hidden_dim=hidden_dim,
        inject_layer=n_layers // 2,
        num_entries=num_entries,
        engram_dim=engram_dim,
        d_gate=16 if smoke else 64,
        dropout=0.15,
        max_seq_len=seq_len + 16,
    ).to(device)
    tot_p, bb_p = count_unique_params(m)
    host_params = int(m.bank_s.host_table.numel())

    # GPU AdamW matches Onda 7B schedule (6100 total steps); Bank S gets dedicated sparse CPU Adagrad LR!
    base_lr = 6.0e-4
    min_lr = 6.0e-5
    bank_base_lr = 1.5e-2
    bank_min_lr = 3.0e-3
    bank_wd = 0.05
    schedule_total = 6 if smoke else 6100
    warmup_steps = min(250, max(2, schedule_total // 20))

    opt = torch.optim.AdamW(m.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def _sched(step: int, hi: float, lo: float) -> float:
        if step < warmup_steps:
            return hi * float(step + 1) / float(warmup_steps)
        prog = min(1.0, float(step - warmup_steps) / float(max(1, schedule_total - warmup_steps)))
        return lo + 0.5 * (hi - lo) * (1.0 + math.cos(math.pi * prog))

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
    gpu_ms_acc = 0.0
    cpu_ms_acc = 0.0
    int_steps = 0
    m.train()

    for step in range(1, max_steps + 1):
        lr = _sched(step - 1, base_lr, min_lr)
        b_lr = _sched(step - 1, bank_base_lr, bank_min_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr

        t_g0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        m.bank_s.clear_pending_grads()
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
            m.bank_s.capture_microbatch_grad()

        cur_scale = float(scaler.get_scale()) if use_amp else 1.0
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_g1 = time.perf_counter()

        # Sparse CPU Adagrad update strictly on touched rows (skipped cleanly if GradScaler backed off)
        new_scale = float(scaler.get_scale()) if use_amp else 1.0
        if new_scale >= cur_scale:
            m.bank_s.sparse_adagrad_step(lr=b_lr, weight_decay=bank_wd, grad_scale=cur_scale)
        else:
            m.bank_s.clear_pending_grads()
        t_c1 = time.perf_counter()

        gpu_ms_acc += (t_g1 - t_g0) * 1000.0
        cpu_ms_acc += (t_c1 - t_g1) * 1000.0
        int_steps += 1

        if (step % eval_every == 0) or (step == max_steps):
            elapsed = time.perf_counter() - t_start
            g_mean = round(m.bank_s.last_gate_mean, 4)
            g_std = round(m.bank_s.last_gate_std, 4)
            g_bias = round(float(m.bank_s.gate_bias.detach().item()), 4)
            fw_l, fw_ppl, ev_tps = _eval_array(va_fw, max_chunks=4 if smoke else 64)
            wt_l, wt_ppl, _ = _eval_array(va_wt, max_chunks=4 if smoke else 64)
            toks_seen = step * tok_per_step
            avg_gpu_ms = round(gpu_ms_acc / max(1, int_steps), 2)
            avg_cpu_ms = round(cpu_ms_acc / max(1, int_steps), 2)
            gpu_ms_acc, cpu_ms_acc, int_steps = 0.0, 0.0, 0

            pt = {
                "step": step,
                "tokens_seen_m": round(toks_seen / 1e6, 2),
                "elapsed_sec": round(elapsed, 1),
                "train_tok_s": round(toks_seen / max(1e-6, elapsed), 1),
                "gpu_step_ms": avg_gpu_ms,
                "cpu_opt_ms": avg_cpu_ms,
                "gate_mean": g_mean,
                "gate_std": g_std,
                "gate_bias": g_bias,
                "val_fw_loss": fw_l,
                "val_fw_ppl": fw_ppl,
                "val_wt_loss": wt_l,
                "val_wt_ppl": wt_ppl,
                "eval_tok_s": ev_tps,
            }
            curve.append(pt)
            print(
                f"[GPU {gpu_idx} | {label:18s}] step={step:4d} ({pt['tokens_seen_m']:5.2f}M) | "
                f"FW={fw_ppl:6.2f} WT={wt_ppl:7.2f} | gate={g_mean:.3f} (b={g_bias:.2f}) | "
                f"gpu={avg_gpu_ms:6.1f}ms cpu={avg_cpu_ms:5.1f}ms | {elapsed/60:.1f}m",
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
        "gpu_idx": gpu_idx,
        "gpu_total_unique_params": tot_p,
        "gpu_backbone_unique_params": bb_p,
        "host_bank_s_params": host_params,
        "host_bank_s_ram_mib": round(m.bank_s.host_table_bytes() / (1024 * 1024), 1),
        "steps_done": max_steps,
        "tokens_seen_m": round(total_toks / 1e6, 2),
        "train_sec": round(total_dt, 1),
        "train_tok_s": round(total_toks / max(1e-6, total_dt), 1),
        "avg_watts": avg_w,
        "train_mj_per_tok": mj_per_tok,
        "peak_vram_mib": peak_mib,
        "final_fw_ppl": curve[-1]["val_fw_ppl"],
        "final_wt_ppl": curve[-1]["val_wt_ppl"],
        "final_gate_mean": curve[-1]["gate_mean"],
        "final_gate_bias": curve[-1]["gate_bias"],
        "final_gpu_step_ms": curve[-1]["gpu_step_ms"],
        "final_cpu_opt_ms": curve[-1]["cpu_opt_ms"],
        "curve": curve,
    }


def _mp_entry(
    label: str,
    dim: int,
    n_heads: int,
    hidden_dim: int,
    gpu_idx: int,
    shards: dict[str, Any],
    max_steps: int,
    eval_every: int,
    smoke: bool,
    out_q: Any,
) -> None:
    res = train_agre_worker(label, dim, n_heads, hidden_dim, gpu_idx, shards, max_steps=max_steps, eval_every=eval_every, smoke=smoke)
    out_q.put((label, res))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-cpu", action="store_true", help="Fast CPU smoke test of H4 fix check + H2 Phase A & B")
    args = parser.parse_args()
    smoke = args.smoke_cpu

    report: dict[str, Any] = {
        "suite": "onda8_h2_agre_banks_and_h4_ood_fix",
        "device": "cpu" if smoke else ("cuda" if torch.cuda.is_available() else "cpu"),
        "gpu_count": 0 if smoke else torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0) if (not smoke and torch.cuda.is_available()) else None,
        "onda7b_ref_15m": ONDA7B_REF_15M,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    print("\n=== HEADER: H4 Action/Angle Fix Verification (4x OOD T192 -> 384 -> 768) ===", flush=True)
    report["header_h4_fix"] = run_h4_ood_fix_check(smoke=smoke)
    if not smoke:
        save_json_atomic(OUT_REPORT, report)

    print("\n=== PHASE A: H2 Bank S Async PCIe Prefetch batch=1 Inference Overhead (NVML) ===", flush=True)
    report["phase_a"] = run_phase_a_inference_overhead(smoke=smoke)
    if not smoke:
        save_json_atomic(OUT_REPORT, report)

    print("\n=== PHASE B: H2 15M-Token FineWeb-Edu Parallel Control (agre_65m vs agre_35m, 2 threads/worker) ===", flush=True)
    target_tokens = 16384 if smoke else 16_000_000
    val_tokens = 1024 if smoke else 131_072
    max_steps = 6 if smoke else 915
    eval_every = 3 if smoke else 305
    shards = prepare_token_shards(target_train_tokens=target_tokens, val_tokens=val_tokens, smoke=smoke)

    cfg_65m = ("agre_65m_134m_ram", 64 if smoke else 512, 4 if smoke else 8, 128 if smoke else 1536)
    cfg_35m = ("agre_35m_134m_ram", 48 if smoke else 384, 4 if smoke else 6, 96 if smoke else 1024)

    phase_b: dict[str, Any] = {}
    if smoke or torch.cuda.device_count() < 2:
        phase_b[cfg_65m[0]] = train_agre_worker(*cfg_65m, 0, shards, max_steps=max_steps, eval_every=eval_every, smoke=smoke)
        phase_b[cfg_35m[0]] = train_agre_worker(*cfg_35m, 0, shards, max_steps=max_steps, eval_every=eval_every, smoke=smoke)
    else:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        p0 = ctx.Process(target=_mp_entry, args=(*cfg_65m, 0, shards, max_steps, eval_every, False, q))
        p1 = ctx.Process(target=_mp_entry, args=(*cfg_35m, 1, shards, max_steps, eval_every, False, q))
        p0.start()
        p1.start()
        p0.join()
        p1.join()
        if p0.exitcode != 0 or p1.exitcode != 0:
            raise RuntimeError(f"Phase B worker failed: 65m={p0.exitcode}, 35m={p1.exitcode}")
        while not q.empty():
            k, v = q.get()
            phase_b[k] = v

    report["phase_b"] = phase_b

    # Verdicts
    pa = report["phase_a"]["summary"]
    r65 = phase_b["agre_65m_134m_ram"]
    pass_a = (pa["latency_overhead_pct"] <= 5.0) and (pa["extra_vram_mib"] < 5.0)
    pass_b_fw = r65["final_fw_ppl"] <= ONDA7B_REF_15M["target_minus_8pct_fw_ppl"]
    pass_b_wt_ood = r65["final_wt_ppl"] < ONDA7B_REF_15M["baseline_dense_bpe_wt_ppl"]
    h4_key = "T64" if smoke else "T768"
    h4_best = max(
        report["header_h4_fix"]["action_content_so2_false"]["recall_acc_pct"][h4_key],
        report["header_h4_fix"]["action_content_so2_true"]["recall_acc_pct"][h4_key],
    )
    report["verdict"] = {
        "h4_fix_best_4x_ood_pct": h4_best,
        "h4_fix_pass": bool(h4_best >= 95.0),
        "h2_phase_a_pass": bool(pass_a),
        "h2_phase_b_fw_pass": bool(pass_b_fw),
        "h2_phase_b_wt_ood_pass": bool(pass_b_wt_ood),
        "h2_overall_killswitch": "PASS" if (pass_a and pass_b_fw and pass_b_wt_ood) else "KILL",
    }
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if smoke:
        print(f"[SMOKE-CPU] Onda 8 H2 + H4-fix smoke passed! verdict={report['verdict']}", flush=True)
    else:
        save_json_atomic(OUT_REPORT, report)
        print(f"\n[DONE] Saved Onda 8 H2 Kill-Switch report to {OUT_REPORT} | verdict={report['verdict']}", flush=True)


if __name__ == "__main__":
    main()
