"""Principia Lumina — Onda 7B (Lab 5B): Real 65M Scaling Law Curve (~100M FineWeb-Edu Tokens, 2x T4).

Definitive saturation/crossover test comparing 4 finalists on EXACTLY the same ~100M non-repeating
FineWeb-Edu GPT-2 BPE tokens (seq_len=512, effective batch=16,384 tok/step, cosine LR + warmup):
  Round 1 (parallel on GPU 0 & GPU 1, <= 2h10):
    - GPU 0: baseline_dense_bpe  (dim=512, L=12, H=1536 -> ~66.6M total / ~40.9M backbone)
    - GPU 1: haar_only_bpe       (dim=512, L=12, H=1536 -> ~66.6M total / ~40.9M backbone)
  Round 2 (parallel on GPU 0 & GPU 1, <= 2h10):
    - GPU 0: deq_anderson_bpe    (dim=512, K=4 Anderson + Haar -> ~29.1M total / ~3.4M backbone, 12x smaller!)
    - GPU 1: morpho_haar_bpe     (dim=512, L=12 Morpho K=2 + Haar -> ~41.7M total / ~16.0M backbone, 2.6x smaller!)

Logs held-out FineWeb-Edu AND WikiText-103 val_ppl every ~5M tokens (20 curve points per model),
plus per-GPU NVML energy (mJ/tok & EDP). Total wall-clock strictly capped <= 4h30.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from llm2.research.principia_lab5 import PrincipiaCoreBPE, count_unique_params  # noqa: E402

WORK_DIR = Path("/tmp/principia_lab5b")
OUT_DIR = Path("/kaggle/working")
OUT_REPORT = OUT_DIR / "principia_lab5b_scaling_report.json"


def save_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SingleGPUNVMLSampler:
    """Samples power (Watts) of a single physical GPU index via pynvml."""

    def __init__(self, gpu_index: int, interval_s: float = 0.25) -> None:
        self.gpu_index = gpu_index
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._samples: list[float] = []
        self._thread: threading.Thread | None = None
        self._ok = False

    def start(self) -> None:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            self._ok = True

            def _loop() -> None:
                while not self._stop.is_set():
                    try:
                        mw = pynvml.nvmlDeviceGetPowerUsage(handle)
                        self._samples.append(mw / 1000.0)
                    except Exception:
                        pass
                    self._stop.wait(self.interval_s)

            self._thread = threading.Thread(target=_loop, daemon=True)
            self._thread.start()
        except Exception:
            self._ok = False

    def stop(self) -> float | None:
        if not self._ok:
            return None
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if not self._samples:
            return None
        return round(sum(self._samples) / len(self._samples), 2)


def prepare_token_shards(*, target_train_tokens: int, val_tokens: int, smoke: bool) -> dict[str, Any]:
    """Pre-tokenize FineWeb-Edu (held-out val + non-overlapping train) and WikiText-103 val to disk."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    tr_path = WORK_DIR / "train_fineweb.bin"
    va_fw_path = WORK_DIR / "val_fineweb.bin"
    va_wt_path = WORK_DIR / "val_wikitext.bin"

    if smoke:
        g = np.random.default_rng(42)
        g.integers(0, 256, size=target_train_tokens, dtype=np.uint16).tofile(tr_path)
        g.integers(0, 256, size=val_tokens, dtype=np.uint16).tofile(va_fw_path)
        g.integers(0, 256, size=val_tokens, dtype=np.uint16).tofile(va_wt_path)
        return {"train_path": str(tr_path), "val_fw_path": str(va_fw_path), "val_wt_path": str(va_wt_path), "vocab_size": 256}

    if tr_path.exists() and va_fw_path.exists() and va_wt_path.exists():
        return {"train_path": str(tr_path), "val_fw_path": str(va_fw_path), "val_wt_path": str(va_wt_path), "vocab_size": 50257}

    from datasets import load_dataset  # type: ignore
    from transformers import AutoTokenizer  # type: ignore

    token = os.environ.get("HF_TOKEN") or None
    tok = AutoTokenizer.from_pretrained("gpt2", token=token)
    eos = tok.eos_token_id
    t0 = time.perf_counter()

    # 1. WikiText-103 validation (independent domain check)
    ds_wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    wt_text = "\n".join(x for x in ds_wt["text"] if len(x.strip()) > 0)
    wt_ids: list[int] = []
    for i in range(0, len(wt_text), 50000):
        wt_ids.extend(tok.encode(wt_text[i : i + 50000], add_special_tokens=False))
    np.asarray(wt_ids[:val_tokens], dtype=np.uint16).tofile(va_wt_path)

    # 2. FineWeb-Edu streaming (first `val_tokens` strictly reserved for held-out val; remainder for train)
    ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True, token=token)
    val_buf: list[int] = []
    tr_chunks: list[np.ndarray] = []
    tr_count = 0
    batch_texts: list[str] = []

    def _flush_batch(texts: list[str]) -> None:
        nonlocal tr_count
        enc = tok(texts, add_special_tokens=False)["input_ids"]
        for ids in enc:
            ids.append(eos)
            if len(val_buf) < val_tokens:
                need = val_tokens - len(val_buf)
                val_buf.extend(ids[:need])
                # Skip remainder of boundary doc so ZERO document leaks into train!
                continue
            arr = np.asarray(ids, dtype=np.uint16)
            tr_chunks.append(arr)
            tr_count += arr.size

    for row in ds_fw:
        txt = row.get("text", "")
        if not txt:
            continue
        batch_texts.append(txt)
        if len(batch_texts) >= 256:
            _flush_batch(batch_texts)
            batch_texts.clear()
            if tr_count >= target_train_tokens:
                break
    if batch_texts and tr_count < target_train_tokens:
        _flush_batch(batch_texts)

    np.asarray(val_buf[:val_tokens], dtype=np.uint16).tofile(va_fw_path)
    tr_all = np.concatenate(tr_chunks)[:target_train_tokens]
    tr_all.tofile(tr_path)
    dt = time.perf_counter() - t0
    print(
        f"[Lab 5B] Prepared FineWeb-Edu shards in {dt:.1f}s: "
        f"train={tr_all.size:,} toks, val_fw={len(val_buf[:val_tokens]):,} toks, val_wt={min(len(wt_ids), val_tokens):,} toks",
        flush=True,
    )
    return {"train_path": str(tr_path), "val_fw_path": str(va_fw_path), "val_wt_path": str(va_wt_path), "vocab_size": int(tok.vocab_size)}


def train_worker(
    variant: str,
    gpu_idx: int,
    shards: dict[str, Any],
    *,
    max_steps: int,
    eval_every: int,
    max_wall_sec: float,
    smoke: bool,
) -> dict[str, Any]:
    """Train one 65M model on a dedicated GPU and save its complete scaling curve JSON."""
    device = torch.device(f"cuda:{gpu_idx}" if (not smoke and torch.cuda.is_available()) else "cpu")
    use_amp = device.type == "cuda"
    seed_all(42)

    dim = 64 if smoke else 512
    n_layers = 4 if smoke else 12
    n_heads = 4 if smoke else 8
    hidden = 128 if smoke else 1536
    seq_len = 32 if smoke else 512
    micro_bsz = 4 if smoke else 8
    grad_accum = 2 if smoke else 4  # effective batch = 32 * 512 = 16,384 tok/step
    vocab_size = int(shards["vocab_size"])

    tr_mm = np.memmap(shards["train_path"], dtype=np.uint16, mode="r")
    va_fw = np.fromfile(shards["val_fw_path"], dtype=np.uint16)
    va_wt = np.fromfile(shards["val_wt_path"], dtype=np.uint16)

    m = PrincipiaCoreBPE(
        variant,
        vocab_size=vocab_size,
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        hidden_dim=hidden,
        deq_iters=4,
    ).to(device)
    tot_p, bb_p = count_unique_params(m)

    # Standard production AdamW + linear warmup + cosine decay
    base_lr = 6.0e-4
    min_lr = 6.0e-5
    warmup_steps = min(250, max(2, max_steps // 20))
    opt = torch.optim.AdamW(m.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def _lr_for_step(step: int) -> float:
        if step < warmup_steps:
            return base_lr * float(step + 1) / float(warmup_steps)
        prog = min(1.0, float(step - warmup_steps) / float(max(1, max_steps - warmup_steps)))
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
            # Sequential non-repeating sweep through the FineWeb-Edu shard!
            batch_rows = []
            for _b in range(micro_bsz):
                idx = (seq_cursor % n_seq_total) * seq_len
                seq_cursor += 1
                batch_rows.append(tr_mm[idx : idx + seq_len + 1].astype(np.int64))
            batch = torch.from_numpy(np.stack(batch_rows, axis=0)).to(device)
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
                f"[GPU {gpu_idx} | {variant:18s}] step={steps_done:5d} ({pt['tokens_seen_m']:6.2f}M tok) | "
                f"FW_PPL={fw_ppl:6.2f} | WT_PPL={wt_ppl:6.2f} | {pt['train_tok_s']:7.1f} tok/s | {elapsed/60:.1f}m",
                flush=True,
            )
            if not smoke:
                save_json_atomic(
                    OUT_DIR / f"lab5b_{variant}.json",
                    {
                        "variant": variant,
                        "gpu_idx": gpu_idx,
                        "total_unique_params": tot_p,
                        "backbone_unique_params": bb_p,
                        "curve": curve,
                    },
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

    result = {
        "variant": variant,
        "gpu_idx": gpu_idx,
        "total_unique_params": tot_p,
        "backbone_unique_params": bb_p,
        "steps_done": steps_done,
        "tokens_seen": total_toks,
        "tokens_seen_m": round(total_toks / 1e6, 2),
        "train_sec": round(total_dt, 1),
        "train_tok_s": round(total_toks / max(1e-6, total_dt), 1),
        "avg_watts": avg_w,
        "train_energy_j": energy_j,
        "train_mj_per_tok": mj_per_tok,
        "peak_vram_mib": peak_mib,
        "final_fw_ppl": curve[-1]["val_fw_ppl"],
        "final_wt_ppl": curve[-1]["val_wt_ppl"],
        "final_eval_tok_s": curve[-1]["eval_tok_s"],
        "curve": curve,
    }
    if not smoke:
        save_json_atomic(OUT_DIR / f"lab5b_{variant}.json", result)
    del m, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def _mp_entry(variant: str, gpu_idx: int, shards: dict[str, Any], max_steps: int, eval_every: int, max_wall_sec: float, smoke: bool, out_q: Any) -> None:
    res = train_worker(
        variant,
        gpu_idx,
        shards,
        max_steps=max_steps,
        eval_every=eval_every,
        max_wall_sec=max_wall_sec,
        smoke=smoke,
    )
    out_q.put((variant, res))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-cpu", action="store_true", help="Fast CPU dry-run of all 4 models & shard pipeline")
    args = parser.parse_args()

    smoke = args.smoke_cpu
    target_tokens = 16384 if smoke else 102_000_000  # ~100M non-repeating FineWeb-Edu tokens
    val_tokens = 1024 if smoke else 131_072
    max_steps = 6 if smoke else 6100  # 6100 * 16,384 = 99.94M tokens!
    eval_every = 3 if smoke else 305  # ~5.0M tokens per curve point (20 points!)
    max_wall_per_round = 30.0 if smoke else 7800.0  # hard 2h10 cap per round -> <= 4h25 total!

    shards = prepare_token_shards(target_train_tokens=target_tokens, val_tokens=val_tokens, smoke=smoke)
    report: dict[str, Any] = {
        "suite": "principia_lumina_onda7b_65m_100m_tokens",
        "device": "cpu" if smoke else ("cuda" if torch.cuda.is_available() else "cpu"),
        "gpu_count": 0 if smoke else torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0) if (not smoke and torch.cuda.is_available()) else None,
        "target_tokens_per_model": max_steps * (4 * 2 * 32 if smoke else 8 * 4 * 512),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "models": {},
    }

    rounds = [
        ("baseline_dense_bpe", "haar_only_bpe"),
        ("deq_anderson_bpe", "morpho_haar_bpe"),
    ]

    if smoke or torch.cuda.device_count() < 2:
        for v0, v1 in rounds:
            for v in (v0, v1):
                report["models"][v] = train_worker(
                    v, 0, shards, max_steps=max_steps, eval_every=eval_every, max_wall_sec=max_wall_per_round, smoke=smoke
                )
                if not smoke:
                    save_json_atomic(OUT_REPORT, report)
    else:
        ctx = mp.get_context("spawn")
        for r_idx, (v0, v1) in enumerate(rounds, start=1):
            print(f"\n=== Round {r_idx}/2: GPU 0 = {v0} || GPU 1 = {v1} (max {max_wall_per_round/60:.0f} min) ===", flush=True)
            q = ctx.Queue()
            p0 = ctx.Process(target=_mp_entry, args=(v0, 0, shards, max_steps, eval_every, max_wall_per_round, False, q))
            p1 = ctx.Process(target=_mp_entry, args=(v1, 1, shards, max_steps, eval_every, max_wall_per_round, False, q))
            p0.start()
            p1.start()
            p0.join()
            p1.join()
            if p0.exitcode != 0 or p1.exitcode != 0:
                raise RuntimeError(f"Worker failed: {v0}={p0.exitcode}, {v1}={p1.exitcode}")
            while not q.empty():
                k, res = q.get()
                report["models"][k] = res
            save_json_atomic(OUT_REPORT, report)

    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if smoke:
        print("[SMOKE-CPU] Onda 7B (65M scaling suite) passed all 4 models!", flush=True)
    else:
        save_json_atomic(OUT_REPORT, report)
        print(f"\n[DONE] Saved Onda 7B scaling report to {OUT_REPORT}", flush=True)


if __name__ == "__main__":
    main()
