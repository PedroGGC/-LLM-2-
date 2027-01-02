"""Exp #1 (Authorial Optimizations — 1A Engineering + 1B 2KB-KV v2 OOD Kill-Switch) for Kaggle 2x T4.

Zero Modal spend (strictly local CPU / Kaggle 2x T4).
Parts:
  1A (GPU 0, ~2 min):
    - e7_enable_gqa: SDPA enable_gqa=True vs repeat_interleave throughput & VRAM.
    - bank_s_2bit_pack: real 4x2-bit uint8 pinned Host RAM (34.0 MiB vs 256.0 MiB FP16 for 1M x 128) + B=1 latency.
    - ckda_b1_decode: 9L Action-Angle CKDA B=1 eager vs Triton in-place vs Triton+CUDA Graph (speedup, err < 1e-4, NVML mJ).
  1B (GPU 0 + GPU 1 parallel, 15M unique FineWeb-Edu BPE tok + WikiText-103 OOD, ~25-30 min):
    - GPU 0: fusion_super_v1 (2KB-KV v1, 68 B/tok, unrotated int4, coupled RoPE)
    - GPU 1: fusion_super_v2 (2KB-KV v2, 82 B/tok, Hadamard-128 + Group-32 + decoupled k_RoPE)
    - Plus real 2-bit pinned host RAM export check on both arms.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import random
import sys
import tempfile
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

from llm2.research.onda8_agre_banks import BankSOffloadTable  # noqa: E402
from llm2.research.onda8_chunked_ckda import ChunkedAntikytheraCKDALayer  # noqa: E402
from llm2.research.tier2_moonshot_gpu import (  # noqa: E402
    FusionSuperV1LM,
    FusionSuperV2LM,
    GQA2PostGateAttention,
    count_unique_params,
    fake_quant_int2_sym_ste,
)


def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class NVMLMonitor:
    def __init__(self, gpu_indices: list[int], interval_s: float = 0.25) -> None:
        self.gpu_indices = gpu_indices
        self.interval_s = interval_s
        self._samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._ok = False

    def start(self) -> None:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in self.gpu_indices]
            self._pynvml = pynvml
            self._ok = True
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        except Exception:
            self._ok = False

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                w = sum(self._pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0 for h in self._handles)
                self._samples.append(w)
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def stop(self) -> float | None:
        if not self._ok:
            return None
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        try:
            self._pynvml.nvmlShutdown()
        except Exception:
            pass
        return round(sum(self._samples) / len(self._samples), 2) if self._samples else None


def run_part_1a(*, device: torch.device, smoke: bool) -> dict[str, Any]:
    seed_all(42)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    dim = 64 if smoke else 512
    n_heads = 4 if smoke else 8
    head_dim = dim // n_heads
    n_layers_ckda = 2 if smoke else 9

    # 1) E7 enable_gqa=True vs repeat_interleave
    seq_t = 32 if smoke else 512
    bsz = 2 if smoke else 8
    q = torch.randn(bsz, n_heads, seq_t, head_dim, device=device, dtype=dtype)
    k = torch.randn(bsz, 2, seq_t, head_dim, device=device, dtype=dtype)
    v = torch.randn(bsz, 2, seq_t, head_dim, device=device, dtype=dtype)
    rep = n_heads // 2
    iters_gqa = 5 if smoke else 60
    with torch.no_grad():
        ref = F.scaled_dot_product_attention(
            q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), dropout_p=0.0, is_causal=True
        )
        try:
            gqa_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True, enable_gqa=True)
            gqa_supported = True
            gqa_err = float((ref.float() - gqa_out.float()).abs().max().item())
        except TypeError:
            gqa_supported = False
            gqa_err = None

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters_gqa):
            _ = F.scaled_dot_product_attention(
                q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), dropout_p=0.0, is_causal=True
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_rep = (time.perf_counter() - t0) / iters_gqa

        dt_gqa = dt_rep
        if gqa_supported:
            t0 = time.perf_counter()
            for _ in range(iters_gqa):
                _ = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True, enable_gqa=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_gqa = (time.perf_counter() - t0) / iters_gqa

    # Quick smoke check of GQA2PostGateAttention module itself
    gqa_mod = GQA2PostGateAttention(dim, n_heads=n_heads, n_kv_heads=2).to(device=device, dtype=dtype).eval()
    cos_t = torch.ones(1, 1, seq_t, head_dim // 2, device=device, dtype=torch.float32)
    sin_t = torch.zeros(1, 1, seq_t, head_dim // 2, device=device, dtype=torch.float32)
    with torch.no_grad():
        _ = gqa_mod(torch.randn(1, seq_t, dim, device=device, dtype=dtype), cos_t, sin_t)

    # 2) Bank S real 4x2-bit uint8 packing (34.0 MiB vs 256.0 MiB FP16 for 1M x 128)
    n_entries = 1024 if smoke else (1 << 20)
    e_dim = 32 if smoke else 128
    bank = BankSOffloadTable(
        num_entries=n_entries, engram_dim=e_dim, d_model=dim, d_gate=16 if smoke else 64, resident_gpu=False
    )
    bank.prepare_eval_table(use_fp16=True)
    fp16_bytes = bank.host_table_bytes()
    bank.prepare_eval_table_2bit()
    packed_2bit_bytes = bank.host_table_bytes()
    # Exact parity against fake_quant_int2_sym_ste
    sample_ids = torch.arange(0, 16, dtype=torch.int64).view(1, 16)
    with torch.no_grad():
        ref_2bit = fake_quant_int2_sym_ste(bank.host_table[:16])
        from llm2.research.onda8_agre_banks import unpack_int2_sym_rows

        got_2bit = unpack_int2_sym_rows(bank._eval_table_2bit_packed[:16], bank._eval_table_2bit_scales[:16])  # type: ignore[index]
        pack_max_err = float((ref_2bit - got_2bit).abs().max().item())
        # Measure B=1 prefetch latency
        n_pref = 20 if smoke else 400
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for i in range(n_pref):
            _ = bank.prefetch_step_async(i + 3, i + 2, i + 1, device=device, dtype=dtype)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        bank_b1_us = (time.perf_counter() - t0) * 1e6 / n_pref
    del bank
    gc.collect()

    # 3) Action-Angle CKDA B=1 decode: Eager vs Triton in-place vs Triton + CUDA Graph
    layers = [
        ChunkedAntikytheraCKDALayer(dim, n_heads=n_heads, action_heads=1 if smoke else 2, action_content_so2=True)
        .to(device=device, dtype=dtype)
        .eval()
        for _ in range(n_layers_ckda)
    ]
    x_step = torch.randn(1, 1, dim, device=device, dtype=dtype)
    states_eager = [torch.zeros(1, n_heads, head_dim, head_dim, device=device, dtype=torch.float32) for _ in layers]
    states_fast = [torch.zeros(1, n_heads, head_dim, head_dim, device=device, dtype=torch.float32) for _ in layers]
    pos_buf = torch.tensor([0], device=device, dtype=torch.int64)

    # Multi-step numerical parity check (10 steps)
    max_parity_err = 0.0
    with torch.no_grad():
        for step_i in range(8):
            pos_buf.fill_(step_i)
            xe = x_step
            xf = x_step
            for li, lyr in enumerate(layers):
                xe, states_eager[li] = lyr(xe, state=states_eager[li], pos_offset=step_i, return_state=True, use_sequential=True)
                xf = lyr.decode_step_fast(xf, states_fast[li], pos_buf, use_triton=True)
                max_parity_err = max(max_parity_err, float((xe.float() - xf.float()).abs().max().item()))
                max_parity_err = max(max_parity_err, float((states_eager[li] - states_fast[li]).abs().max().item()))

    n_bench = 10 if smoke else 250
    with torch.no_grad():
        # Warmup eager
        for _ in range(3):
            xe = x_step
            for li, lyr in enumerate(layers):
                xe, states_eager[li] = lyr(xe, state=states_eager[li], pos_offset=10, return_state=True, use_sequential=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        nv_e = NVMLMonitor([0]) if device.type == "cuda" else None
        if nv_e:
            nv_e.start()
        t0 = time.perf_counter()
        for step_i in range(n_bench):
            xe = x_step
            for li, lyr in enumerate(layers):
                xe, states_eager[li] = lyr(xe, state=states_eager[li], pos_offset=step_i, return_state=True, use_sequential=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_eager = time.perf_counter() - t0
        w_eager = nv_e.stop() if nv_e else None

        # Warmup Triton in-place
        for _ in range(3):
            xf = x_step
            for li, lyr in enumerate(layers):
                xf = lyr.decode_step_fast(xf, states_fast[li], pos_buf, use_triton=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        nv_f = NVMLMonitor([0]) if device.type == "cuda" else None
        if nv_f:
            nv_f.start()
        t0 = time.perf_counter()
        for step_i in range(n_bench):
            pos_buf.fill_(step_i)
            xf = x_step
            for li, lyr in enumerate(layers):
                xf = lyr.decode_step_fast(xf, states_fast[li], pos_buf, use_triton=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_triton = time.perf_counter() - t0
        w_triton = nv_f.stop() if nv_f else None

        # CUDA Graph capture over all 9 CKDA layers
        dt_graph = None
        w_graph = None
        if device.type == "cuda":
            static_x = x_step.clone()
            static_out = torch.empty_like(static_x)
            g_stream = torch.cuda.Stream(device=device)
            g_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(g_stream):
                for _ in range(3):
                    h = static_x
                    for li, lyr in enumerate(layers):
                        h = lyr.decode_step_fast(h, states_fast[li], pos_buf, use_triton=True)
                    static_out.copy_(h)
            torch.cuda.current_stream(device).wait_stream(g_stream)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                h = static_x
                for li, lyr in enumerate(layers):
                    h = lyr.decode_step_fast(h, states_fast[li], pos_buf, use_triton=True)
                static_out.copy_(h)

            torch.cuda.synchronize(device)
            nv_g = NVMLMonitor([0])
            nv_g.start()
            t0 = time.perf_counter()
            for step_i in range(n_bench):
                pos_buf.fill_(step_i)
                graph.replay()
            torch.cuda.synchronize(device)
            dt_graph = time.perf_counter() - t0
            w_graph = nv_g.stop()

    eager_us_layer = (dt_eager * 1e6) / (n_bench * n_layers_ckda)
    triton_us_layer = (dt_triton * 1e6) / (n_bench * n_layers_ckda)
    graph_us_layer = ((dt_graph * 1e6) / (n_bench * n_layers_ckda)) if dt_graph is not None else None
    best_us_layer = graph_us_layer if graph_us_layer is not None else triton_us_layer
    speedup_best = eager_us_layer / max(1e-6, best_us_layer)

    return {
        "e7_enable_gqa": {
            "gqa_supported": gqa_supported,
            "max_err_vs_repeat": gqa_err,
            "repeat_ms": round(dt_rep * 1000.0, 4),
            "enable_gqa_ms": round(dt_gqa * 1000.0, 4),
            "speedup": round(dt_rep / max(1e-9, dt_gqa), 3),
        },
        "bank_s_2bit_pack": {
            "num_entries": n_entries,
            "engram_dim": e_dim,
            "fp16_mib": round(fp16_bytes / (1024 * 1024), 2),
            "packed_2bit_mib": round(packed_2bit_bytes / (1024 * 1024), 2),
            "ram_compression_ratio": round(fp16_bytes / max(1, packed_2bit_bytes), 2),
            "unpack_max_err_vs_fake_qat": round(pack_max_err, 6),
            "b1_prefetch_us_per_tok": round(bank_b1_us, 2),
        },
        "ckda_b1_decode": {
            "n_layers": n_layers_ckda,
            "max_parity_err": max_parity_err,
            "parity_ok": max_parity_err < 1e-4,
            "eager_us_per_layer": round(eager_us_layer, 2),
            "triton_us_per_layer": round(triton_us_layer, 2),
            "cuda_graph_us_per_layer": round(graph_us_layer, 2) if graph_us_layer is not None else None,
            "speedup_triton_vs_eager": round(eager_us_layer / max(1e-6, triton_us_layer), 3),
            "speedup_best_vs_eager": round(speedup_best, 3),
            "eager_mj_per_tok": round((w_eager * dt_eager * 1000.0) / n_bench, 4) if w_eager else None,
            "triton_mj_per_tok": round((w_triton * dt_triton * 1000.0) / n_bench, 4) if w_triton else None,
            "cuda_graph_mj_per_tok": round((w_graph * dt_graph * 1000.0) / n_bench, 4) if (w_graph and dt_graph) else None,
            "kill_switch_pass": bool(max_parity_err < 1e-4 and (speedup_best >= 2.5 or best_us_layer < 80.0)),
        },
    }


def _prepare_shards(shard_dir: Path, *, smoke: bool) -> dict[str, Any]:
    shard_dir.mkdir(parents=True, exist_ok=True)
    tr_path = shard_dir / "train_fineweb.bin"
    vf_path = shard_dir / "val_fineweb.bin"
    vw_path = shard_dir / "val_wikitext.bin"
    if smoke:
        g = np.random.default_rng(42)
        g.integers(0, 256, size=16_384, dtype=np.uint16).tofile(tr_path)
        g.integers(0, 256, size=1024, dtype=np.uint16).tofile(vf_path)
        g.integers(0, 256, size=1024, dtype=np.uint16).tofile(vw_path)
        return {"train_path": str(tr_path), "val_fw_path": str(vf_path), "val_wt_path": str(vw_path), "vocab_size": 256}

    if not (tr_path.exists() and vf_path.exists()):
        from datasets import load_dataset  # type: ignore
        from transformers import AutoTokenizer  # type: ignore

        tok = AutoTokenizer.from_pretrained("gpt2")
        eos = tok.eos_token_id
        target_train = 15_500_000
        target_val = 131_072

        fw_stream = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        val_fw_ids: list[int] = []
        tr_chunks: list[np.ndarray] = []
        n_tr = 0
        for row in fw_stream:
            ids = tok.encode(row["text"]) + [eos]
            if len(val_fw_ids) < target_val:
                val_fw_ids.extend(ids)
            else:
                tr_chunks.append(np.asarray(ids, dtype=np.uint16))
                n_tr += len(ids)
                if n_tr >= target_train:
                    break
        np.asarray(val_fw_ids[:target_val], dtype=np.uint16).tofile(vf_path)
        np.concatenate(tr_chunks)[:target_train].tofile(tr_path)

    if not vw_path.exists():
        from datasets import load_dataset  # type: ignore
        from transformers import AutoTokenizer  # type: ignore

        tok = AutoTokenizer.from_pretrained("gpt2")
        eos = tok.eos_token_id
        target_val = 131_072
        wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
        wt_ids: list[int] = []
        for row in wt:
            txt = row["text"].strip()
            if txt:
                wt_ids.extend(tok.encode(txt) + [eos])
                if len(wt_ids) >= target_val:
                    break
        np.asarray(wt_ids[:target_val], dtype=np.uint16).tofile(vw_path)
    return {"train_path": str(tr_path), "val_fw_path": str(vf_path), "val_wt_path": str(vw_path), "vocab_size": 50257}


def _train_1b_worker(arm: str, gpu_idx: int, shards: dict[str, Any], smoke: bool, out_path: str) -> None:
    device = torch.device("cpu" if smoke or not torch.cuda.is_available() else f"cuda:{gpu_idx}")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    seed_all(42)
    vocab_size = int(shards["vocab_size"])
    dim = 64 if smoke else 512
    n_heads = 4 if smoke else 8
    hidden = 128 if smoke else 1536
    seq_len = 32 if smoke else 512
    micro_bsz = 4 if smoke else 4
    grad_accum = 2 if smoke else 8  # 16,384 tok/step -> 915 steps = 14.99M tokens
    max_steps = 6 if smoke else 915
    eval_every = 3 if smoke else 305

    common = dict(
        vocab_size=vocab_size,
        dim=dim,
        n_heads=n_heads,
        hidden_dim=hidden,
        core_layers=1 if smoke else 2,
        n_loops=2 if smoke else 4,
        coda_layers=2 if smoke else 3,
        action_heads=1 if smoke else 2,
        chunk_size=16 if smoke else 64,
        kv_latent_dim=32 if smoke else 128,
        phi_rank=8 if smoke else 32,
        num_entries=512 if smoke else (1 << 20),
        engram_dim=32 if smoke else 128,
        d_gate=16 if smoke else 64,
        dropout=0.15,
        max_seq_len=max(1024, seq_len),
        resident_gpu=(not smoke),
    )
    if arm == "fusion_super_v1":
        model: torch.nn.Module = FusionSuperV1LM(**common).to(device)
    elif arm == "fusion_super_v2":
        model = FusionSuperV2LM(**common, kv_group_size=16 if smoke else 32, rope_dim=8).to(device)
    else:
        raise ValueError(f"Unknown arm: {arm}")

    tot_p, bb_p = count_unique_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.1, betas=(0.9, 0.95))
    use_amp = device.type == "cuda"
    amp_dtype = torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    tr_mm = np.memmap(shards["train_path"], dtype=np.uint16, mode="r")
    va_fw = np.fromfile(shards["val_fw_path"], dtype=np.uint16)
    va_wt = np.fromfile(shards["val_wt_path"], dtype=np.uint16)
    n_seqs = (len(tr_mm) - 1) // seq_len
    tok_per_step = micro_bsz * grad_accum * seq_len

    def _eval(arr: np.ndarray, max_chunks: int | None = None) -> float:
        model.eval()
        total_loss = 0.0
        total_tok = 0
        n_c = (len(arr) - 1) // seq_len
        if max_chunks is not None:
            n_c = min(n_c, max_chunks)
        with torch.no_grad():
            for ci in range(0, n_c, micro_bsz):
                end = min(ci + micro_bsz, n_c)
                xs = np.stack([arr[j * seq_len : (j + 1) * seq_len] for j in range(ci, end)])
                ys = np.stack([arr[j * seq_len + 1 : (j + 1) * seq_len + 1] for j in range(ci, end)])
                xb = torch.from_numpy(xs.astype(np.int64)).to(device)
                yb = torch.from_numpy(ys.astype(np.int64)).to(device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits = model(xb)
                loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), yb.reshape(-1), reduction="sum")
                total_loss += float(loss.item())
                total_tok += int(yb.numel())
        model.train()
        return round(math.exp(min(20.0, total_loss / max(1, total_tok))), 2)

    nv = NVMLMonitor([gpu_idx]) if device.type == "cuda" else None
    if nv:
        nv.start()
    t_start = time.perf_counter()
    seq_cursor = 0
    curve: list[dict[str, Any]] = []

    try:
        for step in range(1, max_steps + 1):
            lr_mult = (
                step / max(1, int(0.05 * max_steps))
                if step <= int(0.05 * max_steps)
                else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - int(0.05 * max_steps)) / max(1, max_steps - int(0.05 * max_steps))))
            )
            for pg in opt.param_groups:
                pg["lr"] = 6e-4 * lr_mult
            opt.zero_grad(set_to_none=True)
            model.bank_s.clear_pending_grads()  # type: ignore[union-attr]
            for _ in range(grad_accum):
                idxs = [(seq_cursor + k) % n_seqs for k in range(micro_bsz)]
                seq_cursor = (seq_cursor + micro_bsz) % n_seqs
                xs = np.stack([tr_mm[i * seq_len : (i + 1) * seq_len] for i in idxs])
                ys = np.stack([tr_mm[i * seq_len + 1 : (i + 1) * seq_len + 1] for i in idxs])
                xb = torch.from_numpy(xs.astype(np.int64)).to(device)
                yb = torch.from_numpy(ys.astype(np.int64)).to(device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits = model(xb)
                    loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), yb.reshape(-1)) / grad_accum
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite train loss on {arm} at step {step}")
                scaler.scale(loss).backward()
                model.bank_s.capture_microbatch_grad()  # type: ignore[union-attr]
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            gscale = float(scaler.get_scale()) if use_amp else 1.0
            scaler.update()
            model.bank_s.sparse_adagrad_step(lr=1.5e-2 * lr_mult, weight_decay=0.05, grad_scale=gscale)  # type: ignore[union-attr]

            if step % eval_every == 0 or step == max_steps:
                fw_ppl = _eval(va_fw)
                wt_ppl = _eval(va_wt)
                dt = time.perf_counter() - t_start
                curve.append(
                    {
                        "step": step,
                        "tokens_m": round((step * tok_per_step) / 1e6, 2),
                        "fw_ppl": fw_ppl,
                        "wt_ppl": wt_ppl,
                        "tok_s": round((step * tok_per_step) / max(1e-6, dt), 1),
                    }
                )
                print(f"[1B:{arm}] step={step}/{max_steps} | FW={fw_ppl:.2f} | WT={wt_ppl:.2f}", flush=True)
    finally:
        avg_w = nv.stop() if nv else None

    total_dt = time.perf_counter() - t_start
    # Real 2-bit packed pinned Host RAM export verification
    model.bank_s.export_to_pinned_host_ram_2bit()  # type: ignore[union-attr]
    post_fw = _eval(va_fw, max_chunks=2)
    packed_ram_mib = round(model.bank_s.host_table_bytes() / (1024 * 1024), 2)  # type: ignore[union-attr]

    res = {
        "arm": arm,
        "status": "COMPLETE",
        "backbone_unique_params": bb_p,
        "total_unique_params": tot_p,
        "kv_bytes_per_tok": int(model.kv_bytes_per_tok),  # type: ignore[attr-defined]
        "packed_2bit_ram_mib": packed_ram_mib,
        "exported_2bit_host_eval_ok": math.isfinite(post_fw),
        "final_fw_ppl": curve[-1]["fw_ppl"],
        "final_wt_ppl": curve[-1]["wt_ppl"],
        "train_tok_s": round((max_steps * tok_per_step) / max(1e-6, total_dt), 1),
        "avg_watts": avg_w,
        "train_mj_per_tok": round((avg_w * total_dt * 1000.0) / (max_steps * tok_per_step), 4) if avg_w else None,
        "curve": curve,
    }
    Path(out_path).write_text(json.dumps(res, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp #1 (1A Engineering + 1B 2KB-KV v2 OOD Kill-Switch).")
    parser.add_argument("--smoke-cpu", action="store_true")
    parser.add_argument("--out-dir", type=str, default="/kaggle/working/exp1_out")
    args = parser.parse_args()

    if args.smoke_cpu:
        with tempfile.TemporaryDirectory(prefix="exp1_smoke_") as tmp:
            tmp_p = Path(tmp)
            p1a = run_part_1a(device=torch.device("cpu"), smoke=True)
            shards = _prepare_shards(tmp_p / "shards", smoke=True)
            _train_1b_worker("fusion_super_v1", 0, shards, True, str(tmp_p / "v1.json"))
            _train_1b_worker("fusion_super_v2", 0, shards, True, str(tmp_p / "v2.json"))
            v1 = json.loads((tmp_p / "v1.json").read_text(encoding="utf-8"))
            v2 = json.loads((tmp_p / "v2.json").read_text(encoding="utf-8"))
            assert p1a["ckda_b1_decode"]["parity_ok"], f"CKDA B=1 parity failed: {p1a['ckda_b1_decode']}"
            assert p1a["bank_s_2bit_pack"]["unpack_max_err_vs_fake_qat"] < 1e-4
            assert v1["exported_2bit_host_eval_ok"] and v2["exported_2bit_host_eval_ok"]
            assert v2["kv_bytes_per_tok"] <= 84
            print(
                f"[SMOKE-CPU] Exp #1 (1A + 1B) PASSED! "
                f"CKDA_err={p1a['ckda_b1_decode']['max_parity_err']:.2e}, "
                f"2bit_ratio={p1a['bank_s_2bit_pack']['ram_compression_ratio']}x, "
                f"v2_kv={v2['kv_bytes_per_tok']} B/tok",
                flush=True,
            )
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device0 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    p1a = run_part_1a(device=device0, smoke=False)
    (out_dir / "part_1a.json").write_text(json.dumps(p1a, indent=2), encoding="utf-8")
    print("[PART 1A COMPLETE]", json.dumps(p1a, indent=2), flush=True)
    shards = _prepare_shards(out_dir / "shards", smoke=False)

    n_gpus = torch.cuda.device_count()
    v1_path = str(out_dir / "v1.json")
    v2_path = str(out_dir / "v2.json")
    if n_gpus >= 2:
        ctx = mp.get_context("spawn")
        p0 = ctx.Process(target=_train_1b_worker, args=("fusion_super_v1", 0, shards, False, v1_path))
        p1 = ctx.Process(target=_train_1b_worker, args=("fusion_super_v2", 1, shards, False, v2_path))
        p0.start()
        p1.start()
        p0.join()
        p1.join()
        if p0.exitcode != 0 or p1.exitcode != 0:
            raise RuntimeError(f"1B workers failed: p0={p0.exitcode}, p1={p1.exitcode}")
    else:
        _train_1b_worker("fusion_super_v1", 0, shards, False, v1_path)
        _train_1b_worker("fusion_super_v2", 0, shards, False, v2_path)

    v1 = json.loads(Path(v1_path).read_text(encoding="utf-8"))
    v2 = json.loads(Path(v2_path).read_text(encoding="utf-8"))
    report = {
        "experiment": "exp1_authorial_opt_1a_1b",
        "part_1a": p1a,
        "part_1b": {
            "fusion_super_v1": v1,
            "fusion_super_v2": v2,
            "delta_fw_ppl": round(v2["final_fw_ppl"] - v1["final_fw_ppl"], 2),
            "delta_wt_ppl": round(v2["final_wt_ppl"] - v1["final_wt_ppl"], 2),
            "kv_budget_ok": v2["kv_bytes_per_tok"] <= 84,
        },
    }
    rep_path = out_dir / "exp1_authorial_opt_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
