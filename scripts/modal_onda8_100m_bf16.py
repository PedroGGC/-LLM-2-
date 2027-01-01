"""Modal L4/A100 BF16 Scaling Package — Onda 8 (100M Unique FineWeb-Edu Tokens + L2 Probe).

Modular arms (--arm {l2_probe, h4_top3, h1_sandwich, h2_agre, fusion_h1h4h2, all}):
  1. l2_probe      (<3 min on L4 48 MiB L2): DRAM-bound INT8 vs INT8 (keep_weights_in_l2=True,
                   CUDA Graph, NVML) at d=1536 (1L=28.4 MiB < 48 MiB vs 12L=341 MiB) + FP16 control
                   + d=2048 boundary test to close H1 Phase A definitively.
  2. h4_top3       (100M tok BF16): HybridAntikytheraLM(layout="top_global", action_content_so2=True,
                   chunk_size=64, pure SwiGLU). Gate: FW_PPL <= 72.5.
  3. h1_sandwich   (100M tok BF16): SandwichLoopLM(core_layers=2, n_loops=5, kv_refresh_every=2,
                   pure SwiGLU, 3.00x smaller backbone). Gate: FW_PPL <= 76.5.
  4. h2_agre       (100M tok BF16): AGREBankSLM with Bank S (134.2M params, 512 MiB) resident in GPU
                   VRAM during training (zero CPU/PCIe stall) + export_to_pinned_host_ram() for B=1.
                   Gate: FW_PPL <= 66.0 & WT_PPL < 217.15.
  5. fusion_h1h4h2 (100M tok BF16): FusionH1H4H2LM — 1L Prelude (CKDA) + 2L Core (CKDA, action_content_so2=True)
                   x 4 + Bank S @ l_inj=9 (VRAM train -> pinned RAM eval) + 3L Coda (Global RoPE).
                   Gate: FW_PPL <= 69.0.

Usage:
  Local CPU smoke test (exercises all 5 arms without Modal):
    python scripts/modal_onda8_100m_bf16.py --smoke-cpu
  Modal L4 / A100 execution (one arm at a time with persistent /vol/onda8_modal checkpoints):
    modal run scripts/modal_onda8_100m_bf16.py --arm l2_probe --gpu L4
    modal run scripts/modal_onda8_100m_bf16.py --arm h4_top3 --gpu L4
    modal run scripts/modal_onda8_100m_bf16.py --arm fusion_h1h4h2 --gpu A100
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Enable TF32 globally on Ampere/Ada (L4/A100) so dplr_chunked (FP32 internal) uses Tensor Cores.
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", Path("/root/repo/src")):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from llm2.research.onda8_agre_banks import AGREBankSLM  # noqa: E402
from llm2.research.onda8_chunked_ckda import HybridAntikytheraLM  # noqa: E402
from llm2.research.onda8_fusion import FusionH1H4H2LM  # noqa: E402
from llm2.research.onda8_sandwich import (  # noqa: E402
    DenseRoPELM,
    SandwichLoopLM,
    convert_module_linears_to_int8,
    count_unique_params,
)

# Official Onda 7B 100M-token baseline (baseline_dense_bpe: 66.64M total / 40.91M backbone, 99.94M tok)
ONDA7B_REF_100M = {
    "baseline_dense_bpe_fw_ppl": 72.86,
    "baseline_dense_bpe_wt_ppl": 217.15,
    "baseline_dense_bpe_backbone_params": 40_910_000,
    "gates": {
        "h4_top3": {"max_fw_ppl": 72.5},
        "h1_sandwich": {"max_fw_ppl": 76.5},
        "h2_agre": {"max_fw_ppl": 66.0, "max_wt_ppl": 217.15},
        "fusion_h1h4h2": {"max_fw_ppl": 69.0},
    },
}

VALID_ARMS = ("prep_shards", "l2_probe", "h4_top3", "h1_sandwich", "h2_agre", "fusion_h1h4h2")
VOL_MOUNT = Path("/vol/onda8_modal")


def _enable_tf32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


class SingleGPUNVMLSampler:
    """Samples average GPU power (Watts) via pynvml on CUDA; returns None on CPU (AGENTS.md invariant)."""

    def __init__(self, gpu_index: int = 0, interval_s: float = 0.2) -> None:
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
                        self._samples.append(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0)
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


def prepare_modal_shards(
    shard_dir: Path,
    *,
    target_train_tokens: int,
    val_tokens: int,
    smoke: bool,
    vol_commit: Any = None,
) -> dict[str, Any]:
    """Prepare shared FineWeb-Edu (train + non-overlapping val) and WikiText-103 val shards once."""
    shard_dir.mkdir(parents=True, exist_ok=True)
    tr_path = shard_dir / "train_fineweb.bin"
    va_fw_path = shard_dir / "val_fineweb.bin"
    va_wt_path = shard_dir / "val_wikitext.bin"
    meta_path = shard_dir / "shards_meta.json"

    if smoke:
        g = np.random.default_rng(42)
        g.integers(0, 256, size=target_train_tokens, dtype=np.uint16).tofile(tr_path)
        g.integers(0, 256, size=val_tokens, dtype=np.uint16).tofile(va_fw_path)
        g.integers(0, 256, size=val_tokens, dtype=np.uint16).tofile(va_wt_path)
        return {
            "train_path": str(tr_path),
            "val_fw_path": str(va_fw_path),
            "val_wt_path": str(va_wt_path),
            "vocab_size": 256,
        }

    # Never overwrite already-prepared complete shards on the persistent volume.
    if tr_path.exists() and va_fw_path.exists() and va_wt_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("train_tokens", 0)) >= target_train_tokens:
            print(f"[Shards] Reusing existing volume shards in {shard_dir} ({meta['train_tokens']:,} train tok)", flush=True)
            return {
                "train_path": str(tr_path),
                "val_fw_path": str(va_fw_path),
                "val_wt_path": str(va_wt_path),
                "vocab_size": int(meta["vocab_size"]),
            }

    from datasets import load_dataset  # type: ignore
    from transformers import AutoTokenizer  # type: ignore

    token = os.environ.get("HF_TOKEN") or None
    tok = AutoTokenizer.from_pretrained("gpt2", token=token)
    eos = tok.eos_token_id
    t0 = time.perf_counter()

    # 1. WikiText-103 held-out validation (OOD domain check)
    ds_wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    wt_text = "\n".join(x for x in ds_wt["text"] if len(x.strip()) > 0)
    wt_ids: list[int] = []
    for i in range(0, len(wt_text), 50_000):
        wt_ids.extend(tok.encode(wt_text[i : i + 50_000], add_special_tokens=False))
    np.asarray(wt_ids[:val_tokens], dtype=np.uint16).tofile(va_wt_path)

    # 2. FineWeb-Edu streaming (first val_tokens strictly reserved for held-out val; zero doc leak into train)
    ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True, token=token)
    val_buf: list[int] = []
    tr_chunks: list[np.ndarray] = []
    tr_count = 0
    batch_texts: list[str] = []

    def _flush(texts: list[str]) -> None:
        nonlocal tr_count
        enc = tok(texts, add_special_tokens=False)["input_ids"]
        for ids in enc:
            ids.append(eos)
            if len(val_buf) < val_tokens:
                need = val_tokens - len(val_buf)
                val_buf.extend(ids[:need])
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
            _flush(batch_texts)
            batch_texts.clear()
            if tr_count >= target_train_tokens:
                break
    if batch_texts and tr_count < target_train_tokens:
        _flush(batch_texts)

    tr_all = np.concatenate(tr_chunks)[:target_train_tokens]
    tr_all.tofile(tr_path)
    np.asarray(val_buf[:val_tokens], dtype=np.uint16).tofile(va_fw_path)
    meta = {
        "vocab_size": 50257,
        "train_tokens": int(tr_all.size),
        "val_fw_tokens": int(min(len(val_buf), val_tokens)),
        "val_wt_tokens": int(min(len(wt_ids), val_tokens)),
        "prep_sec": round(time.perf_counter() - t0, 1),
    }
    save_json_atomic(meta_path, meta)
    if vol_commit is not None:
        vol_commit()
    print(f"[Shards] Prepared {tr_all.size:,} FineWeb-Edu tokens in {meta['prep_sec']}s", flush=True)
    return {
        "train_path": str(tr_path),
        "val_fw_path": str(va_fw_path),
        "val_wt_path": str(va_wt_path),
        "vocab_size": 50257,
    }


# ---------------------------------------------------------------------------
# Arm 1: l2_probe (<3 min on L4 48 MiB L2) — Closes H1 Phase A in DRAM-bound regime
# ---------------------------------------------------------------------------


def _bench_l2_case(
    label: str,
    model: nn.Module,
    *,
    device: torch.device,
    dtype: torch.dtype,
    prefill_len: int,
    gen_steps: int,
    reps: int,
    use_cuda_graph: bool,
) -> dict[str, Any]:
    model.eval()
    max_seq = prefill_len + gen_steps + 16
    kv = model.allocate_kv_cache(max_seq_len=max_seq, device=device, dtype=dtype)  # type: ignore[operator]
    pos_buf = torch.zeros((1,), device=device, dtype=torch.long)
    in_buf = torch.randn((1, 1, model.dim), device=device, dtype=dtype)  # type: ignore[attr-defined]

    def _step() -> torch.Tensor:
        return model.decode_hidden_step(in_buf, pos_buf, kv)  # type: ignore[operator]

    # 1. Eager prefill (warms up Triton int8_group_linear JIT kernels before CUDA Graph capture!)
    with torch.no_grad():
        for t in range(prefill_len):
            pos_buf.fill_(t)
            _ = _step()

    graph: torch.cuda.CUDAGraph | None = None
    out_buf: torch.Tensor | None = None
    if use_cuda_graph and device.type == "cuda":
        torch.cuda.synchronize(device)
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s), torch.no_grad():
            for w in range(3):
                pos_buf.fill_(prefill_len + w)
                _ = _step()
        torch.cuda.current_stream(device).wait_stream(s)
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        pos_buf.fill_(prefill_len)
        with torch.no_grad(), torch.cuda.graph(graph):
            out_buf = _step()
        torch.cuda.synchronize(device)

    nvml = SingleGPUNVMLSampler(0, interval_s=0.1) if device.type == "cuda" else None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if nvml is not None:
        nvml.start()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(reps):
            for step in range(gen_steps):
                pos_buf.fill_(prefill_len + step)
                if graph is not None:
                    graph.replay()
                else:
                    out_buf = _step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    avg_w = nvml.stop() if nvml is not None else None
    assert out_buf is not None and torch.isfinite(out_buf).all(), f"Non-finite output in {label}"

    total_toks = reps * gen_steps
    tok_s = total_toks / max(1e-6, dt)
    ms_tok = (dt * 1000.0) / total_toks
    mj_tok = (avg_w * dt * 1000.0) / total_toks if avg_w is not None else None
    edp = (mj_tok / 1000.0) / tok_s if mj_tok is not None else None

    bb_mib = module_weight_bytes(model, exclude_embed=True) / (1024 * 1024)
    core_mib = (
        module_weight_bytes(model.core, exclude_embed=False) / (1024 * 1024)
        if isinstance(model, SandwichLoopLM)
        else bb_mib
    )
    kv_mib = (kv.k.numel() + kv.v.numel()) * kv.k.element_size() / (1024 * 1024)

    res = {
        "label": label,
        "cuda_graph": graph is not None,
        "backbone_mib": round(bb_mib, 3),
        "core_mib": round(core_mib, 3),
        "kv_cache_mib": round(kv_mib, 3),
        "tok_s": round(tok_s, 2),
        "ms_per_tok": round(ms_tok, 4),
        "avg_watts": avg_w,
        "mj_per_tok": round(mj_tok, 3) if mj_tok is not None else None,
        "edp": round(edp, 6) if edp is not None else None,
        "wall_sec": round(dt, 3),
    }
    print(
        f"[l2_probe | {label:32s}] core={core_mib:6.2f}MiB bb={bb_mib:6.2f}MiB | "
        f"{tok_s:7.1f} tok/s ({ms_tok:5.2f} ms) | W={avg_w} | mJ/tok={res['mj_per_tok']}",
        flush=True,
    )
    del kv, graph, out_buf
    return res


def run_l2_probe(*, smoke: bool, report_path: Path, vol_commit: Any = None) -> dict[str, Any]:
    """DRAM-bound L2 residency probe on L4 (48 MiB L2) / A100 (40 MiB L2): INT8 vs INT8 + FP16 control."""
    _enable_tf32()
    device = torch.device("cpu" if smoke or not torch.cuda.is_available() else "cuda:0")
    dtype = torch.float32 if device.type == "cpu" else torch.float16

    if smoke:
        configs = [("d128_smoke", 128, 4, 256, 8, 4, 1)]
    else:
        # d=1536 (1L INT8 ~28.4 MiB < 48 MiB L4 L2 vs 1L FP16 ~56.8 MiB > 48 MiB!) + d=2048 boundary
        configs = [
            ("d1536_h4096", 1536, 12, 4096, 256, 128, 4),
            ("d2048_h5504", 2048, 16, 5504, 256, 128, 4),
        ]

    sweeps: dict[str, Any] = {}
    for tag, dim, n_heads, hidden, prefill, gen, reps in configs:
        max_seq = prefill + gen + 32
        cases: dict[str, Any] = {}
        specs = [
            ("dense_12l_int8", "dense", True, 0),
            ("sandwich_1l_int8_kv0", "sandwich", True, 0),
            ("sandwich_1l_int8_kv2", "sandwich", True, 2),
            ("dense_12l_fp16", "dense", False, 0),
            ("sandwich_1l_fp16_kv0", "sandwich", False, 0),
        ]
        for cname, kind, q_int8, kv_ref in specs:
            seed_all(42)
            if kind == "dense":
                m: nn.Module = DenseRoPELM(
                    vocab_size=256, dim=dim, n_layers=12, n_heads=n_heads, hidden_dim=hidden, max_seq_len=max_seq
                )
            else:
                m = SandwichLoopLM(
                    vocab_size=256,
                    dim=dim,
                    n_heads=n_heads,
                    hidden_dim=hidden,
                    core_layers=1,
                    n_loops=10,
                    kv_refresh_every=kv_ref,
                    max_seq_len=max_seq,
                )
            if q_int8:
                convert_module_linears_to_int8(m, group_size=64, exclude_names={"lm_head"})
            m = m.to(device=device)
            if dtype == torch.float16:
                m = m.half()
            cases[cname] = _bench_l2_case(
                f"{tag}_{cname}",
                m,
                device=device,
                dtype=dtype,
                prefill_len=prefill,
                gen_steps=gen,
                reps=reps,
                use_cuda_graph=(device.type == "cuda"),
            )
            del m
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        d_i8 = cases["dense_12l_int8"]
        s_i8 = cases["sandwich_1l_int8_kv0"]
        d_fp = cases["dense_12l_fp16"]
        s_fp = cases["sandwich_1l_fp16_kv0"]
        i8_spd = round(s_i8["tok_s"] / max(1e-6, d_i8["tok_s"]), 3)
        fp_spd = round(s_fp["tok_s"] / max(1e-6, d_fp["tok_s"]), 3)
        mj_delta = (
            round(100.0 * (s_i8["mj_per_tok"] - d_i8["mj_per_tok"]) / max(1e-6, d_i8["mj_per_tok"]), 2)
            if (s_i8["mj_per_tok"] is not None and d_i8["mj_per_tok"] is not None)
            else None
        )
        sweeps[tag] = {
            "cases": cases,
            "summary": {
                "int8_speedup_x": i8_spd,
                "fp16_speedup_x": fp_spd,
                "l2_cliff_ratio_int8_over_fp16": round(i8_spd / max(1e-6, fp_spd), 3),
                "int8_mj_delta_pct": mj_delta,
            },
        }

    report = {
        "arm": "l2_probe",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "sweeps": sweeps,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    save_json_atomic(report_path, report)
    if vol_commit is not None:
        vol_commit()
    return report


# ---------------------------------------------------------------------------
# Arms 2–5: 100M-Token BF16 Training Runner (with Step-Boundary Checkpointing)
# ---------------------------------------------------------------------------


def build_training_arm(arm: str, *, vocab_size: int, seq_len: int, smoke: bool) -> nn.Module:
    dim = 64 if smoke else 512
    n_heads = 4 if smoke else 8
    hidden = 128 if smoke else 1536
    action_heads = 1 if smoke else 2
    chunk_size = 16 if smoke else 64
    num_entries = 2048 if smoke else (1 << 20)  # 1,048,576 x 128 = 134.2M Bank S params (512 MiB FP32)
    engram_dim = 32 if smoke else 128
    d_gate = 16 if smoke else 64

    if arm == "h4_top3":
        # action_content_so2=True is locked as official H4 variant (default in ChunkedAntikytheraCKDALayer)
        return HybridAntikytheraLM(
            vocab_size=vocab_size,
            dim=dim,
            n_layers=12,
            n_heads=n_heads,
            hidden_dim=hidden,
            action_heads=action_heads,
            chunk_size=chunk_size,
            layout="top_global",
        )
    if arm == "h1_sandwich":
        return SandwichLoopLM(
            vocab_size=vocab_size,
            dim=dim,
            n_heads=n_heads,
            hidden_dim=hidden,
            core_layers=2,
            n_loops=5,
            kv_refresh_every=2,
            max_seq_len=seq_len + 16,
            ffn_type="swiglu",
        )
    if arm == "h2_agre":
        return AGREBankSLM(
            vocab_size=vocab_size,
            dim=dim,
            n_layers=12,
            n_heads=n_heads,
            hidden_dim=hidden,
            inject_layer=6,
            num_entries=num_entries,
            engram_dim=engram_dim,
            d_gate=d_gate,
            dropout=0.15,
            max_seq_len=seq_len + 16,
            resident_gpu=True,
        )
    if arm == "fusion_h1h4h2":
        return FusionH1H4H2LM(
            vocab_size=vocab_size,
            dim=dim,
            n_heads=n_heads,
            hidden_dim=hidden,
            core_layers=2,
            n_loops=4,
            coda_layers=3,
            action_heads=action_heads,
            chunk_size=chunk_size,
            action_content_so2=True,
            num_entries=num_entries,
            engram_dim=engram_dim,
            d_gate=d_gate,
            dropout=0.15,
            max_seq_len=seq_len + 16,
            resident_gpu=True,
        )
    raise ValueError(f"Unknown training arm: {arm}")


def run_training_arm(
    arm: str,
    *,
    work_root: Path,
    smoke: bool,
    force: bool = False,
    vol_commit: Any = None,
) -> dict[str, Any]:
    """Run one 100M-token BF16 arm with atomic 5M-token reports & resumable step-boundary checkpoints."""
    _enable_tf32()
    report_path = work_root / "reports" / f"{arm}_report.json"
    ckpt_path = work_root / "checkpoints" / arm / "latest.pt"
    if report_path.exists() and not force and not smoke:
        prev = json.loads(report_path.read_text(encoding="utf-8"))
        if prev.get("status") == "COMPLETE":
            print(f"[{arm}] Already COMPLETE at {report_path} (use --force to re-run).", flush=True)
            return prev

    device = torch.device("cpu" if smoke or not torch.cuda.is_available() else "cuda:0")
    use_amp = device.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = use_amp and (not use_bf16)

    target_train_tokens = 16_384 if smoke else 102_000_000
    val_tokens = 1024 if smoke else 131_072
    shards = prepare_modal_shards(
        work_root / "shards",
        target_train_tokens=target_train_tokens,
        val_tokens=val_tokens,
        smoke=smoke,
        vol_commit=vol_commit,
    )

    seed_all(42)
    seq_len = 32 if smoke else 512
    micro_bsz = 4 if smoke else 8
    grad_accum = 2 if smoke else 4  # 16,384 tok/step -> 6,100 steps = 99.94M tokens (exact Onda 7B match)
    max_steps = 6 if smoke else 6100
    eval_every = 3 if smoke else 305  # ~5M tokens/eval
    ckpt_every = 3 if smoke else 1220  # ~20M tokens/checkpoint
    vocab_size = int(shards["vocab_size"])

    tr_mm = np.memmap(shards["train_path"], dtype=np.uint16, mode="r")
    va_fw = np.fromfile(shards["val_fw_path"], dtype=np.uint16)
    va_wt = np.fromfile(shards["val_wt_path"], dtype=np.uint16)

    m = build_training_arm(arm, vocab_size=vocab_size, seq_len=seq_len, smoke=smoke).to(device)
    tot_p, bb_p = count_unique_params(m)
    has_bank_s = hasattr(m, "bank_s")
    bank_s_params = int(m.bank_s.host_table.numel()) if has_bank_s else 0  # type: ignore[union-attr]

    base_lr, min_lr = 6.0e-4, 6.0e-5
    bank_base_lr, bank_min_lr, bank_wd = 1.5e-2, 3.0e-3, 0.05
    warmup_steps = min(250, max(2, max_steps // 20))
    opt = torch.optim.AdamW(m.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    def _sched(step_idx: int, hi: float, lo: float) -> float:
        if step_idx < warmup_steps:
            return hi * float(step_idx + 1) / float(warmup_steps)
        prog = min(1.0, float(step_idx - warmup_steps) / float(max(1, max_steps - warmup_steps)))
        return lo + 0.5 * (hi - lo) * (1.0 + math.cos(math.pi * prog))

    start_step = 0
    seq_cursor = 0
    elapsed_prev = 0.0
    curve: list[dict[str, Any]] = []
    if ckpt_path.exists() and not force and not smoke:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m.load_state_dict(ckpt["model"])
        if has_bank_s and "bank_s" in ckpt:
            m.bank_s.load_bank_s_state_dict(ckpt["bank_s"])  # type: ignore[union-attr]
        opt.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        seq_cursor = int(ckpt["seq_cursor"])
        elapsed_prev = float(ckpt.get("elapsed_sec", 0.0))
        curve = list(ckpt.get("curve", []))
        if "rng_cpu" in ckpt:
            torch.set_rng_state(ckpt["rng_cpu"])
        if device.type == "cuda" and ckpt.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(ckpt["rng_cuda"], device=device)
        if "rng_np" in ckpt:
            np.random.set_state(ckpt["rng_np"])
        if "rng_py" in ckpt:
            random.setstate(ckpt["rng_py"])
        print(f"[{arm}] Resumed from step {start_step}/{max_steps} ({ckpt_path})", flush=True)

    def _eval_array(arr: np.ndarray, max_chunks: int) -> tuple[float, float, float]:
        m.eval()
        n_ch = min(max_chunks, (len(arr) - 1) // seq_len)
        losses: list[float] = []
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_e0 = time.perf_counter()
        with torch.no_grad():
            for i in range(n_ch):
                seg = torch.from_numpy(arr[i * seq_len : (i + 1) * seq_len + 1].astype(np.int64)).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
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
    nvml = SingleGPUNVMLSampler(0) if device.type == "cuda" else None
    if nvml is not None:
        nvml.start()

    tok_per_step = micro_bsz * grad_accum * seq_len
    n_seq_total = (len(tr_mm) - 1) // seq_len
    t_run_start = time.perf_counter()
    m.train()

    try:
        for step in range(start_step + 1, max_steps + 1):
            lr = _sched(step - 1, base_lr, min_lr)
            b_lr = _sched(step - 1, bank_base_lr, bank_min_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr

            opt.zero_grad(set_to_none=True)
            if has_bank_s:
                m.bank_s.clear_pending_grads()  # type: ignore[union-attr]

            for _ in range(grad_accum):
                rows = []
                for _b in range(micro_bsz):
                    idx = (seq_cursor % n_seq_total) * seq_len
                    seq_cursor += 1
                    rows.append(tr_mm[idx : idx + seq_len + 1].astype(np.int64))
                batch = torch.from_numpy(np.stack(rows, axis=0)).to(device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    lg = m(batch[:, :-1])
                    loss = F.cross_entropy(lg.float().reshape(-1, vocab_size), batch[:, 1:].reshape(-1)) / float(grad_accum)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"[{arm}] Non-finite loss ({loss.item()}) at step {step}; aborting immediately.")
                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                if has_bank_s:
                    m.bank_s.capture_microbatch_grad()  # type: ignore[union-attr]

            if use_scaler:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                g_scale = float(scaler.get_scale())
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                g_scale = 1.0
                opt.step()

            if has_bank_s:
                m.bank_s.sparse_adagrad_step(lr=b_lr, weight_decay=bank_wd, grad_scale=g_scale)  # type: ignore[union-attr]
            opt.zero_grad(set_to_none=True)

            if (step % eval_every == 0) or (step == max_steps):
                elapsed_total = elapsed_prev + (time.perf_counter() - t_run_start)
                fw_l, fw_ppl, ev_tps = _eval_array(va_fw, max_chunks=4 if smoke else 64)
                wt_l, wt_ppl, _ = _eval_array(va_wt, max_chunks=4 if smoke else 64)
                if not (math.isfinite(fw_l) and math.isfinite(wt_l)):
                    raise RuntimeError(f"[{arm}] Non-finite val loss (fw={fw_l}, wt={wt_l}) at step {step}; aborting.")
                toks_seen = step * tok_per_step
                pt: dict[str, Any] = {
                    "step": step,
                    "tokens_seen_m": round(toks_seen / 1e6, 2),
                    "elapsed_sec": round(elapsed_total, 1),
                    "train_tok_s": round(toks_seen / max(1e-6, elapsed_total), 1),
                    "val_fw_loss": fw_l,
                    "val_fw_ppl": fw_ppl,
                    "val_wt_loss": wt_l,
                    "val_wt_ppl": wt_ppl,
                    "eval_tok_s": ev_tps,
                }
                if has_bank_s:
                    pt["gate_mean"] = round(m.bank_s.last_gate_mean, 4)  # type: ignore[union-attr]
                    pt["gate_std"] = round(m.bank_s.last_gate_std, 4)  # type: ignore[union-attr]
                curve.append(pt)
                gate_str = f" | gate={pt['gate_mean']:.3f}" if has_bank_s else ""
                print(
                    f"[{arm:14s}] step={step:4d}/{max_steps} ({pt['tokens_seen_m']:6.2f}M tok) | "
                    f"FW_PPL={fw_ppl:6.2f} | WT_PPL={wt_ppl:6.2f} | {pt['train_tok_s']:7.1f} tok/s{gate_str}",
                    flush=True,
                )
                save_json_atomic(
                    report_path,
                    {
                        "arm": arm,
                        "status": "RUNNING",
                        "step": step,
                        "max_steps": max_steps,
                        "curve": curve,
                    },
                )
                if vol_commit is not None:
                    vol_commit()

            # Save checkpoint strictly at complete optimizer-step boundaries (AGENTS.md invariant)
            if ((step % ckpt_every == 0) or (step == max_steps)) and not smoke:
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_ckpt = ckpt_path.with_suffix(".tmp")
                payload: dict[str, Any] = {
                    "arm": arm,
                    "step": step,
                    "seq_cursor": seq_cursor,
                    "elapsed_sec": elapsed_prev + (time.perf_counter() - t_run_start),
                    "curve": curve,
                    "model": m.state_dict(),
                    "optimizer": opt.state_dict(),
                    "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state(device=device) if device.type == "cuda" else None,
                    "rng_np": np.random.get_state(),
                    "rng_py": random.getstate(),
                }
                if has_bank_s:
                    payload["bank_s"] = m.bank_s.bank_s_state_dict()  # type: ignore[union-attr]
                torch.save(payload, tmp_ckpt)
                tmp_ckpt.replace(ckpt_path)
                if vol_commit is not None:
                    vol_commit()
    except BaseException:
        if nvml is not None:
            nvml.stop()
        raise

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    session_dt = time.perf_counter() - t_run_start
    total_dt = elapsed_prev + session_dt
    avg_w = nvml.stop() if nvml is not None else None
    total_toks = max_steps * tok_per_step
    peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1) if device.type == "cuda" else None
    # Note: energy computed on this session's steps; equals full run when not resumed mid-run.
    session_toks = (max_steps - start_step) * tok_per_step
    mj_per_tok = (
        round((avg_w * session_dt * 1000.0) / max(1, session_toks), 4)
        if (avg_w is not None and session_toks > 0)
        else None
    )

    # Verify post-training Bank S export to pinned Host RAM (0 MiB VRAM inference mode)
    exported_host_eval_ok = None
    if has_bank_s:
        m.bank_s.export_to_pinned_host_ram(use_fp16=(device.type == "cuda"))  # type: ignore[union-attr]
        _, post_fw_ppl, _ = _eval_array(va_fw, max_chunks=2)
        exported_host_eval_ok = math.isfinite(post_fw_ppl)

    final_fw = curve[-1]["val_fw_ppl"]
    final_wt = curve[-1]["val_wt_ppl"]
    gate_cfg = ONDA7B_REF_100M["gates"][arm]
    gate_pass = final_fw <= gate_cfg["max_fw_ppl"] and (
        "max_wt_ppl" not in gate_cfg or final_wt < gate_cfg["max_wt_ppl"]
    )

    report = {
        "arm": arm,
        "status": "COMPLETE",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "amp_dtype": str(amp_dtype) if use_amp else "float32",
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "total_unique_params": tot_p,
        "backbone_unique_params": bb_p,
        "bank_s_params": bank_s_params,
        "steps_done": max_steps,
        "tokens_seen_m": round(total_toks / 1e6, 2),
        "train_sec": round(total_dt, 1),
        "train_tok_s": round(total_toks / max(1e-6, total_dt), 1),
        "avg_watts": avg_w,
        "train_mj_per_tok": mj_per_tok,
        "peak_vram_mib": peak_mib,
        "final_fw_ppl": final_fw,
        "final_wt_ppl": final_wt,
        "final_eval_tok_s": curve[-1]["eval_tok_s"],
        "exported_host_eval_ok": exported_host_eval_ok,
        "gate_target": gate_cfg,
        "gate_pass": bool(gate_pass),
        "onda7b_ref_100m": ONDA7B_REF_100M,
        "curve": curve,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    save_json_atomic(report_path, report)
    if vol_commit is not None:
        vol_commit()
    return report


def _run_arm_dispatch(
    arm: str,
    *,
    work_root: Path,
    smoke: bool,
    force: bool = False,
    vol_commit: Any = None,
) -> dict[str, Any]:
    arms = [a for a in VALID_ARMS if a != "prep_shards"] if arm == "all" else [arm]
    out: dict[str, Any] = {}
    for a in arms:
        if a not in VALID_ARMS:
            raise ValueError(f"Unsupported arm '{a}'. Valid: {VALID_ARMS} or 'all'")
        if a == "prep_shards":
            out[a] = prepare_modal_shards(
                work_root / "shards",
                target_train_tokens=16_384 if smoke else 102_000_000,
                val_tokens=1024 if smoke else 131_072,
                smoke=smoke,
                vol_commit=vol_commit,
            )
        elif a == "l2_probe":
            out[a] = run_l2_probe(
                smoke=smoke, report_path=work_root / "reports" / "l2_probe_report.json", vol_commit=vol_commit
            )
        else:
            out[a] = run_training_arm(a, work_root=work_root, smoke=smoke, force=force, vol_commit=vol_commit)
    return out


# ---------------------------------------------------------------------------
# Optional Modal App Wiring (gracefully skipped when running --smoke-cpu locally)
# ---------------------------------------------------------------------------

try:
    import modal  # type: ignore

    app = modal.App("llm2-onda8-100m-bf16")
    vol = modal.Volume.from_name("llm2-onda8-100m-bf16", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch", "triton", "datasets", "transformers", "pynvml", "numpy")
        .add_local_dir(str(ROOT / "src"), remote_path="/root/repo/src")
        .add_local_dir(str(ROOT / "scripts"), remote_path="/root/repo/scripts")
    )

    @app.function(image=image, cpu=4.0, memory=16384, timeout=3_600, volumes={str(VOL_MOUNT): vol})
    def run_prep_shards_cpu() -> dict[str, Any]:
        return _run_arm_dispatch("prep_shards", work_root=VOL_MOUNT, smoke=False, force=False, vol_commit=vol.commit)

    @app.function(image=image, gpu="L4", timeout=10_800, volumes={str(VOL_MOUNT): vol})
    def run_arm_l4(arm: str = "l2_probe", force: bool = False) -> dict[str, Any]:
        _enable_tf32()
        return _run_arm_dispatch(arm, work_root=VOL_MOUNT, smoke=False, force=force, vol_commit=vol.commit)

    @app.function(image=image, gpu="A100", timeout=10_800, volumes={str(VOL_MOUNT): vol})
    def run_arm_a100(arm: str = "l2_probe", force: bool = False) -> dict[str, Any]:
        _enable_tf32()
        return _run_arm_dispatch(arm, work_root=VOL_MOUNT, smoke=False, force=force, vol_commit=vol.commit)

    @app.local_entrypoint()
    def modal_main(arm: str = "l2_probe", gpu: str = "L4", force: bool = False) -> None:
        gpu_u = gpu.upper()
        if arm == "prep_shards" or gpu_u == "CPU":
            res = run_prep_shards_cpu.remote()
        elif gpu_u == "L4":
            res = run_arm_l4.remote(arm=arm, force=force)
        elif gpu_u == "A100":
            res = run_arm_a100.remote(arm=arm, force=force)
        else:
            raise ValueError(f"Unsupported --gpu '{gpu}'. Choose 'CPU', 'L4', or 'A100'.")
        print(json.dumps(res, indent=2, ensure_ascii=False))
except ImportError:
    modal = None


def main() -> None:
    parser = argparse.ArgumentParser(description="Onda 8 Modal 100M BF16 runner (+ local --smoke-cpu).")
    parser.add_argument("--arm", choices=[*VALID_ARMS, "all"], default="all")
    parser.add_argument("--smoke-cpu", action="store_true", help="Run fast CPU smoke across selected arm(s).")
    parser.add_argument("--force", action="store_true", help="Re-run even if a COMPLETE report already exists.")
    parser.add_argument("--work-dir", type=str, default=None, help="Override local work directory.")
    args = parser.parse_args()

    _enable_tf32()
    if args.smoke_cpu:
        with tempfile.TemporaryDirectory(prefix="onda8_modal_smoke_") as tmpdir:
            res = _run_arm_dispatch(args.arm, work_root=Path(tmpdir), smoke=True, force=True)
        summary = {
            k: (
                v if k == "prep_shards" else (
                    v.get("sweeps", {}).get("d128_smoke", {}).get("summary") if k == "l2_probe" else {
                        "backbone_params": v["backbone_unique_params"],
                        "bank_s_params": v["bank_s_params"],
                        "final_fw_ppl": v["final_fw_ppl"],
                        "exported_host_eval_ok": v["exported_host_eval_ok"],
                    }
                )
            )
            for k, v in res.items()
        }
        print(f"[SMOKE-CPU] All {len(res)} arm(s) passed! {json.dumps(summary)}", flush=True)
    else:
        wdir = Path(args.work_dir) if args.work_dir else VOL_MOUNT
        res = _run_arm_dispatch(args.arm, work_root=wdir, smoke=False, force=args.force)
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
