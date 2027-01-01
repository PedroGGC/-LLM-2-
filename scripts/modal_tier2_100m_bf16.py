"""Tier 2 Modal L4 BF16 Package — 2KB-KV int4 Fusion, SU2-Chunk 100M BF16, and Moonshot H-P5/H2-9 L4 Probes.

Reuses the existing /vol/onda8_modal volume (102M FineWeb-Edu shards + trained fusion_h1h4h2 checkpoint).
All Modal functions have explicit timeouts, zero min_containers/keep_warm, and immediate NaN/Inf/OOM abort.

Arms (--arm {fusion_2kb_kv, su2_chunk_top3, moonshot_l4_probes}):
  1. fusion_2kb_kv      (100M tok BF16 on L4): Onda 8 Fusion + Shared Cross-Layer int4 2KB-KV @ L=9 (36 B/tok).
                        Gate: FW_PPL <= 67.5 (170.7x less global KV cache vs FP16 3L global).
  2. su2_chunk_top3     (100M tok BF16 on L4): Moonshot R1 H-P2 (9L SU2-Chunk SO(4) + 3L Global RoPE, SwiGLU).
                        Gate: FW_PPL <= 72.5 + WY-chunk parity < 1e-5.
  3. moonshot_l4_probes (<10 min on L4): Real CUDA + NVML kill-switches for Moonshot H-P5 (Hadamard-Syndrome)
                        and Moonshot H2-9 (10 sequential algorithmic skills on frozen fusion_h1h4h2 features).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", Path("/root/repo/src")):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from llm2.research.tier2_moonshot_gpu import (  # noqa: E402
    DASCATransformerLM,
    DendriticConeKaczmarzGPU,
    E7ReLU2GQA2LM,
    Fusion2KBKVTop3LM,
    FusionGateRQ2BitLM,
    FusionMarlinPhiLM,
    FusionSuperV1LM,
    MLAInt4InterleavedLM,
    MonarchSwiGLULM,
    MorphoChebyK2SwiGLULM,
    SU2TopGlobalLM,
    count_unique_params,
)

VOL_MOUNT = Path("/vol/onda8_modal")
VALID_ARMS = (
    "fusion_2kb_kv",
    "fusion_2kb_kv_dc128",
    "mla_int4_interleaved",
    "fusion_gaterq_2bit",
    "fusion_marlin_phi",
    "fusion_super_v1",
    "e7_relu2_gqa2",
    "morpho_cheby_k2_swiglu",
    "monarch_swiglu",
    "dasca_swiglu",
    "su2_chunk_top3",
    "moonshot_l4_probes",
)

TIER2_GATES = {
    "fusion_2kb_kv": {"max_fw_ppl": 67.5, "ref_fusion_fw_ppl": 64.92, "ref_dense_fw_ppl": 72.86},
    "fusion_2kb_kv_dc128": {"max_fw_ppl": 66.5, "ref_fusion_fw_ppl": 64.92, "ref_dense_fw_ppl": 72.86},
    "mla_int4_interleaved": {"max_fw_ppl": 68.5, "ref_h4_fw_ppl": 67.06, "ref_dense_fw_ppl": 72.86},
    "fusion_gaterq_2bit": {"max_fw_ppl": 66.5, "ref_fusion_fw_ppl": 64.92, "ref_dense_fw_ppl": 72.86},
    "fusion_marlin_phi": {"max_fw_ppl": 64.5, "ref_fusion_fw_ppl": 64.92, "ref_dense_fw_ppl": 72.86},
    "fusion_super_v1": {
        "max_fw_ppl": 67.5,
        "max_wt_ppl": 192.0,
        "ref_fusion_fw_ppl": 64.92,
        "ref_dense_fw_ppl": 72.86,
    },
    "e7_relu2_gqa2": {"max_fw_ppl": 72.5, "ref_dense_fw_ppl": 72.86},
    "morpho_cheby_k2_swiglu": {"max_fw_ppl": 74.0, "ref_dense_fw_ppl": 72.86},
    "monarch_swiglu": {"max_fw_ppl": 74.0, "ref_dense_fw_ppl": 72.86},
    "dasca_swiglu": {"max_fw_ppl": 72.5, "ref_dense_fw_ppl": 72.86},
    "su2_chunk_top3": {"max_fw_ppl": 72.5, "ref_dense_fw_ppl": 72.86},
}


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
        return round(sum(self._samples) / len(self._samples), 2) if self._samples else None


def _load_existing_shards(shard_dir: Path, *, smoke: bool) -> dict[str, Any]:
    if smoke:
        shard_dir.mkdir(parents=True, exist_ok=True)
        g = np.random.default_rng(42)
        tr = shard_dir / "train_fineweb.bin"
        vf = shard_dir / "val_fineweb.bin"
        vw = shard_dir / "val_wikitext.bin"
        g.integers(0, 256, size=16_384, dtype=np.uint16).tofile(tr)
        g.integers(0, 256, size=1024, dtype=np.uint16).tofile(vf)
        g.integers(0, 256, size=1024, dtype=np.uint16).tofile(vw)
        return {"train_path": str(tr), "val_fw_path": str(vf), "val_wt_path": str(vw), "vocab_size": 256}
    meta = json.loads((shard_dir / "shards_meta.json").read_text(encoding="utf-8"))
    return {
        "train_path": str(shard_dir / "train_fineweb.bin"),
        "val_fw_path": str(shard_dir / "val_fineweb.bin"),
        "val_wt_path": str(shard_dir / "val_wikitext.bin"),
        "vocab_size": int(meta["vocab_size"]),
    }


def build_tier2_model(arm: str, *, vocab_size: int, seq_len: int, smoke: bool) -> torch.nn.Module:
    dim = 64 if smoke else 512
    n_heads = 4 if smoke else 8
    hidden = 128 if smoke else 1536
    if arm in ("fusion_2kb_kv", "fusion_2kb_kv_dc128"):
        dc = (16 if smoke else 64) if arm == "fusion_2kb_kv" else (32 if smoke else 128)
        return Fusion2KBKVTop3LM(
            vocab_size=vocab_size,
            dim=dim,
            n_heads=n_heads,
            hidden_dim=hidden,
            core_layers=1 if smoke else 2,
            n_loops=2 if smoke else 4,
            coda_layers=2 if smoke else 3,
            action_heads=1 if smoke else 2,
            chunk_size=16 if smoke else 64,
            kv_latent_dim=dc,
            num_entries=512 if smoke else (1 << 20),
            engram_dim=32 if smoke else 128,
            d_gate=16 if smoke else 64,
            dropout=0.15,
            max_seq_len=max(1024, seq_len),
            resident_gpu=(not smoke),
        )
    if arm == "mla_int4_interleaved":
        return MLAInt4InterleavedLM(
            vocab_size=vocab_size,
            dim=dim,
            n_layers=4 if smoke else 12,
            n_heads=n_heads,
            hidden_dim=hidden,
            action_heads=1 if smoke else 2,
            chunk_size=16 if smoke else 64,
            kv_latent_dim=32 if smoke else 128,
            max_seq_len=max(1024, seq_len),
        )
    if arm == "fusion_gaterq_2bit":
        return FusionGateRQ2BitLM(
            vocab_size=vocab_size,
            dim=dim,
            n_heads=n_heads,
            hidden_dim=hidden,
            core_layers=1 if smoke else 2,
            n_loops=2 if smoke else 4,
            coda_layers=2 if smoke else 3,
            action_heads=1 if smoke else 2,
            chunk_size=16 if smoke else 64,
            num_entries=512 if smoke else (1 << 20),
            engram_dim=32 if smoke else 128,
            d_gate=16 if smoke else 64,
            dropout=0.15,
            max_seq_len=max(1024, seq_len),
            resident_gpu=(not smoke),
        )
    if arm == "fusion_marlin_phi":
        return FusionMarlinPhiLM(
            vocab_size=vocab_size,
            dim=dim,
            n_heads=n_heads,
            hidden_dim=hidden,
            core_layers=1 if smoke else 2,
            n_loops=2 if smoke else 4,
            coda_layers=2 if smoke else 3,
            action_heads=1 if smoke else 2,
            chunk_size=16 if smoke else 64,
            num_entries=512 if smoke else (1 << 20),
            engram_dim=32 if smoke else 128,
            d_gate=16 if smoke else 64,
            dropout=0.15,
            max_seq_len=max(1024, seq_len),
            resident_gpu=(not smoke),
            phi_rank=8 if smoke else 32,
        )
    if arm == "fusion_super_v1":
        return FusionSuperV1LM(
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
            num_entries=512 if smoke else (1 << 20),
            engram_dim=32 if smoke else 128,
            d_gate=16 if smoke else 64,
            dropout=0.15,
            max_seq_len=max(1024, seq_len),
            resident_gpu=(not smoke),
            phi_rank=8 if smoke else 32,
        )
    if arm == "e7_relu2_gqa2":
        return E7ReLU2GQA2LM(
            vocab_size=vocab_size,
            dim=dim,
            n_layers=4 if smoke else 12,
            n_heads=n_heads,
            hidden_dim=192 if smoke else 2048,
            action_heads=1 if smoke else 2,
            chunk_size=16 if smoke else 64,
            max_seq_len=max(1024, seq_len),
        )
    if arm == "morpho_cheby_k2_swiglu":
        return MorphoChebyK2SwiGLULM(
            vocab_size=vocab_size,
            dim=dim,
            n_layers=4 if smoke else 12,
            n_heads=n_heads,
            hidden_dim=hidden,
            order=2,
        )
    if arm == "monarch_swiglu":
        return MonarchSwiGLULM(
            vocab_size=vocab_size,
            dim=dim,
            n_layers=4 if smoke else 12,
            n_heads=n_heads,
            hidden_dim=hidden,
            n_blocks=4 if smoke else 8,
        )
    if arm == "dasca_swiglu":
        return DASCATransformerLM(
            vocab_size=vocab_size,
            dim=dim,
            n_layers=4 if smoke else 12,
            n_heads=n_heads,
            hidden_dim=hidden,
        )
    if arm == "su2_chunk_top3":
        return SU2TopGlobalLM(
            vocab_size=vocab_size,
            dim=dim,
            n_layers=4 if smoke else 12,
            n_heads=n_heads,
            hidden_dim=hidden,
            action_heads=1 if smoke else 2,
            chunk_size=8 if smoke else 16,
        )
    raise ValueError(f"Unknown training arm: {arm}")


def run_tier2_training_arm(
    arm: str,
    *,
    work_root: Path,
    smoke: bool,
    force: bool = False,
    vol_commit: Any = None,
) -> dict[str, Any]:
    _enable_tf32()
    report_path = work_root / "reports" / f"tier2_{arm}_report.json"
    ckpt_path = work_root / "checkpoints" / f"tier2_{arm}" / "latest.pt"
    if report_path.exists() and not force and not smoke:
        prev = json.loads(report_path.read_text(encoding="utf-8"))
        if prev.get("status") == "COMPLETE":
            return prev

    device = torch.device("cpu" if smoke or not torch.cuda.is_available() else "cuda:0")
    use_amp = device.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = use_amp and (not use_bf16)

    shards = _load_existing_shards(work_root / "shards", smoke=smoke)
    seed_all(42)
    seq_len = 32 if smoke else 512
    micro_bsz = 4 if smoke else 8
    grad_accum = 2 if smoke else 4  # 16,384 tok/step -> 6,100 steps = 99.94M tokens
    max_steps = 6 if smoke else 6100
    eval_every = 3 if smoke else 305
    ckpt_every = 3 if smoke else 1220
    vocab_size = int(shards["vocab_size"])

    tr_mm = np.memmap(shards["train_path"], dtype=np.uint16, mode="r")
    va_fw = np.fromfile(shards["val_fw_path"], dtype=np.uint16)
    va_wt = np.fromfile(shards["val_wt_path"], dtype=np.uint16)

    m = build_tier2_model(arm, vocab_size=vocab_size, seq_len=seq_len, smoke=smoke).to(device)
    tot_p, bb_p = count_unique_params(m)
    has_bank_s = hasattr(m, "bank_s")
    bank_s_params = int(m.bank_s.host_table.numel()) if has_bank_s else 0  # type: ignore[union-attr]

    # Pre-train WY-chunk parity verification for su2_chunk_top3
    wy_parity_err = None
    if arm == "su2_chunk_top3":
        m.eval()
        with torch.no_grad():
            x_chk = torch.randn(2, 24, m.dim, device=device, dtype=torch.float32)  # type: ignore[arg-type]
            mix0 = m.mixers[0]  # type: ignore[index]
            y_c = mix0(x_chk, use_sequential=False)
            y_s = mix0(x_chk, use_sequential=True)
            wy_parity_err = float((y_c - y_s).abs().max().item())
        m.train()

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

    start_step, seq_cursor, elapsed_prev = 0, 0, 0.0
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
                    raise RuntimeError(f"[{arm}] Non-finite loss ({loss.item()}) at step {step}; aborting.")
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
                    raise RuntimeError(f"[{arm}] Non-finite val loss at step {step}; aborting.")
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
                curve.append(pt)
                print(
                    f"[tier2:{arm:14s}] step={step:4d}/{max_steps} ({pt['tokens_seen_m']:6.2f}M tok) | "
                    f"FW_PPL={fw_ppl:6.2f} | WT_PPL={wt_ppl:6.2f} | {pt['train_tok_s']:7.1f} tok/s",
                    flush=True,
                )
                save_json_atomic(report_path, {"arm": arm, "status": "RUNNING", "step": step, "curve": curve})
                if vol_commit is not None:
                    vol_commit()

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
    session_toks = (max_steps - start_step) * tok_per_step
    mj_per_tok = round((avg_w * session_dt * 1000.0) / max(1, session_toks), 4) if avg_w is not None else None

    exported_host_eval_ok = None
    if has_bank_s:
        m.bank_s.export_to_pinned_host_ram(use_fp16=(device.type == "cuda"))  # type: ignore[union-attr]
        _, post_fw_ppl, _ = _eval_array(va_fw, max_chunks=2)
        exported_host_eval_ok = math.isfinite(post_fw_ppl)

    final_fw = curve[-1]["val_fw_ppl"]
    final_wt = curve[-1]["val_wt_ppl"]
    gate_cfg = TIER2_GATES[arm]
    wt_ok = (final_wt <= gate_cfg["max_wt_ppl"]) if "max_wt_ppl" in gate_cfg else True
    host_ok = (exported_host_eval_ok is True) if has_bank_s else True
    gate_pass = (
        final_fw <= gate_cfg["max_fw_ppl"]
        and wt_ok
        and host_ok
        and (wy_parity_err is None or wy_parity_err < 1e-5)
    )

    report = {
        "arm": arm,
        "status": "COMPLETE",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "amp_dtype": str(amp_dtype) if use_amp else "float32",
        "total_unique_params": tot_p,
        "backbone_unique_params": bb_p,
        "bank_s_params": bank_s_params,
        "kv_bytes_per_tok": getattr(m, "kv_bytes_per_tok", None),
        "wy_parity_err": wy_parity_err,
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
        "curve": curve,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    save_json_atomic(report_path, report)
    if vol_commit is not None:
        vol_commit()
    return report


# ---------------------------------------------------------------------------
# Arm 3: Moonshot R1 (H-P5) & R2 (H2-9) Real GPU L4 Kill-Switches
# ---------------------------------------------------------------------------


def _wht_gpu(x: torch.Tensor) -> torch.Tensor:
    """In-register-style vectorized orthonormal Walsh-Hadamard Transform on last dim N=2^k."""
    n = x.shape[-1]
    h = x
    step = 1
    while step < n:
        h = h.view(*x.shape[:-1], n // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.cat([a + b, a - b], dim=-1)
        step *= 2
    return h.view_as(x) / math.sqrt(float(n))


def run_moonshot_l4_probes(
    *,
    work_root: Path,
    smoke: bool,
    vol_commit: Any = None,
) -> dict[str, Any]:
    """Run real L4 GPU kill-switches for Moonshot H-P5 (Hadamard-Syndrome) and H2-9 (10-skill Dendritic-Cone)."""
    device = torch.device("cpu" if smoke or not torch.cuda.is_available() else "cuda:0")
    seed_all(202702)
    report_path = work_root / "reports" / "tier2_moonshot_l4_probes_report.json"

    # --- Probe A: H2-9 Dendritic-Cone-Kaczmarz (10 sequential skills on L4, 0 .backward()) ---
    n_skills = 4 if smoke else 10
    d_in = 32 if smoke else 128
    d_out = 16 if smoke else 32
    rank = 16 if smoke else 32
    n_train = 60 if smoke else 180
    n_test = 40 if smoke else 120
    epochs = 10 if smoke else 24

    g_cpu = torch.Generator().manual_seed(202702)
    # Build orthonormal skill prototypes in R^{d_in}
    q_proto, _ = torch.linalg.qr(torch.randn(d_in, n_skills * 4, generator=g_cpu), mode="reduced")
    bank = DendriticConeKaczmarzGPU(
        d_in=d_in,
        d_out=d_out,
        rank=rank,
        max_branches=n_skills + 4,
        tau_min=0.30,
        delta_margin=0.22,
        delta_sep=0.10,
    ).to(device)

    skill_data: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for s in range(n_skills):
        center = q_proto[:, s * 4]
        basis = q_proto[:, s * 4 + 1 : s * 4 + 4]  # 3D local subspace per skill
        w_rule = torch.randn(3, d_out, generator=g_cpu) * 0.7
        w_quad = torch.randn(3, d_out, generator=g_cpu) * 0.5

        def _make_xy(n: int) -> tuple[torch.Tensor, torch.Tensor]:
            coeffs = torch.randn(n, 3, generator=g_cpu) * 0.25
            xs = center.unsqueeze(0) + coeffs @ basis.T + 0.02 * torch.randn(n, d_in, generator=g_cpu)
            xs = F.normalize(xs, dim=-1) * math.sqrt(float(d_in))
            # Distinct non-linear algorithmic operator per skill
            if s % 3 == 0:
                ys = torch.tanh(coeffs @ w_rule) + 0.5 * (coeffs.pow(2) @ w_quad)
            elif s % 3 == 1:
                ys = torch.sin(2.0 * (coeffs @ w_rule)) + 0.3 * (coeffs @ w_quad)
            else:
                ys = F.relu(coeffs @ w_rule) - 0.5 * torch.tanh(coeffs.pow(2) @ w_quad)
            return xs.to(device), ys.to(device)

        x_tr, y_tr = _make_xy(n_train)
        x_te, y_te = _make_xy(n_test)
        skill_data.append((x_tr, y_tr, x_te, y_te))

    def _eval_skill(x_te: torch.Tensor, y_te: torch.Tensor) -> tuple[float, float]:
        pred, _ = bank.predict_delta(x_te)
        rel = (pred - y_te).norm(dim=-1) / (y_te.norm(dim=-1) + 1e-6)
        cos = F.cosine_similarity(pred, y_te, dim=-1)
        acc = float(((rel <= 0.40) & (cos >= 0.85)).float().mean().item())
        return acc, float(cos.mean().item())

    imm_accs: list[float] = []
    for s in range(n_skills):
        x_tr, y_tr, x_te, y_te = skill_data[s]
        for _ in range(epochs):
            for i in range(x_tr.shape[0]):
                bank.local_step(x_tr[i], y_tr[i], rng=g_cpu)
        bank.consolidate_plastic_branches(x_tr, y_tr, refine_epochs=3)
        acc_s, _ = _eval_skill(x_te, y_te)
        imm_accs.append(round(acc_s, 4))

    fin_accs: list[float] = []
    fin_cos: list[float] = []
    for s in range(n_skills):
        _, _, x_te, y_te = skill_data[s]
        acc_s, cos_s = _eval_skill(x_te, y_te)
        fin_accs.append(round(acc_s, 4))
        fin_cos.append(round(cos_s, 4))

    mean_imm = round(sum(imm_accs) / len(imm_accs), 4)
    mean_fin = round(sum(fin_accs) / len(fin_accs), 4)
    retention_drop_pp = round((mean_imm - mean_fin) * 100.0, 3)

    # Measure single-token B=1 sparse dispatch latency on L4 (kill-switch < 50 us/tok)
    x_probe = skill_data[0][2][0:1]
    for _ in range(20):
        bank.predict_delta(x_probe)
    n_bench = 50 if smoke else 500
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(n_bench):
        bank.predict_delta(x_probe)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    h29_us_per_tok = round(((time.perf_counter() - t0) / n_bench) * 1e6, 2)

    # --- Probe B: H-P5 Hadamard-Syndrome WHT GPU Latency + Pinned RAM DMA ---
    n_code = 128
    m_facts = 256 if smoke else 1024
    x_h = torch.randn(1, n_code, device=device, dtype=torch.float32)
    pinned_table = torch.randn(m_facts, n_code, dtype=torch.float16)
    if device.type == "cuda":
        pinned_table = pinned_table.pin_memory()
    for _ in range(20):
        _ = _wht_gpu(x_h)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t1 = time.perf_counter()
    for i in range(n_bench):
        y_wht = _wht_gpu(torch.clamp(x_h, -1.8, 1.8))
        idx = int(y_wht[0, 0].item() > 0.0) * (i % m_facts)
        _ = pinned_table[idx].to(device, non_blocking=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    hp5_wht_dma_us = round(((time.perf_counter() - t1) / n_bench) * 1e6, 2)

    report = {
        "arm": "moonshot_l4_probes",
        "status": "COMPLETE",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "h29_dendritic_kaczmarz": {
            "n_skills": n_skills,
            "active_branches": bank.n_active,
            "backward_calls": 0,
            "per_skill_immediate_acc": imm_accs,
            "per_skill_final_acc": fin_accs,
            "mean_immediate_acc": mean_imm,
            "mean_final_acc": mean_fin,
            "mean_final_cosine": round(sum(fin_cos) / len(fin_cos), 4),
            "retention_drop_pp": retention_drop_pp,
            "b1_dispatch_us_per_tok": h29_us_per_tok,
            "retention_gate_pass": retention_drop_pp <= 5.0 and mean_fin >= 0.85,
            "latency_note": "Eager PyTorch loop over active branches (fused Triton/C++ removes Python dispatch).",
        },
        "hp5_hadamard_syndrome": {
            "N_code": n_code,
            "M_facts_pinned": m_facts,
            "pinned_vram_extra_mib": 0.0,
            "wht_plus_pinned_dma_us_per_tok": hp5_wht_dma_us,
        },
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    save_json_atomic(report_path, report)
    if vol_commit is not None:
        vol_commit()
    return report


def _dispatch(arm: str, *, work_root: Path, smoke: bool, force: bool = False, vol_commit: Any = None) -> dict[str, Any]:
    if arm == "moonshot_l4_probes":
        return {arm: run_moonshot_l4_probes(work_root=work_root, smoke=smoke, vol_commit=vol_commit)}
    return {arm: run_tier2_training_arm(arm, work_root=work_root, smoke=smoke, force=force, vol_commit=vol_commit)}


try:
    import modal  # type: ignore

    app = modal.App("llm2-tier2-100m-bf16")
    vol = modal.Volume.from_name("llm2-onda8-100m-bf16", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch", "triton", "datasets", "transformers", "pynvml", "numpy")
        .add_local_dir(str(ROOT / "src"), remote_path="/root/repo/src")
        .add_local_dir(str(ROOT / "scripts"), remote_path="/root/repo/scripts")
    )

    @app.function(image=image, gpu="L4", timeout=10_800, volumes={str(VOL_MOUNT): vol})
    def run_tier2_l4(arm: str = "fusion_2kb_kv", force: bool = False) -> dict[str, Any]:
        _enable_tf32()
        return _dispatch(arm, work_root=VOL_MOUNT, smoke=False, force=force, vol_commit=vol.commit)

    @app.local_entrypoint()
    def modal_main(arm: str = "fusion_2kb_kv", force: bool = False, spawn: bool = False) -> None:
        if spawn:
            fc = run_tier2_l4.spawn(arm=arm, force=force)
            print(f"[SPAWNED] arm={arm} call_id={fc.object_id}", flush=True)
            return
        res = run_tier2_l4.remote(arm=arm, force=force)
        print(json.dumps(res, indent=2, ensure_ascii=False))
except ImportError:
    modal = None


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier 2 Modal L4 BF16 runner (+ local --smoke-cpu).")
    parser.add_argument("--arm", choices=[*VALID_ARMS, "all"], default="all")
    parser.add_argument("--smoke-cpu", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    _enable_tf32()
    arms = list(VALID_ARMS) if args.arm == "all" else [args.arm]
    if args.smoke_cpu:
        with tempfile.TemporaryDirectory(prefix="tier2_modal_smoke_") as tmpdir:
            out: dict[str, Any] = {}
            for a in arms:
                out.update(_dispatch(a, work_root=Path(tmpdir), smoke=True, force=True))
        print(f"[SMOKE-CPU] Tier 2 {len(out)} arm(s) passed!", flush=True)
    else:
        for a in arms:
            res = _dispatch(a, work_root=VOL_MOUNT, smoke=False, force=args.force)
            print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
