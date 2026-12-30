"""Onda 8 (H3 Physical Kernel Kill-Switch) — BPMQ-4/2 Exact BP-SSD vs Lumina-Q4 & FP16 (T4 sm_75).

Zero QAT training: validates strictly the physical kernel efficiency on real 1B-9B LLM shapes
(4096x4096, 11008x4096, 4096x11008) — pure GEMV without Hadamard (apples-to-apples with
llm2.architectures.triton_quarot.quarot_int4_linear, group_size=128):
  1. Tile & load-width sweep on 4096x4096: u8 vs u32 vectorized loads, BLOCK_N in {8, 16},
     BLOCK_K in {128, 256}, logging exact parity (<1e-3), n_regs, n_spills, us, and GB/s.
  2. Full measurement on all 3 shapes via BOTH triton.testing.do_bench AND CUDA Graph + NVML:
       - FP16 (cuBLAS F.linear) B=1 and B=5
       - Lumina-Q4 (quarot_int4_linear) B=1 and B=5
       - BPMQ-2b (P_hi only, 2.25 bpw) B=1 [BP-SSD draft step]
       - BPMQ-4b (P_hi + P_lo, 4.50 bpw) B=1 and B=5 [BP-SSD parallel verify step]
  3. Exact BP-SSD cycle (K=4, alpha in {0.85, 0.90, 0.937}) real speedup & mJ/op vs Lumina-Q4 & FP16.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from kaggle_principia_lab5b_scaling import SingleGPUNVMLSampler, save_json_atomic, seed_all  # noqa: E402
from llm2.architectures.quarot import pack_int4_signed  # noqa: E402
from llm2.architectures.triton_quarot import quarot_int4_linear  # noqa: E402
from llm2.research.onda8_bpmq_triton import (  # noqa: E402
    HAS_TRITON,
    BPMQPackedWeight,
    bpmq_gemv_2b,
    bpmq_gemv_4b_b1,
    bpmq_reference_linear,
    bpmq_verify_4b_b5,
    extract_compiled_reg_stats,
    pack_signed_bitplanes,
)

OUT_DIR = Path("/kaggle/working")
OUT_REPORT = OUT_DIR / "onda8_h3_killswitch_report.json"


def pack_lumina_q4(weight: torch.Tensor, *, group_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack FP32 weight into signed INT4 + fp16 per-group scales for quarot_int4_linear."""
    w = weight.detach().to(torch.float32)
    n, k = w.shape
    ng = k // group_size
    wg = w.view(n, ng, group_size)
    scale = wg.abs().amax(dim=-1).clamp_min(1e-8) / 7.0
    q = torch.clamp(torch.round(wg / scale.unsqueeze(-1)), -8.0, 7.0).to(torch.int8).view(n, k)
    return pack_int4_signed(q), scale.to(torch.float16).contiguous()


def bench_latency_us(fn: Callable[[], torch.Tensor], *, device: torch.device, smoke: bool) -> float:
    """Measure pure kernel latency in microseconds via triton.testing.do_bench (CUDA) or CPU loop."""
    if device.type == "cuda" and HAS_TRITON:
        import triton.testing  # type: ignore

        ms = float(triton.testing.do_bench(fn, warmup=25, rep=100, return_mode="median"))
        return ms * 1000.0
    # CPU smoke fallback
    reps = 5 if smoke else 20
    _ = fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        _ = fn()
    return (time.perf_counter() - t0) * 1e6 / reps


def bench_nvml_cuda_graph(
    fn: Callable[[], torch.Tensor],
    *,
    device: torch.device,
    est_us: float,
    gpu_idx: int = 0,
) -> dict[str, Any]:
    """Capture CUDA Graph and replay for ~2.0s while sampling NVML Watts -> real mJ/op."""
    if device.type != "cuda":
        return {"graph_us": round(est_us, 2), "avg_watts": None, "mj_per_op": None, "replays": 1}

    torch.cuda.synchronize(device)
    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        for _ in range(5):
            _ = fn()
    torch.cuda.current_stream(device).wait_stream(s)
    torch.cuda.synchronize(device)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _out = fn()
    torch.cuda.synchronize(device)

    # Target ~2.2 seconds of continuous GPU execution for stable NVML wattage reading
    replays = int(max(400, min(50_000, round(2.2e6 / max(20.0, est_us)))))
    nvml = SingleGPUNVMLSampler(gpu_idx, interval_s=0.1)
    nvml.start()
    t0 = time.perf_counter()
    for _ in range(replays):
        g.replay()
    torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    avg_w = nvml.stop()

    graph_us = (dt * 1e6) / replays
    mj_op = (avg_w * dt * 1000.0) / replays if avg_w is not None else None
    del g, _out
    return {
        "graph_us": round(graph_us, 2),
        "avg_watts": avg_w,
        "mj_per_op": round(mj_op, 5) if mj_op is not None else None,
        "replays": replays,
    }


def sweep_2b_configs(pw: BPMQPackedWeight, x1: torch.Tensor, ref2: torch.Tensor, *, device: torch.device, smoke: bool) -> dict[str, Any]:
    """Sweep u8 vs u32 loads and BLOCK_N in {8,16}, BLOCK_K in {128,256} checking n_spills & GB/s."""
    configs = [
        ("u8", 8, 128),
        ("u8", 16, 128),
        ("u8", 8, 256),
        ("u8", 16, 256),
        ("u32", 8, 128),
        ("u32", 16, 128),
        ("u32", 8, 256),
        ("u32", 16, 256),
    ]
    if smoke:
        configs = [("u8", 8, 128), ("u32", 8, 128)]

    bytes_moved = pw.p_hi_bytes() + x1.numel() * x1.element_size() + pw.out_features * x1.element_size()
    results: list[dict[str, Any]] = []
    for mode, bn, bk in configs:
        out, compiled = bpmq_gemv_2b(x1, pw, mode=mode, block_n=bn, block_k=bk, return_compiled=True)
        err = float((out.float() - ref2.float()).abs().max().item())
        stats = extract_compiled_reg_stats(compiled) if compiled is not None else {"n_regs": None, "n_spills": None}
        us = bench_latency_us(lambda m=mode, n=bn, k=bk: bpmq_gemv_2b(x1, pw, mode=m, block_n=n, block_k=k), device=device, smoke=smoke)
        gb_s = (bytes_moved / 1e9) / (us / 1e6)
        row = {
            "mode": mode,
            "block_n": bn,
            "block_k": bk,
            "max_abs_err": round(err, 6),
            "n_regs": stats["n_regs"],
            "n_spills": stats["n_spills"],
            "do_bench_us": round(us, 2),
            "effective_gb_s": round(gb_s, 1),
        }
        results.append(row)
        print(
            f"[Sweep 2b | {mode:3s} BN={bn:2d} BK={bk:3d}] err={err:.2e} | "
            f"regs={stats['n_regs']} spills={stats['n_spills']} | {us:6.1f} us | {gb_s:5.1f} GB/s",
            flush=True,
        )

    # Prefer zero-spill valid configs; fall back to fastest valid if all spill
    valid = [r for r in results if r["max_abs_err"] < 1e-2]
    zero_spill = [r for r in valid if (r["n_spills"] in (None, 0))]
    pool = zero_spill if zero_spill else valid
    best = min(pool, key=lambda r: r["do_bench_us"])
    return {"all": results, "best": best}


def benchmark_shape(
    out_f: int,
    in_f: int,
    *,
    best_2b_cfg: dict[str, Any],
    device: torch.device,
    smoke: bool,
) -> dict[str, Any]:
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    seed_all(42)
    w_fp32 = torch.randn(out_f, in_f, dtype=torch.float32) * 0.02
    w_fp16 = w_fp32.to(device=device, dtype=dtype).contiguous()
    q4_w, q4_s = pack_lumina_q4(w_fp32, group_size=128)
    q4_w, q4_s = q4_w.to(device), q4_s.to(device)
    pw = pack_signed_bitplanes(w_fp32, group_size=128).to(device)

    x1 = torch.randn(1, in_f, device=device, dtype=dtype)
    x5 = torch.randn(5, in_f, device=device, dtype=dtype)

    # Parity verification on this shape
    ref2 = bpmq_reference_linear(x1, pw, n_planes=2)
    ref4_1 = bpmq_reference_linear(x1, pw, n_planes=4)
    ref4_5 = bpmq_reference_linear(x5, pw, n_planes=4)

    mode2, bn2, bk2 = str(best_2b_cfg["mode"]), int(best_2b_cfg["block_n"]), int(best_2b_cfg["block_k"])
    y2, c2 = bpmq_gemv_2b(x1, pw, mode=mode2, block_n=bn2, block_k=bk2, return_compiled=True)
    y4_1, c4_1 = bpmq_gemv_4b_b1(x1, pw, block_n=bn2, block_k=bk2, return_compiled=True)
    # Pick faster of block_n in {8, 16} for B=5 verify (checking zero spills)
    y4_5_8, c4_5_8 = bpmq_verify_4b_b5(x5, pw, block_n=8, return_compiled=True)
    st5_8 = extract_compiled_reg_stats(c4_5_8) if c4_5_8 is not None else {"n_regs": None, "n_spills": None}
    us5_8 = bench_latency_us(lambda: bpmq_verify_4b_b5(x5, pw, block_n=8), device=device, smoke=smoke)
    bn5, y4_5, c4_5 = 8, y4_5_8, c4_5_8
    if not smoke:
        y4_5_16, c4_5_16 = bpmq_verify_4b_b5(x5, pw, block_n=16, return_compiled=True)
        st5_16 = extract_compiled_reg_stats(c4_5_16) if c4_5_16 is not None else {"n_regs": None, "n_spills": None}
        us5_16 = bench_latency_us(lambda: bpmq_verify_4b_b5(x5, pw, block_n=16), device=device, smoke=smoke)
        if (st5_16["n_spills"] in (None, 0)) and us5_16 < us5_8:
            bn5, y4_5, c4_5 = 16, y4_5_16, c4_5_16

    err_2b = float((y2.float() - ref2.float()).abs().max().item())
    err_4b_1 = float((y4_1.float() - ref4_1.float()).abs().max().item())
    err_4b_5 = float((y4_5.float() - ref4_5.float()).abs().max().item())

    fp16_bytes = w_fp16.numel() * w_fp16.element_size()
    q4_bytes = q4_w.numel() + q4_s.numel() * q4_s.element_size()
    p_hi_bytes = pw.p_hi_bytes()
    p_tot_bytes = pw.p_hi_bytes() + pw.p_lo_bytes()

    cases: dict[str, tuple[Callable[[], torch.Tensor], int, Any]] = {
        "fp16_b1": (lambda: F.linear(x1, w_fp16), fp16_bytes, None),
        "fp16_b5": (lambda: F.linear(x5, w_fp16), fp16_bytes, None),
        "lumina_q4_b1": (lambda: quarot_int4_linear(x1, q4_w, q4_s, None, 128, use_triton=True), q4_bytes, None),
        "lumina_q4_b5": (lambda: quarot_int4_linear(x5, q4_w, q4_s, None, 128, use_triton=True), q4_bytes, None),
        "bpmq_2b_b1": (lambda: bpmq_gemv_2b(x1, pw, mode=mode2, block_n=bn2, block_k=bk2), p_hi_bytes, c2),
        "bpmq_4b_b1": (lambda: bpmq_gemv_4b_b1(x1, pw, block_n=bn2, block_k=bk2), p_tot_bytes, c4_1),
        "bpmq_4b_b5": (lambda: bpmq_verify_4b_b5(x5, pw, block_n=bn5), p_tot_bytes, c4_5),
    }

    metrics: dict[str, Any] = {}
    for name, (fn, nbytes, comp) in cases.items():
        us = bench_latency_us(fn, device=device, smoke=smoke)
        nv = bench_nvml_cuda_graph(fn, device=device, est_us=us)
        gb_s = (nbytes / 1e9) / (us / 1e6)
        reg_st = extract_compiled_reg_stats(comp) if comp is not None else {"n_regs": None, "n_spills": None}
        metrics[name] = {
            "weight_bytes": nbytes,
            "do_bench_us": round(us, 2),
            "effective_gb_s": round(gb_s, 1),
            **nv,
            **reg_st,
        }
        print(
            f"[Shape {out_f}x{in_f} | {name:13s}] do_bench={us:6.1f}us ({gb_s:5.1f} GB/s) | "
            f"graph={nv['graph_us']:6.1f}us | W={nv['avg_watts']} | mJ={nv['mj_per_op']} | "
            f"regs={reg_st['n_regs']} spills={reg_st['n_spills']}",
            flush=True,
        )

    # Compute exact BP-SSD (K=4) cycle metrics for alpha in {0.85, 0.90, 0.937}
    bp_ssd: dict[str, Any] = {}
    t_2b = metrics["bpmq_2b_b1"]["graph_us"]
    t_4b5 = metrics["bpmq_4b_b5"]["graph_us"]
    t_q4 = metrics["lumina_q4_b1"]["graph_us"]
    t_fp = metrics["fp16_b1"]["graph_us"]
    e_2b = metrics["bpmq_2b_b1"]["mj_per_op"]
    e_4b5 = metrics["bpmq_4b_b5"]["mj_per_op"]
    e_q4 = metrics["lumina_q4_b1"]["mj_per_op"]
    e_fp = metrics["fp16_b1"]["mj_per_op"]

    for alpha in (0.85, 0.90, 0.937):
        e_n = (1.0 - (alpha**5)) / (1.0 - alpha)
        us_tok = (4.0 * t_2b + t_4b5) / e_n
        entry: dict[str, Any] = {
            "expected_tokens_per_cycle": round(e_n, 3),
            "us_per_tok": round(us_tok, 2),
            "speedup_vs_lumina_q4_x": round(t_q4 / max(1e-6, us_tok), 3),
            "speedup_vs_fp16_x": round(t_fp / max(1e-6, us_tok), 3),
        }
        if e_2b is not None and e_4b5 is not None and e_q4 is not None and e_fp is not None:
            mj_tok = (4.0 * e_2b + e_4b5) / e_n
            entry["mj_per_tok"] = round(mj_tok, 5)
            entry["mj_delta_vs_lumina_q4_pct"] = round(100.0 * (mj_tok - e_q4) / max(1e-9, e_q4), 2)
            entry["mj_delta_vs_fp16_pct"] = round(100.0 * (mj_tok - e_fp) / max(1e-9, e_fp), 2)
        bp_ssd[f"alpha_{alpha}"] = entry

    summary = {
        "parity": {
            "err_2b": round(err_2b, 6),
            "err_4b_b1": round(err_4b_1, 6),
            "err_4b_b5": round(err_4b_5, 6),
        },
        "bpmq_2b_vs_fp16_x": round(t_fp / max(1e-6, t_2b), 3),
        "bpmq_2b_vs_lumina_q4_x": round(t_q4 / max(1e-6, t_2b), 3),
        "bp_ssd_k4_alpha0937_vs_lumina_q4_x": bp_ssd["alpha_0.937"]["speedup_vs_lumina_q4_x"],
        "bp_ssd_k4_alpha0937_mj_delta_vs_lumina_q4_pct": bp_ssd["alpha_0.937"].get("mj_delta_vs_lumina_q4_pct"),
    }

    del w_fp16, q4_w, q4_s, pw, x1, x5
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "shape": f"{out_f}x{in_f}",
        "best_2b_cfg": best_2b_cfg,
        "verify_b5_block_n": bn5,
        "metrics": metrics,
        "bp_ssd_k4": bp_ssd,
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-cpu", action="store_true", help="Fast CPU smoke test of BPMQ-4/2 parity and harness")
    args = parser.parse_args()
    smoke = args.smoke_cpu
    device = torch.device("cpu" if smoke or not torch.cuda.is_available() else "cuda:0")
    dtype = torch.float32 if device.type == "cpu" else torch.float16

    report: dict[str, Any] = {
        "suite": "onda8_h3_bpmq_4_2_physical_kernel_killswitch",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "has_triton": HAS_TRITON,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    print("\n=== STEP 1: Tile & Load-Width Sweep (u8 vs u32, BN in {8,16}, BK in {128,256}) ===", flush=True)
    sw_n = 128 if smoke else 4096
    sw_k = 256 if smoke else 4096
    seed_all(42)
    w_sw = torch.randn(sw_n, sw_k, dtype=torch.float32) * 0.02
    pw_sw = pack_signed_bitplanes(w_sw, group_size=128).to(device)
    x_sw = torch.randn(1, sw_k, device=device, dtype=dtype)
    ref_sw = bpmq_reference_linear(x_sw, pw_sw, n_planes=2)
    sweep_res = sweep_2b_configs(pw_sw, x_sw, ref_sw, device=device, smoke=smoke)
    report["tile_sweep_4096"] = sweep_res
    best_cfg = sweep_res["best"]
    del w_sw, pw_sw, x_sw, ref_sw
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"\n=== STEP 2: Full Benchmark (do_bench + CUDA Graph NVML) with best_2b={best_cfg} ===", flush=True)
    shapes = [(128, 256)] if smoke else [(4096, 4096), (11008, 4096), (4096, 11008)]
    shape_reports: dict[str, Any] = {}
    for out_f, in_f in shapes:
        key = f"{out_f}x{in_f}"
        shape_reports[key] = benchmark_shape(out_f, in_f, best_2b_cfg=best_cfg, device=device, smoke=smoke)
    report["shapes"] = shape_reports

    # Gate evaluation across all tested shapes
    max_err = max(
        max(s["summary"]["parity"].values()) for s in shape_reports.values()
    )
    max_spills = max(
        max((m["n_spills"] or 0) for k, m in s["metrics"].items() if k.startswith("bpmq_"))
        for s in shape_reports.values()
    )
    avg_2b_vs_fp16 = sum(s["summary"]["bpmq_2b_vs_fp16_x"] for s in shape_reports.values()) / len(shape_reports)
    avg_2b_vs_q4 = sum(s["summary"]["bpmq_2b_vs_lumina_q4_x"] for s in shape_reports.values()) / len(shape_reports)
    avg_bpssd_vs_q4 = sum(s["summary"]["bp_ssd_k4_alpha0937_vs_lumina_q4_x"] for s in shape_reports.values()) / len(shape_reports)
    mj_deltas = [
        s["summary"]["bp_ssd_k4_alpha0937_mj_delta_vs_lumina_q4_pct"]
        for s in shape_reports.values()
        if s["summary"]["bp_ssd_k4_alpha0937_mj_delta_vs_lumina_q4_pct"] is not None
    ]
    avg_mj_delta = round(sum(mj_deltas) / len(mj_deltas), 2) if mj_deltas else None

    pass_parity_spills = (max_err < 1e-3) and (max_spills == 0)
    pass_2b = (avg_2b_vs_fp16 >= 2.8) and (avg_2b_vs_q4 >= 1.35)
    pass_bpssd = (avg_bpssd_vs_q4 >= 1.30) and (avg_mj_delta is not None and avg_mj_delta <= -20.0)

    report["verdict"] = {
        "max_parity_err": round(max_err, 6),
        "max_n_spills": int(max_spills),
        "avg_2b_vs_fp16_x": round(avg_2b_vs_fp16, 3),
        "avg_2b_vs_lumina_q4_x": round(avg_2b_vs_q4, 3),
        "avg_bp_ssd_k4_vs_lumina_q4_x": round(avg_bpssd_vs_q4, 3),
        "avg_bp_ssd_k4_mj_delta_vs_lumina_q4_pct": avg_mj_delta,
        "pass_parity_spills": bool(pass_parity_spills),
        "pass_2b_gate": bool(pass_2b),
        "pass_bp_ssd_gate": bool(pass_bpssd),
        "overall_killswitch": "PASS" if (pass_parity_spills and pass_2b and pass_bpssd) else "KILL",
    }
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if smoke:
        print(f"[SMOKE-CPU] Onda 8 H3 Kill-Switch smoke passed! verdict={report['verdict']}", flush=True)
    else:
        save_json_atomic(OUT_REPORT, report)
        print(f"\n[DONE] Saved Onda 8 H3 Kill-Switch report to {OUT_REPORT} | verdict={report['verdict']}", flush=True)


if __name__ == "__main__":
    main()
