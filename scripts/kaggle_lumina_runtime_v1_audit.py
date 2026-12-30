"""Kaggle 2x Tesla T4 A/B Audit — Runtime Lumina v1 + NSVIF vs Lumina-2-9B v2.0 Pure.

Measures combined non-double-counted gain (Official Accuracy + Real NVML Joules/Solved) on
130 deterministic items (seed=42) across our 4 highest-leverage gaps:
  1. MATH-500           (40 items, Levels 3-5) — Symbolic Offload (# Formulação:) + Kolmogorov + Amnesic
  2. LiveCodeBench-v6   (30 Python stdin)      — Jevons AST + Prompt-only I/O (0-example fallback) + Amnesic
  3. ExtractBench-short (20 PDF docs, ~900 f.) — GBNF json_schema + conservative >80% null guard + Amnesic
  4. IFBench            (40 items, official)   — NSVIF CSP Compiler (JevonsTCAM uint64) + Amnesic

Arm A (baseline_pure):    Lumina-2-9B-v2.0-Q8_0, MTP OFF (K=0), cache_prompt=False, Wave A/B/D prompts.
Arm B (runtime_lumina_v1): Lumina-2-9B-v2.0-Q8_0, MTP K=2, cache_prompt=True, LuminaRuntimeV1 + NSVIF.

Zero oracle leakage: NSVIFCompiler reads ONLY prompt strings; LiveCodeBench runtime reads ONLY question_content.
Zero double-counting: MultiGPUNVMLSampler runs continuously across all attempts, prefills, MTP, and failed retries.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import lumina2_gguf_harness as gh  # noqa: E402
import lumina2_pro_eval_wave_a as wa  # noqa: E402
import lumina2_pro_eval_wave_b as wb  # noqa: E402
import lumina2_pro_eval_wave_c as wc  # noqa: E402
import lumina2_pro_eval_wave_d as wd  # noqa: E402
from llm2.research.lumina_runtime import LuminaRuntimeV1, NSVIFCompiler  # noqa: E402

WORK_ROOT = Path("/tmp/lumina_runtime_v1_audit")
OUT_REPORT = Path("/kaggle/working/lumina_runtime_v1_audit_report.json")
GGUF_REPO = os.environ.get("LUMINA_GGUF_REPO", "Lennister/Lumina-2-9B-v2.0-GGUF")
GGUF_FILE = os.environ.get("LUMINA_GGUF_FILE", "Lumina-2-9B-v2.0-Q8_0.gguf")
MMPROJ_FILE = os.environ.get("LUMINA_MMPROJ_FILE", "mmproj-Lumina-2-9B-v2.0-F16.gguf")

REF_STEP2_SCORES = {
    "MATH-500": {"Lumina-2-9B-v2.0-full": 67.60, "Qwen3.5-9B": None, "Qwen3.8-27B": None},
    "LiveCodeBench-v6": {"Lumina-2-9B-v2.0-full": 32.00, "Qwen3.5-9B": 65.6, "Qwen3.8-27B": 90.3},
    "ExtractBench-short": {"Lumina-2-9B-v2.0-full": 12.44, "Qwen3.5-9B": None, "Qwen3.8-27B": None},
    "IFBench": {"Lumina-2-9B-v2.0-full": 38.00, "Qwen3.5-9B": 64.5, "Qwen3.8-27B": 79.5},
}


# ---------------------------------------------------------------------------
# llama-server Client & Lifecycle (supports cache_prompt, MTP K=2, timings)
# ---------------------------------------------------------------------------


class LlamaServerClient:
    """Thin HTTP client tracking real llama-server timings (prompt_n, cache_n, predicted_n)."""

    def __init__(self, port: int = 8080) -> None:
        self.url = f"http://127.0.0.1:{port}/v1/chat/completions"
        self.total_prompt_tokens = 0
        self.total_cached_tokens = 0
        self.total_predicted_tokens = 0
        self.total_requests = 0

    def reset_stats(self) -> None:
        self.total_prompt_tokens = 0
        self.total_cached_tokens = 0
        self.total_predicted_tokens = 0
        self.total_requests = 0

    def snapshot_stats(self) -> dict[str, Any]:
        tot_p = self.total_prompt_tokens + self.total_cached_tokens
        return {
            "requests": self.total_requests,
            "prompt_tokens_evaluated": self.total_prompt_tokens,
            "prompt_tokens_cached_kv": self.total_cached_tokens,
            "kv_cache_hit_pct": round(100.0 * self.total_cached_tokens / max(1, tot_p), 2) if tot_p > 0 else 0.0,
            "predicted_tokens": self.total_predicted_tokens,
        }

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        images: list[Any] | None = None,
        max_tokens: int = 1536,
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
        enable_thinking: bool | None = None,
        cache_prompt: bool = False,
    ) -> str:
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        if images:
            content: list[dict[str, Any]] = []
            for im in images:
                if im is not None:
                    content.append({"type": "image_url", "image_url": {"url": wc.pil_to_data_url(im)}})
            content.append({"type": "text", "text": prompt})
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": "user", "content": prompt})

        body: dict[str, Any] = {
            "model": "lumina-2-9b",
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": 0.95,
            "cache_prompt": bool(cache_prompt),
        }
        if response_format is not None:
            body["response_format"] = response_format
        if enable_thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}

        req = urllib.request.Request(self.url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=480) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 400 and "response_format" in body:
                fb = dict(body)
                fb["response_format"] = {"type": "json_object"}
                req2 = urllib.request.Request(self.url, data=json.dumps(fb).encode("utf-8"), headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req2, timeout=480) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            else:
                raise

        self.total_requests += 1
        timings = data.get("timings") or {}
        self.total_prompt_tokens += int(timings.get("prompt_n", 0) or 0)
        self.total_cached_tokens += int(timings.get("cache_n", 0) or 0)
        self.total_predicted_tokens += int(timings.get("predicted_n", 0) or 0)

        msg = data["choices"][0]["message"]
        content_txt = msg.get("content") or ""
        reasoning_txt = msg.get("reasoning_content") or ""
        return content_txt if content_txt.strip() else reasoning_txt


def launch_server(
    server_bin: Path,
    gguf_path: str,
    log_path: Path,
    *,
    use_mtp_k2: bool,
    mmproj_path: str | None = None,
    port: int = 8080,
) -> tuple[subprocess.Popen[Any], Any, bool]:
    """Start llama-server (-ngl 999 -fa on -c 8192 -np 1). Falls back cleanly if mmproj+MTP fails."""
    def _spawn(with_mtp: bool) -> tuple[subprocess.Popen[Any], Any]:
        cmd = [
            str(server_bin),
            "-m", gguf_path,
            "-ngl", "999",
            "-fa", "on",
            "-c", "8192",
            "-np", "1",
            "--port", str(port),
            "--host", "127.0.0.1",
        ]
        if mmproj_path:
            cmd.extend(["--mmproj", mmproj_path])
        if with_mtp:
            probe = gh.detect_mtp_flags(str(server_bin))
            if probe["supported"]:
                cmd.extend([f.format(draft_n_max=2) for f in probe["flags_on"]])
            else:
                cmd.extend(["--spec-draft-n-max", "2"])
        print(f"=== Starting llama-server (mtp_k2={with_mtp}, vision={mmproj_path is not None}): {' '.join(cmd)} ===", flush=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        lf = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        deadline = time.time() + 240.0
        while time.time() < deadline:
            if proc.poll() is not None:
                lf.close()
                raise RuntimeError(f"llama-server exited ({proc.returncode}): {log_path.read_text()[-600:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        return proc, lf
            except Exception:
                time.sleep(1.5)
        proc.terminate()
        lf.close()
        raise TimeoutError("llama-server health timeout")

    if use_mtp_k2 and mmproj_path is not None:
        try:
            p, lf = _spawn(True)
            return p, lf, True
        except Exception as exc:
            print(f"[Warn] mmproj + MTP K=2 failed ({exc}); falling back to vision server without MTP.", flush=True)
            p, lf = _spawn(False)
            return p, lf, False
    p, lf = _spawn(use_mtp_k2)
    return p, lf, use_mtp_k2


def stop_server(proc: subprocess.Popen[Any], log_f: Any) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=15)
    except Exception:
        proc.kill()
    finally:
        try:
            log_f.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Unified Benchmark Runners (Arm A = Pure Baseline, Arm B = Runtime Lumina v1)
# ---------------------------------------------------------------------------


def _run_block_with_nvml(
    label: str,
    fn: Callable[[], dict[str, Any]],
    *,
    smoke: bool,
    client: LlamaServerClient | None = None,
) -> dict[str, Any]:
    """Run a full benchmark slice under one continuous NVML energy meter (ZERO double counting)."""
    if client is not None:
        client.reset_stats()
    nvml = None if smoke else gh.MultiGPUNVMLSampler(interval_s=0.15)
    if nvml is not None:
        nvml.start()
    t0 = time.perf_counter()
    res = fn()
    dt = time.perf_counter() - t0
    avg_w = None
    peak_vram_gib = None
    if nvml is not None:
        nvml_out = nvml.stop()
        if isinstance(nvml_out, dict):
            avg_w = nvml_out.get("avg_watts")
            peak_vram_gib = nvml_out.get("peak_vram_gib")
        elif isinstance(nvml_out, (tuple, list)) and len(nvml_out) >= 2:
            avg_w, peak_vram_gib = nvml_out[0], nvml_out[1]
    total_j = round(float(avg_w) * dt, 2) if avg_w is not None else None
    solved = int(res.get("solved_units", res.get("k", 0)))
    j_per_solved = round(total_j / solved, 2) if (total_j is not None and solved > 0) else None

    res.update(
        {
            "wall_sec": round(dt, 2),
            "avg_watts": avg_w,
            "peak_vram_gib": peak_vram_gib,
            "total_joules": total_j,
            "j_per_solved": j_per_solved,
            "server_timings": client.snapshot_stats() if client is not None else None,
        }
    )
    print(
        f"[{label:34s}] score={res['score']:6.2f}% ({res['k']}/{res['n']}) | "
        f"wall={dt:6.1f}s | J={total_j} | J/solved={j_per_solved}",
        flush=True,
    )
    return res


def _save_jsonl_line(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def eval_math500_slice(
    rows: list[dict[str, Any]],
    *,
    arm: str,
    gen_fn: Callable[..., str],
    ckpt_path: Path,
) -> dict[str, Any]:
    rt = LuminaRuntimeV1(gen_fn) if arm == "runtime_lumina_v1" else None
    k = 0
    attempts_sum = 0
    amnesic_rec = 0
    cpu_ms_sum = 0.0
    m_hits = m_miss = 0

    for idx, row in enumerate(rows):
        if rt is None:
            p = f"Solve the following math problem step by step and put your final answer inside \\boxed{{}}.\n\n{row['problem']}"
            pred = gen_fn(p, max_tokens=2048, enable_thinking=True, cache_prompt=False)
            att = 1
            ok = wb.grade_math(pred, str(row["answer"]))
        else:
            out = rt.solve_math(str(row["problem"]), max_tokens=1024)
            pred = out.final_text
            att = out.attempts
            attempts_sum += att
            amnesic_rec += int(out.amnesic_recovered)
            cpu_ms_sum += out.cpu_verify_ms
            m_hits += out.merkle_hits
            m_miss += out.merkle_misses
            ok = wb.grade_math(pred, str(row["answer"]))
        k += int(ok)
        _save_jsonl_line(ckpt_path, {"idx": idx, "ok": ok, "attempts": att})

    n = len(rows)
    acc, lo, hi = wa.wilson_ci(k, n)
    return {
        "k": k,
        "n": n,
        "solved_units": k,
        "score": acc,
        "ci95": [lo, hi],
        "avg_attempts": round((attempts_sum / n) if rt else 1.0, 3),
        "amnesic_recoveries": amnesic_rec,
        "cpu_verify_ms": round(cpu_ms_sum, 2),
        "merkle_dag_hit_pct": round(100.0 * m_hits / max(1, m_hits + m_miss), 2) if rt else 0.0,
    }


def eval_lcb_slice(
    rows: list[dict[str, Any]],
    *,
    arm: str,
    gen_fn: Callable[..., str],
    ckpt_path: Path,
) -> dict[str, Any]:
    rt = LuminaRuntimeV1(gen_fn) if arm == "runtime_lumina_v1" else None
    k = 0
    attempts_sum = 0
    amnesic_rec = 0
    cpu_ms_sum = 0.0
    m_hits = m_miss = 0
    zero_ex_fallback = 0

    for idx, row in enumerate(rows):
        title = str(row.get("question_title", ""))
        q_content = str(row.get("question_content", ""))
        if rt is None:
            p = (
                f"Write a complete, standalone Python 3 solution reading from stdin and printing to stdout.\n"
                f"Title: {title}\n\n{q_content}\n\n"
                f"Return only the solution inside a ```python``` code block."
            )
            code = wb.extract_python_code(gen_fn(p, max_tokens=2048, enable_thinking=True, cache_prompt=False))
            att = 1
        else:
            out = rt.solve_code(title, q_content, max_tokens=1536)
            code = out.final_text
            att = out.attempts
            attempts_sum += att
            amnesic_rec += int(out.amnesic_recovered)
            cpu_ms_sum += out.cpu_verify_ms
            m_hits += out.merkle_hits
            m_miss += out.merkle_misses
            if out.meta.get("n_prompt_examples", 0) == 0:
                zero_ex_fallback += 1
        ok = wb.run_lcb_python_tests(code, str(row["public_test_cases"]))
        k += int(ok)
        _save_jsonl_line(ckpt_path, {"idx": idx, "ok": ok, "attempts": att})

    n = len(rows)
    acc, lo, hi = wa.wilson_ci(k, n)
    return {
        "k": k,
        "n": n,
        "solved_units": k,
        "score": acc,
        "ci95": [lo, hi],
        "avg_attempts": round((attempts_sum / n) if rt else 1.0, 3),
        "amnesic_recoveries": amnesic_rec,
        "zero_example_fallbacks": zero_ex_fallback,
        "cpu_verify_ms": round(cpu_ms_sum, 2),
        "merkle_dag_hit_pct": round(100.0 * m_hits / max(1, m_hits + m_miss), 2) if rt else 0.0,
    }


def eval_extractbench_slice(
    rows: list[dict[str, Any]],
    *,
    arm: str,
    gen_fn: Callable[..., str],
    ckpt_path: Path,
    load_images_fn: Callable[[dict[str, Any]], list[Any]],
) -> dict[str, Any]:
    rt = LuminaRuntimeV1(gen_fn) if arm == "runtime_lumina_v1" else None
    tot_hits = 0
    tot_fields = 0
    attempts_sum = 0
    amnesic_rec = 0
    cpu_ms_sum = 0.0
    m_hits = m_miss = 0

    for idx, row in enumerate(rows):
        imgs = load_images_fn(row)
        resp_fmt = wd.build_extractbench_response_format(row["data_schema"])
        schema_str = str(row["data_schema"])
        if rt is None:
            p = (
                "Extract the requested fields from the document image(s) and return ONLY a valid JSON object matching this schema:\n"
                f"{schema_str[:3000]}"
            )
            pred = gen_fn(p, images=imgs, max_tokens=1536, response_format=resp_fmt, enable_thinking=False, cache_prompt=False)
            att = 1
        else:
            out = rt.solve_extract(schema_str, images=imgs, response_format=resp_fmt, max_tokens=1536)
            pred = out.final_text
            att = out.attempts
            attempts_sum += att
            amnesic_rec += int(out.amnesic_recovered)
            cpu_ms_sum += out.cpu_verify_ms
            m_hits += out.merkle_hits
            m_miss += out.merkle_misses
        h, nf = wd.grade_extractbench_json(pred, str(row["expected_output"]))
        tot_hits += h
        tot_fields += nf
        _save_jsonl_line(ckpt_path, {"idx": idx, "hits": h, "fields": nf, "attempts": att})
        del imgs
        gc.collect()

    acc, lo, hi = wa.wilson_ci(tot_hits, tot_fields)
    n_docs = max(1, len(rows))
    return {
        "k": tot_hits,
        "n": tot_fields,
        "solved_units": tot_hits,
        "n_docs": len(rows),
        "score": acc,
        "ci95": [lo, hi],
        "avg_attempts": round((attempts_sum / n_docs) if rt else 1.0, 3),
        "amnesic_recoveries": amnesic_rec,
        "cpu_verify_ms": round(cpu_ms_sum, 2),
        "merkle_dag_hit_pct": round(100.0 * m_hits / max(1, m_hits + m_miss), 2) if rt else 0.0,
    }


def eval_ifbench_slice(
    rows: list[dict[str, Any]],
    *,
    arm: str,
    gen_fn: Callable[..., str],
    grade_if_fn: Callable[[dict[str, Any], str], tuple[bool, bool]],
    ckpt_path: Path,
) -> dict[str, Any]:
    rt = LuminaRuntimeV1(gen_fn) if arm == "runtime_lumina_v1" else None
    strict_pass = 0
    loose_pass = 0
    attempts_sum = 0
    amnesic_rec = 0
    clauses_triggered = 0
    cpu_ms_sum = 0.0
    m_hits = m_miss = 0

    for idx, row in enumerate(rows):
        prompt = str(row["prompt"])
        if rt is None:
            raw = gen_fn(prompt, max_tokens=2048, enable_thinking=True, cache_prompt=False)
            resp = wa.strip_thinking(raw)
            att = 1
        else:
            out = rt.solve_ifbench(prompt, max_tokens=1536)
            resp = out.final_text
            att = out.attempts
            attempts_sum += att
            amnesic_rec += int(out.amnesic_recovered)
            cpu_ms_sum += out.cpu_verify_ms
            m_hits += out.merkle_hits
            m_miss += out.merkle_misses
            if out.meta.get("n_clauses", 0) > 0:
                clauses_triggered += 1
        s_ok, l_ok = grade_if_fn(row, resp)
        strict_pass += int(s_ok)
        loose_pass += int(l_ok)
        _save_jsonl_line(ckpt_path, {"idx": idx, "strict": s_ok, "loose": l_ok, "attempts": att})

    n = len(rows)
    acc, lo, hi = wa.wilson_ci(strict_pass, n)
    loose_pct, _, _ = wa.wilson_ci(loose_pass, n)
    return {
        "k": strict_pass,
        "n": n,
        "solved_units": strict_pass,
        "score": acc,
        "loose_score": loose_pct,
        "ci95": [lo, hi],
        "avg_attempts": round((attempts_sum / n) if rt else 1.0, 3),
        "amnesic_recoveries": amnesic_rec,
        "items_with_csp_clauses": clauses_triggered,
        "cpu_verify_ms": round(cpu_ms_sum, 2),
        "merkle_dag_hit_pct": round(100.0 * m_hits / max(1, m_hits + m_miss), 2) if rt else 0.0,
    }


def compute_summary_and_verdict(report: dict[str, Any]) -> dict[str, Any]:
    arm_a = report["arms"]["baseline_pure"]
    arm_b = report["arms"]["runtime_lumina_v1"]
    benches = ["MATH-500", "LiveCodeBench-v6", "ExtractBench-short", "IFBench"]
    deltas: dict[str, Any] = {}
    pp_list: list[float] = []
    j_ratios: list[float] = []
    no_regression = True

    for b in benches:
        a = arm_a[b]
        r = arm_b[b]
        d_pp = round(r["score"] - a["score"], 2)
        pp_list.append(d_pp)
        if d_pp < -1.0:
            no_regression = False
        j_red_pct = None
        if a.get("j_per_solved") and r.get("j_per_solved"):
            j_red_pct = round(100.0 * (a["j_per_solved"] - r["j_per_solved"]) / a["j_per_solved"], 2)
            j_ratios.append(j_red_pct)
        deltas[b] = {
            "baseline_score": a["score"],
            "runtime_score": r["score"],
            "delta_pp": d_pp,
            "baseline_j_per_solved": a.get("j_per_solved"),
            "runtime_j_per_solved": r.get("j_per_solved"),
            "j_per_solved_reduction_pct": j_red_pct,
            "runtime_avg_attempts": r.get("avg_attempts"),
            "runtime_amnesic_recoveries": r.get("amnesic_recoveries"),
        }

    mean_delta_pp = round(sum(pp_list) / max(1, len(pp_list)), 2)
    mean_j_red = round(sum(j_ratios) / len(j_ratios), 2) if j_ratios else None
    gate_pass = bool(no_regression and mean_delta_pp >= 12.0 and (mean_j_red is None or mean_j_red >= 25.0))
    return {
        "per_benchmark": deltas,
        "mean_delta_pp": mean_delta_pp,
        "mean_j_per_solved_reduction_pct": mean_j_red,
        "no_regression_gt_1pp": no_regression,
        "go_no_go_verdict": "PASS" if gate_pass else "PARTIAL_OR_ADJUST",
    }


# ---------------------------------------------------------------------------
# Fast Deterministic CPU Smoke Mode (all 4 domains, zero network/GPU required)
# ---------------------------------------------------------------------------


def run_smoke_cpu() -> None:
    print("=== [SMOKE-CPU] Testing Runtime Lumina v1 + NSVIF across all 4 domains ===", flush=True)
    math_rows = [
        {"problem": "Compute 12 * 13.", "answer": "156"},
        {"problem": "Compute the sum of integers from 1 to 20.", "answer": "210"},
    ]
    lcb_rows = [
        {
            "question_title": "Add Two",
            "question_content": "Read two ints and print their sum.\n\nSample Input 1\n```\n3 5\n```\nSample Output 1\n```\n8\n```",
            "public_test_cases": json.dumps([{"input": "3 5\n", "output": "8\n", "type": "stdin"}]),
        },
        {
            "question_title": "Double It (No Prompt Example)",
            "question_content": "Read an integer n from stdin and print 2*n.",
            "public_test_cases": json.dumps([{"input": "7\n", "output": "14\n", "type": "stdin"}]),
        },
    ]
    ext_rows = [
        {
            "id": "doc_1",
            "data_schema": json.dumps({"type": "object", "properties": {"vendor": {"type": "string"}, "total": {"type": "string"}}}),
            "expected_output": json.dumps({"vendor": "Acme", "total": "42.00"}),
        }
    ]
    if_rows = [
        {"prompt": 'Respond in all capital letters and do not use any commas. Include the word "lumina" at least 1 times.'},
        {"prompt": "Explain gravity briefly in a friendly way."},
    ]

    nsvif_grader = NSVIFCompiler()

    def _smoke_grade_if(row: dict[str, Any], resp: str) -> tuple[bool, bool]:
        ok = nsvif_grader.verify(row["prompt"], resp).passed and len(resp.strip()) > 0
        return ok, ok

    def _mock_server_factory(is_runtime: bool) -> Callable[..., str]:
        counters = {"math": 0, "code": 0, "ext": 0, "if": 0}

        def _gen(prompt: str, *, system: str | None = None, **kwargs: Any) -> str:
            pl = prompt.lower()
            if "12 * 13" in pl or "1 to 20" in pl:
                if not is_runtime:
                    return "\\boxed{155}" if "12 * 13" in pl else "\\boxed{210}"
                counters["math"] += 1
                if counters["math"] == 1:
                    return "```python\ndef solve():\n    return 1 / 0\n```"
                val = "12 * 13" if "12 * 13" in pl else "sum(range(1, 21))"
                return f"```python\n# Formulação: cálculo direto\ndef solve():\n    return {val}\n```"
            if "add two" in pl or "double it" in pl:
                if "add two" in pl:
                    if not is_runtime:
                        return "```python\na, b = map(int, input().split())\nprint(a - b)\n```"
                    counters["code"] += 1
                    if counters["code"] == 1:
                        return "```python\na, b = map(int, input().split())\nprint(a - b)\n```"
                    return "```python\na, b = map(int, input().split())\nprint(a + b)\n```"
                return "```python\nprint(2 * int(input()))\n```"
            if "extract the requested fields" in pl:
                if not is_runtime:
                    return json.dumps({"vendor": None, "total": None})
                counters["ext"] += 1
                if counters["ext"] == 1:
                    return json.dumps({"vendor": None, "total": None})
                return json.dumps({"vendor": "Acme", "total": "42.00"})
            if "all capital letters" in pl:
                if not is_runtime:
                    return "Hello, lumina world."
                counters["if"] += 1
                if counters["if"] == 1:
                    return "Hello, lumina world."
                return "LUMINA RUNTIME VERIFIED CLEANLY"
            return "Gravity pulls masses toward each other gently."

        return _gen

    with tempfile.TemporaryDirectory(prefix="lumina_rt_smoke_") as td:
        tdir = Path(td)
        report: dict[str, Any] = {"suite": "lumina_runtime_v1_audit_smoke", "arms": {}}
        for arm_name, is_rt in (("baseline_pure", False), ("runtime_lumina_v1", True)):
            gfn = _mock_server_factory(is_rt)
            arm_res: dict[str, Any] = {}
            arm_res["MATH-500"] = _run_block_with_nvml(
                f"{arm_name}:MATH-500", lambda: eval_math500_slice(math_rows, arm=arm_name, gen_fn=gfn, ckpt_path=tdir / f"{arm_name}_math.jsonl"), smoke=True
            )
            arm_res["LiveCodeBench-v6"] = _run_block_with_nvml(
                f"{arm_name}:LCB-v6", lambda: eval_lcb_slice(lcb_rows, arm=arm_name, gen_fn=gfn, ckpt_path=tdir / f"{arm_name}_lcb.jsonl"), smoke=True
            )
            arm_res["ExtractBench-short"] = _run_block_with_nvml(
                f"{arm_name}:Extract", lambda: eval_extractbench_slice(ext_rows, arm=arm_name, gen_fn=gfn, ckpt_path=tdir / f"{arm_name}_ext.jsonl", load_images_fn=lambda r: []), smoke=True
            )
            arm_res["IFBench"] = _run_block_with_nvml(
                f"{arm_name}:IFBench", lambda: eval_ifbench_slice(if_rows, arm=arm_name, gen_fn=gfn, grade_if_fn=_smoke_grade_if, ckpt_path=tdir / f"{arm_name}_if.jsonl"), smoke=True
            )
            report["arms"][arm_name] = arm_res

        summary = compute_summary_and_verdict(report)
        assert summary["go_no_go_verdict"] == "PASS", f"Smoke verdict unexpected: {summary}"
        assert report["arms"]["runtime_lumina_v1"]["MATH-500"]["amnesic_recoveries"] == 1
        assert report["arms"]["runtime_lumina_v1"]["LiveCodeBench-v6"]["amnesic_recoveries"] == 1
        assert report["arms"]["runtime_lumina_v1"]["LiveCodeBench-v6"]["zero_example_fallbacks"] == 1
        assert report["arms"]["runtime_lumina_v1"]["ExtractBench-short"]["amnesic_recoveries"] == 1
        assert report["arms"]["runtime_lumina_v1"]["IFBench"]["amnesic_recoveries"] == 1
        print(f"[SMOKE-CPU] All 4 domains passed! mean_delta_pp=+{summary['mean_delta_pp']} pp", flush=True)


# ---------------------------------------------------------------------------
# Live Kaggle 2x T4 Audit Runner
# ---------------------------------------------------------------------------


def run_live_kaggle(
    *,
    n_math: int = 40,
    n_lcb: int = 30,
    n_ext: int = 20,
    n_if: int = 40,
) -> None:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "huggingface_hub>=0.30.0", "datasets>=3.0.0", "sympy", "pillow", "pypdfium2",
            "nltk", "langdetect", "immutabledict", "absl-py", "syllapy>=0.8.0", "emoji", "spacy", "pynvml",
        ],
        check=True,
    )
    import nltk

    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)

    from datasets import load_dataset  # type: ignore
    from huggingface_hub import hf_hub_download  # type: ignore

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient  # type: ignore

            token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            token = None

    # Official allenai/IFBench verifier (used ONLY for offline grading!)
    ifbench_dir = WORK_ROOT / "IFBench"
    if not ifbench_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/allenai/IFBench.git", str(ifbench_dir)], check=True)
    sys.path.insert(0, str(ifbench_dir))
    import evaluation_lib as if_eval_lib  # type: ignore

    def _grade_if_official(row: dict[str, Any], resp_text: str) -> tuple[bool, bool]:
        try:
            inp = if_eval_lib.InputExample(
                key=int(row["key"]),
                instruction_id_list=row["instruction_id_list"],
                prompt=row["prompt"],
                kwargs=row["kwargs"],
            )
            p2r = {row["prompt"]: resp_text}
            s = if_eval_lib.test_instruction_following_strict(inp, p2r)
            l = if_eval_lib.test_instruction_following_loose(inp, p2r)
            return bool(s.follow_all_instructions), bool(l.follow_all_instructions)
        except Exception:
            return False, False

    wa.WORK_ROOT = WORK_ROOT
    server_bin = wa.build_llama_server(WORK_ROOT / "llama.cpp")
    gguf_path = hf_hub_download(repo_id=GGUF_REPO, filename=GGUF_FILE, local_dir=str(WORK_ROOT / "models"), token=token)
    mmproj_path = hf_hub_download(repo_id=GGUF_REPO, filename=MMPROJ_FILE, local_dir=str(WORK_ROOT / "models"), token=token)

    # Deterministic slices (seed=42) shared identically across Arm A and Arm B
    rng = random.Random(42)

    ds_m500 = [r for r in load_dataset("HuggingFaceH4/MATH-500", split="test", token=token) if int(r.get("level", 3)) >= 3]
    rng.shuffle(ds_m500)
    math_slice = ds_m500[:n_math]

    lcb_file = hf_hub_download("livecodebench/code_generation_lite", "test6.jsonl", repo_type="dataset", token=token)
    lcb_rows = [json.loads(ln) for ln in Path(lcb_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    lcb_stdin = [r for r in lcb_rows if '"stdin"' in str(r.get("public_test_cases", ""))]
    rng.shuffle(lcb_stdin)
    lcb_slice = lcb_stdin[:n_lcb]

    ds_ext = list(load_dataset("llamaindex/ExtractBench", "extract-bench", split="short", token=token))
    rng.shuffle(ds_ext)
    ext_slice = ds_ext[:n_ext]
    ext_pdf_paths: dict[str, str] = {}
    for r in ext_slice:
        pdf_rel = str(r["pdf"])
        ext_pdf_paths[pdf_rel] = hf_hub_download(
            "llamaindex/ExtractBench", pdf_rel, repo_type="dataset", local_dir=str(WORK_ROOT / "ext_pdfs"), token=token
        )

    def _load_ext_images(row: dict[str, Any]) -> list[Any]:
        return wd.render_pdf_pages(ext_pdf_paths[str(row["pdf"])], max_pages=2, scale=1.6)

    ds_if = list(load_dataset("allenai/IFBench_test", split="train", token=token))
    rng.shuffle(ds_if)
    if_slice = ds_if[:n_if]

    report: dict[str, Any] = {
        "suite": "lumina_runtime_v1_nsvif_audit",
        "protocol": "[A/B Interno — slice reproduzível seed=42, verificadores oficiais, NVML contínuo sem dupla contagem]",
        "model": f"{GGUF_REPO}/{GGUF_FILE} + {MMPROJ_FILE}",
        "slices": {"MATH-500": len(math_slice), "LiveCodeBench-v6": len(lcb_slice), "ExtractBench-short": len(ext_slice), "IFBench": len(if_slice)},
        "ref_step2_scores": REF_STEP2_SCORES,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arms": {"baseline_pure": {}, "runtime_lumina_v1": {}},
        "server_meta": {},
    }
    gh.save_json_atomic(OUT_REPORT, report)

    client = LlamaServerClient(port=8080)

    for arm_name, use_mtp in (("baseline_pure", False), ("runtime_lumina_v1", True)):
        print(f"\n==================== ARM: {arm_name} (MTP_K2={use_mtp}) ====================", flush=True)
        # 1. Text server (MATH-500, LiveCodeBench-v6, IFBench)
        proc, lf, mtp_txt_on = launch_server(
            server_bin, gguf_path, WORK_ROOT / f"srv_{arm_name}_text.log", use_mtp_k2=use_mtp, mmproj_path=None, port=8080
        )
        report["server_meta"][f"{arm_name}_text_mtp_active"] = mtp_txt_on
        try:
            report["arms"][arm_name]["MATH-500"] = _run_block_with_nvml(
                f"{arm_name}:MATH-500",
                lambda: eval_math500_slice(math_slice, arm=arm_name, gen_fn=client.generate, ckpt_path=WORK_ROOT / f"{arm_name}_math.jsonl"),
                smoke=False,
                client=client,
            )
            gh.save_json_atomic(OUT_REPORT, report)

            report["arms"][arm_name]["LiveCodeBench-v6"] = _run_block_with_nvml(
                f"{arm_name}:LiveCodeBench-v6",
                lambda: eval_lcb_slice(lcb_slice, arm=arm_name, gen_fn=client.generate, ckpt_path=WORK_ROOT / f"{arm_name}_lcb.jsonl"),
                smoke=False,
                client=client,
            )
            gh.save_json_atomic(OUT_REPORT, report)

            report["arms"][arm_name]["IFBench"] = _run_block_with_nvml(
                f"{arm_name}:IFBench",
                lambda: eval_ifbench_slice(if_slice, arm=arm_name, gen_fn=client.generate, grade_if_fn=_grade_if_official, ckpt_path=WORK_ROOT / f"{arm_name}_if.jsonl"),
                smoke=False,
                client=client,
            )
            gh.save_json_atomic(OUT_REPORT, report)
        finally:
            stop_server(proc, lf)

        # 2. Vision server (ExtractBench-short with mmproj-F16 + GBNF)
        proc_v, lf_v, mtp_vis_on = launch_server(
            server_bin, gguf_path, WORK_ROOT / f"srv_{arm_name}_vision.log", use_mtp_k2=use_mtp, mmproj_path=mmproj_path, port=8080
        )
        report["server_meta"][f"{arm_name}_vision_mtp_active"] = mtp_vis_on
        try:
            report["arms"][arm_name]["ExtractBench-short"] = _run_block_with_nvml(
                f"{arm_name}:ExtractBench-short",
                lambda: eval_extractbench_slice(ext_slice, arm=arm_name, gen_fn=client.generate, ckpt_path=WORK_ROOT / f"{arm_name}_ext.jsonl", load_images_fn=_load_ext_images),
                smoke=False,
                client=client,
            )
            gh.save_json_atomic(OUT_REPORT, report)
        finally:
            stop_server(proc_v, lf_v)

    report["summary"] = compute_summary_and_verdict(report)
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    gh.save_json_atomic(OUT_REPORT, report)
    print(f"\n[DONE] Saved Runtime Lumina v1 audit report to {OUT_REPORT}\n{json.dumps(report['summary'], indent=2)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaggle 2x T4 A/B Audit — Runtime Lumina v1 + NSVIF")
    parser.add_argument("--smoke-cpu", action="store_true", help="Fast CPU smoke test across all 4 domains")
    parser.add_argument("--n-math", type=int, default=40)
    parser.add_argument("--n-lcb", type=int, default=30)
    parser.add_argument("--n-ext", type=int, default=20)
    parser.add_argument("--n-if", type=int, default=40)
    args = parser.parse_args()

    if args.smoke_cpu:
        run_smoke_cpu()
    else:
        run_live_kaggle(n_math=args.n_math, n_lcb=args.n_lcb, n_ext=args.n_ext, n_if=args.n_if)


if __name__ == "__main__":
    main()
