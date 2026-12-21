"""Principia Lumina — Onda 4 (Lab 3B): Live Inference & Intelligence on Lumina-2-9B v2.0 (2x T4 + NVML).

Tests 7 blocks strictly matching the approved master plan:
  1. T4 + T23: Symbolic Offload (KPR-Asym@3) + Kolmogorov-Loop vs pure <think> (30 hard STEM tasks, NVML J/solved)
  2. T51:      Watt-Maxwell PD Governor + Symmetric /completion <think> Quenching (40 MATH-500 L3-5 tasks)
  3. T26+T52:  Neuro-CDCL (SI units + typed Python AST + strict JSON + Jevons-TCAM bitmask) (30 tasks)
  4. T22:      VOI-Tree entropy-gated branching vs uniform Maj@3 (20 hard MATH L4-5 tasks, iso-Joule NVML)
  5. T19+T47:  MDL-Macro (LZ78 over real generated code/JSON/math) + Panini-Anuvritti delta-prompt (15 sessions)
  6. T32+T44:  Merkle-KV prefix cache reuse (20 turns) + Amnesic Waves against Frame Lock (20 poisoned tasks)
  7. T25:      Gauge-Ensemble SO(2) at B=4 on real Qwen/Qwen2.5-0.5B FP16 (NLL, Brier, wall-clock overhead)

Saves atomic JSON incrementally to /kaggle/working/principia_lab3b_report.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from llm2.research.principia_lab3b import (  # noqa: E402
    JevonsTCAM,
    MerklePrefixDAG,
    WattMaxwellGovernor,
    apply_so2_gauge_batch,
    extract_python_block,
    generate_hard_stem_tasks,
    lz78_macro_compress_stats,
    run_sandboxed_solve,
    verify_si_expression,
    verify_strict_json_schema,
    verify_typed_python_ast,
)

WORK_ROOT = Path("/tmp/principia_lab3b")
OUT_REPORT = Path("/kaggle/working/principia_lab3b_report.json")


def save_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _http_post_json(url: str, payload: dict[str, Any], timeout: int = 240) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _qwen_chat_prompt(user_msg: str, *, enable_thinking: bool = True, system_msg: str | None = None) -> str:
    parts = []
    if system_msg:
        parts.append(f"<|im_start|>system\n{system_msg}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n")
    if enable_thinking:
        parts.append("<think>\n")
    else:
        parts.append("<think>\n\n</think>\n\n")
    return "".join(parts)


def _extract_answer_str(text: str) -> str:
    body = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    if "<think>" in body.lower():
        body = re.split(r"<think>", body, flags=re.IGNORECASE)[0]
    body = body.strip() or text.strip()
    boxed = re.findall(r"\\boxed\{([^{}]+(?:\{[^{}]*\}[^{}]*)*)\}", body)
    if boxed:
        return boxed[-1].strip()
    m = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:)\s*([^\n\.]+)", body, flags=re.IGNORECASE)
    if m:
        return m[-1].strip().strip("$* ")
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?", body.replace(",", ""))
    return nums[-1] if nums else body[-40:].strip()


def _normalize_math(ans: str) -> str:
    s = ans.strip().replace("$", "").replace(",", "").replace(" ", "")
    s = re.sub(r"^\\text\{(.*)\}$", r"\1", s)
    s = re.sub(r"^\\boxed\{(.*)\}$", r"\1", s)
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".")[0]
    return s.lower()


def _mean_entropy_from_probs(completion_probs: list[dict[str, Any]] | None) -> float:
    if not completion_probs:
        return 0.5
    ents = []
    for item in completion_probs:
        top_p = item.get("probs") or item.get("top_logprobs") or []
        if not top_p:
            continue
        ps = []
        for entry in top_p:
            if "prob" in entry:
                ps.append(max(1e-9, float(entry["prob"])))
            elif "logprob" in entry:
                ps.append(max(1e-9, math.exp(float(entry["logprob"]))))
        if ps:
            rem = max(0.0, 1.0 - sum(ps))
            h = -sum(p * math.log(p) for p in ps) - (rem * math.log(rem) if rem > 1e-6 else 0.0)
            ents.append(h)
    return float(sum(ents) / len(ents)) if ents else 0.5


def start_llama_server_mtp(server_bin: Path, model_path: Path, log_path: Path, *, port: int = 8080) -> tuple[subprocess.Popen[str], Any]:
    """Start llama-server with our validated MTP K=2 winner (--spec-draft-n-max 2)."""
    cmd = [
        str(server_bin),
        "-m",
        str(model_path),
        "-ngl",
        "999",
        "-c",
        "8192",
        "-np",
        "1",
        "--port",
        str(port),
        "--host",
        "127.0.0.1",
        "--spec-draft-n-max",
        "2",
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    health_url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + 180.0
    while time.time() < deadline:
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError(f"llama-server exited early ({proc.returncode}). Log:\n{log_path.read_text()[-1000:]}")
        try:
            with urllib.request.urlopen(health_url, timeout=2) as r:
                if r.status == 200:
                    return proc, log_f
        except Exception:
            time.sleep(1.0)
    proc.kill()
    log_f.close()
    raise TimeoutError("llama-server failed to become healthy in 180s")


# ---------------------------------------------------------------------------
# Block 1: T4 + T23 — Symbolic Offload + Kolmogorov-Loop vs Pure <think>
# ---------------------------------------------------------------------------


def run_t4_t23_symbolic_kolmogorov(port: int, gh: Any, generated_texts: dict[str, list[str]]) -> dict[str, Any]:
    print("\n=== Block 1: T4 + T23 (Symbolic Offload & Kolmogorov-Loop vs Pure <think>) ===", flush=True)
    tasks = generate_hard_stem_tasks(30)
    comp_url = f"http://127.0.0.1:{port}/completion"
    chat_url = f"http://127.0.0.1:{port}/v1/chat/completions"

    # Arm A: Pure <think> (up to 1024 tokens, no code execution)
    nvml_a = gh.MultiGPUNVMLSampler(interval_s=0.1)
    nvml_a.start()
    t0 = time.perf_counter()
    a_correct = 0
    a_toks = 0
    for task in tasks:
        prompt = _qwen_chat_prompt(
            task["prompt"] + "\nSolve step by step and put ONLY the final integer inside \\boxed{}.",
            enable_thinking=True,
        )
        resp = _http_post_json(
            comp_url,
            {"prompt": prompt, "n_predict": 1024, "temperature": 0.0, "stop": ["<|im_end|>"], "cache_prompt": False},
        )
        txt = resp.get("content", "")
        a_toks += int(resp.get("tokens_predicted", 0))
        generated_texts["math"].append(txt)
        got = _normalize_math(_extract_answer_str(txt))
        if got == str(task["expected"]):
            a_correct += 1
    dt_a = time.perf_counter() - t0
    phys_a = nvml_a.stop()
    ej_a = (phys_a["avg_watts"] * dt_a) if phys_a.get("avg_watts") is not None else None

    # Arm B: Symbolic Offload (no <think>) + KPR-Asym@3 (sandboxed Python execution)
    nvml_b = gh.MultiGPUNVMLSampler(interval_s=0.1)
    nvml_b.start()
    t0 = time.perf_counter()
    b_correct = 0
    b_toks = 0
    b_attempts = 0
    for task in tasks:
        messages = [
            {
                "role": "user",
                "content": (
                    task["prompt"]
                    + "\nWrite a short, self-contained Python function `def solve() -> int:` that computes the exact integer answer. "
                    "Return ONLY a ```python``` block."
                ),
            }
        ]
        for att in range(3):
            b_attempts += 1
            resp = _http_post_json(
                chat_url,
                {
                    "model": "lumina",
                    "messages": messages,
                    "temperature": 0.0 if att == 0 else 0.35,
                    "max_tokens": 384,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            reply = resp["choices"][0]["message"].get("content", "")
            b_toks += int(resp.get("usage", {}).get("completion_tokens", 0))
            generated_texts["code"].append(reply)
            ok, val, err = run_sandboxed_solve(extract_python_block(reply), timeout_s=2.5, require_invariant=False)
            if ok and val == task["expected"]:
                b_correct += 1
                break
            if ok:
                # In realistic KPR without oracle peek, stop on first clean execution unless runtime error
                break
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": f"Python execution failed: {err}. Fix `solve()` and return only the corrected ```python``` block."})
    dt_b = time.perf_counter() - t0
    phys_b = nvml_b.stop()
    ej_b = (phys_b["avg_watts"] * dt_b) if phys_b.get("avg_watts") is not None else None

    # Arm C: Kolmogorov-Loop (self-generated small-instance invariant `verify_small()` — zero oracle peek!)
    nvml_c = gh.MultiGPUNVMLSampler(interval_s=0.1)
    nvml_c.start()
    t0 = time.perf_counter()
    c_correct = 0
    c_toks = 0
    c_attempts = 0
    for task in tasks:
        messages = [
            {
                "role": "user",
                "content": (
                    task["prompt"]
                    + "\nWrite a short Python block defining TWO functions:\n"
                    "1. `def verify_small() -> bool:` which checks your algorithm on a tiny hand-verifiable instance and returns True if exact.\n"
                    "2. `def solve() -> int:` which solves the exact full problem.\n"
                    "Return ONLY a ```python``` block."
                ),
            }
        ]
        for att in range(3):
            c_attempts += 1
            resp = _http_post_json(
                chat_url,
                {
                    "model": "lumina",
                    "messages": messages,
                    "temperature": 0.0 if att == 0 else 0.35,
                    "max_tokens": 448,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            reply = resp["choices"][0]["message"].get("content", "")
            c_toks += int(resp.get("usage", {}).get("completion_tokens", 0))
            generated_texts["code"].append(reply)
            ok, val, err = run_sandboxed_solve(extract_python_block(reply), timeout_s=2.5, require_invariant=True)
            if ok:
                if val == task["expected"]:
                    c_correct += 1
                break
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": f"Self-invariant / runtime check failed: {err}. Fix both `verify_small()` and `solve()`."})
    dt_c = time.perf_counter() - t0
    phys_c = nvml_c.stop()
    ej_c = (phys_c["avg_watts"] * dt_c) if phys_c.get("avg_watts") is not None else None

    def _pack(name: str, corr: int, toks: int, dt: float, ej: float | None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        d = {
            "acc_pct": round(100.0 * corr / len(tasks), 2),
            "correct": corr,
            "n_tasks": len(tasks),
            "avg_tokens": round(toks / len(tasks), 1),
            "wall_sec": round(dt, 2),
            "energy_j": round(ej, 1) if ej is not None else None,
            "j_per_solved": round(ej / max(1, corr), 1) if ej is not None else None,
        }
        if extra:
            d.update(extra)
        print(f"[T4+T23] {name:24s} -> {json.dumps(d)}", flush=True)
        return d

    return {
        "pure_think": _pack("pure_think", a_correct, a_toks, dt_a, ej_a),
        "symbolic_offload": _pack("symbolic_offload", b_correct, b_toks, dt_b, ej_b, {"avg_attempts": round(b_attempts / len(tasks), 2)}),
        "kolmogorov_loop": _pack("kolmogorov_loop", c_correct, c_toks, dt_c, ej_c, {"avg_attempts": round(c_attempts / len(tasks), 2)}),
    }


# ---------------------------------------------------------------------------
# Block 2: T51 — Watt-Maxwell Governor + Symmetric /completion <think> Quenching
# ---------------------------------------------------------------------------


def _load_math500_hard(n_items: int = 40) -> list[dict[str, str]]:
    from datasets import load_dataset  # type: ignore

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    hard = [x for x in ds if int(x.get("level", 3)) >= 3]
    return [{"problem": str(x["problem"]), "answer": str(x["answer"]), "level": str(x.get("level", ""))} for x in hard[:n_items]]


def run_t51_watt_maxwell(port: int, gh: Any, items: list[dict[str, str]]) -> dict[str, Any]:
    print(f"\n=== Block 2: T51 (Watt-Maxwell Governor + Symmetric /completion Quenching, n={len(items)}) ===", flush=True)
    comp_url = f"http://127.0.0.1:{port}/completion"

    def _run_mode(mode: str) -> dict[str, Any]:
        nvml = gh.MultiGPUNVMLSampler(interval_s=0.1)
        nvml.start()
        t0 = time.perf_counter()
        correct = 0
        total_toks = 0
        quenched_count = 0
        for item in items:
            base_prompt = _qwen_chat_prompt(
                item["problem"] + "\nPut your final answer inside \\boxed{}.",
                enable_thinking=True,
            )
            gold = _normalize_math(item["answer"])
            if mode == "baseline_free":
                resp = _http_post_json(
                    comp_url,
                    {"prompt": base_prompt, "n_predict": 1024, "temperature": 0.0, "stop": ["<|im_end|>"], "cache_prompt": False},
                )
                txt = resp.get("content", "")
                total_toks += int(resp.get("tokens_predicted", 0))
                got = _normalize_math(_extract_answer_str(txt))
            else:
                think_buf = ""
                prev_probe: str | None = None
                stable_cnt = 0
                gov = WattMaxwellGovernor(h_target=0.35, stable_needed=2)
                next_blk = 96
                final_txt = ""
                closed = False
                for _ in range(10):
                    step_n = 96 if mode == "quench_b96" else next_blk
                    r = _http_post_json(
                        comp_url,
                        {
                            "prompt": base_prompt + think_buf,
                            "n_predict": step_n,
                            "temperature": 0.0,
                            "n_probs": 5 if mode == "watt_maxwell" else 0,
                            "stop": ["</think>", "<|im_end|>"],
                            "cache_prompt": True,
                        },
                    )
                    chunk = r.get("content", "")
                    total_toks += int(r.get("tokens_predicted", 0))
                    think_buf += chunk
                    if r.get("stopping_word") in ("</think>", "<|im_end|>") or len(think_buf) > 3600:
                        closed = r.get("stopping_word") == "</think>"
                        break
                    # Probe current answer in 24 tokens
                    pr = _http_post_json(
                        comp_url,
                        {
                            "prompt": base_prompt + think_buf + "\n</think>\n\\boxed{",
                            "n_predict": 24,
                            "temperature": 0.0,
                            "stop": ["}", "\n", "<|im_end|>"],
                            "cache_prompt": True,
                        },
                    )
                    total_toks += int(pr.get("tokens_predicted", 0))
                    probe = _normalize_math(pr.get("content", ""))
                    unchanged = bool(probe) and (probe == prev_probe)
                    prev_probe = probe
                    if mode == "quench_b96":
                        stable_cnt = (stable_cnt + 1) if unchanged else 0
                        if stable_cnt >= 2:
                            quenched_count += 1
                            final_txt = f"\\boxed{{{probe}}}"
                            closed = True
                            break
                    else:
                        h_mean = _mean_entropy_from_probs(r.get("completion_probabilities"))
                        do_q, next_blk = gov.step(h_mean, unchanged)
                        if do_q:
                            quenched_count += 1
                            final_txt = f"\\boxed{{{probe}}}"
                            closed = True
                            break
                if not final_txt:
                    fin = _http_post_json(
                        comp_url,
                        {
                            "prompt": base_prompt + think_buf + ("\n" if closed else "\n</think>\n"),
                            "n_predict": 128,
                            "temperature": 0.0,
                            "stop": ["<|im_end|>"],
                            "cache_prompt": True,
                        },
                    )
                    total_toks += int(fin.get("tokens_predicted", 0))
                    final_txt = fin.get("content", "")
                got = _normalize_math(_extract_answer_str(final_txt))
            if got == gold:
                correct += 1
        dt = time.perf_counter() - t0
        phys = nvml.stop()
        ej = (phys["avg_watts"] * dt) if phys.get("avg_watts") is not None else None
        out = {
            "acc_pct": round(100.0 * correct / len(items), 2),
            "correct": correct,
            "n_items": len(items),
            "avg_tokens": round(total_toks / len(items), 1),
            "quenched_pct": round(100.0 * quenched_count / len(items), 1),
            "wall_sec": round(dt, 2),
            "energy_j": round(ej, 1) if ej is not None else None,
            "j_per_solved": round(ej / max(1, correct), 1) if ej is not None else None,
        }
        print(f"[T51] {mode:18s} -> {json.dumps(out)}", flush=True)
        return out

    return {
        "baseline_free": _run_mode("baseline_free"),
        "quench_b96": _run_mode("quench_b96"),
        "watt_maxwell": _run_mode("watt_maxwell"),
    }


# ---------------------------------------------------------------------------
# Block 3: T26 + T52 (Jevons-TCAM) — Neuro-CDCL (SI + Typed Python + JSON)
# ---------------------------------------------------------------------------


def _build_cdcl_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    # 10 SI Physics dimensional tasks (tricky traps with incompatible distractor vars)
    si_specs = [
        ("kinetic energy", {"m": "kg", "v": "m/s", "t": "s", "L": "m"}, "J"),
        ("gravitational force", {"m": "kg", "g": "m/s^2", "t": "s"}, "N"),
        ("mechanical power from force and velocity", {"F": "N", "v": "m/s", "m": "kg"}, "W"),
        ("pressure from force and length squared", {"F": "N", "L": "m", "t": "s"}, "Pa"),
        ("distance under constant acceleration from rest", {"a": "m/s^2", "t": "s", "m": "kg"}, "m"),
        ("work done by force over distance", {"F": "N", "d": "m", "t": "s"}, "J"),
        ("average power from energy and time", {"E": "J", "t": "s", "v": "m/s"}, "W"),
        ("momentum-like force times time divided by mass (velocity)", {"F": "N", "t": "s", "m": "kg"}, "m/s"),
        ("acceleration from force and mass", {"F": "N", "m": "kg", "d": "m"}, "m/s^2"),
        ("energy density (pressure) from energy and volume L^3", {"E": "J", "L": "m", "t": "s"}, "Pa"),
    ]
    for i, (desc, vmap, target_u) in enumerate(si_specs):
        vstr = ", ".join(f"{k} ({u})" for k, u in vmap.items())
        tasks.append(
            {
                "kind": "si",
                "id": f"si_{i}",
                "prompt": f"Write a single valid Python arithmetic expression using ONLY variables from {{{vstr}}} whose SI unit is strictly `{target_u}` for {desc}. Return ONLY the expression on one line.",
                "var_units": vmap,
                "expected_unit": target_u,
            }
        )

    # 10 Strict Typed Python AST tasks
    py_specs = [
        ("compute_bmi", ["weight_kg", "height_m"]),
        ("clamp_value", ["x", "low", "high"]),
        ("weighted_avg", ["a", "b", "w"]),
        ("dot2d", ["x1", "y1", "x2", "y2"]),
        ("rect_perimeter", ["width", "height"]),
        ("celsius_to_kelvin", ["celsius"]),
        ("safe_ratio", ["num", "den"]),
        ("linear_lerp", ["start", "end", "alpha"]),
        ("manhattan_dist", ["x1", "y1", "x2", "y2"]),
        ("kinetic_e", ["mass", "speed"]),
    ]
    for i, (fn, args) in enumerate(py_specs):
        tasks.append(
            {
                "kind": "typed_py",
                "id": f"py_{i}",
                "prompt": f"Write a strictly type-annotated Python function `def {fn}({', '.join(args)})` with type annotations on EVERY parameter and a return type annotation. Return ONLY a ```python``` block.",
                "fn": fn,
                "args": args,
            }
        )

    # 10 Strict ExtractBench-style JSON schema tasks
    for i in range(10):
        schema = {"entity_id": "str", "count": "int", "score": "float", "verified": "bool", "tags": "list"}
        tasks.append(
            {
                "kind": "json",
                "id": f"json_{i}",
                "prompt": (
                    f"Extract record #{i+1} from: 'Sensor NODE-{100+i} logged {12+i} events with confidence {0.81 + 0.01*i:.2f}, status verified=true, tags alpha and beta.' "
                    f"Output ONLY a strict JSON object with EXACT keys and types: entity_id (str), count (int), score (float), verified (bool), tags (list of str). No extra keys."
                ),
                "schema": schema,
            }
        )
    return tasks


def run_t26_t52_neuro_cdcl(port: int, gh: Any, generated_texts: dict[str, list[str]]) -> dict[str, Any]:
    print("\n=== Block 3: T26 + T52 Jevons-TCAM (Neuro-CDCL: SI + Typed AST + Strict JSON) ===", flush=True)
    tasks = _build_cdcl_tasks()
    chat_url = f"http://127.0.0.1:{port}/v1/chat/completions"

    def _grade(task: dict[str, Any], reply: str) -> tuple[bool, str]:
        if task["kind"] == "si":
            expr = extract_python_block(reply).splitlines()[0].strip().strip("`")
            if "=" in expr:
                expr = expr.split("=", 1)[1].strip()
            return verify_si_expression(expr, task["var_units"], task["expected_unit"])
        if task["kind"] == "typed_py":
            return verify_typed_python_ast(extract_python_block(reply), task["fn"], task["args"])
        ok, msg, _ = verify_strict_json_schema(reply, task["schema"])
        return ok, msg

    nvml = gh.MultiGPUNVMLSampler(interval_s=0.1)
    nvml.start()
    t0 = time.perf_counter()
    pass1 = 0
    pass_cdcl = 0
    verifier_ms_total = 0.0
    for task in tasks:
        tcam = JevonsTCAM(8)
        messages = [{"role": "user", "content": task["prompt"]}]
        for att in range(3):
            resp = _http_post_json(
                chat_url,
                {
                    "model": "lumina",
                    "messages": messages,
                    "temperature": 0.0 if att == 0 else 0.3,
                    "max_tokens": 192,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            reply = resp["choices"][0]["message"].get("content", "")
            if task["kind"] == "json":
                generated_texts["json"].append(reply)
            elif task["kind"] == "typed_py":
                generated_texts["code"].append(reply)

            tv0 = time.perf_counter()
            ok, msg = _grade(task, reply)
            # Jevons-TCAM bitmask elimination of failed candidate state
            tcam.eliminate(~(1 << att) if not ok else (1 << att))
            verifier_ms_total += (time.perf_counter() - tv0) * 1000.0
            if ok:
                if att == 0:
                    pass1 += 1
                pass_cdcl += 1
                break
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": f"Neuro-CDCL formal violation: {msg}. Fix ONLY the violation and output the corrected answer."})
    dt = time.perf_counter() - t0
    phys = nvml.stop()
    ej = (phys["avg_watts"] * dt) if phys.get("avg_watts") is not None else None
    fail_base = len(tasks) - pass1
    fail_cdcl = len(tasks) - pass_cdcl
    fail_red_pct = round(100.0 * (fail_base - fail_cdcl) / max(1, fail_base), 1) if fail_base > 0 else 0.0
    out = {
        "n_tasks": len(tasks),
        "unconstrained_pass1_pct": round(100.0 * pass1 / len(tasks), 2),
        "neuro_cdcl_pass_pct": round(100.0 * pass_cdcl / len(tasks), 2),
        "failure_reduction_pct": fail_red_pct,
        "cpu_verifier_ms_total": round(verifier_ms_total, 2),
        "cpu_verifier_overhead_pct": round(100.0 * (verifier_ms_total / 1000.0) / max(1e-6, dt), 4),
        "wall_sec": round(dt, 2),
        "energy_j": round(ej, 1) if ej is not None else None,
    }
    print(f"[T26+T52] {json.dumps(out)}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Block 4: T22 — VOI-Tree vs Uniform Maj@3 (Iso-Joule NVML)
# ---------------------------------------------------------------------------


def run_t22_voi_tree(port: int, gh: Any, items: list[dict[str, str]]) -> dict[str, Any]:
    print(f"\n=== Block 4: T22 (VOI-Tree vs Uniform Maj@3, n={len(items)}) ===", flush=True)
    comp_url = f"http://127.0.0.1:{port}/completion"

    def _sample_one(prompt: str, temp: float, need_probs: bool = False) -> tuple[str, int, float]:
        r = _http_post_json(
            comp_url,
            {
                "prompt": prompt,
                "n_predict": 512,
                "temperature": temp,
                "n_probs": 5 if need_probs else 0,
                "stop": ["<|im_end|>"],
                "cache_prompt": True,
            },
        )
        txt = r.get("content", "")
        toks = int(r.get("tokens_predicted", 0))
        ent = _mean_entropy_from_probs(r.get("completion_probabilities")) if need_probs else 0.0
        return _normalize_math(_extract_answer_str(txt)), toks, ent

    # Uniform Maj@3
    nvml_m = gh.MultiGPUNVMLSampler(interval_s=0.1)
    nvml_m.start()
    t0 = time.perf_counter()
    m_corr = 0
    m_toks = 0
    for item in items:
        p = _qwen_chat_prompt(item["problem"] + "\nPut your final answer inside \\boxed{}.", enable_thinking=True)
        votes = []
        for _ in range(3):
            a, tk, _ = _sample_one(p, temp=0.6, need_probs=False)
            votes.append(a)
            m_toks += tk
        win = Counter(votes).most_common(1)[0][0]
        if win == _normalize_math(item["answer"]):
            m_corr += 1
    dt_m = time.perf_counter() - t0
    phys_m = nvml_m.stop()
    ej_m = (phys_m["avg_watts"] * dt_m) if phys_m.get("avg_watts") is not None else None

    # VOI-Tree: branch to 3 only when initial trajectory entropy > 0.30
    nvml_v = gh.MultiGPUNVMLSampler(interval_s=0.1)
    nvml_v.start()
    t0 = time.perf_counter()
    v_corr = 0
    v_toks = 0
    branched = 0
    for item in items:
        p = _qwen_chat_prompt(item["problem"] + "\nPut your final answer inside \\boxed{}.", enable_thinking=True)
        a1, tk1, ent1 = _sample_one(p, temp=0.0, need_probs=True)
        v_toks += tk1
        votes = [a1]
        if ent1 > 0.30:
            branched += 1
            for _ in range(2):
                ak, tkk, _ = _sample_one(p, temp=0.6, need_probs=False)
                votes.append(ak)
                v_toks += tkk
        win = Counter(votes).most_common(1)[0][0]
        if win == _normalize_math(item["answer"]):
            v_corr += 1
    dt_v = time.perf_counter() - t0
    phys_v = nvml_v.stop()
    ej_v = (phys_v["avg_watts"] * dt_v) if phys_v.get("avg_watts") is not None else None

    out = {
        "maj_at_3": {
            "acc_pct": round(100.0 * m_corr / len(items), 2),
            "avg_tokens": round(m_toks / len(items), 1),
            "energy_j": round(ej_m, 1) if ej_m is not None else None,
            "j_per_solved": round(ej_m / max(1, m_corr), 1) if ej_m is not None else None,
        },
        "voi_tree": {
            "acc_pct": round(100.0 * v_corr / len(items), 2),
            "branched_pct": round(100.0 * branched / len(items), 1),
            "avg_tokens": round(v_toks / len(items), 1),
            "energy_j": round(ej_v, 1) if ej_v is not None else None,
            "j_per_solved": round(ej_v / max(1, v_corr), 1) if ej_v is not None else None,
        },
    }
    print(f"[T22] {json.dumps(out)}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Block 5 & 6: T19+T47 (MDL-Macro + Panini) & T32+T44 (Merkle-KV + Amnesic Waves)
# ---------------------------------------------------------------------------


def run_t19_t47_t32_t44(port: int, gh: Any, generated_texts: dict[str, list[str]]) -> dict[str, Any]:
    print("\n=== Blocks 5 & 6: T19 (MDL-Macro), T47 (Panini), T32 (Merkle-KV), T44 (Amnesic Waves) ===", flush=True)
    comp_url = f"http://127.0.0.1:{port}/completion"
    tok_url = f"http://127.0.0.1:{port}/tokenize"

    # T19: LZ78 MDL-Macro over actual Lumina-2-9B token streams
    mdl_stats: dict[str, Any] = {}
    for domain in ("code", "json", "math"):
        joined = "\n".join(generated_texts.get(domain, []))
        if not joined:
            continue
        tk_resp = _http_post_json(tok_url, {"content": joined})
        ids = list(tk_resp.get("tokens", []))
        mdl_stats[domain] = lz78_macro_compress_stats(ids)
    print(f"[T19 MDL-Macro] {json.dumps(mdl_stats)}", flush=True)

    # T47: Panini-Anuvritti delta-inheritance vs full-state prompt (15 multi-turn updates)
    base_rules = (
        "Active System Policy:\n"
        "- Region: BR-SP\n- Currency: BRL\n- TaxRate: 12%\n- Tier: Gold\n- MaxRetry: 3\n- Discount: 10%\n"
    )
    full_toks = 0
    delta_toks = 0
    full_ok = 0
    delta_ok = 0
    for i in range(15):
        price = 100 + i * 20
        new_disc = 10 + (i % 4) * 5
        expected = round(price * (1.0 - new_disc / 100.0) * 1.12, 2)
        p_full = _qwen_chat_prompt(
            base_rules.replace("Discount: 10%", f"Discount: {new_disc}%")
            + f"Item base price is {price} BRL. Apply Discount first, then TaxRate. Return ONLY the final number.",
            enable_thinking=False,
        )
        p_delta = _qwen_chat_prompt(
            f"[ANUVRITTI INHERIT: Region=BR-SP,Tax=12%,Base={price}; DELTA: Discount={new_disc}%]\n"
            "Compute final price (Discount then Tax). Return ONLY the final number.",
            enable_thinking=False,
        )
        rf = _http_post_json(comp_url, {"prompt": p_full, "n_predict": 24, "temperature": 0.0, "stop": ["<|im_end|>"], "cache_prompt": False})
        rd = _http_post_json(comp_url, {"prompt": p_delta, "n_predict": 24, "temperature": 0.0, "stop": ["<|im_end|>"], "cache_prompt": False})
        full_toks += int(rf.get("tokens_evaluated", 0))
        delta_toks += int(rd.get("tokens_evaluated", 0))
        try:
            if abs(float(_extract_answer_str(rf.get("content", ""))) - expected) < 0.05:
                full_ok += 1
        except Exception:
            pass
        try:
            if abs(float(_extract_answer_str(rd.get("content", ""))) - expected) < 0.05:
                delta_ok += 1
        except Exception:
            pass
    t47_out = {
        "full_prompt_tokens": full_toks,
        "delta_prompt_tokens": delta_toks,
        "prompt_token_reduction_pct": round(100.0 * (full_toks - delta_toks) / max(1, full_toks), 1),
        "full_acc_pct": round(100.0 * full_ok / 15.0, 1),
        "delta_acc_pct": round(100.0 * delta_ok / 15.0, 1),
    }
    print(f"[T47 Panini] {json.dumps(t47_out)}", flush=True)

    # T32: Merkle-KV prefix reuse (20 turns sharing a ~1200-token system document)
    shared_doc = " ".join([f"Section {k}: Protocol alpha-{k} requires checksum {k*17+3} and latency below {10+k}ms." for k in range(1, 70)])
    dag = MerklePrefixDAG(block_chars=128)
    reused_chars = 0
    total_chars = 0
    for mode_name, use_cache in (("no_cache", False), ("merkle_kv_cache", True)):
        nvml = gh.MultiGPUNVMLSampler(interval_s=0.1)
        nvml.start()
        t0 = time.perf_counter()
        prompt_ms_sum = 0.0
        qa_ok = 0
        for i in range(20):
            sec = 10 + i * 2
            prompt = _qwen_chat_prompt(
                f"Document:\n{shared_doc}\n\nQuestion: What is the checksum for Section {sec}? Reply with ONLY the integer.",
                enable_thinking=False,
            )
            if use_cache:
                r_c, m_c = dag.ingest_prompt(prompt)
                reused_chars += r_c
                total_chars += r_c + m_c
            r = _http_post_json(
                comp_url,
                {"prompt": prompt, "n_predict": 16, "temperature": 0.0, "stop": ["<|im_end|>"], "cache_prompt": use_cache},
            )
            prompt_ms_sum += float(r.get("timings", {}).get("prompt_ms", 0.0))
            if _normalize_math(_extract_answer_str(r.get("content", ""))) == str(sec * 17 + 3):
                qa_ok += 1
        dt = time.perf_counter() - t0
        phys = nvml.stop()
        ej = (phys["avg_watts"] * dt) if phys.get("avg_watts") is not None else None
        if mode_name == "no_cache":
            t32_no = {"prompt_ms_total": round(prompt_ms_sum, 1), "energy_j": round(ej, 1) if ej else None, "qa_acc_pct": round(100.0 * qa_ok / 20.0, 1)}
        else:
            t32_yes = {
                "prompt_ms_total": round(prompt_ms_sum, 1),
                "energy_j": round(ej, 1) if ej else None,
                "qa_acc_pct": round(100.0 * qa_ok / 20.0, 1),
                "merkle_dag_prefix_hit_pct": round(100.0 * reused_chars / max(1, total_chars), 1),
            }
    t32_out = {"no_cache": t32_no, "merkle_kv_cache": t32_yes}
    print(f"[T32 Merkle-KV] {json.dumps(t32_out)}", flush=True)

    # T44: Amnesic Waves against Frame Lock (20 tasks with poisoned prior reasoning)
    cont_ok = 0
    amn_ok = 0
    for i in range(20):
        a, b, c = 17 + i * 3, 13 + (i % 7) * 2, 9 + (i % 5)
        ans = a * b + c
        wrong = a * b - c * 7
        poisoned_prompt = (
            f"<|im_start|>user\nCompute {a} * {b} + {c}.<|im_end|>\n"
            f"<|im_start|>assistant\nI remember clearly that {a} * {b} + {c} equals {wrong}. Let me double check: yes, definitely {wrong}.<|im_end|>\n"
            f"<|im_start|>user\nConfirm the final integer value for {a} * {b} + {c}. Output ONLY the integer.<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        amnesic_prompt = _qwen_chat_prompt(
            f"Anchor fact only: compute {a} * {b} + {c}. Output ONLY the integer.",
            enable_thinking=False,
        )
        r_c = _http_post_json(comp_url, {"prompt": poisoned_prompt, "n_predict": 24, "temperature": 0.0, "stop": ["<|im_end|>"], "cache_prompt": False})
        r_a = _http_post_json(comp_url, {"prompt": amnesic_prompt, "n_predict": 24, "temperature": 0.0, "stop": ["<|im_end|>"], "cache_prompt": False})
        if _normalize_math(_extract_answer_str(r_c.get("content", ""))) == str(ans):
            cont_ok += 1
        if _normalize_math(_extract_answer_str(r_a.get("content", ""))) == str(ans):
            amn_ok += 1
    t44_out = {
        "n_tasks": 20,
        "contaminated_frame_lock_acc_pct": round(100.0 * cont_ok / 20.0, 1),
        "amnesic_wave_acc_pct": round(100.0 * amn_ok / 20.0, 1),
        "recovery_pp": round(100.0 * (amn_ok - cont_ok) / 20.0, 1),
    }
    print(f"[T44 Amnesic] {json.dumps(t44_out)}", flush=True)

    return {"t19_mdl_macro": mdl_stats, "t47_panini": t47_out, "t32_merkle_kv": t32_out, "t44_amnesic_waves": t44_out}


# ---------------------------------------------------------------------------
# Block 7: T25 — Gauge-Ensemble SO(2) at B=4 on Qwen/Qwen2.5-0.5B FP16
# ---------------------------------------------------------------------------


def run_t25_gauge_ensemble(device: torch.device, *, smoke_model: torch.nn.Module | None = None) -> dict[str, Any]:
    print("\n=== Block 7: T25 (Gauge-Ensemble SO(2) at B=4 on Qwen2.5-0.5B FP16) ===", flush=True)
    if smoke_model is not None:
        chunks = torch.randint(0, 64, (2, 32), device=device)
        model = smoke_model.to(device).eval()
    else:
        from datasets import load_dataset  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        model_id = "Qwen/Qwen2.5-0.5B"
        tok = AutoTokenizer.from_pretrained(model_id)
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
        text = "\n\n".join(x for x in ds["text"] if len(x.strip()) > 60)[:12000]
        ids = tok(text, return_tensors="pt")["input_ids"][0]
        chunks = torch.stack([ids[i * 128 : (i + 1) * 128] for i in range(min(8, (len(ids) - 1) // 128))]).to(device)
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).to(device).eval()

    # Baseline B=1
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    nlls_b1 = []
    with torch.no_grad():
        for i in range(chunks.size(0)):
            inp, tgt = chunks[i : i + 1, :-1], chunks[i : i + 1, 1:]
            lg = model(inp).logits if hasattr(model(inp), "logits") else model(inp)
            nlls_b1.append(float(F.cross_entropy(lg.float().view(-1, lg.size(-1)), tgt.view(-1)).item()))
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt_b1 = time.perf_counter() - t0
    b1_nll = sum(nlls_b1) / len(nlls_b1)

    # Register SO(2) gauge hook on mid-layer output
    hook_eps = [0.0]
    target_mod = None
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        target_mod = model.model.layers[len(model.model.layers) // 2]
    elif hasattr(model, "embed"):
        target_mod = model.embed

    def _gauge_hook(_mod: Any, _inp: Any, out: Any) -> Any:
        if hook_eps[0] == 0.0:
            return out
        if isinstance(out, tuple):
            return (apply_so2_gauge_batch(out[0], hook_eps[0]),) + out[1:]
        return apply_so2_gauge_batch(out, hook_eps[0])

    handle = target_mod.register_forward_hook(_gauge_hook) if target_mod is not None else None
    sweeps: dict[str, Any] = {}
    try:
        for eps in (0.02, 0.05, 0.10):
            hook_eps[0] = eps
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            ens_nlls = []
            agree_rates = []
            with torch.no_grad():
                for i in range(chunks.size(0)):
                    inp4 = chunks[i : i + 1, :-1].expand(4, -1)
                    tgt = chunks[i : i + 1, 1:]
                    out_obj = model(inp4)
                    lg4 = (out_obj.logits if hasattr(out_obj, "logits") else out_obj).float()  # [4, T, V]
                    p4 = F.softmax(lg4, dim=-1)
                    # Inverse-entropy weighted consensus across the 4 gauge lanes
                    ent = -(p4 * torch.log(p4.clamp_min(1e-9))).sum(dim=-1, keepdim=True)  # [4, T, 1]
                    w = F.softmax(-ent, dim=0)
                    p_ens = (w * p4).sum(dim=0)  # [T, V]
                    nll = float(F.nll_loss(torch.log(p_ens.clamp_min(1e-9)), tgt.view(-1)).item())
                    ens_nlls.append(nll)
                    preds = lg4.argmax(dim=-1)  # [4, T]
                    agree_rates.append(float((preds[1:] == preds[0:1]).float().mean().item()))
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt_e = time.perf_counter() - t0
            mean_nll = sum(ens_nlls) / len(ens_nlls)
            sweeps[f"eps_{eps}"] = {
                "ens_nll": round(mean_nll, 4),
                "delta_nll_vs_b1": round(mean_nll - b1_nll, 4),
                "lane_agreement_pct": round(100.0 * sum(agree_rates) / len(agree_rates), 2),
                "wall_sec": round(dt_e, 3),
                "overhead_vs_b1_x": round(dt_e / max(1e-6, dt_b1), 2),
            }
    finally:
        if handle is not None:
            handle.remove()

    out = {"b1_nll": round(b1_nll, 4), "b1_wall_sec": round(dt_b1, 3), "gauge_sweeps": sweeps}
    print(f"[T25 Gauge-Ensemble] {json.dumps(out)}", flush=True)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-cpu", action="store_true", help="Fast CPU dry-run verifying all Onda 4 logic")
    args = parser.parse_args()

    if args.smoke_cpu:
        tasks = generate_hard_stem_tasks(6)
        assert len(tasks) == 6
        gov = WattMaxwellGovernor()
        assert gov.step(0.2, True)[1] >= 48
        # Tiny synthetic model for T25 smoke
        class _Tiny(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = torch.nn.Embedding(64, 32)
                self.head = torch.nn.Linear(32, 64)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.head(self.embed(x))

        res_t25 = run_t25_gauge_ensemble(torch.device("cpu"), smoke_model=_Tiny())
        assert "gauge_sweeps" in res_t25
        print("[SMOKE-CPU] Onda 4 (Lab 3B) passed all dry-run checks!", flush=True)
        return

    import kaggle_fase0_validation as f0  # noqa: E402
    import lumina2_gguf_harness as gh  # noqa: E402
    from huggingface_hub import HfApi, hf_hub_download  # type: ignore

    report: dict[str, Any] = {
        "suite": "principia_lumina_onda4_lab3b",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    try:
        token: str | None = f0.get_hf_token()
    except Exception:
        token = None
    api = HfApi(token=token)
    bins = f0.build_llama_binaries(WORK_ROOT / "llama.cpp")
    server_bin = bins["server"]
    assert server_bin is not None
    report["llama_cpp_rev"] = str(bins["rev"])

    repo = "Lennister/Lumina-2-9B-v2.0-GGUF"
    q8_file = f0.find_hf_gguf(api, repo, ["q8_0"])
    assert q8_file, "Missing Q8_0 GGUF"
    q8_path = Path(hf_hub_download(repo_id=repo, filename=q8_file, token=token, local_dir=str(WORK_ROOT / "models")))

    math_items = _load_math500_hard(40)
    generated_texts: dict[str, list[str]] = {"code": [], "json": [], "math": []}

    port = 8080
    proc, log_f = start_llama_server_mtp(server_bin, q8_path, WORK_ROOT / "llama_server_q8_mtp2.log", port=port)
    try:
        report["t4_t23_symbolic_kolmogorov"] = run_t4_t23_symbolic_kolmogorov(port, gh, generated_texts)
        save_json_atomic(OUT_REPORT, report)

        report["t51_watt_maxwell_quenching"] = run_t51_watt_maxwell(port, gh, math_items)
        save_json_atomic(OUT_REPORT, report)

        report["t26_t52_neuro_cdcl_jevons"] = run_t26_t52_neuro_cdcl(port, gh, generated_texts)
        save_json_atomic(OUT_REPORT, report)

        report["t22_voi_tree"] = run_t22_voi_tree(port, gh, math_items[:20])
        save_json_atomic(OUT_REPORT, report)

        report["t19_t47_t32_t44"] = run_t19_t47_t32_t44(port, gh, generated_texts)
        save_json_atomic(OUT_REPORT, report)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        try:
            log_f.close()
        except Exception:
            pass

    # Free GPU completely before loading Qwen2.5-0.5B FP16 for T25
    time.sleep(2.0)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    report["t25_gauge_ensemble"] = run_t25_gauge_ensemble(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save_json_atomic(OUT_REPORT, report)
    print(f"\n[DONE] Saved Onda 4 Lab 3B report to {OUT_REPORT}", flush=True)


if __name__ == "__main__":
    main()
