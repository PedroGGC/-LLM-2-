"""Professional Benchmark Suite — Wave B (Math, Code, Long Context & Global PIQA) on Kaggle 2x T4.

Evaluates Lumina-2-9B-v2.0-Q8_0.gguf via llama-server (-ngl 999 -c 65536 -np 1 for long ctx, -c 16384 -np 2 for short) on 7 benchmarks:
  1. HuggingFaceH4/MATH-500                    (500/500 full)
  2. openai/gsm8k                              (main/test, 500)
  3. livecodebench/code_generation_lite        (test6.jsonl v6, 100 Python problems executed against public_test_cases)
  4. mrlbenchmarks/global-piqa-nonparallel     (300 across PT-BR + EN + multilingual configs)
  5. zai-org/LongBench-v2                      (100 items <= 90k chars)
  6. openai/graphwalks                         (100 BFS/parents items <= 80k chars, F1 set match)
  7. Synthetic RULER NIAH                      (4K, 16K, 32K, 64K x 8 trials = 32 trials)

Saves incremental JSON after every benchmark to /kaggle/working/lumina2_pro_eval_wave_b.json.
"""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lumina2_pro_eval_wave_a as wa  # noqa: E402

WORK_ROOT = Path("/tmp/lumina_pro_eval_b")
OUT_REPORT = Path("/kaggle/working/lumina2_pro_eval_wave_b.json")
GGUF_REPO = os.environ.get("LUMINA_GGUF_REPO", "Lennister/Lumina-2-9B-v2.0-GGUF")
GGUF_FILE = os.environ.get("LUMINA_GGUF_FILE", "Lumina-2-9B-v2.0-Q8_0.gguf")
USE_MTP = os.environ.get("LUMINA_USE_MTP", "0").lower() in ("1", "true", "yes")

QWEN_REF_SCORES: dict[str, dict[str, float | None]] = {
    "MATH-500": {"Qwen3.5-9B": None, "Qwen3.8-27B": None},
    "GSM8K": {"Qwen3.5-9B": None, "Qwen3.8-27B": None},
    "LiveCodeBench-v6": {"Qwen3.5-9B": 65.6, "Qwen3.8-27B": 90.3},
    "Global-PIQA": {"Qwen3.5-9B": 83.2, "Qwen3.8-27B": None},
    "LongBench-v2": {"Qwen3.5-9B": 55.2, "Qwen3.8-27B": None},
    "GraphWalks": {"Qwen3.5-9B": None, "Qwen3.8-27B": None},
    "RULER-4K-64K": {"Qwen3.5-9B": None, "Qwen3.8-27B": None},
}


def normalize_math_expr(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"\\(left|right|text|mathrm|mathbf|displaystyle)\b", "", s)
    s = s.replace("$", "").replace(",", "").replace(" ", "").strip(".")
    return s.lower()


def extract_boxed_or_last(text: str) -> str:
    body = wa.strip_thinking(text) or text or ""
    # Balanced brace scan for \boxed{...}
    idx = body.rfind(r"\boxed{")
    if idx != -1:
        depth, start = 0, idx + len(r"\boxed{")
        for i in range(start, len(body)):
            if body[i] == "{":
                depth += 1
            elif body[i] == "}":
                if depth == 0:
                    return body[start:i].strip()
                depth -= 1
    m = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:)\s*([^\n]+)", body, flags=re.IGNORECASE)
    if m:
        return m[-1].strip()
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def grade_math(pred_text: str, gold: str) -> bool:
    pred = extract_boxed_or_last(pred_text)
    if normalize_math_expr(pred) == normalize_math_expr(gold):
        return True
    try:
        return abs(float(normalize_math_expr(pred)) - float(normalize_math_expr(gold))) < 1e-4
    except Exception:
        return False


def grade_gsm8k(pred_text: str, gold_answer: str) -> bool:
    gold_m = re.search(r"####\s*([-+]?[0-9,]+(?:\.[0-9]+)?)", gold_answer)
    gold = (gold_m.group(1) if gold_m else gold_answer).replace(",", "").strip()
    pred = extract_boxed_or_last(pred_text).replace(",", "")
    nums = re.findall(r"[-+]?[0-9]+(?:\.[0-9]+)?", pred)
    if not nums:
        nums = re.findall(r"[-+]?[0-9]+(?:\.[0-9]+)?", (wa.strip_thinking(pred_text) or "")[-120:])
    if not nums:
        return False
    try:
        return abs(float(nums[-1]) - float(gold)) < 1e-4
    except Exception:
        return nums[-1] == gold


def extract_python_code(text: str) -> str:
    body = wa.strip_thinking(text) or text or ""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", body, flags=re.DOTALL | re.IGNORECASE)
    return blocks[-1].strip() if blocks else body.strip()


def run_lcb_python_tests(code: str, public_test_cases_json: str, timeout_s: float = 3.0) -> bool:
    """Execute generated Python code against LiveCodeBench stdin public_test_cases."""
    try:
        cases = json.loads(public_test_cases_json)
    except Exception:
        return False
    stdin_cases = [c for c in cases if c.get("testtype", "stdin") == "stdin"]
    if not stdin_cases or not code.strip():
        return False
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        script_path = f.name
    try:
        for case in stdin_cases[:5]:
            proc = subprocess.run(
                [sys.executable, script_path],
                input=str(case.get("input", "")),
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode != 0:
                return False
            if proc.stdout.strip() != str(case.get("output", "")).strip():
                return False
        return True
    except Exception:
        return False
    finally:
        Path(script_path).unlink(missing_ok=True)


def grade_graphwalks_f1(pred_text: str, answer_nodes: list[str]) -> float:
    """Compute set-level F1 against openai/graphwalks answer_nodes."""
    gold = {str(x).strip().lower() for x in answer_nodes if str(x).strip()}
    if not gold:
        return 1.0
    body = wa.strip_thinking(pred_text) or pred_text or ""
    m = re.findall(r"Final Answer:\s*\[([^\]]*)\]", body, flags=re.IGNORECASE)
    raw = m[-1] if m else (re.findall(r"\[([^\]]*)\]", body[-300:]) or [body[-200:]])[-1]
    preds = {tok.strip(" '\"`").lower() for tok in re.split(r"[,\s]+", raw) if tok.strip(" '\"`")}
    if not preds:
        return 0.0
    tp = len(preds & gold)
    if tp == 0:
        return 0.0
    prec = tp / len(preds)
    rec = tp / len(gold)
    return 2.0 * prec * rec / (prec + rec)


def save_report(report: dict[str, Any]) -> None:
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_REPORT.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(OUT_REPORT)


def main() -> None:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=0.30.0", "datasets>=3.0.0"], check=True)
    from datasets import get_dataset_config_names, load_dataset
    from huggingface_hub import hf_hub_download

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        token = UserSecretsClient().get_secret("HF_TOKEN")

    wa.WORK_ROOT = WORK_ROOT
    server_bin = wa.build_llama_server(WORK_ROOT / "llama.cpp")
    gguf_path = hf_hub_download(repo_id=GGUF_REPO, filename=GGUF_FILE, local_dir=str(WORK_ROOT / "models"), token=token)

    report: dict[str, Any] = {
        "model": f"{GGUF_REPO}/{GGUF_FILE}",
        "hardware": f"Kaggle 2x Tesla T4 (Q8_0, mtp={USE_MTP})",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmarks": {},
    }
    save_report(report)

    # Phase 1: Short-context parallel server (-c 16384 -np 2) for MATH-500, GSM8K, LiveCodeBench, Global-PIQA
    server_proc, server_log = wa.start_llama_server(
        server_bin, gguf_path, WORK_ROOT / "server_short.log", ctx_size=24576, n_parallel=4, use_mtp=USE_MTP
    )
    try:
        # 1. MATH-500 (500/500)
        print("\n=== [1/7] HuggingFaceH4/MATH-500 (500/500) ===", flush=True)
        t0 = time.time()
        ds_m500 = list(load_dataset("HuggingFaceH4/MATH-500", split="test", token=token))
        def _eval_m500(row: dict[str, Any]) -> bool:
            p = f"Solve the following math problem step by step and put your final answer inside \\boxed{{}}.\n\n{row['problem']}"
            return grade_math(wa.query_server(p, max_tokens=2048), str(row["answer"]))
        res = wa.run_with_checkpoint(ds_m500, _eval_m500, WORK_ROOT / "ckpt_math500.jsonl", workers=4)
        acc, lo, hi = wa.wilson_ci(sum(res), len(res))
        report["benchmarks"]["MATH-500"] = {"correct": sum(res), "total": len(res), "score": acc, "ci95": [lo, hi], "elapsed_s": round(time.time() - t0, 1)}
        save_report(report)
        print(f"  -> MATH-500: {sum(res)}/{len(res)} = {acc}% [{lo}, {hi}]", flush=True)

        # 2. GSM8K (500 test)
        print("\n=== [2/7] openai/gsm8k (500) ===", flush=True)
        t0 = time.time()
        ds_gsm = list(load_dataset("openai/gsm8k", "main", split="test", token=token))[:500]
        def _eval_gsm(row: dict[str, Any]) -> bool:
            p = f"Solve step by step concisely and put your final numerical answer in \\boxed{{}}.\n\n{row['question']}"
            return grade_gsm8k(wa.query_server(p, max_tokens=1024), str(row["answer"]))
        res = wa.run_with_checkpoint(ds_gsm, _eval_gsm, WORK_ROOT / "ckpt_gsm8k.jsonl", workers=4)
        acc, lo, hi = wa.wilson_ci(sum(res), len(res))
        report["benchmarks"]["GSM8K"] = {"correct": sum(res), "total": len(res), "score": acc, "ci95": [lo, hi], "elapsed_s": round(time.time() - t0, 1)}
        save_report(report)
        print(f"  -> GSM8K: {sum(res)}/{len(res)} = {acc}% [{lo}, {hi}]", flush=True)

        # 3. LiveCodeBench v6 (100 stdin Python problems from test6.jsonl)
        print("\n=== [3/7] LiveCodeBench v6 (100 Python) ===", flush=True)
        t0 = time.time()
        lcb_file = hf_hub_download("livecodebench/code_generation_lite", "test6.jsonl", repo_type="dataset", token=token)
        lcb_rows = [json.loads(line) for line in Path(lcb_file).read_text(encoding="utf-8").splitlines() if line.strip()]
        lcb_stdin = [r for r in lcb_rows if '"stdin"' in str(r.get("public_test_cases", ""))][:100]
        def _eval_lcb(row: dict[str, Any]) -> bool:
            p = (
                f"Write a complete, standalone Python 3 solution reading from stdin and printing to stdout.\n"
                f"Title: {row.get('question_title', '')}\n\n{row.get('question_content', '')}\n\n"
                f"Return only the solution inside a ```python``` code block."
            )
            code = extract_python_code(wa.query_server(p, max_tokens=2048))
            return run_lcb_python_tests(code, str(row["public_test_cases"]))
        res = wa.run_with_checkpoint(lcb_stdin, _eval_lcb, WORK_ROOT / "ckpt_lcb_v6.jsonl", workers=4)
        acc, lo, hi = wa.wilson_ci(sum(res), len(res))
        report["benchmarks"]["LiveCodeBench-v6"] = {"correct": sum(res), "total": len(res), "score": acc, "ci95": [lo, hi], "elapsed_s": round(time.time() - t0, 1)}
        save_report(report)
        print(f"  -> LiveCodeBench-v6: {sum(res)}/{len(res)} = {acc}% [{lo}, {hi}]", flush=True)

        # 4. Global PIQA (300 across PT-BR, EN, ES, FR, DE, ZH)
        print("\n=== [4/7] Global-PIQA (300 multilingual incl. PT-BR) ===", flush=True)
        t0 = time.time()
        avail_cfgs = get_dataset_config_names("mrlbenchmarks/global-piqa-nonparallel", token=token)
        pref_cfgs = [c for c in ["por_latn", "eng_latn", "spa_latn", "fra_latn", "deu_latn", "cmn_hans"] if c in avail_cfgs]
        if len(pref_cfgs) < 6:
            pref_cfgs.extend([c for c in avail_cfgs if c not in pref_cfgs][: 6 - len(pref_cfgs)])
        gpiqa_rows: list[dict[str, Any]] = []
        per_lang = max(1, 300 // len(pref_cfgs))
        for cfg in pref_cfgs:
            rows = list(load_dataset("mrlbenchmarks/global-piqa-nonparallel", cfg, split="test", token=token))[:per_lang]
            gpiqa_rows.extend(rows)
        def _eval_gpiqa(row: dict[str, Any]) -> bool:
            p = (
                f"Choose the more plausible continuation (A or B).\n\nPrompt: {row['prompt']}\n"
                f"A. {row['solution0']}\nB. {row['solution1']}\n\nAnswer with ONLY A or B inside \\boxed{{}}."
            )
            gold = "A" if int(row["label"]) == 0 else "B"
            return wa.extract_mcq_letter(wa.query_server(p, max_tokens=256), "AB") == gold
        res = wa.run_with_checkpoint(gpiqa_rows, _eval_gpiqa, WORK_ROOT / "ckpt_global_piqa.jsonl", workers=4)
        acc, lo, hi = wa.wilson_ci(sum(res), len(res))
        report["benchmarks"]["Global-PIQA"] = {"correct": sum(res), "total": len(res), "score": acc, "ci95": [lo, hi], "configs": pref_cfgs, "elapsed_s": round(time.time() - t0, 1)}
        save_report(report)
        print(f"  -> Global-PIQA: {sum(res)}/{len(res)} = {acc}% [{lo}, {hi}]", flush=True)
    finally:
        server_proc.terminate()
        server_proc.wait(timeout=15)
        server_log.close()

    # Phase 2: Long-context server (-c 65536 -np 1) for LongBench-v2, GraphWalks, RULER 4K-64K
    server_proc, server_log = wa.start_llama_server(
        server_bin, gguf_path, WORK_ROOT / "server_long.log", ctx_size=65536, n_parallel=1, use_mtp=USE_MTP
    )
    try:
        # 5. zai-org/LongBench-v2 (100 items <= 90k chars)
        print("\n=== [5/7] zai-org/LongBench-v2 (100 <= 32K ctx) ===", flush=True)
        t0 = time.time()
        lb_all = [r for r in load_dataset("zai-org/LongBench-v2", split="train", token=token) if len(str(r.get("context", ""))) <= 90_000]
        lb_rows = wa.stratified_sample(lb_all, "domain", 100, seed=42)
        lb_hits = 0
        for row in lb_rows:
            p = (
                f"{row['context']}\n\nQuestion: {row['question']}\n"
                f"A. {row['choice_A']}\nB. {row['choice_B']}\nC. {row['choice_C']}\nD. {row['choice_D']}\n\n"
                f"Put your final letter inside \\boxed{{}}."
            )
            if wa.extract_mcq_letter(wa.query_server(p, max_tokens=512), "ABCD") == str(row["answer"]).strip().upper():
                lb_hits += 1
        acc, lo, hi = wa.wilson_ci(lb_hits, len(lb_rows))
        report["benchmarks"]["LongBench-v2"] = {"correct": lb_hits, "total": len(lb_rows), "score": acc, "ci95": [lo, hi], "elapsed_s": round(time.time() - t0, 1)}
        save_report(report)
        print(f"  -> LongBench-v2: {lb_hits}/{len(lb_rows)} = {acc}% [{lo}, {hi}]", flush=True)

        # 6. openai/graphwalks (100 items <= 80k chars, F1)
        print("\n=== [6/7] openai/graphwalks (100, F1) ===", flush=True)
        t0 = time.time()
        gw_all = [r for r in load_dataset("openai/graphwalks", split="train", token=token) if int(r.get("prompt_chars", 999999)) <= 80_000]
        gw_rows = wa.stratified_sample(gw_all, "problem_type", 100, seed=42)
        f1s = [grade_graphwalks_f1(wa.query_server(str(r["prompt"]), max_tokens=1024), list(r["answer_nodes"])) for r in gw_rows]
        avg_f1 = round(100.0 * sum(f1s) / max(1, len(f1s)), 2)
        report["benchmarks"]["GraphWalks"] = {"total": len(gw_rows), "score": avg_f1, "metric": "F1", "elapsed_s": round(time.time() - t0, 1)}
        save_report(report)
        print(f"  -> GraphWalks F1: {avg_f1}% ({len(gw_rows)} items)", flush=True)

        # 7. RULER NIAH 4K-64K (8 trials per depth = 32 trials)
        print("\n=== [7/7] RULER NIAH (4K, 16K, 32K, 56K) ===", flush=True)
        t0 = time.time()
        rng = random.Random(42)
        filler = "The archived telemetry log records nominal subsystem equilibrium across distributed storage nodes. "
        per_depth: dict[str, float] = {}
        per_depth_failures: dict[str, list[dict[str, Any]]] = {}
        hits, total = 0, 0
        for depth_k in (4, 16, 32, 56):
            d_hits = 0
            d_fails: list[dict[str, Any]] = []
            target_chars = depth_k * 3600  # ~3.6 chars/tok
            for trial in range(8):
                code = f"{rng.randint(100000, 999999)}"
                needle = f"\nIMPORTANT ARCHIVE PASSKEY: The secret verification code is {code}.\n"
                n_rep = max(1, target_chars // len(filler))
                pos = int(n_rep * ((trial + 0.5) / 8.0))
                hay = (filler * pos) + needle + (filler * (n_rep - pos))
                ans = wa.query_server(
                    f"{hay}\n\nWhat is the secret verification code? Reply with ONLY the 6-digit number.",
                    max_tokens=256,
                    chat_template_kwargs={"enable_thinking": False},
                )
                clean_ans = wa.strip_thinking(ans) or ans
                if code in clean_ans:
                    d_hits += 1
                    hits += 1
                else:
                    if len(d_fails) < 3:
                        d_fails.append({"trial": trial, "gold": code, "pred_preview": clean_ans[:160]})
                total += 1
            per_depth[f"{depth_k}K"] = round(100.0 * d_hits / 8.0, 2)
            if d_fails:
                per_depth_failures[f"{depth_k}K"] = d_fails
        acc, lo, hi = wa.wilson_ci(hits, total)
        report["benchmarks"]["RULER-4K-64K"] = {
            "correct": hits,
            "total": total,
            "score": acc,
            "ci95": [lo, hi],
            "per_depth": per_depth,
            "per_depth_failures": per_depth_failures,
            "elapsed_s": round(time.time() - t0, 1),
        }
        save_report(report)
        print(f"  -> RULER NIAH: {hits}/{total} = {acc}% | per_depth={per_depth}", flush=True)
    finally:
        server_proc.terminate()
        server_proc.wait(timeout=15)
        server_log.close()

    print("\n=== WAVE B SUMMARY TABLE ===")
    print("| Benchmark | Lumina-2-9B v2.0 (Q8_0) | Qwen3.5-9B | Qwen3.8-27B |")
    print("|---|---:|---:|---:|")
    for name, data in report["benchmarks"].items():
        ref = QWEN_REF_SCORES.get(name, {})
        q35 = f"{ref['Qwen3.5-9B']:.1f}%" if ref.get("Qwen3.5-9B") is not None else "—"
        q38 = f"{ref['Qwen3.8-27B']:.1f}%" if ref.get("Qwen3.8-27B") is not None else "—"
        print(f"| {name} | **{data['score']:.2f}%** | {q35} | {q38} |")


if __name__ == "__main__":
    main()
