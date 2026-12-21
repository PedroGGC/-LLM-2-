"""Professional Benchmark Suite — Wave C (Vision STEM & VQA) on Kaggle 2x T4.

Evaluates Lumina-2-9B-v2.0-Q8_0.gguf + mmproj-Lumina-2-9B-v2.0-F16.gguf via llama-server (-ngl 999 -c 8192 -np 2) on 6 benchmarks:
  1. MMMU/MMMU                    (validation across subjects, 300)
  2. MMMU/MMMU_Pro                (standard (4 options) test, 300)
  3. AI4Math/MathVista            (testmini, 300)
  4. MathLLMs/MathVision          (testmini, 304 full)
  5. lmms-lab-encoder/RealWorldQA (test, 300)
  6. Lin-Chen/MMStar              (val, 300)

Saves incremental JSON after every benchmark to /kaggle/working/lumina2_pro_eval_wave_c.json.
"""

from __future__ import annotations

import ast
import base64
import gc
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lumina2_pro_eval_wave_a as wa  # noqa: E402
import lumina2_pro_eval_wave_b as wb  # noqa: E402

WORK_ROOT = Path("/tmp/lumina_pro_eval_c")
OUT_REPORT = Path("/kaggle/working/lumina2_pro_eval_wave_c.json")
GGUF_REPO = os.environ.get("LUMINA_GGUF_REPO", "Lennister/Lumina-2-9B-v2.0-GGUF")
GGUF_FILE = os.environ.get("LUMINA_GGUF_FILE", "Lumina-2-9B-v2.0-Q8_0.gguf")
MMPROJ_FILE = os.environ.get("LUMINA_MMPROJ_FILE", "mmproj-Lumina-2-9B-v2.0-F16.gguf")
USE_MTP = os.environ.get("LUMINA_USE_MTP", "0").lower() in ("1", "true", "yes")

QWEN_REF_SCORES: dict[str, dict[str, float | None]] = {
    "MMMU": {"Qwen3.5-9B": 78.4, "Qwen3.8-27B": None},
    "MMMU-Pro": {"Qwen3.5-9B": 70.1, "Qwen3.8-27B": None},
    "MathVista-mini": {"Qwen3.5-9B": 85.7, "Qwen3.8-27B": None},
    "MathVision": {"Qwen3.5-9B": 78.9, "Qwen3.8-27B": 90.0},
    "RealWorldQA": {"Qwen3.5-9B": 80.3, "Qwen3.8-27B": 85.9},
    "MMStar": {"Qwen3.5-9B": 79.7, "Qwen3.8-27B": None},
}


def pil_to_data_url(img: Any, max_side: int = 1280) -> str:
    """Convert a PIL Image to a base64 JPEG data URL, downscaling if larger than max_side."""
    im = img.convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def query_vision(
    prompt: str,
    images: list[Any],
    max_tokens: int = 1024,
    response_format: dict[str, Any] | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> str:
    content: list[dict[str, Any]] = []
    for im in images:
        if im is not None:
            content.append({"type": "image_url", "image_url": {"url": pil_to_data_url(im)}})
    content.append({"type": "text", "text": prompt})
    return wa.query_server_messages(
        [{"role": "user", "content": content}],
        max_tokens=max_tokens,
        temperature=0.0,
        response_format=response_format,
        chat_template_kwargs=chat_template_kwargs,
    )


def parse_options_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str) and raw.strip().startswith("["):
        try:
            val = ast.literal_eval(raw)
            if isinstance(val, list):
                return [str(x) for x in val]
        except Exception:
            pass
    return []


def format_mcq_prompt(question: str, options: list[str]) -> tuple[str, str]:
    letters = "ABCDEFGHIJ"[: len(options)]
    opts_txt = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(options))
    prompt = f"{question}\n\n{opts_txt}\n\nSolve carefully and put ONLY the final option letter inside \\boxed{{}}."
    return prompt, letters


def grade_short_or_mcq(pred: str, gold: str, options: list[str] | None = None) -> bool:
    gold_s = str(gold).strip()
    if options:
        letters = "ABCDEFGHIJ"[: len(options)]
        # Map gold text to letter if gold isn't already a letter
        gold_letter = gold_s.upper() if len(gold_s) == 1 and gold_s.upper() in letters else None
        if gold_letter is None:
            for i, opt in enumerate(options):
                if opt.strip().lower() == gold_s.lower():
                    gold_letter = letters[i]
                    break
        if gold_letter:
            return wa.extract_mcq_letter(pred, letters) == gold_letter
    if wb.grade_math(pred, gold_s):
        return True
    body = (wa.strip_thinking(pred) or pred or "").strip().lower()
    return gold_s.lower() in body.splitlines()[-1].lower() if body else False


def save_report(report: dict[str, Any]) -> None:
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_REPORT.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(OUT_REPORT)


def main() -> None:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=0.30.0", "datasets>=3.0.0", "pillow"], check=True)
    from datasets import get_dataset_config_names, load_dataset
    from huggingface_hub import hf_hub_download

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        token = UserSecretsClient().get_secret("HF_TOKEN")

    wa.WORK_ROOT = WORK_ROOT
    server_bin = wa.build_llama_server(WORK_ROOT / "llama.cpp")
    gguf_path = hf_hub_download(repo_id=GGUF_REPO, filename=GGUF_FILE, local_dir=str(WORK_ROOT / "models"), token=token)
    mmproj_path = hf_hub_download(repo_id=GGUF_REPO, filename=MMPROJ_FILE, local_dir=str(WORK_ROOT / "models"), token=token)

    servers = wa.start_dual_llama_servers(
        server_bin, gguf_path, WORK_ROOT / "server_vision_c.log", ctx_size=8192, n_parallel_per_gpu=2, mmproj_path=mmproj_path, use_mtp=USE_MTP
    )
    report: dict[str, Any] = {
        "model": f"{GGUF_REPO}/{GGUF_FILE} + {MMPROJ_FILE}",
        "hardware": f"Kaggle 2x Tesla T4 (Q8_0 + mmproj-F16, mtp={USE_MTP})",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmarks": {},
    }
    save_report(report)

    try:
        # 1. MMMU (validation across subjects, 300)
        print("\n=== [1/6] MMMU/MMMU (300 validation) ===", flush=True)
        t0 = time.time()
        mmmu_cfgs = get_dataset_config_names("MMMU/MMMU", token=token)
        per_subj = max(1, 300 // len(mmmu_cfgs))
        mmmu_rows: list[dict[str, Any]] = []
        for cfg in mmmu_cfgs:
            rows = list(load_dataset("MMMU/MMMU", cfg, split="validation", token=token))
            mmmu_rows.extend(rows[:per_subj])
        mmmu_rows = mmmu_rows[:300]
        def _eval_mmmu(row: dict[str, Any]) -> bool:
            imgs = [row.get(f"image_{i}") for i in range(1, 8) if row.get(f"image_{i}") is not None][:2]
            opts = parse_options_list(row.get("options"))
            p, _ = format_mcq_prompt(str(row["question"]), opts) if opts else (f"{row['question']}\nPut your final answer in \\boxed{{}}.", "")
            return grade_short_or_mcq(query_vision(p, imgs, max_tokens=1024), str(row["answer"]), opts or None)
        res = wa.run_with_checkpoint(mmmu_rows, _eval_mmmu, WORK_ROOT / "ckpt_mmmu.jsonl", workers=4)
        acc, lo, hi = wa.wilson_ci(sum(res), len(res))
        report["benchmarks"]["MMMU"] = {"correct": sum(res), "total": len(res), "score": acc, "ci95": [lo, hi], "elapsed_s": round(time.time() - t0, 1)}
        save_report(report)
        print(f"  -> MMMU: {sum(res)}/{len(res)} = {acc}% [{lo}, {hi}]", flush=True)
        del mmmu_rows
        gc.collect()

        # 2. MMMU-Pro (standard 4 options, 300)
        print("\n=== [2/6] MMMU/MMMU_Pro (300 standard-4) ===", flush=True)
        t0 = time.time()
        raw_mpro = list(load_dataset("MMMU/MMMU_Pro", "standard (4 options)", split="test", token=token))
        ds_mpro = wa.stratified_sample(raw_mpro, "subject", 300, seed=42)
        del raw_mpro
        gc.collect()
        res = wa.run_with_checkpoint(ds_mpro, _eval_mmmu, WORK_ROOT / "ckpt_mmmu_pro.jsonl", workers=4)
        acc, lo, hi = wa.wilson_ci(sum(res), len(res))
        report["benchmarks"]["MMMU-Pro"] = {"correct": sum(res), "total": len(res), "score": acc, "ci95": [lo, hi], "elapsed_s": round(time.time() - t0, 1)}
        save_report(report)
        print(f"  -> MMMU-Pro: {sum(res)}/{len(res)} = {acc}% [{lo}, {hi}]", flush=True)
        del ds_mpro
        gc.collect()

        # 3. MathVista (testmini, 300)
        print("\n=== [3/6] AI4Math/MathVista (300 testmini) ===", flush=True)
        t0 = time.time()
        raw_mvista = list(load_dataset("AI4Math/MathVista", split="testmini", token=token))
        ds_mvista = wa.stratified_sample(raw_mvista, "question_type", 300, seed=42)
        del raw_mvista
        gc.collect()
        def _eval_mvista(row: dict[str, Any]) -> bool:
            opts = parse_options_list(row.get("choices"))
            q = str(row.get("query") or row["question"])
            p = f"{q}\nPut your final answer inside \\boxed{{}}."
            return grade_short_or_mcq(query_vision(p, [row.get("decoded_image")], max_tokens=1024), str(row["answer"]), opts or None)
        res = wa.run_with_checkpoint(ds_mvista, _eval_mvista, WORK_ROOT / "ckpt_mathvista.jsonl", workers=4)
        acc, lo, hi = wa.wilson_ci(sum(res), len(res))
        report["benchmarks"]["MathVista-mini"] = {"correct": sum(res), "total": len(res), "score": acc, "ci95": [lo, hi], "elapsed_s": round(time.time() - t0, 1)}
        save_report(report)
        print(f"  -> MathVista-mini: {sum(res)}/{len(res)} = {acc}% [{lo}, {hi}]", flush=True)
        del ds_mvista
        gc.collect()

        # 4. MathVision (testmini, 304 full)
        print("\n=== [4/6] MathLLMs/MathVision (testmini full) ===", flush=True)
        t0 = time.time()
        ds_mvis = list(load_dataset("MathLLMs/MathVision", split="testmini", token=token))
        def _eval_mvis(row: dict[str, Any]) -> bool:
            opts = parse_options_list(row.get("options"))
            p, _ = format_mcq_prompt(str(row["question"]), opts) if opts else (f"{row['question']}\nSolve step by step and put your final answer inside \\boxed{{}}.", "")
            return grade_short_or_mcq(query_vision(p, [row.get("decoded_image")], max_tokens=1024), str(row["answer"]), opts or None)
        res = wa.run_with_checkpoint(ds_mvis, _eval_mvis, WORK_ROOT / "ckpt_mathvision.jsonl", workers=4)
        acc, lo, hi = wa.wilson_ci(sum(res), len(res))
        report["benchmarks"]["MathVision"] = {"correct": sum(res), "total": len(res), "score": acc, "ci95": [lo, hi], "elapsed_s": round(time.time() - t0, 1)}
        save_report(report)
        print(f"  -> MathVision: {sum(res)}/{len(res)} = {acc}% [{lo}, {hi}]", flush=True)
        del ds_mvis
        gc.collect()

        # 5. RealWorldQA (300)
        print("\n=== [5/6] lmms-lab-encoder/RealWorldQA (300) ===", flush=True)
        t0 = time.time()
        ds_rw = list(load_dataset("lmms-lab-encoder/RealWorldQA", split="test", token=token).select(range(300)))
        def _eval_rw(row: dict[str, Any]) -> bool:
            p = f"{row['question']}\nPut your final concise answer (or option letter) inside \\boxed{{}}."
            gold = str(row["answer"]).strip()
            pred = query_vision(p, [row.get("image")], max_tokens=512)
            if len(gold) == 1 and gold.upper() in "ABCD":
                return wa.extract_mcq_letter(pred, "ABCD") == gold.upper()
            return grade_short_or_mcq(pred, gold)
        res = wa.run_with_checkpoint(ds_rw, _eval_rw, WORK_ROOT / "ckpt_realworldqa.jsonl", workers=4)
        acc, lo, hi = wa.wilson_ci(sum(res), len(res))
        report["benchmarks"]["RealWorldQA"] = {"correct": sum(res), "total": len(res), "score": acc, "ci95": [lo, hi], "elapsed_s": round(time.time() - t0, 1)}
        save_report(report)
        print(f"  -> RealWorldQA: {sum(res)}/{len(res)} = {acc}% [{lo}, {hi}]", flush=True)
        del ds_rw
        gc.collect()

        # 6. MMStar (300 stratified)
        print("\n=== [6/6] Lin-Chen/MMStar (300 val) ===", flush=True)
        t0 = time.time()
        raw_ms = list(load_dataset("Lin-Chen/MMStar", "val", split="val", token=token))
        ds_ms = wa.stratified_sample(raw_ms, "category", 300, seed=42)
        del raw_ms
        gc.collect()
        def _eval_ms(row: dict[str, Any]) -> bool:
            p = f"{row['question']}\nPut ONLY the final option letter (A/B/C/D) inside \\boxed{{}}."
            return wa.extract_mcq_letter(query_vision(p, [row.get("image")], max_tokens=512), "ABCD") == str(row["answer"]).strip().upper()
        res = wa.run_with_checkpoint(ds_ms, _eval_ms, WORK_ROOT / "ckpt_mmstar.jsonl", workers=4)
        acc, lo, hi = wa.wilson_ci(sum(res), len(res))
        report["benchmarks"]["MMStar"] = {"correct": sum(res), "total": len(res), "score": acc, "ci95": [lo, hi], "elapsed_s": round(time.time() - t0, 1)}
        save_report(report)
        print(f"  -> MMStar: {sum(res)}/{len(res)} = {acc}% [{lo}, {hi}]", flush=True)
        del ds_ms
        gc.collect()
    finally:
        wa.stop_llama_servers(servers)

    print("\n=== WAVE C SUMMARY TABLE ===")
    print("| Benchmark | Lumina-2-9B v2.0 (Q8_0) | Qwen3.5-9B | Qwen3.8-27B |")
    print("|---|---:|---:|---:|")
    for name, data in report["benchmarks"].items():
        ref = QWEN_REF_SCORES.get(name, {})
        q35 = f"{ref['Qwen3.5-9B']:.1f}%" if ref.get("Qwen3.5-9B") is not None else "—"
        q38 = f"{ref['Qwen3.8-27B']:.1f}%" if ref.get("Qwen3.8-27B") is not None else "—"
        print(f"| {name} | **{data['score']:.2f}%** | {q35} | {q38} |")


if __name__ == "__main__":
    main()
