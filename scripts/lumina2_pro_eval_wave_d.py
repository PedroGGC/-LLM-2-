"""Professional Benchmark Suite — Wave D (Vision OCR, Docs & Hallucination) on Kaggle 2x T4.

Evaluates Lumina-2-9B-v2.0-Q8_0.gguf + mmproj-Lumina-2-9B-v2.0-F16.gguf via llama-server (-ngl 999 -c 8192 -np 2) on 5 benchmarks:
  1. echo840/OCRBench                  (test, 300 stratified across question_type)
  2. lmms-lab-encoder/ai2d             (test, 300)
  3. lmms-lab-encoder/HallusionBench   (image split, 200)
  4. allenai/olmOCR-bench              (150 PDF-page assertions rendered via pypdfium2)
  5. llamaindex/ExtractBench           (short split, 60 PDF -> structured JSON extraction)

Saves incremental JSON after every benchmark to /kaggle/working/lumina2_pro_eval_wave_d.json.
"""

from __future__ import annotations

import gc
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lumina2_pro_eval_wave_a as wa  # noqa: E402
import lumina2_pro_eval_wave_c as wc  # noqa: E402

WORK_ROOT = Path("/tmp/lumina_pro_eval_d")
OUT_REPORT = Path("/kaggle/working/lumina2_pro_eval_wave_d.json")
GGUF_REPO = os.environ.get("LUMINA_GGUF_REPO", "Lennister/Lumina-2-9B-v2.0-GGUF")
GGUF_FILE = os.environ.get("LUMINA_GGUF_FILE", "Lumina-2-9B-v2.0-Q8_0.gguf")
MMPROJ_FILE = os.environ.get("LUMINA_MMPROJ_FILE", "mmproj-Lumina-2-9B-v2.0-F16.gguf")
USE_MTP = os.environ.get("LUMINA_USE_MTP", "0").lower() in ("1", "true", "yes")

QWEN_REF_SCORES: dict[str, dict[str, float | None]] = {
    "OCRBench": {"Qwen3.5-9B": 89.2, "Qwen3.8-27B": None},
    "AI2D": {"Qwen3.5-9B": 90.2, "Qwen3.8-27B": None},
    "HallusionBench": {"Qwen3.5-9B": 69.3, "Qwen3.8-27B": None},
    "olmOCR-bench": {"Qwen3.5-9B": None, "Qwen3.8-27B": None},
    "ExtractBench-short": {"Qwen3.5-9B": None, "Qwen3.8-27B": None},
}


def grade_ocrbench(pred: str, answers: list[str] | str) -> bool:
    """Official OCRBench substring match (case-insensitive, whitespace-normalized)."""
    body = re.sub(r"\s+", " ", (wa.strip_thinking(pred) or pred or "").lower()).strip()
    gold_list = answers if isinstance(answers, list) else [str(answers)]
    for g in gold_list:
        g_norm = re.sub(r"\s+", " ", str(g).lower()).strip()
        if g_norm and g_norm in body:
            return True
    return False


def grade_yes_no(pred: str, gt_is_yes: bool) -> bool:
    body = (wa.strip_thinking(pred) or pred or "").strip().lower()
    m = re.findall(r"\b(yes|no)\b", body)
    if not m:
        return False
    return (m[-1] == "yes") == gt_is_yes


def grade_olmocr_row(ocr_md: str, row: dict[str, Any]) -> bool:
    """Check olmOCR-bench assertion (present/absent/math substring match)."""
    norm_md = re.sub(r"\s+", " ", (wa.strip_thinking(ocr_md) or ocr_md or "")).strip().lower()
    t = str(row.get("type", "")).lower()
    text_target = str(row.get("text") or row.get("math") or "").strip()
    if not text_target:
        return False
    norm_t = re.sub(r"\s+", " ", text_target).strip().lower()
    if t == "absent":
        return norm_t not in norm_md
    if t == "math":
        # Strip spaces for LaTeX math robustness
        return norm_t.replace(" ", "") in norm_md.replace(" ", "")
    return norm_t in norm_md


def _flatten_json(obj: Any, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(_flatten_json(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        out[prefix] = json.dumps(obj, sort_keys=True, ensure_ascii=False).lower()
    else:
        out[prefix] = str(obj).strip().lower()
    return out


def grade_extractbench_json(pred: str, expected_json_str: str) -> tuple[int, int]:
    """Return (matched_leaf_fields, total_leaf_fields) for ExtractBench JSON output."""
    try:
        gold = json.loads(expected_json_str) if isinstance(expected_json_str, str) else expected_json_str
    except Exception:
        return 0, 0
    gold_flat = _flatten_json(gold)
    if not gold_flat:
        return 0, 0
    body = wa.strip_thinking(pred) or pred or ""
    m = re.search(r"\{.*\}", body, flags=re.DOTALL)
    pred_flat: dict[str, str] = {}
    if m:
        try:
            pred_flat = _flatten_json(json.loads(m.group(0)))
        except Exception:
            pass
    hits = sum(1 for k, gv in gold_flat.items() if pred_flat.get(k) == gv)
    return hits, len(gold_flat)


def build_extractbench_response_format(schema_raw: Any) -> dict[str, Any]:
    """Parse ExtractBench data_schema into a llama-server GBNF response_format (json_schema -> json_object fallback)."""
    schema_obj: Any = schema_raw
    if isinstance(schema_raw, str):
        try:
            schema_obj = json.loads(schema_raw)
        except Exception:
            return {"type": "json_object"}
    if isinstance(schema_obj, dict) and ("properties" in schema_obj or "type" in schema_obj):
        return {
            "type": "json_schema",
            "json_schema": {"name": "extract_bench", "schema": schema_obj},
        }
    return {"type": "json_object"}


def load_olmocr_rows(
    splits: list[str],
    per_split: int = 30,
    token: str | None = None,
    cache_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Load allenai/olmOCR-bench JSONL assertions directly via hf_hub_download (avoids datasets schema conflicts)."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=token)
    repo_files = [
        f for f in api.list_repo_files("allenai/olmOCR-bench", repo_type="dataset")
        if f.endswith(".jsonl")
    ]
    rows: list[dict[str, Any]] = []
    for sp in splits:
        match = next((f for f in repo_files if Path(f).stem == sp), None)
        if not match:
            match = next((f for f in repo_files if sp in f), None)
        if not match:
            print(f"  [Warn] olmOCR JSONL not found for split '{sp}' in {repo_files[:10]}", flush=True)
            continue
        local_jsonl = hf_hub_download(
            "allenai/olmOCR-bench",
            match,
            repo_type="dataset",
            local_dir=str(cache_dir) if cache_dir else None,
            token=token,
        )
        count = 0
        for line in Path(local_jsonl).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                rec["_split"] = sp
                rows.append(rec)
                count += 1
                if count >= per_split:
                    break
            except Exception:
                continue
    return rows


def render_pdf_pages(pdf_path: str, max_pages: int = 2, scale: float = 1.8) -> list[Any]:
    import pypdfium2 as pdfium  # type: ignore

    doc = pdfium.PdfDocument(pdf_path)
    imgs: list[Any] = []
    for i in range(min(len(doc), max_pages)):
        imgs.append(doc[i].render(scale=scale).to_pil())
    doc.close()
    return imgs


def save_report(report: dict[str, Any]) -> None:
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_REPORT.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(OUT_REPORT)


def main() -> None:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=0.30.0", "datasets>=3.0.0", "pillow", "pypdfium2"],
        check=True,
    )
    from datasets import load_dataset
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
        server_bin, gguf_path, WORK_ROOT / "server_vision_d.log", ctx_size=8192, n_parallel_per_gpu=2, mmproj_path=mmproj_path, use_mtp=USE_MTP
    )
    report: dict[str, Any] = {
        "model": f"{GGUF_REPO}/{GGUF_FILE} + {MMPROJ_FILE}",
        "hardware": f"Kaggle 2x Tesla T4 (Q8_0 + mmproj-F16, mtp={USE_MTP})",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmarks": {},
    }
    save_report(report)

    try:
        # 1. echo840/OCRBench (300 stratified)
        print("\n=== [1/5] echo840/OCRBench (300) ===", flush=True)
        t0 = time.time()
        raw_ocr = list(load_dataset("echo840/OCRBench", split="test", token=token))
        ds_ocr = wa.stratified_sample(raw_ocr, "question_type", 300, seed=42)
        del raw_ocr
        gc.collect()
        def _eval_ocr(row: dict[str, Any]) -> bool:
            p = f"{row['question']}\nAnswer concisely with the exact text/value from the image."
            return grade_ocrbench(wc.query_vision(p, [row.get("image")], max_tokens=256), row["answer"])
        res = wa.run_with_checkpoint(ds_ocr, _eval_ocr, WORK_ROOT / "ckpt_ocrbench.jsonl", workers=4)
        acc, lo, hi = wa.wilson_ci(sum(res), len(res))
        report["benchmarks"]["OCRBench"] = {"correct": sum(res), "total": len(res), "score": acc, "ci95": [lo, hi], "elapsed_s": round(time.time() - t0, 1)}
        save_report(report)
        print(f"  -> OCRBench: {sum(res)}/{len(res)} = {acc}% [{lo}, {hi}]", flush=True)
        del ds_ocr
        gc.collect()

        # 2. lmms-lab-encoder/ai2d (300)
        print("\n=== [2/5] lmms-lab-encoder/ai2d (300) ===", flush=True)
        t0 = time.time()
        ds_ai2d = list(load_dataset("lmms-lab-encoder/ai2d", split="test", token=token).select(range(300)))
        def _eval_ai2d(row: dict[str, Any]) -> bool:
            opts = wc.parse_options_list(row.get("options"))
            p, letters = wc.format_mcq_prompt(str(row["question"]), opts)
            ans_raw = str(row["answer"]).strip()
            gold = letters[int(ans_raw)] if ans_raw.isdigit() and int(ans_raw) < len(letters) else ans_raw.upper()
            return wa.extract_mcq_letter(wc.query_vision(p, [row.get("image")], max_tokens=512), letters) == gold
        res = wa.run_with_checkpoint(ds_ai2d, _eval_ai2d, WORK_ROOT / "ckpt_ai2d.jsonl", workers=4)
        acc, lo, hi = wa.wilson_ci(sum(res), len(res))
        report["benchmarks"]["AI2D"] = {"correct": sum(res), "total": len(res), "score": acc, "ci95": [lo, hi], "elapsed_s": round(time.time() - t0, 1)}
        save_report(report)
        print(f"  -> AI2D: {sum(res)}/{len(res)} = {acc}% [{lo}, {hi}]", flush=True)
        del ds_ai2d
        gc.collect()

        # 3. lmms-lab-encoder/HallusionBench (200 image split)
        print("\n=== [3/5] lmms-lab-encoder/HallusionBench (200) ===", flush=True)
        t0 = time.time()
        raw_hal = list(load_dataset("lmms-lab-encoder/HallusionBench", split="image", token=token))
        ds_hal = wa.stratified_sample(raw_hal, "category", 200, seed=42)
        del raw_hal
        gc.collect()
        def _eval_hal(row: dict[str, Any]) -> bool:
            p = f"{row['question']}\nAnswer with ONLY Yes or No."
            return grade_yes_no(wc.query_vision(p, [row.get("image")], max_tokens=128), str(row["gt_answer"]).strip() == "1")
        res = wa.run_with_checkpoint(ds_hal, _eval_hal, WORK_ROOT / "ckpt_hallusion.jsonl", workers=4)
        acc, lo, hi = wa.wilson_ci(sum(res), len(res))
        report["benchmarks"]["HallusionBench"] = {"correct": sum(res), "total": len(res), "score": acc, "ci95": [lo, hi], "elapsed_s": round(time.time() - t0, 1)}
        save_report(report)
        print(f"  -> HallusionBench: {sum(res)}/{len(res)} = {acc}% [{lo}, {hi}]", flush=True)
        del ds_hal
        gc.collect()

        # 4. allenai/olmOCR-bench (150 assertions across splits, direct JSONL + PDF via pypdfium2)
        print("\n=== [4/5] allenai/olmOCR-bench (150) ===", flush=True)
        t0 = time.time()
        olm_splits = ["arxiv_math", "headers_footers", "long_tiny_text", "multi_column", "old_scans"]
        olm_rows = load_olmocr_rows(olm_splits, per_split=30, token=token, cache_dir=WORK_ROOT / "olm_jsonl")
        ocr_cache: dict[tuple[str, int], str] = {}
        olm_hits = 0
        for row in olm_rows:
            pdf_rel = str(row["pdf"])
            if not pdf_rel.startswith("bench_data/"):
                pdf_rel = f"bench_data/pdfs/{pdf_rel}"
            page_idx = max(0, int(row.get("page", 1)) - 1)
            cache_key = (pdf_rel, page_idx)
            if cache_key not in ocr_cache:
                try:
                    local_pdf = hf_hub_download("allenai/olmOCR-bench", pdf_rel, repo_type="dataset", local_dir=str(WORK_ROOT / "olm_pdfs"), token=token)
                    import pypdfium2 as pdfium  # type: ignore

                    doc = pdfium.PdfDocument(local_pdf)
                    im = doc[min(page_idx, len(doc) - 1)].render(scale=1.8).to_pil()
                    doc.close()
                    ocr_cache[cache_key] = wc.query_vision(
                        "Transcribe this document page accurately into clean Markdown with LaTeX for math equations.",
                        [im],
                        max_tokens=2048,
                        chat_template_kwargs={"enable_thinking": False},
                    )
                except Exception:
                    ocr_cache[cache_key] = ""
            if grade_olmocr_row(ocr_cache[cache_key], row):
                olm_hits += 1
        acc, lo, hi = wa.wilson_ci(olm_hits, len(olm_rows))
        report["benchmarks"]["olmOCR-bench"] = {"correct": olm_hits, "total": len(olm_rows), "score": acc, "ci95": [lo, hi], "elapsed_s": round(time.time() - t0, 1)}
        save_report(report)
        print(f"  -> olmOCR-bench: {olm_hits}/{len(olm_rows)} = {acc}% [{lo}, {hi}]", flush=True)

        # 5. llamaindex/ExtractBench (short split, 60 PDFs -> structured JSON with GBNF response_format)
        print("\n=== [5/5] llamaindex/ExtractBench (60 short, GBNF) ===", flush=True)
        t0 = time.time()
        ds_ext = list(load_dataset("llamaindex/ExtractBench", "extract-bench", split="short", token=token))[:60]
        tot_hits, tot_fields = 0, 0
        for row in ds_ext:
            try:
                local_pdf = hf_hub_download("llamaindex/ExtractBench", str(row["pdf"]), repo_type="dataset", local_dir=str(WORK_ROOT / "ext_pdfs"), token=token)
                imgs = render_pdf_pages(local_pdf, max_pages=2, scale=1.6)
                p = (
                    "Extract the requested fields from the document image(s) and return ONLY a valid JSON object matching this schema:\n"
                    f"{str(row['data_schema'])[:3000]}"
                )
                pred = wc.query_vision(
                    p,
                    imgs,
                    max_tokens=1536,
                    response_format=build_extractbench_response_format(row["data_schema"]),
                    chat_template_kwargs={"enable_thinking": False},
                )
                h, n = grade_extractbench_json(pred, str(row["expected_output"]))
                tot_hits += h
                tot_fields += n
            except Exception as exc:
                print(f"  [Warn] ExtractBench item {row.get('id')}: {exc}", flush=True)
        acc, lo, hi = wa.wilson_ci(tot_hits, tot_fields)
        report["benchmarks"]["ExtractBench-short"] = {"correct_fields": tot_hits, "total_fields": tot_fields, "score": acc, "ci95": [lo, hi], "elapsed_s": round(time.time() - t0, 1)}
        save_report(report)
        print(f"  -> ExtractBench-short: {tot_hits}/{tot_fields} fields = {acc}% [{lo}, {hi}]", flush=True)
    finally:
        wa.stop_llama_servers(servers)

    print("\n=== WAVE D SUMMARY TABLE ===")
    print("| Benchmark | Lumina-2-9B v2.0 (Q8_0) | Qwen3.5-9B | Qwen3.8-27B |")
    print("|---|---:|---:|---:|")
    for name, data in report["benchmarks"].items():
        ref = QWEN_REF_SCORES.get(name, {})
        q35 = f"{ref['Qwen3.5-9B']:.1f}%" if ref.get("Qwen3.5-9B") is not None else "—"
        q38 = f"{ref['Qwen3.8-27B']:.1f}%" if ref.get("Qwen3.8-27B") is not None else "—"
        print(f"| {name} | **{data['score']:.2f}%** | {q35} | {q38} |")


if __name__ == "__main__":
    main()
