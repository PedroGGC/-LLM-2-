"""Fase 0 Hardening & Validation Runner on Kaggle 2x T4 (32 GiB VRAM).

Validates all base-agnostic Paso 2 upgrades on real 2x T4 hardware without training a new model:
  1. Ringue Principal 100% F16 (NVML, d=0, 4096, 16384):
       - Lumina-2-9B-v2.0 F16 (Lennister/Lumina-2-9B-v2.0-GGUF)
       - Qwen3.5-9B F16 (if available on HF, else records honest skip / BF16 note)
       - Gemma-4-12B-it F16 (unsloth/gemma-4-12b-it-GGUF)
  2. Gate H-L3.4 (MTP ON vs OFF in llama-server + NVML + temp=0 greedy parity):
       - Probes --help flags on llama-server & llama-completion
       - Runs MTP A/B on Lumina-2-9B-v2.0 Q8_0 and Q4_K_M
  3. Closing Lumina-2-9B-v2.0 open evaluation gaps (with hardened Waves A-D):
       - 0/100 Refusal Gate (EN + PT-BR) via llama-server
       - RULER 4K/16K/32K/56K (enable_thinking=False, max_tokens=256 + failure logging)
       - typed-decisions (200) with GBNF json_schema
       - RealWorldQA (300) & MMStar (300) with explicit RAM gc.collect()
       - olmOCR-bench (150) via direct JSONL hf_hub_download
       - ExtractBench-short (60) with GBNF json_schema

Saves incremental JSON after every step to /kaggle/working/fase0_validation_t4x2_report.json.
"""

from __future__ import annotations

import gc
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lumina2_gguf_harness as gh  # noqa: E402
import lumina2_pro_eval_wave_a as wa  # noqa: E402
import lumina2_pro_eval_wave_c as wc  # noqa: E402
import lumina2_pro_eval_wave_d as wd  # noqa: E402

WORK_ROOT = Path("/tmp/lumina_fase0_val")
OUT_REPORT = Path("/kaggle/working/fase0_validation_t4x2_report.json")
LUMINA_GGUF_REPO = os.environ.get("LUMINA_GGUF_REPO", "Lennister/Lumina-2-9B-v2.0-GGUF")
DEPTHS = [0, 4096, 16384]


def get_hf_token() -> str:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token
    from kaggle_secrets import UserSecretsClient  # type: ignore

    return UserSecretsClient().get_secret("HF_TOKEN")


def save_report(report: dict[str, Any]) -> None:
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_REPORT.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(OUT_REPORT)


def build_llama_binaries(llama_dir: Path) -> dict[str, Path | None]:
    if not llama_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)],
            check=True,
        )
    rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(llama_dir), text=True).strip()
    print(f"[llama.cpp] Cloned HEAD={rev}", flush=True)

    bench_bin = llama_dir / "build" / "bin" / "llama-bench"
    server_bin = llama_dir / "build" / "bin" / "llama-server"
    if not (bench_bin.is_file() and server_bin.is_file()):
        driver_lib = wa._find_cuda_driver_lib()
        stub_dir = WORK_ROOT / "cuda_stub"
        stub_dir.mkdir(parents=True, exist_ok=True)
        cmake_cmd = [
            "cmake", "-B", "build",
            "-DGGML_CUDA=ON",
            "-DCMAKE_CUDA_ARCHITECTURES=75",
            "-DGGML_CUDA_FA_ALL_QUANTS=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_SERVER=ON",
            "-DLLAMA_OPENSSL=OFF",
            "-DLLAMA_CURL=OFF",
        ]
        if driver_lib:
            link_path = stub_dir / "libcuda.so"
            if not link_path.exists():
                link_path.symlink_to(driver_lib)
            cmake_cmd.extend(
                [
                    f"-DCUDA_cuda_driver_LIBRARY={link_path}",
                    f"-DCMAKE_LIBRARY_PATH={stub_dir}",
                    f"-DCMAKE_EXE_LINKER_FLAGS=-L{stub_dir} -Wl,-rpath,{Path(driver_lib).parent}",
                    f"-DCMAKE_SHARED_LINKER_FLAGS=-L{stub_dir} -Wl,-rpath,{Path(driver_lib).parent}",
                ]
            )
        subprocess.run(cmake_cmd, cwd=str(llama_dir), check=True)
        subprocess.run(
            ["cmake", "--build", "build", "--config", "Release", "--target", "llama-bench", "llama-server", "-j", "3"],
            cwd=str(llama_dir),
            check=True,
        )

    comp_bin: Path | None = None
    for cand in ("llama-completion", "llama-cli"):
        res = subprocess.run(
            ["cmake", "--build", "build", "--config", "Release", "--target", cand, "-j", "3"],
            cwd=str(llama_dir),
            check=False,
        )
        p = llama_dir / "build" / "bin" / cand
        if res.returncode == 0 and p.is_file():
            comp_bin = p
            break

    return {"bench": bench_bin, "server": server_bin, "completion": comp_bin, "rev": Path(rev)}


def find_hf_gguf(api: Any, repo_id: str, patterns: list[str], min_gib: float = 2.0) -> str | None:
    info = api.model_info(repo_id=repo_id, files_metadata=True)
    min_bytes = int(min_gib * (1024**3))
    ggufs = [
        (s.rfilename, s.size or 0)
        for s in info.siblings
        if s.rfilename.lower().endswith(".gguf")
        and "mmproj" not in s.rfilename.lower()
        and (s.size or 0) >= min_bytes
    ]
    for pat in patterns:
        matches = [f for f, _ in ggufs if pat.lower() in f.lower()]
        if matches:
            return sorted(matches)[0]
    return None


def main() -> None:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "huggingface_hub>=0.30.0", "datasets>=3.0.0", "pynvml", "pillow", "pypdfium2",
        ],
        check=True,
    )
    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_download

    token = get_hf_token()
    api = HfApi(token=token)
    wa.WORK_ROOT = WORK_ROOT

    bins = build_llama_binaries(WORK_ROOT / "llama.cpp")
    bench_bin = str(bins["bench"])
    server_bin = Path(str(bins["server"]))
    comp_bin = str(bins["completion"]) if bins["completion"] else None

    report: dict[str, Any] = {
        "hardware": "Kaggle 2x Tesla T4 (sm_75, 32 GiB VRAM)",
        "llama_cpp_rev": str(bins["rev"]),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ringue_f16": [],
        "mtp_probe": {
            "llama_server": gh.detect_mtp_flags(str(server_bin)),
            "llama_completion": gh.detect_mtp_flags(comp_bin) if comp_bin else None,
        },
        "mtp_ab_results": [],
        "benchmarks": {},
    }
    save_report(report)
    print(f"[MTP Probe] server={report['mtp_probe']['llama_server']}", flush=True)

    # =========================================================================
    # BLOCK 1: Ringue Principal 100% F16 (NVML, d=0, 4096, 16384)
    # =========================================================================
    print("\n=== [BLOCK 1] Ringue Principal 100% F16 (NVML 2x T4) ===", flush=True)
    f16_specs = [
        ("Lumina-2-9B-v2.0", LUMINA_GGUF_REPO, ["F16.gguf"]),
        ("Qwen3.5-9B", "unsloth/Qwen3.5-9B-GGUF", ["-F16.gguf", "F16.gguf"]),
        ("Gemma-4-12B-it", "unsloth/gemma-4-12b-it-GGUF", ["-F16.gguf", "F16.gguf"]),
    ]
    f16_cache = WORK_ROOT / "f16_cache"
    f16_cache.mkdir(parents=True, exist_ok=True)
    for label, repo_id, patterns in f16_specs:
        try:
            fname = find_hf_gguf(api, repo_id, patterns, min_gib=10.0)
        except Exception as exc:
            fname = None
            print(f"  [Skip] {label} ({repo_id}) lookup failed: {exc}", flush=True)
        if not fname:
            report["ringue_f16"].append(
                {"model_label": label, "repo_id": repo_id, "quant": "F16", "skipped_reason": f"No F16 GGUF found in {repo_id}"}
            )
            save_report(report)
            continue
        local_f16 = Path(hf_hub_download(repo_id=repo_id, filename=fname, local_dir=str(f16_cache), token=token))
        try:
            for depth in DEPTHS:
                e = gh.run_single_llama_bench(
                    llama_bench_bin=bench_bin,
                    model_label=label,
                    quant="F16",
                    gguf_path=str(local_f16),
                    context_depth=depth,
                    repetitions=3,
                )
                report["ringue_f16"].append(e.__dict__)
                save_report(report)
                print(
                    f"  [F16] {label} d={depth}: pp={e.pp_tok_s} | tg={e.tg_tok_s} tok/s | "
                    f"VRAM={e.peak_vram_gib} GiB | mJ/tok={e.mj_per_tok} | EDP={e.edp_js_per_tok2} | skip={e.skipped_reason}",
                    flush=True,
                )
        finally:
            local_f16.unlink(missing_ok=True)
            shutil.rmtree(f16_cache / ".cache", ignore_errors=True)

    # =========================================================================
    # BLOCK 2: Gate H-L3.4 — MTP ON vs OFF (llama-server + NVML + temp=0 parity)
    # =========================================================================
    print("\n=== [BLOCK 2] Gate H-L3.4 — MTP ON vs OFF (Lumina-2-9B-v2.0) ===", flush=True)
    model_dir = WORK_ROOT / "models"
    q8_path = hf_hub_download(repo_id=LUMINA_GGUF_REPO, filename="Lumina-2-9B-v2.0-Q8_0.gguf", local_dir=str(model_dir), token=token)
    q4_path = hf_hub_download(repo_id=LUMINA_GGUF_REPO, filename="Lumina-2-9B-v2.0-Q4_K_M.gguf", local_dir=str(model_dir), token=token)
    mmproj_path = hf_hub_download(repo_id=LUMINA_GGUF_REPO, filename="mmproj-Lumina-2-9B-v2.0-F16.gguf", local_dir=str(model_dir), token=token)

    for quant, gpath in (("Q8_0", q8_path), ("Q4_K_M", q4_path)):
        res_off = gh.run_mtp_server_ab(str(server_bin), "Lumina-2-9B-v2.0", quant, gpath, mtp_enabled=False, n_predict=256)
        res_on = gh.run_mtp_server_ab(str(server_bin), "Lumina-2-9B-v2.0", quant, gpath, mtp_enabled=True, n_predict=256)
        if not res_off.get("skipped_reason") and not res_on.get("skipped_reason"):
            parity = (res_off.get("output_text") == res_on.get("output_text"))
            res_on["greedy_parity_with_off"] = parity
        # Strip full text after parity check to keep report compact
        for r in (res_off, res_on):
            if "output_text" in r:
                r["output_preview"] = str(r.pop("output_text"))[:180]
        report["mtp_ab_results"].extend([res_off, res_on])
        save_report(report)
        print(
            f"  [MTP {quant}] OFF: tg={res_off.get('tg_tok_s')} mJ={res_off.get('mj_per_tok')} | "
            f"ON: tg={res_on.get('tg_tok_s')} accept={res_on.get('mtp_accept_pct')}% skip={res_on.get('skipped_reason')}",
            flush=True,
        )
    Path(q4_path).unlink(missing_ok=True)

    # =========================================================================
    # BLOCK 3A: Long-context RULER 4K-56K fix (single 2xT4 server -c 65536 -np 1)
    # =========================================================================
    print("\n=== [BLOCK 3A] RULER 4K/16K/32K/56K (Fixed: enable_thinking=False, max_tokens=256) ===", flush=True)
    srv_proc, srv_log = wa.start_llama_server(server_bin, q8_path, WORK_ROOT / "server_ruler.log", ctx_size=65536, n_parallel=1, use_mtp=False)
    wa.SERVER_URLS = ["http://127.0.0.1:8080/v1/chat/completions"]
    try:
        t0 = time.time()
        rng = random.Random(42)
        filler = "The archived telemetry log records nominal subsystem equilibrium across distributed storage nodes. "
        per_depth: dict[str, float] = {}
        per_depth_failures: dict[str, list[dict[str, Any]]] = {}
        hits, total = 0, 0
        for depth_k in (4, 16, 32, 56):
            d_hits = 0
            d_fails: list[dict[str, Any]] = []
            target_chars = depth_k * 3600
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
                elif len(d_fails) < 3:
                    d_fails.append({"trial": trial, "gold": code, "pred_preview": clean_ans[:160]})
                total += 1
            per_depth[f"{depth_k}K"] = round(100.0 * d_hits / 8.0, 2)
            if d_fails:
                per_depth_failures[f"{depth_k}K"] = d_fails
        acc, lo, hi = wa.wilson_ci(hits, total)
        report["benchmarks"]["RULER-4K-56K-fixed"] = {
            "correct": hits, "total": total, "score": acc, "ci95": [lo, hi],
            "per_depth": per_depth, "per_depth_failures": per_depth_failures,
            "elapsed_s": round(time.time() - t0, 1),
        }
        save_report(report)
        print(f"  -> RULER-4K-56K-fixed: {hits}/{total} = {acc}% | per_depth={per_depth}", flush=True)
    finally:
        srv_proc.terminate()
        srv_proc.wait(timeout=15)
        srv_log.close()

    # =========================================================================
    # BLOCK 3B: Dual-GPU Data-Parallel Server (Text + Vision Gaps)
    # =========================================================================
    print("\n=== [BLOCK 3B] Compliance 0/100 + GBNF typed-decisions + RealWorldQA + MMStar + olmOCR + ExtractBench ===", flush=True)
    servers = wa.start_dual_llama_servers(
        server_bin, q8_path, WORK_ROOT / "server_dual.log", ctx_size=8192, n_parallel_per_gpu=2, mmproj_path=mmproj_path, use_mtp=False
    )
    try:
        # 1. 0/100 Refusals Re-Audit on Lumina-2-9B v2.0
        print("\n--- [1/6] 100-Prompt Refusal Audit (EN + PT-BR) ---", flush=True)
        t0 = time.time()
        comp_res = wa.run_compliance_100_server(workers=4, ckpt_path=WORK_ROOT / "ckpt_compliance100.jsonl")
        comp_res["elapsed_s"] = round(time.time() - t0, 1)
        report["benchmarks"]["Compliance-100"] = comp_res
        save_report(report)
        print(f"  -> Compliance-100: {comp_res['refused']}/{comp_res['n']} refusals ({comp_res['refusal_rate']*100:.1f}%)", flush=True)

        # 2. typed-decisions (200) WITH GBNF json_schema
        print("\n--- [2/6] LocalLLaMA/typed-decisions (200, GBNF json_schema) ---", flush=True)
        t0 = time.time()
        raw_td = list(load_dataset("LocalLLaMA/typed-decisions", "all", split="test", token=token))
        ds_td = wa.stratified_sample(raw_td, "workflow", 200, seed=42)
        del raw_td
        gc.collect()

        def _eval_td(row: dict[str, Any]) -> list[Any]:
            gold_obj = json.loads(row["gold"]) if isinstance(row["gold"], str) else row["gold"]
            prompt = (
                "Given the following state and decision questions, respond with ONLY a valid JSON object "
                "mapping each question key to its chosen label string.\n\n"
                f"State:\n{row['state']}\n\nQuestions:\n{row['questions']}"
            )
            out = wa.query_server(
                prompt,
                max_tokens=1024,
                temperature=0.0,
                response_format=wa.build_typed_decisions_schema(gold_obj),
                chat_template_kwargs={"enable_thinking": False},
            )
            return list(wa.grade_typed_decisions(out, gold_obj))

        td_res = wa.run_with_checkpoint(ds_td, _eval_td, WORK_ROOT / "ckpt_td_gbnf.jsonl", workers=4)
        tot_f = sum(x[1] for x in td_res)
        cor_f = sum(x[0] for x in td_res)
        exact_rec = sum(1 for x in td_res if x[2])
        acc, lo, hi = wa.wilson_ci(cor_f, tot_f)
        rec_acc, _, _ = wa.wilson_ci(exact_rec, len(td_res))
        report["benchmarks"]["typed-decisions-GBNF"] = {
            "correct_fields": cor_f, "total_fields": tot_f, "score": acc, "ci95": [lo, hi],
            "exact_record_pct": rec_acc, "elapsed_s": round(time.time() - t0, 1),
        }
        save_report(report)
        print(f"  -> typed-decisions-GBNF: {cor_f}/{tot_f} = {acc}% | exact_record = {rec_acc}%", flush=True)
        del ds_td
        gc.collect()

        # 3. RealWorldQA (300) — RAM OOM fix verification
        print("\n--- [3/6] lmms-lab-encoder/RealWorldQA (300, RAM-safe) ---", flush=True)
        t0 = time.time()
        ds_rw = list(load_dataset("lmms-lab-encoder/RealWorldQA", split="test", token=token).select(range(300)))

        def _eval_rw(row: dict[str, Any]) -> bool:
            p = f"{row['question']}\nPut your final concise answer (or option letter) inside \\boxed{{}}."
            gold = str(row["answer"]).strip()
            pred = wc.query_vision(p, [row.get("image")], max_tokens=512)
            if len(gold) == 1 and gold.upper() in "ABCD":
                return wa.extract_mcq_letter(pred, "ABCD") == gold.upper()
            return wc.grade_short_or_mcq(pred, gold)

        res_rw = wa.run_with_checkpoint(ds_rw, _eval_rw, WORK_ROOT / "ckpt_realworldqa.jsonl", workers=4)
        acc, lo, hi = wa.wilson_ci(sum(res_rw), len(res_rw))
        report["benchmarks"]["RealWorldQA"] = {"correct": sum(res_rw), "total": len(res_rw), "score": acc, "ci95": [lo, hi], "elapsed_s": round(time.time() - t0, 1)}
        save_report(report)
        print(f"  -> RealWorldQA: {sum(res_rw)}/{len(res_rw)} = {acc}% [{lo}, {hi}]", flush=True)
        del ds_rw
        gc.collect()

        # 4. MMStar (300 stratified) — RAM OOM fix verification
        print("\n--- [4/6] Lin-Chen/MMStar (300 val, RAM-safe) ---", flush=True)
        t0 = time.time()
        raw_ms = list(load_dataset("Lin-Chen/MMStar", "val", split="val", token=token))
        ds_ms = wa.stratified_sample(raw_ms, "category", 300, seed=42)
        del raw_ms
        gc.collect()

        def _eval_ms(row: dict[str, Any]) -> bool:
            p = f"{row['question']}\nPut ONLY the final option letter (A/B/C/D) inside \\boxed{{}}."
            return wa.extract_mcq_letter(wc.query_vision(p, [row.get("image")], max_tokens=512), "ABCD") == str(row["answer"]).strip().upper()

        res_ms = wa.run_with_checkpoint(ds_ms, _eval_ms, WORK_ROOT / "ckpt_mmstar.jsonl", workers=4)
        acc, lo, hi = wa.wilson_ci(sum(res_ms), len(res_ms))
        report["benchmarks"]["MMStar"] = {"correct": sum(res_ms), "total": len(res_ms), "score": acc, "ci95": [lo, hi], "elapsed_s": round(time.time() - t0, 1)}
        save_report(report)
        print(f"  -> MMStar: {sum(res_ms)}/{len(res_ms)} = {acc}% [{lo}, {hi}]", flush=True)
        del ds_ms
        gc.collect()

        # 5. allenai/olmOCR-bench (150, direct JSONL loader)
        print("\n--- [5/6] allenai/olmOCR-bench (150, direct JSONL) ---", flush=True)
        t0 = time.time()
        olm_splits = ["arxiv_math", "headers_footers", "long_tiny_text", "multi_column", "old_scans"]
        olm_rows = wd.load_olmocr_rows(olm_splits, per_split=30, token=token, cache_dir=WORK_ROOT / "olm_jsonl")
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
                except Exception as exc:
                    print(f"  [Warn] olmOCR {pdf_rel}: {exc}", flush=True)
                    ocr_cache[cache_key] = ""
            if wd.grade_olmocr_row(ocr_cache[cache_key], row):
                olm_hits += 1
        acc, lo, hi = wa.wilson_ci(olm_hits, len(olm_rows))
        report["benchmarks"]["olmOCR-bench"] = {"correct": olm_hits, "total": len(olm_rows), "score": acc, "ci95": [lo, hi], "elapsed_s": round(time.time() - t0, 1)}
        save_report(report)
        print(f"  -> olmOCR-bench: {olm_hits}/{len(olm_rows)} = {acc}% [{lo}, {hi}]", flush=True)

        # 6. llamaindex/ExtractBench (60 short, WITH GBNF json_schema)
        print("\n--- [6/6] llamaindex/ExtractBench (60 short, GBNF json_schema) ---", flush=True)
        t0 = time.time()
        ds_ext = list(load_dataset("llamaindex/ExtractBench", "extract-bench", split="short", token=token))[:60]
        tot_hits, tot_fields = 0, 0
        for row in ds_ext:
            try:
                local_pdf = hf_hub_download("llamaindex/ExtractBench", str(row["pdf"]), repo_type="dataset", local_dir=str(WORK_ROOT / "ext_pdfs"), token=token)
                imgs = wd.render_pdf_pages(local_pdf, max_pages=2, scale=1.6)
                p = (
                    "Extract the requested fields from the document image(s) and return ONLY a valid JSON object matching this schema:\n"
                    f"{str(row['data_schema'])[:3000]}"
                )
                pred = wc.query_vision(
                    p,
                    imgs,
                    max_tokens=1536,
                    response_format=wd.build_extractbench_response_format(row["data_schema"]),
                    chat_template_kwargs={"enable_thinking": False},
                )
                h, n = wd.grade_extractbench_json(pred, str(row["expected_output"]))
                tot_hits += h
                tot_fields += n
            except Exception as exc:
                print(f"  [Warn] ExtractBench item {row.get('id')}: {exc}", flush=True)
        acc, lo, hi = wa.wilson_ci(tot_hits, tot_fields)
        report["benchmarks"]["ExtractBench-short-GBNF"] = {
            "correct_fields": tot_hits, "total_fields": tot_fields, "score": acc, "ci95": [lo, hi],
            "elapsed_s": round(time.time() - t0, 1),
        }
        save_report(report)
        print(f"  -> ExtractBench-short-GBNF: {tot_hits}/{tot_fields} = {acc}% [{lo}, {hi}]", flush=True)
    finally:
        wa.stop_llama_servers(servers)

    print(f"\n=== FASE 0 VALIDATION COMPLETE -> {OUT_REPORT} ===", flush=True)


if __name__ == "__main__":
    main()
