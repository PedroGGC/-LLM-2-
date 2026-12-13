"""Kaggle 2x T4 (32 GB VRAM) End-to-End Runner:
  1. Build llama.cpp for Turing (sm_75, 2x T4)
  2. Download Lennister/Lumina-2-9B-v1.0 -> convert to GGUF (F16, Q8_0, Q6_K, Q5_K_M, Q4_K_M + mmproj)
  3. Upload GGUFs to Lennister/Lumina-2-9B-v1.0-GGUF (private)
  4. Run Multi-GPU NVML Physical Ringue (Lumina-2-9B vs Qwen3.5-9B vs Gemma-4-12B) in F16 / Q8_0 / Q4_K_M
     deleting each rival GGUF after measuring so Kaggle disk never fills up.

Usage inside a Kaggle 2x T4 Notebook (add HF_TOKEN in Kaggle Secrets):
    !git clone https://github.com/PedroGGC/-LLM-2-.git /tmp/llm2
    !python /tmp/llm2/scripts/kaggle_lumina2_gguf_ringue.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lumina2_gguf_harness as harness  # noqa: E402


WORK_ROOT = Path("/tmp/lumina_gguf_work")
OUT_REPORT = Path("/kaggle/working/gguf_ringue_v2_t4x2_report.json")
LUMINA_HF_REPO = os.environ.get("LUMINA_HF_REPO", "Lennister/Lumina-2-9B-v2.0")
LUMINA_GGUF_REPO = os.environ.get("LUMINA_GGUF_REPO", "Lennister/Lumina-2-9B-v2.0-GGUF")
MODEL_PREFIX = os.environ.get("LUMINA_MODEL_PREFIX", "Lumina-2-9B-v2.0")
DEPTHS = [0, 4096, 16384]


def get_hf_token() -> str:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as exc:
        raise RuntimeError(
            "HF_TOKEN not found. Set env HF_TOKEN or add 'HF_TOKEN' in Kaggle Add-ons -> Secrets."
        ) from exc


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def _find_cuda_driver_lib() -> str | None:
    # 1. Ask ldconfig first (works on Kaggle /usr/local/nvidia/lib64, Ubuntu, RHEL, etc.)
    try:
        out = subprocess.check_output(["ldconfig", "-p"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if "libcuda.so" in line and "=>" in line:
                cand = line.split("=>", 1)[1].strip()
                if Path(cand).exists():
                    return cand
    except Exception:
        pass
    # 2. Fallback filesystem scan in standard CUDA/NVIDIA directories
    for root in ("/usr/local/nvidia", "/usr/local/cuda", "/usr/lib", "/usr/lib64"):
        p = Path(root)
        if not p.exists():
            continue
        for match in p.rglob("libcuda.so*"):
            if match.is_file() or match.is_symlink():
                return str(match)
    return None


def build_llama_cpp(llama_dir: Path) -> tuple[Path, Path, Path, Path | None]:
    if not llama_dir.exists():
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)])
    bench_bin = llama_dir / "build" / "bin" / "llama-bench"
    quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
    imatrix_bin = llama_dir / "build" / "bin" / "llama-imatrix"
    if not all(p.is_file() for p in (bench_bin, quant_bin, imatrix_bin)):
        driver_lib = _find_cuda_driver_lib()
        stub_dir = WORK_ROOT / "cuda_stub"
        stub_dir.mkdir(parents=True, exist_ok=True)
        cmake_cmd = [
            "cmake",
            "-B",
            "build",
            "-DGGML_CUDA=ON",
            "-DCMAKE_CUDA_ARCHITECTURES=75",
            "-DGGML_CUDA_FA_ALL_QUANTS=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_SERVER=OFF",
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
            print(f"[CMake] Using CUDA driver library: {driver_lib} (symlink {link_path})", flush=True)
        else:
            print("[CMake] Warning: libcuda.so not found via ldconfig or /usr scan!", flush=True)
        run_cmd(cmake_cmd, cwd=llama_dir)
        # IMPORTANT: never pass bare `-j` (unlimited parallel nvcc/cc1plus OOMs Kaggle 30GB RAM)
        run_cmd(
            [
                "cmake", "--build", "build", "--config", "Release",
                "--target", "llama-bench", "llama-quantize", "llama-imatrix",
                "-j", "3",
            ],
            cwd=llama_dir,
        )

    # Detect non-interactive completion target (llama-completion in modern llama.cpp, fallback llama-cli)
    cli_bin: Path | None = None
    help_targets = subprocess.run(
        ["cmake", "--build", "build", "--target", "help"],
        cwd=str(llama_dir),
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    for cand in ("llama-completion", "llama-cli"):
        if cand in help_targets:
            res = subprocess.run(
                ["cmake", "--build", "build", "--config", "Release", "--target", cand, "-j", "3"],
                cwd=str(llama_dir),
                check=False,
            )
            p = llama_dir / "build" / "bin" / cand
            if res.returncode == 0 and p.is_file():
                cli_bin = p
                print(f"[CMake] Built MTP A/B binary: {cli_bin}", flush=True)
                break
    if cli_bin is None:
        print("[CMake] Warning: neither llama-completion nor llama-cli available; MTP A/B will be skipped.", flush=True)
    return bench_bin, quant_bin, imatrix_bin, cli_bin


def build_imatrix_calibration_file(out_path: Path, token: str) -> Path:
    """Create a balanced PT-BR + EN + Math + Code calibration corpus for llama-imatrix."""
    chunks: list[str] = [
        "Explique a diferença entre atenção padrão O(N^2) e recorrência linear Gated DeltaNet O(N) em modelos híbridos.\n"
        "Em arquiteturas híbridas 3:1, três blocos de recorrência linear comprimem o histórico em um estado de tamanho fixo, "
        "enquanto a quarta camada usa atenção completa com KV-cache enxuto para recuperação literal exata.\n",
        "def binary_search(arr: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        if arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n",
        "Theorem: For any positive real numbers a, b, (a + b) / 2 >= sqrt(a * b), with equality iff a = b.\n"
        "Proof: (sqrt(a) - sqrt(b))^2 >= 0 => a - 2*sqrt(ab) + b >= 0 => (a + b)/2 >= sqrt(ab). QED.\n",
    ]
    try:
        from datasets import load_dataset

        for ds_id, cfg, split, col, lim in [
            ("openai/gsm8k", "main", "train", "question", 80),
            ("Guilherme34/uncensor-ptbr", None, "train", None, 80),
        ]:
            try:
                ds = load_dataset(ds_id, cfg, split=split, streaming=True, token=token)
                for i, row in enumerate(ds):
                    if i >= lim:
                        break
                    if col and row.get(col):
                        chunks.append(str(row[col]) + "\n" + str(row.get("answer", "")) + "\n")
                    else:
                        text = " ".join(str(v) for v in row.values() if isinstance(v, str) and len(v) > 20)
                        if text:
                            chunks.append(text[:1200] + "\n")
            except Exception as exc:
                print(f"[imatrix] Skipping {ds_id}: {exc}", flush=True)
    except Exception:
        pass
    # Ensure enough text for >= 48 chunks of 512 tokens
    corpus = "\n\n".join(chunks)
    while len(corpus) < 120_000:
        corpus = corpus + "\n\n" + "\n\n".join(chunks[:3])
    out_path.write_text(corpus[:240_000], encoding="utf-8")
    return out_path


def find_hf_gguf_file(api: object, repo_id: str, patterns: list[str], min_gib: float = 2.0) -> str | None:
    """Find main model GGUF matching patterns, skipping small auxiliary/mmproj shards (< min_gib)."""
    info = api.model_info(repo_id=repo_id, files_metadata=True)  # type: ignore[attr-defined]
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
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)

    run_cmd([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=0.30.0", "datasets>=3.0.0", "pynvml", "gguf", "sentencepiece", "protobuf"])

    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    token = get_hf_token()
    api = HfApi(token=token)

    llama_dir = WORK_ROOT / "llama.cpp"
    bench_bin, _, imatrix_bin, cli_bin = build_llama_cpp(llama_dir)

    # 1. Download Lumina-2-9B v2.0 HF weights (INCLUDING mtp_head.safetensors + index!)
    lumina_hf_dir = WORK_ROOT / "lumina_hf"
    lumina_gguf_dir = WORK_ROOT / "lumina_gguf"
    print(f"\n=== [1/4] Downloading {LUMINA_HF_REPO} (with native MTP weights) ===", flush=True)
    snapshot_download(
        repo_id=LUMINA_HF_REPO,
        local_dir=str(lumina_hf_dir),
        token=token,
        ignore_patterns=["*.json.tmp", "engram_v2.safetensors", "mla_compressors_c512.safetensors"],
    )

    print(f"\n=== [2/4] Converting {MODEL_PREFIX} -> F16 (with MTP) + mmproj + imatrix ===", flush=True)
    base_only = harness.convert_and_quantize_lumina(
        hf_dir=str(lumina_hf_dir),
        llama_cpp_dir=str(llama_dir),
        out_dir=str(lumina_gguf_dir),
        quants=["F16"],
        base_outtype="f16",
        model_prefix=MODEL_PREFIX,
        include_mtp=True,
        min_base_gib=12.0,
    )
    # Free HF safetensors immediately to keep Kaggle disk clean
    shutil.rmtree(lumina_hf_dir, ignore_errors=True)

    # Compute importance matrix (imatrix) from PT-BR + Math + Code calibration text
    calib_file = build_imatrix_calibration_file(WORK_ROOT / "imatrix_calib.txt", token=token)
    imatrix_path = lumina_gguf_dir / f"{MODEL_PREFIX}.imatrix"
    print(f"[imatrix] Computing importance matrix -> {imatrix_path}", flush=True)
    im_res = subprocess.run(
        [
            str(imatrix_bin),
            "-m", base_only["F16"],
            "-f", str(calib_file),
            "-o", str(imatrix_path),
            "-ngl", "999",
            "-fa", "on",
            "-c", "512",
            "--chunks", "32",
        ],
        check=False,
    )
    use_imatrix = str(imatrix_path) if im_res.returncode == 0 and imatrix_path.is_file() else None
    if not use_imatrix:
        print(f"[Warn] llama-imatrix exited rc={im_res.returncode}; proceeding without imatrix.", flush=True)

    lumina_ggufs = harness.convert_and_quantize_lumina(
        hf_dir=str(lumina_hf_dir),
        llama_cpp_dir=str(llama_dir),
        out_dir=str(lumina_gguf_dir),
        quants=["F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ3_M"],
        base_outtype="f16",
        model_prefix=MODEL_PREFIX,
        include_mtp=True,
        imatrix_path=use_imatrix,
    )

    # Upload GGUFs + mmproj + imatrix to private HF repo
    api.create_repo(repo_id=LUMINA_GGUF_REPO, repo_type="model", private=True, exist_ok=True)
    print(f"[HF Upload] Uploading GGUFs -> https://huggingface.co/{LUMINA_GGUF_REPO} (private=True)", flush=True)
    api.upload_folder(
        folder_path=str(lumina_gguf_dir),
        repo_id=LUMINA_GGUF_REPO,
        repo_type="model",
        commit_message=f"Upload {MODEL_PREFIX} GGUF (F16, Q8_0, Q6_K, Q5_K_M, Q4_K_M, IQ3_M + mmproj + MTP + imatrix)",
    )

    # 3. MTP Speculative Decoding A/B Benchmark (MTP ON vs MTP OFF with NVML)
    print("\n=== [3/4] Running MTP ON vs MTP OFF Physical A/B (NVML) ===", flush=True)
    mtp_ab_results: list[dict[str, object]] = []
    if cli_bin is not None:
        for q in ["Q8_0", "Q4_K_M"]:
            for mtp_on in (False, True):
                res = harness.run_mtp_ab_bench(
                    llama_cli_bin=str(cli_bin),
                    model_label=MODEL_PREFIX,
                    quant=q,
                    gguf_path=lumina_ggufs[q],
                    mtp_enabled=mtp_on,
                    n_predict=256,
                    draft_n_max=6,
                )
                mtp_ab_results.append(res)
                print(
                    f"  [MTP A/B] {q} mtp={mtp_on}: tg={res.get('tg_tok_s')} tok/s | "
                    f"accept={res.get('mtp_accept_pct')}% | mJ/tok={res.get('mj_per_tok')} | skip={res.get('skipped_reason')}",
                    flush=True,
                )
    else:
        print("  [Skip] No llama-completion / llama-cli binary available.", flush=True)

    # 4. Run Unified Physical Ringue (Multi-GPU NVML on 2x T4)
    print("\n=== [4/4] Running Unified Physical Ringue (llama-bench + Multi-GPU NVML) ===", flush=True)
    entries: list[harness.BenchEntry] = []
    meta = {
        "hardware": "Kaggle 2x T4 (sm_75, 32 GiB VRAM)",
        "depths": DEPTHS,
        "lumina_gguf_repo": LUMINA_GGUF_REPO,
        "imatrix_used": bool(use_imatrix),
        "mtp_ab_results": mtp_ab_results,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    for quant in ["F16", "Q8_0", "Q5_K_M", "Q4_K_M", "IQ3_M"]:
        gguf_path = lumina_ggufs[quant]
        for depth in DEPTHS:
            e = harness.run_single_llama_bench(
                llama_bench_bin=str(bench_bin),
                model_label=MODEL_PREFIX,
                quant=quant,
                gguf_path=gguf_path,
                context_depth=depth,
                repetitions=3,
            )
            entries.append(e)
            harness.save_incremental_report(OUT_REPORT, entries, meta)
            print(f"  {MODEL_PREFIX} {quant} d={depth}: tg={e.tg_tok_s} tok/s | VRAM={e.peak_vram_gib} GiB | W={e.avg_watts} | mJ/tok={e.mj_per_tok}", flush=True)
        Path(gguf_path).unlink(missing_ok=True)
    shutil.rmtree(lumina_gguf_dir, ignore_errors=True)

    # Rivals: only measure Gemma-4-12B-it Q8_0 (Qwen3.5-9B F16/Q8/Q4 & Gemma Q4 already verified on 2x T4 in Campaign 020)
    rival_specs = [
        ("Gemma-4-12B-it", "unsloth/gemma-4-12b-it-GGUF", "Q8_0", ["Q8_0.gguf"]),
    ]

    rival_cache = WORK_ROOT / "rivals"
    rival_cache.mkdir(parents=True, exist_ok=True)
    for label, repo_id, quant, patterns in rival_specs:
        fname = find_hf_gguf_file(api, repo_id, patterns)
        if not fname:
            print(f"  [Skip] No matching GGUF in {repo_id} for {patterns}", flush=True)
            continue
        local_gguf = Path(hf_hub_download(repo_id=repo_id, filename=fname, local_dir=str(rival_cache), token=token))
        try:
            for depth in DEPTHS:
                e = harness.run_single_llama_bench(
                    llama_bench_bin=str(bench_bin),
                    model_label=label,
                    quant=quant,
                    gguf_path=str(local_gguf),
                    context_depth=depth,
                    repetitions=3,
                )
                entries.append(e)
                harness.save_incremental_report(OUT_REPORT, entries, meta)
                print(f"  {label} {quant} d={depth}: tg={e.tg_tok_s} tok/s | VRAM={e.peak_vram_gib} GiB | W={e.avg_watts} | mJ/tok={e.mj_per_tok}", flush=True)
        finally:
            local_gguf.unlink(missing_ok=True)
            shutil.rmtree(rival_cache / ".cache", ignore_errors=True)

    print("\n=== FINAL PHYSICAL RINGUE TABLE (Kaggle 2x T4) ===")
    print(harness.format_markdown_table(entries))
    print(f"\nSaved full JSON report to: {OUT_REPORT}")


if __name__ == "__main__":
    main()
