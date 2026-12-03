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
OUT_REPORT = Path("/kaggle/working/gguf_ringue_t4x2_report.json")
LUMINA_HF_REPO = os.environ.get("LUMINA_HF_REPO", "Lennister/Lumina-2-9B-v1.0")
LUMINA_GGUF_REPO = os.environ.get("LUMINA_GGUF_REPO", "Lennister/Lumina-2-9B-v1.0-GGUF")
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


def build_llama_cpp(llama_dir: Path) -> tuple[Path, Path]:
    if not llama_dir.exists():
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)])
    bench_bin = llama_dir / "build" / "bin" / "llama-bench"
    quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
    if not bench_bin.is_file() or not quant_bin.is_file():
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
            ["cmake", "--build", "build", "--config", "Release", "--target", "llama-bench", "llama-quantize", "-j", "2"],
            cwd=llama_dir,
        )
    return bench_bin, quant_bin


def find_hf_gguf_file(api: object, repo_id: str, patterns: list[str]) -> str | None:
    files = api.list_repo_files(repo_id=repo_id, repo_type="model")  # type: ignore[attr-defined]
    ggufs = [f for f in files if f.lower().endswith(".gguf") and "mmproj" not in f.lower()]
    for pat in patterns:
        for f in ggufs:
            if pat.lower() in f.lower():
                return f
    return None


def main() -> None:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)

    run_cmd([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=0.30.0", "pynvml", "gguf", "sentencepiece", "protobuf"])

    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    token = get_hf_token()
    api = HfApi(token=token)

    llama_dir = WORK_ROOT / "llama.cpp"
    bench_bin, _ = build_llama_cpp(llama_dir)

    # 1. Download Lumina-2-9B v1.0 HF weights and convert to GGUF ladder
    lumina_hf_dir = WORK_ROOT / "lumina_hf"
    lumina_gguf_dir = WORK_ROOT / "lumina_gguf"
    print(f"\n=== [1/3] Downloading {LUMINA_HF_REPO} ===", flush=True)
    snapshot_download(
        repo_id=LUMINA_HF_REPO,
        local_dir=str(lumina_hf_dir),
        token=token,
        ignore_patterns=["*.json.tmp", "engram_v2.safetensors", "mla_compressors_c512.safetensors", "mtp_head.safetensors"],
    )

    print("\n=== [2/3] Converting Lumina-2-9B v1.0 -> F16 / Q8_0 / Q6_K / Q5_K_M / Q4_K_M + mmproj ===", flush=True)
    lumina_ggufs = harness.convert_and_quantize_lumina(
        hf_dir=str(lumina_hf_dir),
        llama_cpp_dir=str(llama_dir),
        out_dir=str(lumina_gguf_dir),
        quants=["F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"],
        base_outtype="f16",
    )
    # Free HF safetensors immediately to keep Kaggle disk clean
    shutil.rmtree(lumina_hf_dir, ignore_errors=True)

    # Upload GGUFs to private HF repo for local PC / LM Studio / Ollama / ComfyUI use
    api.create_repo(repo_id=LUMINA_GGUF_REPO, repo_type="model", private=True, exist_ok=True)
    print(f"[HF Upload] Uploading GGUFs -> https://huggingface.co/{LUMINA_GGUF_REPO} (private=True)", flush=True)
    api.upload_folder(
        folder_path=str(lumina_gguf_dir),
        repo_id=LUMINA_GGUF_REPO,
        repo_type="model",
        commit_message="Upload Lumina-2-9B v1.0 GGUF (F16, Q8_0, Q6_K, Q5_K_M, Q4_K_M + mmproj)",
    )

    # 2. Run Unified Physical Ringue (Multi-GPU NVML on 2x T4)
    print("\n=== [3/3] Running Unified Physical Ringue (llama-bench + Multi-GPU NVML) ===", flush=True)
    entries: list[harness.BenchEntry] = []
    meta = {
        "hardware": "Kaggle 2x T4 (sm_75, 32 GiB VRAM)",
        "depths": DEPTHS,
        "lumina_gguf_repo": LUMINA_GGUF_REPO,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    for quant in ["F16", "Q8_0", "Q5_K_M", "Q4_K_M"]:
        gguf_path = lumina_ggufs[quant]
        for depth in DEPTHS:
            e = harness.run_single_llama_bench(
                llama_bench_bin=str(bench_bin),
                model_label="Lumina-2-9B-v1.0",
                quant=quant,
                gguf_path=gguf_path,
                context_depth=depth,
                repetitions=3,
            )
            entries.append(e)
            harness.save_incremental_report(OUT_REPORT, entries, meta)
            print(f"  Lumina-2-9B {quant} d={depth}: tg={e.tg_tok_s} tok/s | VRAM={e.peak_vram_gib} GiB | W={e.avg_watts} | mJ/tok={e.mj_per_tok}", flush=True)
        # Remove local F16/Q8 after benchmarking (already safely on HF!) to keep disk free for rivals
        Path(gguf_path).unlink(missing_ok=True)
    shutil.rmtree(lumina_gguf_dir, ignore_errors=True)

    # Rivals: download one quant at a time, measure, then delete to avoid Kaggle disk exhaustion
    rival_specs = [
        ("Qwen3.5-9B", "unsloth/Qwen3.5-9B-GGUF", "F16", ["F16.gguf", "BF16.gguf"]),
        ("Qwen3.5-9B", "unsloth/Qwen3.5-9B-GGUF", "Q8_0", ["Q8_0.gguf"]),
        ("Qwen3.5-9B", "unsloth/Qwen3.5-9B-GGUF", "Q4_K_M", ["Q4_K_M.gguf"]),
        ("Gemma-4-12B-it", "unsloth/gemma-4-12b-it-GGUF", "Q8_0", ["Q8_0.gguf"]),
        ("Gemma-4-12B-it", "unsloth/gemma-4-12b-it-GGUF", "Q4_K_M", ["Q4_K_M.gguf"]),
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
