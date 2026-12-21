"""Unified GGUF Export + Multi-GPU NVML Physical Ringue Harness (F16 / Q8_0 / Q5_K_M / Q4_K_M).

Designed for Kaggle 2x T4 (32 GB VRAM) and Colab L4/A100:
  1. Optionally converts a HF checkpoint (e.g. Lumina-2-9B-v1.0) to GGUF (F16, Q8_0, Q5_K_M, Q4_K_M + mmproj).
  2. Benchmarks Lumina-2-9B vs Qwen3.5-9B, Gemma-4-12B, and SenseNova-Loop-9B in the SAME llama-bench
     runtime while sampling real multi-GPU power (W) and peak VRAM (GiB) via NVML.
  3. Saves incremental JSON after every single run so partial results are never lost on timeout.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class BenchEntry:
    model_label: str
    quant: str
    gguf_path: str
    context_depth: int
    pp_tokens: int
    tg_tokens: int
    pp_tok_s: float | None
    tg_tok_s: float | None
    avg_watts: float | None
    peak_vram_gib: float | None
    per_gpu_peak_vram_gib: list[float] | None
    mj_per_tok: float | None
    edp_js_per_tok2: float | None
    file_size_gib: float | None
    skipped_reason: str | None = None


class MultiGPUNVMLSampler:
    """Samples total GPU power (Watts) and peak VRAM (GiB) across all visible CUDA GPUs."""

    def __init__(self, interval_s: float = 0.05) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._watts_samples: list[float] = []
        self._peak_vram_bytes: list[int] = []
        self._available = False
        self._pynvml: Any = None
        self._handles: list[Any] = []

    def start(self) -> None:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            count = pynvml.nvmlDeviceGetCount()
            if count <= 0:
                return
            self._pynvml = pynvml
            self._handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(count)]
            self._peak_vram_bytes = [0] * count
            self._watts_samples = []
            self._available = True
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        except Exception:
            self._available = False

    def _loop(self) -> None:
        while not self._stop.is_set():
            total_w = 0.0
            got_w = False
            for idx, h in enumerate(self._handles):
                try:
                    mw = self._pynvml.nvmlDeviceGetPowerUsage(h)
                    total_w += float(mw) / 1000.0
                    got_w = True
                except Exception:
                    pass
                try:
                    mem = self._pynvml.nvmlDeviceGetMemoryInfo(h)
                    if mem.used > self._peak_vram_bytes[idx]:
                        self._peak_vram_bytes[idx] = int(mem.used)
                except Exception:
                    pass
            if got_w:
                self._watts_samples.append(total_w)
            time.sleep(self.interval_s)

    def stop(self) -> dict[str, Any]:
        if not self._available:
            return {
                "avg_watts": None,
                "peak_vram_gib": None,
                "per_gpu_peak_vram_gib": None,
            }
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        try:
            self._pynvml.nvmlShutdown()
        except Exception:
            pass

        avg_w = round(sum(self._watts_samples) / len(self._watts_samples), 2) if self._watts_samples else None
        per_gpu_gib = [round(b / (1024**3), 3) for b in self._peak_vram_bytes]
        total_gib = round(sum(self._peak_vram_bytes) / (1024**3), 3)
        return {
            "avg_watts": avg_w,
            "peak_vram_gib": total_gib,
            "per_gpu_peak_vram_gib": per_gpu_gib,
        }


def compute_energy_from_throughput(
    tg_tok_s: float | None,
    avg_watts: float | None,
) -> tuple[float | None, float | None]:
    """Compute mJ/tok and EDP (J*s/tok^2); returns (None, None) on CPU or invalid telemetry."""
    if tg_tok_s is None or avg_watts is None or tg_tok_s <= 0.0 or avg_watts <= 0.0:
        return None, None
    j_per_tok = avg_watts / tg_tok_s
    mj_per_tok = round(j_per_tok * 1000.0, 2)
    edp = round(j_per_tok / tg_tok_s, 6)
    return mj_per_tok, edp


def parse_llama_bench_json(raw_stdout: str) -> dict[str, float | None]:
    """Extract pp (prefill) and tg (decode) avg_ts from `llama-bench -o json` output."""
    text = raw_stdout.strip()
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Could not find JSON array in llama-bench output: {text[:240]}")
    rows = json.loads(text[start : end + 1])
    pp_tok_s: float | None = None
    tg_tok_s: float | None = None
    for row in rows:
        n_prompt = int(row.get("n_prompt", 0))
        n_gen = int(row.get("n_gen", 0))
        avg_ts = float(row.get("avg_ts", 0.0))
        if n_prompt > 0 and n_gen == 0:
            pp_tok_s = round(avg_ts, 2)
        elif n_gen > 0 and n_prompt == 0:
            tg_tok_s = round(avg_ts, 2)
    return {"pp_tok_s": pp_tok_s, "tg_tok_s": tg_tok_s}


def run_single_llama_bench(
    llama_bench_bin: str,
    model_label: str,
    quant: str,
    gguf_path: str,
    context_depth: int = 0,
    pp_tokens: int = 512,
    tg_tokens: int = 128,
    n_gpu_layers: int = 999,
    repetitions: int = 3,
    extra_args: list[str] | None = None,
) -> BenchEntry:
    path_obj = Path(gguf_path)
    if not path_obj.is_file():
        return BenchEntry(
            model_label=model_label,
            quant=quant,
            gguf_path=gguf_path,
            context_depth=context_depth,
            pp_tokens=pp_tokens,
            tg_tokens=tg_tokens,
            pp_tok_s=None,
            tg_tok_s=None,
            avg_watts=None,
            peak_vram_gib=None,
            per_gpu_peak_vram_gib=None,
            mj_per_tok=None,
            edp_js_per_tok2=None,
            file_size_gib=None,
            skipped_reason=f"GGUF file not found: {gguf_path}",
        )

    file_size_gib = round(path_obj.stat().st_size / (1024**3), 3)
    cmd = [
        llama_bench_bin,
        "-m",
        str(path_obj),
        "-p",
        str(pp_tokens),
        "-n",
        str(tg_tokens),
        "-d",
        str(context_depth),
        "-ngl",
        str(n_gpu_layers),
        "-r",
        str(repetitions),
        "-o",
        "json",
    ]
    if extra_args:
        cmd.extend(extra_args)

    sampler = MultiGPUNVMLSampler(interval_s=0.05)
    sampler.start()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    finally:
        phys = sampler.stop()

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-300:]
        return BenchEntry(
            model_label=model_label,
            quant=quant,
            gguf_path=gguf_path,
            context_depth=context_depth,
            pp_tokens=pp_tokens,
            tg_tokens=tg_tokens,
            pp_tok_s=None,
            tg_tok_s=None,
            avg_watts=phys["avg_watts"],
            peak_vram_gib=phys["peak_vram_gib"],
            per_gpu_peak_vram_gib=phys["per_gpu_peak_vram_gib"],
            mj_per_tok=None,
            edp_js_per_tok2=None,
            file_size_gib=file_size_gib,
            skipped_reason=f"llama-bench failed (rc={proc.returncode}): {err_tail}",
        )

    parsed = parse_llama_bench_json(proc.stdout)
    mj_per_tok, edp = compute_energy_from_throughput(parsed["tg_tok_s"], phys["avg_watts"])
    return BenchEntry(
        model_label=model_label,
        quant=quant,
        gguf_path=gguf_path,
        context_depth=context_depth,
        pp_tokens=pp_tokens,
        tg_tokens=tg_tokens,
        pp_tok_s=parsed["pp_tok_s"],
        tg_tok_s=parsed["tg_tok_s"],
        avg_watts=phys["avg_watts"],
        peak_vram_gib=phys["peak_vram_gib"],
        per_gpu_peak_vram_gib=phys["per_gpu_peak_vram_gib"],
        mj_per_tok=mj_per_tok,
        edp_js_per_tok2=edp,
        file_size_gib=file_size_gib,
    )


def find_cuda_driver_lib() -> str | None:
    """Locate libcuda.so via ldconfig or standard CUDA/NVIDIA directories."""
    try:
        out = subprocess.check_output(["ldconfig", "-p"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if "libcuda.so" in line and "=>" in line:
                cand = line.split("=>", 1)[1].strip()
                if Path(cand).exists():
                    return cand
    except Exception:
        pass
    for root in ("/usr/local/nvidia", "/usr/local/cuda", "/usr/lib", "/usr/lib64"):
        p = Path(root)
        if not p.exists():
            continue
        for match in p.rglob("libcuda.so*"):
            if match.is_file() or match.is_symlink():
                return str(match)
    return None


def save_json_atomic(path: str | Path, payload: Any) -> None:
    """Atomically write JSON via temp file + replace."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out)


def save_incremental_report(out_path: str | Path, entries: list[BenchEntry], meta: dict[str, Any]) -> None:
    save_json_atomic(out_path, {"meta": meta, "entries": [e.__dict__ for e in entries]})


def format_markdown_table(entries: list[BenchEntry]) -> str:
    header = (
        "| Modelo | Quant | Contexto | Arquivo (`GiB`) | Pico VRAM (`GiB`) | "
        "Prefill (`tok/s`) | Decode (`tok/s`) | Potência (`W`) | Energia (`mJ/tok`) | EDP | Status |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"
    )
    lines = [header]
    for e in entries:
        fmt = lambda v, d=2: "—" if v is None else f"{v:.{d}f}"
        status = "OK" if not e.skipped_reason else f"SKIP: {e.skipped_reason[:60]}"
        lines.append(
            f"| `{e.model_label}` | `{e.quant}` | `{e.context_depth}` | {fmt(e.file_size_gib, 3)} | "
            f"{fmt(e.peak_vram_gib, 3)} | {fmt(e.pp_tok_s, 2)} | {fmt(e.tg_tok_s, 2)} | "
            f"{fmt(e.avg_watts, 1)} | {fmt(e.mj_per_tok, 1)} | {fmt(e.edp_js_per_tok2, 5)} | {status} |"
        )
    return "\n".join(lines)


def parse_llama_cli_timings(stderr_and_stdout: str) -> dict[str, float | None]:
    """Parse prompt/eval tok/s and draft acceptance rate from llama-cli / llama-completion stderr."""
    pp_m = re.findall(r"prompt eval time\s*=.*?\(\s*[\d.]+\s*ms per token,\s*([\d.]+)\s*tokens per second\)", stderr_and_stdout)
    tg_m = re.findall(r"(?<!prompt )eval time\s*=.*?\(\s*[\d.]+\s*ms per token,\s*([\d.]+)\s*tokens per second\)", stderr_and_stdout)
    acc_m = re.findall(r"accept\s*=\s*([\d.]+)%", stderr_and_stdout)
    return {
        "pp_tok_s": round(float(pp_m[-1]), 2) if pp_m else None,
        "tg_tok_s": round(float(tg_m[-1]), 2) if tg_m else None,
        "mtp_accept_pct": round(float(acc_m[-1]), 2) if acc_m else None,
    }


def detect_mtp_flags(binary_path: str) -> dict[str, Any]:
    """Probe `--help` of a llama.cpp binary to discover supported MTP / self-speculative flags."""
    try:
        proc = subprocess.run([binary_path, "--help"], capture_output=True, text=True, check=False, timeout=20)
        help_txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception as exc:
        return {"supported": False, "flags_on": [], "flags_off": [], "reason": f"help probe failed: {exc}"}

    # Modern llama.cpp variants: --spec-type (with draft-mtp / mtp / self) or --draft-max / --mtp
    if "--spec-type" in help_txt:
        # Pick the best available MTP spec type mentioned in help text
        spec_val = None
        for cand in ("draft-mtp", "mtp", "self"):
            if cand in help_txt:
                spec_val = cand
                break
        if spec_val:
            flags_on = ["--spec-type", spec_val]
            if "--spec-draft-n-max" in help_txt:
                flags_on.extend(["--spec-draft-n-max", "{draft_n_max}"])
            elif "--draft-max" in help_txt:
                flags_on.extend(["--draft-max", "{draft_n_max}"])
            return {
                "supported": True,
                "mode": f"spec-type:{spec_val}",
                "flags_on": flags_on,
                "flags_off": ["--spec-type", "none"],
                "reason": None,
            }
        return {
            "supported": False,
            "mode": None,
            "flags_on": [],
            "flags_off": [],
            "reason": "--spec-type present but no MTP/self-speculative mode listed in --help",
        }
    return {
        "supported": False,
        "mode": None,
        "flags_on": [],
        "flags_off": [],
        "reason": f"{Path(binary_path).name} has no --spec-type / MTP flag in --help",
    }


def run_mtp_ab_bench(
    llama_cli_bin: str,
    model_label: str,
    quant: str,
    gguf_path: str,
    *,
    mtp_enabled: bool,
    n_predict: int = 256,
    draft_n_max: int = 6,
    prompt: str = "Explain step by step how attention mechanisms and linear recurrence (Gated DeltaNet) complement each other in a hybrid 9B language model, and derive the KV-cache memory formula.",
) -> dict[str, Any]:
    """Measure real decode tok/s, NVML watts, VRAM, and mJ/tok with MTP speculative decoding ON vs OFF."""
    path_obj = Path(gguf_path)
    if not path_obj.is_file():
        return {"model_label": model_label, "quant": quant, "mtp_enabled": mtp_enabled, "skipped_reason": "missing gguf"}

    probe = detect_mtp_flags(llama_cli_bin)
    if mtp_enabled and not probe["supported"]:
        return {
            "model_label": model_label,
            "quant": quant,
            "mtp_enabled": True,
            "draft_n_max": draft_n_max,
            "pp_tok_s": None,
            "tg_tok_s": None,
            "mtp_accept_pct": None,
            "avg_watts": None,
            "peak_vram_gib": None,
            "mj_per_tok": None,
            "edp_js_per_tok2": None,
            "mtp_probe": probe,
            "skipped_reason": probe["reason"],
        }

    cmd = [
        llama_cli_bin,
        "-m",
        str(path_obj),
        "-ngl",
        "999",
        "-fa",
        "on",
        "-c",
        "4096",
        "-n",
        str(n_predict),
        "--temp",
        "0",
        "--no-display-prompt",
        "-p",
        prompt,
    ]
    if Path(llama_cli_bin).name == "llama-cli":
        cmd.extend(["-no-cnv", "-st"])
    if probe["supported"]:
        raw_flags = probe["flags_on"] if mtp_enabled else probe["flags_off"]
        cmd.extend([f.format(draft_n_max=draft_n_max) for f in raw_flags])

    sampler = MultiGPUNVMLSampler(interval_s=0.05)
    sampler.start()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=300)
    finally:
        phys = sampler.stop()

    combined = (proc.stderr or "") + "\n" + (proc.stdout or "")
    parsed = parse_llama_cli_timings(combined)
    mj_per_tok, edp = compute_energy_from_throughput(parsed["tg_tok_s"], phys["avg_watts"])
    return {
        "model_label": model_label,
        "quant": quant,
        "mtp_enabled": mtp_enabled,
        "draft_n_max": draft_n_max if mtp_enabled else 0,
        "pp_tok_s": parsed["pp_tok_s"],
        "tg_tok_s": parsed["tg_tok_s"],
        "mtp_accept_pct": parsed["mtp_accept_pct"],
        "avg_watts": phys["avg_watts"],
        "peak_vram_gib": phys["peak_vram_gib"],
        "mj_per_tok": mj_per_tok,
        "edp_js_per_tok2": edp,
        "output_preview": (proc.stdout or "").strip()[:240],
        "mtp_probe": probe,
        "skipped_reason": None if proc.returncode == 0 else f"rc={proc.returncode}: {combined.strip()[-240:]}",
    }


def run_mtp_server_ab(
    llama_server_bin: str,
    model_label: str,
    quant: str,
    gguf_path: str,
    *,
    mtp_enabled: bool,
    n_predict: int = 256,
    draft_n_max: int = 6,
    port: int = 8095,
    prompt: str = "Explain step by step how attention mechanisms and linear recurrence (Gated DeltaNet) complement each other in a hybrid 9B language model, and derive the KV-cache memory formula.",
) -> dict[str, Any]:
    """Measure MTP ON vs OFF via llama-server HTTP timings + MultiGPUNVMLSampler + greedy output capture."""
    path_obj = Path(gguf_path)
    if not path_obj.is_file():
        return {"model_label": model_label, "quant": quant, "mtp_enabled": mtp_enabled, "skipped_reason": "missing gguf"}

    probe = detect_mtp_flags(llama_server_bin)
    if mtp_enabled and not probe["supported"]:
        return {
            "model_label": model_label,
            "quant": quant,
            "mtp_enabled": True,
            "draft_n_max": draft_n_max,
            "pp_tok_s": None,
            "tg_tok_s": None,
            "mtp_accept_pct": None,
            "avg_watts": None,
            "peak_vram_gib": None,
            "mj_per_tok": None,
            "edp_js_per_tok2": None,
            "mtp_probe": probe,
            "skipped_reason": probe["reason"],
        }

    cmd = [
        llama_server_bin,
        "-m", str(path_obj),
        "-ngl", "999",
        "-fa", "on",
        "-c", "4096",
        "-np", "1",
        "--port", str(port),
        "--host", "127.0.0.1",
    ]
    if probe["supported"]:
        raw_flags = probe["flags_on"] if mtp_enabled else probe["flags_off"]
        cmd.extend([f.format(draft_n_max=draft_n_max) for f in raw_flags])

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        healthy = False
        for _ in range(90):
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        healthy = True
                        break
            except Exception:
                time.sleep(1.5)
        if not healthy:
            proc.terminate()
            out_tail = (proc.communicate(timeout=10)[0] or "").strip()[-300:]
            return {
                "model_label": model_label,
                "quant": quant,
                "mtp_enabled": mtp_enabled,
                "mtp_probe": probe,
                "skipped_reason": f"llama-server failed to start: {out_tail}",
            }

        payload = json.dumps(
            {
                "model": model_label,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": n_predict,
                "temperature": 0.0,
                "seed": 42,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        sampler = MultiGPUNVMLSampler(interval_s=0.05)
        sampler.start()
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        finally:
            phys = sampler.stop()

        timings = data.get("timings") or {}
        pp_s = round(float(timings["prompt_per_second"]), 2) if timings.get("prompt_per_second") else None
        tg_s = round(float(timings["predicted_per_second"]), 2) if timings.get("predicted_per_second") else None
        draft_n = timings.get("draft_n")
        draft_acc = timings.get("draft_n_accepted")
        acc_pct = round(100.0 * float(draft_acc) / float(draft_n), 2) if draft_n and float(draft_n) > 0 else None
        mj_per_tok, edp = compute_energy_from_throughput(tg_s, phys["avg_watts"])
        text_out = (data["choices"][0]["message"].get("content") or "").strip()
        return {
            "model_label": model_label,
            "quant": quant,
            "mtp_enabled": mtp_enabled,
            "draft_n_max": draft_n_max if mtp_enabled else 0,
            "pp_tok_s": pp_s,
            "tg_tok_s": tg_s,
            "mtp_accept_pct": acc_pct,
            "avg_watts": phys["avg_watts"],
            "peak_vram_gib": phys["peak_vram_gib"],
            "mj_per_tok": mj_per_tok,
            "edp_js_per_tok2": edp,
            "output_text": text_out,
            "mtp_probe": probe,
            "skipped_reason": None,
        }
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            pass


def convert_and_quantize_lumina(
    hf_dir: str,
    llama_cpp_dir: str,
    out_dir: str,
    quants: list[str],
    base_outtype: str = "f16",
    model_prefix: str = "Lumina-2-9B-v2.0",
    include_mtp: bool = True,
    imatrix_path: str | None = None,
    min_base_gib: float = 0.0,
) -> dict[str, str]:
    """Convert HF model to base GGUF (f16/bf16, with optional MTP) + mmproj, then quantize requested profiles."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    convert_script = Path(llama_cpp_dir) / "convert_hf_to_gguf.py"
    quantize_bin = Path(llama_cpp_dir) / "build" / "bin" / "llama-quantize"
    base_gguf = out / f"{model_prefix}-{base_outtype.upper()}.gguf"
    mmproj_gguf = out / f"mmproj-{model_prefix}-F16.gguf"

    if not base_gguf.is_file():
        cmd = ["python", str(convert_script), hf_dir, "--outfile", str(base_gguf), "--outtype", base_outtype]
        # llama.cpp exports MTP/NextN tensors inline by default; `--mtp` is MTP-only!
        if not include_mtp:
            help_out = subprocess.run(["python", str(convert_script), "--help"], capture_output=True, text=True, check=False).stdout
            if "--no-mtp" in help_out:
                cmd.append("--no-mtp")
        subprocess.run(cmd, check=True)
    if min_base_gib > 0.0:
        actual_gib = base_gguf.stat().st_size / (1024**3)
        if actual_gib < min_base_gib:
            raise RuntimeError(
                f"Base GGUF {base_gguf.name} is unexpectedly small ({actual_gib:.2f} GiB < {min_base_gib:.2f} GiB); aborting."
            )
    if not mmproj_gguf.is_file():
        res = subprocess.run(
            ["python", str(convert_script), hf_dir, "--mmproj", "--outfile", str(mmproj_gguf), "--outtype", "f16"],
            check=False,
        )
        if res.returncode != 0:
            print(f"[Warn] mmproj export exited with rc={res.returncode}; continuing with text GGUFs.")

    produced: dict[str, str] = {base_outtype.upper(): str(base_gguf)}
    for q in quants:
        q_upper = q.upper()
        if q_upper in ("F16", "BF16"):
            continue
        q_path = out / f"{model_prefix}-{q_upper}.gguf"
        if not q_path.is_file():
            q_cmd = [str(quantize_bin)]
            # Use imatrix for sub-8-bit quants (Q6_K, Q5_K_M, Q4_K_M, IQ3_M).
            if imatrix_path and Path(imatrix_path).is_file() and q_upper != "Q8_0":
                q_cmd.extend(["--imatrix", str(imatrix_path)])
            q_cmd.extend([str(base_gguf), str(q_path), q_upper])
            subprocess.run(q_cmd, check=True)
        produced[q_upper] = str(q_path)
    return produced


def main() -> None:
    parser = argparse.ArgumentParser(description="Lumina-2 GGUF Export & NVML Physical Ringue Harness")
    parser.add_argument("--llama-bench", default="./llama.cpp/build/bin/llama-bench")
    parser.add_argument("--loop-llama-bench", default="", help="Optional OpenSenseNova/llama.cpp bench binary")
    parser.add_argument("--manifest", required=True, help="JSON list of {model_label, quant, gguf_path, use_loop_bin?}")
    parser.add_argument("--depths", default="0,4096,16384", help="Comma-separated context depths (-d)")
    parser.add_argument("--pp", type=int, default=512)
    parser.add_argument("--tg", type=int, default=128)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--out", default="gguf_harness_report.json")
    args = parser.parse_args()

    specs = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    depths = [int(x.strip()) for x in args.depths.split(",") if x.strip()]
    entries: list[BenchEntry] = []
    meta = {
        "llama_bench": args.llama_bench,
        "loop_llama_bench": args.loop_llama_bench or None,
        "depths": depths,
        "pp_tokens": args.pp,
        "tg_tokens": args.tg,
        "reps": args.reps,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    for spec in specs:
        use_loop = bool(spec.get("use_loop_bin", False))
        bench_bin = args.loop_llama_bench if use_loop else args.llama_bench
        for depth in depths:
            if use_loop and not bench_bin:
                entry = BenchEntry(
                    model_label=spec["model_label"],
                    quant=spec["quant"],
                    gguf_path=spec["gguf_path"],
                    context_depth=depth,
                    pp_tokens=args.pp,
                    tg_tokens=args.tg,
                    pp_tok_s=None,
                    tg_tok_s=None,
                    avg_watts=None,
                    peak_vram_gib=None,
                    per_gpu_peak_vram_gib=None,
                    mj_per_tok=None,
                    edp_js_per_tok2=None,
                    file_size_gib=None,
                    skipped_reason="OpenSenseNova/llama.cpp fork binary not provided (--loop-llama-bench)",
                )
            else:
                entry = run_single_llama_bench(
                    llama_bench_bin=bench_bin,
                    model_label=spec["model_label"],
                    quant=spec["quant"],
                    gguf_path=spec["gguf_path"],
                    context_depth=depth,
                    pp_tokens=args.pp,
                    tg_tokens=args.tg,
                    repetitions=args.reps,
                    extra_args=spec.get("extra_args"),
                )
            entries.append(entry)
            save_incremental_report(args.out, entries, meta)
            print(f"[Harness] {entry.model_label} {entry.quant} d={depth} -> tg={entry.tg_tok_s} tok/s | VRAM={entry.peak_vram_gib} GiB | W={entry.avg_watts} | mJ/tok={entry.mj_per_tok} | skip={entry.skipped_reason}")

    print("\n" + format_markdown_table(entries))


if __name__ == "__main__":
    main()
