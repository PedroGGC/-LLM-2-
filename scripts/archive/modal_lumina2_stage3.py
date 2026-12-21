"""Modal runner for Lumina 2 Onda 3 — OPD (Swift-1.5-Qwen3.8-27b FP8) + Vision/Uncensored + 100-Prompt Audit on 1x H100-80GB.

Usage:
    modal run --detach scripts/modal_lumina2_stage3.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import modal

app = modal.App("lumina-2-onda3-opd")
vol = modal.Volume.from_name("lumina-storage", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "transformers>=5.0.0",
        "datasets",
        "safetensors",
        "accelerate",
        "tokenizers",
        "einops",
        "pillow",
        "qwen-vl-utils",
        "nvidia-ml-py",
        "pyyaml",
        "six",
        "tensorboard",
    )
    .pip_install("torchvision", "flash-linear-attention")
    .pip_install("peft", "pillow-avif-plugin")
    .pip_install("kernels==0.18.2", "compressed-tensors")
    .add_local_dir("src", remote_path="/workspace/src")
    .add_local_dir("scripts", remote_path="/workspace/scripts")
)


@app.function(
    image=image,
    gpu="H100",
    cpu=8,
    memory=49152,
    timeout=14400,  # 4h hard cap
    secrets=[modal.Secret.from_name("lumina-secrets")],
    volumes={"/vol": vol},
)
def run_stage3_opd(
    opd_steps: int = 100,
    grad_accum: int = 4,
    lr: float = 5e-5,
) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = "/workspace/src"
    env["HF_HOME"] = "/vol/hf_cache"
    out_dir = "/vol/lumina_2_9b_stage3b_swift_ckpt"

    cmd = [
        sys.executable,
        "/workspace/scripts/lumina2_stage3_opd.py",
        "--student-dir",
        "/vol/lumina_2_9b_stage2_ckpt",
        "--teacher-primary",
        "d0xin/Swift-1.5-Qwen3.8-27B-Uncensored-FP8",
        "--teacher-fallback",
        "realderpz/Swift-1.5-Qwen3.8-27B-FP8",
        "--opd-steps",
        str(opd_steps),
        "--grad-accum",
        str(grad_accum),
        "--lr",
        str(lr),
        "--out-dir",
        out_dir,
    ]
    print(f"[Modal H100-80GB] Starting Lumina 2 Stage 3 OPD: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, check=True)
    vol.commit()
    return json.loads((Path(out_dir) / "stage3_report.json").read_text(encoding="utf-8"))


@app.local_entrypoint()
def main():
    rep = run_stage3_opd.remote()
    print("[Local] Lumina 2 Stage 3 COMPLETE:", json.dumps(rep.get("opd_summary", {}), indent=2), flush=True)
