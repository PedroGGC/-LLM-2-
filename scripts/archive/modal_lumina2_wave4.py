"""Modal runner for Lumina 2 Onda 4 — Final Release `Lumina-2-9B v1.0` on L40S / A100-40GB (~$1.50-$2.00).

Usage:
    modal run --detach scripts/modal_lumina2_wave4.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import modal

app = modal.App("lumina-2-onda4-release")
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
    .add_local_dir("src", remote_path="/workspace/src")
    .add_local_dir("scripts", remote_path="/workspace/scripts")
)


@app.function(
    image=image,
    gpu=["L40S", "A100-40GB", "A100-80GB"],
    cpu=8,
    memory=81920,  # 80 GiB CPU RAM for zero-risk 3-checkpoint Model Soup interpolation
    timeout=7200,  # 2h hard cap
    secrets=[modal.Secret.from_name("lumina-secrets")],
    volumes={"/vol": vol},
)
def run_wave4_release() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = "/workspace/src:/workspace/scripts"
    env["HF_HOME"] = "/vol/hf_cache"
    out_dir = "/vol/lumina_2_9b_v1_final"

    cmd = [
        sys.executable,
        "/workspace/scripts/lumina2_wave4_release.py",
        "--donor-id",
        "ornith-ai/Ornith-1.5-9B",
        "--stage2-dir",
        "/vol/lumina_2_9b_stage2_ckpt",
        "--stage3-dir",
        "/vol/lumina_2_9b_stage3_ckpt",
        "--out-dir",
        out_dir,
        "--skip-soup",
    ]
    print(f"[Modal] Starting Lumina 2 Onda 4 Final Release: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, check=True)
    vol.commit()
    return json.loads((Path(out_dir) / "wave4_final_report.json").read_text(encoding="utf-8"))


@app.local_entrypoint()
def main():
    rep = run_wave4_release.remote()
    print("[Local] Lumina 2 Onda 4 COMPLETE:", json.dumps(rep.get("phase4a_soup_triage", {}), indent=2), flush=True)
