"""Modal runner for Lumina 2 Onda 0 — Ringue v2 Head-to-Head Donor Faceoff.

Compares `Qwen/Qwen3.5-9B` vs `ornith-ai/Ornith-1.5-9B` on 1x L40S (48 GiB BF16, ~$0.65/run)
across PT-BR QA, ARC-C, PIQA, GSM8K (512 tok), Vision DocVQA & ChartQA, RULER 4K..64K,
Hurst H, and NVML physical efficiency (VRAM, tok/s, mJ/tok, EDP, IPW).

Usage:
    modal run --detach scripts/modal_ringue_v2_donors.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import modal

app = modal.App("lumina-2-onda0-ringue-v2")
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
    .add_local_dir("src", remote_path="/workspace/src")
    .add_local_dir("scripts", remote_path="/workspace/scripts")
)


@app.function(
    image=image,
    gpu=["A100-40GB", "L40S", "A100-80GB"],
    cpu=8,
    memory=32768,
    timeout=5400,  # 1.5h hard cap (~$2.90 max safety)
    secrets=[modal.Secret.from_name("lumina-secrets")],
    volumes={"/vol": vol},
)
def run_donor_faceoff(
    models: str = "Qwen/Qwen3.5-9B,ornith-ai/Ornith-1.5-9B",
    n_qa: int = 200,
    n_gsm8k: int = 50,
    n_vision: int = 40,
    n_ruler: int = 4,
    ruler_lengths: str = "4096,16384,32768,65536",
) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = "/workspace/src"
    env["HF_HOME"] = "/vol/hf_cache"
    out_file = "/vol/lumina_2_onda0/ringue_v2_donor_faceoff.json"

    cmd = [
        sys.executable,
        "/workspace/scripts/ringue_v2_donor_faceoff.py",
        "--models",
        models,
        "--n-qa",
        str(n_qa),
        "--n-gsm8k",
        str(n_gsm8k),
        "--n-vision",
        str(n_vision),
        "--n-ruler",
        str(n_ruler),
        "--ruler-lengths",
        ruler_lengths,
        "--out",
        out_file,
    ]
    print(f"[Modal L40S] Running Ringue v2 Donor Faceoff: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, check=True)
    vol.commit()
    return json.loads(Path(out_file).read_text(encoding="utf-8"))


@app.local_entrypoint()
def main():
    report = run_donor_faceoff.remote()
    print("[Local] Ringue v2 Donor Faceoff COMPLETE:", json.dumps(report.get("comparison", {}), indent=2), flush=True)
