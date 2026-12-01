"""Modal runner for Lumina 2 Onda 1 — Isolated Architectural Triage over `ornith-ai/Ornith-1.5-9B`.

Reuses the cached image and `/vol/hf_cache/` from Onda 0 (~15-20 min on A100-40GB/L40S, ~$0.60).

Usage:
    modal run --detach scripts/modal_lumina2_wave1.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import modal

app = modal.App("lumina-2-onda1-triage")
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
    timeout=3600,
    secrets=[modal.Secret.from_name("lumina-secrets")],
    volumes={"/vol": vol},
)
def run_wave1_triage(model_id: str = "ornith-ai/Ornith-1.5-9B", c_kv: int = 512) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = "/workspace/src"
    env["HF_HOME"] = "/vol/hf_cache"
    out_file = "/vol/lumina_2_onda1/wave1_triage_report.json"

    cmd = [
        sys.executable,
        "/workspace/scripts/lumina2_wave1_triage.py",
        "--model-id",
        model_id,
        "--c-kv",
        str(c_kv),
        "--out",
        out_file,
    ]
    print(f"[Modal] Starting Lumina 2 Onda 1 Triage: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, check=True)
    vol.commit()
    return json.loads(Path(out_file).read_text(encoding="utf-8"))


@app.local_entrypoint()
def main():
    rep = run_wave1_triage.remote()
    print("[Local] Onda 1 Triage COMPLETE:", json.dumps(rep, indent=2), flush=True)
