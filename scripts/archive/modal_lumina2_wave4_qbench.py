"""Modal runner for Lumina 2 Onda 4 — Incremental Q8/Q6/Q5/Q4 Ladder + 64K->256K + Ringue v2 Q4 vs Q4 (~$1.00 on L40S).

Usage:
    modal run --detach scripts/modal_lumina2_wave4_qbench.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import modal

app = modal.App("lumina-2-onda4-qbench")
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
    memory=49152,
    timeout=5400,
    secrets=[modal.Secret.from_name("lumina-secrets")],
    volumes={"/vol": vol},
)
def run_qbench() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = "/workspace/src:/workspace/scripts"
    env["HF_HOME"] = "/vol/hf_cache"
    out_file = "/vol/lumina_2_9b_v1_final/wave4_qbench_report.json"

    cmd = [
        sys.executable,
        "/workspace/scripts/lumina2_wave4_qbench.py",
        "--lumina-dir",
        "/vol/lumina_2_9b_v1_final",
        "--out",
        out_file,
    ]
    print(f"[Modal] Starting Incremental Q8/Q6/Q5/Q4 + Ringue v2 Q4 vs Q4: {' '.join(cmd)}", flush=True)
    try:
        subprocess.run(cmd, env=env, check=True)
    finally:
        # Commit whatever incremental progress was saved even if interrupted
        vol.commit()
    return json.loads(Path(out_file).read_text(encoding="utf-8"))


@app.local_entrypoint()
def main():
    rep = run_qbench.remote()
    print("[Local] QBench COMPLETE:", json.dumps(rep.get("ladder", {}), indent=2), flush=True)
