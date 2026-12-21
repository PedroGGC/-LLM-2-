"""Modal runner for Lumina 2 Onda 2 — Uncensoring + Stage 2 Multi-Domain Alignment on 1x A100-80GB.

Saves standard HF `Qwen3_5ForConditionalGeneration` checkpoint + sidecars (`mtp_head.safetensors`,
`engram_v2.safetensors`, `mla_compressors_c512.safetensors`, `teal_thresholds_s40.json`, `stage2_report.json`)
into private Modal volume `/vol/lumina_2_9b_stage2_ckpt/`.

Usage:
    modal run --detach scripts/modal_lumina2_stage2.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import modal

app = modal.App("lumina-2-onda2-stage2")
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
    gpu=["A100-40GB", "L40S", "A100-80GB"],
    cpu=8,
    memory=32768,
    timeout=14400,  # 4h hard cap
    secrets=[modal.Secret.from_name("lumina-secrets")],
    volumes={"/vol": vol},
)
def run_stage2(
    model_id: str = "ornith-ai/Ornith-1.5-9B",
    steps: int = 900,
    grad_accum: int = 8,
    seq_len: int = 1024,
    lr: float = 1.2e-4,
    lora_r: int = 32,
) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = "/workspace/src"
    env["HF_HOME"] = "/vol/hf_cache"
    out_dir = "/vol/lumina_2_9b_stage2_ckpt"

    cmd = [
        sys.executable,
        "/workspace/scripts/lumina2_stage2_train.py",
        "--model-id",
        model_id,
        "--steps",
        str(steps),
        "--grad-accum",
        str(grad_accum),
        "--seq-len",
        str(seq_len),
        "--lr",
        str(lr),
        "--lora-r",
        str(lora_r),
        "--out-dir",
        out_dir,
    ]
    print(f"[Modal A100-80GB] Starting Lumina 2 Stage 2: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, check=True)
    vol.commit()
    return json.loads((Path(out_dir) / "stage2_report.json").read_text(encoding="utf-8"))


@app.local_entrypoint()
def main():
    rep = run_stage2.remote()
    print("[Local] Lumina 2 Stage 2 COMPLETE:", json.dumps(rep.get("train_summary", {}), indent=2), flush=True)
