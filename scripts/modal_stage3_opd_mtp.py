"""Modal runner for Lumina-1-4B v2 Stage 3 (OPD with Qwen/Qwen3-14B BF16 + 1-Layer Tied MTP) on 1x A100-80GB.

Usage:
    modal run --detach scripts/modal_stage3_opd_mtp.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import modal

app = modal.App("lumina-1-4b-v2-stage3")
vol = modal.Volume.from_name("lumina-storage", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "transformers>=4.51.0",
        "datasets",
        "safetensors",
        "accelerate",
        "pyyaml",
        "tokenizers",
        "kaggle",
        "einops",
    )
    .pip_install("six", "tensorboard")
    .add_local_dir("src", remote_path="/workspace/src")
    .add_local_dir("scripts", remote_path="/workspace/scripts")
)


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=3600,
    secrets=[modal.Secret.from_name("lumina-secrets")],
    volumes={"/vol": vol},
)
def ensure_stage2b_checkpoint() -> str:
    """Download Stage 2b checkpoint from Kaggle directly into private Modal volume (runs once on cheap CPU)."""
    ckpt_dir = Path("/vol/lumina_1_4b_v2_stage2b_ckpt")
    if (ckpt_dir / "model.safetensors").exists() and (ckpt_dir / "config.json").exists():
        print(f"[Vol] Stage 2b checkpoint already present in {ckpt_dir}", flush=True)
        return str(ckpt_dir)

    # Configure Kaggle API v2 token file for CLI
    tok = os.environ["KAGGLE_API_TOKEN"].strip()
    kdir = Path.home() / ".kaggle"
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "access_token").write_text(tok, encoding="utf-8")
    os.chmod(kdir / "access_token", 0o600)

    out_dir = Path("/vol")
    print("[Vol] Downloading aitherl/lumina-1-4b-v2-stage-2b-longctx into /vol ...", flush=True)
    subprocess.run(
        ["kaggle", "kernels", "output", "aitherl/lumina-1-4b-v2-stage-2b-longctx", "-p", str(out_dir)],
        check=True,
    )
    # Locate downloaded model.safetensors and normalize path to /vol/lumina_1_4b_v2_stage2b_ckpt
    found = list(out_dir.rglob("model.safetensors"))
    if not found:
        raise FileNotFoundError("model.safetensors not found after kaggle kernels output")
    src_dir = found[0].parent
    if src_dir != ckpt_dir:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        for f in src_dir.iterdir():
            if f.is_file():
                f.rename(ckpt_dir / f.name)
    vol.commit()
    size_gib = (ckpt_dir / "model.safetensors").stat().st_size / (1024**3)
    print(f"[Vol] Stage 2b checkpoint ready at {ckpt_dir} ({size_gib:.3f} GiB)", flush=True)
    return str(ckpt_dir)


@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=8,
    memory=32768,
    timeout=14400,  # 4h hard cap (~$10 max safety)
    secrets=[modal.Secret.from_name("lumina-secrets")],
    volumes={"/vol": vol},
)
def run_stage3_a100(
    teacher_id: str = "Qwen/Qwen3-14B",
    opd_steps: int = 600,
    mtp_steps: int = 500,
) -> dict:
    """Execute Stage 3 (OPD + TiedMTPHead + Ringue Eval) on 1x A100-80GB BF16."""
    env = dict(os.environ)
    env["LUMINA_STAGE2B_CKPT"] = "/vol/lumina_1_4b_v2_stage2b_ckpt"
    env["LUMINA_STAGE3_OUT"] = "/vol/lumina_1_4b_v2_stage3_final_ckpt"
    env["STAGE3_TEACHER_ID"] = teacher_id
    env["STAGE3_OPD_STEPS"] = str(opd_steps)
    env["STAGE3_MTP_STEPS"] = str(mtp_steps)
    env["HF_HOME"] = "/vol/hf_cache"

    print(f"[Modal A100-80GB] Starting Stage 3: teacher={teacher_id} opd={opd_steps} mtp={mtp_steps}", flush=True)
    subprocess.run(
        [sys.executable, "/workspace/scripts/lumina_1_4b_v2_stage3_opd_mtp_a100.py"],
        env=env,
        check=True,
    )
    vol.commit()
    report_path = Path("/vol/lumina_1_4b_v2_stage3_final_ckpt/stage3_report.json")
    return json.loads(report_path.read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(teacher_id: str = "Qwen/Qwen3-14B", opd_steps: int = 600, mtp_steps: int = 500):
    ckpt = ensure_stage2b_checkpoint.remote()
    print(f"[Local] Checkpoint synced: {ckpt}", flush=True)
    report = run_stage3_a100.remote(teacher_id=teacher_id, opd_steps=opd_steps, mtp_steps=mtp_steps)
    print("[Local] Stage 3 COMPLETE:", json.dumps(report, indent=2), flush=True)
