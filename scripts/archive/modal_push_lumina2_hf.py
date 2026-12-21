"""Upload /vol/lumina_2_9b_v1_final from Modal Volume to Hugging Face (CPU-only, ~$0.01).

Usage:
    modal run scripts/modal_push_lumina2_hf.py
    modal run scripts/modal_push_lumina2_hf.py --repo-name Lumina-2-9B-v1.0 --private
"""

from __future__ import annotations

import os
import modal

app = modal.App("lumina2-push-hf")
vol = modal.Volume.from_name("lumina-storage")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub[hf_transfer]>=0.30.0")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)


@app.function(
    image=image,
    cpu=4.0,
    memory=8192,
    timeout=1800,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("lumina-secrets")],
)
def push_checkpoint_to_hf(
    local_dir: str = "/vol/lumina_2_9b_v1_final",
    repo_name: str = "Lumina-2-9B-v1.0",
    private: bool = True,
) -> str:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not found in lumina-secrets.")
    if not os.path.isdir(local_dir):
        raise FileNotFoundError(f"Checkpoint directory not found: {local_dir}")

    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = repo_name if "/" in repo_name else f"{user}/{repo_name}"

    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    print(f"[HF Upload] Uploading {local_dir} -> https://huggingface.co/{repo_id} (private={private})")
    api.upload_folder(
        folder_path=local_dir,
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload Lumina-2-9B v1.0 official weights + sidecars (MTP, Engram v2, MLA, TEAL)",
    )
    print(f"[HF Upload] DONE: https://huggingface.co/{repo_id}")
    return repo_id


@app.local_entrypoint()
def main(
    local_dir: str = "/vol/lumina_2_9b_v1_final",
    repo_name: str = "Lumina-2-9B-v1.0",
    private: bool = True,
):
    repo_id = push_checkpoint_to_hf.remote(local_dir=local_dir, repo_name=repo_name, private=private)
    print(f"[Local] Uploaded successfully to: {repo_id}")
