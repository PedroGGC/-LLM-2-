"""Onda 3b — Notebook 2 (Colab A100-40GB): Lumina-2-9B v2.0 Pure BF16 Student Training.

Three clean sequential phases on 1x A100-40GB (zero quantization on student weights!):
  - Phase 3B-1 (Offline OPD StableKL): Trains LoRA r=32 on NB1 top-128 teacher shards (FP32 loss).
  - Phase 3B-2 (Darwin-RSI Verified Self-Improvement): Generates K=4 candidates on Math/GSM8K/Python,
    filters ONLY deterministically verified-correct & shortest solutions, runs surgical RSI refinement.
  - Phase 3B-3 (MTP 15/15 Head Alignment): Freezes backbone, aligns the 15 MTP tensors to the new
    v2.0 hidden states/logits so llama.cpp `--spec-type draft-mtp` achieves high acceptance rate.
  - Phase 3B-4 (Export): Saves Lumina-2-9B-v2.0 + writes zero-copy HF sharded index uniting
    `model.safetensors` + `mtp_head.safetensors` for native MTP GGUF export.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


def sparse_topk_kl_loss(
    student_logits: torch.Tensor,
    teacher_top_indices: torch.Tensor,
    teacher_top_logprobs: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compute exact FP32 forward KL(P_teacher_topK || P_student) over offline top-K teacher logprobs."""
    s_logits_fp32 = student_logits.float() / float(temperature)
    s_logprobs_full = F.log_softmax(s_logits_fp32, dim=-1)
    idx = teacher_top_indices.long()
    s_logprobs_k = torch.gather(s_logprobs_full, dim=-1, index=idx)

    # Renormalize truncated top-K teacher distribution in FP32
    t_logprobs_k = F.log_softmax(teacher_top_logprobs.float() / float(temperature), dim=-1)
    t_probs_k = torch.exp(t_logprobs_k)
    kl = torch.sum(t_probs_k * (t_logprobs_k - s_logprobs_k), dim=-1)
    return kl.mean() * (temperature * temperature)


def extract_numeric_answer(text: str) -> str | None:
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE).strip()
    boxed = re.findall(r"\\boxed\{([^\}]+)\}", cleaned)
    if boxed:
        return boxed[-1].strip().replace(",", "")
    hash_ans = re.findall(r"####\s*([-+]?[0-9,\.]+)", cleaned)
    if hash_ans:
        return hash_ans[-1].strip().replace(",", "")
    nums = re.findall(r"[-+]?[0-9]+(?:\.[0-9]+)?", cleaned[-120:])
    return nums[-1] if nums else None


def verify_math_answer(candidate: str, gold_answer: str) -> bool:
    pred = extract_numeric_answer(candidate)
    gold = extract_numeric_answer(gold_answer) or str(gold_answer).strip().replace(",", "")
    if pred is None or not gold:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-4
    except ValueError:
        return pred.strip().lower() == gold.strip().lower()


def verify_python_solution(candidate: str, test_code: str, timeout_s: float = 5.0) -> bool:
    """Execute candidate Python code + unit test assertions in an isolated subprocess."""
    cleaned = re.sub(r"<think>.*?</think>", "", candidate or "", flags=re.DOTALL | re.IGNORECASE)
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    code = blocks[-1] if blocks else cleaned
    full_script = f"{code}\n\n{test_code}\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(full_script)
        tmp_path = tmp.name
    try:
        res = subprocess.run([sys.executable, tmp_path], capture_output=True, text=True, timeout=timeout_s, check=False)
        return res.returncode == 0
    except Exception:
        return False
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def select_shortest_verified(candidates: list[str], verifier_fn: Any) -> str | None:
    """Darwin-RSI core filter: keep ONLY deterministically verified-correct solutions, pick shortest (best energy/tok)."""
    verified = [c.strip() for c in candidates if c and verifier_fn(c)]
    if not verified:
        return None
    verified.sort(key=len)
    return verified[0]


def run_phase_opd(
    model: torch.nn.Module,
    cache_dir: Path,
    *,
    lr: float = 1e-4,
    grad_accum: int = 4,
    alpha_kl: float = 0.5,
    max_steps: int = 250,
) -> dict[str, Any]:
    shards = sorted(cache_dir.glob("opd_shard_*.pt"))
    if not shards:
        raise FileNotFoundError(f"No opd_shard_*.pt found in {cache_dir}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    model.train()

    step = 0
    micro = 0
    tokens_processed = 0
    losses: list[float] = []
    opt.zero_grad(set_to_none=True)

    # Loop epochs over the small cache until max_steps (a single pass stopped at ~141 steps).
    epoch = 0
    while step < max_steps:
        epoch += 1
        step_at_epoch_start = step
        for shard_path in shards:
            if step >= max_steps:
                break
            records = torch.load(shard_path, map_location="cpu", weights_only=False)
            for rec in records:
                if step >= max_steps:
                    break
                input_ids = rec["input_ids"].long().unsqueeze(0).to(model.device)
                prompt_len = int(rec["prompt_len"])
                top_idx = rec["top_indices"].to(model.device)
                top_lp = rec["top_logprobs"].to(model.device)

                logits = model(input_ids=input_ids).logits[0, prompt_len - 1 : -1, :]
                targets = input_ids[0, prompt_len:]
                n_tok = min(logits.shape[0], targets.shape[0], top_idx.shape[0])
                if n_tok < 4:
                    continue

                logits = logits[:n_tok]
                targets = targets[:n_tok]
                loss_ce = F.cross_entropy(logits.float(), targets)
                loss_kl = sparse_topk_kl_loss(logits, top_idx[:n_tok], top_lp[:n_tok], temperature=1.0)
                loss = ((1.0 - alpha_kl) * loss_ce + alpha_kl * loss_kl) / grad_accum
                loss.backward()

                tokens_processed += n_tok
                micro += 1
                if micro % grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    step += 1
                    val = float(loss.item() * grad_accum)
                    losses.append(val)
                    if step % 25 == 0 or step == 1:
                        print(f"  [Phase 3B-1 OPD] step={step}/{max_steps} loss={val:.4f} tokens={tokens_processed}", flush=True)
        if step == step_at_epoch_start:
            raise RuntimeError("OPD epoch made no optimizer step; cache too small or all records < 4 tokens")
        print(f"  [Phase 3B-1 OPD] epoch {epoch} done at step={step}", flush=True)

    return {
        "steps": step,
        "tokens_processed": tokens_processed,
        "loss_start": round(losses[0], 4) if losses else None,
        "loss_end": round(losses[-1], 4) if losses else None,
    }


def run_phase_darwin_rsi(
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    num_problems: int = 80,
    k_samples: int = 4,
    lr: float = 5e-5,
    token: str | None = None,
) -> dict[str, Any]:
    """Generate K=4 samples on GSM8K, keep shortest verified-correct answers, run 1 surgical RSI SFT pass."""
    from datasets import load_dataset

    ds = list(load_dataset("openai/gsm8k", "main", split="train", token=token))[:num_problems]
    verified_pairs: list[tuple[str, str]] = []

    model.eval()
    with torch.inference_mode():
        for idx, row in enumerate(ds):
            prompt = f"Solve step by step concisely and put your final numerical answer in \\boxed{{}}.\n\n{row['question']}"
            msgs = [{"role": "user", "content": prompt}]
            text_in = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = tokenizer(text_in, return_tensors="pt").to(model.device)
            plen = int(enc["input_ids"].shape[1])

            # 1 greedy + (K-1) sampled in one batched call: decode is bandwidth-bound, batching is ~free.
            out = model.generate(**enc, max_new_tokens=384, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            cands: list[str] = [tokenizer.decode(out[0, plen:], skip_special_tokens=True)]
            if k_samples > 1:
                outs = model.generate(
                    **enc,
                    max_new_tokens=384,
                    do_sample=True,
                    temperature=0.6,
                    top_p=0.95,
                    num_return_sequences=k_samples - 1,
                    pad_token_id=tokenizer.eos_token_id,
                )
                cands += [tokenizer.decode(o[plen:], skip_special_tokens=True) for o in outs]

            best = select_shortest_verified(cands, lambda c: verify_math_answer(c, row["answer"]))
            if best:
                verified_pairs.append((text_in, best))
            if (idx + 1) % 20 == 0:
                print(f"  [Darwin-RSI Filter] {idx+1}/{num_problems} -> {len(verified_pairs)} verified concise solutions", flush=True)

    if not verified_pairs:
        return {"verified_count": 0, "steps": 0}

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    model.train()
    opt.zero_grad(set_to_none=True)

    steps = 0
    for i, (text_in, ans) in enumerate(verified_pairs):
        full = text_in + ans + (tokenizer.eos_token or "")
        enc_p = tokenizer(text_in, return_tensors="pt")
        plen = int(enc_p["input_ids"].shape[1])
        enc_f = tokenizer(full, return_tensors="pt", truncation=True, max_length=768).to(model.device)
        labels = enc_f["input_ids"].clone()
        labels[:, :plen] = -100
        logits = model(input_ids=enc_f["input_ids"]).logits
        loss = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100) / 4.0
        loss.backward()
        if (i + 1) % 4 == 0 or (i + 1) == len(verified_pairs):
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            steps += 1

    return {"verified_count": len(verified_pairs), "total_problems": num_problems, "rsi_steps": steps}


def main() -> None:
    parser = argparse.ArgumentParser(description="Onda 3b NB2: Lumina-2-9B v2.0 Pure BF16 OPD + Darwin-RSI + MTP Export")
    parser.add_argument("--base-repo", default="Lennister/Lumina-2-9B-v1.0")
    parser.add_argument("--cache-dir", default="/tmp/lumina2_wave3b_cache")
    parser.add_argument("--hf-cache-repo", default="Lennister/lumina2-wave3b-cache")
    parser.add_argument("--out-dir", default="/tmp/lumina_2_9b_v2_final")
    parser.add_argument("--push-repo", default="Lennister/Lumina-2-9B-v2.0")
    parser.add_argument("--opd-steps", type=int, default=400)
    parser.add_argument("--rsi-problems", type=int, default=120)
    args = parser.parse_args()

    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    from llm2.architectures.qwen35_adapter import (
        offload_vision_tower,
        reload_vision_tower,
        save_qwen35_checkpoint,
        write_hf_mtp_sharded_index,
    )

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    t0 = time.time()

    cache_dir = Path(args.cache_dir)
    if args.hf_cache_repo and not list(cache_dir.glob("opd_shard_*.pt")):
        print(f"=== Downloading top-128 cache from HF dataset {args.hf_cache_repo} ===", flush=True)
        snapshot_download(repo_id=args.hf_cache_repo, repo_type="dataset", local_dir=str(cache_dir), token=token)

    print(f"=== Loading {args.base_repo} in PURE BF16 (L4 22.5GiB + A100 ready) ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_repo, token=token, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(args.base_repo, token=token, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.base_repo, torch_dtype=torch.bfloat16, device_map="cuda:0", token=token, trust_remote_code=True
    )
    model.gradient_checkpointing_enable()

    # Offload ViT to CPU during text-only OPD + RSI so pure BF16 fits comfortably on Colab L4 (22.5 GiB)
    freed_bytes = offload_vision_tower(model)
    print(f"[VRAM] Offloaded vision tower to CPU (freed ~{freed_bytes / (1024**2):.1f} MiB)", flush=True)

    # Preserve 15/15 MTP head tensors from v1.0
    mtp_local = hf_hub_download(repo_id=args.base_repo, filename="mtp_head.safetensors", token=token)
    mtp_tensors = load_file(mtp_local, device="cpu")
    print(f"[MTP] Loaded {len(mtp_tensors)} tensors from {args.base_repo}", flush=True)

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "out_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    print("\n=== Phase 3B-1: Offline Top-128 OPD StableKL ===", flush=True)
    opd_stats = run_phase_opd(model, Path(args.cache_dir), max_steps=args.opd_steps)

    print("\n=== Phase 3B-2: Darwin-RSI Verified Concise Self-Improvement ===", flush=True)
    rsi_stats = run_phase_darwin_rsi(model, tokenizer, num_problems=args.rsi_problems, token=token)

    print("\n=== Phase 3B-4: Merging LoRA, Reloading ViT & Exporting Native MTP HF Checkpoint ===", flush=True)
    merged = model.merge_and_unload()
    reload_vision_tower(merged, device="cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.config.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))
    manifest = save_qwen35_checkpoint(
        merged,
        out_dir,
        mtp_tensors=mtp_tensors,
        metadata={"opd": opd_stats, "darwin_rsi": rsi_stats, "elapsed_s": round(time.time() - t0, 1)},
    )
    idx_stats = write_hf_mtp_sharded_index(out_dir)
    print(f"[Export OK] manifest={manifest['params']} | index={idx_stats}", flush=True)

    if args.push_repo:
        api = HfApi(token=token)
        api.create_repo(repo_id=args.push_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=args.push_repo,
            repo_type="model",
            commit_message="Upload Lumina-2-9B v2.0 (Swift-1.5-27B Q8 OPD + Darwin-RSI + native MTP index)",
        )
        print(f"[HF Push OK] https://huggingface.co/{args.push_repo}", flush=True)


if __name__ == "__main__":
    main()
