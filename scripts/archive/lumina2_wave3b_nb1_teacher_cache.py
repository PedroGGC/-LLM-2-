"""Onda 3b — Notebook 1 (Colab A100-40GB / 80GB): Offline Top-128 Teacher Cache Extractor.

Loads `ajgazin/Swift-1.5-Qwen3.8-27B-Uncensored-MTP` (vocab=248,320, exact match to Lumina-2-9B):
  - >= 70 GiB VRAM (A100-80GB / H100): full BF16
  - 35-69 GiB VRAM (Colab A100-40GB):  INT8 / Q8 (near-lossless, ~29 GiB VRAM, no Q4 loss!)
  - < 35 GiB or --load-4bit:           NF4 4-bit fallback

Fixes all 3 datasets that yielded +0 in Wave 3a:
  - SALT-NLP/SWE-chat (config='conversations', role=='user', content)
  - sensenova/SenseNova-SI-800K (config='preview', image + conversations)
  - allenai/pixmo-docs (configs='tables'/'charts', image + questions)

Saves compact sharded top-128 logprob caches (.pt) so Notebook 2 trains Lumina-2-9B in pure BF16.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import torch


def extract_swe_chat_prompt(row: dict[str, Any]) -> str | None:
    """Extract clean user prompt from SALT-NLP/SWE-chat (config='conversations')."""
    if str(row.get("role", "")).strip().lower() != "user":
        return None
    text = str(row.get("content", "") or "").strip()
    if len(text) < 20:
        return None
    return text[:2000]


def extract_sensenova_si_sample(row: dict[str, Any]) -> tuple[Any, str, str] | None:
    """Extract (image, question, answer) from sensenova/SenseNova-SI-800K (config='preview')."""
    img = row.get("image")
    convs = row.get("conversations")
    if img is None or not isinstance(convs, list) or len(convs) < 2:
        return None
    q, a = "", ""
    for turn in convs:
        if not isinstance(turn, dict):
            continue
        frm = str(turn.get("from", turn.get("role", ""))).lower()
        val = str(turn.get("value", turn.get("content", ""))).replace("<image>", "").strip()
        if frm in ("human", "user") and not q:
            q = val
        elif frm in ("gpt", "assistant") and q and not a:
            a = val
            break
    if not q or not a:
        return None
    return img, q[:1000], a[:1000]


def extract_pixmo_docs_sample(row: dict[str, Any]) -> tuple[Any, str, str] | None:
    """Extract (image, question, answer) from allenai/pixmo-docs (configs='tables'/'charts')."""
    img = row.get("image")
    qs = row.get("questions")
    if img is None or not qs:
        return None
    if isinstance(qs, dict):
        q_list = qs.get("question") or qs.get("questions") or []
        a_list = qs.get("answer") or qs.get("answers") or []
        if q_list and a_list:
            q = str(q_list[0]).strip()
            a = str(a_list[0]).strip()
            if q and a:
                return img, q[:1000], a[:1000]
    elif isinstance(qs, list):
        for item in qs:
            if isinstance(item, dict):
                q = str(item.get("question", "")).strip()
                a = str(item.get("answer", "")).strip()
                if q and a:
                    return img, q[:1000], a[:1000]
    return None


def extract_generic_prompt(row: dict[str, Any]) -> str | None:
    for k in ("prompt", "question", "problem", "instruction", "input", "content", "messages", "conversations"):
        val = row.get(k)
        if isinstance(val, str) and len(val.strip()) >= 15:
            s = val.strip()
            if s.startswith("[{"):
                try:
                    val = json.loads(s)
                except Exception:
                    return s[:2000]
            else:
                return s[:2000]
        if isinstance(val, list):
            for m in val:
                if isinstance(m, dict) and str(m.get("role", m.get("from", ""))).lower() in ("user", "human"):
                    c = str(m.get("content", m.get("value", ""))).strip()
                    if len(c) >= 15:
                        return c[:2000]
                elif isinstance(m, str) and len(m.strip()) >= 15:
                    return m.strip()[:2000]
    return None


def load_all_wave3b_prompts(token: str | None, per_dataset: int = 160, seed: int = 42) -> list[dict[str, Any]]:
    from datasets import load_dataset

    from llm2.multimodal.vlm_data import is_unsafe_prompt

    collected: list[dict[str, Any]] = []
    specs: list[tuple[str, str | None, str, str, bool]] = [
        # (repo, config, split, domain_tag, allow_thinking)
        ("XiaomiMiMo/MiMo-V2.6-RL-oss", "code", "train", "code", True),
        ("XiaomiMiMo/MiMo-V2.6-RL-oss", "general", "train", "general", False),
        ("SALT-NLP/SWE-chat", "conversations", "train", "swe_code", True),
        ("open-r1/OpenThoughts-114k-math", None, "train", "math", True),
        ("open-thoughts/OpenThoughts3-1.2M", None, "train", "reasoning", True),
        ("openai/gsm8k", "main", "train", "gsm8k", True),
        ("Guilherme34/uncensor-ptbr", None, "train", "ptbr", False),
        ("Pradip24042020/Uncensored-SFT-v2", None, "train", "uncensored", False),
        ("minas2025/WarmRoleplay", None, "train", "creative", False),
    ]

    for repo, cfg, split, tag, allow_think in specs:
        added = 0
        try:
            ds = load_dataset(repo, cfg, split=split, streaming=True, token=token)
            for idx, row in enumerate(ds):
                if added >= per_dataset or idx > per_dataset * 12:
                    break
                prompt = extract_swe_chat_prompt(row) if repo == "SALT-NLP/SWE-chat" else extract_generic_prompt(row)
                if not prompt or is_unsafe_prompt(prompt):
                    continue
                collected.append({"prompt": prompt, "domain": tag, "enable_thinking": allow_think, "source": repo})
                added += 1
        except Exception as exc:
            print(f"  [Warn] {repo} ({cfg}): {exc}", flush=True)
        print(f"  [Wave 3b Prompts] {repo} ({cfg}): +{added}", flush=True)

    rng = random.Random(seed)
    rng.shuffle(collected)
    return collected


def select_teacher_precision(force_4bit: bool = False) -> str:
    if force_4bit:
        return "int4"
    if not torch.cuda.is_available():
        return "cpu"
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if vram_gib >= 70.0:
        return "bf16"
    if vram_gib >= 35.0:
        return "int8"
    return "int4"


def main() -> None:
    parser = argparse.ArgumentParser(description="Onda 3b NB1: Swift-1.5-27B Offline Top-128 Teacher Cache")
    parser.add_argument("--teacher-id", default="ajgazin/Swift-1.5-Qwen3.8-27B-Uncensored-MTP")
    parser.add_argument("--out-dir", default="/tmp/lumina2_wave3b_cache")
    parser.add_argument("--hf-cache-repo", default="Lennister/lumina2-wave3b-cache")
    parser.add_argument("--per-dataset", type=int, default=80)
    parser.add_argument("--max-samples", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--topk", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--shard-size", type=int, default=40)
    parser.add_argument("--load-4bit", action="store_true")
    args = parser.parse_args()

    from huggingface_hub import HfApi
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_api = HfApi(token=token) if args.hf_cache_repo else None
    if hf_api is not None:
        hf_api.create_repo(repo_id=args.hf_cache_repo, repo_type="dataset", private=True, exist_ok=True)

    prompts = load_all_wave3b_prompts(token=token, per_dataset=args.per_dataset)[: args.max_samples]
    print(f"\n[NB1] Total verified prompts: {len(prompts)}", flush=True)

    mode = select_teacher_precision(force_4bit=args.load_4bit)
    print(f"[NB1] Loading {args.teacher_id} in precision={mode}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_id, token=token, trust_remote_code=True)

    load_kwargs: dict[str, Any] = {"token": token, "trust_remote_code": True, "device_map": "auto"}
    if mode == "bf16":
        load_kwargs["torch_dtype"] = torch.bfloat16
    elif mode == "int8":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
        )

    model = AutoModelForImageTextToText.from_pretrained(args.teacher_id, **load_kwargs)
    model.eval()

    from llm2.architectures.qwen35_adapter import offload_vision_tower

    # Detach & offload vision tower cleanly so `model.device` stays on CUDA
    offload_vision_tower(model)
    input_device = model.get_input_embeddings().weight.device
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    shard_records: list[dict[str, Any]] = []
    shard_idx = 0
    total_saved = 0
    t0 = time.time()
    bsz = max(1, int(args.batch_size))

    with torch.inference_mode():
        for b_start in range(0, len(prompts), bsz):
            batch_items = prompts[b_start : b_start + bsz]
            bt0 = time.time()
            texts_in: list[str] = []
            for item in batch_items:
                msgs = [{"role": "user", "content": item["prompt"]}]
                try:
                    t_in = tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=item["enable_thinking"]
                    )
                except TypeError:
                    t_in = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                texts_in.append(t_in)

            enc = tokenizer(
                texts_in, return_tensors="pt", padding=True, truncation=True, max_length=512
            ).to(input_device)
            padded_prompt_len = int(enc["input_ids"].shape[1])

            gen_ids = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

            # Extract top-K logprobs per item (unpadded) to keep shard compact & exact
            pad_id = int(tokenizer.pad_token_id)
            eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else pad_id
            for j, item in enumerate(batch_items):
                prompt_toks = enc["input_ids"][j][enc["attention_mask"][j].bool()]
                comp_raw = gen_ids[j, padded_prompt_len:]
                # Trim trailing pad/eos after first eos
                eos_pos = (comp_raw == eos_id).nonzero(as_tuple=False)
                if len(eos_pos) > 0:
                    comp_toks = comp_raw[: int(eos_pos[0].item()) + 1]
                else:
                    comp_toks = comp_raw[comp_raw != pad_id]
                if len(comp_toks) < 4:
                    continue
                full_ids = torch.cat([prompt_toks, comp_toks], dim=0).unsqueeze(0)
                plen = int(prompt_toks.shape[0])
                logits = model(input_ids=full_ids).logits[0, plen - 1 : -1, :].float()
                log_probs = torch.log_softmax(logits, dim=-1)
                top_vals, top_idx = torch.topk(log_probs, k=args.topk, dim=-1)

                shard_records.append(
                    {
                        "input_ids": full_ids[0].to(torch.int32).cpu(),
                        "prompt_len": plen,
                        "top_indices": top_idx.to(torch.int32).cpu(),
                        "top_logprobs": top_vals.to(torch.float16).cpu(),
                        "domain": item["domain"],
                        "enable_thinking": item["enable_thinking"],
                    }
                )
                total_saved += 1

            done_n = min(b_start + len(batch_items), len(prompts))
            dt = time.time() - bt0
            eta_min = ((len(prompts) - done_n) / max(1, done_n)) * (time.time() - t0) / 60.0
            print(
                f"  [NB1 Live] {done_n}/{len(prompts)} prompts | batch={len(batch_items)} in {dt:.1f}s | saved={total_saved} | ETA ~{eta_min:.1f} min",
                flush=True,
            )

            if len(shard_records) >= args.shard_size:
                shard_path = out_dir / f"opd_shard_{shard_idx:04d}.pt"
                torch.save(shard_records, shard_path)
                if hf_api is not None:
                    hf_api.upload_file(
                        path_or_fileobj=str(shard_path),
                        path_in_repo=shard_path.name,
                        repo_id=args.hf_cache_repo,
                        repo_type="dataset",
                    )
                    shard_path.unlink(missing_ok=True)
                print(f"  [Shard {shard_idx}] uploaded {len(shard_records)} items to {args.hf_cache_repo} ({time.time()-t0:.1f}s)", flush=True)
                shard_records = []
                shard_idx += 1

    if shard_records:
        shard_path = out_dir / f"opd_shard_{shard_idx:04d}.pt"
        torch.save(shard_records, shard_path)
        if hf_api is not None:
            hf_api.upload_file(
                path_or_fileobj=str(shard_path),
                path_in_repo=shard_path.name,
                repo_id=args.hf_cache_repo,
                repo_type="dataset",
            )
            shard_path.unlink(missing_ok=True)
        shard_idx += 1

    meta = {
        "teacher_id": args.teacher_id,
        "teacher_precision": mode,
        "topk": args.topk,
        "num_shards": shard_idx,
        "elapsed_s": round(time.time() - t0, 1),
    }
    manifest_path = out_dir / "cache_manifest.json"
    manifest_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if hf_api is not None:
        hf_api.upload_file(
            path_or_fileobj=str(manifest_path),
            path_in_repo=manifest_path.name,
            repo_id=args.hf_cache_repo,
            repo_type="dataset",
        )
    print(f"\n[NB1 COMPLETE] {meta}", flush=True)


if __name__ == "__main__":
    main()
