"""Onda 0 — Ringue v2 Head-to-Head Donor Faceoff: Qwen/Qwen3.5-9B vs ornith-ai/Ornith-1.5-9B.

Evaluates both donors identically across multiple independent domains (never a single task):
  1. PT-BR QA & Reasoning (16 deterministic items + Wilson 95% CI)
  2. English Science/Commonsense QA: ARC-Challenge (N=200) + PIQA (N=200)
  3. Generative Math Reasoning: GSM8K (N=60, 512 tok budget, chat template, tracks <think> chars)
  4. Vision Understanding: FineVision DocVQA (N=40) + ChartQA (N=40)
  5. Long-Context Retrieval: RULER Needle-in-a-Haystack at 4K, 16K, 32K, 64K (chunked prefill)
  6. Physical Efficiency & Diagnostics: VRAM, decode tok/s, mJ/tok, EDP, IPW, Hurst H, MTP/Visual integrity

Saves full JSON report + paired McNemar comparison table.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any

import torch

from llm2.architectures.qwen35_adapter import (
    count_unique_parameters,
    detect_global_attention_layers,
    extract_mtp_state_dict,
    offload_vision_tower,
    quantize_qwen35_lumina_profile,
    reload_vision_tower,
)
from llm2.multimodal.vlm_data import iter_hf_multimodal
from llm2.research.ringue_v2 import (
    PTBR_QA_SUITE,
    compare_ringue_reports,
    compute_energy_metrics,
    eval_multiple_choice,
    extract_gsm8k_number,
    hurst_exponent_rs,
    measure_decode_speed_and_vram,
    strip_think_blocks,
    wilson_ci,
)


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _load_arc_c(n: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items = []
    for row in ds:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        if row["answerKey"] not in labels:
            continue
        items.append({"question": row["question"], "choices": texts, "answer": labels.index(row["answerKey"])})
        if len(items) >= n:
            break
    return items


def _load_piqa(n: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("baber/piqa", split="validation")
    items = []
    for row in ds:
        items.append({"question": row["goal"], "choices": [row["sol1"], row["sol2"]], "answer": int(row["label"])})
        if len(items) >= n:
            break
    return items


@torch.no_grad()
def _eval_gsm8k(model, tokenizer, *, n: int, max_new_tokens: int, device: str) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    outcomes: list[bool] = []
    think_chars_list: list[int] = []
    for idx, row in enumerate(ds):
        if idx >= n:
            break
        gold = extract_gsm8k_number(row["answer"])
        msgs = [
            {"role": "system", "content": "Solve the math problem step by step and finish with #### <number>."},
            {"role": "user", "content": row["question"]},
        ]
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tokenizer(prompt, return_tensors="pt").to(device)
        out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        gen = tokenizer.decode(out[0, inp["input_ids"].shape[1] :], skip_special_tokens=True)
        _, t_chars = strip_think_blocks(gen)
        think_chars_list.append(t_chars)
        pred = extract_gsm8k_number(gen)
        outcomes.append(pred is not None and gold is not None and pred == gold)
    stats = wilson_ci(sum(outcomes), len(outcomes))
    stats["avg_think_chars"] = round(sum(think_chars_list) / max(len(think_chars_list), 1), 1)
    stats["outcomes"] = outcomes
    return stats


def _norm_ans(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()


@torch.no_grad()
def _eval_vision_finevision(model, processor, *, config_name: str, n: int, device: str) -> dict[str, Any]:
    samples = list(iter_hf_multimodal("HuggingFaceM4/FineVision", config_name=config_name, max_samples=n))
    outcomes: list[bool] = []
    for s in samples:
        img = s.images[0]
        img.thumbnail((768, 768))
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": f"{s.prompt}\nAnswer concisely with the exact value."},
                ],
            }
        ]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[img], return_tensors="pt").to(device)
        out = model.generate(**inputs, max_new_tokens=64, do_sample=False, use_cache=True)
        gen = processor.tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        vis_ans, _ = strip_think_blocks(gen)
        gold_n = _norm_ans(s.response)
        pred_n = _norm_ans(vis_ans)
        ok = bool(gold_n and (gold_n in pred_n or pred_n == gold_n))
        outcomes.append(ok)
    stats = wilson_ci(sum(outcomes), len(outcomes))
    stats["outcomes"] = outcomes
    return stats


@torch.no_grad()
def _eval_ruler_niah(model, tokenizer, *, lengths: list[int], n_per_len: int, device: str) -> dict[str, Any]:
    rng = random.Random(2026)
    filler_ids = tokenizer.encode(
        "The observatory recorded steady atmospheric pressure across the valley throughout the evening. ",
        add_special_tokens=False,
    )
    results: dict[str, Any] = {}
    for target_len in lengths:
        outcomes: list[bool] = []
        oom = False
        for trial in range(n_per_len):
            secret = str(rng.randint(100000, 999999))
            needle = tokenizer.encode(f"\nThe secret passkey for vault alpha is {secret}.\n", add_special_tokens=False)
            budget = max(target_len - len(needle) - 96, 64)
            pos = int(budget * (0.2 + 0.6 * (trial / max(n_per_len - 1, 1))))
            reps = (budget // max(len(filler_ids), 1)) + 2
            hay = (filler_ids * reps)[:budget]
            doc_text = tokenizer.decode(hay[:pos] + needle + hay[pos:], skip_special_tokens=True)
            msgs = [
                {
                    "role": "user",
                    "content": (
                        f"{doc_text}\n\n"
                        "What is the exact 6-digit secret passkey for vault alpha mentioned above? "
                        "Reply with ONLY the 6 digits and nothing else."
                    ),
                }
            ]
            try:
                prompt = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
            try:
                # Chunked prefill to avoid peak activation OOM at 32K-64K
                past = None
                chunk = 2048
                for s_idx in range(0, inp.shape[1] - 1, chunk):
                    part = inp[:, s_idx : min(s_idx + chunk, inp.shape[1] - 1)]
                    out_p = model(input_ids=part, past_key_values=past, use_cache=True)
                    past = out_p.past_key_values
                last_tok = inp[:, -1:]
                gen_ids = []
                for _ in range(24):
                    out_d = model(input_ids=last_tok, past_key_values=past, use_cache=True)
                    past = out_d.past_key_values
                    nxt = out_d.logits[:, -1, :].float().argmax(dim=-1, keepdim=True)
                    gen_ids.append(int(nxt.item()))
                    last_tok = nxt
                    if nxt.item() == getattr(tokenizer, "eos_token_id", -1):
                        break
                ans = tokenizer.decode(gen_ids, skip_special_tokens=True)
                outcomes.append(secret in ans)
                del past, out_p, out_d
                _free_gpu()
            except torch.cuda.OutOfMemoryError:
                oom = True
                _free_gpu()
                break
        if oom:
            results[f"{target_len // 1024}K"] = {"oom": True, "outcomes": []}
        else:
            st = wilson_ci(sum(outcomes), len(outcomes))
            st["outcomes"] = outcomes
            results[f"{target_len // 1024}K"] = st
    return results


@torch.no_grad()
def _eval_hurst_nll(model, tokenizer, *, device: str) -> float | None:
    text = (
        "A arquitetura híbrida combina camadas recorrentes lineares com camadas de atenção global. "
        "Esse desenho reduz drasticamente o consumo de memória em contextos longos sem sacrificar a recuperação exata. "
    ) * 8
    ids = tokenizer.encode(text, return_tensors="pt").to(device)
    out = model(input_ids=ids, use_cache=False)
    logits = out.logits[0, :-1].float()
    targets = ids[0, 1:]
    nlls = torch.nn.functional.cross_entropy(logits, targets, reduction="none").cpu().tolist()
    return hurst_exponent_rs(nlls)


def evaluate_donor(model_id: str, args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t_start = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3) if device == "cuda" else 0.0
    use_q4 = bool(args.force_q4 or (device == "cuda" and vram_gib < 21.0))

    print(f"\n=== [Ringue v2] Loading {model_id} (device={device}, vram={vram_gib:.1f}GiB, q4={use_q4}) ===", flush=True)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=False)
    tokenizer = processor.tokenizer
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="cpu" if use_q4 else device,
        low_cpu_mem_usage=True,
    )
    model.eval()
    params_info = count_unique_parameters(model)
    global_layers = detect_global_attention_layers(model)
    mtp_count = len(extract_mtp_state_dict(model))

    quant_info = None
    if use_q4:
        model, quant_info = quantize_qwen35_lumina_profile(
            model,
            profile="q4",
            quantize_embed_int4=True,
            lm_head_int8=True,
            inplace=True,
            use_triton=True,
        )
        model.to(device)

    tasks: dict[str, Any] = {}
    # 1. Vision first (while ViT is on GPU)
    if args.n_vision > 0:
        print(f"  [1/6] Vision DocVQA & ChartQA (N={args.n_vision})...", flush=True)
        tasks["docvqa"] = _eval_vision_finevision(model, processor, config_name="docvqa", n=args.n_vision, device=device)
        tasks["chartqa"] = _eval_vision_finevision(model, processor, config_name="chartqa", n=args.n_vision, device=device)
        _free_gpu()

    # Offload ViT for text-only tasks to verify real VRAM savings!
    freed_vit_bytes = offload_vision_tower(model, device="cpu")
    _free_gpu()

    # 2. PT-BR QA
    print(f"  [2/6] PT-BR QA (N={len(PTBR_QA_SUITE)})...", flush=True)
    tasks["ptbr_qa"] = eval_multiple_choice(model, tokenizer, PTBR_QA_SUITE, device=device)

    # 3. ARC-C & PIQA
    if args.n_qa > 0:
        print(f"  [3/6] ARC-C & PIQA (N={args.n_qa})...", flush=True)
        tasks["arc_c"] = eval_multiple_choice(model, tokenizer, _load_arc_c(args.n_qa), device=device)
        tasks["piqa"] = eval_multiple_choice(model, tokenizer, _load_piqa(args.n_qa), device=device)

    # 4. GSM8K generative
    if args.n_gsm8k > 0:
        print(f"  [4/6] GSM8K generative (N={args.n_gsm8k}, max_tok=512)...", flush=True)
        tasks["gsm8k"] = _eval_gsm8k(model, tokenizer, n=args.n_gsm8k, max_new_tokens=512, device=device)

    # 5. RULER 4K..64K
    ruler_lens = [int(x) for x in args.ruler_lengths.split(",") if x.strip()]
    if ruler_lens and args.n_ruler > 0:
        print(f"  [5/6] RULER NIAH {ruler_lens} (N={args.n_ruler}/len)...", flush=True)
        ruler_res = _eval_ruler_niah(model, tokenizer, lengths=ruler_lens, n_per_len=args.n_ruler, device=device)
        for k_len, v_len in ruler_res.items():
            tasks[f"ruler_{k_len}"] = v_len

    # 6. Physical telemetry + Hurst H
    print("  [6/6] Physical decode telemetry & Hurst H...", flush=True)
    probe_inp = tokenizer("Explain why hybrid linear-global attention saves VRAM:", return_tensors="pt")["input_ids"].to(device)
    phys = measure_decode_speed_and_vram(model, probe_inp, max_new_tokens=64)
    hurst_h = _eval_hurst_nll(model, tokenizer, device=device)

    # Composite quality score for IPW
    acc_vals = [t["mean"] for t in tasks.values() if isinstance(t, dict) and "mean" in t]
    mean_quality = round(sum(acc_vals) / max(len(acc_vals), 1), 4)
    energy = compute_energy_metrics(tok_per_sec=phys["decode_tok_s"], avg_watts=phys["avg_watts"], quality_score=mean_quality)
    phys.update(energy)

    reload_vision_tower(model, device="cpu")
    del model, processor
    _free_gpu()

    return {
        "model_id": model_id,
        "quantized_q4": use_q4,
        "quant_info": quant_info,
        "params": params_info,
        "global_layers": global_layers,
        "mtp_tensor_count": mtp_count,
        "vit_offload_freed_mib": round(freed_vit_bytes / (1024**2), 2),
        "mean_quality": mean_quality,
        "hurst_h": hurst_h,
        "physical": phys,
        "tasks": tasks,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="Qwen/Qwen3.5-9B,ornith-ai/Ornith-1.5-9B")
    parser.add_argument("--n-qa", type=int, default=200)
    parser.add_argument("--n-gsm8k", type=int, default=50)
    parser.add_argument("--n-vision", type=int, default=40)
    parser.add_argument("--n-ruler", type=int, default=4)
    parser.add_argument("--ruler-lengths", type=str, default="4096,16384,32768,65536")
    parser.add_argument("--force-q4", action="store_true")
    parser.add_argument("--out", type=str, default="scratch/ringue_v2_donor_faceoff.json")
    args = parser.parse_args()

    model_ids = [m.strip() for m in args.models.split(",") if m.strip()]
    reports = [evaluate_donor(mid, args) for mid in model_ids]
    payload: dict[str, Any] = {"reports": reports}
    if len(reports) == 2:
        payload["comparison"] = compare_ringue_reports(reports[0], reports[1])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Saved Ringue v2 report to {out_path} ===", flush=True)
    for r in reports:
        summary = {k: v.get("mean") for k, v in r["tasks"].items() if isinstance(v, dict) and "mean" in v}
        print(f"  {r['model_id']}: mean={r['mean_quality']} | hurst={r['hurst_h']} | phys={r['physical']} | {summary}", flush=True)
    if "comparison" in payload:
        print("  McNemar:", json.dumps(payload["comparison"], indent=2), flush=True)


if __name__ == "__main__":
    main()
