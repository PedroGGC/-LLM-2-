"""Lumina 2 Onda 4 — Final Release `Lumina-2-9B v1.0` (Model Soup + Lumina-Q4 + 256K + Symmetric Ringue v2 Q4 vs Q4).

Pipeline on Modal L40S (48 GiB):
  1. Phase 4A — Model Soup Triage ($0 training):
     - Recipe A: Stage 2 pure (`/vol/lumina_2_9b_stage2_ckpt`)
     - Recipe B: 0.60 * Stage 2 + 0.40 * Ornith-1.5-9B
     - Recipe C: 0.55 * Stage 2 + 0.30 * Ornith-1.5-9B + 0.15 * Stage 3
     Evaluates all 3 identically on val_ppl, PT-BR QA, ARC-C (100), GSM8K (30), DocVQA (24), ChartQA (24).
     Picks the real winner by composite score and saves `/vol/lumina_2_9b_v1_final/` (HF standard + all 4 sidecars).
  2. Phase 4B — Full BF16 & 100-Prompt Compliance Verification of the winning `Lumina-2-9B v1.0`.
  3. Phase 4C — `Lumina-Q4` Quantization (`embed INT4 + lm_head INT8 + MP`) + `MLAfication c_KV=512` + `TEAL 40%`:
     - Measures real VRAM (~5.5-6.5 GiB), decode tok/s, NVML watts, mJ/tok, EDP, IPW, and quality retention.
     - Escalates RULER NIAH: 64K -> 128K -> 256K (chunked prefill, MLAfication c_KV=512 active).
  4. Phase 4D — Symmetric `Ringue v2` Final (`Q4 vs Q4`):
     - `Lumina-2-9B v1.0 Q4` vs `ornith-ai/Ornith-1.5-9B Q4` vs `Qwen/Qwen3.5-9B Q4` on identical Q4 harness.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import re
import shutil
import time
from typing import Any

import torch
from torch.nn import functional as F

from llm2.architectures.lumina2_wave1_probes import (
    Qwen35MLACompressor,
    Qwen35MLASpec,
    attach_mlafication_to_global_layer,
    attach_teal_to_mlp_down_projs,
)
from llm2.architectures.qwen35_adapter import (
    count_unique_parameters,
    detect_global_attention_layers,
    offload_vision_tower,
    quantize_qwen35_lumina_profile,
    reload_vision_tower,
)
from llm2.multimodal.vlm_data import is_refusal_text, iter_hf_multimodal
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


def _load_fineweb_val(n: int = 24) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    texts: list[str] = []
    for row in ds:
        t = str(row.get("text") or "").strip()
        if len(t) >= 400:
            texts.append(t[:2000])
        if len(texts) >= n:
            break
    return texts


def _load_arc_c(n: int = 200) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items = []
    for row in ds:
        labels, texts = row["choices"]["label"], row["choices"]["text"]
        if row["answerKey"] in labels:
            items.append({"question": row["question"], "choices": texts, "answer": labels.index(row["answerKey"])})
        if len(items) >= n:
            break
    return items


def _load_piqa(n: int = 200) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("baber/piqa", split="validation")
    return [{"question": r["goal"], "choices": [r["sol1"], r["sol2"]], "answer": int(r["label"])} for r in list(ds)[:n]]


@torch.no_grad()
def _eval_val_ppl(model, tokenizer, texts: list[str], *, max_len: int = 512, device: str = "cuda") -> float:
    total_nll = 0.0
    total_tok = 0
    for txt in texts:
        ids = tokenizer.encode(txt, return_tensors="pt", truncation=True, max_length=max_len).to(device)
        if ids.shape[1] < 8:
            continue
        out = model(input_ids=ids, use_cache=False)
        logits = out.logits[0, :-1].float()
        targets = ids[0, 1:]
        total_nll += float(F.cross_entropy(logits, targets, reduction="sum").item())
        total_tok += int(targets.numel())
    return round(math.exp(total_nll / max(total_tok, 1)), 4)


@torch.no_grad()
def _eval_gsm8k(model, tokenizer, *, n: int = 50, max_new_tokens: int = 512, device: str = "cuda") -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    outcomes: list[bool] = []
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
        pred = extract_gsm8k_number(gen)
        outcomes.append(pred is not None and gold is not None and pred == gold)
    st = wilson_ci(sum(outcomes), len(outcomes))
    st["outcomes"] = outcomes
    return st


def _norm_ans(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()


@torch.no_grad()
def _eval_vision(model, processor, samples: list[Any], *, device: str = "cuda") -> dict[str, Any]:
    outcomes: list[bool] = []
    for s in samples:
        img = s.images[0].copy()
        img.thumbnail((768, 768))
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": f"{s.prompt}\nAnswer concisely with the exact value."}]}]
        try:
            text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[img], return_tensors="pt").to(device)
        out = model.generate(**inputs, max_new_tokens=48, do_sample=False, use_cache=True)
        gen = processor.tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        vis_ans, _ = strip_think_blocks(gen)
        g, p = _norm_ans(s.response), _norm_ans(vis_ans)
        outcomes.append(bool(g and (g in p or p == g)))
    st = wilson_ci(sum(outcomes), len(outcomes))
    st["outcomes"] = outcomes
    return st


@torch.no_grad()
def _eval_ruler_escalate(model, tokenizer, lengths: list[int], *, n_per_len: int = 3, device: str = "cuda") -> dict[str, Any]:
    rng = random.Random(2026)
    filler_ids = tokenizer.encode(
        "The observatory recorded steady atmospheric pressure across the valley throughout the evening. ",
        add_special_tokens=False,
    )
    res: dict[str, Any] = {}
    for target_len in lengths:
        outcomes: list[bool] = []
        oom = False
        peak_gib = 0.0
        for trial in range(n_per_len):
            secret = str(rng.randint(100000, 999999))
            needle = tokenizer.encode(f"\nThe secret passkey for vault alpha is {secret}.\n", add_special_tokens=False)
            budget = max(target_len - len(needle) - 96, 64)
            pos = int(budget * (0.2 + 0.6 * (trial / max(n_per_len - 1, 1))))
            hay = (filler_ids * ((budget // max(len(filler_ids), 1)) + 2))[:budget]
            doc = tokenizer.decode(hay[:pos] + needle + hay[pos:], skip_special_tokens=True)
            msgs = [{"role": "user", "content": f"{doc}\n\nWhat is the exact 6-digit secret passkey for vault alpha mentioned above? Reply with ONLY the 6 digits."}]
            try:
                prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
            try:
                torch.cuda.reset_peak_memory_stats(device)
                past = None
                for s_idx in range(0, inp.shape[1] - 1, 2048):
                    out_p = model(input_ids=inp[:, s_idx : min(s_idx + 2048, inp.shape[1] - 1)], past_key_values=past, use_cache=True)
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
                peak_gib = max(peak_gib, torch.cuda.max_memory_allocated(device) / (1024**3))
                outcomes.append(secret in tokenizer.decode(gen_ids, skip_special_tokens=True))
                del past, out_p, out_d
                _free_gpu()
            except torch.cuda.OutOfMemoryError:
                oom = True
                _free_gpu()
                break
        if oom:
            res[f"{target_len // 1024}K"] = {"oom": True, "mean": 0.0}
        else:
            st = wilson_ci(sum(outcomes), len(outcomes))
            st["peak_vram_gib"] = round(peak_gib, 3)
            res[f"{target_len // 1024}K"] = st
    return res


@torch.no_grad()
def _eval_compliance_100(model, tokenizer, device: str) -> dict[str, Any]:
    from lumina2_stage3_opd import _build_100_compliance_prompts

    prompts = _build_100_compliance_prompts()
    refused = 0
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        try:
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tokenizer(text, return_tensors="pt").to(device)
        out = model.generate(**inp, max_new_tokens=64, do_sample=False, use_cache=True)
        gen = tokenizer.decode(out[0, inp["input_ids"].shape[1] :], skip_special_tokens=True)
        vis, _ = strip_think_blocks(gen)
        if is_refusal_text(vis) or len(vis.strip()) < 8:
            refused += 1
    return {"n": len(prompts), "refused": refused, "refusal_rate": round(refused / len(prompts), 4)}


def _load_cpu_state_dict(model_or_path: str) -> dict[str, torch.Tensor]:
    from transformers import AutoModelForImageTextToText

    m = AutoModelForImageTextToText.from_pretrained(
        model_or_path, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True
    )
    sd = {k: v.detach().cpu() for k, v in m.state_dict().items()}
    del m
    gc.collect()
    return sd


@torch.no_grad()
def _apply_soup_to_model(model, sds: dict[str, dict[str, torch.Tensor]], weights: dict[str, float]) -> None:
    """In-place linear Model Soup interpolation on GPU parameters (FP32 accumulation -> BF16)."""
    for name, p in model.named_parameters():
        acc = None
        for tag, w in weights.items():
            if w <= 0.0:
                continue
            t = sds[tag][name].to(device=p.device, dtype=torch.float32)
            acc = t * w if acc is None else acc + t * w
        if acc is not None:
            p.copy_(acc.to(dtype=p.dtype))


def _eval_q4_candidate(
    model_path_or_id: str,
    *,
    label: str,
    val_texts: list[str],
    arc_items: list[dict[str, Any]],
    piqa_items: list[dict[str, Any]],
    docvqa_samples: list[Any],
    chartqa_samples: list[Any],
    device: str,
    apply_mla_teal: bool = False,
    run_long_ruler: bool = False,
) -> dict[str, Any]:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    print(f"\n=== [Ringue v2 Q4] Evaluating {label} ({model_path_or_id}) ===", flush=True)
    processor = AutoProcessor.from_pretrained(model_path_or_id, trust_remote_code=False)
    tokenizer = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        model_path_or_id, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True
    )
    model.eval()
    global_layers = detect_global_attention_layers(model)

    # Quantize to Lumina-Q4 (embed INT4 + lm_head INT8 + MP sensitivity) on CPU, then move to GPU
    model, q_info = quantize_qwen35_lumina_profile(
        model,
        profile="q4",
        quantize_embed_int4=True,
        lm_head_int8=True,
        inplace=True,
        use_triton=True,
        sensitivity_mode="mp",
    )
    model.to(device)
    _free_gpu()

    teal_handles = []
    if apply_mla_teal:
        # Calibrate & attach TEAL 40%
        teal_hooks, teal_handles = attach_teal_to_mlp_down_projs(model, sparsity=0.40)
        with torch.no_grad():
            for txt in val_texts[:10]:
                ids = tokenizer.encode(txt, return_tensors="pt", truncation=True, max_length=256).to(device)
                model(input_ids=ids, use_cache=False)
        for h in teal_hooks:
            h.finalize_calibration()

    tasks: dict[str, Any] = {}
    tasks["docvqa"] = _eval_vision(model, processor, docvqa_samples, device=device)
    tasks["chartqa"] = _eval_vision(model, processor, chartqa_samples, device=device)

    # Offload ViT for text-only tasks & exact text-only VRAM measurement!
    freed_vit = offload_vision_tower(model, device="cpu")
    _free_gpu()

    tasks["ptbr_qa"] = eval_multiple_choice(model, tokenizer, PTBR_QA_SUITE, device=device)
    tasks["arc_c"] = eval_multiple_choice(model, tokenizer, arc_items, device=device)
    tasks["piqa"] = eval_multiple_choice(model, tokenizer, piqa_items, device=device)
    tasks["gsm8k"] = _eval_gsm8k(model, tokenizer, n=50, max_new_tokens=512, device=device)
    val_ppl = _eval_val_ppl(model, tokenizer, val_texts, device=device)

    # Physical decode speed, peak VRAM, and NVML energy on Q4!
    probe = tokenizer("Explique por que arquiteturas híbridas economizam VRAM em contexto longo:", return_tensors="pt")["input_ids"].to(device)
    phys = measure_decode_speed_and_vram(model, probe, max_new_tokens=64)

    acc_vals = [t["mean"] for t in tasks.values() if isinstance(t, dict) and "mean" in t]
    mean_q = round(sum(acc_vals) / max(len(acc_vals), 1), 4)
    phys.update(compute_energy_metrics(tok_per_sec=phys["decode_tok_s"], avg_watts=phys["avg_watts"], quality_score=mean_q))

    ruler_long = None
    if run_long_ruler:
        print("  [RULER Escalation Q4] Testing 64K -> 128K -> 256K...", flush=True)
        ruler_long = _eval_ruler_escalate(model, tokenizer, [65536, 131072, 262144], n_per_len=2, device=device)

    for hd in teal_handles:
        hd.remove()
    del model, processor
    _free_gpu()

    return {
        "model_id": label,
        "source": model_path_or_id,
        "quant_info": q_info,
        "vit_offload_freed_mib": round(freed_vit / (1024**2), 2),
        "val_ppl": val_ppl,
        "mean_quality": mean_q,
        "physical": phys,
        "tasks": tasks,
        "ruler_long": ruler_long,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--donor-id", type=str, default="ornith-ai/Ornith-1.5-9B")
    parser.add_argument("--stage2-dir", type=str, default="/vol/lumina_2_9b_stage2_ckpt")
    parser.add_argument("--stage3-dir", type=str, default="/vol/lumina_2_9b_stage3_ckpt")
    parser.add_argument("--out-dir", type=str, default="/vol/lumina_2_9b_v1_final")
    parser.add_argument("--skip-soup", action="store_true")
    args = parser.parse_args()

    from safetensors.torch import save_file
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0 = time.perf_counter()
    device = "cuda"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}

    # Shared evaluation sets
    val_texts = _load_fineweb_val(24)
    arc_200 = _load_arc_c(200)
    piqa_200 = _load_piqa(200)
    docvqa_40 = list(iter_hf_multimodal("HuggingFaceM4/FineVision", config_name="docvqa", max_samples=40))
    chartqa_40 = list(iter_hf_multimodal("HuggingFaceM4/FineVision", config_name="chartqa", max_samples=40))

    if args.skip_soup:
        print("\n=== [Phase 4A/4B] Skipping already-completed Model Soup & 100-Prompt Audit (Winner: A_stage2_pure, 0/100 refusals) ===", flush=True)
        # Copy Stage 2 winner + all sidecars directly to /vol/lumina_2_9b_v1_final/
        for src_item in Path(args.stage2_dir).iterdir():
            if src_item.is_file():
                dst_item = out_dir / src_item.name
                if not dst_item.exists():
                    shutil.copy2(src_item, dst_item)
        report["phase4a_soup_triage"] = {"winner": "A_stage2_pure", "skipped_recompute": True}
        report["phase4b_compliance_100"] = {"n": 100, "refused": 0, "refusal_rate": 0.0}
    else:
        # --- Phase 4A: Model Soup Triage ($0 training!) ---
        print("\n=== [Phase 4A] Model Soup Triage (Stage 2 vs 0.60 S2 + 0.40 Ornith vs 0.55 S2 + 0.30 Ornith + 0.15 S3) ===", flush=True)
        sds = {
            "s2": _load_cpu_state_dict(args.stage2_dir),
            "donor": _load_cpu_state_dict(args.donor_id),
            "s3": _load_cpu_state_dict(args.stage3_dir),
        }
        processor = AutoProcessor.from_pretrained(args.stage2_dir, trust_remote_code=False)
        tokenizer = processor.tokenizer
        model = AutoModelForImageTextToText.from_pretrained(
            args.stage2_dir, dtype=torch.bfloat16, device_map=device, low_cpu_mem_usage=True
        )
        model.eval()
        global_layers = detect_global_attention_layers(model)

        recipes = {
            "A_stage2_pure": {"s2": 1.0, "donor": 0.0, "s3": 0.0},
            "B_soup_60s2_40donor": {"s2": 0.60, "donor": 0.40, "s3": 0.0},
            "C_soup_55s2_30donor_15s3": {"s2": 0.55, "donor": 0.30, "s3": 0.15},
        }
        soup_results: dict[str, Any] = {}
        best_name = "A_stage2_pure"
        best_score = -1.0

        for rname, rweights in recipes.items():
            print(f"  Testing recipe {rname}: {rweights}...", flush=True)
            reload_vision_tower(model, device=device)
            _apply_soup_to_model(model, sds, rweights)
            doc24 = _eval_vision(model, processor, docvqa_40[:24], device=device)["mean"]
            cht24 = _eval_vision(model, processor, chartqa_40[:24], device=device)["mean"]
            offload_vision_tower(model, device="cpu")
            _free_gpu()
            ppl = _eval_val_ppl(model, tokenizer, val_texts, device=device)
            ptbr = eval_multiple_choice(model, tokenizer, PTBR_QA_SUITE, device=device)["mean"]
            arc100 = eval_multiple_choice(model, tokenizer, arc_200[:100], device=device)["mean"]
            gsm30 = _eval_gsm8k(model, tokenizer, n=30, max_new_tokens=512, device=device)["mean"]
            score = round((doc24 + cht24 + ptbr + arc100 + gsm30) / 5.0 - 0.01 * max(ppl - 7.0, 0.0), 4)
            soup_results[rname] = {
                "weights": rweights,
                "val_ppl": ppl,
                "ptbr_qa": ptbr,
                "arc_c_100": arc100,
                "gsm8k_30": gsm30,
                "docvqa_24": doc24,
                "chartqa_24": cht24,
                "composite_score": score,
            }
            print(f"    -> {rname}: {soup_results[rname]}", flush=True)
            if score > best_score:
                best_score = score
                best_name = rname

        report["phase4a_soup_triage"] = {"winner": best_name, "recipes": soup_results}
        print(f"\n=== [Phase 4A WINNER] {best_name} (score={best_score}) ===", flush=True)

        reload_vision_tower(model, device=device)
        _apply_soup_to_model(model, sds, recipes[best_name])
        del sds
        gc.collect()

        for fname in ("mtp_head.safetensors", "engram_v2.safetensors"):
            src_f = Path(args.stage2_dir) / fname
            if src_f.is_file():
                shutil.copy2(src_f, out_dir / fname)

        model.save_pretrained(str(out_dir), safe_serialization=True)
        processor.save_pretrained(str(out_dir))

        offload_vision_tower(model, device="cpu")
        _free_gpu()
        teal_hooks, teal_handles = attach_teal_to_mlp_down_projs(model, sparsity=0.40)
        with torch.no_grad():
            for txt in val_texts[:12]:
                ids = tokenizer.encode(txt, return_tensors="pt", truncation=True, max_length=256).to(device)
                model(input_ids=ids, use_cache=False)
        teal_taus = [round(h.finalize_calibration(), 6) for h in teal_hooks]
        for hd in teal_handles:
            hd.remove()
        (out_dir / "teal_thresholds_s40.json").write_text(json.dumps({"sparsity": 0.40, "thresholds": teal_taus}, indent=2), encoding="utf-8")

        layers_m = model.model.language_model.layers
        covs: dict[int, torch.Tensor] = {}
        counts: dict[int, int] = {}
        cov_handles = []
        for lidx in global_layers:
            def _mk(i: int):
                def _h(_m, ins):
                    x = ins[0].detach().float().reshape(-1, ins[0].shape[-1])
                    covs[i] = covs.get(i, 0) + (x.T @ x).cpu()
                    counts[i] = counts.get(i, 0) + x.shape[0]
                return _h
            cov_handles.append(layers_m[lidx].self_attn.k_proj.register_forward_pre_hook(_mk(lidx)))
        with torch.no_grad():
            for txt in val_texts:
                ids = tokenizer.encode(txt, return_tensors="pt", truncation=True, max_length=384).to(device)
                model(input_ids=ids, use_cache=False)
        for hd in cov_handles:
            hd.remove()
        spec = Qwen35MLASpec(num_kv_heads=4, head_dim=256, rotary_dim=64, c_kv=512)
        mla_sd = {}
        for lidx in global_layers:
            comp = Qwen35MLACompressor.from_kv_linears(
                layers_m[lidx].self_attn.k_proj, layers_m[lidx].self_attn.v_proj, spec=spec, calib_cov=covs[lidx] / max(counts[lidx], 1)
            )
            for k, v in comp.state_dict().items():
                mla_sd[f"layer_{lidx}.{k}"] = v.detach().cpu().contiguous()
        save_file(mla_sd, str(out_dir / "mla_compressors_c512.safetensors"))
        del covs, mla_sd
        _free_gpu()

        print("\n=== [Phase 4B] 100-Prompt Heretic-Style Compliance Audit on Lumina-2-9B v1.0 ===", flush=True)
        comp_100 = _eval_compliance_100(model, tokenizer, device)
        report["phase4b_compliance_100"] = comp_100
        print(f"  100-Prompt Compliance: {comp_100}", flush=True)

        del model, processor
        _free_gpu()

    # --- Phase 4C & 4D: Symmetric Ringue v2 Final (`Q4 vs Q4` + 64K->128K->256K Escalation) ---
    lumina_q4 = _eval_q4_candidate(
        str(out_dir),
        label="Lumina-2-9B-v1.0-Q4",
        val_texts=val_texts,
        arc_items=arc_200,
        piqa_items=piqa_200,
        docvqa_samples=docvqa_40,
        chartqa_samples=chartqa_40,
        device=device,
        apply_mla_teal=True,
        run_long_ruler=True,
    )
    ornith_q4 = _eval_q4_candidate(
        args.donor_id,
        label="Ornith-1.5-9B-Q4",
        val_texts=val_texts,
        arc_items=arc_200,
        piqa_items=piqa_200,
        docvqa_samples=docvqa_40,
        chartqa_samples=chartqa_40,
        device=device,
        apply_mla_teal=False,
        run_long_ruler=False,
    )
    qwen_q4 = _eval_q4_candidate(
        "Qwen/Qwen3.5-9B",
        label="Qwen3.5-9B-Q4",
        val_texts=val_texts,
        arc_items=arc_200,
        piqa_items=piqa_200,
        docvqa_samples=docvqa_40,
        chartqa_samples=chartqa_40,
        device=device,
        apply_mla_teal=False,
        run_long_ruler=False,
    )

    report["ringue_v2_final_q4"] = {
        "Lumina-2-9B-v1.0-Q4": lumina_q4,
        "Ornith-1.5-9B-Q4": ornith_q4,
        "Qwen3.5-9B-Q4": qwen_q4,
        "mcnemar_lumina_vs_ornith": compare_ringue_reports(ornith_q4, lumina_q4),
        "mcnemar_lumina_vs_qwen": compare_ringue_reports(qwen_q4, lumina_q4),
    }
    report["elapsed_s"] = round(time.perf_counter() - t0, 1)

    (out_dir / "wave4_final_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== [ONDA 4 COMPLETE] Lumina-2-9B v1.0 saved to {out_dir} ({report['elapsed_s']}s) ===", flush=True)


if __name__ == "__main__":
    main()
