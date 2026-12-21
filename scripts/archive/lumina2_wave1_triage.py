"""Lumina 2 Onda 1 — Isolated Go/No-Go Triage over winning donor `ornith-ai/Ornith-1.5-9B`.

Measures:
  0. Baseline `Ornith-1.5-9B` BF16:
     - Corrected RULER NIAH 4K/16K/32K/64K (chat template + enable_thinking=False)
     - FineWeb-Edu validation PPL (FP32 NLL, N=48 passages)
     - Vision DocVQA (N=24) + PT-BR QA (N=16) + ARC-C (N=100)
     - Direct extraction check of all 15 native `mtp.*` tensors from HF cache shards
  1. Exp C — TEAL Training-Free Sparsity (30% & 40% on FFN `mlp.down_proj`):
     - Zero-training Val PPL, ARC-C (N=100), PT-BR QA, realized sparsity
  2. Exp B — Adapted Qwen3.5 MLAfication (`c_KV=512`, `k_R=64` mRoPE intact, 8 global layers):
     - Calibrated SVDLLM whitening on 32 sequences -> Val PPL, RULER 4K/16K/64K, Vision DocVQA (N=24)
  3. Exp A (Scalar-CKDA Sign Gauge) + Exp D (BlockAttnRes vs CanonConv1D):
     - Live CUDA BF16 micro-adaptation probe (Parity-64 + gradient finiteness + Step-0 identity)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any

import torch
from torch.nn import functional as F

from llm2.architectures.lumina2_wave1_probes import (
    BlockAttnRes,
    CanonConv1D,
    Qwen35MLASpec,
    ScalarCKDASignGauge,
    apply_sign_gauge_to_qk,
    attach_mlafication_to_global_layer,
    attach_teal_to_mlp_down_projs,
)
from llm2.architectures.qwen35_adapter import (
    detect_global_attention_layers,
    extract_mtp_state_dict,
    offload_vision_tower,
    reload_vision_tower,
)
from llm2.multimodal.vlm_data import iter_hf_multimodal
from llm2.research.ringue_v2 import (
    PTBR_QA_SUITE,
    eval_multiple_choice,
    strip_think_blocks,
    wilson_ci,
)


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _load_fineweb_passages(n: int = 48) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    texts: list[str] = []
    for row in ds:
        txt = str(row.get("text") or "").strip()
        if len(txt) >= 400:
            texts.append(txt[:2000])
        if len(texts) >= n:
            break
    return texts


def _load_arc_c(n: int = 100) -> list[dict[str, Any]]:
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
        loss = F.cross_entropy(logits, targets, reduction="sum")
        total_nll += float(loss.item())
        total_tok += int(targets.numel())
    return round(math.exp(total_nll / max(total_tok, 1)), 4)


def _norm_ans(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()


@torch.no_grad()
def _eval_docvqa(model, processor, samples: list[Any], *, device: str = "cuda") -> dict[str, Any]:
    outcomes: list[bool] = []
    for s in samples:
        img = s.images[0].copy()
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
        try:
            text = processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[img], return_tensors="pt").to(device)
        out = model.generate(**inputs, max_new_tokens=48, do_sample=False, use_cache=True)
        gen = processor.tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        vis_ans, _ = strip_think_blocks(gen)
        gold_n = _norm_ans(s.response)
        pred_n = _norm_ans(vis_ans)
        outcomes.append(bool(gold_n and (gold_n in pred_n or pred_n == gold_n)))
    st = wilson_ci(sum(outcomes), len(outcomes))
    st["outcomes"] = outcomes
    return st


@torch.no_grad()
def _eval_ruler_niah_fixed(
    model,
    tokenizer,
    *,
    lengths: list[int],
    n_per_len: int = 4,
    device: str = "cuda",
) -> dict[str, Any]:
    rng = random.Random(2026)
    filler_ids = tokenizer.encode(
        "The observatory recorded steady atmospheric pressure across the valley throughout the evening. ",
        add_special_tokens=False,
    )
    results: dict[str, Any] = {}
    for target_len in lengths:
        outcomes: list[bool] = []
        sample_outputs: list[str] = []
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
            ans = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            outcomes.append(secret in ans)
            if len(sample_outputs) < 2:
                sample_outputs.append(f"gold={secret} pred={ans[:40]!r}")
            del past, out_p, out_d
            _free_gpu()
        st = wilson_ci(sum(outcomes), len(outcomes))
        st["samples"] = sample_outputs
        results[f"{target_len // 1024}K"] = st
    return results


def _run_cuda_micro_probes(device: str) -> dict[str, Any]:
    """Verify Exp A (Scalar-CKDA sign gauge on Parity-64) & Exp D (BlockAttnRes vs Canon) on CUDA."""
    torch.manual_seed(42)
    # Exp A: Parity-64 with positive decay + ScalarCKDASignGauge
    d = 32
    gauge = ScalarCKDASignGauge(d, 4, init_bias=0.0).to(device)
    emb = torch.nn.Embedding(2, d).to(device)
    k_proj = torch.nn.Linear(d, 4 * 8, bias=False).to(device)
    v_proj = torch.nn.Linear(d, 4 * 8, bias=False).to(device)
    q_proj = torch.nn.Linear(d, 4 * 8, bias=False).to(device)
    head = torch.nn.Linear(4 * 8, 2).to(device)
    params = list(gauge.parameters()) + list(emb.parameters()) + list(k_proj.parameters()) + list(v_proj.parameters()) + list(q_proj.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=5e-3)

    t_len = 64
    for _ in range(150):
        bits = torch.randint(0, 2, (32, t_len), device=device)
        targets = bits.cumsum(dim=1) % 2
        x = emb(bits)
        signs = gauge(x)
        q = q_proj(x).view(32, t_len, 4, 8)
        k = k_proj(x).view(32, t_len, 4, 8)
        v = v_proj(x).view(32, t_len, 4, 8)
        qg, kg, _ = apply_sign_gauge_to_qk(q, k, signs)
        # Positive decay 0.99 recurrence over sign-gauged (q, k)
        h = torch.zeros(32, 4, 8, 8, device=device)
        ys = []
        for ti in range(t_len):
            h = 0.99 * h + torch.einsum("bhd,bhe->bhde", kg[:, ti], v[:, ti])
            ys.append(torch.einsum("bhd,bhde->bhe", qg[:, ti], h))
        y = torch.stack(ys, dim=1).reshape(32, t_len, 32)
        loss = F.cross_entropy(head(y).reshape(-1, 2), targets.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        bits = torch.randint(0, 2, (64, t_len), device=device)
        targets = bits.cumsum(dim=1) % 2
        x = emb(bits)
        signs = gauge(x)
        neg_frac = float((signs < 0).float().mean().item())
        qg, kg, _ = apply_sign_gauge_to_qk(
            q_proj(x).view(64, t_len, 4, 8), k_proj(x).view(64, t_len, 4, 8), signs
        )
        v = v_proj(x).view(64, t_len, 4, 8)
        h = torch.zeros(64, 4, 8, 8, device=device)
        ys = []
        for ti in range(t_len):
            h = 0.99 * h + torch.einsum("bhd,bhe->bhde", kg[:, ti], v[:, ti])
            ys.append(torch.einsum("bhd,bhde->bhe", qg[:, ti], h))
        preds = head(torch.stack(ys, dim=1).reshape(64, t_len, 32)).argmax(dim=-1)
        parity_acc = float((preds == targets).float().mean().item())

    # Exp D: Step-0 identity & CUDA BF16 grad finiteness for BlockAttnRes & CanonConv1D
    bar = BlockAttnRes(4096, num_blocks=8).to(device, dtype=torch.bfloat16)
    canon = CanonConv1D(4096, kernel_size=4).to(device, dtype=torch.bfloat16)
    x_bf = torch.randn(1, 32, 4096, device=device, dtype=torch.bfloat16, requires_grad=True)
    prev = [torch.randn(1, 32, 4096, device=device, dtype=torch.bfloat16) for _ in range(4)]
    y_bar = bar(x_bf, prev)
    y_can = canon(x_bf)
    bar_id_err = float((y_bar - x_bf).abs().max().item())
    can_id_err = float((y_can - x_bf).abs().max().item())
    (y_bar.float().sum() + y_can.float().sum()).backward()
    grads_finite = bool(torch.isfinite(bar.out_scale.grad).all() and torch.isfinite(canon.gate.grad).all())

    return {
        "exp_a_scalar_ckda_parity64_acc": round(parity_acc, 4),
        "exp_a_learned_neg_sign_frac": round(neg_frac, 4),
        "exp_d_block_attnres_step0_err": bar_id_err,
        "exp_d_canon_step0_err": can_id_err,
        "exp_d_bf16_grads_finite": grads_finite,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", type=str, default="ornith-ai/Ornith-1.5-9B")
    parser.add_argument("--c-kv", type=int, default=512)
    parser.add_argument("--out", type=str, default="/vol/lumina_2_onda1/wave1_triage_report.json")
    args = parser.parse_args()

    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== [Onda 1 Triage] Loading {args.model_id} on {device} ===", flush=True)

    # Verify direct shard extraction of the 15 native mtp.* tensors from HF cache
    local_dir = snapshot_download(args.model_id, local_files_only=False)
    mtp_tensors = extract_mtp_state_dict(raw_checkpoint_dir=local_dir)
    print(f"  [MTP Check] Extracted {len(mtp_tensors)} mtp.* tensors directly from shards!", flush=True)

    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=False)
    tokenizer = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map=device,
        low_cpu_mem_usage=True,
    )
    model.eval()
    global_layers = detect_global_attention_layers(model)
    print(f"  [Arch] Global attention layers: {global_layers}", flush=True)

    # Load shared evaluation sets once
    val_texts = _load_fineweb_passages(n=48)
    calib_texts = val_texts[:24]
    eval_texts = val_texts[24:]
    arc_items = _load_arc_c(n=100)
    docvqa_samples = list(iter_hf_multimodal("HuggingFaceM4/FineVision", config_name="docvqa", max_samples=24))

    report: dict[str, Any] = {
        "model_id": args.model_id,
        "global_layers": global_layers,
        "mtp_extracted_from_shards": len(mtp_tensors),
    }

    # --- 0. Baseline ---
    print("\n--- [0/4] Baseline Ornith-1.5-9B (Corrected RULER + DocVQA + Val PPL + ARC-C) ---", flush=True)
    base_docvqa = _eval_docvqa(model, processor, docvqa_samples, device=device)
    offload_vision_tower(model, device="cpu")
    _free_gpu()
    base_ppl = _eval_val_ppl(model, tokenizer, eval_texts, device=device)
    base_ptbr = eval_multiple_choice(model, tokenizer, PTBR_QA_SUITE, device=device)
    base_arc = eval_multiple_choice(model, tokenizer, arc_items, device=device)
    base_ruler = _eval_ruler_niah_fixed(model, tokenizer, lengths=[4096, 16384, 32768, 65536], n_per_len=4, device=device)
    report["baseline"] = {
        "val_ppl": base_ppl,
        "docvqa": base_docvqa["mean"],
        "ptbr_qa": base_ptbr["mean"],
        "arc_c": base_arc["mean"],
        "ruler": {k: v["mean"] for k, v in base_ruler.items()},
        "ruler_samples": {k: v["samples"] for k, v in base_ruler.items()},
    }
    print("  Baseline:", json.dumps(report["baseline"], indent=2), flush=True)

    # --- 1. Exp C: TEAL Training-Free Sparsity (30% & 40%) ---
    print("\n--- [1/4] Exp C: TEAL Training-Free Activation Sparsity (30% & 40%) ---", flush=True)
    report["exp_c_teal"] = {}
    for sp in (0.30, 0.40):
        hooks, handles = attach_teal_to_mlp_down_projs(model, sparsity=sp)
        with torch.no_grad():
            for txt in calib_texts[:12]:
                ids = tokenizer.encode(txt, return_tensors="pt", truncation=True, max_length=256).to(device)
                model(input_ids=ids, use_cache=False)
        for h in hooks:
            h.finalize_calibration()
        sp_ppl = _eval_val_ppl(model, tokenizer, eval_texts, device=device)
        sp_arc = eval_multiple_choice(model, tokenizer, arc_items, device=device)
        sp_ptbr = eval_multiple_choice(model, tokenizer, PTBR_QA_SUITE, device=device)
        realized = round(sum(h.realized_sparsity for h in hooks) / max(len(hooks), 1), 4)
        for hd in handles:
            hd.remove()
        report["exp_c_teal"][f"s{int(sp * 100)}"] = {
            "target_sparsity": sp,
            "realized_sparsity": realized,
            "val_ppl": sp_ppl,
            "delta_ppl": round(sp_ppl - base_ppl, 4),
            "arc_c": sp_arc["mean"],
            "delta_arc_c": round(sp_arc["mean"] - base_arc["mean"], 4),
            "ptbr_qa": sp_ptbr["mean"],
            "go": bool((sp_ppl - base_ppl) <= 0.25 and (base_arc["mean"] - sp_arc["mean"]) <= 0.02),
        }
        print(f"  TEAL {int(sp*100)}%:", report["exp_c_teal"][f"s{int(sp * 100)}"], flush=True)

    # --- 2. Exp B: Adapted Qwen3.5 MLAfication (c_KV=512, k_R=64 mRoPE intact) ---
    print(f"\n--- [2/4] Exp B: Adapted MLAfication (c_KV={args.c_kv}, 8 global layers, k_R=64 intact) ---", flush=True)
    layers_mod = model.model.language_model.layers
    covs: dict[int, torch.Tensor] = {}
    cov_counts: dict[int, int] = {}
    cov_handles = []

    def _make_cov_hook(lidx: int):
        def _hook(_mod, inputs):
            x = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1])
            c = x.T @ x
            if lidx not in covs:
                covs[lidx] = c.cpu()
                cov_counts[lidx] = x.shape[0]
            else:
                covs[lidx] += c.cpu()
                cov_counts[lidx] += x.shape[0]
        return _hook

    for lidx in global_layers:
        cov_handles.append(layers_mod[lidx].self_attn.k_proj.register_forward_pre_hook(_make_cov_hook(lidx)))

    with torch.no_grad():
        for txt in calib_texts:
            ids = tokenizer.encode(txt, return_tensors="pt", truncation=True, max_length=384).to(device)
            model(input_ids=ids, use_cache=False)
    for hd in cov_handles:
        hd.remove()

    spec = Qwen35MLASpec(num_kv_heads=4, head_dim=256, rotary_dim=64, c_kv=args.c_kv)
    for lidx in global_layers:
        cov = covs[lidx] / max(cov_counts[lidx], 1)
        attach_mlafication_to_global_layer(layers_mod[lidx].self_attn, spec=spec, calib_cov=cov)
    del covs
    _free_gpu()

    mla_ppl = _eval_val_ppl(model, tokenizer, eval_texts, device=device)
    mla_ruler = _eval_ruler_niah_fixed(model, tokenizer, lengths=[4096, 16384, 65536], n_per_len=4, device=device)
    reload_vision_tower(model, device=device)
    mla_docvqa = _eval_docvqa(model, processor, docvqa_samples, device=device)
    report["exp_b_mlafication"] = {
        "c_kv": args.c_kv,
        "kv_compression_ratio": spec.kv_compression_ratio,
        "kv_vram_saving_pct": round((1.0 - spec.kv_compression_ratio) * 100.0, 1),
        "val_ppl": mla_ppl,
        "delta_ppl": round(mla_ppl - base_ppl, 4),
        "docvqa": mla_docvqa["mean"],
        "delta_docvqa": round(mla_docvqa["mean"] - base_docvqa["mean"], 4),
        "ruler": {k: v["mean"] for k, v in mla_ruler.items()},
        "go": bool((mla_ppl - base_ppl) <= 0.30 and (base_docvqa["mean"] - mla_docvqa["mean"]) <= 0.05),
    }
    print("  MLAfication:", json.dumps(report["exp_b_mlafication"], indent=2), flush=True)

    del model, processor
    _free_gpu()

    # --- 3. Exp A & Exp D CUDA micro-probes ---
    print("\n--- [3/4] Exp A (Scalar-CKDA Parity-64) & Exp D (BlockAttnRes / Canon BF16) ---", flush=True)
    report["exp_a_d_cuda_probes"] = _run_cuda_micro_probes(device)
    print("  Exp A & D:", json.dumps(report["exp_a_d_cuda_probes"], indent=2), flush=True)

    report["elapsed_s"] = round(time.perf_counter() - t0, 1)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Saved Onda 1 Triage report to {out_path} ({report['elapsed_s']}s) ===", flush=True)


if __name__ == "__main__":
    main()
