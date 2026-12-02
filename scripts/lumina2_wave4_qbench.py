"""Lumina 2 Onda 4 — Incremental Quantization Ladder (Q8/Q6/Q5/Q4) + 64K->256K + Symmetric Ringue v2 (Q4 vs Q4).

Persists `wave4_qbench_report.json` after EVERY profile and EVERY model so zero data can ever be lost.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any

import torch

from llm2.architectures.lumina2_wave1_probes import attach_teal_to_mlp_down_projs
from llm2.architectures.qwen35_adapter import (
    offload_vision_tower,
    quantize_qwen35_lumina_profile,
)
from llm2.multimodal.vlm_data import iter_hf_multimodal
from llm2.research.ringue_v2 import (
    PTBR_QA_SUITE,
    compare_ringue_reports,
    compute_energy_metrics,
    eval_multiple_choice,
    measure_decode_speed_and_vram,
)
from lumina2_wave4_release import (
    _eval_gsm8k,
    _eval_ruler_escalate,
    _eval_val_ppl,
    _eval_vision,
    _load_arc_c,
    _load_fineweb_val,
    _load_piqa,
)


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _save_report(out_path: Path, report: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def _eval_profile_ladder(
    model_dir: str,
    profile: str,
    *,
    val_texts: list[str],
    arc_100: list[dict[str, Any]],
    device: str,
) -> dict[str, Any]:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    print(f"\n=== [Ladder] Lumina-2-9B v1.0 profile={profile.upper()} ===", flush=True)
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=False)
    tokenizer = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True
    )
    model.eval()
    model, q_info = quantize_qwen35_lumina_profile(
        model,
        profile=profile,
        quantize_embed_int4=(profile in ("q4", "q5")),
        lm_head_int8=True,
        protect_linear_attn=(profile in ("q5", "q6")),
        inplace=True,
        use_triton=True,
        sensitivity_mode="mp",
    )
    offload_vision_tower(model, device="cpu")
    model.to(device)
    _free_gpu()

    val_ppl = _eval_val_ppl(model, tokenizer, val_texts, device=device)
    ptbr = eval_multiple_choice(model, tokenizer, PTBR_QA_SUITE, device=device)["mean"]
    arc = eval_multiple_choice(model, tokenizer, arc_100, device=device)["mean"]
    probe = tokenizer("Explique por que arquiteturas híbridas economizam VRAM em contexto longo:", return_tensors="pt")["input_ids"].to(device)
    phys = measure_decode_speed_and_vram(model, probe, max_new_tokens=64)
    mean_q = round((ptbr + arc) / 2.0, 4)
    phys.update(compute_energy_metrics(tok_per_sec=phys["decode_tok_s"], avg_watts=phys["avg_watts"], quality_score=mean_q))

    del model, processor
    _free_gpu()
    res = {
        "profile": profile,
        "quant_weight_gib": round(q_info["total_quant_bytes"] / (1024**3), 3),
        "int8_layers": q_info["int8_layers"],
        "int4_layers": q_info["int4_layers"],
        "val_ppl": val_ppl,
        "ptbr_qa": ptbr,
        "arc_c_100": arc,
        "physical": phys,
    }
    print(f"  -> {profile.upper()}: {res}", flush=True)
    return res


def _eval_ringue_q4_model(
    model_path_or_id: str,
    *,
    label: str,
    val_texts: list[str],
    arc_200: list[dict[str, Any]],
    piqa_200: list[dict[str, Any]],
    docvqa_40: list[Any],
    chartqa_40: list[Any],
    device: str,
    apply_teal: bool = False,
    run_ruler_256k: bool = False,
) -> dict[str, Any]:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    print(f"\n=== [Ringue v2 Q4] Evaluating {label} ({model_path_or_id}) ===", flush=True)
    processor = AutoProcessor.from_pretrained(model_path_or_id, trust_remote_code=False)
    tokenizer = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        model_path_or_id, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True
    )
    model.eval()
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
    if apply_teal:
        teal_hooks, teal_handles = attach_teal_to_mlp_down_projs(model, sparsity=0.40)
        with torch.no_grad():
            for txt in val_texts[:10]:
                ids = tokenizer.encode(txt, return_tensors="pt", truncation=True, max_length=256).to(device)
                model(input_ids=ids, use_cache=False)
        for h in teal_hooks:
            h.finalize_calibration()

    tasks: dict[str, Any] = {}
    tasks["docvqa"] = _eval_vision(model, processor, docvqa_40, device=device)
    tasks["chartqa"] = _eval_vision(model, processor, chartqa_40, device=device)
    freed_vit = offload_vision_tower(model, device="cpu")
    _free_gpu()

    tasks["ptbr_qa"] = eval_multiple_choice(model, tokenizer, PTBR_QA_SUITE, device=device)
    tasks["arc_c"] = eval_multiple_choice(model, tokenizer, arc_200, device=device)
    tasks["piqa"] = eval_multiple_choice(model, tokenizer, piqa_200, device=device)
    tasks["gsm8k"] = _eval_gsm8k(model, tokenizer, n=50, max_new_tokens=512, device=device)
    val_ppl = _eval_val_ppl(model, tokenizer, val_texts, device=device)

    probe = tokenizer("Explique por que arquiteturas híbridas economizam VRAM em contexto longo:", return_tensors="pt")["input_ids"].to(device)
    phys = measure_decode_speed_and_vram(model, probe, max_new_tokens=64)
    acc_vals = [t["mean"] for t in tasks.values() if isinstance(t, dict) and "mean" in t]
    mean_q = round(sum(acc_vals) / max(len(acc_vals), 1), 4)
    phys.update(compute_energy_metrics(tok_per_sec=phys["decode_tok_s"], avg_watts=phys["avg_watts"], quality_score=mean_q))

    ruler_long = None
    if run_ruler_256k:
        print("  [RULER Escalation Q4] Testing 64K -> 128K -> 256K...", flush=True)
        ruler_long = _eval_ruler_escalate(model, tokenizer, [65536, 131072, 262144], n_per_len=2, device=device)

    for hd in teal_handles:
        hd.remove()
    del model, processor
    _free_gpu()

    summary = {k: v.get("mean") for k, v in tasks.items()}
    print(f"  -> {label}: mean={mean_q} ppl={val_ppl} phys={phys} ruler={ruler_long} tasks={summary}", flush=True)
    return {
        "model_id": label,
        "source": model_path_or_id,
        "quant_weight_gib": round(q_info["total_quant_bytes"] / (1024**3), 3),
        "vit_offload_freed_mib": round(freed_vit / (1024**2), 2),
        "val_ppl": val_ppl,
        "mean_quality": mean_q,
        "physical": phys,
        "tasks": tasks,
        "ruler_long": ruler_long,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lumina-dir", type=str, default="/vol/lumina_2_9b_v1_final")
    parser.add_argument("--out", type=str, default="/vol/lumina_2_9b_v1_final/wave4_qbench_report.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = "cuda"
    out_path = Path(args.out)
    report: dict[str, Any] = {"ladder": {}, "ringue_q4": {}}

    val_texts = _load_fineweb_val(24)
    arc_200 = _load_arc_c(200)
    piqa_200 = _load_piqa(200)
    docvqa_40 = list(iter_hf_multimodal("HuggingFaceM4/FineVision", config_name="docvqa", max_samples=40))
    chartqa_40 = list(iter_hf_multimodal("HuggingFaceM4/FineVision", config_name="chartqa", max_samples=40))

    # 1. Quantization Ladder Q8 -> Q6 -> Q5 -> Q4 (saved incrementally!)
    for prof in ("q8", "q6", "q5", "q4"):
        report["ladder"][prof] = _eval_profile_ladder(
            args.lumina_dir, prof, val_texts=val_texts, arc_100=arc_200[:100], device=device
        )
        _save_report(out_path, report)

    # 2. Symmetric Ringue v2 Final Q4 vs Q4 + 64K->256K (saved incrementally after EVERY model!)
    candidates = [
        ("Lumina-2-9B-v1.0-Q4", args.lumina_dir, True, True),
        ("Ornith-1.5-9B-Q4", "ornith-ai/Ornith-1.5-9B", False, False),
        ("Qwen3.5-9B-Q4", "Qwen/Qwen3.5-9B", False, False),
    ]
    for label, src, use_teal, use_ruler in candidates:
        report["ringue_q4"][label] = _eval_ringue_q4_model(
            src,
            label=label,
            val_texts=val_texts,
            arc_200=arc_200,
            piqa_200=piqa_200,
            docvqa_40=docvqa_40,
            chartqa_40=chartqa_40,
            device=device,
            apply_teal=use_teal,
            run_ruler_256k=use_ruler,
        )
        _save_report(out_path, report)

    report["ringue_q4"]["mcnemar_lumina_vs_ornith"] = compare_ringue_reports(
        report["ringue_q4"]["Ornith-1.5-9B-Q4"], report["ringue_q4"]["Lumina-2-9B-v1.0-Q4"]
    )
    report["ringue_q4"]["mcnemar_lumina_vs_qwen"] = compare_ringue_reports(
        report["ringue_q4"]["Qwen3.5-9B-Q4"], report["ringue_q4"]["Lumina-2-9B-v1.0-Q4"]
    )
    report["elapsed_s"] = round(time.perf_counter() - t0, 1)
    _save_report(out_path, report)
    print(f"\n=== [Wave 4 QBench COMPLETE] Saved to {out_path} ({report['elapsed_s']}s) ===", flush=True)


if __name__ == "__main__":
    main()
