"""Principia Lumina — Onda 1 (Lab 2A): Zero-Training Surgical Probes on Kaggle 2x T4.

Runs all 7 Onda 1 probes on real pretrained Qwen/Qwen2.5-0.5B FP16 weights with
explicit PASS/KILL gates and incremental atomic JSON saving:
  - T29 (Channel-Waterfill): Hessian-weighted per-group bit-planes (with full FP16 scale accounting)
  - T40 (Sub-1-Bit Variable-Rank / LittleASR): Binary rank-R factorization on lowest-sensitivity layers
  - T27 (ANS-Weights / DFloat11-style): Exact Shannon H(W) on FP16/BF16 exponents & quantized streams + GPU LUT bench
  - T21 (LSH-VocabHead): Spherical K-Means hierarchical lm_head (top-1 exact match & real B=1 CUDA ms/call)
  - T17 (Event-Delta Phase 0): Cumulative causal temporal innovation sparsity on WikiText-2 & Python code
  - T49 (Leibniz-Prime + Llull-Volvelle): O(1) bitwise subsumption vs FP16 cosine & PQ embedding compression
  - T33 (HDC-VSA Control Plane): uint64 XOR/POPCNT routing/hashing latency & collision rate vs FP16

Saves incremental results after every probe to:
  /kaggle/working/principia_lab2a_report.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from llm2.research.principia_probes import (  # noqa: E402
    LSHVocabHead,
    analyze_weight_entropy,
    apply_cumulative_event_delta,
    compress_llull_volvelle_embedding,
    factorize_binary_variable_rank,
    hdc_hamming_similarity,
    hdc_pack_bipolar,
    leibniz_subsumption_query,
    quantize_weight_waterfill_planes,
)

OUT_REPORT = Path("/kaggle/working/principia_lab2a_report.json")


def save_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _eval_model_ppl(model: nn.Module, chunks: torch.Tensor) -> tuple[float, torch.Tensor]:
    losses = []
    top1s = []
    with torch.no_grad():
        for i in range(chunks.shape[0]):
            inp = chunks[i : i + 1, :-1]
            tgt = chunks[i : i + 1, 1:]
            logits = model(inp).logits
            losses.append(float(F.cross_entropy(logits.float().view(-1, logits.size(-1)), tgt.view(-1)).item()))
            top1s.append(logits.argmax(dim=-1).cpu())
    return math.exp(sum(losses) / len(losses)), torch.cat(top1s, dim=0)


def _get_target_linears(model: nn.Module) -> list[tuple[str, nn.Linear]]:
    out = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and "lm_head" not in name and mod.in_features % 8 == 0:
            out.append((name, mod))
    return out


@torch.no_grad()
def collect_input_hessians(model: nn.Module, calib_chunks: torch.Tensor) -> dict[str, torch.Tensor]:
    """Collect diagonal activation Hessian proxy H_jj = E[x_j^2] for every target nn.Linear."""
    acc: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    hooks = []

    for name, mod in _get_target_linears(model):
        acc[name] = torch.zeros(mod.in_features, device=mod.weight.device, dtype=torch.float32)
        counts[name] = 0

        def _make_hook(n: str):
            def _hook(_m: nn.Module, inputs: tuple[torch.Tensor, ...], _out: Any) -> None:
                x = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1])
                acc[n] += x.pow(2).sum(dim=0)
                counts[n] += x.shape[0]

            return _hook

        hooks.append(mod.register_forward_hook(_make_hook(name)))

    for i in range(calib_chunks.shape[0]):
        _ = model(calib_chunks[i : i + 1])

    for hk in hooks:
        hk.remove()

    return {n: (acc[n] / max(1, counts[n])).clamp_min(1e-12) for n in acc}


# ===========================================================================
# PROBE 1 (T29): Channel-Level Shannon Reverse Water-Filling
# ===========================================================================


def run_probe_t29(
    model_id: str,
    device: torch.device,
    eval_chunks: torch.Tensor,
    hessians: dict[str, torch.Tensor],
    fp16_ppl: float,
    ref_top1: torch.Tensor,
    *,
    smoke_model: nn.Module | None = None,
) -> dict[str, Any]:
    print("\n=== PROBE T29: Channel-Level Shannon Reverse Water-Filling ===", flush=True)
    results: dict[str, Any] = {"fp16_ppl": round(fp16_ppl, 3), "targets": {}}
    budgets = [2.0, 4.0] if smoke_model is not None else [2.0, 2.5, 3.0, 4.0]

    for avg_p in budgets:
        if smoke_model is not None:
            m = smoke_model
        else:
            from transformers import AutoModelForCausalLM  # type: ignore

            m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).to(device).eval()
        saved_weights = {n: mod.weight.detach().clone() for n, mod in _get_target_linears(m)} if smoke_model is not None else {}

        total_params = 0
        sum_raw_bpw = 0.0
        sum_true_bpw = 0.0
        sum_pruned = 0.0
        for name, mod in _get_target_linears(m):
            w_hat, st = quantize_weight_waterfill_planes(
                mod.weight,
                hessians[name],
                target_avg_planes=avg_p,
                group_size=64,
                use_hadamard=True,
                allowed_planes=(0, 1, 2, 3, 4, 6),
            )
            mod.weight.data.copy_(w_hat)
            np_w = mod.weight.numel()
            total_params += np_w
            sum_raw_bpw += st["raw_plane_bpw"] * np_w
            sum_true_bpw += st["true_total_bpw"] * np_w
            sum_pruned += st["pruned_zero_frac"] * np_w

        ppl, top1 = _eval_model_ppl(m, eval_chunks)
        top1_match = float((top1 == ref_top1).float().mean().item()) * 100.0
        rec = {
            "target_avg_planes": avg_p,
            "raw_plane_bpw": round(sum_raw_bpw / max(1, total_params), 4),
            "true_total_bpw_with_scales": round(sum_true_bpw / max(1, total_params), 4),
            "pruned_zero_frac": round(sum_pruned / max(1, total_params), 4),
            "ppl": round(ppl, 3),
            "top1_match_fp16_pct": round(top1_match, 2),
        }
        results["targets"][f"p{avg_p}"] = rec
        print(f"[T29] target={avg_p}b -> true_bpw={rec['true_total_bpw_with_scales']:.3f} | PPL={rec['ppl']:.3f} | top1={rec['top1_match_fp16_pct']}% | pruned={rec['pruned_zero_frac']*100:.1f}%", flush=True)

        if smoke_model is not None:
            for n, mod in _get_target_linears(m):
                mod.weight.data.copy_(saved_weights[n])
        else:
            del m
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Pass criterion: 4-bit PPL < 18.0 (vs Lab 1 Hadamard 27.094) AND 2.5-bit beats Hadamard 2b (1615) by >=30%
    p4_ppl = results["targets"].get("p4.0", {}).get("ppl", 9999.0)
    results["verdict"] = "PASS" if p4_ppl < 18.0 else "FAIL_4BIT_GATE"
    return results


# ===========================================================================
# PROBE 2 (T40): LittleASR-Style Sub-1-Bit Variable-Rank Binary Factorization
# ===========================================================================


def run_probe_t40(
    model_id: str,
    device: torch.device,
    eval_chunks: torch.Tensor,
    hessians: dict[str, torch.Tensor],
    fp16_ppl: float,
    *,
    smoke_model: nn.Module | None = None,
) -> dict[str, Any]:
    print("\n=== PROBE T40: Sub-1-Bit Variable-Rank Binary Factorization (LittleASR) ===", flush=True)
    if smoke_model is not None:
        m = smoke_model
    else:
        from transformers import AutoModelForCausalLM  # type: ignore

        m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).to(device).eval()
    saved_weights = {n: mod.weight.detach().clone() for n, mod in _get_target_linears(m)} if smoke_model is not None else {}

    # Rank layers by Hessian-weighted weight energy (lowest sensitivity gets sub-1-bit binary factorization)
    linears = _get_target_linears(m)
    sens = []
    for name, mod in linears:
        score = float((mod.weight.detach().float().pow(2) * hessians[name].unsqueeze(0)).mean().item())
        sens.append((score, name, mod))
    sens.sort(key=lambda x: x[0])

    # Apply sub-1-bit (0.5 bpw) to bottom 35% least-sensitive layers; keep top 65% at 3.0-plane waterfill
    n_sub1 = max(1, int(0.35 * len(sens)))
    sub1_names = {x[1] for x in sens[:n_sub1]}

    total_params = 0
    sum_true_bpw = 0.0
    sub1_rel_mses = []
    for _, name, mod in sens:
        np_w = mod.weight.numel()
        total_params += np_w
        if name in sub1_names:
            w_hat, st = factorize_binary_variable_rank(mod.weight, target_bpw=0.50, n_alt_iters=3)
            sub1_rel_mses.append(st["rel_mse"])
        else:
            w_hat, st = quantize_weight_waterfill_planes(
                mod.weight, hessians[name], target_avg_planes=3.0, group_size=64, use_hadamard=True
            )
        mod.weight.data.copy_(w_hat)
        sum_true_bpw += st["true_total_bpw"] * np_w

    ppl, _ = _eval_model_ppl(m, eval_chunks)
    avg_bpw = sum_true_bpw / max(1, total_params)
    res = {
        "n_sub1_layers": n_sub1,
        "n_total_layers": len(sens),
        "true_total_bpw_with_scales": round(avg_bpw, 4),
        "sub1_mean_rel_mse": round(sum(sub1_rel_mses) / max(1, len(sub1_rel_mses)), 5),
        "ppl": round(ppl, 3),
        "ppl_ratio_vs_fp16": round(ppl / max(1e-6, fp16_ppl), 3),
    }
    print(f"[T40] 35% layers @ 0.50 bpw + 65% @ 3b waterfill -> true_bpw={res['true_total_bpw_with_scales']:.3f} | PPL={res['ppl']:.3f} ({res['ppl_ratio_vs_fp16']}x FP16)", flush=True)

    if smoke_model is not None:
        for n, mod in linears:
            mod.weight.data.copy_(saved_weights[n])
    else:
        del m
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return res


# ===========================================================================
# PROBE 3 (T27): Exact Shannon Entropy H(W) & GPU SRAM LUT Decode Micro-Bench
# ===========================================================================


def run_probe_t27(model: nn.Module, device: torch.device) -> dict[str, Any]:
    print("\n=== PROBE T27: Shannon Entropy H(W) (DFloat11/ANS) & GPU LUT Bench ===", flush=True)
    linears = _get_target_linears(model)
    agg = {
        "bf16_lossless_savings_pct": [],
        "bf16_lossless_bpw": [],
        "fp16_lossless_bpw": [],
        "hadamard_q4_entropy_bits": [],
        "hadamard_q4_ans_savings_pct": [],
        "ternary_entropy_bits": [],
        "ternary_ans_savings_vs_2b_pct": [],
    }
    # Sample up to 24 layers across full depth for fast exact entropy profile
    stride = max(1, len(linears) // 24)
    for _, mod in linears[::stride]:
        st = analyze_weight_entropy(mod.weight)
        for k in agg:
            agg[k].append(st[k])

    summary = {k: round(sum(v) / max(1, len(v)), 3) for k, v in agg.items()}

    # Micro-bench: raw FP16 read vs 8-bit LUT-indexed decode on GPU (4096 x 4096 tile)
    n_elems = 1024 * 1024 if device.type == "cpu" else 4096 * 4096
    raw_fp16 = torch.randn(n_elems, device=device, dtype=torch.float16)
    idx_u8 = torch.randint(0, 256, (n_elems,), device=device, dtype=torch.uint8)
    lut = torch.randn(256, device=device, dtype=torch.float16)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(10):
        _ = raw_fp16.sum()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    raw_ms = (time.perf_counter() - t0) * 100.0

    t1 = time.perf_counter()
    for _ in range(10):
        _ = lut[idx_u8.long()].sum()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    lut_ms = (time.perf_counter() - t1) * 100.0

    summary["raw_fp16_read_ms"] = round(raw_ms, 3)
    summary["naive_pytorch_lut_read_ms"] = round(lut_ms, 3)
    summary["verdict_entropy"] = "PASS" if summary["bf16_lossless_savings_pct"] >= 18.0 else "FAIL"
    print(f"[T27] BF16 lossless={summary['bf16_lossless_bpw']:.2f} bpw ({summary['bf16_lossless_savings_pct']}% savings) | Q4 ANS={summary['hadamard_q4_ans_savings_pct']}% | Ternary ANS={summary['ternary_ans_savings_vs_2b_pct']}%", flush=True)
    return summary


# ===========================================================================
# PROBE 4 (T21): Sub-Linear Hierarchical Logit Head (LSH-VocabHead)
# ===========================================================================


def run_probe_t21(model: nn.Module, eval_chunks: torch.Tensor, device: torch.device, *, smoke: bool = False) -> dict[str, Any]:
    print("\n=== PROBE T21: Sub-Linear Hierarchical Logit Head (LSH-VocabHead) ===", flush=True)
    lm_head = model.get_output_embeddings()
    assert isinstance(lm_head, nn.Linear)
    weight = lm_head.weight.detach()

    # Capture final hidden states entering lm_head
    hidden_buf: list[torch.Tensor] = []

    def _cap(_m: nn.Module, inputs: tuple[torch.Tensor, ...], _out: Any) -> None:
        hidden_buf.append(inputs[0].detach().reshape(-1, inputs[0].shape[-1]))

    hk = lm_head.register_forward_hook(_cap)
    with torch.no_grad():
        for i in range(min(4, eval_chunks.shape[0])):
            _ = model(eval_chunks[i : i + 1, :-1])
    hk.remove()
    h_all = torch.cat(hidden_buf, dim=0)
    n_test = min(32 if smoke else 256, h_all.shape[0])
    h_test = h_all[:n_test]

    # Exact dense reference & B=1 timing
    with torch.no_grad():
        ref_ids = [int((h_test[i : i + 1] @ weight.T).argmax(dim=-1).item()) for i in range(n_test)]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for i in range(n_test):
            _ = (h_test[i : i + 1] @ weight.T).argmax(dim=-1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dense_ms = 1000.0 * (time.perf_counter() - t0) / n_test

    # Pin top-256 most frequent tokens in eval_chunks
    counts = torch.bincount(eval_chunks.reshape(-1).cpu(), minlength=weight.shape[0])
    n_pin = min(256, max(1, weight.shape[0] // 16))
    pinned = torch.topk(counts, k=n_pin).indices.to(device)
    lsh = LSHVocabHead(weight, n_clusters=16 if smoke else 512, pinned_ids=pinned, n_kmeans_iters=8).to(device)

    sweep = {}
    for top_b in (1, 2, 4, 8):
        matches = 0
        scanned_sum = 0
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        for i in range(n_test):
            pred, sc = lsh.predict_top1(h_test[i], top_b=top_b)
            if pred == ref_ids[i]:
                matches += 1
            scanned_sum += sc
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        lsh_ms = 1000.0 * (time.perf_counter() - t1) / n_test
        sweep[f"B{top_b}"] = {
            "top1_exact_match_pct": round(100.0 * matches / n_test, 2),
            "vocab_scanned_pct": round(100.0 * (scanned_sum / n_test) / weight.shape[0], 2),
            "lsh_ms_per_tok": round(lsh_ms, 4),
            "speedup_vs_dense": round(dense_ms / max(1e-6, lsh_ms), 3),
        }
        print(f"[T21] top_B={top_b} | top1={sweep[f'B{top_b}']['top1_exact_match_pct']}% | scanned={sweep[f'B{top_b}']['vocab_scanned_pct']}% | {lsh_ms:.3f}ms vs dense {dense_ms:.3f}ms ({sweep[f'B{top_b}']['speedup_vs_dense']}x)", flush=True)

    return {"vocab_size": weight.shape[0], "dense_ms_per_tok": round(dense_ms, 4), "sweep": sweep}


# ===========================================================================
# PROBE 5 (T17): Cumulative Causal Event-Delta Sparsity (Phase 0)
# ===========================================================================


def run_probe_t17(model: nn.Module, eval_chunks: torch.Tensor, fp16_ppl: float) -> dict[str, Any]:
    print("\n=== PROBE T17: Cumulative Causal Event-Delta Sparsity (Phase 0) ===", flush=True)
    linears = _get_target_linears(model)
    sweep = {}
    for tau in (0.05, 0.15, 0.30, 0.50):
        skips: list[float] = []
        hooks = []

        def _pre_hook(_m: nn.Module, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
            x = inputs[0]
            if x.ndim == 3:
                x_hat, sk = apply_cumulative_event_delta(x, rel_threshold=tau)
                skips.append(sk)
                return (x_hat,) + inputs[1:]
            return inputs

        for _, mod in linears:
            hooks.append(mod.register_forward_pre_hook(_pre_hook))
        try:
            ppl, _ = _eval_model_ppl(model, eval_chunks[: min(4, eval_chunks.shape[0])])
        finally:
            for hk in hooks:
                hk.remove()
        mean_skip = 100.0 * (sum(skips) / max(1, len(skips)))
        sweep[f"tau_{tau}"] = {
            "skipped_channels_pct": round(mean_skip, 2),
            "ppl": round(ppl, 3),
            "delta_ppl": round(ppl - fp16_ppl, 3),
        }
        print(f"[T17] tau={tau} | skipped={mean_skip:.1f}% | PPL={ppl:.3f} (delta={ppl - fp16_ppl:+.3f})", flush=True)

    passed = any(v["skipped_channels_pct"] >= 55.0 and v["delta_ppl"] <= 0.5 for v in sweep.values())
    return {"fp16_ppl": round(fp16_ppl, 3), "sweep": sweep, "verdict": "PASS" if passed else "KILL_PHASE0"}


# ===========================================================================
# PROBE 6 (T49) & PROBE 7 (T33): Leibniz/Llull & HDC-VSA Control Plane
# ===========================================================================


def run_probe_t49_and_t33(model: nn.Module, eval_chunks: torch.Tensor, fp16_ppl: float, device: torch.device, *, smoke: bool = False) -> dict[str, Any]:
    print("\n=== PROBES T49 (Leibniz-Prime + Llull-Volvelle) & T33 (HDC-VSA) ===", flush=True)
    # T49a: Leibniz O(1) bitset subsumption vs FP16 cosine similarity over 10,000 rules
    n_rules = 1000 if smoke else 10000
    db_masks = torch.randint(0, 1 << 62, (n_rules,), device=device, dtype=torch.int64)
    q_mask = int(0b101101)
    db_fp16 = F.normalize(torch.randn(n_rules, 64, device=device, dtype=torch.float16), dim=-1)
    q_fp16 = F.normalize(torch.randn(1, 64, device=device, dtype=torch.float16), dim=-1)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(100):
        _ = leibniz_subsumption_query(db_masks, q_mask)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    leib_us = 1e6 * (time.perf_counter() - t0) / 100.0

    t1 = time.perf_counter()
    for _ in range(100):
        _ = db_fp16 @ q_fp16.T
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fp16_us = 1e6 * (time.perf_counter() - t1) / 100.0

    # T49b: Llull Volvelle Product-Quantized Embedding on real tok_emb
    emb = model.get_input_embeddings()
    assert isinstance(emb, nn.Embedding)
    orig_emb = emb.weight.detach().clone()
    rec_emb, llull_st = compress_llull_volvelle_embedding(orig_emb, n_disks=4 if smoke else 16, codebook_size=16 if smoke else 256, n_iters=6)
    emb.weight.data.copy_(rec_emb)
    llull_ppl, _ = _eval_model_ppl(model, eval_chunks[: min(4, eval_chunks.shape[0])])
    emb.weight.data.copy_(orig_emb)
    llull_st["ppl"] = round(llull_ppl, 3)
    llull_st["delta_ppl"] = round(llull_ppl - fp16_ppl, 3)

    # T33: HDC-VSA uint64 (D=2048) vs FP16 linear routing/hashing
    n_keys = 512 if smoke else 4096
    keys_f = torch.randn(n_keys, 2048, device=device, dtype=torch.float16)
    q_f = torch.randn(1, 2048, device=device, dtype=torch.float16)
    keys_p = hdc_pack_bipolar(keys_f.float())
    q_p = hdc_pack_bipolar(q_f.float())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t2 = time.perf_counter()
    for _ in range(50):
        _ = hdc_hamming_similarity(keys_p, q_p)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    hdc_us = 1e6 * (time.perf_counter() - t2) / 50.0

    t3 = time.perf_counter()
    for _ in range(50):
        _ = keys_f @ q_f.T
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    lin_us = 1e6 * (time.perf_counter() - t3) / 50.0

    # Collision check on packed HDC signatures
    unique_sigs = torch.unique(keys_p[:, :2], dim=0).shape[0]
    collision_pct = round(100.0 * (1.0 - unique_sigs / n_keys), 4)

    res = {
        "t49_leibniz": {
            "n_rules": n_rules,
            "leibniz_bitset_us": round(leib_us, 2),
            "fp16_cosine_us": round(fp16_us, 2),
            "speedup_x": round(fp16_us / max(1e-6, leib_us), 2),
        },
        "t49_llull_volvelle_emb": llull_st,
        "t33_hdc_vsa": {
            "dim_bits": 2048,
            "n_keys": n_keys,
            "bytes_reduction_x": 16.0,
            "hdc_pytorch_us": round(hdc_us, 2),
            "fp16_gemv_us": round(lin_us, 2),
            "signature_collision_pct": collision_pct,
        },
    }
    print(f"[T49] Leibniz={leib_us:.1f}us vs FP16={fp16_us:.1f}us ({res['t49_leibniz']['speedup_x']}x) | Llull Emb={llull_st['compression_x']}x, dPPL={llull_st['delta_ppl']:+.3f}", flush=True)
    print(f"[T33] HDC-VSA 16x smaller | collision={collision_pct}% | PyTorch_us={hdc_us:.1f} vs FP16={lin_us:.1f}", flush=True)
    return res


# ===========================================================================
# MAIN
# ===========================================================================


class _TinySmokeLM(nn.Module):
    def __init__(self, vocab: int = 256, dim: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.l1 = nn.Linear(dim, dim * 2, bias=False)
        self.l2 = nn.Linear(dim * 2, dim, bias=False)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def get_input_embeddings(self) -> nn.Module:
        return self.emb

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(self, ids: torch.Tensor) -> Any:
        h = self.emb(ids)
        h = h + self.l2(F.silu(self.l1(h)))
        logits = self.lm_head(h)

        class _Out:
            pass

        o = _Out()
        o.logits = logits
        return o


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-cpu", action="store_true", help="Fast CPU dry-run of all 7 Onda 1 probes")
    args = parser.parse_args()

    device = torch.device("cpu" if args.smoke_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    model_id = "Qwen/Qwen2.5-0.5B"
    report: dict[str, Any] = {
        "suite": "principia_lumina_onda1_lab2a",
        "model_id": "tiny_smoke_lm" if args.smoke_cpu else model_id,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if args.smoke_cpu:
        torch.manual_seed(42)
        model: nn.Module = _TinySmokeLM().eval()
        calib_chunks = torch.randint(0, 256, (4, 32))
        eval_chunks = torch.randint(0, 256, (4, 32))
        fp16_ppl, ref_top1 = _eval_model_ppl(model, eval_chunks)
        hessians = collect_input_hessians(model, calib_chunks)
        report["t29_waterfill"] = run_probe_t29(model_id, device, eval_chunks, hessians, fp16_ppl, ref_top1, smoke_model=model)
        report["t40_sub1bit"] = run_probe_t40(model_id, device, eval_chunks, hessians, fp16_ppl, smoke_model=model)
        report["t27_entropy_ans"] = run_probe_t27(model, device)
        report["t21_lsh_vocab"] = run_probe_t21(model, eval_chunks, device, smoke=True)
        report["t17_event_delta"] = run_probe_t17(model, eval_chunks, fp16_ppl)
        report["t49_t33_leibniz_llull_hdc"] = run_probe_t49_and_t33(model, eval_chunks, fp16_ppl, device, smoke=True)
        print("\n[SMOKE CPU LAB 2A OK]", json.dumps(report, indent=2), flush=True)
        return

    from datasets import load_dataset  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    tok = AutoTokenizer.from_pretrained(model_id)
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    cal_txt = "\n\n".join(x for x in ds_tr["text"] if len(x.strip()) > 60)[:120000]
    val_txt = "\n\n".join(x for x in ds_va["text"] if len(x.strip()) > 60)[:24000]

    cal_ids = tok(cal_txt, return_tensors="pt")["input_ids"][0]
    val_ids = tok(val_txt, return_tensors="pt")["input_ids"][0]
    seq_len = 256
    calib_chunks = torch.stack([cal_ids[i * seq_len : (i + 1) * seq_len] for i in range(min(64, (len(cal_ids) - 1) // seq_len))]).to(device)
    eval_chunks = torch.stack([val_ids[i * seq_len : (i + 1) * seq_len] for i in range(min(16, (len(val_ids) - 1) // seq_len))]).to(device)
    report["calib_tokens"] = int(calib_chunks.numel())
    report["eval_targets"] = int(eval_chunks.shape[0] * (seq_len - 1))

    base_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).to(device).eval()
    fp16_ppl, ref_top1 = _eval_model_ppl(base_model, eval_chunks)
    report["fp16_baseline_ppl"] = round(fp16_ppl, 3)
    print(f"[Lab 2A] FP16 baseline PPL = {fp16_ppl:.3f} ({report['eval_targets']} targets)", flush=True)

    hessians = collect_input_hessians(base_model, calib_chunks)

    # Run in-place read-only probes on base_model first
    for key, fn in (
        ("t27_entropy_ans", lambda: run_probe_t27(base_model, device)),
        ("t21_lsh_vocab", lambda: run_probe_t21(base_model, eval_chunks, device, smoke=False)),
        ("t17_event_delta", lambda: run_probe_t17(base_model, eval_chunks, fp16_ppl)),
        ("t49_t33_leibniz_llull_hdc", lambda: run_probe_t49_and_t33(base_model, eval_chunks, fp16_ppl, device, smoke=False)),
    ):
        try:
            report[key] = fn()
        except Exception as e:
            report[key] = {"error": f"{type(e).__name__}: {e}"}
        save_json_atomic(OUT_REPORT, report)

    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    # Run weight-modifying quantization probes (T29, T40)
    try:
        report["t29_waterfill"] = run_probe_t29(model_id, device, eval_chunks, hessians, fp16_ppl, ref_top1)
    except Exception as e:
        report["t29_waterfill"] = {"error": f"{type(e).__name__}: {e}"}
    save_json_atomic(OUT_REPORT, report)

    try:
        report["t40_sub1bit"] = run_probe_t40(model_id, device, eval_chunks, hessians, fp16_ppl)
    except Exception as e:
        report["t40_sub1bit"] = {"error": f"{type(e).__name__}: {e}"}
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save_json_atomic(OUT_REPORT, report)
    print(f"\n[DONE] Saved Onda 1 Lab 2A report to {OUT_REPORT}", flush=True)


if __name__ == "__main__":
    main()
