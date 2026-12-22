"""Principia Lumina — Onda 6 (Lab 4B): Energy-Spec, kNN-Residual, SDM-RAM, CTAL, Denoise-CoT, LUT-MAC, MPO, Gibbs.

Tests all 8 Onda 6 theories on Tesla T4:
  1. T34: Energy-Spec (Low-rank pairwise Ising/Viterbi coupled K=6 drafter over Qwen2.5-0.5B hidden states)
  2. T35: kNN-Residual (Entropy-gated datastore on Qwen2.5-0.5B + WikiText-103: delta PPL, skip%, ms/tok)
  3. T14: SDM-RAM (Kanerva writable pinned host RAM for 10,000 dynamic facts: recall & PCIe stall ms/tok)
  4. T42: CTAL (Tiny <5K-param neural smoother trained ONLY on N=32, evaluated up to N=4096 = 128x OOD in PCG)
  5. T24: Denoise-CoT (Selective bidirectional repair critic + denoiser on corrupted multi-step arithmetic)
  6. T28: LUT-MAC (Four Russians / T-MAC multiplication-free ternary GEMV on CPU & CUDA)
  7. T8:  MPOLinear from-scratch on WikiText-103 + CUDA B=1 d=1024 micro-bench (final verdict on MPO)
  8. T38: Thermodynamic-Draft (Block M=8 coupled Gibbs sampling vs iso-eval Best-of-K on 100 3-SAT instances)

Saves atomic JSON incrementally to /kaggle/working/principia_lab4b_report.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from kaggle_principia_lab4a import RoPEAttention, load_wikitext_bytes  # noqa: E402
from llm2.research.principia_lab4b import (  # noqa: E402
    CTALNeuralPreconditioner,
    EnergySpecCoupler,
    KanervaSDMRAM,
    MPOLinearScratch,
    apply_1d_poisson,
    gibbs_3sat_solve,
    lut_mac_gemv,
    pack_ternary_4bit_lut,
    solve_poisson_pcg,
)
from llm2.research.principia_primitives import RMSNormFP32  # noqa: E402

OUT_REPORT = Path("/kaggle/working/principia_lab4b_report.json")


def save_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Blocks 1 & 2: T34 (Energy-Spec K=6) & T35 (kNN-Residual) on Qwen2.5-0.5B
# ---------------------------------------------------------------------------


def run_t34_t35_qwen(device: torch.device, *, smoke: bool) -> dict[str, Any]:
    print("\n=== Blocks 1 & 2: T34 (Energy-Spec Viterbi K=6) & T35 (kNN-Residual) ===", flush=True)
    if smoke:
        # Tiny synthetic LM hidden states + logits
        vocab, dim = 256, 64
        g = torch.Generator().manual_seed(42)
        h_tr = torch.randn(512, dim, generator=g, device=device)
        y_tr = torch.randint(0, vocab, (512,), generator=g, device=device)
        h_va = torch.randn(128, dim, generator=g, device=device)
        y_va = torch.randint(0, vocab, (128,), generator=g, device=device)
        lm_logits_va = torch.randn(128, vocab, generator=g, device=device)
    else:
        from datasets import load_dataset  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        token = os.environ.get("HF_TOKEN") or None
        model_id = "Qwen/Qwen2.5-0.5B"
        tok = AutoTokenizer.from_pretrained(model_id, token=token)
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, token=token).to(device).eval()

        ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:4000]")
        ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation[:400]")
        tr_text = "\n".join(x for x in ds_tr["text"] if len(x.strip()) > 40)[:80000]
        va_text = "\n".join(x for x in ds_va["text"] if len(x.strip()) > 40)[:16000]
        tr_ids = tok(tr_text, return_tensors="pt")["input_ids"][0]
        va_ids = tok(va_text, return_tensors="pt")["input_ids"][0]

        def _extract(ids: torch.Tensor, max_chunks: int, keep_logits: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            hs, ys, lgs = [], [], []
            n_ch = min(max_chunks, (len(ids) - 1) // 256)
            with torch.no_grad():
                for i in range(n_ch):
                    ch = ids[i * 256 : (i + 1) * 256].unsqueeze(0).to(device)
                    out = model(ch[:, :-1], output_hidden_states=True)
                    hs.append(out.hidden_states[-1][0].float().cpu())
                    ys.append(ch[0, 1:].cpu())
                    if keep_logits:
                        lgs.append(out.logits[0].float().cpu())
            return torch.cat(hs, dim=0), torch.cat(ys, dim=0), (torch.cat(lgs, dim=0) if keep_logits else None)

        h_tr_cpu, y_tr_cpu, _ = _extract(tr_ids, 48, keep_logits=False)
        h_va_cpu, y_va_cpu, lg_va_cpu = _extract(va_ids, 12, keep_logits=True)
        assert lg_va_cpu is not None
        vocab, dim = int(lg_va_cpu.size(-1)), int(h_tr_cpu.size(-1))
        h_tr, y_tr = h_tr_cpu.to(device), y_tr_cpu.to(device)
        h_va, y_va, lm_logits_va = h_va_cpu.to(device), y_va_cpu.to(device), lg_va_cpu.to(device)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # --- T35: kNN-Residual (Entropy-Gated Datastore) ---
    n_ds = min(12000, h_tr.size(0))
    keys_ds = F.normalize(h_tr[:n_ds].float(), dim=-1)  # [N_ds, D]
    vals_ds = y_tr[:n_ds]  # [N_ds]
    p_lm = F.softmax(lm_logits_va.float(), dim=-1)
    base_nll = float(F.cross_entropy(lm_logits_va.float(), y_va).item())
    base_ppl = math.exp(base_nll)
    ent = -(p_lm * torch.log(p_lm.clamp_min(1e-9))).sum(dim=-1)  # [N_va]

    # Precompute kNN probabilities for queried positions
    q_va = F.normalize(h_va.float(), dim=-1)
    t35_sweeps: dict[str, Any] = {"baseline_ppl": round(base_ppl, 3), "datastore_size": n_ds, "taus": {}}
    k_nn = 16
    lam = 0.25
    for tau in (0.0, 1.5, 2.5, 3.5):
        mask = ent > tau
        skip_pct = round(100.0 * float((~mask).float().mean().item()), 1)
        q_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        p_mix = p_lm.clone()
        if q_idx.numel() > 0:
            # Batched exact cosine kNN search in chunks to stay memory-safe
            for s in range(0, q_idx.numel(), 256):
                sl = q_idx[s : s + 256]
                sims = torch.matmul(q_va[sl], keys_ds.T)  # [B, N_ds]
                top_s, top_i = torch.topk(sims, k=min(k_nn, n_ds), dim=-1)
                w_nn = F.softmax(top_s * 10.0, dim=-1)  # [B, k]
                tok_nn = vals_ds[top_i]  # [B, k]
                p_knn = torch.zeros((sl.numel(), vocab), device=device, dtype=torch.float32)
                p_knn.scatter_add_(1, tok_nn, w_nn)
                p_mix[sl] = (1.0 - lam) * p_lm[sl] + lam * p_knn
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        nll = float(F.nll_loss(torch.log(p_mix.clamp_min(1e-9)), y_va).item())
        ppl = math.exp(nll)
        t35_sweeps["taus"][f"tau_{tau}"] = {
            "ppl": round(ppl, 3),
            "ppl_reduction_pct": round(100.0 * (base_ppl - ppl) / max(1e-6, base_ppl), 2),
            "skipped_pct": skip_pct,
            "ms_per_tok": round(dt_ms / max(1, y_va.numel()), 4),
        }
    print(f"[Block 2 T35 kNN-Residual] {json.dumps(t35_sweeps)}", flush=True)

    # --- T34: Energy-Spec (Coupled Ising/Viterbi K=6 Drafter) ---
    # Restrict to top-1024 frequent tokens in this corpus for clean, fast MTP K=6 head + coupler training
    uniq, counts = torch.unique(y_tr, return_counts=True)
    top_v = min(1024, uniq.numel())
    keep_toks = uniq[torch.topk(counts, k=top_v).indices]
    tok_to_sub = torch.full((vocab,), -1, dtype=torch.long, device=device)
    tok_to_sub[keep_toks] = torch.arange(top_v, device=device)

    y_tr_sub = tok_to_sub[y_tr]
    y_va_sub = tok_to_sub[y_va]
    # Train 6 independent MTP linear heads h_t -> y_{t+k} (k=0..5) + low-rank pairwise EnergySpecCoupler
    mtp_heads = nn.ModuleList([nn.Linear(dim, top_v) for _ in range(6)]).to(device)
    coupler = EnergySpecCoupler(top_v, rank=32).to(device)
    opt_h = torch.optim.AdamW(mtp_heads.parameters(), lr=5e-3)
    opt_c = torch.optim.AdamW(coupler.parameters(), lr=1e-2)
    n_tr_valid = h_tr.size(0) - 6
    steps = 15 if smoke else 250
    for _ in range(steps):
        idx = torch.randint(0, max(1, n_tr_valid), (128,), device=device)
        hb = h_tr[idx]
        opt_h.zero_grad(set_to_none=True)
        loss_h = torch.tensor(0.0, device=device)
        for k in range(6):
            yk = y_tr_sub[idx + k]
            valid = yk >= 0
            if valid.any():
                loss_h = loss_h + F.cross_entropy(mtp_heads[k](hb[valid]), yk[valid])
        loss_h.backward()
        opt_h.step()

        # Train pairwise coupler on real adjacent token transitions (y_{t+k}, y_{t+k+1})
        opt_c.zero_grad(set_to_none=True)
        p0 = y_tr_sub[idx]
        p1 = y_tr_sub[idx + 1]
        vpair = (p0 >= 0) & (p1 >= 0)
        if vpair.sum() > 2:
            eu = coupler.u(p0[vpair])
            ev = coupler.v(p1[vpair])
            # InfoNCE / bigram transition energy
            logits_bi = torch.matmul(eu, ev.T)
            loss_c = F.cross_entropy(logits_bi, torch.arange(logits_bi.size(0), device=device))
            loss_c.backward()
            opt_c.step()

    # Evaluate independent MTP K=6 vs Energy-Spec Viterbi K=6 on validation windows
    n_va_valid = min(512, h_va.size(0) - 6)
    with torch.no_grad():
        hv = h_va[:n_va_valid]
        unary = torch.stack([mtp_heads[k](hv) for k in range(6)], dim=1)  # [N, 6, top_v]
        targets = torch.stack([y_va_sub[k : k + n_va_valid] for k in range(6)], dim=1)  # [N, 6]
        valid_rows = (targets >= 0).all(dim=-1)
        unary = unary[valid_rows]
        targets = targets[valid_rows]

        indep_pred = unary.argmax(dim=-1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        vit_pred = coupler.viterbi_decode(unary, top_m=min(64, top_v), pair_weight=0.5)
        if device.type == "cuda":
            torch.cuda.synchronize()
        vit_ms_per_step = (time.perf_counter() - t0) * 1000.0 / max(1, unary.size(0))

        def _prefix_accept(pred: torch.Tensor, tgt: torch.Tensor) -> tuple[float, float]:
            eq = (pred == tgt).float()
            # Contiguous prefix match length (speculative decoding acceptance!)
            cum = torch.cumprod(eq, dim=-1)
            avg_acc_len = float(cum.sum(dim=-1).mean().item())
            pos_acc = float(eq.mean().item()) * 100.0
            return round(pos_acc, 2), round(avg_acc_len, 3)

        ind_acc, ind_len = _prefix_accept(indep_pred, targets)
        vit_acc, vit_len = _prefix_accept(vit_pred, targets)

    t34_res = {
        "n_eval_windows": int(unary.size(0)),
        "indep_k6_pos_acc_pct": ind_acc,
        "indep_k6_avg_accepted_toks": ind_len,
        "energy_spec_k6_pos_acc_pct": vit_acc,
        "energy_spec_k6_avg_accepted_toks": vit_len,
        "gain_pp": round(vit_acc - ind_acc, 2),
        "viterbi_ms_per_step": round(vit_ms_per_step, 4),
    }
    print(f"[Block 1 T34 Energy-Spec] {json.dumps(t34_res)}", flush=True)
    return {"t34_energy_spec": t34_res, "t35_knn_residual": t35_sweeps}


# ---------------------------------------------------------------------------
# Block 3: T14 — SDM-RAM (Kanerva Writable Pinned Host RAM for 10K Facts)
# ---------------------------------------------------------------------------


def run_block3_t14_sdm_ram(device: torch.device, *, smoke: bool) -> dict[str, Any]:
    print("\n=== Block 3: T14 SDM-RAM (Kanerva Writable Host RAM for 10K Facts) ===", flush=True)
    n_facts = 200 if smoke else 10000
    n_slots = 4096 if smoke else 65536
    key_dim, val_dim = 64, 64
    sdm = KanervaSDMRAM(key_dim=key_dim, val_dim=val_dim, n_slots=n_slots, n_hashes=4, seed=42)
    g = torch.Generator().manual_seed(42)
    keys = F.normalize(torch.randn(n_facts, key_dim, generator=g), dim=-1)
    vals = F.normalize(torch.randn(n_facts, val_dim, generator=g), dim=-1)

    t0 = time.perf_counter()
    sdm.write_batch(keys, vals)
    write_ms = (time.perf_counter() - t0) * 1000.0

    # Measure read + PCIe transfer to GPU for 256 queries
    q_idx = torch.arange(min(256, n_facts))
    t0 = time.perf_counter()
    got_cpu = sdm.read_batch(keys[q_idx])
    got_gpu = got_cpu.to(device, non_blocking=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    read_ms_per_tok = (time.perf_counter() - t0) * 1000.0 / q_idx.numel()

    # Exact top-1 retrieval against all N_facts candidate values
    sims = torch.matmul(F.normalize(got_cpu, dim=-1), vals.T)  # [Q, N_facts]
    recall_top1 = round(100.0 * float((sims.argmax(dim=-1) == q_idx).float().mean().item()), 2)
    mean_cos = round(float(F.cosine_similarity(got_cpu, vals[q_idx], dim=-1).mean().item()), 4)
    res = {
        "n_facts": n_facts,
        "n_slots": n_slots,
        "host_ram_mib": round((sdm.mem_v.numel() + sdm.mem_cnt.numel()) * 4 / (1024 * 1024), 2),
        "extra_vram_mib": 0.0,
        "recall_top1_pct": recall_top1,
        "mean_cosine": mean_cos,
        "write_total_ms": round(write_ms, 2),
        "pcie_read_ms_per_tok": round(read_ms_per_tok, 4),
    }
    print(f"[Block 3 T14 SDM-RAM] {json.dumps(res)}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Block 4: T42 — CTAL (Tiny Neural Smoother Inside Exact PCG — 128x OOD Scale!)
# ---------------------------------------------------------------------------


def run_block4_t42_ctal(device: torch.device, *, smoke: bool) -> dict[str, Any]:
    print("\n=== Block 4: T42 CTAL (Trained ONLY on N=32 -> Evaluated up to N=4096 = 128x OOD!) ===", flush=True)
    seed_all(42)
    precond = CTALNeuralPreconditioner(hidden=24).to(device)
    # Train ONLY on tiny N=32 Poisson problems to approximate A^{-1} r locally
    opt = torch.optim.Adam(precond.parameters(), lr=3e-3)
    for _ in range(30 if smoke else 400):
        u_true = torch.randn(32, 32, device=device)
        rhs = apply_1d_poisson(u_true)
        u_pred = precond(rhs)
        # Residual minimization ||A u_pred - rhs||^2
        loss = (apply_1d_poisson(u_pred) - rhs).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    # Also train an end-to-end MLP baseline on N=32 (cannot generalize to N != 32 without sliding/padding)
    e2e = nn.Sequential(nn.Linear(32, 128), nn.GELU(), nn.Linear(128, 32)).to(device)
    opt_e = torch.optim.Adam(e2e.parameters(), lr=3e-3)
    for _ in range(30 if smoke else 400):
        u_true = torch.randn(32, 32, device=device)
        rhs = apply_1d_poisson(u_true)
        loss = (e2e(rhs) - u_true).pow(2).mean()
        opt_e.zero_grad(set_to_none=True)
        loss.backward()
        opt_e.step()

    precond.eval()
    sizes = (32, 128) if smoke else (32, 256, 1024, 4096)
    res: dict[str, Any] = {"ctal_params": sum(p.numel() for p in precond.parameters()), "scales": {}}
    for n in sizes:
        u_true = torch.randn(4, n, device=device)
        rhs = apply_1d_poisson(u_true)
        it_cg, rel_cg = solve_poisson_pcg(rhs, None, tol=1e-4, max_iters=600)
        it_ctal, rel_ctal = solve_poisson_pcg(rhs, precond, tol=1e-4, max_iters=600)
        res["scales"][f"N{n}"] = {
            "ood_factor": f"{n // 32}x",
            "plain_cg_iters": it_cg,
            "plain_cg_rel_res": round(rel_cg, 6),
            "ctal_pcg_iters": it_ctal,
            "ctal_pcg_rel_res": round(rel_ctal, 6),
            "iter_speedup_x": round(it_cg / max(1, it_ctal), 2),
        }
    print(f"[Block 4 T42 CTAL] {json.dumps(res)}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Block 5: T24 — Denoise-CoT (Selective Bidirectional Repair vs AR)
# ---------------------------------------------------------------------------


def run_block5_t24_denoise_cot(device: torch.device, *, smoke: bool) -> dict[str, Any]:
    print("\n=== Block 5: T24 Denoise-CoT (Bidirectional Critic + Selective Repair) ===", flush=True)
    # Task: 16-digit running modular sum chain (d_0, d_1, ..., d_7 | s_0, ..., s_7 where s_i = (sum_{<=i} d_j) % 10)
    # Corrupt 20% of sum digits -> train tiny bidirectional critic+denoiser to detect & repair in 2 passes
    vocab = 12  # 0..9 + SEP(10) + MASK(11)
    seq_len = 17
    dim = 64
    seed_all(42)

    def _make_batch(bsz: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d = torch.randint(0, 10, (bsz, 8), device=device)
        s = torch.cumsum(d, dim=-1) % 10
        sep = torch.full((bsz, 1), 10, dtype=torch.long, device=device)
        clean = torch.cat([d, sep, s], dim=-1)  # [B, 17]
        corrupt = clean.clone()
        err_mask = torch.zeros((bsz, seq_len), dtype=torch.float32, device=device)
        for b in range(bsz):
            # Corrupt 2 random positions in the sum half (positions 9..16)
            for pos in random.sample(range(9, 17), k=2):
                old = int(corrupt[b, pos].item())
                corrupt[b, pos] = (old + random.randint(1, 9)) % 10
                err_mask[b, pos] = 1.0
        return corrupt, clean, err_mask

    class BiDenoiser(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            self.pos = nn.Embedding(seq_len, dim)
            enc_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=4, dim_feedforward=128, batch_first=True)
            self.enc = nn.TransformerEncoder(enc_layer, num_layers=3)
            self.critic_head = nn.Linear(dim, 1)
            self.token_head = nn.Linear(dim, 10)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            p = torch.arange(x.size(1), device=x.device).unsqueeze(0)
            h = self.enc(self.emb(x) + self.pos(p))
            return self.critic_head(h).squeeze(-1), self.token_head(h)

    model = BiDenoiser().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(25 if smoke else 450):
        corr, clean, emask = _make_batch(64)
        c_log, t_log = model(corr)
        loss_c = F.binary_cross_entropy_with_logits(c_log[:, 9:], emask[:, 9:])
        loss_t = F.cross_entropy(t_log[:, 9:].reshape(-1, 10), clean[:, 9:].reshape(-1))
        loss = loss_c + loss_t
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        corr, clean, emask = _make_batch(256)
        c_log, _ = model(corr)
        scores = torch.sigmoid(c_log[:, 9:]).reshape(-1)
        labels = emask[:, 9:].reshape(-1)
        # Exact ROC-AUC via Mann-Whitney rank statistic
        pos_s = scores[labels == 1]
        neg_s = scores[labels == 0]
        auc = float((pos_s.unsqueeze(1) > neg_s.unsqueeze(0)).float().mean().item())

        # 2-pass selective Denoise-CoT repair (only overwrite top-2 highest critic-error tokens!)
        cur = corr.clone()
        for _ in range(2):
            cl, tl = model(cur)
            top_bad = torch.topk(cl[:, 9:], k=2, dim=-1).indices + 9
            preds = tl.argmax(dim=-1)
            for b in range(cur.size(0)):
                for p in top_bad[b]:
                    cur[b, p] = preds[b, p]
        exact_before = round(100.0 * float((corr[:, 9:] == clean[:, 9:]).all(dim=-1).float().mean().item()), 2)
        exact_after = round(100.0 * float((cur[:, 9:] == clean[:, 9:]).all(dim=-1).float().mean().item()), 2)

    res = {
        "critic_auc": round(auc, 4),
        "exact_match_corrupted_pct": exact_before,
        "exact_match_denoise_2pass_pct": exact_after,
    }
    print(f"[Block 5 T24 Denoise-CoT] {json.dumps(res)}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Block 6: T28 — LUT-MAC (Four Russians / T-MAC on CPU & CUDA)
# ---------------------------------------------------------------------------


def run_block6_t28_lut_mac(device: torch.device, *, smoke: bool) -> dict[str, Any]:
    print("\n=== Block 6: T28 LUT-MAC (Multiplication-Free Ternary GEMV on CPU & GPU) ===", flush=True)
    dim = 256 if smoke else 2048
    w_t = torch.randint(-1, 2, (dim, dim)).float()
    packed_cpu = pack_ternary_4bit_lut(w_t)
    x_cpu = torch.randn(dim)
    y_ref = torch.matmul(w_t, x_cpu)
    y_lut = lut_mac_gemv(x_cpu, packed_cpu)
    max_err = float((y_ref - y_lut).abs().max().item())

    # CPU timing
    reps = 10 if smoke else 40
    t0 = time.perf_counter()
    for _ in range(reps):
        _ = torch.matmul(w_t, x_cpu)
    cpu_dense_ms = (time.perf_counter() - t0) * 1000.0 / reps
    t0 = time.perf_counter()
    for _ in range(reps):
        _ = lut_mac_gemv(x_cpu, packed_cpu)
    cpu_lut_ms = (time.perf_counter() - t0) * 1000.0 / reps

    res: dict[str, Any] = {
        "dim": dim,
        "max_abs_err": round(max_err, 6),
        "cpu_dense_ms": round(cpu_dense_ms, 3),
        "cpu_lut_ms": round(cpu_lut_ms, 3),
        "cpu_speedup_x": round(cpu_dense_ms / max(1e-6, cpu_lut_ms), 3),
    }
    if device.type == "cuda":
        w_g = w_t.half().to(device)
        p_g = packed_cpu.to(device)
        x_g = x_cpu.half().to(device)
        for _ in range(5):
            _ = torch.matmul(w_g, x_g)
            _ = lut_mac_gemv(x_g, p_g)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            _ = torch.matmul(w_g, x_g)
        torch.cuda.synchronize()
        gpu_dense_ms = (time.perf_counter() - t0) * 1000.0 / reps
        t0 = time.perf_counter()
        for _ in range(reps):
            _ = lut_mac_gemv(x_g, p_g)
        torch.cuda.synchronize()
        gpu_lut_ms = (time.perf_counter() - t0) * 1000.0 / reps
        res["gpu_dense_ms"] = round(gpu_dense_ms, 4)
        res["gpu_lut_ms"] = round(gpu_lut_ms, 4)
        res["gpu_speedup_x"] = round(gpu_dense_ms / max(1e-6, gpu_lut_ms), 3)
    print(f"[Block 6 T28 LUT-MAC] {json.dumps(res)}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Block 7: T8 — MPOLinear From-Scratch (Final Verdict on MPO vs Dense/Monarch)
# ---------------------------------------------------------------------------


class MPOByteLM(nn.Module):
    def __init__(self, dim: int, n_layers: int, n_heads: int, hidden: int, bond_dim: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(256, dim)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)
        self.n1 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.attns = nn.ModuleList([RoPEAttention(dim, n_heads) for _ in range(n_layers)])
        self.n2 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.ffns = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        MPOLinearScratch(dim, hidden, bond_dim),
                        MPOLinearScratch(dim, hidden, bond_dim),
                        MPOLinearScratch(hidden, dim, bond_dim),
                    ]
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNormFP32(dim)
        self.lm_head = nn.Linear(dim, 256, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        for n1, att, n2, ffn in zip(self.n1, self.attns, self.n2, self.ffns):
            h = h + att(n1(h))
            xn = n2(h)
            g, u, d = ffn
            h = h + d(F.silu(g(xn)) * u(xn))
        return self.lm_head(self.final_norm(h))


def run_block7_t8_mpo_scratch(device: torch.device, tr_b: torch.Tensor, va_b: torch.Tensor, *, smoke: bool) -> dict[str, Any]:
    print("\n=== Block 7: T8 MPOLinear From-Scratch (Final Verdict vs Dense/Monarch) ===", flush=True)
    dim = 64 if smoke else 256
    n_layers = 2 if smoke else 6
    n_heads = 4
    hidden = 128 if smoke else 768
    seq_len = 32 if smoke else 256
    bsz = 8 if smoke else 32
    steps = 12 if smoke else 450
    use_amp = device.type == "cuda"

    seed_all(42)
    m = MPOByteLM(dim, n_layers, n_heads, hidden, bond_dim=16).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    max_start = len(tr_b) - seq_len - 1
    t0 = time.perf_counter()
    m.train()
    for _ in range(steps):
        starts = torch.randint(0, max_start, (bsz,))
        batch = torch.stack([tr_b[s : s + seq_len + 1] for s in starts]).long().to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            lg = m(batch[:, :-1])
            loss = F.cross_entropy(lg.float().reshape(-1, 256), batch[:, 1:].reshape(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    m.eval()
    ls = []
    with torch.no_grad():
        for i in range(4 if smoke else 20):
            s = (i * seq_len) % max(1, len(va_b) - seq_len - 1)
            ch = va_b[s : s + seq_len + 1].long().unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                lg = m(ch[:, :-1])
                ls.append(float(F.cross_entropy(lg.float().reshape(-1, 256), ch[:, 1:].reshape(-1)).item()))
    bpb = round((sum(ls) / len(ls)) / math.log(2.0), 4)

    # B=1 d=1024 micro-bench vs Dense
    d_b = 128 if smoke else 1024
    lin_d = nn.Linear(d_b, d_b, bias=False).to(device).to(torch.float16 if use_amp else torch.float32)
    lin_m = MPOLinearScratch(d_b, d_b, bond_dim=16).to(device).to(torch.float16 if use_amp else torch.float32)
    xb = torch.randn(1, 1, d_b, device=device, dtype=torch.float16 if use_amp else torch.float32)
    with torch.no_grad():
        for _ in range(10):
            _ = lin_d(xb)
            _ = lin_m(xb)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            _ = lin_d(xb)
        if device.type == "cuda":
            torch.cuda.synchronize()
        us_d = (time.perf_counter() - t0) * 1e6 / 100.0
        t0 = time.perf_counter()
        for _ in range(100):
            _ = lin_m(xb)
        if device.type == "cuda":
            torch.cuda.synchronize()
        us_m = (time.perf_counter() - t0) * 1e6 / 100.0

    res = {
        "params": sum(p.numel() for p in m.parameters()),
        "val_bpb": bpb,
        "train_sec": round(dt, 2),
        "b1_dense_us": round(us_d, 2),
        "b1_mpo_us": round(us_m, 2),
        "b1_speedup_vs_dense": round(us_d / max(1e-6, us_m), 3),
    }
    print(f"[Block 7 T8 MPO-Scratch] {json.dumps(res)}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Block 8: T38 — Thermodynamic-Draft (Block M=8 Gibbs vs Iso-Eval Best-of-K)
# ---------------------------------------------------------------------------


def run_block8_t38_gibbs(*, smoke: bool) -> dict[str, Any]:
    print("\n=== Block 8: T38 Thermodynamic-Draft (Block M=8 Coupled Gibbs vs Best-of-K on 3-SAT) ===", flush=True)
    n_inst = 20 if smoke else 100
    n_vars = 8
    n_clauses = 28  # hard satisfiable planted 3-SAT instances
    g = torch.Generator().manual_seed(42)
    gibbs_solved = 0
    bon_solved = 0
    for i in range(n_inst):
        planted = torch.randint(0, 2, (n_vars,), generator=g)
        cv = torch.zeros((n_clauses, 3), dtype=torch.long)
        cs = torch.zeros((n_clauses, 3), dtype=torch.long)
        for c in range(n_clauses):
            vs = torch.randperm(n_vars, generator=g)[:3]
            sg = torch.randint(0, 2, (3,), generator=g)
            # Ensure planted solution satisfies at least 1 literal in the clause
            if not (planted[vs] == sg).any():
                sg[0] = planted[vs[0]]
            cv[c] = vs
            cs[c] = sg

        # Gibbs: 4 sweeps x 8 vars = 32 single-var updates (~64 energy evals)
        _, e_gibbs = gibbs_3sat_solve(cv, cs, n_vars=n_vars, n_sweeps=4, beta=3.5, seed=100 + i)
        if e_gibbs == 0:
            gibbs_solved += 1

        # Iso-eval Best-of-64 independent random samples
        best_e = n_clauses
        for _ in range(64):
            cand = torch.randint(0, 2, (n_vars,), generator=g)
            e = int((~(cand[cv] == cs).any(dim=-1)).sum().item())
            if e < best_e:
                best_e = e
        if best_e == 0:
            bon_solved += 1

    res = {
        "n_instances": n_inst,
        "best_of_64_solved_pct": round(100.0 * bon_solved / n_inst, 2),
        "gibbs_4sweeps_solved_pct": round(100.0 * gibbs_solved / n_inst, 2),
        "gain_pp": round(100.0 * (gibbs_solved - bon_solved) / n_inst, 2),
    }
    print(f"[Block 8 T38 Gibbs] {json.dumps(res)}", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-cpu", action="store_true", help="Fast CPU dry-run verifying all 8 Onda 6 blocks")
    args = parser.parse_args()

    device = torch.device("cpu" if args.smoke_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    tr_b, va_b = load_wikitext_bytes(args.smoke_cpu)
    report: dict[str, Any] = {
        "suite": "principia_lumina_onda6_lab4b",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    report["blocks1_2_t34_t35"] = run_t34_t35_qwen(device, smoke=args.smoke_cpu)
    if not args.smoke_cpu:
        save_json_atomic(OUT_REPORT, report)

    report["block3_t14_sdm_ram"] = run_block3_t14_sdm_ram(device, smoke=args.smoke_cpu)
    if not args.smoke_cpu:
        save_json_atomic(OUT_REPORT, report)

    report["block4_t42_ctal"] = run_block4_t42_ctal(device, smoke=args.smoke_cpu)
    if not args.smoke_cpu:
        save_json_atomic(OUT_REPORT, report)

    report["block5_t24_denoise_cot"] = run_block5_t24_denoise_cot(device, smoke=args.smoke_cpu)
    if not args.smoke_cpu:
        save_json_atomic(OUT_REPORT, report)

    report["block6_t28_lut_mac"] = run_block6_t28_lut_mac(device, smoke=args.smoke_cpu)
    if not args.smoke_cpu:
        save_json_atomic(OUT_REPORT, report)

    report["block7_t8_mpo_scratch"] = run_block7_t8_mpo_scratch(device, tr_b, va_b, smoke=args.smoke_cpu)
    if not args.smoke_cpu:
        save_json_atomic(OUT_REPORT, report)

    report["block8_t38_gibbs"] = run_block8_t38_gibbs(smoke=args.smoke_cpu)
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if args.smoke_cpu:
        print("[SMOKE-CPU] Onda 6 (Lab 4B) passed all 8 blocks!", flush=True)
    else:
        save_json_atomic(OUT_REPORT, report)
        print(f"\n[DONE] Saved Onda 6 Lab 4B report to {OUT_REPORT}", flush=True)


if __name__ == "__main__":
    main()
