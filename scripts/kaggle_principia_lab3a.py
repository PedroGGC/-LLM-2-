"""Principia Lumina — Onda 3 (Lab 3A): Breaking rank(S)<=D & O(1) Post-Transformer Language Model.

Tests all Onda 3 theories on Tesla T4 (FP32 internal recurrences for zero NaN):
  1. T5  (Dynamic Variable Tracking with 10x overwrites / active erasure)
  2. T12 (Welch-DAM) + T13 (ECC-State) + T45 (Antikythera) + T48 (Differential CKDA)
     on Overload Recall (N_keys = 8, 16, 32, 48 with head_dim=16, strict iso-state-bytes!)
  3. T15 (Koopman-CKDA) on Chomsky OOD extrapolation (Parity & S_5 permutation composition)
  4. T16 (Poincare-State FP32 d=32 vs Euclidean d=32 & d=128 on depth=12 binary tree ancestry)
  5. T5  (Principia-Core O(1) Language Model on real WikiText-103: Morpho K=2 + Action-Angle + Haar-FFN)
  6. T9 + T43 + T46 (FMM-Mixer + MappedAttention + Loci-Palace CUDA routing at T=4K, 16K, 64K)

Saves atomic JSON incrementally to /kaggle/working/principia_lab3a_report.json.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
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

from llm2.research.principia_lab2b import (  # noqa: E402
    HaarWaveletFFN,
    MorphoChebyFusedBank,
    MorphoChebyFusedLinear,
)
from llm2.research.principia_lab3a import (  # noqa: E402
    AntikytheraCKDALayer,
    DifferentialCKDALayer,
    ECCStateLayer,
    KoopmanCKDALayer,
    WelchDAMLayer,
    benchmark_long_context_routing,
    poincare_distance_fp32,
)
from llm2.research.principia_primitives import RMSNormFP32, SymplecticCKDALayer  # noqa: E402

OUT_REPORT = Path("/kaggle/working/principia_lab3a_report.json")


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
# Shared Sequence Classifier Wrapper for Memory & Automata Benchmarks
# ---------------------------------------------------------------------------


class RecurrentSeqModel(nn.Module):
    def __init__(self, vocab: int, dim: int, n_layers: int, layer_fn: Any) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)
        self.layers = nn.ModuleList([layer_fn() for _ in range(n_layers)])
        self.norms = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.final_norm = RMSNormFP32(dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.embed(x)
        aux = torch.tensor(0.0, device=x.device)
        for norm, lyr in zip(self.norms, self.layers):
            h = h + lyr(norm(h))
            if hasattr(lyr, "last_welch_loss"):
                aux = aux + lyr.last_welch_loss
        return self.head(self.final_norm(h)), aux


# ---------------------------------------------------------------------------
# Block 1: T5 — Dynamic Variable Tracking (10x Overwrites / Active Erasure)
# ---------------------------------------------------------------------------


def _sample_dynamic_tracking_batch(
    bsz: int, seq_len: int, n_vars: int, n_vals: int, n_updates: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    # Vocab: 0=distractor, 1..n_vars=var_id, (1+n_vars)..(n_vars+n_vals)=val_id, last=QUERY
    q_tok = 1 + n_vars + n_vals
    x = torch.zeros((bsz, seq_len), dtype=torch.long, device=device)
    y = torch.zeros((bsz,), dtype=torch.long, device=device)
    for b in range(bsz):
        state = {}
        # Spread n_updates (var, val) pairs across [0, seq_len - 4]
        positions = sorted(random.sample(range(0, seq_len - 4, 2), k=min(n_updates, (seq_len - 4) // 2)))
        for pos in positions:
            vid = random.randint(1, n_vars)
            val = random.randint(1 + n_vars, n_vars + n_vals)
            x[b, pos] = vid
            x[b, pos + 1] = val
            state[vid] = val
        # Query a variable that was overwritten at least once if possible
        q_var = random.choice(list(state.keys()))
        x[b, seq_len - 2] = q_tok
        x[b, seq_len - 1] = q_var
        y[b] = state[q_var]
    return x, y


def run_block1_dynamic_tracking(device: torch.device, *, steps: int = 450) -> dict[str, Any]:
    print("\n=== Block 1: T5 Dynamic Variable Tracking (10x Overwrites) ===", flush=True)
    n_vars, n_vals = 8, 16
    vocab = 2 + n_vars + n_vals
    dim = 128
    builders = {
        "ckda_combined": lambda: SymplecticCKDALayer(dim, n_heads=8, use_so2_binding=True, action_heads=2),
        "antikythera_ckda": lambda: AntikytheraCKDALayer(dim, n_heads=8, action_heads=2),
        "diff_ckda": lambda: DifferentialCKDALayer(dim, n_heads=8, action_heads=2),
    }
    out: dict[str, Any] = {}
    for name, fn in builders.items():
        seed_all(42)
        m = RecurrentSeqModel(vocab, dim, 2, fn).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
        t0 = time.perf_counter()
        for _ in range(steps):
            xb, yb = _sample_dynamic_tracking_batch(32, 96, n_vars, n_vals, 24, device)
            opt.zero_grad(set_to_none=True)
            logits, _ = m(xb)
            loss = F.cross_entropy(logits[:, -1].float(), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        dt = time.perf_counter() - t0
        m.eval()
        accs: dict[str, float] = {}
        with torch.no_grad():
            for tlen, nupd in ((96, 24), (192, 48)):
                corr, tot = 0, 0
                for _ in range(12):
                    xb, yb = _sample_dynamic_tracking_batch(32, tlen, n_vars, n_vals, nupd, device)
                    pred = m(xb)[0][:, -1].argmax(dim=-1)
                    corr += int((pred == yb).sum().item())
                    tot += yb.numel()
                accs[f"T{tlen}_upd{nupd}"] = round(100.0 * corr / max(1, tot), 2)
        out[name] = {"params": sum(p.numel() for p in m.parameters()), "train_sec": round(dt, 2), "acc_pct": accs}
        print(f"[Block 1] {name:18s} | acc={accs} | {dt:.1f}s", flush=True)
        del m, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Block 2: Overload Recall (N_keys = 8, 16, 32, 48 > head_dim=16, ISO-STATE-BYTES)
# ---------------------------------------------------------------------------


def _sample_overload_recall_batch(
    bsz: int, n_pairs: int, n_keys_vocab: int, n_vals: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    # Sequence: n_pairs * 2 tokens + 16 distractor tokens + [QUERY, key]
    q_tok = 1 + n_keys_vocab + n_vals
    seq_len = n_pairs * 2 + 18
    x = torch.zeros((bsz, seq_len), dtype=torch.long, device=device)
    y = torch.zeros((bsz,), dtype=torch.long, device=device)
    for b in range(bsz):
        keys = random.sample(range(1, 1 + n_keys_vocab), k=n_pairs)
        vals = [random.randint(1 + n_keys_vocab, n_keys_vocab + n_vals) for _ in range(n_pairs)]
        for i, (k, v) in enumerate(zip(keys, vals)):
            x[b, 2 * i] = k
            x[b, 2 * i + 1] = v
        pick = random.randrange(n_pairs)
        x[b, seq_len - 2] = q_tok
        x[b, seq_len - 1] = keys[pick]
        y[b] = vals[pick]
    return x, y


def run_block2_overload_recall(device: torch.device, *, steps: int = 500) -> dict[str, Any]:
    print("\n=== Block 2: Overload Recall (N_keys = 8..48 vs head_dim=16, Iso-State-Bytes = 2048 floats/layer) ===", flush=True)
    n_keys_vocab, n_vals = 64, 16
    vocab = 2 + n_keys_vocab + n_vals
    # All variants have EXACTLY 2048 floats of recurrent state per layer!
    # H=8, D=16 -> 8*16*16 = 2048; H=2, D=32 -> 2*32*32 = 2048!
    configs: list[tuple[str, int, Any]] = [
        ("ckda_combined_h8d16", 128, lambda: SymplecticCKDALayer(128, n_heads=8, use_so2_binding=True, action_heads=4)),
        ("ckda_wide_h2d32_iso", 64, lambda: SymplecticCKDALayer(64, n_heads=2, use_so2_binding=True, action_heads=1)),
        ("welch_dam_h8d16", 128, lambda: WelchDAMLayer(128, n_heads=8, action_heads=4)),
        ("ecc_state_h8d16", 128, lambda: ECCStateLayer(128, n_heads=8, action_heads=4)),
        ("antikythera_h8d16", 128, lambda: AntikytheraCKDALayer(128, n_heads=8, action_heads=4)),
        ("diff_ckda_h8d16", 128, lambda: DifferentialCKDALayer(128, n_heads=8, action_heads=4)),
    ]
    out: dict[str, Any] = {}
    for name, dim, fn in configs:
        seed_all(42)
        m = RecurrentSeqModel(vocab, dim, 2, fn).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
        t0 = time.perf_counter()
        for _ in range(steps):
            # Train across mixed load N_keys in {8, 16, 24}
            npairs = random.choice((8, 16, 24))
            xb, yb = _sample_overload_recall_batch(32, npairs, n_keys_vocab, n_vals, device)
            opt.zero_grad(set_to_none=True)
            logits, aux = m(xb)
            loss = F.cross_entropy(logits[:, -1].float(), yb) + 0.02 * aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        dt = time.perf_counter() - t0
        m.eval()
        accs: dict[str, float] = {}
        with torch.no_grad():
            for npairs in (8, 16, 32, 48):
                corr, tot = 0, 0
                for _ in range(12):
                    xb, yb = _sample_overload_recall_batch(32, npairs, n_keys_vocab, n_vals, device)
                    pred = m(xb)[0][:, -1].argmax(dim=-1)
                    corr += int((pred == yb).sum().item())
                    tot += yb.numel()
                accs[f"N{npairs}"] = round(100.0 * corr / max(1, tot), 2)
        out[name] = {
            "dim": dim,
            "state_floats_per_layer": 2048,
            "params": sum(p.numel() for p in m.parameters()),
            "train_sec": round(dt, 2),
            "recall_acc_pct": accs,
        }
        print(f"[Block 2] {name:20s} | params={out[name]['params']:7d} | acc={accs} | {dt:.1f}s", flush=True)
        del m, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Block 3: T15 — Koopman-CKDA on Chomsky OOD (Parity & S_5 Permutations)
# ---------------------------------------------------------------------------


def _sample_parity_batch(bsz: int, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    bits = torch.randint(0, 2, (bsz, seq_len), device=device)
    parity = bits.sum(dim=-1) % 2
    return bits, parity


_S5_PERMS = list(itertools.permutations(range(5)))  # 120 elements
_S5_IDX = {p: i for i, p in enumerate(_S5_PERMS)}
_S5_GENS = [
    (1, 0, 2, 3, 4),  # transposition (0 1)
    (1, 2, 3, 4, 0),  # 5-cycle (0 1 2 3 4)
    (0, 2, 1, 3, 4),  # (1 2)
    (0, 1, 2, 3, 4),  # identity
]


def _sample_s5_batch(bsz: int, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    ops = torch.randint(0, len(_S5_GENS), (bsz, seq_len), device=device)
    targets = torch.zeros((bsz,), dtype=torch.long, device=device)
    ops_cpu = ops.cpu().tolist()
    for b in range(bsz):
        cur = [0, 1, 2, 3, 4]
        for op in ops_cpu[b]:
            g = _S5_GENS[op]
            cur = [cur[g[i]] for i in range(5)]
        targets[b] = _S5_IDX[tuple(cur)]
    return ops, targets


def run_block3_koopman_chomsky(device: torch.device, *, steps: int = 450) -> dict[str, Any]:
    print("\n=== Block 3: T15 Koopman-CKDA on Chomsky OOD (Parity & S_5, train T<=48 -> eval T=192, 384) ===", flush=True)
    out: dict[str, Any] = {}
    for task_name, vocab_in, vocab_out, sampler in (
        ("parity", 2, 2, _sample_parity_batch),
        ("s5_group", 4, 120, _sample_s5_batch),
    ):
        out[task_name] = {}
        dim = 64
        for name, fn in (
            ("ckda_combined", lambda: SymplecticCKDALayer(dim, n_heads=4, use_so2_binding=True, action_heads=2)),
            ("koopman_ckda", lambda: KoopmanCKDALayer(dim)),
        ):
            seed_all(42)
            m = RecurrentSeqModel(max(vocab_in, vocab_out), dim, 2, fn).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=0.01)
            t0 = time.perf_counter()
            nan_seen = False
            for _ in range(steps):
                tlen = random.randint(8, 48)
                xb, yb = sampler(32, tlen, device)
                opt.zero_grad(set_to_none=True)
                logits, _ = m(xb)
                loss = F.cross_entropy(logits[:, -1, :vocab_out].float(), yb)
                if not torch.isfinite(loss):
                    nan_seen = True
                    break
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            dt = time.perf_counter() - t0
            m.eval()
            accs: dict[str, float] = {}
            with torch.no_grad():
                for elen in (48, 192, 384):
                    corr, tot = 0, 0
                    for _ in range(10):
                        xb, yb = sampler(32, elen, device)
                        pred = m(xb)[0][:, -1, :vocab_out].argmax(dim=-1)
                        corr += int((pred == yb).sum().item())
                        tot += yb.numel()
                    accs[f"T{elen}"] = round(100.0 * corr / max(1, tot), 2)
            out[task_name][name] = {"nan_seen": nan_seen, "train_sec": round(dt, 2), "acc_pct": accs}
            print(f"[Block 3] {task_name:8s} | {name:14s} | acc={accs} | nan={nan_seen}", flush=True)
            del m, opt
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Block 4: T16 — Poincare-State (FP32 d=32) vs Euclidean (d=32 & d=128) on Depth-12 Tree
# ---------------------------------------------------------------------------


def _sample_tree_ancestry_pairs(n_pairs: int, depth: int = 12) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Binary heap tree 1..(2^depth - 1): label=1 iff u is ancestor of v."""
    max_node = (1 << depth) - 1
    u_list, v_list, y_list = [], [], []
    for _ in range(n_pairs // 2):
        # Positive pair: pick deep node v, walk up k steps to ancestor u
        v = random.randint(2, max_node)
        anc = []
        cur = v // 2
        while cur >= 1:
            anc.append(cur)
            cur //= 2
        u = random.choice(anc)
        u_list.append(u)
        v_list.append(v)
        y_list.append(1.0)
        # Negative pair: random non-ancestor pair
        u2 = random.randint(1, max_node)
        v2 = random.randint(1, max_node)
        cur = v2
        is_anc = False
        while cur >= 1:
            if cur == u2:
                is_anc = True
                break
            cur //= 2
        u_list.append(u2)
        v_list.append(v2)
        y_list.append(1.0 if is_anc else 0.0)
    return torch.tensor(u_list, dtype=torch.long), torch.tensor(v_list, dtype=torch.long), torch.tensor(y_list, dtype=torch.float32)


def run_block4_poincare_tree(device: torch.device, *, steps: int = 600) -> dict[str, Any]:
    print("\n=== Block 4: T16 Poincare-State (FP32 d=32) vs Euclidean (d=32, d=128) on Depth-12 Tree ===", flush=True)
    depth = 12
    n_nodes = (1 << depth)
    seed_all(42)
    # Train on 20K pairs, evaluate on 4K held-out pairs
    tr_u, tr_v, tr_y = _sample_tree_ancestry_pairs(20000, depth)
    va_u, va_v, va_y = _sample_tree_ancestry_pairs(4000, depth)
    tr_u, tr_v, tr_y = tr_u.to(device), tr_v.to(device), tr_y.to(device)
    va_u, va_v, va_y = va_u.to(device), va_v.to(device), va_y.to(device)

    out: dict[str, Any] = {}
    for name, geom, dim in (("poincare_d32", "poincare", 32), ("euclid_d32", "euclid", 32), ("euclid_d128", "euclid", 128)):
        seed_all(42)
        emb = nn.Embedding(n_nodes, dim).to(device)
        nn.init.uniform_(emb.weight, -0.02, 0.02)
        scale = nn.Parameter(torch.tensor(1.0, device=device))
        bias = nn.Parameter(torch.tensor(0.0, device=device))
        opt = torch.optim.Adam([emb.weight, scale, bias], lr=2e-2)
        nan_count = 0
        t0 = time.perf_counter()
        for _ in range(steps):
            idx = torch.randint(0, len(tr_y), (512,), device=device)
            u, v, y = emb(tr_u[idx]), emb(tr_v[idx]), tr_y[idx]
            if geom == "poincare":
                d = poincare_distance_fp32(u, v)
                # Ancestor has smaller hyperbolic radius than descendant
                r_diff = v.float().norm(dim=-1) - u.float().norm(dim=-1)
                logits = -scale * d + 2.0 * r_diff + bias
            else:
                d = (u.float() - v.float()).norm(dim=-1)
                r_diff = v.float().norm(dim=-1) - u.float().norm(dim=-1)
                logits = -scale * d + 2.0 * r_diff + bias
            loss = F.binary_cross_entropy_with_logits(logits, y)
            if not torch.isfinite(loss):
                nan_count += 1
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([emb.weight], 1.0)
            opt.step()
            if geom == "poincare":
                with torch.no_grad():
                    norms = emb.weight.data.norm(dim=-1, keepdim=True).clamp_min(1e-7)
                    emb.weight.data = torch.where(norms >= 0.99, emb.weight.data / norms * 0.99, emb.weight.data)
        dt = time.perf_counter() - t0
        with torch.no_grad():
            u, v = emb(va_u), emb(va_v)
            d = poincare_distance_fp32(u, v) if geom == "poincare" else (u.float() - v.float()).norm(dim=-1)
            r_diff = v.float().norm(dim=-1) - u.float().norm(dim=-1)
            pred = ((-scale * d + 2.0 * r_diff + bias) > 0).float()
            acc = round(100.0 * float((pred == va_y).float().mean().item()), 2)
        out[name] = {"dim": dim, "val_acc_pct": acc, "nan_count": nan_count, "train_sec": round(dt, 2)}
        print(f"[Block 4] {name:14s} | val_acc={acc}% | nan={nan_count} | {dt:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# Block 5: T5 — Real WikiText-103 O(1) Post-Transformer (Principia-Core vs Dense)
# ---------------------------------------------------------------------------


class SwiGLUDense(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.g = nn.Linear(dim, hidden, bias=False)
        self.u = nn.Linear(dim, hidden, bias=False)
        self.d = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.d(F.silu(self.g(x)) * self.u(x))


class MorphoHaarFFN(nn.Module):
    """Combines Onda 2 champions: causal 2-tap Haar lifting + shared Morpho-Cheby K=2 banks."""

    def __init__(self, banks: dict[str, MorphoChebyFusedBank], depth_z: float) -> None:
        super().__init__()
        self.a_g = MorphoChebyFusedLinear(banks["a_g"], depth_z)
        self.a_u = MorphoChebyFusedLinear(banks["a_u"], depth_z)
        self.a_d = MorphoChebyFusedLinear(banks["a_d"], depth_z)
        self.d_g = MorphoChebyFusedLinear(banks["d_g"], depth_z)
        self.d_u = MorphoChebyFusedLinear(banks["d_u"], depth_z)
        self.d_d = MorphoChebyFusedLinear(banks["d_d"], depth_z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_prev = torch.cat([x[:, :1, :], x[:, :-1, :]], dim=1)
        inv_s2 = 1.0 / math.sqrt(2.0)
        approx = (x + x_prev) * inv_s2
        detail = (x - x_prev) * inv_s2
        ya = self.a_d(F.silu(self.a_g(approx)) * self.a_u(approx))
        yd = self.d_d(F.silu(self.d_g(detail)) * self.d_u(detail))
        return (ya + yd) * inv_s2


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).contiguous().view(bsz, seqlen, dim))


class ByteLM3A(nn.Module):
    def __init__(self, variant: str, *, dim: int = 256, n_layers: int = 6, n_heads: int = 8, hidden: int = 768) -> None:
        super().__init__()
        self.embed = nn.Embedding(256, dim)
        nn.init.normal_(self.embed.weight, 0.0, 0.02)
        self.n1 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.n2 = nn.ModuleList([RMSNormFP32(dim) for _ in range(n_layers)])
        self.mixers = nn.ModuleList()
        self.ffns = nn.ModuleList()

        morpho_banks = None
        if variant == "principia_core_o1":
            h_a, h_d = hidden // 4, (hidden * 3) // 4
            morpho_banks = nn.ModuleDict(
                {
                    "a_g": MorphoChebyFusedBank(dim, h_a, order=2),
                    "a_u": MorphoChebyFusedBank(dim, h_a, order=2),
                    "a_d": MorphoChebyFusedBank(h_a, dim, order=2),
                    "d_g": MorphoChebyFusedBank(dim, h_d, order=2),
                    "d_u": MorphoChebyFusedBank(dim, h_d, order=2),
                    "d_d": MorphoChebyFusedBank(h_d, dim, order=2),
                }
            )
            self.morpho_banks = morpho_banks

        for l_idx in range(n_layers):
            z = -1.0 + 2.0 * l_idx / max(1, n_layers - 1)
            if variant == "transformer_dense":
                self.mixers.append(CausalSelfAttention(dim, n_heads))
                self.ffns.append(SwiGLUDense(dim, hidden))
            elif variant == "gated_deltanet":
                self.mixers.append(SymplecticCKDALayer(dim, n_heads, use_so2_binding=False, action_heads=0))
                self.ffns.append(SwiGLUDense(dim, hidden))
            elif variant == "action_angle_so2":
                self.mixers.append(SymplecticCKDALayer(dim, n_heads, use_so2_binding=True, action_heads=2))
                self.ffns.append(SwiGLUDense(dim, hidden))
            elif variant == "antikythera_ckda":
                self.mixers.append(AntikytheraCKDALayer(dim, n_heads, action_heads=2))
                self.ffns.append(SwiGLUDense(dim, hidden))
            elif variant == "principia_core_o1":
                assert morpho_banks is not None
                self.mixers.append(SymplecticCKDALayer(dim, n_heads, use_so2_binding=True, action_heads=2))
                self.ffns.append(MorphoHaarFFN(morpho_banks, z))
            else:
                raise ValueError(variant)

        self.final_norm = RMSNormFP32(dim)
        self.lm_head = nn.Linear(dim, 256, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        for n1, mx, n2, ffn in zip(self.n1, self.mixers, self.n2, self.ffns):
            h = h + mx(n1(h))
            h = h + ffn(n2(h))
        return self.lm_head(self.final_norm(h))


def _load_wikitext_bytes(smoke: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if smoke:
        g = torch.Generator().manual_seed(42)
        return torch.randint(32, 122, (4096,), dtype=torch.uint8, generator=g), torch.randint(32, 122, (1024,), dtype=torch.uint8, generator=g)
    from datasets import load_dataset  # type: ignore

    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:60000]")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    tr_b = "\n".join(x for x in ds_tr["text"] if x).encode("utf-8")
    va_b = "\n".join(x for x in ds_va["text"] if x).encode("utf-8")
    return torch.tensor(list(tr_b), dtype=torch.uint8), torch.tensor(list(va_b), dtype=torch.uint8)


def run_block5_wikitext_o1(device: torch.device, *, smoke: bool = False) -> dict[str, Any]:
    print("\n=== Block 5: T5 Principia-Core O(1) Language Model on Real WikiText-103 ===", flush=True)
    tr_bytes, va_bytes = _load_wikitext_bytes(smoke)
    dim = 64 if smoke else 256
    n_layers = 2 if smoke else 6
    n_heads = 4 if smoke else 8
    hidden = 128 if smoke else 768
    seq_len = 32 if smoke else 192
    batch_size = 8 if smoke else 32
    steps = 12 if smoke else 450
    use_amp = device.type == "cuda"

    out: dict[str, Any] = {}
    for variant in ("transformer_dense", "gated_deltanet", "action_angle_so2", "antikythera_ckda", "principia_core_o1"):
        seed_all(42)
        m = ByteLM3A(variant, dim=dim, n_layers=n_layers, n_heads=n_heads, hidden=hidden).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        m.train()
        max_start = len(tr_bytes) - seq_len - 1
        for _ in range(steps):
            starts = torch.randint(0, max_start, (batch_size,))
            batch = torch.stack([tr_bytes[s : s + seq_len + 1] for s in starts]).long().to(device)
            inp, tgt = batch[:, :-1], batch[:, 1:]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = m(inp)
                loss = F.cross_entropy(logits.float().reshape(-1, 256), tgt.reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1) if device.type == "cuda" else 0.0

        m.eval()
        val_losses = []
        n_eval = 4 if smoke else 24
        with torch.no_grad():
            for i in range(n_eval):
                s = (i * seq_len) % max(1, len(va_bytes) - seq_len - 1)
                chunk = va_bytes[s : s + seq_len + 1].long().unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lg = m(chunk[:, :-1])
                    val_losses.append(float(F.cross_entropy(lg.float().reshape(-1, 256), chunk[:, 1:].reshape(-1)).item()))
        vloss = sum(val_losses) / len(val_losses)
        vbpb = vloss / math.log(2.0)
        tok_s = (steps * batch_size * seq_len) / max(1e-6, dt)
        out[variant] = {
            "params": sum(p.numel() for p in m.parameters()),
            "kv_cache_complexity": "O(T)" if variant == "transformer_dense" else "O(1)",
            "val_loss": round(vloss, 4),
            "val_bpb": round(vbpb, 4),
            "train_sec": round(dt, 2),
            "train_tok_s": round(tok_s, 1),
            "peak_vram_mib": peak_mib,
        }
        print(
            f"[Block 5] {variant:18s} | params={out[variant]['params']:9,d} | bpb={vbpb:.4f} | "
            f"{tok_s:.1f} tok/s | vram={peak_mib} MiB",
            flush=True,
        )
        del m, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Block 6: T9 + T43 + T46 — Long-Context Routing (4K, 16K, 64K)
# ---------------------------------------------------------------------------


def run_block6_long_context(device: torch.device, *, smoke: bool = False) -> dict[str, Any]:
    print("\n=== Block 6: T9 (FMM-Mixer) + T43/T46 (MappedAttention/Loci-Palace) at 4K..64K ===", flush=True)
    lengths = (512,) if smoke else (4096, 16384, 65536)
    res: dict[str, Any] = {}
    for seq_len in lengths:
        r = benchmark_long_context_routing(seq_len, n_heads=4, head_dim=64, page_size=64, top_pages=8, device=device)
        res[f"T{seq_len}"] = r
        print(f"[Block 6] T={seq_len:5d} -> {json.dumps(r)}", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-cpu", action="store_true", help="Fast CPU dry-run verifying all 6 blocks")
    args = parser.parse_args()

    device = torch.device("cpu" if args.smoke_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    report: dict[str, Any] = {
        "suite": "principia_lumina_onda3_lab3a",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    report["block1_dynamic_tracking_t5"] = run_block1_dynamic_tracking(device, steps=8 if args.smoke_cpu else 450)
    if not args.smoke_cpu:
        save_json_atomic(OUT_REPORT, report)

    report["block2_overload_recall"] = run_block2_overload_recall(device, steps=8 if args.smoke_cpu else 500)
    if not args.smoke_cpu:
        save_json_atomic(OUT_REPORT, report)

    report["block3_chomsky_koopman_t15"] = run_block3_koopman_chomsky(device, steps=8 if args.smoke_cpu else 450)
    if not args.smoke_cpu:
        save_json_atomic(OUT_REPORT, report)

    report["block4_poincare_tree_t16"] = run_block4_poincare_tree(device, steps=15 if args.smoke_cpu else 600)
    if not args.smoke_cpu:
        save_json_atomic(OUT_REPORT, report)

    report["block5_wikitext_principia_core_t5"] = run_block5_wikitext_o1(device, smoke=args.smoke_cpu)
    if not args.smoke_cpu:
        save_json_atomic(OUT_REPORT, report)

    report["block6_long_context_t9_t43_t46"] = run_block6_long_context(device, smoke=args.smoke_cpu)
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if args.smoke_cpu:
        print("[SMOKE-CPU] Onda 3 (Lab 3A) passed all 6 blocks!", flush=True)
    else:
        save_json_atomic(OUT_REPORT, report)
        print(f"\n[DONE] Saved Onda 3 Lab 3A report to {OUT_REPORT}", flush=True)


if __name__ == "__main__":
    main()
