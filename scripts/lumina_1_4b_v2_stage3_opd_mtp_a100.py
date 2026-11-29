"""Lumina-1-4B v2 Stage 3 (A100 BF16 — Colab or Modal):
Phase A: On-Policy Distillation (OPD) against Qwen/Qwen3-14B (BF16 on 80GB, 4-bit NF4 on 40GB)
Phase B: 1-Layer Weight-Tied MTP Head (student frozen)
Phase C: Exact SelfSpeculativeMTPDecode parity + Ringue-identical QA/GSM8K/RULER evaluation
"""

from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from safetensors.torch import load_model, save_model
import torch
from torch import nn
from torch.nn import functional as F

from llm2.architectures.fractal_delta import FractalDecode, FractalDeltaMemory
from llm2.config import ModelConfig, ResearchConfig
from llm2.model import RMSNorm
from llm2.research.decode_optimization import SelfSpeculativeMTPDecode
from llm2.research.lumina_3b_pipeline import run_on_policy_distill


class TiedMTPHead(nn.Module):
    """Lightweight 1-layer residual MTP head (t+2) sharing the frozen student lm_head."""

    def __init__(self, d_model: int, lm_head: nn.Linear, norm_eps: float = 1e-6):
        super().__init__()
        self.norm = RMSNorm(d_model, eps=norm_eps)
        self.w1 = nn.Linear(d_model, d_model, bias=False)
        self.w2 = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.w2.weight)
        # Keep non-parameter reference so save_model(mtp_head) never duplicates lm_head weights.
        self._lm_head_ref = [lm_head]

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        w_dtype = self.w1.weight.dtype
        h_in = hidden.to(w_dtype)
        h = h_in + self.w2(F.silu(self.w1(self.norm(h_in))))
        lm = self._lm_head_ref[0]
        return lm(h.to(lm.weight.dtype))


def load_lumina_checkpoint(ckpt_dir: Path, device: torch.device) -> tuple[FractalDeltaMemory, dict]:
    meta_path = ckpt_dir / "config.json"
    weights_path = ckpt_dir / "model.safetensors"
    if not meta_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Expected config.json and model.safetensors in {ckpt_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    m_cfg = ModelConfig(**meta["model_config"])
    r_cfg = ResearchConfig(**meta["research_config"])
    model = FractalDeltaMemory(m_cfg, r_cfg)
    load_model(model, str(weights_path), strict=True)
    model.to(device=device)
    model.eval()
    return model, meta


def load_teacher(teacher_id: str, device: torch.device) -> nn.Module:
    from transformers import AutoModelForCausalLM

    total_gib = torch.cuda.get_device_properties(device).total_memory / (1024**3) if device.type == "cuda" else 0.0
    kwargs: dict = {"trust_remote_code": False, "low_cpu_mem_usage": True}
    if total_gib >= 70.0:
        kwargs["dtype"] = torch.bfloat16
        kwargs["device_map"] = {"": device}
        print(f"[Teacher] Loading {teacher_id} in BF16 on {total_gib:.1f} GiB GPU", flush=True)
    else:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["device_map"] = {"": device}
        print(f"[Teacher] Loading {teacher_id} in 4-bit NF4 (BF16 compute) on {total_gib:.1f} GiB GPU", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(teacher_id, **kwargs)
    teacher.eval()
    teacher.requires_grad_(False)
    return teacher


def build_prompt_pool(tokenizer, *, n_prompts: int, prompt_len: int, seed: int = 2026) -> list[list[int]]:
    """Materialize SFW edu/math/chat prompts before training so no HF stream stays open."""
    from datasets import load_dataset

    rng = random.Random(seed)
    texts: list[str] = []
    sources = [
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", n_prompts // 2),
        ("openai/gsm8k", "main", "train", "question", n_prompts // 4),
        ("HuggingFaceTB/smoltalk", "everyday-conversations", "train", "messages", n_prompts // 4),
    ]
    for ds_name, subset, split, col, target in sources:
        got = 0
        try:
            ds = load_dataset(ds_name, subset, split=split, streaming=True)
            for row in ds:
                val = row.get(col)
                if isinstance(val, list) and val:
                    val = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in val[:2])
                if isinstance(val, str) and len(val.strip()) >= 80:
                    texts.append(val.strip())
                    got += 1
                    if got >= target:
                        break
            del ds
        except Exception as exc:
            print(f"[Data] Skipping {ds_name} ({exc}); continuing with remaining sources", flush=True)

    if not texts:
        raise RuntimeError("No prompt texts could be loaded for Stage 3 OPD/MTP")

    rng.shuffle(texts)
    pool: list[list[int]] = []
    for txt in texts:
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) >= prompt_len:
            pool.append(ids[:prompt_len])
        elif len(ids) >= 64:
            pool.append(ids)
        if len(pool) >= n_prompts:
            break
    # Keep fixed length for clean batched OPD rollouts
    fixed = [p[:prompt_len] for p in pool if len(p) >= prompt_len]
    if not fixed:
        raise RuntimeError(f"Loaded {len(texts)} texts but none reached prompt_len={prompt_len}")
    print(f"[Data] Materialized {len(fixed)} SFW prompts (len={prompt_len})", flush=True)
    return fixed


def iter_prompt_batches(pool: list[list[int]], batch_size: int, seed: int = 2026):
    rng = random.Random(seed)
    idx = list(range(len(pool)))
    while True:
        rng.shuffle(idx)
        for i in range(0, len(idx) - batch_size + 1, batch_size):
            yield torch.tensor([pool[j] for j in idx[i : i + batch_size]], dtype=torch.long)


def train_tied_mtp_head(
    student: FractalDeltaMemory,
    pool: list[list[int]],
    *,
    device: torch.device,
    steps: int = 500,
    batch_size: int = 4,
    lr: float = 3e-4,
    log_every: int = 50,
) -> tuple[TiedMTPHead, dict]:
    """Train 1-layer weight-tied MTP head (predicts t+2 from h_t) with student frozen."""
    student.eval()
    student.requires_grad_(False)
    # Keep student in FP32 so autocast(bf16) handles all mixed-precision ops cleanly without Float/BF16 mismatches.
    student.to(device=device, dtype=torch.float32)

    mtp = TiedMTPHead(student.config.d_model, student.lm_head, norm_eps=student.config.norm_eps).to(
        device=device, dtype=torch.float32
    )
    opt = torch.optim.AdamW(mtp.parameters(), lr=lr, weight_decay=0.01)
    batches = iter_prompt_batches(pool, batch_size=batch_size, seed=777)
    losses: list[float] = []
    t0 = time.perf_counter()

    for step in range(steps):
        seq = next(batches).to(device=device)
        x = seq[:, :-2]
        y_t2 = seq[:, 2:]
        use_amp = device.type == "cuda"
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = student(x, return_logits=False)
            hidden = out.hidden_states.detach()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits_t2 = mtp(hidden)
        loss = F.cross_entropy(logits_t2.float().reshape(-1, logits_t2.size(-1)), y_t2.reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite MTP loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mtp.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))
        if (step + 1) % log_every == 0 or step == 0 or (step + 1) == steps:
            dt = max(1e-3, time.perf_counter() - t0)
            print(f"[MTP] step {step+1}/{steps} | ce_t2={losses[-1]:.4f} | {(step+1)/dt:.2f} step/s", flush=True)

    mtp.eval()
    return mtp, {
        "mtp_params": sum(p.numel() for p in mtp.parameters()),
        "steps": steps,
        "initial_ce_t2": round(losses[0], 4),
        "final_ce_t2": round(losses[-1], 4),
    }


def verify_mtp_speculative(
    student: FractalDeltaMemory,
    mtp: TiedMTPHead,
    prompt: torch.Tensor,
    *,
    gen_tokens: int = 64,
) -> dict:
    """Verify exact greedy parity and measure real acceptance rate + tok/s speedup."""
    vocab_limit = int(student.config.vocab_size)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        base_dec = FractalDecode(student)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits, st = base_dec.prefill(prompt, capacity=prompt.shape[1] + gen_tokens + 4)
        base_toks = []
        for _ in range(gen_tokens):
            nxt = logits[:, -1, :vocab_limit].argmax(dim=-1, keepdim=True)
            base_toks.append(int(nxt.item()))
            logits, st = base_dec.step(nxt, st)
        torch.cuda.synchronize()
        base_s = time.perf_counter() - t0

        spec_dec = SelfSpeculativeMTPDecode(student, [mtp], vocab_limit=vocab_limit, backend=None)
        spec_toks, spec_stats = spec_dec.generate_greedy(prompt, new_tokens=gen_tokens)

    exact_match = base_toks == spec_toks
    spec_s = float(spec_stats.get("decode_seconds", 0.0) or 1e-6)
    return {
        "exact_greedy_parity": exact_match,
        "base_tok_per_s": round(gen_tokens / max(1e-6, base_s), 2),
        "mtp_tok_per_s": round(gen_tokens / max(1e-6, spec_s), 2),
        "speedup": round(base_s / max(1e-6, spec_s), 3),
        "acceptance_rate": spec_stats.get("acceptance_rate"),
        "cycles": spec_stats.get("cycles"),
    }


def evaluate_ringue_suite(student: FractalDeltaMemory, tokenizer, device: torch.device) -> dict:
    """Exact same QA + GSM8K + RULER harness used in the 4B Ringue for 100% comparable before/after."""
    from datasets import load_dataset

    student.eval()
    dec = FractalDecode(student)

    def _score_logprob_seq(ids: list[int], start_idx: int) -> tuple[float, int, bool]:
        x = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = student(x).logits[0]
        shift_logits = logits[start_idx - 1 : -1].float()
        targets = x[0, start_idx:]
        tok_logp = F.log_softmax(shift_logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        match = bool((shift_logits.argmax(dim=-1) == targets).all().item())
        return float(tok_logp.sum().item()), int(targets.numel()), match

    def _gen_chunked(prompt_ids: list[int], max_new_tokens: int) -> list[int]:
        x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, st = dec.prefill_static(x, capacity=len(prompt_ids) + max_new_tokens + 8, chunk_size=1024)
            out_ids = []
            for _ in range(max_new_tokens):
                nxt = logits[:, -1].argmax(dim=-1, keepdim=True)
                tok = int(nxt.item())
                out_ids.append(tok)
                if tok == tokenizer.eos_token_id:
                    break
                logits, st = dec.step(nxt, st)
        return out_ids

    qa: dict = {}
    # LAMBADA (50)
    lambada = [r["text"] for r in load_dataset("EleutherAI/lambada_openai", "en", split="test[:50]")]
    nll_s, tok_s, hits = 0.0, 0, 0
    for txt in lambada:
        parts = txt.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        p_ids = tokenizer.encode(parts[0], add_special_tokens=False)
        f_ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(f_ids) <= len(p_ids) or len(f_ids) > 1024:
            continue
        lp, nt, ok = _score_logprob_seq(f_ids, len(p_ids))
        nll_s -= lp
        tok_s += nt
        hits += int(ok)
    qa["lambada_ppl"] = round(math.exp(min(20.0, nll_s / max(1, tok_s))), 3)
    qa["lambada_acc"] = round(hits / max(1, len(lambada)), 4)

    # Multiple-choice QA (80 each)
    mc_tasks = {
        "hellaswag": [
            {"ctx": r["ctx"], "endings": r["endings"], "label": int(r["label"])}
            for r in load_dataset("Rowan/hellaswag", split="validation[:80]")
        ],
        "arc_e": [
            {
                "ctx": f"Question: {r['question']}\nAnswer:",
                "endings": [" " + t for t in r["choices"]["text"]],
                "label": r["choices"]["label"].index(r["answerKey"]),
            }
            for r in load_dataset("allenai/ai2_arc", "ARC-Easy", split="test[:80]")
            if r["answerKey"] in r["choices"]["label"]
        ],
        "arc_c": [
            {
                "ctx": f"Question: {r['question']}\nAnswer:",
                "endings": [" " + t for t in r["choices"]["text"]],
                "label": r["choices"]["label"].index(r["answerKey"]),
            }
            for r in load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test[:80]")
            if r["answerKey"] in r["choices"]["label"]
        ],
        "piqa": [
            {
                "ctx": f"Goal: {r['goal']}\nSolution:",
                "endings": [" " + r["sol1"], " " + r["sol2"]],
                "label": int(r["label"]),
            }
            for r in load_dataset("baber/piqa", split="validation[:80]")
        ],
        "winogrande": [
            {
                "ctx": r["sentence"].split("_")[0],
                "endings": [r["option1"] + r["sentence"].split("_")[1], r["option2"] + r["sentence"].split("_")[1]],
                "label": int(r["answer"]) - 1,
            }
            for r in load_dataset("allenai/winogrande", "winogrande_xl", split="validation[:80]")
            if "_" in r["sentence"]
        ],
    }
    for tname, items in mc_tasks.items():
        correct = 0
        for ex in items:
            ctx_ids = tokenizer.encode(ex["ctx"], add_special_tokens=False)
            best_i, best_s = 0, -1e30
            for idx, end in enumerate(ex["endings"]):
                f_ids = tokenizer.encode(ex["ctx"] + end, add_special_tokens=False)
                if len(f_ids) <= len(ctx_ids):
                    f_ids = ctx_ids + tokenizer.encode(end, add_special_tokens=False)
                if len(f_ids) <= len(ctx_ids) or len(f_ids) > 1024:
                    continue
                lp, nt, _ = _score_logprob_seq(f_ids, len(ctx_ids))
                sc = lp / max(1, nt)
                if sc > best_s:
                    best_s = sc
                    best_i = idx
            correct += int(best_i == ex["label"])
        qa[tname] = round(correct / max(1, len(items)), 4)
    print(f"[Eval QA] {json.dumps(qa)}", flush=True)

    # GSM8K (20 ex, exact 0-shot prompt as Ringue 4B)
    gsm_items = [
        {"q": r["question"], "ans": r["answer"].split("####")[-1].strip().replace(",", "")}
        for r in load_dataset("openai/gsm8k", "main", split="test[:20]")
    ]
    g_hits = 0
    for ex in gsm_items:
        p = f"Solve step by step and end with the final numeric answer.\nQuestion: {ex['q']}\nAnswer:"
        gen = tokenizer.decode(_gen_chunked(tokenizer.encode(p, add_special_tokens=False), 160), skip_special_tokens=True)
        nums = re.findall(r"-?\d+(?:\.\d+)?", gen.replace(",", ""))
        g_hits += int((nums[-1] if nums else "") == ex["ans"])
    gsm = {"gsm8k_acc": round(g_hits / max(1, len(gsm_items)), 4), "gsm8k_n": len(gsm_items)}
    print(f"[Eval GSM8K] {json.dumps(gsm)}", flush=True)

    # RULER NIAH 4K/8K/16K (6 ex/len, chunked prefill_static)
    rng = random.Random(2026)
    filler_ids = tokenizer.encode("The quick brown fox jumps over the lazy dog near the quiet river bank. ", add_special_tokens=False)
    ruler: dict = {}
    for seq_len in (4096, 8192, 16384):
        r_hits = 0
        for i in range(6):
            key = f"{rng.randint(100000, 999999)}"
            n_ids = tokenizer.encode(f"\nThe secret passkey is {key}.\n", add_special_tokens=False)
            q_ids = tokenizer.encode("\nWhat is the secret passkey? The secret passkey is", add_special_tokens=False)
            budget = max(64, seq_len - len(n_ids) - len(q_ids) - 16)
            hay = (filler_ids * ((budget // max(1, len(filler_ids))) + 1))[:budget]
            pos = int(budget * ((i + 0.5) / 6))
            gen = tokenizer.decode(_gen_chunked(hay[:pos] + n_ids + hay[pos:] + q_ids, 12), skip_special_tokens=True)
            r_hits += int(key in gen)
        ruler[str(seq_len)] = {"examples": 6, "exact_match": round(r_hits / 6, 4)}
    print(f"[Eval RULER] {json.dumps(ruler)}", flush=True)

    return {"qa": qa, "gsm8k": gsm, "ruler": ruler}


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Stage 3 requires a CUDA GPU (A100 BF16 recommended).")
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True

    ckpt_in = Path(os.environ.get("LUMINA_STAGE2B_CKPT", "/vol/lumina_1_4b_v2_stage2b_ckpt"))
    ckpt_out = Path(os.environ.get("LUMINA_STAGE3_OUT", "/vol/lumina_1_4b_v2_stage3_final_ckpt"))
    teacher_id = os.environ.get("STAGE3_TEACHER_ID", "Qwen/Qwen3-14B")
    opd_steps = int(os.environ.get("STAGE3_OPD_STEPS", "600"))
    mtp_steps = int(os.environ.get("STAGE3_MTP_STEPS", "500"))

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    student, meta = load_lumina_checkpoint(ckpt_in, device=device)
    pool = build_prompt_pool(tokenizer, n_prompts=max(1024, opd_steps * 4), prompt_len=192)

    t_start = time.perf_counter()
    # Phase A: On-Policy Distillation against Qwen3-14B (with immediate checkpoint save)
    ckpt_out.mkdir(parents=True, exist_ok=True)
    opd_marker = ckpt_out / "opd_result.json"
    if opd_marker.exists() and (ckpt_out / "model.safetensors").exists():
        print(f"[OPD] Resuming from saved Phase A checkpoint in {ckpt_out}", flush=True)
        load_model(student, str(ckpt_out / "model.safetensors"), strict=True)
        opd_res = json.loads(opd_marker.read_text(encoding="utf-8"))
    else:
        teacher = load_teacher(teacher_id, device=device)
        opd_batches = iter_prompt_batches(pool, batch_size=4, seed=2026)
        opd_res = run_on_policy_distill(
            teacher,
            student,
            opd_batches,
            dev0=device,
            dev1=device,
            max_steps=opd_steps,
            rollout_tokens=32,
            sample_temperature=0.8,
            kl_temperature=1.0,
            kl_topk=128,
            lr=3e-5,
            precision="bf16",
            logit_chunk_tokens=128,
            freeze_deltanet_proj=True,
            lora_rank=32,
            lora_alpha=64.0,
            log_every=20,
        )
        del teacher
        gc.collect()
        torch.cuda.empty_cache()
        # Persist Phase A weights immediately so OPD progress is never lost
        save_model(student.to(dtype=torch.float16), str(ckpt_out / "model.safetensors"))
        opd_marker.write_text(json.dumps(opd_res, indent=2), encoding="utf-8")
        print(f"[OPD] Saved Phase A checkpoint to {ckpt_out}", flush=True)

    # Phase B: 1-Layer Weight-Tied MTP Head
    mtp_head, mtp_res = train_tied_mtp_head(student, pool, device=device, steps=mtp_steps, batch_size=4)

    # Phase C: Exact Parity & Speculative Decode Verification + Ringue-identical Eval
    sample_prompt = torch.tensor([pool[0][:64]], dtype=torch.long, device=device)
    mtp_verify = verify_mtp_speculative(student, mtp_head, sample_prompt, gen_tokens=64)
    print(f"[MTP Verify] {json.dumps(mtp_verify)}", flush=True)

    eval_res = evaluate_ringue_suite(student, tokenizer, device)

    # Save frozen Stage 3 checkpoint (safetensors preserves tied weights)
    ckpt_out.mkdir(parents=True, exist_ok=True)
    student_fp16 = student.to(dtype=torch.float16)
    save_model(student_fp16, str(ckpt_out / "model.safetensors"))
    save_model(mtp_head.to(dtype=torch.float16), str(ckpt_out / "mtp_head.safetensors"))
    meta_out = dict(meta)
    meta_out["stage"] = "stage3_opd_mtp_final"
    meta_out["teacher_id"] = teacher_id
    meta_out["mtp_tied_head"] = True
    (ckpt_out / "config.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "teacher_id": teacher_id,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "opd": opd_res,
        "mtp_train": mtp_res,
        "mtp_verify": mtp_verify,
        "ringue_eval": eval_res,
    }
    (ckpt_out / "stage3_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved Stage 3 checkpoint & report to {ckpt_out} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
