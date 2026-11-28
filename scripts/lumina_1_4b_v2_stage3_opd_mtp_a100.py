"""Lumina-1-4B v2 Stage 3 (Colab A100 BF16): On-Policy Distillation (Qwen3-14B) + 1-Layer Tied MTP.

Usage on Colab A100 (40GB or 80GB):
    export HF_TOKEN="hf_..."
    export LUMINA_STAGE2B_CKPT="/content/drive/MyDrive/lumina_1_4b_v2_stage2b_ckpt"
    export LUMINA_STAGE3_OUT="/content/drive/MyDrive/lumina_1_4b_v2_stage3_final_ckpt"
    python scripts/lumina_1_4b_v2_stage3_opd_mtp_a100.py

Optional env overrides:
    STAGE3_TEACHER_ID=Qwen/Qwen3-14B   (auto 4-bit on 40GB A100, BF16 on 80GB A100)
    STAGE3_OPD_STEPS=600               (rollout_tokens=32, batch=4, LoRA r=32)
    STAGE3_MTP_STEPS=500               (1-layer tied MTP head, student frozen)
    STAGE3_EVAL_EXAMPLES=100
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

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
        h = hidden + self.w2(F.silu(self.w1(self.norm(hidden))))
        return self._lm_head_ref[0](h)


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
        kwargs["torch_dtype"] = torch.bfloat16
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
    """Materialize SFW instruction/edu/math prompts before training so no HF stream stays open."""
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
        if len(pool) >= n_prompts:
            break
    if not pool:
        raise RuntimeError(f"Loaded {len(texts)} texts but none reached prompt_len={prompt_len}")
    print(f"[Data] Materialized {len(pool)} SFW prompts (len={prompt_len})", flush=True)
    return pool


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
    student.to(device=device, dtype=torch.bfloat16)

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
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = student(x, return_hidden=True)
            hidden = out.hidden_states.detach()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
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

    mtp.eval().to(dtype=torch.bfloat16)
    return mtp, {
        "mtp_params": sum(p.numel() for p in mtp.parameters()),
        "steps": steps,
        "initial_ce_t2": losses[0],
        "final_ce_t2": losses[-1],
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
        base_toks = base_dec.generate(prompt, max_new_tokens=gen_tokens)
        torch.cuda.synchronize()
        base_s = time.perf_counter() - t0

        spec_dec = SelfSpeculativeMTPDecode(student, [mtp], vocab_limit=vocab_limit, backend="eager")
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        spec_out = spec_dec.generate(prompt, max_new_tokens=gen_tokens)
        torch.cuda.synchronize()
        spec_s = time.perf_counter() - t1

    spec_toks = spec_out[0] if isinstance(spec_out, tuple) else spec_out
    exact_match = bool(torch.equal(base_toks, spec_toks))
    return {
        "exact_greedy_parity": exact_match,
        "base_tok_per_s": round(gen_tokens / max(1e-6, base_s), 2),
        "mtp_tok_per_s": round(gen_tokens / max(1e-6, spec_s), 2),
        "speedup": round(base_s / max(1e-6, spec_s), 3),
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Stage 3 requires a CUDA GPU (Colab A100 BF16 recommended).")
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True

    ckpt_in = Path(os.environ.get("LUMINA_STAGE2B_CKPT", "/content/lumina_1_4b_v2_stage2b_ckpt"))
    ckpt_out = Path(os.environ.get("LUMINA_STAGE3_OUT", "/content/lumina_1_4b_v2_stage3_final_ckpt"))
    teacher_id = os.environ.get("STAGE3_TEACHER_ID", "Qwen/Qwen3-14B")
    opd_steps = int(os.environ.get("STAGE3_OPD_STEPS", "600"))
    mtp_steps = int(os.environ.get("STAGE3_MTP_STEPS", "500"))

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    student, meta = load_lumina_checkpoint(ckpt_in, device=device)
    pool = build_prompt_pool(tokenizer, n_prompts=max(1024, opd_steps * 4), prompt_len=192)

    # Phase A: On-Policy Distillation against Qwen3-14B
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

    # Phase B: 1-Layer Weight-Tied MTP Head
    mtp_head, mtp_res = train_tied_mtp_head(student, pool, device=device, steps=mtp_steps, batch_size=4)

    # Phase C: Exact Parity & Speculative Decode Verification
    sample_prompt = torch.tensor([pool[0][:64]], dtype=torch.long, device=device)
    mtp_verify = verify_mtp_speculative(student, mtp_head, sample_prompt, gen_tokens=64)
    print(f"[MTP Verify] {json.dumps(mtp_verify)}", flush=True)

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

    report = {"opd": opd_res, "mtp_train": mtp_res, "mtp_verify": mtp_verify}
    (ckpt_out / "stage3_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved Stage 3 checkpoint & report to {ckpt_out}", flush=True)


if __name__ == "__main__":
    main()
