"""Deterministic CPU unit tests for Onda 3b (dataset fixes, sparse top-K KL, Darwin-RSI, and MTP HF index)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "archive"))

import lumina2_wave3b_nb1_teacher_cache as nb1
import lumina2_wave3b_nb2_student_rsi_mtp as nb2
from llm2.architectures.qwen35_adapter import write_hf_mtp_sharded_index


def test_fixed_dataset_extractors_never_return_zero() -> None:
    assert nb1.extract_swe_chat_prompt({"role": "assistant", "content": "ignored text here"}) is None
    assert nb1.extract_swe_chat_prompt({"role": "user", "content": "Fix the race condition in worker.py"}) is not None

    si = nb1.extract_sensenova_si_sample(
        {"image": "fake_img", "conversations": [{"from": "human", "value": "<image>\nCount apples"}, {"from": "gpt", "value": "3"}]}
    )
    assert si == ("fake_img", "Count apples", "3")

    px = nb1.extract_pixmo_docs_sample({"image": "fake_tbl", "questions": {"question": ["Total?"], "answer": ["42"]}})
    assert px == ("fake_tbl", "Total?", "42")


def test_sparse_topk_kl_fp32_finite_and_differentiable() -> None:
    logits = torch.randn(8, 64, dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad():
        lp = torch.log_softmax(torch.randn(8, 64), dim=-1)
        top_v, top_i = torch.topk(lp, k=16, dim=-1)
    loss = nb2.sparse_topk_kl_loss(logits, top_i.to(torch.int32), top_v.to(torch.float16))
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss) and loss.item() >= 0.0
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_darwin_rsi_math_python_and_shortest_filter() -> None:
    cands = [
        "<think>long wrong</think> \\boxed{99}",
        "<think>very very very long correct derivation blah blah blah</think> \\boxed{42}",
        "Short clean derivation: 6 * 7 = \\boxed{42}.",
    ]
    best = nb2.select_shortest_verified(cands, lambda c: nb2.verify_math_answer(c, "#### 42"))
    assert best == "Short clean derivation: 6 * 7 = \\boxed{42}."

    assert nb2.verify_python_solution("```python\ndef add(a, b):\n    return a + b\n```", "assert add(2, 3) == 5")
    assert not nb2.verify_python_solution("```python\ndef add(a, b):\n    return a - b\n```", "assert add(2, 3) == 5")


def test_write_hf_mtp_sharded_index_unites_shards_zero_copy(tmp_path: Path) -> None:
    save_file({"model.embed_tokens.weight": torch.zeros(4, 4)}, str(tmp_path / "model.safetensors"))
    save_file({"mtp.fc.weight": torch.ones(4, 8), "mtp.norm.weight": torch.ones(4)}, str(tmp_path / "mtp_head.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "text_config": {}}), encoding="utf-8")

    stats = write_hf_mtp_sharded_index(tmp_path)
    assert stats["total_keys"] == 3 and stats["mtp_keys"] == 2

    idx = json.loads((tmp_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert idx["weight_map"]["model.embed_tokens.weight"] == "model.safetensors"
    assert idx["weight_map"]["mtp.fc.weight"] == "mtp_head.safetensors"

    cfg = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert cfg["text_config"]["num_nextn_predict_layers"] == 1


def test_run_phase_opd_loops_epochs_until_max_steps(tmp_path: Path) -> None:
    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(16, 16)
            self.device = torch.device("cpu")

        def forward(self, input_ids):  # noqa: ANN001
            return type("O", (), {"logits": self.emb(input_ids)})()

    torch.manual_seed(0)
    recs = [
        {"input_ids": torch.randint(0, 16, (12,)), "prompt_len": 4,
         "top_indices": torch.randint(0, 16, (8, 4)), "top_logprobs": torch.randn(8, 4)}
        for _ in range(6)
    ]
    torch.save(recs, tmp_path / "opd_shard_0000.pt")
    # 6 records / grad_accum 2 = 3 steps per epoch; 10 steps needs 4 epochs.
    out = nb2.run_phase_opd(Tiny(), tmp_path, grad_accum=2, max_steps=10)
    assert out["steps"] == 10
    assert out["loss_end"] is not None
