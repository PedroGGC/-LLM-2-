"""Deterministic CPU unit tests for Wave B, C, D graders and MTP CLI timing parser."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import lumina2_gguf_harness as harness
import lumina2_pro_eval_wave_b as wb
import lumina2_pro_eval_wave_c as wc
import lumina2_pro_eval_wave_d as wd


def test_parse_llama_cli_timings_and_mtp_accept() -> None:
    log = (
        "llama_perf_context_print: prompt eval time = 420.10 ms / 512 tokens ( 0.82 ms per token, 1218.76 tokens per second)\n"
        "llama_perf_context_print:        eval time = 5120.00 ms / 256 tokens ( 20.00 ms per token, 50.00 tokens per second)\n"
        "drafted = 300, accepted = 219, accept = 73.00%\n"
    )
    out = harness.parse_llama_cli_timings(log)
    assert out["pp_tok_s"] == 1218.76
    assert out["tg_tok_s"] == 50.0
    assert out["mtp_accept_pct"] == 73.0


def test_wave_b_math_gsm8k_lcb_and_graphwalks() -> None:
    assert wb.grade_math(r"Step 1... \boxed{\left( 3, \frac{\pi}{2} \right)}", r"\left( 3, \frac{\pi}{2} \right)")
    assert wb.grade_gsm8k(r"So total is \boxed{72}.", "Natalia sold 48 + 24 = 72\n#### 72")
    cases = json.dumps([{"input": "3 4\n", "output": "7", "testtype": "stdin"}])
    assert wb.run_lcb_python_tests("a, b = map(int, input().split())\nprint(a + b)\n", cases)
    assert not wb.run_lcb_python_tests("print(999)\n", cases)
    assert abs(wb.grade_graphwalks_f1("Final Answer: [n1, n2]", ["n1", "n2", "n3"]) - 0.8) < 1e-6


def test_wave_c_options_and_short_mcq_grader() -> None:
    opts = wc.parse_options_list("['cat', 'dog', 'bird', 'fish']")
    assert opts == ["cat", "dog", "bird", "fish"]
    assert wc.grade_short_or_mcq(r"It is a dog. \boxed{B}", "dog", opts)
    assert wc.grade_short_or_mcq(r"The answer is \boxed{1.2}", "1.2", None)


def test_wave_d_ocr_yesno_olmocr_and_extractbench() -> None:
    assert wd.grade_ocrbench("The sign reads: HELLO WORLD!", ["hello world"])
    assert wd.grade_yes_no("<think>let me check</think> No.", False)
    assert wd.grade_olmocr_row(r"We have $\mathcal{V}(\psi_m) \rightarrow +\infty$.", {"type": "math", "math": r"\mathcal{V}(\psi_m)\rightarrow+\infty"})
    assert wd.grade_olmocr_row("Clean page body", {"type": "absent", "text": "Page 42 Header"})
    hits, total = wd.grade_extractbench_json('```json\n{"a": true, "b": {"x": 10}}\n```', '{"a": true, "b": {"x": 10, "y": "ok"}}')
    assert (hits, total) == (2, 3)


def test_dual_server_round_robin(monkeypatch) -> None:
    import lumina2_pro_eval_wave_a as wa

    monkeypatch.setattr(
        wa,
        "SERVER_URLS",
        ["http://127.0.0.1:8080/v1/chat/completions", "http://127.0.0.1:8081/v1/chat/completions"],
    )
    monkeypatch.setattr(wa, "_RR_IDX", 0)
    seq = [wa._next_server_url() for _ in range(4)]
    assert seq == [
        "http://127.0.0.1:8080/v1/chat/completions",
        "http://127.0.0.1:8081/v1/chat/completions",
        "http://127.0.0.1:8080/v1/chat/completions",
        "http://127.0.0.1:8081/v1/chat/completions",
    ]
