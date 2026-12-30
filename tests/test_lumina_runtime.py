"""Unit tests for Runtime Lumina v1 + NSVIF CSP Compiler (all 4 domains, zero oracle leakage)."""

from __future__ import annotations

import json

from llm2.research.lumina_runtime import (
    LuminaRuntimeV1,
    NSVIFCompiler,
    build_amnesic_retry_prompt,
    extract_prompt_io_examples,
    run_math_symbolic_sandbox,
    validate_extractbench_output,
    verify_code_against_prompt_examples,
)


def test_nsvif_compiler_high_precision_csp_and_bitmask() -> None:
    comp = NSVIFCompiler()
    prompt = (
        'Write a short note of at least 10 words and at most 25 words. '
        'Do not use any commas. Include the word "quantum" at least 2 times. '
        'Do not use the word "magic". Include a title wrapped in <<title>>. '
        'End your response with the exact phrase: Physics wins.'
    )
    bad = "<<Bad>> This, uses magic and quantum once."
    res_bad = comp.verify(prompt, bad)
    assert not res_bad.passed
    assert res_bad.n_clauses >= 5
    assert res_bad.n_passed < res_bad.n_clauses
    assert len(res_bad.failed_clauses) >= 3

    good = "<<Quantum Note>> Real quantum physics uses clear quantum equations for every lab test today. Physics wins."
    res_good = comp.verify(prompt, good)
    assert res_good.passed, f"Expected pass, failed: {res_good.failed_clauses}"
    assert res_good.n_passed == res_good.n_clauses
    assert res_good.bitmask == (1 << res_good.n_clauses) - 1

    # Purely semantic prompt with zero verifiable constraints must NOT trigger false retry
    res_sem = comp.verify("Explain why the sky is blue in a warm friendly tone.", "Rayleigh scattering bends blue light.")
    assert res_sem.passed and res_sem.n_clauses == 0


def test_amnesic_waves_appends_strictly_at_end_for_merkle_kv_hit() -> None:
    base = "Solve this problem carefully."
    retry = build_amnesic_retry_prompt(base, 2, "SyntaxError line 3")
    assert retry.startswith(base), "Retry feedback MUST be appended AFTER base_prompt to preserve Merkle-KV prefix!"
    assert "SyntaxError line 3" in retry


def test_math_symbolic_sandbox_and_kolmogorov_verify_small() -> None:
    # Good code with # Formulação: + verify_small()
    code_ok = """
# Formulação: soma de 1..10 = 10*11/2
def verify_small():
    return sum(range(1, 5)) == 10
def solve():
    return sum(range(1, 11))
"""
    ok, val, _ = run_math_symbolic_sandbox(code_ok)
    assert ok and val == "55"

    # Kolmogorov invariant catches subtle logic bug even when syntax is valid!
    code_bad_inv = """
def verify_small():
    return False
def solve():
    return 42
"""
    ok2, _, err2 = run_math_symbolic_sandbox(code_bad_inv)
    assert not ok2 and "verify_small" in err2


def test_livecodebench_prompt_io_extractor_and_zero_example_fallback() -> None:
    q_with_io = (
        "Read two integers and print their sum.\n\n"
        "Sample Input 1\n```\n3 4\n```\n"
        "Sample Output 1\n```\n7\n```\n"
    )
    exs = extract_prompt_io_examples(q_with_io)
    assert len(exs) == 1 and exs[0] == ("3 4", "7")

    good_code = "a, b = map(int, input().split())\nprint(a + b)\n"
    bad_code = "a, b = map(int, input().split())\nprint(a - b)\n"
    ok_g, _, ran_g = verify_code_against_prompt_examples(good_code, exs)
    ok_b, msg_b, ran_b = verify_code_against_prompt_examples(bad_code, exs)
    assert ok_g and ran_g
    assert not ok_b and ran_b and "mismatch" in msg_b

    # 0 examples in prompt -> graceful AST pass with ZERO false retry!
    q_no_io = "Implement a fast graph algorithm reading from stdin."
    assert extract_prompt_io_examples(q_no_io) == []
    ok_fb, msg_fb, ran_fb = verify_code_against_prompt_examples("print(123)\n", [])
    assert ok_fb and not ran_fb and "no_prompt_examples" in msg_fb


def test_extractbench_conservative_null_collapse_guard() -> None:
    # Legitimately sparse doc (60% null <= 80%) MUST pass without forcing hallucination
    sparse_ok = json.dumps({"a": "value", "b": 123, "c": None, "d": None, "e": ""})
    ok1, _ = validate_extractbench_output(sparse_ok, null_collapse_threshold=0.80)
    assert ok1

    # Extreme null collapse (5/6 = 83% > 80%) triggers retry
    collapse = json.dumps({"a": "x", "b": None, "c": None, "d": None, "e": None, "f": None})
    ok2, msg2 = validate_extractbench_output(collapse, null_collapse_threshold=0.80)
    assert not ok2 and "null collapse" in msg2

    # Invalid JSON triggers retry
    ok3, _ = validate_extractbench_output("{broken json")
    assert not ok3


def test_runtime_end_to_end_amnesic_recovery_and_merkle_hits() -> None:
    seen_prompts: list[str] = []
    calls = {"math": 0, "if": 0}

    def mock_gen(prompt: str, *, system: str = "", **kwargs) -> str:
        seen_prompts.append(prompt)
        if "Formulação" in system:
            calls["math"] += 1
            if calls["math"] == 1:
                return "```python\ndef solve():\n    return 1 / 0\n```"
            return "```python\n# Formulação: 6 * 7 = 42\ndef solve():\n    return 42\n```"
        if "instruction-following" in system:
            calls["if"] += 1
            if calls["if"] == 1:
                return "hello, with comma"
            return "HELLO WORLD WITHOUT COMMAS"
        return '{"field": "ok"}'

    rt = LuminaRuntimeV1(mock_gen)
    out_m = rt.solve_math("Compute 6 * 7.")
    assert out_m.verified and out_m.amnesic_recovered and out_m.attempts == 2
    assert out_m.final_text == "\\boxed{42}"
    # Verify Amnesic Wave wiped previous draft ("1 / 0" NOT in attempt 2 prompt) & preserved prefix!
    assert "1 / 0" not in seen_prompts[1]
    assert seen_prompts[1].startswith(seen_prompts[0])
    assert out_m.merkle_hits > 0

    out_if = rt.solve_ifbench("Respond in all capital letters and do not use any commas.")
    assert out_if.verified and out_if.amnesic_recovered and out_if.attempts == 2
    assert out_if.final_text == "HELLO WORLD WITHOUT COMMAS"


def test_nvml_dict_accounting_in_audit_runner(monkeypatch) -> None:
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import kaggle_lumina_runtime_v1_audit as audit

    class _FakeNVML:
        def __init__(self, interval_s: float = 0.15) -> None:
            pass

        def start(self) -> None:
            pass

        def stop(self) -> dict[str, object]:
            return {"avg_watts": 100.0, "peak_vram_gib": 10.5, "per_gpu_peak_vram_gib": [5.2, 5.3]}

    monkeypatch.setattr(audit.gh, "MultiGPUNVMLSampler", _FakeNVML)
    res = audit._run_block_with_nvml(
        "test:nvml",
        lambda: {"k": 2, "n": 4, "solved_units": 2, "score": 50.0},
        smoke=False,
    )
    assert res["avg_watts"] == 100.0
    assert res["peak_vram_gib"] == 10.5
    assert isinstance(res["total_joules"], float) and res["total_joules"] >= 0.0
    assert res["j_per_solved"] == round(res["total_joules"] / 2, 2)

