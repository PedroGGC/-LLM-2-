"""Unit tests for Runtime Lumina v1.1 + Dynamic NSVIF (4 safety locks + NVML accounting)."""

from __future__ import annotations

import json

from llm2.research.lumina_runtime import (
    LuminaRuntimeV1,
    NSVIFCompiler,
    build_amnesic_retry_prompt,
    extract_prompt_io_examples,
    run_dynamic_nsvif_validator,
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

    res_sem = comp.verify("Explain why the sky is blue in a warm friendly tone.", "Rayleigh scattering bends blue light.")
    assert res_sem.passed and res_sem.n_clauses == 0


def test_amnesic_waves_appends_strictly_at_end_for_merkle_kv_hit() -> None:
    base = "Solve this problem carefully."
    retry = build_amnesic_retry_prompt(base, 2, "SyntaxError line 3")
    assert retry.startswith(base)
    assert "SyntaxError line 3" in retry


def test_math_symbolic_sandbox_and_kolmogorov_verify_small() -> None:
    code_ok = """
# Formulação: soma de 1..10 = 10*11/2
def verify_small():
    return sum(range(1, 5)) == 10
def solve():
    return sum(range(1, 11))
"""
    ok, val, _ = run_math_symbolic_sandbox(code_ok)
    assert ok and val == "55"

    code_bad_inv = """
def verify_small():
    return False
def solve():
    return 42
"""
    ok2, _, err2 = run_math_symbolic_sandbox(code_bad_inv)
    assert not ok2 and "verify_small" in err2


def test_livecodebench_strict_fenced_io_extractor_rejects_prose() -> None:
    # Clean fenced Sample Input / Output -> extracted and tested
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

    # Unfenced or prose-contaminated Output MUST return [] (beta_FR ~ 0, zero false reject!)
    q_dirty = (
        "Input\n3 4\nOutput\n7\nExplanation: In the first example we can print 3 + 4 = 7.\n"
    )
    assert extract_prompt_io_examples(q_dirty) == []
    q_prose_fence = (
        "Sample Input\n```\n3 4\n```\nSample Output\n```\n7 Note: this explanation should disqualify the block.\n```\n"
    )
    assert extract_prompt_io_examples(q_prose_fence) == []

    ok_fb, msg_fb, ran_fb = verify_code_against_prompt_examples("print(123)\n", [])
    assert ok_fb and not ran_fb and "no_clean_prompt_examples" in msg_fb


def test_dynamic_nsvif_validator_and_safe_fallback() -> None:
    # Valid dynamic validator catches real violation
    v_ok = "def check(response):\n    return (response.count('!') == 2, 'need exactly 2 exclamation marks')\n"
    ok1, msg1, fb1 = run_dynamic_nsvif_validator(v_ok, "Hello!")
    assert (not ok1) and (not fb1) and "exclamation" in msg1
    ok2, _, fb2 = run_dynamic_nsvif_validator(v_ok, "Hello! World!")
    assert ok2 and (not fb2)

    # Broken/crashing/malformed validator MUST immediately fall back to safe PASS (zero false retry!)
    for bad_code in (
        "def check(r):\n    return 1 / 0\n",
        "def broken(:\n",
        "def check(r):\n    return (False, '')\n",
        "x = 123\n",
    ):
        ok_fb, _, is_fb = run_dynamic_nsvif_validator(bad_code, "anything")
        assert ok_fb and is_fb, f"Expected safe fallback for: {bad_code}"


def test_extractbench_conservative_null_collapse_guard() -> None:
    sparse_ok = json.dumps({"a": "value", "b": 123, "c": None, "d": None, "e": ""})
    assert validate_extractbench_output(sparse_ok, null_collapse_threshold=0.80)[0]
    collapse = json.dumps({"a": "x", "b": None, "c": None, "d": None, "e": None, "f": None})
    assert not validate_extractbench_output(collapse, null_collapse_threshold=0.80)[0]


def test_runtime_v1_1_four_locks_end_to_end() -> None:
    seen_calls: list[dict[str, object]] = []
    counters = {"math": 0, "if_dyn": 0}

    def mock_gen(prompt: str, *, system: str | None = None, **kwargs) -> str:
        seen_calls.append({"prompt": prompt, "system": system, **kwargs})
        if system and "Formulação" in system:
            assert kwargs.get("enable_thinking") is True, "MATH-500 MUST keep <think> ON!"
            counters["math"] += 1
            if counters["math"] == 1:
                return "<think>Trying...</think>\n```python\ndef solve():\n    return 1 / 0\n```"
            return "<think>6*7=42</think>\n```python\n# Formulação: 6*7\ndef solve():\n    return 42\n```\n\\boxed{42}"
        if system and "competitive programmer" in system:
            assert kwargs.get("enable_thinking") is True, "LiveCodeBench MUST keep <think> ON!"
            return "<think>Easy</think>\n```python\nprint(1)\n```"
        if system and "constraint compiler" in system:
            assert kwargs.get("enable_thinking") is False
            return "```python\ndef check(response):\n    return ('###' in response, 'missing ### separator')\n```"
        if system and "instruction-following" in system:
            assert kwargs.get("enable_thinking") is True, "IFBench MUST keep <think> ON!"
            counters["if_dyn"] += 1
            if counters["if_dyn"] == 1:
                return "<think>draft 1</think>Part A and Part B"
            return "<think>draft 2</think>Part A ### Part B"
        # ExtractBench: MUST have system=None and 1 attempt only!
        assert system is None, "ExtractBench v1.1 MUST NOT alter system prompt!"
        return '{"field": null}'

    rt = LuminaRuntimeV1(mock_gen)

    # Lock 1: MATH-500 <think> ON + Amnesic END-appended Merkle-KV hit
    out_m = rt.solve_math("Compute 6 * 7.")
    assert out_m.verified and out_m.amnesic_recovered and out_m.attempts == 2
    assert out_m.final_text == "\\boxed{42}"
    math_prompts = [str(c["prompt"]) for c in seen_calls if c["system"] and "Formulação" in str(c["system"])]
    assert "1 / 0" not in math_prompts[1] and math_prompts[1].startswith(math_prompts[0])

    # Lock 2: LiveCodeBench <think> ON + zero false reject on prose
    out_c = rt.solve_code("T", "Read n and print 1.")
    assert out_c.verified and out_c.attempts == 1

    # Lock 3: IFBench <think> ON + Dynamic NSVIF recovery in max 2 attempts
    out_if = rt.solve_ifbench("Split your two ideas using the exact token ###.")
    assert out_if.attempts == 2 and out_if.amnesic_recovered
    assert "###" in out_if.final_text

    # Lock 4: ExtractBench zero retries & exact Arm A prompt (even on null response!)
    out_e = rt.solve_extract('{"type":"object"}', images=[], response_format={"type": "json_object"})
    assert out_e.attempts == 1 and out_e.final_text == '{"field": null}'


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
