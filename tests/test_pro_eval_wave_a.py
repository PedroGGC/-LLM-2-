"""Deterministic CPU unit tests for Wave A professional benchmark parsers and scorers."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import lumina2_pro_eval_wave_a as wave_a


def test_strip_thinking_and_mcq_extraction() -> None:
    resp = "<think>Maybe A? Wait, no, let's check B and C. Actually C works.</think>\nTherefore the final answer is \\boxed{C}."
    assert wave_a.strip_thinking(resp) == "Therefore the final answer is \\boxed{C}."
    assert wave_a.extract_mcq_letter(resp, "ABCD") == "C"
    assert wave_a.extract_mcq_letter("<think>Option A is tempting</think>\nAnswer: **H**", "ABCDEFGHIJ") == "H"


def test_aime_int_extraction() -> None:
    assert wave_a.extract_aime_int("<think>20 + 22 = 42</think>\nThus \\boxed{042}.") == 42
    assert wave_a.extract_aime_int("Final answer: 719") == 719


def test_typed_decisions_grading_and_markdown() -> None:
    gold = {
        "action": {"label": "continue", "type": "choice"},
        "needs_review": {"label": "false", "type": "boolean"},
    }
    resp = '<think>Safe trace.</think>\n```json\n{"action": "continue", "needs_review": false}\n```'
    cor, tot, exact = wave_a.grade_typed_decisions(resp, gold)
    assert (cor, tot, exact) == (2, 2, True)

    md = wave_a.format_wave_a_markdown(
        {"GPQA-Diamond": {"k": 150, "n": 198, "acc_pct": 75.76, "ci_low": 69.3, "ci_high": 81.2, "protocol": "full"}}
    )
    assert "GPQA-Diamond" in md and "81.7" in md and "89.2" in md
