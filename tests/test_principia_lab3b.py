"""CPU unit tests for Onda 4 (Lab 3B) primitives."""

from __future__ import annotations

import torch

from llm2.research.principia_lab3b import (
    JevonsTCAM,
    MerklePrefixDAG,
    WattMaxwellGovernor,
    apply_so2_gauge_batch,
    generate_hard_stem_tasks,
    lz78_macro_compress_stats,
    run_sandboxed_solve,
    verify_si_expression,
    verify_strict_json_schema,
    verify_typed_python_ast,
)


def test_hard_stem_generator_and_sandbox() -> None:
    tasks = generate_hard_stem_tasks(30)
    assert len(tasks) == 30
    assert all(isinstance(t["expected"], int) for t in tasks)
    ok, val, msg = run_sandboxed_solve("def solve():\n    return 42\n")
    assert ok and val == 42 and msg == "OK"
    ok2, _, msg2 = run_sandboxed_solve(
        "def verify_small(): return False\ndef solve(): return 1\n",
        require_invariant=True,
    )
    assert not ok2 and "verify_small" in msg2


def test_watt_maxwell_governor_quenches_on_damped_convergence() -> None:
    gov = WattMaxwellGovernor(h_target=0.35, stable_needed=2)
    q1, blk1 = gov.step(0.90, False)
    assert not q1 and blk1 >= 96
    q2, _ = gov.step(0.30, True)
    assert not q2
    q3, blk3 = gov.step(0.25, True)
    assert q3 and 48 <= blk3 <= 160


def test_neuro_cdcl_jevons_si_ast_json() -> None:
    tcam = JevonsTCAM(8)
    tcam.eliminate(0b10101100)
    tcam.eliminate(0b00111010)
    assert tcam.surviving_indices() == [3, 5]

    ok_si, _ = verify_si_expression("0.5 * m * v**2", {"m": "kg", "v": "m/s"}, "J")
    assert ok_si
    bad_si, msg = verify_si_expression("x + t", {"x": "m", "t": "s"}, "m")
    assert not bad_si and "SI mismatch" in msg

    ok_ast, _ = verify_typed_python_ast("def area(w: float, h: float) -> float:\n    return w * h\n", "area", ["w", "h"])
    assert ok_ast
    bad_ast, _ = verify_typed_python_ast("def area(w, h):\n    return w * h\n", "area", ["w", "h"])
    assert not bad_ast

    ok_js, _, obj = verify_strict_json_schema('Result: {"name": "Lumina", "score": 95, "ok": true}', {"name": "str", "score": "int", "ok": "bool"})
    assert ok_js and obj is not None and obj["score"] == 95


def test_lz78_merkle_and_so2_gauge() -> None:
    # Repetitive code-like token stream compresses > 1.8x
    toks = [10, 20, 30, 40, 50, 60] * 30
    st = lz78_macro_compress_stats(toks)
    assert st["compression_ratio"] > 1.8

    dag = MerklePrefixDAG(block_chars=32)
    r1, m1 = dag.ingest_prompt("A" * 64 + "B" * 32)
    assert r1 == 0 and m1 == 96
    r2, m2 = dag.ingest_prompt("A" * 64 + "C" * 32)
    assert r2 == 64 and m2 == 32

    x = torch.randn(4, 5, 16)
    y = apply_so2_gauge_batch(x, eps=0.05)
    # Orthogonal SO(2) strictly preserves L2 norm per vector
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)
    assert torch.allclose(x[0], y[0], atol=1e-6)
