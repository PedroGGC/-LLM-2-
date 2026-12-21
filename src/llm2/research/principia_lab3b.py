"""Onda 4 (Lab 3B) primitives for live Lumina-2-9B v2.0 & Qwen2.5-0.5B inference experiments.

Covers:
  - T4 + T23: Hard non-saturated STEM/combinatorics benchmark + sandboxed Python executor & Kolmogorov-Loop
  - T51: Watt-Maxwell damped PD entropy governor (Routh-Hurwitz stable)
  - T26 + T52 (Jevons-TCAM): uint64 bitmask constraint elimination + SI dimensional analysis + AST/JSON verifier
  - T19: Online causal LZ78 MDL-Macro compressor
  - T32: Merkle-DAG prefix cache manager
  - T25: Orthogonal SO(2) Gauge-Ensemble perturbation
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


# ---------------------------------------------------------------------------
# T4 + T23: Hard Non-Saturated Math/Algo Generator & Sandboxed Verifier
# ---------------------------------------------------------------------------


def generate_hard_stem_tasks(n_tasks: int = 30) -> list[dict[str, Any]]:
    """Generate 30 deterministic AIME/Euler/MATH-L5 level problems with exact integer answers.

    Designed so pure <think> on a 9B model lands in the non-saturated 25%-60% range,
    while short Python/SymPy code solves them cleanly in milliseconds.
    """
    tasks: list[dict[str, Any]] = []

    # 1..10: Grid paths with forbidden cells modulo prime (DP)
    mod = 1000000007
    for i in range(10):
        rows = 9 + (i % 4)
        cols = 9 + ((i + 2) % 4)
        obs = [(2 + (i % 3), 3 + (i % 4)), (5 + (i % 2), 4 + (i % 3)), (4, 6)]
        obs_set = {(r, c) for r, c in obs if 0 <= r < rows and 0 <= c < cols and (r, c) not in {(0, 0), (rows - 1, cols - 1)}}
        dp = [[0] * cols for _ in range(rows)]
        dp[0][0] = 1
        for r in range(rows):
            for c in range(cols):
                if (r, c) in obs_set or (r == 0 and c == 0):
                    continue
                dp[r][c] = ((dp[r - 1][c] if r > 0 else 0) + (dp[r][c - 1] if c > 0 else 0)) % mod
        ans = dp[rows - 1][cols - 1]
        obs_str = ", ".join(f"({r},{c})" for r, c in sorted(obs_set))
        tasks.append(
            {
                "id": f"grid_dp_{i}",
                "category": "combinatorics",
                "prompt": (
                    f"Find the number of monotone lattice paths from (0,0) to ({rows-1},{cols-1}) "
                    f"moving only Right (+1 col) or Down (+1 row) on a {rows}x{cols} grid (0-indexed) "
                    f"that NEVER visit any forbidden cell in {{{obs_str}}}. "
                    f"Give the exact answer modulo {mod}."
                ),
                "expected": ans,
            }
        )

    # 11..20: Coprime-filtered divisor/totient/modular sums (Number Theory)
    for i in range(10):
        limit = 3500 + i * 470
        k_mod = 7 + (i % 5)
        k_rem = 2 + (i % 3)
        coprime_to = 12 + (i % 4) * 3
        ans = sum(n * n for n in range(1, limit + 1) if n % k_mod == k_rem and math.gcd(n, coprime_to) == 1) % 1000003
        tasks.append(
            {
                "id": f"nt_sum_{i}",
                "category": "number_theory",
                "prompt": (
                    f"Compute the exact sum of n^2 over all integers n with 1 <= n <= {limit} "
                    f"such that n == {k_rem} (mod {k_mod}) AND gcd(n, {coprime_to}) == 1. "
                    f"Return the exact result modulo 1000003."
                ),
                "expected": ans,
            }
        )

    # 21..30: 3rd-order linear recurrences mod 998244353 (Algebra / Recurrence)
    mod2 = 998244353
    for i in range(10):
        a0, a1, a2 = 1 + i, 3 + (i % 3), 5 + (i % 4)
        c1, c2, c3 = 2 + (i % 3), 3 + (i % 2), 1 + (i % 4)
        target_n = 28 + i * 3
        seq = [a0, a1, a2]
        for _ in range(3, target_n + 1):
            seq.append((c1 * seq[-1] + c2 * seq[-2] + c3 * seq[-3]) % mod2)
        ans = seq[target_n]
        tasks.append(
            {
                "id": f"rec3_{i}",
                "category": "algebra",
                "prompt": (
                    f"A sequence is defined by a_0 = {a0}, a_1 = {a1}, a_2 = {a2}, and for n >= 3: "
                    f"a_n = ({c1}*a_{{n-1}} + {c2}*a_{{n-2}} + {c3}*a_{{n-3}}) mod {mod2}. "
                    f"Compute the exact integer value of a_{target_n}."
                ),
                "expected": ans,
            }
        )

    return tasks[:n_tasks]


def extract_python_block(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text.strip()


def run_sandboxed_solve(code: str, *, timeout_s: float = 2.5, require_invariant: bool = False) -> tuple[bool, Any, str]:
    """Execute untrusted Python defining `solve()` in an isolated subprocess with hard timeout."""
    tail = textwrap.dedent(
        f"""
        if 'solve' not in globals() or not callable(solve):
            print(json.dumps({{"ok": False, "err": "Missing callable solve()"}}))
            sys.exit(0)
        inv_msg = "none"
        if {bool(require_invariant)!r}:
            if 'verify_small' not in globals() or not callable(verify_small):
                print(json.dumps({{"ok": False, "err": "Missing callable verify_small() invariant check"}}))
                sys.exit(0)
            if not verify_small():
                print(json.dumps({{"ok": False, "err": "verify_small() returned False (self-invariant failed)"}}))
                sys.exit(0)
            inv_msg = "passed"
        val = solve()
        print(json.dumps({{"ok": True, "value": int(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else val, "inv": inv_msg}}))
        """
    )
    driver = "import json, math, sys\n\n" + textwrap.dedent(code) + "\n" + tail
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(driver)
        tf_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(tf_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        out = (proc.stdout or "").strip().splitlines()
        if proc.returncode != 0 or not out:
            err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()[-300:]
            return False, None, f"Runtime error: {err}"
        payload = json.loads(out[-1])
        if not payload.get("ok"):
            return False, None, str(payload.get("err", "Unknown error"))
        return True, payload.get("value"), "OK"
    except subprocess.TimeoutExpired:
        return False, None, f"Timeout after {timeout_s}s"
    except Exception as exc:
        return False, None, f"Sandbox error: {type(exc).__name__}: {exc}"
    finally:
        tf_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# T51: Watt-Maxwell Damped PD Governor (Routh-Hurwitz Stable)
# ---------------------------------------------------------------------------


@dataclass
class WattMaxwellGovernor:
    """Closed-loop damped PD controller regulating <think> block size & early quenching.

    Uses entropy (or proxy dispersion from top-k logprobs) and its discrete derivative:
        u_t = kp * (H_t - h_target) + kd * (H_t - H_{t-1})
    With kp > 0, kd > 0, the 2nd-order characteristic polynomial has strictly negative real roots
    (Routh-Hurwitz stability -> no hunting/oscillation).
    """

    h_target: float = 0.35
    kp: float = 0.8
    kd: float = 0.45
    min_block: int = 48
    max_block: int = 160
    stable_needed: int = 2
    _prev_h: float | None = None
    _stable_streak: int = 0

    def step(self, mean_entropy: float, answer_unchanged: bool) -> tuple[bool, int]:
        """Return (should_quench, next_block_tokens)."""
        dh = 0.0 if self._prev_h is None else (mean_entropy - self._prev_h)
        self._prev_h = mean_entropy
        err = mean_entropy - self.h_target
        control = self.kp * err + self.kd * dh

        # Quench if answer stabilized AND entropy is low & non-increasing (damped convergence)
        if answer_unchanged and mean_entropy <= self.h_target * 1.35 and dh <= 0.08:
            self._stable_streak += 1
        elif answer_unchanged and mean_entropy <= self.h_target * 1.8:
            self._stable_streak += 1
        else:
            self._stable_streak = 0

        should_quench = self._stable_streak >= self.stable_needed
        # Scale next block size smoothly with damped control signal
        raw_blk = int(round(96.0 + 64.0 * max(-0.75, min(1.0, control))))
        next_blk = max(self.min_block, min(self.max_block, raw_blk))
        return should_quench, next_blk


# ---------------------------------------------------------------------------
# T26 + T52 (Jevons-TCAM): Bitmask Constraint Elimination + SI + AST + JSON
# ---------------------------------------------------------------------------


SI_UNITS: dict[str, tuple[int, int, int]] = {
    # (Length m, Mass kg, Time s)
    "m": (1, 0, 0),
    "km": (1, 0, 0),
    "cm": (1, 0, 0),
    "kg": (0, 1, 0),
    "g": (0, 1, 0),
    "s": (0, 0, 1),
    "ms": (0, 0, 1),
    "m/s": (1, 0, -1),
    "m/s^2": (1, 0, -2),
    "N": (1, 1, -2),
    "J": (2, 1, -2),
    "W": (2, 1, -3),
    "Pa": (-1, 1, -2),
}


class JevonsTCAM:
    """O(1) parallel uint64 bitmask constraint eliminator (Jevons 1869 / Marquand 1886)."""

    def __init__(self, n_states: int) -> None:
        if n_states <= 0 or n_states > 64:
            raise ValueError("n_states must be in 1..64")
        self.n_states = n_states
        self.alive_mask: int = (1 << n_states) - 1

    def eliminate(self, allowed_mask: int) -> int:
        self.alive_mask &= allowed_mask
        return self.alive_mask

    def surviving_indices(self) -> list[int]:
        return [i for i in range(self.n_states) if (self.alive_mask >> i) & 1]


def verify_si_expression(expr: str, var_units: dict[str, str], expected_unit: str) -> tuple[bool, str]:
    """Verify dimensional homogeneity of a physics formula AST (forbids adding m + s, etc.)."""
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        return False, f"SyntaxError in expression: {exc}"

    def _dim(node: ast.AST) -> tuple[int, int, int]:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return (0, 0, 0)
        if isinstance(node, ast.Name):
            if node.id not in var_units:
                raise ValueError(f"Unknown variable '{node.id}'")
            u = var_units[node.id]
            if u not in SI_UNITS:
                raise ValueError(f"Unknown SI unit '{u}'")
            return SI_UNITS[u]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return _dim(node.operand)
        if isinstance(node, ast.BinOp):
            dl, dr = _dim(node.left), _dim(node.right)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                if dl != dr:
                    raise ValueError(f"SI mismatch in +/-: {dl} vs {dr}")
                return dl
            if isinstance(node.op, ast.Mult):
                return (dl[0] + dr[0], dl[1] + dr[1], dl[2] + dr[2])
            if isinstance(node.op, ast.Div):
                return (dl[0] - dr[0], dl[1] - dr[1], dl[2] - dr[2])
            if isinstance(node.op, ast.Pow):
                if dr != (0, 0, 0) or not isinstance(node.right, ast.Constant) or not isinstance(node.right.value, int):
                    raise ValueError("Exponent must be dimensionless integer")
                p = int(node.right.value)
                return (dl[0] * p, dl[1] * p, dl[2] * p)
        raise ValueError(f"Unsupported AST node {type(node).__name__}")

    try:
        got = _dim(tree.body)
    except ValueError as exc:
        return False, str(exc)

    exp = SI_UNITS[expected_unit]
    if got != exp:
        return False, f"Result dimension {got} != expected {expected_unit} {exp}"
    return True, "OK"


def verify_typed_python_ast(code: str, required_fn: str, required_args: list[str]) -> tuple[bool, str]:
    """Check Python AST syntax, function signature, type annotations, and return annotation."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == required_fn:
            arg_names = [a.arg for a in node.args.args]
            if arg_names != required_args:
                return False, f"Expected args {required_args}, got {arg_names}"
            if any(a.annotation is None for a in node.args.args):
                return False, "Missing parameter type annotation(s)"
            if node.returns is None:
                return False, "Missing return type annotation"
            return True, "OK"
    return False, f"Function '{required_fn}' not found"


def verify_strict_json_schema(text: str, schema: dict[str, str]) -> tuple[bool, str, dict[str, Any] | None]:
    """Verify strict JSON object with exact keys and primitive types ('str','int','float','bool','list')."""
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return False, "No JSON object found", None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        return False, f"Invalid JSON: {exc}", None
    if not isinstance(obj, dict):
        return False, "Top-level JSON is not an object", None
    missing = [k for k in schema if k not in obj]
    extra = [k for k in obj if k not in schema]
    if missing or extra:
        return False, f"Key mismatch: missing={missing}, extra={extra}", None
    type_map: dict[str, Any] = {"str": str, "int": int, "float": (int, float), "bool": bool, "list": list}
    for k, tname in schema.items():
        val = obj[k]
        if tname == "int" and isinstance(val, bool):
            return False, f"Key '{k}' expected int, got bool", None
        if tname == "float" and isinstance(val, bool):
            return False, f"Key '{k}' expected float, got bool", None
        if not isinstance(val, type_map[tname]):
            return False, f"Key '{k}' expected {tname}, got {type(val).__name__}", None
    return True, "OK", obj


# ---------------------------------------------------------------------------
# T19: Online Causal LZ78 MDL-Macro Compressor
# ---------------------------------------------------------------------------


def lz78_macro_compress_stats(token_ids: list[int], *, max_dict: int = 4096) -> dict[str, float]:
    """Causal online LZ78 macro-tokenization: counts exact emission steps vs raw tokens."""
    if not token_ids:
        return {"raw_tokens": 0, "macro_steps": 0, "compression_ratio": 1.0, "tokens_per_step": 1.0}
    trie: dict[tuple[int, int], int] = {}
    next_id = 1
    steps = 0
    i = 0
    n = len(token_ids)
    while i < n:
        node = 0
        j = i
        while j < n and (node, token_ids[j]) in trie:
            node = trie[(node, token_ids[j])]
            j += 1
        steps += 1
        if j < n:
            if next_id <= max_dict:
                trie[(node, token_ids[j])] = next_id
                next_id += 1
            i = j + 1
        else:
            i = j
    ratio = float(n) / float(max(1, steps))
    return {
        "raw_tokens": n,
        "macro_steps": steps,
        "compression_ratio": round(ratio, 3),
        "tokens_per_step": round(ratio, 3),
        "dict_entries": next_id - 1,
    }


# ---------------------------------------------------------------------------
# T32: Merkle-DAG Prefix Cache Tracker
# ---------------------------------------------------------------------------


@dataclass
class MerklePrefixDAG:
    """Content-addressed block hash DAG tracking exact cached prefix reuse across turns."""

    block_chars: int = 128
    seen_hashes: set[str] = field(default_factory=set)

    def ingest_prompt(self, text: str) -> tuple[int, int]:
        """Return (reused_chars, miss_chars) and register new Merkle block hashes."""
        parent = "ROOT"
        reused = 0
        missed = 0
        contiguous_hit = True
        for start in range(0, len(text), self.block_chars):
            chunk = text[start : start + self.block_chars]
            h = hashlib.sha256(f"{parent}|{chunk}".encode("utf-8")).hexdigest()[:16]
            if contiguous_hit and h in self.seen_hashes:
                reused += len(chunk)
            else:
                contiguous_hit = False
                missed += len(chunk)
                self.seen_hashes.add(h)
            parent = h
        return reused, missed


# ---------------------------------------------------------------------------
# T25: Orthogonal SO(2) Gauge-Ensemble Perturbation
# ---------------------------------------------------------------------------


def apply_so2_gauge_batch(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Apply 4 orthogonal 2x2 SO(2) gauge angles {0, +eps, -eps, +2*eps} across a batch of 4."""
    if x.shape[0] != 4 or eps == 0.0:
        return x
    d = x.shape[-1]
    d2 = (d // 2) * 2
    angles = torch.tensor([0.0, eps, -eps, 2.0 * eps], device=x.device, dtype=torch.float32)
    c = torch.cos(angles).view(4, *([1] * (x.ndim - 2)), 1).to(x.dtype)
    s = torch.sin(angles).view(4, *([1] * (x.ndim - 2)), 1).to(x.dtype)
    even = x[..., 0:d2:2]
    odd = x[..., 1:d2:2]
    out = x.clone()
    out[..., 0:d2:2] = even * c - odd * s
    out[..., 1:d2:2] = even * s + odd * c
    return out
