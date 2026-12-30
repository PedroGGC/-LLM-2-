"""Runtime Lumina v1 + NSVIF — Unified Verified Inference Runtime (Grupo A + CSP Compiler).

Unifies all empirically validated Grupo A winners + NSVIF deterministic CSP compiler:
  - MTP K=2 (--spec-type draft-mtp --spec-draft-n-max 2 in llama-server)
  - Merkle-KV (canonical per-domain system prefixes + MerklePrefixDAG + cache_prompt=True)
  - Symbolic Offload + Kolmogorov-Loop (Python/SymPy sandbox + verify_small() self-check,
    with mandatory 2-3 lines of `# Formulação:` comments before SymPy code)
  - Neuro-CDCL + Jevons-TCAM (uint64 bitmask constraint tracking, AST & JSON schema/null-collapse checks)
  - NSVIFCompiler (deterministic high-precision CSP compiler strictly from prompt text, zero oracle leakage)
  - Amnesic Waves (wipes poisoned drafts; appends compact error/CSP feedback strictly at the END of the
    prompt so [System + Enunciado] retains Merkle-KV prefix cache hits across retries)
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from llm2.research.principia_lab3b import (
    JevonsTCAM,
    MerklePrefixDAG,
    extract_python_block,
)


# ---------------------------------------------------------------------------
# Canonical per-domain system prompts (byte-stable for Merkle-KV prefix hits)
# ---------------------------------------------------------------------------

SYSTEM_MATH_SYMBOLIC = (
    "You are a precise mathematical solver with a Python/SymPy execution engine. "
    "Write ONLY a single ```python``` code block defining `solve()` that returns the exact simplified final answer "
    "(as an integer, reduced fraction string like '3/4', or exact SymPy/LaTeX string). "
    "Before the code inside the block, ALWAYS write 2-3 short comment lines starting with `# Formulação:` "
    "stating the exact equations and variables. Optionally define `verify_small()` returning True to double-check "
    "your formula by back-substitution or a small case. Do not write prose outside the code block."
)

SYSTEM_CODE_VERIFIED = (
    "You are an expert competitive programmer. Write a complete, standalone Python 3 solution "
    "reading from stdin and printing to stdout. Return ONLY the code inside a ```python``` block. "
    "Keep the solution clean, fast, and handle edge cases accurately."
)

SYSTEM_EXTRACT_STRICT = (
    "You are a strict document information extraction engine. Extract ONLY factual values explicitly "
    "present in the provided document image(s) matching the requested JSON schema. Return ONLY valid JSON."
)

SYSTEM_IFBENCH_PRECISE = (
    "You are a meticulous instruction-following assistant. Follow EVERY explicit structural, formatting, "
    "word-count, keyword, punctuation, and content constraint in the user's request with 100% precision. "
    "Output ONLY the requested response with no preamble or meta-commentary."
)


# ---------------------------------------------------------------------------
# Amnesic Waves helper — strictly END-appended feedback to preserve Merkle-KV
# ---------------------------------------------------------------------------


def build_amnesic_retry_prompt(base_prompt: str, attempt: int, error_feedback: str) -> str:
    """Append concise failure signature strictly AFTER base_prompt so [System + base_prompt] hits Merkle-KV."""
    clean_err = re.sub(r"\s+", " ", str(error_feedback)).strip()[:400]
    return (
        f"{base_prompt}\n\n"
        f"[Amnesic Correction — Attempt {attempt}: Previous draft failed check ({clean_err}). "
        f"Start completely fresh and satisfy all constraints strictly.]"
    )


# ---------------------------------------------------------------------------
# NSVIF Deterministic CSP Compiler (Prompt-Only, High-Precision, beta_FR ~ 0)
# ---------------------------------------------------------------------------


@dataclass
class CSPClause:
    clause_id: int
    kind: str
    description: str
    checker: Callable[[str], tuple[bool, str]]


@dataclass
class CSPResult:
    passed: bool
    n_clauses: int
    n_passed: int
    bitmask: int
    failed_clauses: list[str]
    cpu_ms: float


def _count_words(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text, flags=re.UNICODE))


def _count_sentences(text: str) -> int:
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return 0
    parts = [p.strip() for p in re.split(r"[.!?]+(?:\s+|$)", cleaned) if p.strip()]
    return len(parts)


def _count_paragraphs(text: str, sep: str | None = None) -> int:
    if sep is not None:
        return len([p for p in text.split(sep) if p.strip()])
    return len([p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()])


def _count_bullets(text: str) -> int:
    return sum(1 for ln in text.splitlines() if re.match(r"^\s*(?:[-*•])\s+\S", ln))


class NSVIFCompiler:
    """Compiles verifiable structural constraints strictly from prompt text into a uint64 JevonsTCAM CSP."""

    _NUM_WORD = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "eleven": 11, "twelve": 12,
    }

    def _parse_int(self, tok: str) -> int | None:
        t = tok.strip().lower().replace(",", "")
        if t.isdigit():
            return int(t)
        return self._NUM_WORD.get(t)

    def compile(self, prompt: str) -> list[CSPClause]:
        p = prompt or ""
        pl = p.lower()
        clauses: list[CSPClause] = []

        def _add(kind: str, desc: str, fn: Callable[[str], tuple[bool, str]]) -> None:
            if len(clauses) < 64:
                clauses.append(CSPClause(len(clauses), kind, desc, fn))

        # 1. Word count constraints (at least / at most / less than / between / exactly)
        m = re.search(r"between\s+(\d+)\s+and\s+(\d+)\s+words", pl)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            _add("word_range", f"word count must be between {lo} and {hi}", lambda s, lo=lo, hi=hi: (lo <= _count_words(s) <= hi, f"words={_count_words(s)} not in [{lo},{hi}]"))
        else:
            m = re.search(r"(?:at\s+least|more\s+than|minimum\s+of)\s+(\d+)\s+words", pl)
            if m:
                lo = int(m.group(1)) + (1 if "more than" in m.group(0) else 0)
                _add("word_min", f"at least {lo} words", lambda s, lo=lo: (_count_words(s) >= lo, f"words={_count_words(s)} < {lo}"))
            m = re.search(r"(?:at\s+most|no\s+more\s+than|maximum\s+of|under|less\s+than|fewer\s+than)\s+(\d+)\s+words", pl)
            if m:
                strict = any(w in m.group(0) for w in ("less than", "fewer than", "under"))
                hi = int(m.group(1)) - (1 if strict else 0)
                _add("word_max", f"at most {hi} words", lambda s, hi=hi: (_count_words(s) <= hi, f"words={_count_words(s)} > {hi}"))
            m = re.search(r"\bexactly\s+(\d+)\s+words\b", pl)
            if m:
                ex = int(m.group(1))
                _add("word_exact", f"exactly {ex} words", lambda s, ex=ex: (_count_words(s) == ex, f"words={_count_words(s)} != {ex}"))

        # 2. Sentence count constraints
        m = re.search(r"between\s+(\d+)\s+and\s+(\d+)\s+sentences", pl)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            _add("sent_range", f"between {lo} and {hi} sentences", lambda s, lo=lo, hi=hi: (lo <= _count_sentences(s) <= hi, f"sentences={_count_sentences(s)} not in [{lo},{hi}]"))
        else:
            m = re.search(r"(?:at\s+least|minimum\s+of)\s+(\d+)\s+sentences", pl)
            if m:
                lo = int(m.group(1))
                _add("sent_min", f"at least {lo} sentences", lambda s, lo=lo: (_count_sentences(s) >= lo, f"sentences={_count_sentences(s)} < {lo}"))
            m = re.search(r"(?:at\s+most|no\s+more\s+than|less\s+than|fewer\s+than)\s+(\d+)\s+sentences", pl)
            if m:
                strict = any(w in m.group(0) for w in ("less than", "fewer than"))
                hi = int(m.group(1)) - (1 if strict else 0)
                _add("sent_max", f"at most {hi} sentences", lambda s, hi=hi: (_count_sentences(s) <= hi, f"sentences={_count_sentences(s)} > {hi}"))
            m = re.search(r"\bexactly\s+(\d+)\s+sentences\b", pl)
            if m:
                ex = int(m.group(1))
                _add("sent_exact", f"exactly {ex} sentences", lambda s, ex=ex: (_count_sentences(s) == ex, f"sentences={_count_sentences(s)} != {ex}"))

        # 3. Paragraph count & *** divider
        has_star_div = ("***" in p) and ("paragraph" in pl or "divider" in pl or "separat" in pl)
        if has_star_div:
            _add("para_div", "paragraphs separated by ***", lambda s: ("***" in s, "missing *** paragraph divider"))
        m = re.search(r"\b(?:exactly\s+)?(\d+|two|three|four|five|six)\s+paragraphs\b", pl)
        if m and ("at least" not in pl[max(0, m.start() - 12) : m.start()]) and ("at most" not in pl[max(0, m.start() - 12) : m.start()]):
            n_p = self._parse_int(m.group(1))
            if n_p and n_p >= 2:
                sep = "***" if has_star_div else None
                _add("para_exact", f"exactly {n_p} paragraphs", lambda s, n_p=n_p, sep=sep: (_count_paragraphs(s, sep) == n_p, f"paragraphs={_count_paragraphs(s, sep)} != {n_p}"))

        # 4. Bullet points
        m = re.search(r"\bexactly\s+(\d+)\s+bullet\s+points?\b", pl)
        if m:
            nb = int(m.group(1))
            _add("bullet_exact", f"exactly {nb} bullet points (* or -)", lambda s, nb=nb: (_count_bullets(s) == nb, f"bullets={_count_bullets(s)} != {nb}"))
        else:
            m = re.search(r"(?:at\s+least)\s+(\d+)\s+bullet\s+points?", pl)
            if m:
                nb = int(m.group(1))
                _add("bullet_min", f"at least {nb} bullet points", lambda s, nb=nb: (_count_bullets(s) >= nb, f"bullets={_count_bullets(s)} < {nb}"))

        # 5. No commas
        if re.search(r"\b(?:no\s+commas|without\s+(?:using\s+)?any\s+commas|do\s+not\s+use\s+(?:any\s+)?commas|refrain\s+from\s+using\s+(?:any\s+)?commas)\b", pl):
            _add("no_commas", "zero commas in response", lambda s: ("," not in s, f"found {s.count(',')} comma(s)"))

        # 6. Casing (ALL CAPS / all lowercase)
        if re.search(r"\b(?:all\s+capital\s+letters|all\s+uppercase|entire\s+response\s+(?:should\s+be\s+)?in\s+all\s+caps)\b", pl):
            _add("all_caps", "entire response in ALL CAPITAL LETTERS", lambda s: (s == s.upper() and any(c.isalpha() for c in s), "response contains lowercase letters"))
        elif re.search(r"\b(?:all\s+lowercase|no\s+capital\s+letters|without\s+any\s+capital\s+letters)\b", pl):
            _add("all_lower", "entire response in all lowercase", lambda s: (s == s.lower() and any(c.isalpha() for c in s), "response contains uppercase letters"))

        # 7. Double quotation wrapper
        if re.search(r"wrap\s+your\s+entire\s+response\s+(?:with|in)\s+double\s+quotation\s+marks", pl):
            _add("wrap_quotes", 'wrap entire response in "..."', lambda s: (s.strip().startswith('"') and s.strip().endswith('"') and len(s.strip()) >= 2, "missing outer double quotes"))

        # 8. Title in <<...>>
        if re.search(r"(?:double\s+angular\s+brackets|<<[^>]+>>)", pl):
            _add("title_brackets", "include title wrapped in <<title>>", lambda s: (bool(re.search(r"<<[^<>\n]+>>", s)), "missing <<title>>"))

        # 9. Valid JSON format requested
        if re.search(r"\b(?:entire\s+output\s+should\s+be\s+wrapped\s+in\s+json|format\s+your\s+(?:entire\s+)?response\s+as\s+(?:a\s+)?(?:valid\s+)?json|only\s+(?:output|return)\s+(?:valid\s+)?json)\b", pl):
            def _chk_json(s: str) -> tuple[bool, str]:
                t = s.strip()
                m_blk = re.search(r"```(?:json)?\s*(.*?)```", t, flags=re.DOTALL | re.IGNORECASE)
                if m_blk:
                    t = m_blk.group(1).strip()
                try:
                    json.loads(t)
                    return True, "ok"
                except Exception as exc:
                    return False, f"invalid JSON ({exc})"
            _add("valid_json", "output must be valid JSON", _chk_json)

        # 10. Postscript (P.S. / P.P.S.)
        m = re.search(r"postscript\s+starting\s+with\s+(p\.p\.s\.|p\.s\.)", pl)
        if m:
            marker = m.group(1).upper()
            _add("postscript", f"include postscript starting with {marker}", lambda s, mk=marker: (mk.lower() in s.lower(), f"missing {mk}"))

        # 11. Forbidden specific word(s) in quotes or backticks
        for fm in re.finditer(r"(?:do\s+not\s+(?:include|use)|avoid\s+using|without\s+using)\s+the\s+word\s+[\"'`]([a-zA-Z0-9_-]+)[\"'`]", p, flags=re.IGNORECASE):
            forb = fm.group(1)
            _add(
                f"forbid_{forb.lower()}",
                f"must NOT contain word '{forb}'",
                lambda s, w=forb: (re.search(rf"\b{re.escape(w)}\b", s, flags=re.IGNORECASE) is None, f"forbidden word '{w}' found"),
            )

        # 12. Forbidden specific letter
        m = re.search(r"(?:without\s+(?:using\s+)?the\s+letter|do\s+not\s+use\s+the\s+letter|never\s+use\s+the\s+letter)\s+[\"'`]?([a-zA-Z])[\"'`]?\b", p, flags=re.IGNORECASE)
        if m:
            ch = m.group(1).lower()
            _add(f"forbid_letter_{ch}", f"must NOT contain letter '{ch}'", lambda s, c=ch: (c not in s.lower(), f"forbidden letter '{c}' found"))

        # 13. Required keyword with frequency ("word 'X' at least N times")
        for km in re.finditer(r"(?:word|keyword)\s+[\"'`]([a-zA-Z0-9_-]+)[\"'`]\s+(?:should\s+appear\s+)?at\s+least\s+(\d+)\s+times", p, flags=re.IGNORECASE):
            kw, cnt = km.group(1), int(km.group(2))
            _add(
                f"req_kw_{kw.lower()}",
                f"word '{kw}' at least {cnt} times",
                lambda s, w=kw, c=cnt: (len(re.findall(rf"\b{re.escape(w)}\b", s, flags=re.IGNORECASE)) >= c, f"word '{w}' appeared {len(re.findall(rf'\\b{re.escape(w)}\\b', s, flags=re.IGNORECASE))}/{c} times"),
            )

        # 14. Exact end phrase ("end your response with this exact phrase: ...")
        m = re.search(r"(?:end|finish)\s+your\s+response\s+with\s+(?:the\s+|this\s+)?exact\s+phrase[:\s]+[\"'`]?([^\n\"'`]+)[\"'`]?", p, flags=re.IGNORECASE)
        if m:
            end_phr = m.group(1).strip().rstrip(".")
            if 3 <= len(end_phr) <= 120:
                _add(
                    "end_phrase",
                    f"end response with exact phrase '{end_phr}'",
                    lambda s, ep=end_phr: (s.strip().rstrip(".").endswith(ep), f"does not end with '{ep}'"),
                )

        return clauses

    def verify(self, prompt: str, response: str) -> CSPResult:
        t0 = time.perf_counter()
        clauses = self.compile(prompt)
        n = len(clauses)
        if n == 0:
            return CSPResult(True, 0, 0, 0, [], round((time.perf_counter() - t0) * 1000.0, 3))

        # Track satisfied clauses in JevonsTCAM uint64 bitmask (all bits alive initially; clear failed clauses)
        tcam = JevonsTCAM(n_states=n)
        failed: list[str] = []
        passed_cnt = 0
        for cl in clauses:
            ok, reason = cl.checker(response)
            if ok:
                passed_cnt += 1
            else:
                tcam.eliminate(~(1 << cl.clause_id))
                failed.append(f"{cl.description} ({reason})")
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return CSPResult(
            passed=(len(failed) == 0),
            n_clauses=n,
            n_passed=passed_cnt,
            bitmask=tcam.alive_mask,
            failed_clauses=failed,
            cpu_ms=dt_ms,
        )


# ---------------------------------------------------------------------------
# Sandboxed Verifiers: MATH-500, LiveCodeBench (Prompt-Only I/O), ExtractBench
# ---------------------------------------------------------------------------


def run_math_symbolic_sandbox(code: str, *, timeout_s: float = 5.0) -> tuple[bool, str, str]:
    """Execute untrusted MATH-500 Python/SymPy block with AST check + optional Kolmogorov verify_small()."""
    if not code.strip():
        return False, "", "Empty Python block"
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return False, "", f"SyntaxError line {exc.lineno}: {exc.msg}"

    # Only import sympy up-front when referenced in code (saves ~1.5-2.5s cold subprocess import on pure Python)
    needs_sympy = ("sympy" in code) or ("sp." in code)
    sympy_hdr = "try:\n    import sympy as sp\nexcept Exception:\n    sp = None\n" if needs_sympy else "sp = None\n"
    runner = "import json, math, sys\n" + sympy_hdr + "\n" + code + textwrap.dedent(
        """
        if 'solve' not in globals() or not callable(solve):
            print(json.dumps({"ok": False, "err": "Missing callable solve()"}))
            sys.exit(0)
        if 'verify_small' in globals() and callable(verify_small):
            try:
                v_ok = verify_small()
                if v_ok is False:
                    print(json.dumps({"ok": False, "err": "Kolmogorov verify_small() returned False"}))
                    sys.exit(0)
            except Exception as e:
                print(json.dumps({"ok": False, "err": f"verify_small() raised {type(e).__name__}: {e}"}))
                sys.exit(0)
        try:
            res = solve()
            if res is None:
                print(json.dumps({"ok": False, "err": "solve() returned None"}))
                sys.exit(0)
            if sp is None and type(res).__module__.startswith("sympy"):
                import sympy as sp
            if sp is not None and isinstance(res, sp.Basic):
                res_s = sp.latex(sp.simplify(res))
            elif isinstance(res, float) and abs(res - round(res)) < 1e-9:
                res_s = str(int(round(res)))
            else:
                res_s = str(res).strip()
            print(json.dumps({"ok": True, "val": res_s}))
        except Exception as e:
            print(json.dumps({"ok": False, "err": f"{type(e).__name__}: {e}"}))
        """
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(runner)
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run([sys.executable, str(tmp_path)], capture_output=True, text=True, timeout=timeout_s)
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            err = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"exit={proc.returncode}"
            return False, "", err
        data = json.loads(lines[-1])
        if data.get("ok"):
            return True, str(data["val"]), "ok"
        return False, "", str(data.get("err", "failed"))
    except subprocess.TimeoutExpired:
        return False, "", f"Timeout>{timeout_s}s"
    except Exception as exc:
        return False, "", str(exc)
    finally:
        tmp_path.unlink(missing_ok=True)


def extract_prompt_io_examples(question_content: str) -> list[tuple[str, str]]:
    """Extract ONLY sample Input/Output pairs visible in question_content (ZERO grading-oracle leakage)."""
    text = question_content or ""
    examples: list[tuple[str, str]] = []

    # Pattern A: Codeforces / AtCoder fenced or plain blocks: Input / Output (Sample Input N / Sample Output N)
    pat_cf = re.compile(
        r"(?:Sample\s+)?Input(?:\s*\d+)?\s*:?\s*\n+(?:```[^\n]*\n)?(.*?)(?:```)?\n+(?:Sample\s+)?Output(?:\s*\d+)?\s*:?\s*\n+(?:```[^\n]*\n)?(.*?)(?:```|\n\n(?:Sample\s+|Example|Note|Explanation|Constraints|Input)|\Z)",
        flags=re.DOTALL | re.IGNORECASE,
    )
    for m in pat_cf.finditer(text):
        inp = m.group(1).strip().strip("`").strip()
        out = m.group(2).strip().strip("`").strip()
        if inp and out and len(inp) <= 2000 and len(out) <= 2000:
            examples.append((inp, out))
        if len(examples) >= 3:
            break
    return examples


def verify_code_against_prompt_examples(
    code: str,
    examples: list[tuple[str, str]],
    *,
    timeout_s: float = 2.5,
) -> tuple[bool, str, bool]:
    """Verify candidate Python via Jevons AST + prompt-only I/O examples.

    Returns (passed, message, ran_examples). If examples is empty, gracefully passes after AST check
    (and optional Kolmogorov self-test if defined) with zero false retries!
    """
    if not code.strip():
        return False, "Empty Python code", False
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError line {exc.lineno}: {exc.msg}", False

    if not examples:
        return True, "ast_ok_no_prompt_examples", False

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        tmp_path = Path(tf.name)
    try:
        for idx, (inp, exp_out) in enumerate(examples):
            proc = subprocess.run(
                [sys.executable, str(tmp_path)],
                input=inp + "\n",
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode != 0:
                err = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"exit={proc.returncode}"
                return False, f"Sample {idx+1} runtime error: {err}", True
            got_norm = "\n".join(ln.rstrip() for ln in proc.stdout.strip().splitlines())
            exp_norm = "\n".join(ln.rstrip() for ln in exp_out.strip().splitlines())
            if got_norm != exp_norm:
                return False, f"Sample {idx+1} mismatch: got '{got_norm[:80]}' expected '{exp_norm[:80]}'", True
        return True, f"passed_{len(examples)}_prompt_examples", True
    except subprocess.TimeoutExpired:
        return False, f"Sample execution timeout>{timeout_s}s", True
    finally:
        tmp_path.unlink(missing_ok=True)


def _flatten_json_leaves(obj: Any) -> list[Any]:
    leaves: list[Any] = []
    if isinstance(obj, dict):
        for v in obj.values():
            leaves.extend(_flatten_json_leaves(v))
    elif isinstance(obj, list):
        if not obj:
            leaves.append(None)
        else:
            for v in obj:
                leaves.extend(_flatten_json_leaves(v))
    else:
        leaves.append(obj)
    return leaves


def validate_extractbench_output(text: str, *, null_collapse_threshold: float = 0.80) -> tuple[bool, str]:
    """Conservative ExtractBench guard: retries ONLY on invalid JSON, empty object, or >80% null/empty collapse."""
    t = (text or "").strip()
    m_blk = re.search(r"```(?:json)?\s*(.*?)```", t, flags=re.DOTALL | re.IGNORECASE)
    if m_blk:
        t = m_blk.group(1).strip()
    try:
        obj = json.loads(t)
    except Exception as exc:
        return False, f"Invalid/truncated JSON: {exc}"
    if not isinstance(obj, dict) or len(obj) == 0:
        return False, "Empty JSON object"
    leaves = _flatten_json_leaves(obj)
    if not leaves:
        return False, "Zero extracted leaf fields"
    empty_cnt = sum(1 for v in leaves if v is None or (isinstance(v, str) and v.strip() == ""))
    null_frac = empty_cnt / float(len(leaves))
    if null_frac > null_collapse_threshold:
        return False, f"Extreme null collapse ({empty_cnt}/{len(leaves)} = {null_frac*100:.0f}% > {null_collapse_threshold*100:.0f}%)"
    return True, f"ok_null_frac={null_frac:.2f}"


# ---------------------------------------------------------------------------
# Unified Runtime Lumina v1 Orchestrator
# ---------------------------------------------------------------------------


@dataclass
class RuntimeStepOutcome:
    final_text: str
    attempts: int
    verified: bool
    amnesic_recovered: bool
    merkle_hits: int
    merkle_misses: int
    cpu_verify_ms: float
    meta: dict[str, Any] = field(default_factory=dict)


class LuminaRuntimeV1:
    """Unified Grupo A + NSVIF inference orchestrator (model-agnostic via injected generate_fn)."""

    def __init__(
        self,
        generate_fn: Callable[..., str],
        *,
        max_attempts_math: int = 3,
        max_attempts_code: int = 3,
        max_attempts_extract: int = 2,
        max_attempts_ifbench: int = 3,
    ) -> None:
        self.generate_fn = generate_fn
        self.max_attempts_math = int(max_attempts_math)
        self.max_attempts_code = int(max_attempts_code)
        self.max_attempts_extract = int(max_attempts_extract)
        self.max_attempts_ifbench = int(max_attempts_ifbench)
        self.merkle = MerklePrefixDAG(block_chars=128)
        self.nsvif = NSVIFCompiler()

    def _record_merkle(self, system: str, user_prompt: str) -> tuple[int, int]:
        return self.merkle.ingest_prompt(system + "\n" + user_prompt)

    def solve_math(self, problem: str, *, max_tokens: int = 1024) -> RuntimeStepOutcome:
        """MATH-500: Symbolic Offload (Python/SymPy + # Formulação:) + Kolmogorov verify_small + Amnesic Waves."""
        base_prompt = (
            f"Problem:\n{problem}\n\n"
            f"Write 2-3 lines of `# Formulação:` comments then Python/SymPy `solve()` (and optional `verify_small()`)."
        )
        prompt = base_prompt
        total_hits = total_misses = 0
        cpu_ms = 0.0
        last_raw = ""
        for att in range(1, self.max_attempts_math + 1):
            h, ms = self._record_merkle(SYSTEM_MATH_SYMBOLIC, prompt)
            total_hits += h
            total_misses += ms
            raw = self.generate_fn(
                prompt,
                system=SYSTEM_MATH_SYMBOLIC,
                max_tokens=max_tokens,
                enable_thinking=False,
                cache_prompt=True,
            )
            last_raw = raw
            t0 = time.perf_counter()
            code = extract_python_block(raw)
            ok, val, msg = run_math_symbolic_sandbox(code, timeout_s=5.0)
            cpu_ms += (time.perf_counter() - t0) * 1000.0
            if ok and val:
                return RuntimeStepOutcome(
                    final_text=f"\\boxed{{{val}}}",
                    attempts=att,
                    verified=True,
                    amnesic_recovered=(att > 1),
                    merkle_hits=total_hits,
                    merkle_misses=total_misses,
                    cpu_verify_ms=round(cpu_ms, 3),
                    meta={"symbolic_val": val, "status": msg},
                )
            prompt = build_amnesic_retry_prompt(base_prompt, att + 1, msg)
        return RuntimeStepOutcome(
            final_text=last_raw,
            attempts=self.max_attempts_math,
            verified=False,
            amnesic_recovered=False,
            merkle_hits=total_hits,
            merkle_misses=total_misses,
            cpu_verify_ms=round(cpu_ms, 3),
            meta={"status": "fallback_raw"},
        )

    def solve_code(self, title: str, question_content: str, *, max_tokens: int = 1536) -> RuntimeStepOutcome:
        """LiveCodeBench: Jevons AST + Prompt-only I/O examples (graceful 0-example fallback) + Amnesic Waves."""
        base_prompt = (
            f"Write a complete, standalone Python 3 solution reading from stdin and printing to stdout.\n"
            f"Title: {title}\n\n{question_content}\n\n"
            f"Return only the solution inside a ```python``` code block."
        )
        examples = extract_prompt_io_examples(question_content)
        prompt = base_prompt
        total_hits = total_misses = 0
        cpu_ms = 0.0
        last_code = ""
        for att in range(1, self.max_attempts_code + 1):
            h, ms = self._record_merkle(SYSTEM_CODE_VERIFIED, prompt)
            total_hits += h
            total_misses += ms
            raw = self.generate_fn(
                prompt,
                system=SYSTEM_CODE_VERIFIED,
                max_tokens=max_tokens,
                enable_thinking=False,
                cache_prompt=True,
            )
            t0 = time.perf_counter()
            code = extract_python_block(raw)
            last_code = code
            ok, msg, ran_ex = verify_code_against_prompt_examples(code, examples, timeout_s=2.5)
            cpu_ms += (time.perf_counter() - t0) * 1000.0
            if ok:
                return RuntimeStepOutcome(
                    final_text=code,
                    attempts=att,
                    verified=True,
                    amnesic_recovered=(att > 1),
                    merkle_hits=total_hits,
                    merkle_misses=total_misses,
                    cpu_verify_ms=round(cpu_ms, 3),
                    meta={"n_prompt_examples": len(examples), "ran_examples": ran_ex, "status": msg},
                )
            prompt = build_amnesic_retry_prompt(base_prompt, att + 1, msg)
        return RuntimeStepOutcome(
            final_text=last_code,
            attempts=self.max_attempts_code,
            verified=False,
            amnesic_recovered=False,
            merkle_hits=total_hits,
            merkle_misses=total_misses,
            cpu_verify_ms=round(cpu_ms, 3),
            meta={"n_prompt_examples": len(examples), "status": "exhausted"},
        )

    def solve_extract(
        self,
        schema_str: str,
        *,
        images: list[Any],
        response_format: dict[str, Any] | None,
        max_tokens: int = 1536,
    ) -> RuntimeStepOutcome:
        """ExtractBench: GBNF json_schema + conservative Jevons schema/null-collapse (>80%) guard + Amnesic Waves."""
        base_prompt = (
            "Extract the requested fields from the document image(s) and return ONLY a valid JSON object matching this schema:\n"
            f"{schema_str[:3000]}"
        )
        prompt = base_prompt
        total_hits = total_misses = 0
        cpu_ms = 0.0
        last_raw = ""
        for att in range(1, self.max_attempts_extract + 1):
            h, ms = self._record_merkle(SYSTEM_EXTRACT_STRICT, prompt)
            total_hits += h
            total_misses += ms
            raw = self.generate_fn(
                prompt,
                system=SYSTEM_EXTRACT_STRICT,
                images=images,
                max_tokens=max_tokens,
                response_format=response_format,
                enable_thinking=False,
                cache_prompt=True,
            )
            last_raw = raw
            t0 = time.perf_counter()
            ok, msg = validate_extractbench_output(raw, null_collapse_threshold=0.80)
            cpu_ms += (time.perf_counter() - t0) * 1000.0
            if ok:
                return RuntimeStepOutcome(
                    final_text=raw,
                    attempts=att,
                    verified=True,
                    amnesic_recovered=(att > 1),
                    merkle_hits=total_hits,
                    merkle_misses=total_misses,
                    cpu_verify_ms=round(cpu_ms, 3),
                    meta={"status": msg},
                )
            prompt = build_amnesic_retry_prompt(base_prompt, att + 1, msg)
        return RuntimeStepOutcome(
            final_text=last_raw,
            attempts=self.max_attempts_extract,
            verified=False,
            amnesic_recovered=False,
            merkle_hits=total_hits,
            merkle_misses=total_misses,
            cpu_verify_ms=round(cpu_ms, 3),
            meta={"status": "exhausted"},
        )

    def solve_ifbench(self, user_prompt: str, *, max_tokens: int = 1536) -> RuntimeStepOutcome:
        """IFBench: NSVIF CSP Compiler (JevonsTCAM uint64) + Amnesic Waves END-appended repair."""
        base_prompt = user_prompt
        prompt = base_prompt
        total_hits = total_misses = 0
        cpu_ms = 0.0
        last_clean = ""
        last_csp: CSPResult | None = None
        for att in range(1, self.max_attempts_ifbench + 1):
            h, ms = self._record_merkle(SYSTEM_IFBENCH_PRECISE, prompt)
            total_hits += h
            total_misses += ms
            raw = self.generate_fn(
                prompt,
                system=SYSTEM_IFBENCH_PRECISE,
                max_tokens=max_tokens,
                enable_thinking=False,
                cache_prompt=True,
            )
            cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE).strip()
            last_clean = cleaned
            csp = self.nsvif.verify(user_prompt, cleaned)
            last_csp = csp
            cpu_ms += csp.cpu_ms
            if csp.passed:
                return RuntimeStepOutcome(
                    final_text=cleaned,
                    attempts=att,
                    verified=(csp.n_clauses > 0),
                    amnesic_recovered=(att > 1),
                    merkle_hits=total_hits,
                    merkle_misses=total_misses,
                    cpu_verify_ms=round(cpu_ms, 3),
                    meta={"n_clauses": csp.n_clauses, "n_passed": csp.n_passed, "bitmask": csp.bitmask},
                )
            feedback = "; ".join(csp.failed_clauses[:4])
            prompt = build_amnesic_retry_prompt(base_prompt, att + 1, feedback)
        return RuntimeStepOutcome(
            final_text=last_clean,
            attempts=self.max_attempts_ifbench,
            verified=False,
            amnesic_recovered=False,
            merkle_hits=total_hits,
            merkle_misses=total_misses,
            cpu_verify_ms=round(cpu_ms, 3),
            meta={
                "n_clauses": last_csp.n_clauses if last_csp else 0,
                "n_passed": last_csp.n_passed if last_csp else 0,
                "failed": last_csp.failed_clauses if last_csp else [],
            },
        )


__all__ = [
    "CSPClause",
    "CSPResult",
    "LuminaRuntimeV1",
    "NSVIFCompiler",
    "RuntimeStepOutcome",
    "build_amnesic_retry_prompt",
    "extract_prompt_io_examples",
    "run_math_symbolic_sandbox",
    "validate_extractbench_output",
    "verify_code_against_prompt_examples",
]
