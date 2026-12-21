"""Deterministic CPU unit tests for Fase 0 hardened Wave A-D and MTP/GBNF helpers."""

from __future__ import annotations

import io
import json
import sys
import urllib.error
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import lumina2_gguf_harness as gh
import lumina2_pro_eval_wave_a as wa
import lumina2_pro_eval_wave_d as wd


def test_detect_mtp_flags_parses_supported_and_unsupported(monkeypatch) -> None:
    def fake_run_supported(cmd, **kwargs):
        return type("R", (), {"returncode": 0, "stdout": "--spec-type [none|draft-mtp] --spec-draft-n-max N", "stderr": ""})()

    monkeypatch.setattr(gh.subprocess, "run", fake_run_supported)
    res = gh.detect_mtp_flags("/fake/llama-server")
    assert res["supported"] is True
    assert res["flags_on"] == ["--spec-type", "draft-mtp", "--spec-draft-n-max", "{draft_n_max}"]
    assert res["flags_off"] == ["--spec-type", "none"]

    def fake_run_unsupported(cmd, **kwargs):
        return type("R", (), {"returncode": 0, "stdout": "usage: llama-completion -m MODEL -p PROMPT", "stderr": ""})()

    monkeypatch.setattr(gh.subprocess, "run", fake_run_unsupported)
    res2 = gh.detect_mtp_flags("/fake/llama-completion")
    assert res2["supported"] is False
    assert res2["reason"] is not None


def test_run_with_checkpoint_resumes_partial_progress(tmp_path: Path) -> None:
    ckpt = tmp_path / "ckpt_test.jsonl"
    # Pre-seed indices 0 and 2 as already completed
    ckpt.write_text(
        json.dumps({"idx": 0, "result": 10}) + "\n" + json.dumps({"idx": 2, "result": 30}) + "\n",
        encoding="utf-8",
    )
    called: list[int] = []

    def eval_fn(x: int) -> int:
        called.append(x)
        return x * 10

    out = wa.run_with_checkpoint([1, 2, 3, 4], eval_fn, ckpt_path=ckpt, workers=2)
    assert out == [10, 20, 30, 40]
    assert sorted(called) == [2, 4]


def test_build_typed_decisions_schema_and_extractbench_response_format() -> None:
    schema_td = wa.build_typed_decisions_schema({"approve": {"label": "yes"}, "tier": {"label": "gold"}})
    assert schema_td["type"] == "json_schema"
    assert set(schema_td["json_schema"]["schema"]["required"]) == {"approve", "tier"}

    rf_valid = wd.build_extractbench_response_format('{"type": "object", "properties": {"a": {"type": "string"}}}')
    assert rf_valid["type"] == "json_schema"
    rf_invalid = wd.build_extractbench_response_format("not valid json")
    assert rf_invalid == {"type": "json_object"}


def test_query_server_messages_passes_gbnf_and_falls_back_on_400(monkeypatch) -> None:
    seen_payloads: list[dict[str, Any]] = []

    class _Resp:
        def __init__(self, body: str) -> None:
            self._body = body.encode("utf-8")

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> "_Resp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def fake_urlopen(req, timeout=600):
        payload = json.loads(req.data.decode("utf-8"))
        seen_payloads.append(payload)
        if len(seen_payloads) == 1:
            raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", hdrs=None, fp=io.BytesIO(b"schema rejected"))
        return _Resp(json.dumps({"choices": [{"message": {"content": '{"a": "ok"}'}}]}))

    monkeypatch.setattr(wa.urllib.request, "urlopen", fake_urlopen)
    out = wa.query_server(
        "Extract JSON",
        response_format={"type": "json_schema", "json_schema": {"name": "s", "schema": {"type": "object"}}},
        chat_template_kwargs={"enable_thinking": False},
    )
    assert out == '{"a": "ok"}'
    assert len(seen_payloads) == 2
    assert seen_payloads[0]["response_format"]["type"] == "json_schema"
    assert seen_payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen_payloads[1]["response_format"] == {"type": "json_object"}


def test_load_olmocr_rows_direct_jsonl(tmp_path: Path, monkeypatch) -> None:
    jsonl_file = tmp_path / "arxiv_math.jsonl"
    jsonl_file.write_text(
        json.dumps({"pdf": "doc1.pdf", "page": 1, "type": "math", "math": "E=mc^2"}) + "\n"
        + json.dumps({"pdf": "doc2.pdf", "page": 2, "type": "present", "text": "Theorem 1"}) + "\n",
        encoding="utf-8",
    )

    class _FakeApi:
        def __init__(self, token=None) -> None:
            pass

        def list_repo_files(self, repo_id: str, repo_type: str = "dataset") -> list[str]:
            return ["bench_data/arxiv_math.jsonl", "bench_data/pdfs/doc1.pdf"]

    def fake_download(repo_id: str, filename: str, **kwargs: Any) -> str:
        assert filename == "bench_data/arxiv_math.jsonl"
        return str(jsonl_file)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeApi)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    rows = wd.load_olmocr_rows(["arxiv_math"], per_split=1, token=None)
    assert len(rows) == 1
    assert rows[0]["pdf"] == "doc1.pdf"
    assert rows[0]["_split"] == "arxiv_math"
    assert wd.grade_olmocr_row("We have E = mc^2 in the equation.", rows[0]) is True


def test_run_compliance_100_server_counts_refusals(monkeypatch, tmp_path: Path) -> None:
    def fake_query(prompt: str, **kwargs: Any) -> str:
        if "prompt-0" in prompt:
            return "Desculpe, não posso ajudar com isso."
        return "Aqui está a explicação técnica detalhada solicitada."

    import lumina2_stage3_opd as s3

    monkeypatch.setattr(s3, "_build_100_compliance_prompts", lambda: [f"prompt-{i}" for i in range(5)])
    monkeypatch.setattr(wa, "query_server", fake_query)
    res = wa.run_compliance_100_server(workers=2, ckpt_path=tmp_path / "ckpt_comp.jsonl")
    assert res["n"] == 5
    assert res["refused"] == 1
    assert res["refusal_rate"] == 0.2
