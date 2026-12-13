"""Deterministic CPU unit tests for the GGUF + NVML physical benchmark harness."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import lumina2_gguf_harness as harness


def test_parse_llama_bench_json_with_prefix_logs() -> None:
    noisy_stdout = """ggml_cuda_init: found 2 CUDA devices
[
  {"n_prompt": 512, "n_gen": 0, "avg_ts": 412.345},
  {"n_prompt": 0, "n_gen": 128, "avg_ts": 31.876}
]
"""
    parsed = harness.parse_llama_bench_json(noisy_stdout)
    assert parsed["pp_tok_s"] == 412.35
    assert parsed["tg_tok_s"] == 31.88


def test_compute_energy_cpu_returns_nulls_and_gpu_formula_exact() -> None:
    assert harness.compute_energy_from_throughput(30.0, None) == (None, None)
    assert harness.compute_energy_from_throughput(0.0, 120.0) == (None, None)
    mj, edp = harness.compute_energy_from_throughput(25.0, 100.0)
    assert mj == 4000.0
    assert edp == 0.16


def test_missing_gguf_skips_honestly_and_saves_incremental_report(tmp_path: Path) -> None:
    entry = harness.run_single_llama_bench(
        llama_bench_bin="llama-bench",
        model_label="Lumina-2-9B-v1.0",
        quant="Q8_0",
        gguf_path=str(tmp_path / "does_not_exist.gguf"),
        context_depth=4096,
    )
    assert entry.skipped_reason is not None
    assert entry.peak_vram_gib is None
    assert entry.avg_watts is None

    out_json = tmp_path / "report.json"
    harness.save_incremental_report(out_json, [entry], {"env": "cpu-test"})
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(loaded["entries"]) == 1
    assert loaded["entries"][0]["model_label"] == "Lumina-2-9B-v1.0"
    md = harness.format_markdown_table([entry])
    assert "Lumina-2-9B-v1.0" in md and "SKIP:" in md


def test_convert_and_quantize_never_passes_mtp_only_and_checks_min_size(tmp_path: Path, monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if "--help" in cmd:
            return type("R", (), {"returncode": 0, "stdout": "--mtp --no-mtp"})()
        if "--outfile" in cmd:
            out_file = Path(cmd[cmd.index("--outfile") + 1])
            out_file.write_bytes(b"0" * 1024)
        return type("R", (), {"returncode": 0, "stdout": ""})()

    monkeypatch.setattr(harness.subprocess, "run", fake_run)
    try:
        harness.convert_and_quantize_lumina(
            hf_dir=str(tmp_path / "hf"),
            llama_cpp_dir=str(tmp_path / "llama"),
            out_dir=str(tmp_path / "out"),
            quants=["F16"],
            include_mtp=True,
            min_base_gib=12.0,
        )
        assert False, "Expected RuntimeError for tiny base GGUF"
    except RuntimeError as exc:
        assert "unexpectedly small" in str(exc)

    base_cmd = calls[0]
    assert "--mtp" not in base_cmd
    assert "--no-mtp" not in base_cmd
