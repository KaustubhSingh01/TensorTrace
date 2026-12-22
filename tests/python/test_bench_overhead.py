"""benchmarks/bench_overhead.py end to end on a small synthetic model (P4.3, S3-6).

Every mode runs in rotated order, the JSON and RESULTS.md are written, the traced runs generate
exactly the baseline's token IDs with every packet published, and the tracers leave no ring
behind. The numbers themselves are not asserted: they depend on the machine.
"""

from __future__ import annotations

import importlib.util
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "benchmarks" / "bench_overhead.py"


def _bench_module():
    spec = importlib.util.spec_from_file_location("bench_overhead", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rings() -> set[str]:
    return {p for p in os.listdir("/dev/shm") if p.startswith("tt_")}


def test_percentiles_and_first_mismatch():
    b = _bench_module()
    values = [float(v) for v in range(1, 101)]
    q = statistics.quantiles(values, n=100, method="inclusive")
    assert b.percentiles(values) == {"p50": q[49], "p95": q[94], "p99": q[98]}
    assert b.percentiles([7.0]) == {"p50": 7.0, "p95": 7.0, "p99": 7.0}
    assert b.percentiles([]) == {"p50": None, "p95": None, "p99": None}
    assert b.first_mismatch([1, 2, 3], [1, 2, 3]) is None
    assert b.first_mismatch([1, 9, 3], [1, 2, 3]) == 1
    assert b.first_mismatch([1, 2], [1, 2, 3]) == 2


def test_bench_overhead_synthetic_cpu(ffi, tmp_path):
    before = _rings()
    env = {**os.environ, "TENSORTRACE_LIB": str(ffi.path)}
    args = [
        sys.executable,
        str(SCRIPT),
        "--synthetic",
        "--device",
        "cpu",
        "--syn-layers",
        "2",
        "--syn-hidden",
        "64",
        "--syn-heads",
        "4",
        "--syn-intermediate",
        "128",
        "--syn-vocab",
        "256",
        "--prompt-bytes",
        "16",
        "--new-tokens",
        "5",
        "--rounds",
        "2",
        "--warmup",
        "1",
        "--out-dir",
        str(tmp_path),
    ]
    r = subprocess.run(args, capture_output=True, text=True, timeout=600, env=env)
    assert r.returncode == 0, r.stderr
    assert _rings() <= before  # every tracer removed its ring

    data = json.loads((tmp_path / "synthetic-cpu-f32.json").read_text(encoding="utf-8"))
    assert data["schema"] == "tensortrace-bench-overhead/1"
    assert data["config"]["prompt_tokens"] == 16 and data["config"]["new_tokens"] == 5
    assert data["config"]["attn_implementation"] == "eager"
    # round 1: baseline, fast, deep; round 2 rotated: fast, deep, baseline
    assert [(x["round"], x["mode"]) for x in data["runs"]] == [
        (0, "baseline"),
        (0, "fast"),
        (0, "deep"),
        (1, "fast"),
        (1, "deep"),
        (1, "baseline"),
    ]
    reference = data["runs"][0]["tokens"]
    assert len(reference) == 5
    for run in data["runs"]:
        assert run["tokens"] == reference and run["generated"] == 5
        assert len(run["itl_ms"]) == 4 and run["ttft_ms"] > 0 and run["wall_s"] > 0
        assert run["peak_kind"] in ("rss", "rss_process_peak") and run["peak_mib"] > 0
        assert run["gpu_samples"] == []
    s = data["summary"]
    for mode in ("baseline", "fast", "deep"):
        assert s[mode]["runs"] == 2 and s[mode]["itl_ms"]["samples"] == 8
        assert s[mode]["greedy_match"] == {"runs": 2, "identical": 2, "first_mismatch": None}
        assert s[mode]["tokens_per_s"] > 0
    assert s["baseline"]["overhead_pct"] == 0.0 and s["baseline"]["tracer"] is None
    for mode in ("fast", "deep"):
        tracer = s[mode]["tracer"]
        assert tracer["publish_errors"] == 0 and tracer["errors"] == []
        assert tracer["packets_per_run"] > 0 and tracer["timing"] == "cpu_clock"
    assert s["deep"]["tracer"]["packets_per_run"] > s["fast"]["tracer"]["packets_per_run"]

    md = (tmp_path / "RESULTS.md").read_text(encoding="utf-8")
    assert "### synthetic-cpu-f32" in md
    assert "| PyTorch cpu f32 / synthetic | baseline |" in md
    assert md.count("exact (2/2 runs)") == 2 and "reference (2/2 runs identical)" in md

    (tmp_path / "RESULTS.md").unlink()
    r = subprocess.run(
        [sys.executable, str(SCRIPT), "--table-only", "--out-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "RESULTS.md").read_text(encoding="utf-8") == md


def test_bench_overhead_rejects_bad_arguments(tmp_path):
    for bad in (
        [],
        ["--synthetic", "--modes", "fast"],
        ["--synthetic", "--modes", "baseline,bogus"],
        ["--synthetic", "--rounds", "0"],
        ["--synthetic", "--model", "x"],
    ):
        r = subprocess.run(
            [sys.executable, str(SCRIPT), *bad, "--out-dir", str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert r.returncode == 2, (bad, r.stderr)
    assert list(tmp_path.iterdir()) == []
