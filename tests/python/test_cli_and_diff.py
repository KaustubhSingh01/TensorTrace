"""End to end through the real pipeline (P3.3).

A Python producer publishes runs through the C ABI into shared-memory rings,
``tensortrace record`` writes them to ``.ttrc`` files and ``tensortrace diff`` compares them.
Every metric is checked against a double-precision reference computed here in the engine's
order (per sketch pair, then pooled per layer), and every exit code of the gates and of bad
input is checked.
"""

from __future__ import annotations

import json
import math
import os
import random
import select
import subprocess
import time
from array import array
from pathlib import Path

import pytest
from conftest import ring_name
from tensortrace import _ffi as F

LAYERS = ("model.layers.0.self_attn", "model.layers.0.mlp", "lm_head")
TOKENS = 4
VALUES = 256
RECORD_SIZE = 8 + 4456  # u32 length + u32 CRC-32 + the packet


@pytest.fixture(scope="module")
def tt_exe(ffi) -> Path:
    path = ffi.path.parents[1] / "bin" / "tensortrace"
    if not path.is_file():
        pytest.fail(f"{path} not found: build the 'tensortrace' target of the same preset")
    return path


def _read_until(stream, marker: bytes, timeout: float) -> bytes:
    """Reads a child's pipe until ``marker`` appears (raw reads: nothing is buffered here)."""
    fd = stream.fileno()
    buf = b""
    deadline = time.monotonic() + timeout
    while marker not in buf:
        left = deadline - time.monotonic()
        if left <= 0:
            raise AssertionError(f"timed out waiting for {marker!r}; got {buf!r}")
        ready, _, _ = select.select([fd], [], [], left)
        if ready:
            chunk = os.read(fd, 4096)
            if not chunk:
                raise AssertionError(f"the pipe closed before {marker!r}; got {buf!r}")
            buf += chunk
    return buf


def _record(lib, exe: Path, out: Path, publish) -> dict:
    """Records one run: ``record`` waits for the ring, the run is published, and the session is
    closed only once ``record`` has attached (it then stops on its own: "closed")."""
    name = ring_name("diff")
    proc = subprocess.Popen(
        [str(exe), "record", "--session", name, "-o", str(out), "--json"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        lib.session_close()
        lib.session_open(capacity=1024, shm_name=name)
        try:
            publish(lib)
            _read_until(proc.stderr, b"tensortrace record: recording ", 10.0)
        finally:
            lib.session_close()
        out_b, err_b = proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode == 0, err_b
    return json.loads(out_b)


def _values(seed: int) -> dict[tuple[str, int], array]:
    rng = random.Random(seed)
    return {
        (name, t): array("f", (rng.gauss(0.0, 2.0) for _ in range(VALUES)))
        for name in LAYERS
        for t in range(TOKENS)
    }


def _quantized(values: dict[tuple[str, int], array]) -> dict[tuple[str, int], array]:
    """A coarse quantizer: every value rounded to the 1/16 grid (exact in float32)."""
    return {k: array("f", (round(v * 16.0) / 16.0 for v in a)) for k, a in values.items()}


def _publisher(sketches, *, rms_scale: float, ns: int):
    def publish(lib) -> None:
        lib.publish_session_meta(
            "pytest/diff-model",
            dtype_tag="f32",
            n_layers=1,
            seed=11,
            manifest={"backend": "pytest"},
        )
        for t in range(TOKENS):
            phase = F.PHASE_PREFILL if t == 0 else F.PHASE_DECODE
            lib.begin_token(t, phase)
            for name in LAYERS:
                lib.publish_layer(
                    name,
                    phase=phase,
                    token_index=t,
                    stats_valid=F.STATS_BASIC,
                    mean=0.125 * (t + 1),
                    rms=(1.0 + 0.25 * t) * rms_scale,
                    abs_max=4.0,
                    sparsity=0.125,
                    inclusive_ns=ns,
                )
                lib.publish_sketch(
                    name,
                    sketches[(name, t)],
                    phase=phase,
                    token_index=t,
                    stride=4,
                    numel=4 * VALUES,
                )
            lib.end_token(t, phase)

    return publish


@pytest.fixture(scope="module")
def runs(ffi, tt_exe, tmp_path_factory):
    """Run A (reference), B (A quantized, rms x1.25, time x1.5) and B with one NaN."""
    d = tmp_path_factory.mktemp("diff")
    a_vals = _values(20261222)
    b_vals = _quantized(a_vals)
    nan_vals = dict(b_vals)
    nan_vals[("lm_head", 2)] = array("f", b_vals[("lm_head", 2)])
    nan_vals[("lm_head", 2)][5] = math.nan
    paths = {"a": d / "a.ttrc", "b": d / "b.ttrc", "nan": d / "nan.ttrc"}
    summaries = {
        "a": _record(ffi, tt_exe, paths["a"], _publisher(a_vals, rms_scale=1.0, ns=1000)),
        "b": _record(ffi, tt_exe, paths["b"], _publisher(b_vals, rms_scale=1.25, ns=1500)),
        "nan": _record(ffi, tt_exe, paths["nan"], _publisher(nan_vals, rms_scale=1.25, ns=1500)),
    }
    ffi.session_close()
    return {"paths": paths, "summaries": summaries, "a": a_vals, "b": b_vals}


def _diff(exe: Path, *args: object) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(exe), "diff", *map(str, args)], capture_output=True, text=True, timeout=60
    )


def _reference(a_vals, b_vals, name: str) -> dict[str, float]:
    """The engine's sums in its order: each sketch pair from 0, then pooled per layer."""
    aa = bb = ab = ee = 0.0
    max_e = max_a = max_b = 0.0
    for t in range(TOKENS):
        saa = sbb = sab = see = 0.0
        for x, y in zip(a_vals[(name, t)], b_vals[(name, t)], strict=True):
            saa += x * x
            sbb += y * y
            sab += x * y
            e = y - x
            see += e * e
            max_e, max_a, max_b = max(max_e, abs(e)), max(max_a, abs(x)), max(max_b, abs(y))
        aa, bb, ab, ee = aa + saa, bb + sbb, ab + sab, ee + see
    return {
        "snr_db": 10.0 * math.log10(aa / ee),
        "cosine": ab / (math.sqrt(aa) * math.sqrt(bb)),
        "rel_l2": math.sqrt(ee / aa),
        "max_abs_diff": max_e,
        "outlier_amplification": max_b / max_a,
    }


def test_record_writes_every_packet(runs):
    for summary in runs["summaries"].values():
        # 1 SessionMeta + 4 steps x (3 LayerStats + 3 sketches + 1 TokenBoundary)
        assert summary["packets"] == 29, summary
        assert summary["stopped"] == "closed" and summary["ok"] is True
        assert summary["dropped"] == 0 and summary["corrupt"] == 0


def test_diff_metrics_match_a_double_precision_reference(runs, tt_exe):
    p = runs["paths"]
    res = _diff(tt_exe, p["a"], p["b"], "--format", "json")
    assert res.returncode == 0, res.stderr
    d = json.loads(res.stdout)
    assert d["tool"] == "tensortrace diff" and d["format_version"] == 1 and d["ok"] is True
    assert d["aligned"] == {"layer_stats": 12, "sketches": 12, "tokens": 4, "sketch_mismatched": 0}
    assert d["a"]["unmatched"] == 0 and d["b"]["unmatched"] == 0 and d["warnings"] == []
    assert d["a"]["model_id"] == "pytest/diff-model" and d["b"]["backend"] == "pytest"
    assert d["a"]["seed"] == 11 and d["gates"] == []
    assert [layer["name"] for layer in d["layers"]] == list(LAYERS)
    for layer in d["layers"]:
        ref = _reference(runs["a"], runs["b"], layer["name"])
        s = layer["sketch"]
        assert s["pairs"] == TOKENS and s["values"] == TOKENS * VALUES and not s["identical"]
        for key, want in ref.items():
            assert math.isclose(s[key], want, rel_tol=1e-12), (layer["name"], key, s[key], want)
        # rms x1.25 and time x1.5 exactly; the means are unchanged
        assert layer["rms"]["rel"] == 0.25 and layer["time_ns"]["rel"] == 0.5
        assert layer["mean"]["delta"] == 0.0 and layer["layer_stats"] == TOKENS
        assert layer["worst"]["phase"] in ("prefill", "decode")
    # a 1/16 grid on N(0, 2^2) values: uniform rounding noise, ~36 dB
    assert 30.0 < d["overall"]["snr_db"] < 45.0


def test_diff_gates_set_the_exit_code(runs, tt_exe):
    p = runs["paths"]
    refs = [_reference(runs["a"], runs["b"], name) for name in LAYERS]
    worst_l2 = max(r["rel_l2"] for r in refs)
    worst_cos = min(r["cosine"] for r in refs)
    # margins far above rounding error (the exact limits are tested in test_diff.cpp)
    assert _diff(tt_exe, p["a"], p["b"], "--max-l2", repr(worst_l2 * (1 + 1e-9))).returncode == 0
    res = _diff(tt_exe, p["a"], p["b"], "--max-l2", repr(worst_l2 * 0.999), "--format", "json")
    assert res.returncode == 1
    gate = json.loads(res.stdout)["gates"][0]
    assert gate["gate"] == "max_l2" and gate["ok"] is False
    assert math.isclose(gate["value"], worst_l2, rel_tol=1e-12)
    assert _diff(tt_exe, p["a"], p["b"], "--min-cosine", repr(worst_cos - 1e-9)).returncode == 0
    assert (
        _diff(tt_exe, p["a"], p["b"], "--min-cosine", repr(min(1.0, worst_cos + 1e-9))).returncode
        == 1
    )
    assert _diff(tt_exe, p["a"], p["b"], "--fail-on-nan").returncode == 0

    # one NaN in B's lm_head sketch: an unbounded error, and a NaN
    res = _diff(tt_exe, p["a"], p["nan"], "--fail-on-nan", "--max-l2", "1e9", "--format", "json")
    assert res.returncode == 1
    d = json.loads(res.stdout)
    gates = {g["gate"]: g for g in d["gates"]}
    assert gates["fail_on_nan"]["ok"] is False and gates["fail_on_nan"]["layer"] == "lm_head"
    assert gates["max_l2"]["ok"] is False and gates["max_l2"]["value"] is None  # +inf -> null
    head = next(layer for layer in d["layers"] if layer["name"] == "lm_head")
    assert head["sketch"]["nonfinite_diff"] == 1 and head["sketch"]["rel_l2"] is None
    assert d["b"]["sketch_nonfinite"] == 1

    # a run against itself: zero error under the strictest gates
    res = _diff(
        tt_exe,
        p["a"],
        p["a"],
        "--max-l2",
        "0",
        "--min-cosine",
        "1",
        "--fail-on-nan",
        "--format",
        "json",
    )
    assert res.returncode == 0, res.stdout
    d = json.loads(res.stdout)
    assert d["overall"]["identical"] is True and d["overall"]["max_abs_diff"] == 0
    assert d["overall"]["cosine"] == 1 and d["overall"]["rel_l2"] == 0


def test_diff_table_report(runs, tt_exe):
    p = runs["paths"]
    res = _diff(tt_exe, p["a"], p["b"])
    assert res.returncode == 0, res.stderr
    out = res.stdout
    for text in ("LAYER STATISTICS", "ACTIVATION SKETCHES", "GATES", "result: compared", *LAYERS):
        assert text in out, text
    assert "+25.00%" in out and "+50.00%" in out  # rms and time
    assert "pytest/diff-model, f32, pytest" in out


def test_diff_refuses_bad_input(runs, tt_exe, tmp_path):
    p = runs["paths"]
    for args, message in (
        ((), "two .ttrc files are needed"),
        ((p["a"],), "two .ttrc files are needed"),
        ((p["a"], p["b"], p["a"]), "two .ttrc files are needed"),
        (("--format", "xml", p["a"], p["b"]), "--format must be table or json"),
        (("--max-l2", "-1", p["a"], p["b"]), "--max-l2 needs a number >= 0"),
        (("--min-cosine", "1.5", p["a"], p["b"]), "--min-cosine needs a number in [-1, 1]"),
        (("--bogus", p["a"], p["b"]), "unknown option --bogus"),
        ((p["a"], tmp_path / "missing.ttrc"), "cannot open"),
    ):
        res = _diff(tt_exe, *args)
        assert res.returncode == 2 and message in res.stderr, (args, res.returncode, res.stderr)

    data = p["b"].read_bytes()
    manifest_len = int.from_bytes(data[16:20], "little")
    first = 24 + manifest_len
    assert len(data) == first + 29 * RECORD_SIZE
    damaged = bytearray(data)
    damaged[first + 2 * RECORD_SIZE + 8 + 100] ^= 0x01  # record 3's payload
    (tmp_path / "damaged.ttrc").write_bytes(damaged)
    res = _diff(tt_exe, p["a"], tmp_path / "damaged.ttrc")
    assert (
        res.returncode == 2 and "record 3 at byte" in res.stderr and "CRC-32 mismatch" in res.stderr
    )
    (tmp_path / "cut.ttrc").write_bytes(data[:-1])
    res = _diff(tt_exe, p["a"], tmp_path / "cut.ttrc")
    assert res.returncode == 2 and "truncated" in res.stderr
    (tmp_path / "text.ttrc").write_bytes(b"this is not a recording, only some text\n")
    res = _diff(tt_exe, tmp_path / "text.ttrc", p["a"])
    assert res.returncode == 2 and "bad magic" in res.stderr
