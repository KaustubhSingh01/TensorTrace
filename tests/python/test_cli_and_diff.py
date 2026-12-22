"""End to end through the real pipeline (P3.3, P3.4).

A Python producer publishes runs through the C ABI into shared-memory rings,
``tensortrace record`` writes them to ``.ttrc`` files, ``tensortrace diff`` compares them and
``tensortrace export`` / ``tensortrace-py export-parquet`` convert them. Every diff metric is
checked against a double-precision reference computed here in the engine's order (per sketch
pair, then pooled per layer); every Perfetto export is checked against the rules of Perfetto's
JSON importer (whole-nanosecond microsecond timestamps that llround(us * 1000) reads back
exactly, time order, strict nesting per thread, the metadata events it reads, flat args) and
against the exact layout of the recorded call tree; every exit code of the gates and of bad
input is checked.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import select
import shutil
import subprocess
import sys
import time
from array import array
from collections import Counter
from decimal import Decimal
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


# ---- export (P3.4) -------------------------------------------------------------------------------
# name, depth, inclusive ns, exclusive ns, in completion order: children before their parent.
NESTED = (
    ("model.layers.0.self_attn", 2, 3000, 3000),
    ("model.layers.0.mlp", 2, 5000, 5000),
    ("model.layers.0", 1, 9000, 1000),
    ("model.layers.1.self_attn", 2, 2500, 2500),
    ("model.layers.1.mlp", 2, 4500, 4500),
    ("model.layers.1", 1, 8000, 1000),
    ("lm_head", 1, 1500, 1500),
    ("model", 0, 20000, 1500),
)
# The start offsets the exporter reconstructs: children back to back from their parent's start.
NESTED_START = {
    "model": 0,
    "model.layers.0": 0,
    "model.layers.0.self_attn": 0,
    "model.layers.0.mlp": 3000,
    "model.layers.1": 9000,
    "model.layers.1.self_attn": 9000,
    "model.layers.1.mlp": 11500,
    "lm_head": 17000,
}
NESTED_LATENCY = 25000
PERFETTO_METADATA_EVENTS = {"process_name", "thread_name", "thread_sort_index"}


def _nested_publisher(lib) -> None:
    """Two steps of a model tree; step t lasts (t + 1) times as long."""
    lib.publish_session_meta(
        "pytest/nested-model", dtype_tag="bf16", n_layers=2, seed=5, manifest={"backend": "pytest"}
    )
    for t in range(2):
        phase = F.PHASE_PREFILL if t == 0 else F.PHASE_DECODE
        scale = t + 1
        lib.begin_token(t, phase)
        for name, depth, incl, excl in NESTED:
            lib.publish_layer(
                name,
                phase=phase,
                token_index=t,
                depth=depth,
                inclusive_ns=incl * scale,
                exclusive_ns=excl * scale,
                stats_valid=F.STATS_BASIC | F.STATS_EXCLUSIVE_VALID,
                mean=0.25,
                rms=1.0,
                abs_max=2.0,
            )
        lib.end_token(t, phase, n_tokens=7 if t == 0 else 1, override_ns=NESTED_LATENCY * scale)


@pytest.fixture(scope="module")
def nested(ffi, tt_exe, tmp_path_factory):
    path = tmp_path_factory.mktemp("export") / "nested.ttrc"
    summary = _record(ffi, tt_exe, path, _nested_publisher)
    ffi.session_close()
    return path, summary


def _export(exe: Path, *args: object) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(exe), "export", *map(str, args)], capture_output=True, text=True, timeout=60
    )


def _py(*args: object) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "tensortrace", *map(str, args)],
        capture_output=True,
        text=True,
        timeout=120,
    )


def _ns(value) -> int:
    """Whole nanoseconds of a microsecond value, as Perfetto reads it: llround(us * 1000)."""
    assert isinstance(value, Decimal | int), value
    ns = Decimal(value) * 1000
    assert ns == ns.to_integral_value(), f"{value} us is not a whole number of nanoseconds"
    assert math.floor(float(value) * 1000.0 + 0.5) == int(ns), f"llround({value} * 1000) != {ns}"
    return int(ns)


def _perfetto(text: str) -> dict:
    """Parses a Perfetto export and checks the rules of Perfetto's JSON importer."""
    doc = json.loads(text, parse_float=Decimal)
    assert set(doc) == {"traceEvents", "displayTimeUnit", "metadata"}
    assert doc["displayTimeUnit"] == "ns" and isinstance(doc["metadata"], dict)
    last = 0
    stacks: dict[int, list[int]] = {}
    for e in doc["traceEvents"]:
        assert isinstance(e["name"], str) and e["name"], e
        assert e["pid"] == 1 and isinstance(e["tid"], int) and isinstance(e["args"], dict), e
        assert all(isinstance(v, str | bool | int | Decimal) for v in e["args"].values()), e
        if e["ph"] == "M":
            assert e["name"] in PERFETTO_METADATA_EVENTS and "ts" not in e, e
            continue
        ts = _ns(e["ts"])
        assert ts >= last, f"not in time order: {e}"
        last = ts
        if e["ph"] == "X":
            end = ts + _ns(e["dur"])
            stack = stacks.setdefault(e["tid"], [])
            while stack and stack[-1] <= ts:
                stack.pop()  # ended before this one starts
            assert not stack or end <= stack[-1], f"partial overlap: {e}"
            stack.append(end)
        elif e["ph"] == "i":
            assert e["s"] == "p", e
        elif e["ph"] == "C":
            assert all(isinstance(v, int | Decimal) for v in e["args"].values()), e
        else:
            raise AssertionError(f"unexpected ph: {e}")
    return doc


def _damaged_copy(src: Path, dst: Path, record: int) -> Path:
    """A copy with one payload byte of record ``record`` (1-based) flipped."""
    data = bytearray(src.read_bytes())
    meta_len = int.from_bytes(data[16:20], "little")
    data[24 + meta_len + (record - 1) * RECORD_SIZE + 8 + 100] ^= 0x40
    dst.write_bytes(bytes(data))
    return dst


def test_export_perfetto_reconstructs_the_call_tree(nested, tt_exe, tmp_path):
    path, summary = nested
    out = tmp_path / "nested.json"
    r = _export(tt_exe, path, "-o", out)
    assert r.returncode == 0, r.stderr
    assert f"{summary['packets']} packets -> {out} (perfetto: 2 steps, 16 layer slices" in r.stderr
    doc = _perfetto(out.read_text(encoding="utf-8"))
    events = doc["traceEvents"]
    steps = [e for e in events if e["ph"] == "X" and e["cat"] == "step"]
    assert [(e["name"], e["tid"], e["args"]["token"]) for e in steps] == [
        ("prefill step", 11, 0),
        ("decode step", 12, 1),
    ]
    for step in steps:
        t = step["args"]["token"]
        scale = t + 1
        assert _ns(step["dur"]) == NESTED_LATENCY * scale
        assert step["args"]["latency_ns"] == NESTED_LATENCY * scale
        assert step["args"]["dur_from"] == "latency" and step["args"]["layer_calls"] == len(NESTED)
        assert step["args"]["n_tokens"] == (7 if t == 0 else 1)
        start = _ns(step["ts"])
        layers = {
            e["name"]: e
            for e in events
            if e["ph"] == "X" and e["cat"] != "step" and e["args"]["token"] == t
        }
        assert set(layers) == set(NESTED_START)
        for name, depth, incl, excl in NESTED:
            e = layers[name]
            assert _ns(e["ts"]) - start == NESTED_START[name] * scale, name
            assert _ns(e["dur"]) == incl * scale, name
            assert e["args"]["depth"] == depth and e["args"]["exclusive_ns"] == excl * scale
            assert e["tid"] == step["tid"] and "clipped" not in e["args"]
    assert _ns(steps[1]["ts"]) >= _ns(steps[0]["ts"]) + _ns(steps[0]["dur"])
    kinds = {e["name"]: e["cat"] for e in events if e["ph"] == "X"}
    assert kinds["model.layers.0"] == "block" and kinds["model.layers.0.self_attn"] == "attention"
    assert kinds["model.layers.1.mlp"] == "mlp" and kinds["lm_head"] == "lm_head"
    names = {(e["name"], e["tid"]): e["args"] for e in events if e["ph"] == "M"}
    assert names[("process_name", 1)]["name"].startswith("pytest/nested-model (bf16")
    assert names[("thread_name", 11)] == {"name": "prefill"}
    assert names[("thread_name", 12)] == {"name": "decode"}
    assert names[("thread_sort_index", 11)] == {"sort_index": 1}
    counters = [e for e in events if e["ph"] == "C"]
    assert [c["args"] for c in counters] == [
        {"prefill": Decimal("0.025")},
        {"decode": Decimal("0.05")},
    ]
    m = doc["metadata"]
    assert (
        m["tensortrace_format"] == "tensortrace-perfetto" and m["tensortrace_format_version"] == 1
    )
    assert m["model"] == "pytest/nested-model" and m["backend"] == "pytest" and m["seed"] == "5"
    assert m["source"] == "nested.ttrc" and m["packets"] == summary["packets"]
    assert (m["steps"], m["layer_calls"], m["clipped"], m["orphans"]) == (2, 16, 0, 0)
    assert m["manifest"]["model_id"] == "pytest/nested-model"


def test_export_perfetto_marks_anomalies(runs, tt_exe, tmp_path):
    """The NaN sample of lm_head at token 2 (its sketch's nan_count) becomes an instant event."""
    for flags in ((), ("--no-detect",)):
        out = tmp_path / f"nan{len(flags)}.json"
        r = _export(tt_exe, runs["paths"]["nan"], "-o", out, *flags)
        assert r.returncode == 0, r.stderr
        doc = _perfetto(out.read_text(encoding="utf-8"))
        marks = [e for e in doc["traceEvents"] if e["ph"] == "i"]
        assert [(e["name"], e["args"]["layer"], e["args"]["packet"]) for e in marks] == [
            ("anomaly: nan", "lm_head", "activation_sketch")
        ]
        mark = marks[0]
        assert mark["args"]["token"] == 2 and mark["args"]["nan_count"] == 1 and mark["tid"] == 12
        lm = [
            e
            for e in doc["traceEvents"]
            if e["ph"] == "X" and e["name"] == "lm_head" and e["args"]["token"] == 2
        ]
        assert len(lm) == 1 and mark["ts"] == lm[0]["ts"]
        assert doc["metadata"]["anomalies"] == 1
        detector = doc["metadata"]["anomaly_detector"]
        assert detector.startswith("producer bits only" if flags else "producer bits + adaptive")


def test_export_jsonl_csv_and_stdout(runs, tt_exe, tmp_path):
    a = runs["paths"]["a"]
    packets = runs["summaries"]["a"]["packets"]
    r = _export(tt_exe, a, "--format", "jsonl", "-o", tmp_path / "a.jsonl")
    assert r.returncode == 0 and f"{packets} packets -> " in r.stderr, r.stderr
    lines = (tmp_path / "a.jsonl").read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])
    assert header["type"] == "header" and header["format"] == "tensortrace-jsonl"
    assert header["manifest"]["model_id"] == "pytest/diff-model"
    objs = [json.loads(x) for x in lines[1:]]
    assert len(objs) == packets
    assert Counter(o["type"] for o in objs) == {
        "session_meta": 1,
        "layer_stats": 12,
        "activation_sketch": 12,
        "token_boundary": 4,
    }
    sk = next(o for o in objs if o["type"] == "activation_sketch" and o["layer"] == "lm_head")
    assert array("f", sk["sketch"]["values"]) == runs["a"][("lm_head", sk["token"])]

    r = _export(tt_exe, a, "--format", "csv", "-o", tmp_path / "a.csv")
    assert r.returncode == 0, r.stderr
    with open(tmp_path / "a.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert len(rows) == packets + 1 and all(len(row) == len(rows[0]) for row in rows)

    to_file = tmp_path / "a.json"
    assert _export(tt_exe, a, "-o", to_file, "-q").returncode == 0
    r = _export(tt_exe, a, "-o", "-", "-q")
    assert r.returncode == 0 and r.stderr == ""
    assert r.stdout == to_file.read_text(encoding="utf-8")  # deterministic

    shm = Path(f"/dev/shm/tensortrace-export-test-{os.getpid()}.json")
    try:
        assert _export(tt_exe, a, "-o", shm, "-q").returncode == 0
        assert shm.stat().st_mode & 0o777 == 0o600
    finally:
        shm.unlink(missing_ok=True)

    copy = tmp_path / "copy.ttrc"
    shutil.copyfile(a, copy)
    assert _export(tt_exe, copy, "-q").returncode == 0
    _perfetto((tmp_path / "copy.perfetto.json").read_text(encoding="utf-8"))  # default name


def test_export_jsonl_is_strict_json_with_nan(runs, tt_exe, tmp_path):
    """``tensortrace export --format jsonl`` of the run with one NaN sketch value is RFC 8259
    JSON: that value is null and the others are exact (the CLI path of the JSONL NaN rule)."""

    def reject(name: str):
        raise ValueError(f"non-RFC 8259 constant {name}")

    out = tmp_path / "nan.jsonl"
    r = _export(tt_exe, runs["paths"]["nan"], "--format", "jsonl", "-o", out)
    assert r.returncode == 0, r.stderr
    lines = out.read_text(encoding="utf-8").splitlines()
    objs = [json.loads(line, parse_constant=reject) for line in lines]
    assert len(objs) == 1 + runs["summaries"]["nan"]["packets"]
    sk = next(
        o
        for o in objs[1:]
        if o["type"] == "activation_sketch" and o["layer"] == "lm_head" and o["token"] == 2
    )
    want = list(runs["b"][("lm_head", 2)])
    got = sk["sketch"]["values"]
    assert got[5] is None and sk["sketch"]["nan_count"] == 1
    assert array("f", got[:5] + got[6:]) == array("f", want[:5] + want[6:])


def test_export_refuses_bad_input(runs, tt_exe, tmp_path):
    a = runs["paths"]["a"]
    usage = (
        (),
        ("--format", "xml", a),
        (a, a),
        ("--format", "jsonl", "--no-detect", a),
        ("--format", "csv", "--drift-window", "8", a),
        ("--bogus", a),
        (a, "-o"),
        (a, "-o", ""),
    )
    for args in usage:
        r = _export(tt_exe, *args)
        assert r.returncode == 2 and "tensortrace export:" in r.stderr, (args, r.stderr)
    assert _export(tt_exe, "--help").returncode == 0

    r = _export(tt_exe, tmp_path / "missing.ttrc")
    assert r.returncode == 2 and "missing.ttrc" in r.stderr
    text = tmp_path / "text.ttrc"
    text.write_text("not a recording\n" * 10)
    r = _export(tt_exe, text)
    assert r.returncode == 2 and "bad magic" in r.stderr

    out = tmp_path / "kept.json"
    out.write_text("keep")
    r = _export(tt_exe, a, "-o", out)
    assert r.returncode == 2 and "exists (use --force" in r.stderr and out.read_text() == "keep"
    assert _export(tt_exe, a, "-o", out, "--force", "-q").returncode == 0
    _perfetto(out.read_text(encoding="utf-8"))
    size = a.stat().st_size
    r = _export(tt_exe, a, "-o", a, "--force")
    assert r.returncode == 2 and "is the recording itself" in r.stderr and a.stat().st_size == size

    damaged = _damaged_copy(a, tmp_path / "damaged.ttrc", 3)
    r = _export(tt_exe, damaged, "-o", tmp_path / "damaged.json")
    assert r.returncode == 1, r.stderr
    assert "record 3" in r.stderr and "holds the 2 packets before it" in r.stderr
    doc = _perfetto((tmp_path / "damaged.json").read_text(encoding="utf-8"))
    assert doc["metadata"]["packets"] == 2
    cut = tmp_path / "cut.ttrc"
    cut.write_bytes(a.read_bytes()[: a.stat().st_size - RECORD_SIZE // 2])
    r = _export(tt_exe, cut, "--format", "jsonl", "-o", tmp_path / "cut.jsonl")
    assert r.returncode == 1 and "truncated" in r.stderr, r.stderr
    lines = (tmp_path / "cut.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == runs["summaries"]["a"]["packets"]  # the header + all but the cut record


def test_export_parquet(runs, tt_exe, tmp_path):
    pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    a = runs["paths"]["a"]
    packets = runs["summaries"]["a"]["packets"]
    out = tmp_path / "a.parquet"
    r = _py("export-parquet", a, "-o", out, "--tensortrace", tt_exe)
    assert r.returncode == 0, r.stderr
    assert f"{packets} packets -> {out}" in r.stderr
    table = pq.read_table(out)
    assert table.num_rows == packets
    meta = table.schema.metadata
    assert meta[b"tensortrace.format"] == b"tensortrace-parquet"
    assert meta[b"tensortrace.source"] == b"a.ttrc"
    assert json.loads(meta[b"tensortrace.manifest"])["model_id"] == "pytest/diff-model"
    rows = table.to_pylist()
    assert Counter(row["type"] for row in rows) == {
        "session_meta": 1,
        "layer_stats": 12,
        "activation_sketch": 12,
        "token_boundary": 4,
    }
    sk = next(
        row
        for row in rows
        if row["type"] == "activation_sketch" and row["layer"] == "lm_head" and row["token"] == 1
    )
    assert array("f", sk["sketch_values"]) == runs["a"][("lm_head", 1)]
    assert (sk["sketch_stride"], sk["sketch_count"], sk["numel"]) == (4, VALUES, 4 * VALUES)
    st = next(
        row
        for row in rows
        if row["type"] == "layer_stats"
        and row["layer"] == "model.layers.0.mlp"
        and row["token"] == 3
    )
    assert (st["rms"], st["mean"], st["inclusive_ns"], st["phase"]) == (1.75, 0.5, 1000, "decode")
    assert all(row["latency_ns"] is not None for row in rows if row["type"] == "token_boundary")
    meta_row = next(row for row in rows if row["type"] == "session_meta")
    assert meta_row["model"] == "pytest/diff-model" and meta_row["seed"] == 11

    # The same table from JSONL (no binary needed), and the binary found next to the library.
    jl = tmp_path / "a.jsonl"
    assert _export(tt_exe, a, "--format", "jsonl", "-o", jl, "-q").returncode == 0
    r = _py("export-parquet", jl, "-o", tmp_path / "a2.parquet", "-q")
    assert r.returncode == 0 and r.stderr == "", r.stderr
    assert pq.read_table(tmp_path / "a2.parquet").to_pylist() == rows
    r = _py("export-parquet", runs["paths"]["nan"], "-o", tmp_path / "nan.parquet")
    assert r.returncode == 0, r.stderr
    nan_rows = pq.read_table(tmp_path / "nan.parquet").to_pylist()
    sk = next(
        row
        for row in nan_rows
        if row["type"] == "activation_sketch" and row["layer"] == "lm_head" and row["token"] == 2
    )
    assert sk["sketch_values"][5] is None and sk["nan_count"] == 1 and "nan" in sk["anomalies"]

    shm = Path(f"/dev/shm/tensortrace-parquet-test-{os.getpid()}.parquet")
    try:
        assert _py("export-parquet", a, "-o", shm, "-q").returncode == 0
        assert shm.stat().st_mode & 0o777 == 0o600
    finally:
        shm.unlink(missing_ok=True)

    r = _py("export-parquet", a, "-o", out)
    assert r.returncode == 2 and "exists (use --force" in r.stderr
    assert _py("export-parquet", a, "-o", out, "--force", "-q").returncode == 0
    damaged = _damaged_copy(a, tmp_path / "damaged.ttrc", 3)
    r = _py("export-parquet", damaged, "-o", tmp_path / "damaged.parquet")
    assert r.returncode == 1 and "record 3" in r.stderr, r.stderr
    assert pq.read_table(tmp_path / "damaged.parquet").num_rows == 2
    text = tmp_path / "text.bin"
    text.write_bytes(b"\x00binary")
    r = _py("export-parquet", text)
    assert r.returncode == 2 and "neither a .ttrc recording" in r.stderr
