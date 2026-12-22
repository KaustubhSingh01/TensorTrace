"""Cross-language contract (audit C1, C2, M6).

Packets published from Python through the C ABI of ``libtensortrace_hook.so`` are read back by
the production C++ ``ShmReader`` (``tt_ring_dump``) and must match field for field and bit for
bit: every float is compared as its IEEE-754 pattern, names and tags as all of their bytes and
data[] word by word. Python never parses the wire format; the classifier and the sparsity
epsilon come from the C library.
"""

from __future__ import annotations

import ast
import ctypes
import inspect
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

import pytest
from conftest import REPO, ring_name
from ringdump import Dump, dump_ring, from_bits, parse_events, read_packets, shm_path
from tensortrace import _ffi as F

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="TensorTrace rings are POSIX shared memory (Linux)"
)

HEADER = REPO / "include" / "tensortrace" / "c_api.h"
U32 = (1 << 32) - 1

ZERO_FIELDS: dict[str, object] = {
    "inclusive_ns": 0,
    "exclusive_ns": 0,
    "token_index": 0,
    "numel": 0,
    "aux_u64": 0,
    "shape": [0] * 8,
    "mean": 0,
    "stddev": 0,
    "rms": 0,
    "min_val": 0,
    "max_val": 0,
    "abs_max": 0,
    "sparsity": 0,
    "kurtosis": 0,
    "attn_entropy": 0,
    "attn_max": 0,
    "attn_sink_mass": 0,
    "aux_f32": 0,
    "sample_count": 0,
    "nan_count": 0,
    "inf_count": 0,
    "anomaly_mask": 0,
    "stats_valid": 0,
    "layer_index": 0,
    "depth": 0,
    "attn_head_idx": 0,
    "attn_total_heads": 0,
    "data_count": 0,
    "packet_type": 0,
    "layer_kind": 0,
    "device_kind": 0,
    "device_index": 0,
    "phase": 0,
    "dtype": 0,
    "shape_ndim": 0,
    "attn_rows": 0,
    "attn_cols": 0,
    "flags": 0,
    "reserved0": 0,
    "layer_name_hex": "00" * F.MAX_LAYER_NAME,
    "extra_tag_hex": "00" * F.MAX_EXTRA_TAG,
    "data_nz": [],
}
PER_PACKET = {"packet_id", "producer_epoch", "t_mono_ns", "t_real_ns"}
FLOAT_FIELDS = (
    "mean",
    "stddev",
    "rms",
    "min_val",
    "max_val",
    "abs_max",
    "sparsity",
    "kurtosis",
    "attn_entropy",
    "attn_max",
    "attn_sink_mass",
)


# --------------------------------------------------------------------------------------------
# Expected packets (the documented contract, computed independently of the C++ reader)
# --------------------------------------------------------------------------------------------
def raw(text: str | bytes | None) -> bytes:
    if text is None:
        return b""
    return text.encode("utf-8") if isinstance(text, str) else text


def cut_utf8(data: bytes, cap: int) -> tuple[bytes, bool]:
    """c_api.h: names are cut to cap - 1 bytes on a UTF-8 code-point boundary."""
    if len(data) <= cap - 1:
        return data, False
    n = cap - 1
    while n > 0 and (data[n] & 0xC0) == 0x80:
        n -= 1
    return data[:n], True


def hexpad(data: bytes, size: int) -> str:
    return (data + b"\0" * (size - len(data))).hex()


def word_bits(arr: ctypes.Array) -> list[int]:
    """Bit patterns of a ctypes float array (exactly the floats the C library reads)."""
    return list((ctypes.c_uint32 * len(arr)).from_buffer(arr))


def tile_nz(arr: ctypes.Array, rows: int, cols: int, stride: int) -> list[list[int]]:
    bits = word_bits(arr)
    out = []
    for r in range(rows):
        for c in range(cols):
            b = bits[r * stride + c]
            if b:
                out.append([r * F.MAX_ATTN_DIM + c, b])
    return sorted(out)


def bytes_nz(data: bytes) -> list[list[int]]:
    padded = data + b"\0" * (-len(data) % 4)
    words = [int.from_bytes(padded[i : i + 4], "little") for i in range(0, len(padded), 4)]
    return [[i, w] for i, w in enumerate(words) if w]


@dataclass
class Expected:
    fields: dict[str, object]
    mono: tuple[int, int]
    real: tuple[int, int]
    inclusive: tuple[int, int] | None = None  # measured latency range (TokenBoundary)
    check_data: bool = True


class Recorder:
    """Publishes through the library and records what the reader must see."""

    def __init__(self, lib: F.Library) -> None:
        self.lib = lib
        self.expected: list[Expected] = []
        self.cur: tuple[int, int] | None = None  # (token, phase) of begin_token
        self.begin_mono: tuple[int, int] = (0, 0)

    # ---- helpers -------------------------------------------------------------------------------
    def _base(self, name: str | bytes, cap_name: int = F.MAX_LAYER_NAME) -> tuple[dict, int]:
        f = dict(ZERO_FIELDS)
        cut, truncated = cut_utf8(raw(name), cap_name)
        f["layer_name_hex"] = hexpad(cut, F.MAX_LAYER_NAME)
        return f, (F.FLAG_NAME_TRUNCATED if truncated else 0)

    def _phase(self, phase: int) -> int:
        if phase == F.PHASE_CURRENT:
            assert self.cur is not None, "PHASE_CURRENT needs begin_token() in this recorder"
            return self.cur[1]
        return phase if phase <= F.PHASE_DECODE else F.PHASE_UNKNOWN

    def _token(self, token: int) -> int:
        if token == F.TOKEN_CURRENT:
            assert self.cur is not None, "TOKEN_CURRENT needs begin_token() in this recorder"
            return self.cur[0]
        return token

    def _index(self, name: str | bytes, index: int) -> int:
        return self.lib.layer_index_from_name(name) if index == F.LAYER_INDEX_AUTO else index

    def _publish(self, call, fields: dict, *, inclusive=None, check_data=True) -> None:
        m0, r0 = time.monotonic_ns(), time.time_ns()
        call()
        m1, r1 = time.monotonic_ns(), time.time_ns()
        self.expected.append(Expected(fields, (m0, m1), (r0, r1), inclusive, check_data))

    # ---- packet kinds --------------------------------------------------------------------------
    def layer(self, name: str | bytes, **kw: object) -> None:
        stats = F.layer_stats(name, **kw)  # the exact struct the library will read
        f, flags = self._base(name)
        tag_cut, tag_truncated = cut_utf8(raw(kw.get("extra_tag")), F.MAX_EXTRA_TAG)
        f["extra_tag_hex"] = hexpad(tag_cut, F.MAX_EXTRA_TAG)
        if tag_truncated:
            flags |= F.FLAG_TAG_TRUNCATED
        f["packet_type"] = F.PKT_LAYER_STATS
        f["layer_index"] = self._index(name, kw.get("layer_index", F.LAYER_INDEX_AUTO))
        kind = kw.get("layer_kind", F.KIND_AUTO)
        if kind == F.KIND_AUTO:
            f["layer_kind"] = self.lib.classify_layer_name(name)
        else:
            f["layer_kind"] = kind if kind < F.KIND_COUNT else F.KIND_UNKNOWN
        device = kw.get("device_kind", F.DEV_CPU)
        f["device_kind"] = device if device <= F.DEV_OTHER else F.DEV_OTHER
        f["device_index"] = min(kw.get("device_index", 0), 0xFF)
        f["dtype"] = min(kw.get("dtype", F.DTYPE_F32), 0xFF)
        f["phase"] = self._phase(kw.get("phase", F.PHASE_CURRENT))
        f["token_index"] = self._token(kw.get("token_index", F.TOKEN_CURRENT))
        shape = [int(d) for d in kw.get("shape", ())]
        if len(shape) > F.MAX_SHAPE_DIMS:
            flags |= F.FLAG_SHAPE_TRUNCATED
        ndim = min(len(shape), F.MAX_SHAPE_DIMS)
        f["shape_ndim"] = ndim
        f["shape"] = shape[:ndim] + [0] * (F.MAX_SHAPE_DIMS - ndim)
        for key in ("numel", "inclusive_ns", "exclusive_ns", "depth"):
            f[key] = kw.get(key, 0)
        for key in ("sample_count", "nan_count", "inf_count"):
            f[key] = kw.get(key, 0)
        for key in FLOAT_FIELDS:
            f[key] = F.float32_bits(kw.get(key, 0.0))
        f["attn_head_idx"] = min(kw.get("attn_head_idx", 0), 0xFFFF)
        f["attn_total_heads"] = min(kw.get("attn_total_heads", 0), 0xFFFF)
        valid = kw.get("stats_valid", 0) & F.STATS_ALL_MASK & ~F.STATS_ATTN_TILE
        check_data = True
        if kw.get("attn") is not None:
            rows, cols = kw["attn_rows"], kw["attn_cols"]
            stride = kw.get("attn_row_stride") or cols
            valid |= F.STATS_ATTN_TILE
            f["attn_rows"], f["attn_cols"] = min(rows, 32), min(cols, 32)
            f["aux_u64"] = (rows << 32) | cols
            if rows > 32 or cols > 32:
                flags |= F.FLAG_ATTN_DOWNSAMPLED
                check_data = False
            else:
                f["data_nz"] = tile_nz(stats._keepalive, rows, cols, stride)
        f["stats_valid"] = valid
        mask = kw.get("anomaly_mask", 0) & F.ANOM_ALL_MASK
        if f["nan_count"]:
            mask |= F.ANOM_NAN
        if f["inf_count"]:
            mask |= F.ANOM_INF
        f["anomaly_mask"] = mask
        f["flags"] = flags
        self._publish(lambda: self.lib.publish_layer_stats(stats), f, check_data=check_data)

    def attn(self, name: str | bytes, data: object, rows: int, cols: int, **kw: object) -> None:
        arr = F.float_array(data)
        stride = kw.get("row_stride") or cols
        f, flags = self._base(name)
        f["packet_type"] = F.PKT_ATTN_HEAD
        f["layer_index"] = self._index(name, kw.get("layer_index", F.LAYER_INDEX_AUTO))
        f["layer_kind"] = self.lib.classify_layer_name(name)
        f["phase"] = self._phase(kw.get("phase", F.PHASE_CURRENT))
        f["token_index"] = self._token(kw.get("token_index", F.TOKEN_CURRENT))
        f["attn_head_idx"] = min(kw.get("head_idx", 0), 0xFFFF)
        f["attn_total_heads"] = min(kw.get("total_heads", 1), 0xFFFF)
        f["attn_entropy"] = F.float32_bits(kw.get("entropy", 0.0))
        f["attn_max"] = F.float32_bits(kw.get("max_weight", 0.0))
        f["attn_sink_mass"] = F.float32_bits(kw.get("sink_mass", 0.0))
        f["attn_rows"], f["attn_cols"] = min(rows, 32), min(cols, 32)
        q, k = kw.get("q_len", 0) or rows, kw.get("k_len", 0) or cols
        f["aux_u64"] = (q << 32) | k
        f["stats_valid"] = F.STATS_ATTN_TILE | F.STATS_ATTN_METRICS
        f["anomaly_mask"] = kw.get("anomaly_mask", 0) & F.ANOM_ALL_MASK
        check_data = rows <= 32 and cols <= 32
        if check_data:
            f["data_nz"] = tile_nz(arr, rows, cols, stride)
        if not check_data or q > rows or k > cols:  # a tile smaller than its declared source
            flags |= F.FLAG_ATTN_DOWNSAMPLED
        f["flags"] = flags
        self._publish(
            lambda: self.lib.publish_attn_tile(name, arr, rows, cols, **kw),
            f,
            check_data=check_data,
        )

    def sketch(self, name: str | bytes, values: object, **kw: object) -> None:
        arr = F.float_array(values)
        f, flags = self._base(name)
        f["packet_type"] = F.PKT_ACTIVATION_SKETCH
        f["layer_index"] = self._index(name, kw.get("layer_index", F.LAYER_INDEX_AUTO))
        f["layer_kind"] = self.lib.classify_layer_name(name)
        f["phase"] = self._phase(kw.get("phase", F.PHASE_CURRENT))
        f["token_index"] = self._token(kw.get("token_index", F.TOKEN_CURRENT))
        f["dtype"] = min(kw.get("dtype", F.DTYPE_F32), 0xFF)
        f["numel"] = kw.get("numel", 0)
        f["aux_u64"] = kw.get("stride", 1)
        f["data_count"] = f["sample_count"] = len(arr)
        bits = word_bits(arr)
        f["data_nz"] = [[i, b] for i, b in enumerate(bits) if b]
        f["nan_count"] = sum(1 for v in arr if math.isnan(v))
        f["inf_count"] = sum(1 for v in arr if math.isinf(v))
        f["anomaly_mask"] = (F.ANOM_NAN if f["nan_count"] else 0) | (
            F.ANOM_INF if f["inf_count"] else 0
        )
        f["flags"] = flags
        self._publish(lambda: self.lib.publish_sketch(name, arr, **kw), f)

    def meta(self, model_id: str | bytes, manifest: str | None = None, **kw: object) -> None:
        f, flags = self._base(model_id)
        tag_cut, tag_truncated = cut_utf8(raw(kw.get("dtype_tag")), F.MAX_EXTRA_TAG)
        f["extra_tag_hex"] = hexpad(tag_cut, F.MAX_EXTRA_TAG)
        if tag_truncated:
            flags |= F.FLAG_TAG_TRUNCATED
        f["packet_type"] = F.PKT_SESSION_META
        f["layer_index"] = min(kw.get("n_layers", 0), (1 << 31) - 1)
        f["layer_kind"] = F.KIND_MODEL
        device = kw.get("device_kind", F.DEV_CPU)
        f["device_kind"] = device if device <= F.DEV_OTHER else F.DEV_OTHER
        seed = kw.get("seed", 0)
        f["sample_count"] = seed & U32
        f["aux_u64"] = seed
        manifest_bytes = raw(manifest)
        f["data_count"] = len(manifest_bytes)
        f["data_nz"] = bytes_nz(manifest_bytes)
        f["flags"] = flags
        self._publish(lambda: self.lib.publish_session_meta(model_id, manifest=manifest, **kw), f)

    def begin_token(self, token: int, phase: int) -> None:
        m0 = time.monotonic_ns()
        self.lib.begin_token(token, phase)
        self.begin_mono = (m0, time.monotonic_ns())
        self.cur = (token, phase if phase <= F.PHASE_DECODE else F.PHASE_UNKNOWN)

    def end_token(
        self,
        token: int,
        phase: int,
        n_tokens: int = 1,
        override_ns: int = 0,
        *,
        gpu_timed: bool = False,
    ) -> None:
        f, _ = self._base("token")
        f["packet_type"] = F.PKT_TOKEN_BOUNDARY
        f["stats_valid"] = F.STATS_GPU_TIMED if gpu_timed else 0
        f["layer_index"] = -1
        f["token_index"] = self._token(token)
        f["phase"] = self._phase(phase)
        f["sample_count"] = n_tokens
        inclusive = None
        if override_ns:
            f["inclusive_ns"] = override_ns
        else:
            del f["inclusive_ns"]  # measured: checked against a range instead
            b0, b1 = self.begin_mono
            inclusive = (b0, b1)
        self._publish(
            lambda: self.lib.end_token(token, phase, n_tokens, override_ns, gpu_timed=gpu_timed),
            f,
            inclusive=inclusive,
        )


# --------------------------------------------------------------------------------------------
# Reading back with the C++ ShmReader
# --------------------------------------------------------------------------------------------
def assert_packet(got: dict, exp: Expected, packet_id: int, epoch: int) -> None:
    assert set(got) == set(ZERO_FIELDS) | PER_PACKET, "dump fields changed: update the test"
    assert got["packet_id"] == packet_id
    assert got["producer_epoch"] == epoch
    assert exp.mono[0] <= got["t_mono_ns"] <= exp.mono[1], "t_mono_ns is CLOCK_MONOTONIC at publish"
    # CLOCK_REALTIME may be stepped by time sync: allow 5 s around the bracket.
    assert exp.real[0] - 5 * 10**9 <= got["t_real_ns"] <= exp.real[1] + 5 * 10**9
    actual = {k: v for k, v in got.items() if k not in PER_PACKET}
    expected = dict(exp.fields)
    if exp.inclusive is not None:
        b0, b1 = exp.inclusive
        latency = actual.pop("inclusive_ns")
        assert max(0, exp.mono[0] - b1) <= latency <= exp.mono[1] - b0
    if not exp.check_data:
        actual.pop("data_nz")
        expected.pop("data_nz")
    mismatched = {k: (actual.get(k), expected.get(k)) for k in actual if actual[k] != expected[k]}
    assert mismatched == {}, f"packet {packet_id}: field: (reader, expected)"


def assert_clean(dump: Dump, read: int, dropped: int = 0) -> None:
    assert dump.returncode == 0, (dump.events, dump.stderr)
    s = dump.summary
    assert s["event"] == "done"
    assert (s["read"], s["dropped"], s["corrupt"], s["sanitized"]) == (read, dropped, 0, 0), s
    assert len(dump.packets) == read


def tile(rows: int, cols: int, *, causal: bool, sharpness: float = 1.0) -> list[float]:
    """Row-normalised attention weights; causal rows only attend to keys <= their position."""
    out: list[float] = []
    offset = cols - rows
    for r in range(rows):
        n = (r + offset + 1) if causal else cols
        weights = [(1.0 + c + r) ** -sharpness if c < n else 0.0 for c in range(cols)]
        total = sum(weights)
        out.extend(w / total for w in weights)
    return out


# --------------------------------------------------------------------------------------------
# ABI mirror
# --------------------------------------------------------------------------------------------
def header_text() -> str:
    text = HEADER.read_text()
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def header_structs(text: str) -> dict[str, list[str]]:
    structs: dict[str, list[str]] = {}
    for m in re.finditer(r"typedef\s+struct\s+(\w+)\s*\{(.*?)\}\s*(\w+)\s*;", text, flags=re.S):
        fields: list[str] = []
        for decl in m.group(2).split(";"):
            decl = " ".join(decl.split())
            if not decl:
                continue
            declarators = re.match(r"^(?:const )?\w+\s*\**\s*(.*)$", decl)
            assert declarators is not None, decl
            for d in declarators.group(1).split(","):
                ident = re.match(r"\**\s*(\w+)", d.strip())
                assert ident is not None, d
                fields.append(ident.group(1))
        structs[m.group(1)] = fields
    return structs


def test_binding_mirrors_every_struct_field_constant_and_function(ffi):
    text = header_text()
    structs = header_structs(text)
    assert set(structs) == set(F.C_STRUCTS)
    for c_name, py_struct in F.C_STRUCTS.items():
        py_fields = [name for name, _ in py_struct._fields_]
        assert py_fields == structs[c_name], c_name
        assert ffi.struct_size(c_name) == ctypes.sizeof(py_struct), c_name
        for name in py_fields:
            assert ffi.field_offset(c_name, name) == getattr(py_struct, name).offset, name
    defines = set(re.findall(r"^\s*#define\s+(TTRC_\w+)", text, flags=re.M))
    assert defines - {"TTRC_API", "TTRC_SPARSITY_EPS"} == set(F.MIRRORED_CONSTANTS)
    for c_name, value in F.MIRRORED_CONSTANTS.items():
        assert ffi.constant(c_name) is not None, c_name
        assert ffi.constant(c_name) & ((1 << 64) - 1) == value & ((1 << 64) - 1), c_name
    assert ffi.constant("TTRC_NOT_A_CONSTANT") is None
    settable = {n for n, _ in F.LayerStats._fields_} - {"struct_size", "abi_version", "shape_ndim"}
    params = set(inspect.signature(F.layer_stats).parameters)
    assert params == settable, "layer_stats() can set every ttrc_layer_stats field"
    functions = set(re.findall(r"TTRC_API\s+[\w\s\*]+?\b(ttrc_\w+)\s*\(", text))
    assert functions == set(F._PROTOTYPES), "every exported C function has a ctypes prototype"
    assert len(functions) == 26  # 25 + ttrc_end_token_ex (P2.3)


def test_sparsity_eps_and_classifier_live_only_in_the_c_library(ffi):
    assert ffi.sparsity_eps() == ctypes.c_float(1e-6).value
    cases = {
        "model.embed_tokens": F.KIND_EMBEDDING,
        "model.layers.3.self_attn": F.KIND_ATTENTION,
        "model.layers.3.self_attn.q_proj": F.KIND_LINEAR,
        "model.layers.3.mlp": F.KIND_MLP,
        "model.layers.3.post_attention_layernorm": F.KIND_NORM,
        "model.layers.3": F.KIND_BLOCK,
        "lm_head": F.KIND_LM_HEAD,
        "attn_norm-5": F.KIND_NORM,
        "ffn_out-5": F.KIND_MLP,
        "kq_soft_max-5": F.KIND_ATTENTION,
        "result_output": F.KIND_LM_HEAD,
    }
    assert {n: ffi.classify_layer_name(n) for n in cases} == cases
    assert ffi.layer_index_from_name("model.layers.12.mlp") == 12
    assert ffi.layer_index_from_name("attn_norm-31") == 31
    assert ffi.layer_index_from_name("lm_head") == -1
    # C1: no second copy of the wire format or the classifier anywhere in the package.
    assert not (REPO / "scripts" / "torch_hook.py").exists()
    for source in (REPO / "python" / "tensortrace").glob("*.py"):
        text = source.read_text()
        for forbidden in ("struct.Struct", "import struct", "import mmap", "/dev/shm", "_PKT"):
            assert forbidden not in text, f"{source.name} contains {forbidden!r}"
        for node in ast.walk(ast.parse(text)):  # a classifier may only delegate to C
            if isinstance(node, ast.FunctionDef) and "classif" in node.name:
                assert "ttrc_classify_layer_name" in ast.unparse(node), node.name


# --------------------------------------------------------------------------------------------
# Round trips
# --------------------------------------------------------------------------------------------
def test_every_packet_type_round_trips_bit_exact(producer, ring_dump_exe, tmp_path):
    lib = producer
    name = ring_name("types")
    lib.session_open(capacity=64, shm_name=name)
    assert lib.session_name() == name and lib.session_capacity() == 64
    rec = Recorder(lib)

    manifest = json.dumps({"backend": "pytorch", "prompt_hash": "sha256:0f3a", "note": "état"})
    rec.meta(
        "Qwen/Qwen2.5-0.5B-Instruct",
        manifest=manifest,
        dtype_tag="bf16",
        n_layers=24,
        device_kind=F.DEV_CUDA,
        seed=(1 << 40) + 42,
    )
    # Prefill of 7 tokens: causal 7x7 tile on the block packet plus 3 extra heads.
    rec.begin_token(0, F.PHASE_PREFILL)
    activations = F.float_array([0.25 * ((i * 37) % 23 - 11) for i in range(7 * 896)])
    stats = lib.compute_stats_f32(activations)
    rec.layer(
        "model.layers.0.self_attn",
        shape=(1, 7, 896),
        numel=7 * 896,
        inclusive_ns=41_000,
        exclusive_ns=12_500,
        depth=1,
        device_kind=F.DEV_CUDA,
        device_index=0,
        dtype=F.DTYPE_BF16,
        stats_valid=stats.stats_valid
        | F.STATS_GPU_TIMED
        | F.STATS_EXCLUSIVE_VALID
        | F.STATS_ATTN_METRICS,
        sample_count=stats.sample_count,
        mean=stats.mean,
        stddev=stats.stddev,
        rms=stats.rms,
        min_val=stats.min_val,
        max_val=stats.max_val,
        abs_max=stats.abs_max,
        sparsity=stats.sparsity,
        kurtosis=stats.kurtosis,
        attn=tile(7, 7, causal=True),
        attn_rows=7,
        attn_cols=7,
        attn_head_idx=0,
        attn_total_heads=14,
        attn_entropy=1.25,
        attn_max=0.75,
        attn_sink_mass=0.5,
        extra_tag="bf16",
    )
    for head in (1, 2, 3):
        rec.attn(
            "model.layers.0.self_attn",
            tile(7, 7, causal=True, sharpness=head + 1.0),
            7,
            7,
            head_idx=head,
            total_heads=14,
            entropy=1.0 + head,
            max_weight=0.5,
            sink_mass=0.25 * head,
        )
    rec.end_token(0, F.PHASE_PREFILL, n_tokens=7, override_ns=987_654)
    # Decode step: 1x32 tile (K = 32 keys) on the packet and on an extra head; a sketch.
    rec.begin_token(7, F.PHASE_DECODE)
    rec.layer(
        "model.layers.0.self_attn",
        token_index=F.TOKEN_CURRENT,
        phase=F.PHASE_CURRENT,
        stats_valid=F.STATS_ATTN_METRICS,
        attn=tile(1, 32, causal=True),
        attn_rows=1,
        attn_cols=32,
        attn_total_heads=14,
        attn_entropy=3.0,
        attn_max=0.2,
        attn_sink_mass=0.1,
    )
    rec.attn(
        "model.layers.0.self_attn", tile(1, 32, causal=True), 1, 32, head_idx=5, total_heads=14
    )
    values = [math.sin(i) * 3.0 for i in range(1024)]
    values[0] = 0.0
    rec.sketch("model.layers.0.mlp", values, stride=7, numel=7 * 1024, dtype=F.DTYPE_BF16)
    rec.sketch("model.layers.0.mlp.down_proj", [], stride=1, numel=0)
    rec.layer("model.norm", phase=F.PHASE_DECODE, token_index=7, layer_kind=F.KIND_NORM)
    rec.end_token(7, F.PHASE_DECODE)  # measured latency
    rec.end_token(8, F.PHASE_DECODE, override_ns=55_555, gpu_timed=True)  # device-measured

    dump = dump_ring(ring_dump_exe, name, tmp_path / "types.jsonl")
    assert_clean(dump, read=len(rec.expected))
    epoch = lib.session_epoch()
    assert epoch != 0 and dump.summary["epoch"] == epoch
    assert dump.summary["capacity"] == 64 and dump.summary["producer_pid"] == os.getpid()
    for i, (got, exp) in enumerate(zip(dump.packets, rec.expected, strict=True)):
        assert_packet(got, exp, i + 1, epoch)
    meta = dump.packets[0]
    data = bytearray(4 * F.DATA_ELEMS)
    for index, bits in meta["data_nz"]:
        data[4 * index : 4 * index + 4] = bits.to_bytes(4, "little")
    assert json.loads(bytes(data[: meta["data_count"]]).decode()) == json.loads(manifest)
    assert lib.session_close() and not shm_path(name).exists()


def test_max_length_names_and_tags_are_cut_on_code_point_boundaries(
    producer, ring_dump_exe, tmp_path
):
    lib = producer
    name = ring_name("names")
    lib.session_open(capacity=32, shm_name=name)
    rec = Recorder(lib)
    names = [
        "m" * 95,  # exactly the limit: kept, no flag
        "n" * 96,  # one byte over: cut to 95
        "a" * 94 + "é",  # 2-byte code point would straddle the limit: cut to 94
        "b" * 93 + "€",  # 3-byte: cut to 93
        "c" * 92 + "😀",  # 4-byte: cut to 92
        "model.layers.7.self_attn." + "ü" * 60,  # long multi-byte tail
        "",  # empty name
        "日本語.layers.3.mlp",
    ]
    tags = ["t" * 31, "u" * 32, "v" * 30 + "é", "bf16", "", None, "ü" * 20, "q4_k_m"]
    for i, (layer, tag) in enumerate(zip(names, tags, strict=True)):
        rec.layer(layer, extra_tag=tag, token_index=i, phase=F.PHASE_DECODE, abs_max=float(i))
    dump = dump_ring(ring_dump_exe, name, tmp_path / "names.jsonl")
    assert_clean(dump, read=len(names))
    epoch = lib.session_epoch()
    for i, (got, exp) in enumerate(zip(dump.packets, rec.expected, strict=True)):
        assert_packet(got, exp, i + 1, epoch)
    flags = [p["flags"] for p in dump.packets]
    name_cut = F.FLAG_NAME_TRUNCATED
    tag_cut = F.FLAG_TAG_TRUNCATED
    both = name_cut | tag_cut
    assert flags == [0, both, both, name_cut, name_cut, name_cut, tag_cut, 0]
    lengths = [len(bytes.fromhex(p["layer_name_hex"]).rstrip(b"\0")) for p in dump.packets]
    assert lengths[:5] == [95, 95, 94, 93, 92]
    for p in dump.packets:  # always valid UTF-8 after the cut
        bytes.fromhex(p["layer_name_hex"]).rstrip(b"\0").decode("utf-8")


def test_nan_and_inf_round_trip_bit_exact(producer, ring_dump_exe, tmp_path):
    lib = producer
    name = ring_name("nan")
    lib.session_open(capacity=16, shm_name=name)
    rec = Recorder(lib)
    nan, inf = math.nan, math.inf
    rec.layer(
        "model.layers.2.mlp",
        token_index=3,
        phase=F.PHASE_DECODE,
        stats_valid=F.STATS_BASIC | F.STATS_EXTRAS,
        mean=nan,
        stddev=inf,
        rms=-inf,
        min_val=-inf,
        max_val=inf,
        abs_max=inf,
        sparsity=nan,
        kurtosis=-0.0,
        nan_count=3,
        inf_count=2,
        anomaly_mask=F.ANOM_ABSMAX_Z | (1 << 20),  # unknown bit 20 is dropped by the library
        attn=[nan, inf, -inf, 0.5, -0.0, 1e-45, 3.4028235e38, -1.0],
        attn_rows=2,
        attn_cols=4,
    )
    sketch = [nan, inf, -inf, 0.0, -0.0, 1.0, 1e-40, -3.0e38] * 16
    rec.sketch("model.layers.2.mlp", sketch, token_index=3, phase=F.PHASE_DECODE, stride=2)
    rec.attn(
        "model.layers.2.self_attn",
        [nan, 0.25, inf, 0.75],
        1,
        4,
        token_index=3,
        phase=F.PHASE_DECODE,
        entropy=nan,
        max_weight=inf,
        sink_mass=-inf,
        anomaly_mask=F.ANOM_ATTN_ENTROPY_COLLAPSE,
    )
    dump = dump_ring(ring_dump_exe, name, tmp_path / "nan.jsonl")
    assert_clean(dump, read=3)
    epoch = lib.session_epoch()
    for i, (got, exp) in enumerate(zip(dump.packets, rec.expected, strict=True)):
        assert_packet(got, exp, i + 1, epoch)
    layer, sk, head = dump.packets
    assert layer["anomaly_mask"] == F.ANOM_ABSMAX_Z | F.ANOM_NAN | F.ANOM_INF
    assert layer["mean"] == F.float32_bits(nan) and layer["kurtosis"] == 0x80000000  # -0.0 kept
    assert (sk["nan_count"], sk["inf_count"]) == (16, 32)
    assert sk["anomaly_mask"] == F.ANOM_NAN | F.ANOM_INF
    assert head["anomaly_mask"] == F.ANOM_ATTN_ENTROPY_COLLAPSE


def publish_mixed(rec: Recorder, total: int) -> None:
    """``total`` packets cycling through all five packet types."""
    rec.begin_token(0, F.PHASE_DECODE)
    for i in range(total):
        layer = f"model.layers.{i % 24}.self_attn"
        kind = i % 5
        if kind == 0:
            rec.layer(layer, token_index=i, phase=F.PHASE_DECODE, abs_max=float(i))
        elif kind == 1:
            rec.attn(layer, tile(1, 32, causal=True, sharpness=1.0 + i / 10), 1, 32, token_index=i)
        elif kind == 2:
            rec.sketch(layer, [float(i + j) for j in range(1 + i % 40)], token_index=i)
        elif kind == 3:
            rec.end_token(i, F.PHASE_DECODE, n_tokens=1, override_ns=1000 + i)
        else:
            rec.meta(f"model-{i}", manifest=json.dumps({"i": i}), seed=i)


@pytest.mark.parametrize("reader", ["attached-late", "attached-then-lapped"])
def test_wrap_around_keeps_exactly_the_newest_capacity_packets(
    reader, producer, ring_dump_exe, tmp_path
):
    """The producer laps a 16-slot ring four times. Both readers get exactly the newest 16
    packets, bit-exact. A reader attached late starts at the oldest slot still in the ring
    (packets overwritten before it attached are not its drops); a reader attached before the
    burst counts every overwritten packet it missed as dropped."""
    lib = producer
    name = ring_name("wrap")
    capacity = F.MIN_CAPACITY
    total = capacity * 4 + 5
    lib.session_open(capacity=capacity, shm_name=name)
    rec = Recorder(lib)
    out = tmp_path / "wrap.jsonl"
    if reader == "attached-late":
        publish_mixed(rec, total)
        dump = dump_ring(ring_dump_exe, name, out)
        dropped = 0
    else:
        proc = subprocess.Popen(
            [str(ring_dump_exe), "--name", name, "--out", str(out), "--until", "caught-up"]
            + ["--wait-stdin", "--timeout-ms", "20000"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            attached = json.loads(proc.stdout.readline())
            assert attached["event"] == "attached" and attached["read"] == 0
            publish_mixed(rec, total)  # the attached reader is parked: it gets lapped
            stdout, stderr = proc.communicate("go\n", timeout=60)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
        dump = Dump(proc.returncode, [attached, *parse_events(stdout)], read_packets(out), stderr)
        dropped = total - capacity
    assert_clean(dump, read=capacity, dropped=dropped)
    epoch = lib.session_epoch()
    first = total - capacity
    assert [p["packet_id"] for p in dump.packets] == list(range(first + 1, total + 1))
    for got, exp, packet_id in zip(
        dump.packets, rec.expected[first:], range(first + 1, total + 1), strict=True
    ):
        assert_packet(got, exp, packet_id, epoch)


def test_oversized_tiles_keep_sink_column_first_last_rows_and_source_dims(
    producer, ring_dump_exe, tmp_path
):
    lib = producer
    name = ring_name("downsample")
    lib.session_open(capacity=16, shm_name=name)
    rec = Recorder(lib)
    k = 100
    rising = [1000.0 if c == 0 else float(c) for c in range(k)]  # max of a bin = its last col
    falling = [1000.0 if c == 0 else float(k - c) for c in range(k)]  # = its first column
    decode = {"token_index": 50, "phase": F.PHASE_DECODE}
    rec.attn("model.layers.4.self_attn", rising, 1, k, q_len=1, k_len=k, **decode)
    rec.attn("model.layers.4.self_attn", falling, 1, k, head_idx=1, total_heads=2, **decode)
    rows = 40
    prefill = [
        float(1000 + r) if c == 0 else float(r * k + c) for r in range(rows) for c in range(k)
    ]
    rec.layer(
        "model.layers.4.self_attn",
        token_index=0,
        phase=F.PHASE_PREFILL,
        attn=prefill,
        attn_rows=rows,
        attn_cols=k,
    )
    dump = dump_ring(ring_dump_exe, name, tmp_path / "down.jsonl")
    assert_clean(dump, read=3)
    epoch = lib.session_epoch()
    for i, (got, exp) in enumerate(zip(dump.packets, rec.expected, strict=True)):
        assert_packet(got, exp, i + 1, epoch)  # all fields except data[] (checked below)

    def grid(p: dict) -> list[list[float]]:
        words = {i: b for i, b in p["data_nz"]}
        return [
            [from_bits(words.get(r * 32 + c, 0)) for c in range(p["attn_cols"])]
            for r in range(p["attn_rows"])
        ]

    up, down, pre = (grid(p) for p in dump.packets)
    assert (up[0][0], down[0][0]) == (1000.0, 1000.0), "column 0 (attention sink) kept exactly"
    assert up[0][1:] == sorted(up[0][1:]) and len(set(up[0][1:])) == 31
    assert up[0][31] == float(k - 1), "the last bin ends at the last key"
    assert down[0][1] == float(k - 1), "the first bin starts at key 1"
    assert down[0][1:] == sorted(down[0][1:], reverse=True)
    assert [p["aux_u64"] for p in dump.packets] == [(1 << 32) | k] * 2 + [(rows << 32) | k]
    sink = [row[0] for row in pre]
    assert len(pre) == 32 and sink[0] == 1000.0 and sink[-1] == 1000.0 + rows - 1
    assert sink == sorted(sink) and len(set(sink)) == 32, "rows sampled evenly, first and last kept"


def test_producer_downsampled_tiles_are_flagged_and_kept_bit_exact(
    producer, ring_dump_exe, tmp_path
):
    """A producer that already downsampled a tile (torch_hook does it on the GPU, with the
    library's rule) declares the source dims: the tile is stored as is and flagged."""
    lib = producer
    name = ring_name("predown")
    lib.session_open(capacity=16, shm_name=name)
    rec = Recorder(lib)
    grid = [float(r * 32 + c) / 1024.0 for r in range(32) for c in range(32)]
    row = [1.0 / 32] * 32
    prefill = {"token_index": 0, "phase": F.PHASE_PREFILL}
    rec.attn("model.layers.1.self_attn", grid, 32, 32, q_len=128, k_len=128, **prefill)
    decode = {"phase": F.PHASE_DECODE}
    rec.attn("model.layers.1.self_attn", row, 1, 32, q_len=1, k_len=77, token_index=1, **decode)
    rec.attn("model.layers.1.self_attn", row, 1, 32, q_len=1, k_len=32, token_index=2, **decode)
    dump = dump_ring(ring_dump_exe, name, tmp_path / "predown.jsonl")
    assert_clean(dump, read=3)
    epoch = lib.session_epoch()
    for i, (got, exp) in enumerate(zip(dump.packets, rec.expected, strict=True)):
        assert_packet(got, exp, i + 1, epoch)  # data[] bit exact: nothing was resampled
    flags = [p["flags"] & F.FLAG_ATTN_DOWNSAMPLED for p in dump.packets]
    assert flags == [F.FLAG_ATTN_DOWNSAMPLED, F.FLAG_ATTN_DOWNSAMPLED, 0]
    assert [p["aux_u64"] for p in dump.packets] == [
        (128 << 32) | 128,
        (1 << 32) | 77,
        (1 << 32) | 32,
    ]


def test_cpu_timing_stack_through_the_binding(producer, ring_dump_exe, tmp_path):
    lib = producer
    name = ring_name("timing")
    lib.session_open(capacity=16, shm_name=name)
    lib.begin_token(4, F.PHASE_DECODE)
    lib.layer_begin("model.layers.1")
    lib.layer_begin("model.layers.1.mlp")
    assert lib.timing_depth() == 2
    time.sleep(0.002)
    lib.layer_end("model.layers.1.mlp")
    time.sleep(0.001)
    lib.layer_end("model.layers.1")
    assert lib.timing_depth() == 0
    with pytest.raises(F.TensorTraceError) as err:
        lib.layer_end("never.opened")
    assert err.value.code == F.E_UNMATCHED and err.value.code_name == "TTRC_E_UNMATCHED"
    dump = dump_ring(ring_dump_exe, name, tmp_path / "timing.jsonl")
    assert_clean(dump, read=2)
    inner, outer = dump.packets
    assert (inner["depth"], outer["depth"]) == (1, 0)
    for p in (inner, outer):
        assert p["stats_valid"] & F.STATS_EXCLUSIVE_VALID
        assert (p["token_index"], p["phase"]) == (4, F.PHASE_DECODE)
        assert p["inclusive_ns"] >= p["exclusive_ns"]
    assert inner["inclusive_ns"] >= 2_000_000 and inner["exclusive_ns"] == inner["inclusive_ns"]
    assert outer["exclusive_ns"] == outer["inclusive_ns"] - inner["inclusive_ns"]
    assert outer["exclusive_ns"] >= 1_000_000
    assert outer["layer_kind"] == F.KIND_BLOCK and inner["layer_kind"] == F.KIND_MLP
    assert lib.producer_stats().unmatched_ends >= 1


def test_live_reader_with_concurrent_python_threads_and_clean_close(
    producer, ring_dump_exe, tmp_path
):
    lib = producer
    name = ring_name("live")
    lib.session_open(capacity=1024, shm_name=name)
    out = tmp_path / "live.jsonl"
    proc = subprocess.Popen(
        [str(ring_dump_exe), "--name", name, "--out", str(out), "--until", "closed"]
        + ["--timeout-ms", "30000"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        attached = json.loads(proc.stdout.readline())
        assert attached["event"] == "attached" and attached["session"] == name
        threads, per_thread = 4, 150
        recorders = [Recorder(lib) for _ in range(threads)]

        def work(t: int) -> None:
            for i in range(per_thread):
                recorders[t].layer(
                    f"worker{t}.layers.{i % 8}.mlp",
                    token_index=i,
                    phase=F.PHASE_DECODE,
                    inclusive_ns=i * 10 + t,
                    exclusive_ns=i,
                    stats_valid=F.STATS_BASIC,
                    mean=t + i / 1000.0,
                    abs_max=float(i),
                )

        workers = [threading.Thread(target=work, args=(t,)) for t in range(threads)]
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        assert lib.session_close()
        stdout, stderr = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
    assert proc.returncode == 0, stderr
    done = parse_events(stdout)[-1]
    total = threads * per_thread
    assert done["event"] == "done" and done["state"] == "waiting"
    assert "closed by its producer" in done["status"]
    assert (done["read"], done["dropped"], done["corrupt"], done["sanitized"]) == (total, 0, 0, 0)
    packets = read_packets(out)
    assert [p["packet_id"] for p in packets] == list(range(1, total + 1))
    epoch = attached["epoch"]
    for t, rec in enumerate(recorders):
        mine = [
            p
            for p in packets
            if bytes.fromhex(p["layer_name_hex"]).startswith(f"worker{t}.".encode())
        ]
        assert [p["token_index"] for p in mine] == list(range(per_thread)), "per-thread order kept"
        for got, exp in zip(mine, rec.expected, strict=True):
            assert_packet(got, exp, got["packet_id"], epoch)
    assert not shm_path(name).exists(), "the ring is unlinked at close"


# --------------------------------------------------------------------------------------------
# Errors and library lookup
# --------------------------------------------------------------------------------------------
def test_library_rejects_mismatched_struct_size_or_abi_version(producer):
    lib = producer
    dll = lib._dll
    for make, fn in (
        (lambda: F.layer_stats("x"), dll.ttrc_publish_layer_stats),
        (F.AttnTile, dll.ttrc_publish_attn_tile),
        (F.Sketch, dll.ttrc_publish_sketch),
        (F.SessionMeta, dll.ttrc_publish_session_meta),
        (F.SessionConfig, dll.ttrc_session_open),
        (F.ProducerStats, dll.ttrc_producer_get_stats),
    ):
        short = make()
        short.struct_size -= 8
        assert fn(ctypes.byref(short)) == F.E_ABI
        old = make()
        old.abi_version = 1
        assert fn(ctypes.byref(old)) == F.E_ABI
    assert not lib.session_is_open(), "rejected calls never open a ring"


def test_invalid_arguments_raise_before_or_inside_the_library(producer):
    lib = producer
    with pytest.raises(F.TensorTraceError) as err:
        lib.session_open(capacity=1000, shm_name=ring_name("cap"))  # not a power of two
    assert err.value.code == F.E_INVAL
    with pytest.raises(F.TensorTraceError) as err:
        lib.session_open(capacity=16, shm_name="/tt/nested")
    assert err.value.code == F.E_INVAL
    assert not lib.session_is_open() and lib.session_name() is None
    with pytest.raises(ValueError, match="needs 64"):
        lib.publish_attn_tile("x", [0.0] * 63, 2, 32)  # C would read past the buffer
    with pytest.raises(ValueError, match="row_stride"):
        lib.publish_attn_tile("x", [0.0] * 64, 2, 32, row_stride=16)
    with pytest.raises(F.TensorTraceError) as err:  # readers would have to repair it
        lib.publish_attn_tile("x", [0.5, 0.5], 1, 2, head_idx=1, total_heads=1)
    assert err.value.code == F.E_INVAL
    with pytest.raises(ValueError, match="at most 1024"):
        lib.publish_sketch("x", [0.0] * 1025)
    with pytest.raises(ValueError, match="NUL"):
        lib.publish_layer("bad\0name")
    with pytest.raises(ValueError, match="limit is 4096"):
        lib.publish_session_meta("m", manifest={"blob": "x" * 5000})
    with pytest.raises(ValueError, match="outside"):
        lib.publish_layer("x", sample_count=1 << 32)
    with pytest.raises(ValueError, match="outside"):
        lib.end_token(-1, F.PHASE_DECODE)
    with pytest.raises(F.TensorTraceError) as err:  # a device-timed step needs its device time
        lib.end_token(3, F.PHASE_DECODE, gpu_timed=True)
    assert err.value.code == F.E_INVAL
    assert not lib.session_is_open(), "argument errors never reach the library"


def test_library_lookup_never_falls_back_silently(monkeypatch, tmp_path, ffi):
    monkeypatch.setenv("TENSORTRACE_LIB", str(tmp_path / "missing.so"))
    with pytest.raises(F.LibraryNotFoundError, match="does not exist"):
        F.find_library()
    monkeypatch.delenv("TENSORTRACE_LIB")
    found = F.find_library()
    assert found == REPO / "build" / "release" / "lib" / F.LIBRARY_NAME
    assert found.parent.parent.name == "release", "never the pre-v2 build/lib"
    assert F.load() is ffi, "one verified library per process"
    with pytest.raises(F.TensorTraceError, match="already loaded"):
        F.load(tmp_path / "other.so")
