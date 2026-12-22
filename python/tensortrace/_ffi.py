"""ctypes binding to ``libtensortrace_hook.so`` (TensorTrace C ABI v2).

Python never writes the shared-memory wire format: every packet goes through the C library,
which owns the protocol (``include/tensortrace/protocol.hpp``), the layer classifier and the
sparsity epsilon. This module mirrors only the C *parameter* structs of
``include/tensortrace/c_api.h`` and, when the library is loaded, checks that each struct's size,
every field offset and every mirrored constant agree with the library.

Library lookup (:func:`find_library`):

1. ``$TENSORTRACE_LIB``: an explicit path. If it does not exist that is an error, never a
   silent fallback to some other (possibly stale) build.
2. ``libtensortrace_hook.so`` next to this file (installed / bundled layout).
3. ``<repo>/build/release/lib``, then ``<repo>/build/debug/lib``. Sanitizer builds are never
   chosen automatically: they need their runtime preloaded.

The library is Linux-only (POSIX shared memory). It is never loaded at import time.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

LIBRARY_NAME = "libtensortrace_hook.so"
_AUTO_PRESETS = ("release", "debug")

# --------------------------------------------------------------------------------------------
# Constants mirrored from c_api.h (names without the TTRC_ prefix). Every integer constant in
# this block is checked against ttrc_constant() of the loaded library.
# --------------------------------------------------------------------------------------------
_names_before_constants = set(globals())

ABI_VERSION = 2
MAGIC = 0x43525454
DEFAULT_CAPACITY = 1024
MIN_CAPACITY = 16
MAX_CAPACITY = 1 << 20
MAX_LAYER_NAME = 96  # bytes incl. the terminating NUL
MAX_EXTRA_TAG = 32  # bytes incl. the terminating NUL
MAX_SHAPE_DIMS = 8
MAX_ATTN_DIM = 32
DATA_ELEMS = 1024
MAX_SHM_NAME = 63
MAX_MANIFEST_BYTES = 4096

PKT_LAYER_STATS = 0
PKT_ATTN_HEAD = 1
PKT_TOKEN_BOUNDARY = 2
PKT_SESSION_META = 3
PKT_ACTIVATION_SKETCH = 4
PKT_COUNT = 5

ANOM_NAN = 1 << 0
ANOM_INF = 1 << 1
ANOM_ABSMAX_Z = 1 << 2
ANOM_RMS_DRIFT = 1 << 3
ANOM_SPARSITY_SHIFT = 1 << 4
ANOM_ATTN_ENTROPY_COLLAPSE = 1 << 5
ANOM_ATTN_SINK = 1 << 6
ANOM_LATENCY_SPIKE = 1 << 7
ANOM_OOM_FALLBACK = 1 << 8
ANOM_QUANT_ERROR = 1 << 9
ANOM_ALL_MASK = (1 << 10) - 1

STATS_BASIC = 1 << 0
STATS_EXTRAS = 1 << 1
STATS_GPU_TIMED = 1 << 2
STATS_ATTN_TILE = 1 << 3
STATS_ATTN_METRICS = 1 << 4
STATS_EXCLUSIVE_VALID = 1 << 5
STATS_ALL_MASK = (1 << 6) - 1

FLAG_NAME_TRUNCATED = 1 << 0
FLAG_SHAPE_TRUNCATED = 1 << 1
FLAG_ATTN_DOWNSAMPLED = 1 << 2
FLAG_TAG_TRUNCATED = 1 << 3

KIND_UNKNOWN = 0
KIND_EMBEDDING = 1
KIND_ATTENTION = 2
KIND_MLP = 3
KIND_NORM = 4
KIND_LINEAR = 5
KIND_ACTIVATION = 6
KIND_BLOCK = 7
KIND_LM_HEAD = 8
KIND_MODEL = 9
KIND_COUNT = 10
KIND_AUTO = 255

DEV_CPU = 0
DEV_CUDA = 1
DEV_MPS = 2
DEV_METAL = 3
DEV_VULKAN = 4
DEV_OTHER = 15

PHASE_UNKNOWN = 0
PHASE_PREFILL = 1
PHASE_DECODE = 2
PHASE_CURRENT = 255

DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_BF16 = 2
DTYPE_I8 = 3
DTYPE_I32 = 4
DTYPE_F64 = 5
DTYPE_Q4_0 = 16
DTYPE_Q4_1 = 17
DTYPE_Q8_0 = 18
DTYPE_Q4_K = 19
DTYPE_Q5_K = 20
DTYPE_Q6_K = 21
DTYPE_OTHER = 255

TOKEN_CURRENT = (1 << 64) - 1  # UINT64_MAX
LAYER_INDEX_AUTO = -1

STATE_INIT = 0
STATE_READY = 1
STATE_CLOSING = 2

OK = 0
E_IO = -5
E_INVAL = -22
E_NOSPC = -28
E_ABI = -1001
E_NOSESSION = -1002
E_DETACHED = -1003
E_BUSY = -1004
E_UNMATCHED = -1005

#: Every integer constant of the block above, keyed by its C name (``TTRC_...``).
MIRRORED_CONSTANTS: dict[str, int] = {
    f"TTRC_{name}": value
    for name, value in list(globals().items())
    if name not in _names_before_constants and not name.startswith("_")
}
del _names_before_constants

SPARSITY_EPS = 1e-6  # TTRC_SPARSITY_EPS (a float32 in C; checked via ttrc_sparsity_eps())

_ERROR_NAMES = {
    code: name
    for name, code in MIRRORED_CONSTANTS.items()
    if name == "TTRC_OK" or name.startswith("TTRC_E_")
}

_U32_MAX = (1 << 32) - 1
_U64_MAX = (1 << 64) - 1


# --------------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------------
class TensorTraceError(RuntimeError):
    """A TensorTrace C ABI call failed. ``code`` is its ``TTRC_*`` return code (or None)."""

    def __init__(self, code: int | None, message: str) -> None:
        super().__init__(message)
        self.code = code

    @property
    def code_name(self) -> str:
        if self.code is None:
            return ""
        return _ERROR_NAMES.get(self.code, str(self.code))


class LibraryNotFoundError(TensorTraceError):
    """libtensortrace_hook.so could not be found or loaded (or the platform is not Linux)."""


class AbiMismatchError(TensorTraceError):
    """The loaded library does not match this binding (version, struct layout or constant)."""


# --------------------------------------------------------------------------------------------
# C parameter structs (c_api.h). Field order and types must match the header exactly.
# --------------------------------------------------------------------------------------------
class _Versioned(ctypes.Structure):
    """Base of the parameter structs: fills struct_size and abi_version on construction."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.struct_size = ctypes.sizeof(self)
        self.abi_version = ABI_VERSION


_f32 = ctypes.c_float
_u32 = ctypes.c_uint32
_i32 = ctypes.c_int32
_u64 = ctypes.c_uint64
_i64 = ctypes.c_int64
_str = ctypes.c_char_p
_pf32 = ctypes.POINTER(ctypes.c_float)


class SessionConfig(_Versioned):
    _fields_ = [
        ("struct_size", _u32),
        ("abi_version", _u32),
        ("capacity", _u32),
        ("flags", _u32),
        ("shm_name", _str),
    ]


class LayerStats(_Versioned):
    _fields_ = [
        ("struct_size", _u32),
        ("abi_version", _u32),
        ("name", _str),
        ("extra_tag", _str),
        ("layer_index", _i32),
        ("layer_kind", _u32),
        ("device_kind", _u32),
        ("device_index", _u32),
        ("dtype", _u32),
        ("phase", _u32),
        ("shape_ndim", _u32),
        ("depth", _u32),
        ("shape", _i64 * MAX_SHAPE_DIMS),
        ("numel", _u64),
        ("token_index", _u64),
        ("inclusive_ns", _u64),
        ("exclusive_ns", _u64),
        ("stats_valid", _u32),
        ("anomaly_mask", _u32),
        ("sample_count", _u32),
        ("nan_count", _u32),
        ("inf_count", _u32),
        ("mean", _f32),
        ("stddev", _f32),
        ("rms", _f32),
        ("min_val", _f32),
        ("max_val", _f32),
        ("abs_max", _f32),
        ("sparsity", _f32),
        ("kurtosis", _f32),
        ("attn", _pf32),
        ("attn_rows", _u32),
        ("attn_cols", _u32),
        ("attn_row_stride", _u32),
        ("attn_head_idx", _u32),
        ("attn_total_heads", _u32),
        ("attn_entropy", _f32),
        ("attn_max", _f32),
        ("attn_sink_mass", _f32),
    ]


class AttnTile(_Versioned):
    _fields_ = [
        ("struct_size", _u32),
        ("abi_version", _u32),
        ("name", _str),
        ("layer_index", _i32),
        ("phase", _u32),
        ("token_index", _u64),
        ("head_idx", _u32),
        ("total_heads", _u32),
        ("data", _pf32),
        ("rows", _u32),
        ("cols", _u32),
        ("row_stride", _u32),
        ("q_len", _u32),
        ("k_len", _u32),
        ("entropy", _f32),
        ("max_weight", _f32),
        ("sink_mass", _f32),
        ("anomaly_mask", _u32),
    ]


class Sketch(_Versioned):
    _fields_ = [
        ("struct_size", _u32),
        ("abi_version", _u32),
        ("name", _str),
        ("layer_index", _i32),
        ("phase", _u32),
        ("token_index", _u64),
        ("values", _pf32),
        ("count", _u32),
        ("dtype", _u32),
        ("stride", _u64),
        ("numel", _u64),
    ]


class SessionMeta(_Versioned):
    _fields_ = [
        ("struct_size", _u32),
        ("abi_version", _u32),
        ("model_id", _str),
        ("dtype_tag", _str),
        ("manifest_json", _str),
        ("n_layers", _u32),
        ("device_kind", _u32),
        ("seed", _u64),
    ]


class ProducerStats(_Versioned):
    _fields_ = [
        ("struct_size", _u32),
        ("abi_version", _u32),
        ("packets_published", _u64),
        ("publish_errors", _u64),
        ("unmatched_ends", _u64),
        ("sessions_opened", _u64),
    ]


#: C struct name -> ctypes mirror; sizes and offsets are checked against the library.
C_STRUCTS: dict[str, type[ctypes.Structure]] = {
    "ttrc_session_config": SessionConfig,
    "ttrc_layer_stats": LayerStats,
    "ttrc_attn_tile": AttnTile,
    "ttrc_sketch": Sketch,
    "ttrc_session_meta": SessionMeta,
    "ttrc_producer_stats": ProducerStats,
}

_PROTOTYPES: dict[str, tuple[object, tuple[object, ...]]] = {
    "ttrc_abi_version": (_u32, ()),
    "ttrc_session_open": (ctypes.c_int, (ctypes.POINTER(SessionConfig),)),
    "ttrc_session_close": (ctypes.c_int, ()),
    "ttrc_session_is_open": (ctypes.c_int, ()),
    "ttrc_session_name": (ctypes.c_int, (ctypes.c_char_p, ctypes.c_size_t)),
    "ttrc_session_epoch": (_u64, ()),
    "ttrc_session_capacity": (_u32, ()),
    "ttrc_producer_get_stats": (ctypes.c_int, (ctypes.POINTER(ProducerStats),)),
    "ttrc_strerror": (ctypes.c_char_p, (ctypes.c_int,)),
    "ttrc_publish_layer_stats": (ctypes.c_int, (ctypes.POINTER(LayerStats),)),
    "ttrc_publish_attn_tile": (ctypes.c_int, (ctypes.POINTER(AttnTile),)),
    "ttrc_publish_sketch": (ctypes.c_int, (ctypes.POINTER(Sketch),)),
    "ttrc_publish_session_meta": (ctypes.c_int, (ctypes.POINTER(SessionMeta),)),
    "ttrc_begin_token": (ctypes.c_int, (_u64, _u32)),
    "ttrc_end_token": (ctypes.c_int, (_u64, _u32, _u32, _u64)),
    "ttrc_end_token_ex": (ctypes.c_int, (_u64, _u32, _u32, _u64, _u32)),
    "ttrc_layer_begin": (ctypes.c_int, (ctypes.c_char_p,)),
    "ttrc_layer_end": (ctypes.c_int, (ctypes.c_char_p, ctypes.POINTER(LayerStats))),
    "ttrc_timing_depth": (_u32, ()),
    "ttrc_classify_layer_name": (_u32, (ctypes.c_char_p,)),
    "ttrc_layer_index_from_name": (_i32, (ctypes.c_char_p,)),
    "ttrc_sparsity_eps": (_f32, ()),
    "ttrc_compute_stats_f32": (
        ctypes.c_int,
        (_pf32, _u64, _u32, ctypes.POINTER(LayerStats)),
    ),
    "ttrc_api_struct_size": (ctypes.c_size_t, (ctypes.c_char_p,)),
    "ttrc_api_field_offset": (ctypes.c_longlong, (ctypes.c_char_p, ctypes.c_char_p)),
    "ttrc_constant": (ctypes.c_int, (ctypes.c_char_p, ctypes.POINTER(ctypes.c_longlong))),
}


@dataclass(frozen=True)
class ProducerCounters:
    packets_published: int
    publish_errors: int
    unmatched_ends: int
    sessions_opened: int


# --------------------------------------------------------------------------------------------
# Argument conversion
# --------------------------------------------------------------------------------------------
def _encode(text: str | bytes, what: str) -> bytes:
    data = text.encode("utf-8", "replace") if isinstance(text, str) else bytes(text)
    if b"\0" in data:
        raise ValueError(f"{what} must not contain NUL bytes")
    return data


def _encode_opt(text: str | bytes | None, what: str) -> bytes | None:
    return None if text is None else _encode(text, what)


def _int(value: int, lo: int, hi: int, what: str) -> int:
    v = int(value)
    if not lo <= v <= hi:
        raise ValueError(f"{what}={value!r} is outside [{lo}, {hi}]")
    return v


def _u32v(value: int, what: str) -> int:
    return _int(value, 0, _U32_MAX, what)


def _u64v(value: int, what: str) -> int:
    return _int(value, 0, _U64_MAX, what)


def _flatten(values: Iterable[object]) -> list[float]:
    out: list[float] = []
    for v in values:
        if isinstance(v, (list, tuple)):
            out.extend(_flatten(v))
        else:
            out.append(float(v))  # type: ignore[arg-type]
    return out


def float_array(values: object) -> ctypes.Array:
    """A ctypes ``c_float`` array for ``values``.

    float32 buffers (``array.array('f')``, C-contiguous float32 NumPy arrays, ctypes float
    arrays) are used without copying when writable; anything else is converted to float32.
    """
    if isinstance(values, ctypes.Array) and values._type_ is ctypes.c_float:
        return values
    try:
        view = memoryview(values)  # type: ignore[arg-type]
    except TypeError:
        view = None
    if view is not None:
        if view.format in ("f", "<f", "=f") and view.itemsize == 4:
            n = view.nbytes // 4
            if view.c_contiguous and not view.readonly:
                return (ctypes.c_float * n).from_buffer(view)
            return (ctypes.c_float * n).from_buffer_copy(view.tobytes())
        flat = _flatten(view.tolist())
    else:
        if not isinstance(values, Iterable):
            raise TypeError(f"expected a float buffer or a sequence, got {type(values).__name__}")
        flat = _flatten(values)
    return (ctypes.c_float * len(flat))(*flat)


def _float_ptr(arr: ctypes.Array) -> ctypes._Pointer:
    return ctypes.cast(arr, _pf32)


def _manifest_bytes(manifest: Mapping[str, object] | str | bytes | None) -> bytes | None:
    if manifest is None:
        return None
    if isinstance(manifest, Mapping):
        text = json.dumps(manifest, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        data = text.encode("utf-8")
    else:
        data = _encode(manifest, "manifest")
    if b"\0" in data:
        raise ValueError("manifest must not contain NUL bytes")
    if len(data) > MAX_MANIFEST_BYTES:
        raise ValueError(f"manifest is {len(data)} bytes; the limit is {MAX_MANIFEST_BYTES}")
    return data


def layer_stats(
    name: str | bytes,
    *,
    extra_tag: str | bytes | None = None,
    layer_index: int = LAYER_INDEX_AUTO,
    layer_kind: int = KIND_AUTO,
    device_kind: int = DEV_CPU,
    device_index: int = 0,
    dtype: int = DTYPE_F32,
    phase: int = PHASE_CURRENT,
    shape: Sequence[int] = (),
    numel: int = 0,
    token_index: int = TOKEN_CURRENT,
    inclusive_ns: int = 0,
    exclusive_ns: int = 0,
    depth: int = 0,
    stats_valid: int = 0,
    anomaly_mask: int = 0,
    sample_count: int = 0,
    nan_count: int = 0,
    inf_count: int = 0,
    mean: float = 0.0,
    stddev: float = 0.0,
    rms: float = 0.0,
    min_val: float = 0.0,
    max_val: float = 0.0,
    abs_max: float = 0.0,
    sparsity: float = 0.0,
    kurtosis: float = 0.0,
    attn: object | None = None,
    attn_rows: int = 0,
    attn_cols: int = 0,
    attn_row_stride: int = 0,
    attn_head_idx: int = 0,
    attn_total_heads: int = 0,
    attn_entropy: float = 0.0,
    attn_max: float = 0.0,
    attn_sink_mass: float = 0.0,
) -> LayerStats:
    """Builds a ``ttrc_layer_stats``. Defaults: index/kind derived from the name by the C
    library, phase and token taken from :meth:`Library.begin_token`.

    ``attn`` is an optional representative attention tile (``attn_rows`` x ``attn_cols``,
    ``attn_row_stride`` floats per row, default ``attn_cols``); the C library downsamples
    tiles larger than 32x32.
    """
    s = LayerStats()
    s.name = _encode(name, "name")
    s.extra_tag = _encode_opt(extra_tag, "extra_tag")
    s.layer_index = _int(layer_index, -(1 << 31), (1 << 31) - 1, "layer_index")
    s.layer_kind = _u32v(layer_kind, "layer_kind")
    s.device_kind = _u32v(device_kind, "device_kind")
    s.device_index = _u32v(device_index, "device_index")
    s.dtype = _u32v(dtype, "dtype")
    s.phase = _u32v(phase, "phase")
    dims = [int(d) for d in shape]
    s.shape_ndim = _u32v(len(dims), "shape_ndim")
    for i, d in enumerate(dims[:MAX_SHAPE_DIMS]):
        s.shape[i] = _int(d, -(1 << 63), (1 << 63) - 1, "shape")
    s.numel = _u64v(numel, "numel")
    s.token_index = _u64v(token_index, "token_index")
    s.inclusive_ns = _u64v(inclusive_ns, "inclusive_ns")
    s.exclusive_ns = _u64v(exclusive_ns, "exclusive_ns")
    s.depth = _u32v(depth, "depth")
    s.stats_valid = _u32v(stats_valid, "stats_valid")
    s.anomaly_mask = _u32v(anomaly_mask, "anomaly_mask")
    s.sample_count = _u32v(sample_count, "sample_count")
    s.nan_count = _u32v(nan_count, "nan_count")
    s.inf_count = _u32v(inf_count, "inf_count")
    s.mean, s.stddev, s.rms = mean, stddev, rms
    s.min_val, s.max_val, s.abs_max = min_val, max_val, abs_max
    s.sparsity, s.kurtosis = sparsity, kurtosis
    s.attn_head_idx = _u32v(attn_head_idx, "attn_head_idx")
    s.attn_total_heads = _u32v(attn_total_heads, "attn_total_heads")
    s.attn_entropy, s.attn_max, s.attn_sink_mass = attn_entropy, attn_max, attn_sink_mass
    if attn is not None:
        rows = _u32v(attn_rows, "attn_rows")
        cols = _u32v(attn_cols, "attn_cols")
        stride = _u32v(attn_row_stride or cols, "attn_row_stride")
        arr = _tile_array(attn, rows, cols, stride)
        s.attn = _float_ptr(arr)
        s.attn_rows, s.attn_cols, s.attn_row_stride = rows, cols, stride
        s._keepalive = arr  # the C call reads it: keep it alive as long as the struct
    return s


def _tile_array(data: object, rows: int, cols: int, stride: int) -> ctypes.Array:
    if rows == 0 or cols == 0:
        raise ValueError("an attention tile needs rows > 0 and cols > 0")
    if stride < cols:
        raise ValueError(f"row_stride={stride} is smaller than cols={cols}")
    arr = float_array(data)
    needed = (rows - 1) * stride + cols
    if len(arr) < needed:
        raise ValueError(
            f"tile buffer holds {len(arr)} floats; {rows}x{cols} with row stride {stride} "
            f"needs {needed}"
        )
    return arr


# --------------------------------------------------------------------------------------------
# Library
# --------------------------------------------------------------------------------------------
class Library:
    """A loaded, verified ``libtensortrace_hook.so``. Obtain it with :func:`load`."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        if not sys.platform.startswith("linux"):
            raise LibraryNotFoundError(
                None, f"TensorTrace producers need Linux (POSIX shared memory), not {sys.platform}"
            )
        self.path = Path(path).resolve()
        try:
            self._dll = ctypes.CDLL(str(self.path), mode=os.RTLD_NOW)
        except OSError as exc:
            raise LibraryNotFoundError(None, f"cannot load {self.path}: {exc}") from exc
        for fn_name, (restype, argtypes) in _PROTOTYPES.items():
            try:
                fn = getattr(self._dll, fn_name)
            except AttributeError as exc:
                raise AbiMismatchError(
                    E_ABI,
                    f"{self.path} is not a TensorTrace ABI v{ABI_VERSION} library "
                    f"(missing {fn_name})",
                ) from exc
            fn.restype = restype
            fn.argtypes = list(argtypes)
        self._verify()

    # ---- verification ------------------------------------------------------------------------
    def _verify(self) -> None:
        abi = self._dll.ttrc_abi_version()
        if abi != ABI_VERSION:
            raise AbiMismatchError(
                E_ABI, f"{self.path} implements ABI v{abi}; this binding needs v{ABI_VERSION}"
            )
        problems: list[str] = []
        for c_name, py_struct in C_STRUCTS.items():
            size = self.struct_size(c_name)
            if size != ctypes.sizeof(py_struct):
                problems.append(f"sizeof({c_name}) = {size}, ctypes {ctypes.sizeof(py_struct)}")
            for field_name, _ in py_struct._fields_:
                offset = self.field_offset(c_name, field_name)
                expected = getattr(py_struct, field_name).offset
                if offset != expected:
                    problems.append(f"{c_name}.{field_name} at {offset}, ctypes {expected}")
        for c_name, value in MIRRORED_CONSTANTS.items():
            actual = self.constant(c_name)
            if actual is None:
                problems.append(f"{c_name} unknown to the library")
            elif actual & _U64_MAX != value & _U64_MAX:
                problems.append(f"{c_name} = {actual}, binding {value}")
        eps = self._dll.ttrc_sparsity_eps()
        if eps != ctypes.c_float(SPARSITY_EPS).value:
            problems.append(f"TTRC_SPARSITY_EPS = {eps}, binding {SPARSITY_EPS}")
        if problems:
            raise AbiMismatchError(
                E_ABI, f"{self.path} does not match this binding: " + "; ".join(problems)
            )

    # ---- introspection -----------------------------------------------------------------------
    def abi_version(self) -> int:
        return int(self._dll.ttrc_abi_version())

    def struct_size(self, struct_name: str) -> int:
        return int(self._dll.ttrc_api_struct_size(struct_name.encode()))

    def field_offset(self, struct_name: str, field: str) -> int:
        return int(self._dll.ttrc_api_field_offset(struct_name.encode(), field.encode()))

    def constant(self, name: str) -> int | None:
        out = ctypes.c_longlong(0)
        if self._dll.ttrc_constant(name.encode(), ctypes.byref(out)) != OK:
            return None
        return int(out.value)

    def strerror(self, code: int) -> str:
        return self._dll.ttrc_strerror(int(code)).decode("utf-8", "replace")

    def _check(self, rc: int, function: str) -> None:
        if rc != OK:
            name = _ERROR_NAMES.get(rc, str(rc))
            raise TensorTraceError(rc, f"{function} failed: {name}: {self.strerror(rc)}")

    # ---- session -------------------------------------------------------------------------------
    def session_open(self, capacity: int = 0, shm_name: str | None = None) -> None:
        """Opens the process's session explicitly (publishing opens one lazily otherwise).

        ``capacity`` 0: ``$TENSORTRACE_CAPACITY`` or 1024 (a power of two in [16, 2**20]).
        ``shm_name`` None: ``$TENSORTRACE_SHM_NAME`` or ``/tt_<pid>_<epoch>``.
        """
        cfg = SessionConfig(capacity=_u32v(capacity, "capacity"), flags=0)
        cfg.shm_name = _encode_opt(shm_name, "shm_name")
        self._check(self._dll.ttrc_session_open(ctypes.byref(cfg)), "ttrc_session_open")

    def session_close(self) -> bool:
        """Closes the session (ring marked CLOSING and unlinked). False if none was open."""
        rc = self._dll.ttrc_session_close()
        if rc == E_NOSESSION:
            return False
        self._check(rc, "ttrc_session_close")
        return True

    def session_is_open(self) -> bool:
        return bool(self._dll.ttrc_session_is_open())

    def session_name(self) -> str | None:
        buf = ctypes.create_string_buffer(MAX_SHM_NAME + 1)
        rc = self._dll.ttrc_session_name(buf, len(buf))
        if rc == E_NOSESSION:
            return None
        if rc < 0:
            self._check(rc, "ttrc_session_name")
        return buf.value.decode()

    def session_epoch(self) -> int:
        return int(self._dll.ttrc_session_epoch())

    def session_capacity(self) -> int:
        return int(self._dll.ttrc_session_capacity())

    def producer_stats(self) -> ProducerCounters:
        out = ProducerStats()
        self._check(self._dll.ttrc_producer_get_stats(ctypes.byref(out)), "ttrc_producer_get_stats")
        return ProducerCounters(
            int(out.packets_published),
            int(out.publish_errors),
            int(out.unmatched_ends),
            int(out.sessions_opened),
        )

    # ---- publishing ----------------------------------------------------------------------------
    def publish_layer_stats(self, stats: LayerStats) -> None:
        """Publishes a prepared :class:`LayerStats` (see :func:`layer_stats`)."""
        rc = self._dll.ttrc_publish_layer_stats(ctypes.byref(stats))
        self._check(rc, "ttrc_publish_layer_stats")

    def publish_layer(self, name: str | bytes, **fields: object) -> None:
        """``publish_layer_stats(layer_stats(name, **fields))``."""
        self.publish_layer_stats(layer_stats(name, **fields))  # type: ignore[arg-type]

    def publish_attn_tile(
        self,
        name: str | bytes,
        data: object,
        rows: int,
        cols: int,
        *,
        row_stride: int = 0,
        layer_index: int = LAYER_INDEX_AUTO,
        phase: int = PHASE_CURRENT,
        token_index: int = TOKEN_CURRENT,
        head_idx: int = 0,
        total_heads: int = 1,
        q_len: int = 0,
        k_len: int = 0,
        entropy: float = 0.0,
        max_weight: float = 0.0,
        sink_mass: float = 0.0,
        anomaly_mask: int = 0,
    ) -> None:
        """Publishes one attention head as an AttnHead packet. ``entropy`` / ``max_weight`` /
        ``sink_mass`` must be computed on the full tile before any downsampling."""
        rows = _u32v(rows, "rows")
        cols = _u32v(cols, "cols")
        stride = _u32v(row_stride or cols, "row_stride")
        arr = _tile_array(data, rows, cols, stride)
        t = AttnTile()
        t.name = _encode(name, "name")
        t.layer_index = _int(layer_index, -(1 << 31), (1 << 31) - 1, "layer_index")
        t.phase = _u32v(phase, "phase")
        t.token_index = _u64v(token_index, "token_index")
        t.head_idx = _u32v(head_idx, "head_idx")
        t.total_heads = _u32v(total_heads, "total_heads")
        t.data = _float_ptr(arr)
        t.rows, t.cols, t.row_stride = rows, cols, stride
        t.q_len = _u32v(q_len, "q_len")
        t.k_len = _u32v(k_len, "k_len")
        t.entropy, t.max_weight, t.sink_mass = entropy, max_weight, sink_mass
        t.anomaly_mask = _u32v(anomaly_mask, "anomaly_mask")
        self._check(self._dll.ttrc_publish_attn_tile(ctypes.byref(t)), "ttrc_publish_attn_tile")

    def publish_sketch(
        self,
        name: str | bytes,
        values: object,
        *,
        layer_index: int = LAYER_INDEX_AUTO,
        phase: int = PHASE_CURRENT,
        token_index: int = TOKEN_CURRENT,
        dtype: int = DTYPE_F32,
        stride: int = 1,
        numel: int = 0,
    ) -> None:
        """Publishes a fixed-stride activation sample (at most 1024 values)."""
        arr = float_array(values)
        if len(arr) > DATA_ELEMS:
            raise ValueError(f"a sketch holds at most {DATA_ELEMS} values, got {len(arr)}")
        k = Sketch()
        k.name = _encode(name, "name")
        k.layer_index = _int(layer_index, -(1 << 31), (1 << 31) - 1, "layer_index")
        k.phase = _u32v(phase, "phase")
        k.token_index = _u64v(token_index, "token_index")
        k.values = _float_ptr(arr) if len(arr) else None
        k.count = len(arr)
        k.dtype = _u32v(dtype, "dtype")
        k.stride = _u64v(stride, "stride")
        k.numel = _u64v(numel, "numel")
        self._check(self._dll.ttrc_publish_sketch(ctypes.byref(k)), "ttrc_publish_sketch")

    def publish_session_meta(
        self,
        model_id: str | bytes,
        *,
        dtype_tag: str | bytes | None = None,
        manifest: Mapping[str, object] | str | bytes | None = None,
        n_layers: int = 0,
        device_kind: int = DEV_CPU,
        seed: int = 0,
    ) -> None:
        """Publishes the run's SessionMeta packet; ``manifest`` is a JSON object (<= 4096 B)."""
        m = SessionMeta()
        m.model_id = _encode(model_id, "model_id")
        m.dtype_tag = _encode_opt(dtype_tag, "dtype_tag")
        m.manifest_json = _manifest_bytes(manifest)
        m.n_layers = _u32v(n_layers, "n_layers")
        m.device_kind = _u32v(device_kind, "device_kind")
        m.seed = _u64v(seed, "seed")
        self._check(
            self._dll.ttrc_publish_session_meta(ctypes.byref(m)), "ttrc_publish_session_meta"
        )

    def begin_token(self, token_index: int, phase: int) -> None:
        rc = self._dll.ttrc_begin_token(_u64v(token_index, "token_index"), _u32v(phase, "phase"))
        self._check(rc, "ttrc_begin_token")

    def end_token(
        self,
        token_index: int,
        phase: int,
        n_tokens: int = 1,
        override_ns: int = 0,
        *,
        gpu_timed: bool = False,
    ) -> None:
        """Publishes a TokenBoundary; its latency is end - begin, or ``override_ns`` if > 0.
        ``gpu_timed``: ``override_ns`` was measured on the device (``TTRC_STATS_GPU_TIMED``;
        the library then requires ``override_ns`` > 0)."""
        rc = self._dll.ttrc_end_token_ex(
            _u64v(token_index, "token_index"),
            _u32v(phase, "phase"),
            _u32v(n_tokens, "n_tokens"),
            _u64v(override_ns, "override_ns"),
            STATS_GPU_TIMED if gpu_timed else 0,
        )
        self._check(rc, "ttrc_end_token_ex")

    # ---- CPU timing stack ----------------------------------------------------------------------
    def layer_begin(self, name: str | bytes) -> None:
        self._check(self._dll.ttrc_layer_begin(_encode(name, "name")), "ttrc_layer_begin")

    def layer_end(self, name: str | bytes, stats: LayerStats | None = None) -> None:
        """Pops the matching frame and publishes it with inclusive / exclusive time and depth."""
        ptr = ctypes.byref(stats) if stats is not None else None
        self._check(self._dll.ttrc_layer_end(_encode(name, "name"), ptr), "ttrc_layer_end")

    def timing_depth(self) -> int:
        return int(self._dll.ttrc_timing_depth())

    # ---- shared helpers (single source of truth: the C library) --------------------------------
    def classify_layer_name(self, name: str | bytes) -> int:
        return int(self._dll.ttrc_classify_layer_name(_encode(name, "name")))

    def layer_index_from_name(self, name: str | bytes) -> int:
        return int(self._dll.ttrc_layer_index_from_name(_encode(name, "name")))

    def sparsity_eps(self) -> float:
        return float(self._dll.ttrc_sparsity_eps())

    def compute_stats_f32(
        self,
        data: object,
        *,
        count: int | None = None,
        max_samples: int = 0,
        into: LayerStats | None = None,
    ) -> LayerStats:
        """Deterministic strided float32 statistics (at most ``max_samples``, 0 = 65536
        samples spread over the whole buffer), written into ``into`` (or a new struct)."""
        arr = float_array(data)
        n = len(arr) if count is None else _u64v(count, "count")
        if n > len(arr):
            raise ValueError(f"count={n} exceeds the buffer ({len(arr)} floats)")
        out = into if into is not None else LayerStats()
        ptr = _float_ptr(arr) if n else None
        rc = self._dll.ttrc_compute_stats_f32(
            ptr, n, _u32v(max_samples, "max_samples"), ctypes.byref(out)
        )
        self._check(rc, "ttrc_compute_stats_f32")
        return out


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------
def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def find_library() -> Path:
    """Where :func:`load` will load the library from (see the module docstring)."""
    explicit = os.environ.get("TENSORTRACE_LIB", "")
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise LibraryNotFoundError(None, f"TENSORTRACE_LIB={explicit!r} does not exist")
        return path
    bundled = Path(__file__).resolve().parent / LIBRARY_NAME
    if bundled.is_file():
        return bundled
    for preset in _AUTO_PRESETS:
        candidate = _repo_root() / "build" / preset / "lib" / LIBRARY_NAME
        if candidate.is_file():
            return candidate
    raise LibraryNotFoundError(
        None,
        f"{LIBRARY_NAME} not found: set TENSORTRACE_LIB, or build it with "
        "'cmake --preset release && cmake --build --preset release'",
    )


_lock = threading.Lock()
_loaded: Library | None = None


def load(path: str | os.PathLike[str] | None = None) -> Library:
    """Loads and verifies the library once per process (later calls return the same one).

    An explicit ``path`` that differs from the already loaded library is an error: one process
    has one producer session.
    """
    global _loaded
    with _lock:
        target = Path(path).resolve() if path is not None else None
        if _loaded is not None:
            if target is not None and target != _loaded.path:
                raise TensorTraceError(None, f"already loaded {_loaded.path}; cannot load {target}")
            return _loaded
        _loaded = Library(target if target is not None else find_library())
        return _loaded


def float32_bits(value: float) -> int:
    """IEEE-754 bit pattern of ``value`` rounded to float32 exactly as ctypes passes it to C."""
    return ctypes.c_uint32.from_buffer(ctypes.c_float(value)).value


__all__ = [
    "AbiMismatchError",
    "AttnTile",
    "C_STRUCTS",
    "Library",
    "LibraryNotFoundError",
    "LayerStats",
    "MIRRORED_CONSTANTS",
    "ProducerCounters",
    "ProducerStats",
    "SessionConfig",
    "SessionMeta",
    "Sketch",
    "TensorTraceError",
    "find_library",
    "float32_bits",
    "float_array",
    "layer_stats",
    "load",
]
