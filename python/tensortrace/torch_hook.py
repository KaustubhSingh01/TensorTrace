"""PyTorch producer: trace a model's forward passes into a TensorTrace ring.

    from tensortrace.torch_hook import trace_session

    with trace_session(model) as tracer:          # mode="fast" (default) or "deep"
        model.generate(**inputs, max_new_tokens=32)
    print(tracer.summary())

A *step* is one call of ``model`` itself, for example once per forward pass inside
``generate``: the prompt (prefill phase), then one new token per call (decode phase). Each
step publishes one LayerStats packet per hooked module call and a TokenBoundary packet; the
session starts with a SessionMeta packet. Every packet goes through ``libtensortrace_hook.so``
(:mod:`tensortrace._ffi`); this module never touches the wire format.

Fast mode
    Hooks the transformer blocks, the norms and ``lm_head`` (``include`` / ``exclude`` change
    the selection), plus the model itself, which times the whole step.

    * Timing: on a CUDA model a ``torch.cuda.Event`` pair around every hooked call, read after
      the step's single synchronisation; on CPU ``time.perf_counter_ns``. A per-thread call
      stack holds one frame per call, so modules that are shared or called recursively are
      timed per call. exclusive = inclusive - time of the hooked calls nested inside.
    * Statistics: a deterministic strided sample of each output (every
      ``ceil(numel / max_samples)``-th element in C order, the rule of
      ``ttrc_compute_stats_f32``; at most ``max_samples`` = 65536 values) is copied as float32
      into one preallocated device buffer when the module returns. At the end of the step the
      statistics of all sampled outputs are computed together on the device, with the
      definitions of ``ttrc_compute_stats_f32`` (:func:`batched_stats`), followed by one
      device-to-host copy and one stream synchronisation for the whole step. Tracing draws no
      random numbers and never copies a whole activation.

Deep mode
    Fast mode plus the attention and MLP modules, and an ActivationSketch packet (up to
    ``sketch_values`` evenly spaced values of the sample) per sampled output, for run-to-run
    diffs.

Errors inside the tracer never break the traced model: the first one disables tracing with a
``RuntimeWarning`` (``strict=True`` raises instead). A step whose forward raises publishes
nothing. :func:`trace_session` removes every hook in ``finally``.
"""

from __future__ import annotations

import array
import contextlib
import functools
import itertools
import math
import re
import sys
import threading
import time
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence

import torch
from torch import nn

from . import __version__
from . import _ffi as F

MODES = ("fast", "deep")
DEFAULT_CAPACITY = 4096
DEFAULT_MAX_SAMPLES = 65536
DEFAULT_SKETCH_VALUES = 256

#: Columns of the per-step statistics matrix (:func:`batched_stats`).
STAT_FIELDS = (
    "count",
    "nan_count",
    "inf_count",
    "finite",
    "mean",
    "stddev",
    "rms",
    "min_val",
    "max_val",
    "abs_max",
    "sparsity",
    "kurtosis",
    "kurtosis_valid",
)
N_STATS = len(STAT_FIELDS)

ModuleFilter = Callable[[str, nn.Module], bool]
FilterSpec = ModuleFilter | str | Sequence[str] | None

_TRACER_ATTR = "_tensortrace_tracer"
_BLOCK_RE = re.compile(r"(?:^|\.)(?:layers|layer|h|blocks|block)\.\d+$")
_ATTENTION_LEAVES = frozenset({"self_attn", "attn", "attention", "self_attention"})
_MLP_LEAVES = frozenset({"mlp", "feed_forward", "ffn"})
_COORD_CACHE = 16

_DTYPE_CODES = {
    torch.float32: F.DTYPE_F32,
    torch.float16: F.DTYPE_F16,
    torch.bfloat16: F.DTYPE_BF16,
    torch.float64: F.DTYPE_F64,
    torch.int8: F.DTYPE_I8,
    torch.int32: F.DTYPE_I32,
}
_DTYPE_TAGS = {
    torch.float32: "f32",
    torch.float16: "f16",
    torch.bfloat16: "bf16",
    torch.float64: "f64",
    torch.int8: "i8",
}


# --------------------------------------------------------------------------------------------
# Module selection
# --------------------------------------------------------------------------------------------
def is_block(name: str) -> bool:
    """A repeated block (``model.layers.3``, ``transformer.h.3``, ``encoder.layer.3``)."""
    return _BLOCK_RE.search(name) is not None


def is_norm(module: nn.Module) -> bool:
    """A normalisation leaf: ``nn.LayerNorm`` or any leaf module class whose name contains
    "norm" (``Qwen2RMSNorm``, ``LlamaRMSNorm``, ...)."""
    if isinstance(module, (nn.LayerNorm, nn.GroupNorm)):
        return True
    return "norm" in type(module).__name__.lower() and next(module.children(), None) is None


def default_filter(mode: str = "fast") -> ModuleFilter:
    """The default module selection of ``mode``: blocks, norms and ``lm_head``; deep mode adds
    the attention and MLP modules."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    deep = mode == "deep"

    def keep(name: str, module: nn.Module) -> bool:
        if not name:
            return False
        leaf = name.rsplit(".", 1)[-1]
        if leaf == "lm_head" or is_block(name) or is_norm(module):
            return True
        return deep and (leaf in _ATTENTION_LEAVES or leaf in _MLP_LEAVES)

    return keep


def _compile_filter(spec: FilterSpec, what: str) -> ModuleFilter | None:
    if spec is None:
        return None
    if callable(spec):
        return spec
    patterns = [spec] if isinstance(spec, str) else list(spec)
    if not all(isinstance(p, str) for p in patterns):
        raise TypeError(f"{what} must be a callable, a regex or a list of regexes")
    compiled = [re.compile(p) for p in patterns]
    return lambda name, module: any(p.fullmatch(name) for p in compiled)


# --------------------------------------------------------------------------------------------
# Batched statistics (the definitions of ttrc_compute_stats_f32, on the device)
# --------------------------------------------------------------------------------------------
def strided_sample_count(numel: int, max_samples: int) -> tuple[int, int]:
    """``(stride, count)`` of the deterministic sample of ``numel`` elements: stride 1 up to
    ``max_samples`` elements, else ``ceil(numel / max_samples)``; count ``ceil(numel / stride)``."""
    stride = 1 if numel <= max_samples else -(-numel // max_samples)
    return stride, -(-numel // stride)


def batched_stats(
    samples: torch.Tensor,
    counts: torch.Tensor,
    eps: float,
    columns: torch.Tensor | None = None,
) -> torch.Tensor:
    """Statistics of R sample rows in one pass of a few kernels.

    ``samples`` is a [R, W] float32 matrix; row r holds ``counts[r]`` values and the rest of
    the row is ignored. Returns a [R, ``N_STATS``] float32 matrix (columns ``STAT_FIELDS``)
    with the definitions of ``ttrc_compute_stats_f32``: NaN is only counted; +-Inf counts in
    min, max and |x| max but not in mean, stddev (population), rms, sparsity (share of finite
    values with |x| < ``eps``) or the excess kurtosis, which is valid with >= 2 finite values
    and a positive variance. Moments accumulate in float64 like the C code; rows without any
    finite value give NaN like the C code. Deterministic (no atomics, no RNG).
    """
    rows, width = samples.shape
    device = samples.device
    if columns is None:
        columns = torch.arange(width, device=device, dtype=counts.dtype)
    valid = columns[:width].unsqueeze(0) < counts.unsqueeze(1)
    is_nan = torch.isnan(samples)
    is_inf = torch.isinf(samples)
    ordered = valid & ~is_nan
    finite = ordered & ~is_inf
    magnitude = samples.abs()

    n_finite = finite.sum(dim=1, dtype=torch.float64)
    n_ordered = ordered.sum(dim=1)
    nan_count = (valid & is_nan).sum(dim=1, dtype=torch.float32)
    inf_count = (ordered & is_inf).sum(dim=1, dtype=torch.float32)

    x = torch.where(finite, samples, 0.0).to(torch.float64)
    mean = x.sum(dim=1) / n_finite
    dev = torch.where(finite, x - mean.unsqueeze(1), 0.0)
    dev2 = dev * dev
    m2 = dev2.sum(dim=1) / n_finite
    m4 = (dev2 * dev2).sum(dim=1) / n_finite
    rms = torch.sqrt((x * x).sum(dim=1) / n_finite)
    zeros = (finite & (magnitude < eps)).sum(dim=1, dtype=torch.float64)
    sparsity = zeros / n_finite
    kurtosis_valid = (n_finite >= 2) & (m2 > 0)
    kurtosis = torch.where(kurtosis_valid, m4 / (m2 * m2) - 3.0, 0.0)

    nan = float("nan")
    none = n_ordered == 0
    lo = torch.where(none, nan, torch.where(ordered, samples, math.inf).amin(dim=1))
    hi = torch.where(none, nan, torch.where(ordered, samples, -math.inf).amax(dim=1))
    amax = torch.where(none, nan, torch.where(ordered, magnitude, -1.0).amax(dim=1))

    f32 = torch.float32
    return torch.stack(
        [
            counts.to(f32),
            nan_count,
            inf_count,
            n_finite.to(f32),
            mean.to(f32),
            torch.sqrt(m2).to(f32),
            rms.to(f32),
            lo,
            hi,
            amax,
            sparsity.to(f32),
            kurtosis.to(f32),
            kurtosis_valid.to(f32),
        ],
        dim=1,
    ).reshape(rows, N_STATS)


def sketch_gather(samples: torch.Tensor, counts: torch.Tensor, values: int) -> torch.Tensor:
    """[R, ``values``]: row r takes every ``ceil(counts[r] / values)``-th sample (the first
    ``ceil(counts[r] / step)`` entries are meaningful)."""
    step = torch.clamp((counts.to(torch.int64) + values - 1) // values, min=1)
    index = torch.arange(values, device=samples.device, dtype=torch.int64).unsqueeze(0)
    index = index * step.unsqueeze(1)
    last = torch.clamp(counts.to(torch.int64) - 1, min=0).unsqueeze(1)
    return samples.gather(1, torch.minimum(index, last))


def sketch_layout(count: int, values: int) -> tuple[int, int]:
    """``(step, length)`` of the sketch of a ``count``-value sample (see :func:`sketch_gather`)."""
    step = max(1, -(-count // values))
    return step, -(-count // step)


# --------------------------------------------------------------------------------------------
# Tracer internals
# --------------------------------------------------------------------------------------------
class _Slot:
    """One hooked module (or the model itself)."""

    __slots__ = ("name", "name_bytes", "kind", "stats")

    def __init__(self, name: str, kind: int, stats: bool) -> None:
        self.name = name
        self.name_bytes = name.replace("\0", "?").encode("utf-8", "replace")
        self.kind = kind
        self.stats = stats


class _Record:
    """One timed call of a hooked module within a step."""

    __slots__ = (
        "slot",
        "depth",
        "parent",
        "t0",
        "t1",
        "ev0",
        "ev1",
        "seq",
        "row",
        "count",
        "stride",
        "numel",
        "shape",
        "dtype",
        "dev_kind",
        "dev_index",
        "incl",
        "child",
    )

    def __init__(self, slot: _Slot, depth: int, parent: _Record | None, defaults: tuple) -> None:
        self.slot = slot
        self.depth = depth
        self.parent = parent
        self.t0 = self.t1 = 0
        self.ev0 = self.ev1 = None
        self.seq = -1
        self.row = -1
        self.count = 0
        self.stride = 1
        self.numel = 0
        self.shape: tuple[int, ...] = ()
        self.dtype, self.dev_kind, self.dev_index = defaults
        self.incl = 0
        self.child = 0


class _Step:
    """One call of the traced model (prefill or one decode token)."""

    __slots__ = ("phase", "n_tokens", "records", "ended", "counts", "events", "aborted", "stream")

    def __init__(self, phase: int, n_tokens: int, stream: object | None) -> None:
        self.phase = phase
        self.n_tokens = n_tokens
        self.records: list[_Record] = []
        self.ended = 0
        self.counts: list[int] = []
        self.events = 0
        self.aborted = False
        self.stream = stream


class _Lane(threading.local):
    """Per-thread state: the call stack, the open step and the reusable buffers."""

    def __init__(self) -> None:
        self.stack: list[_Record] = []
        self.step: _Step | None = None
        self.events: list[object] = []
        self.buf: torch.Tensor | None = None
        self.columns: torch.Tensor | None = None
        self.counts_host: torch.Tensor | None = None
        self.counts_dev: torch.Tensor | None = None
        self.host: torch.Tensor | None = None
        self.coords: OrderedDict = OrderedDict()

    def reset(self) -> None:
        self.stack.clear()
        self.step = None


def _first_tensor(output: object) -> torch.Tensor | None:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, dict):  # transformers ModelOutput is an OrderedDict
        values: object = output.values()
    elif isinstance(output, (tuple, list)):
        values = output
    else:
        return None
    for value in values:  # type: ignore[attr-defined]
        if isinstance(value, torch.Tensor):
            return value
    return None


def _device_code(device: torch.device) -> tuple[int, int]:
    if device.type == "cuda":
        return F.DEV_CUDA, device.index or 0
    if device.type == "cpu":
        return F.DEV_CPU, 0
    if device.type == "mps":
        return F.DEV_MPS, device.index or 0
    return F.DEV_OTHER, device.index or 0


def _model_placement(model: nn.Module) -> tuple[torch.device, torch.dtype, bool]:
    """(device, dtype, single_device) of the parameters and buffers."""
    devices: set[torch.device] = set()
    dtype = None
    for t in itertools.chain(model.parameters(), model.buffers()):
        devices.add(t.device)
        if dtype is None and t.is_floating_point():
            dtype = t.dtype
    if not devices:
        return torch.device("cpu"), torch.float32, True
    cuda = sorted((d for d in devices if d.type == "cuda"), key=lambda d: d.index or 0)
    device = cuda[0] if cuda else sorted(devices, key=str)[0]
    return device, dtype or torch.float32, len(devices) == 1


def _transformers_version() -> str | None:
    module = sys.modules.get("transformers")
    return getattr(module, "__version__", None) if module is not None else None


# --------------------------------------------------------------------------------------------
# Tracer
# --------------------------------------------------------------------------------------------
class Tracer:
    """Hooks ``model`` and publishes its steps; see the module docstring. Use
    :func:`trace_session`, or :meth:`install` / :meth:`remove` in a ``try`` / ``finally``."""

    def __init__(
        self,
        model: nn.Module,
        mode: str = "fast",
        *,
        lib: F.Library | None = None,
        capacity: int = DEFAULT_CAPACITY,
        shm_name: str | None = None,
        include: FilterSpec = None,
        exclude: FilterSpec = None,
        max_samples: int = DEFAULT_MAX_SAMPLES,
        sketch: bool | None = None,
        sketch_values: int = DEFAULT_SKETCH_VALUES,
        model_id: str | None = None,
        seed: int = 0,
        strict: bool = False,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError(f"model must be a torch.nn.Module, got {type(model).__name__}")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if not 1 <= max_samples <= (1 << 24):
            raise ValueError("max_samples must be in [1, 2**24]")
        sketch = (mode == "deep") if sketch is None else bool(sketch)
        if sketch and not 1 <= sketch_values <= F.DATA_ELEMS:
            raise ValueError(f"sketch_values must be in [1, {F.DATA_ELEMS}]")
        self.model = model
        self.mode = mode
        self.strict = strict
        self._lib = lib
        self._capacity = capacity
        self._shm_name = shm_name
        self._include = _compile_filter(include, "include")
        self._exclude = _compile_filter(exclude, "exclude")
        self._max_samples = int(max_samples)
        self._sketch_values = int(sketch_values) if sketch else 0
        self._model_id = model_id
        self._seed = int(seed)

        self._handles: list[object] = []
        self._lane = _Lane()
        self._lock = threading.Lock()
        self._active = False
        self._installed = False
        self._owns_session = False
        self._seen_step = False
        self._next_token = 0
        self._eps = F.SPARSITY_EPS
        self._device = torch.device("cpu")
        self._dtype = torch.float32
        self._cuda_timing = False
        self._defaults: tuple = (F.DTYPE_F32, F.DEV_CPU, 0)
        self._warned: set[str] = set()

        #: Names of the hooked modules (the model itself is always timed as the step frame).
        self.hooked: list[str] = []
        #: "cuda_event" or "perf_counter"
        self.timing = "perf_counter"
        self.steps = 0
        self.aborted_steps = 0
        self.packets = 0
        self.publish_errors = 0
        self.syncs = 0
        self.d2h_copies = 0
        self.errors: list[str] = []

    # ---- lifecycle ---------------------------------------------------------------------------
    def install(self) -> Tracer:
        if self._installed:
            raise RuntimeError("this tracer is already installed")
        if getattr(self.model, _TRACER_ATTR, None) is not None:
            raise RuntimeError("the model is already being traced by another Tracer")
        lib = self._lib if self._lib is not None else F.load()
        self._lib = lib
        self._eps = lib.sparsity_eps()
        device, dtype, single = _model_placement(self.model)
        self._device, self._dtype = device, dtype
        self._cuda_timing = device.type == "cuda" and single
        if device.type == "cuda" and not single:
            self._warn_once(
                "placement",
                "tensortrace: the model spans several devices; CUDA event timing is off and "
                "steps are timed on the host",
            )
        self.timing = "cuda_event" if self._cuda_timing else "perf_counter"
        dev_kind, dev_index = _device_code(device)
        self._defaults = (_DTYPE_CODES.get(dtype, F.DTYPE_OTHER), dev_kind, dev_index)
        try:
            if not lib.session_is_open():
                lib.session_open(self._capacity, self._shm_name)
                self._owns_session = True
            self._register()
            setattr(self.model, _TRACER_ATTR, self)
            self._publish_meta()
        except BaseException:
            self._teardown()
            raise
        self._installed = True
        self._active = True
        return self

    def remove(self) -> None:
        """Removes every hook and closes the session if this tracer opened it. Idempotent."""
        self._active = False
        self._teardown()
        self._installed = False

    def _teardown(self) -> None:
        try:
            for handle in self._handles:
                handle.remove()  # type: ignore[attr-defined]
        finally:
            self._handles.clear()
            if getattr(self.model, _TRACER_ATTR, None) is self:
                delattr(self.model, _TRACER_ATTR)
            self._lane.reset()
            self._lane.buf = self._lane.host = None
            self._lane.counts_host = self._lane.counts_dev = self._lane.columns = None
            self._lane.coords.clear()
            if self._owns_session and self._lib is not None:
                self._owns_session = False
                self._lib.session_close()

    def __enter__(self) -> Tracer:
        return self.install()

    def __exit__(self, *exc: object) -> None:
        self.remove()

    @property
    def session_name(self) -> str | None:
        return self._lib.session_name() if self._lib is not None else None

    def summary(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "timing": self.timing,
            "hooked_modules": len(self.hooked),
            "steps": self.steps,
            "aborted_steps": self.aborted_steps,
            "packets": self.packets,
            "publish_errors": self.publish_errors,
            "syncs": self.syncs,
            "d2h_copies": self.d2h_copies,
            "errors": list(self.errors),
        }

    # ---- registration ------------------------------------------------------------------------
    def _selected(self, name: str, module: nn.Module) -> bool:
        keep = self._include if self._include is not None else default_filter(self.mode)
        if not keep(name, module):
            return False
        return self._exclude is None or not self._exclude(name, module)

    def _register(self) -> None:
        root = _Slot(type(self.model).__name__, F.KIND_MODEL, stats=False)
        self._handles.append(
            self.model.register_forward_pre_hook(
                functools.partial(self._enter_root, root), with_kwargs=True
            )
        )
        self._handles.append(
            self.model.register_forward_hook(functools.partial(self._exit, root), always_call=True)
        )
        for name, module in self.model.named_modules():
            if not name or module is self.model or not self._selected(name, module):
                continue
            slot = _Slot(name, F.KIND_AUTO, stats=True)
            self._handles.append(
                module.register_forward_pre_hook(functools.partial(self._enter, slot))
            )
            self._handles.append(
                module.register_forward_hook(functools.partial(self._exit, slot), always_call=True)
            )
            self.hooked.append(name)

    def _publish_meta(self) -> None:
        config = getattr(self.model, "config", None)
        model_id = (
            self._model_id or getattr(config, "_name_or_path", "") or type(self.model).__name__
        )
        n_layers = getattr(config, "num_hidden_layers", None)
        if not isinstance(n_layers, int):
            n_layers = sum(1 for name in self.hooked if is_block(name))
        manifest: dict[str, object] = {
            "producer": "tensortrace.torch_hook",
            "version": __version__,
            "mode": self.mode,
            "timing": self.timing,
            "max_samples": self._max_samples,
            "sketch_values": self._sketch_values,
            "hooked_modules": len(self.hooked),
            "device": str(self._device),
            "torch": torch.__version__,
            "transformers": _transformers_version(),
        }
        if self._device.type == "cuda":
            manifest["device_name"] = torch.cuda.get_device_name(self._device)
        dev_kind, _ = _device_code(self._device)
        self._lib.publish_session_meta(  # type: ignore[union-attr]
            str(model_id).replace("\0", "?"),
            dtype_tag=_DTYPE_TAGS.get(self._dtype, str(self._dtype).replace("torch.", "")),
            manifest=manifest,
            n_layers=max(0, min(int(n_layers), (1 << 32) - 1)),
            device_kind=dev_kind,
            seed=self._seed & ((1 << 64) - 1),
        )
        self.packets += 1

    # ---- hooks -------------------------------------------------------------------------------
    def _enter_root(self, slot: _Slot, module: nn.Module, args: tuple, kwargs: dict) -> None:
        if self._active:
            self._push(slot, True, args, kwargs)

    def _enter(self, slot: _Slot, module: nn.Module, args: tuple) -> None:
        if self._active:
            self._push(slot, False, args, None)

    def _push(self, slot: _Slot, root: bool, args: tuple, kwargs: dict | None) -> None:
        lane = self._lane
        try:
            stack = lane.stack
            step = lane.step
            if not stack:
                phase, n_tokens = self._step_phase(args, kwargs) if root else (F.PHASE_UNKNOWN, 0)
                stream = torch.cuda.current_stream(self._device) if self._cuda_timing else None
                step = lane.step = _Step(phase, n_tokens, stream)
            elif step is None:
                return
            rec = _Record(slot, len(stack), stack[-1] if stack else None, self._defaults)
            stack.append(rec)
            step.records.append(rec)
            if step.stream is not None:
                rec.ev0 = self._event(lane, step)
                rec.ev0.record(step.stream)  # type: ignore[attr-defined]
            else:
                rec.t0 = time.perf_counter_ns()
        except Exception as exc:  # never break the traced model
            self._fail(exc)

    def _exit(self, slot: _Slot, module: nn.Module, args: tuple, output: object) -> None:
        if not self._active:
            return
        t1 = time.perf_counter_ns()
        lane = self._lane
        try:
            stack = lane.stack
            step = lane.step
            if not stack or step is None:
                return
            if stack[-1].slot is not slot:
                # Frames above ours never saw their exit hook: the step's timing is unusable.
                depth = next(
                    (i for i in range(len(stack) - 1, -1, -1) if stack[i].slot is slot), -1
                )
                if depth < 0:
                    return
                del stack[depth + 1 :]
                step.aborted = True
            rec = stack.pop()
            if step.stream is not None:
                rec.ev1 = self._event(lane, step)
                rec.ev1.record(step.stream)  # type: ignore[attr-defined]
            else:
                rec.t1 = t1
            rec.seq = step.ended
            step.ended += 1
            if output is None and sys.exc_info()[1] is not None:
                step.aborted = True  # the forward raised; torch runs always_call hooks
            elif not step.aborted:
                tensor = _first_tensor(output)
                if tensor is not None:
                    self._describe(rec, tensor)
                    if slot.stats:
                        self._sample(lane, step, rec, tensor)
            if not stack:
                lane.step = None
                self._end_step(lane, step)
        except Exception as exc:
            self._fail(exc)

    # ---- per-call work -----------------------------------------------------------------------
    def _step_phase(self, args: tuple, kwargs: dict | None) -> tuple[int, int]:
        """(phase, n_tokens) of a call of the model, from its inputs and its KV cache."""
        kwargs = kwargs or {}
        ids = kwargs.get("input_ids")
        if ids is None and args and isinstance(args[0], torch.Tensor):
            ids = args[0]
        embeds = kwargs.get("inputs_embeds")
        if isinstance(ids, torch.Tensor) and ids.dim() >= 2:
            batch, q_len = int(ids.shape[0]), int(ids.shape[1])
        elif isinstance(embeds, torch.Tensor) and embeds.dim() >= 3:
            batch, q_len = int(embeds.shape[0]), int(embeds.shape[1])
        elif isinstance(ids, torch.Tensor) and ids.dim() == 1:
            batch, q_len = 1, int(ids.shape[0])
        else:
            return F.PHASE_UNKNOWN, 0
        past: int | None = None
        cache = kwargs.get("cache", kwargs.get("past_key_values"))
        if cache is not None:
            get_length = getattr(cache, "get_seq_length", None)
            if callable(get_length):
                with contextlib.suppress(Exception):
                    past = int(get_length())  # shape based for the HF caches: no device sync
        first = not self._seen_step
        self._seen_step = True
        if q_len > 1 or past == 0 or (past is None and first):
            return F.PHASE_PREFILL, batch * q_len
        return F.PHASE_DECODE, batch

    def _event(self, lane: _Lane, step: _Step) -> object:
        i = step.events
        step.events += 1
        if i == len(lane.events):
            lane.events.append(torch.cuda.Event(enable_timing=True))
        return lane.events[i]

    def _describe(self, rec: _Record, t: torch.Tensor) -> None:
        rec.shape = tuple(int(d) for d in t.shape)
        rec.numel = t.numel()
        rec.dtype = _DTYPE_CODES.get(t.dtype, F.DTYPE_OTHER)
        rec.dev_kind, rec.dev_index = _device_code(t.device)

    def _sample(self, lane: _Lane, step: _Step, rec: _Record, t: torch.Tensor) -> None:
        if not t.is_floating_point() or rec.numel == 0:
            return
        stride, count = strided_sample_count(rec.numel, self._max_samples)
        src = t.detach()
        if src.is_contiguous():
            sample = src.view(-1)[::stride]  # a view: nothing is copied yet
        else:
            sample = src[self._coords(lane, tuple(src.shape), stride, src.device)]
        row = len(step.counts)
        buf = self._buffer(lane, row + 1, src.device)
        buf[row, :count].copy_(sample)  # the only copy: <= max_samples values, cast to float32
        step.counts.append(count)
        rec.row, rec.count, rec.stride = row, count, stride

    def _coords(
        self, lane: _Lane, shape: tuple[int, ...], stride: int, device: torch.device
    ) -> tuple[torch.Tensor, ...]:
        key = (shape, stride, device)
        hit = lane.coords.get(key)
        if hit is None:
            with torch.inference_mode(False), torch.no_grad():
                index = torch.arange(0, math.prod(shape), stride, device=device)
                hit = torch.unravel_index(index, shape)
            lane.coords[key] = hit
            if len(lane.coords) > _COORD_CACHE:
                lane.coords.popitem(last=False)
        else:
            lane.coords.move_to_end(key)
        return hit

    def _buffer(self, lane: _Lane, rows: int, device: torch.device) -> torch.Tensor:
        buf = lane.buf
        if buf is not None and rows <= buf.shape[0]:
            return buf
        have = buf.shape[0] if buf is not None else 0
        target = buf.device if buf is not None else device
        with torch.inference_mode(False), torch.no_grad():
            grown = torch.empty(
                (max(64, rows, 2 * have), self._max_samples), dtype=torch.float32, device=target
            )
            if buf is not None and rows > 1:
                grown[: rows - 1].copy_(buf[: rows - 1])
            if lane.columns is None or lane.columns.device != target:
                lane.columns = torch.arange(self._max_samples, dtype=torch.int32, device=target)
        lane.buf = grown
        return grown

    # ---- end of step: one batched computation, one copy, one sync -----------------------------
    def _counts(self, lane: _Lane, counts: list[int], device: torch.device) -> torch.Tensor:
        n = len(counts)
        if device.type != "cuda":
            return torch.tensor(counts, dtype=torch.int32, device=device)
        if lane.counts_host is None or lane.counts_host.numel() < n:
            with torch.inference_mode(False), torch.no_grad():
                size = max(256, 2 * n)
                lane.counts_host = torch.empty(size, dtype=torch.int32, pin_memory=True)
                lane.counts_dev = torch.empty(size, dtype=torch.int32, device=device)
        lane.counts_host[:n].copy_(torch.tensor(counts, dtype=torch.int32))
        lane.counts_dev[:n].copy_(lane.counts_host[:n], non_blocking=True)  # type: ignore[index]
        return lane.counts_dev[:n]  # type: ignore[index]

    def _fetch(self, lane: _Lane, step: _Step, parts: list[torch.Tensor]) -> list[float]:
        if not parts:
            if step.stream is not None:
                step.records[0].ev1.synchronize()  # type: ignore[union-attr]
                self.syncs += 1
            return []
        flat = parts[0] if len(parts) == 1 else torch.cat(parts)
        if flat.device.type != "cuda":
            return flat.tolist()
        n = flat.numel()
        if lane.host is None or lane.host.numel() < n:
            with torch.inference_mode(False), torch.no_grad():
                lane.host = torch.empty(max(n, 4096), dtype=torch.float32, pin_memory=True)
        host = lane.host[:n]
        host.copy_(flat, non_blocking=True)
        current = torch.cuda.current_stream(flat.device)
        current.synchronize()
        self.syncs += 1
        self.d2h_copies += 1
        if step.stream is not None and step.stream != current:
            step.records[0].ev1.synchronize()  # type: ignore[union-attr]
        return host.tolist()

    def _end_step(self, lane: _Lane, step: _Step) -> None:
        if step.aborted:
            self.aborted_steps += 1
            return
        records = step.records
        rows = len(step.counts)
        parts: list[torch.Tensor] = []
        sketch_base = 0
        if rows:
            buf = lane.buf
            assert buf is not None and lane.columns is not None
            counts = self._counts(lane, step.counts, buf.device)
            samples = buf[:rows, : max(step.counts)]
            parts.append(batched_stats(samples, counts, self._eps, lane.columns).reshape(-1))
            sketch_base = rows * N_STATS
            if self._sketch_values:
                parts.append(sketch_gather(samples, counts, self._sketch_values).reshape(-1))
        host = self._fetch(lane, step, parts)

        if step.stream is not None:
            for rec in records:
                ms = rec.ev0.elapsed_time(rec.ev1)  # type: ignore[union-attr]
                rec.incl = max(0, round(ms * 1e6))
        else:
            for rec in records:
                rec.incl = max(0, rec.t1 - rec.t0)
        for rec in records:
            if rec.parent is not None:
                rec.parent.child += rec.incl
        root = records[0]
        self._publish_step(step, sorted(records, key=lambda r: r.seq), host, sketch_base, root)

    def _publish_step(
        self,
        step: _Step,
        records: list[_Record],
        host: list[float],
        sketch_base: int,
        root: _Record,
    ) -> None:
        lib = self._lib
        assert lib is not None
        timed = F.STATS_EXCLUSIVE_VALID | (F.STATS_GPU_TIMED if step.stream is not None else 0)
        k = self._sketch_values
        with self._lock:
            token = self._next_token
            self._next_token += 1
            self.steps += 1
            self._call(False, lib.begin_token, token, step.phase)
            for rec in records:
                s = F.LayerStats()
                s.name = rec.slot.name_bytes
                s.layer_index = F.LAYER_INDEX_AUTO
                s.layer_kind = rec.slot.kind
                s.device_kind, s.device_index = rec.dev_kind, rec.dev_index
                s.dtype = rec.dtype
                s.phase = step.phase
                s.token_index = token
                s.shape_ndim = len(rec.shape)
                for i, d in enumerate(rec.shape[: F.MAX_SHAPE_DIMS]):
                    s.shape[i] = d
                s.numel = rec.numel
                s.inclusive_ns = rec.incl
                s.exclusive_ns = max(0, rec.incl - rec.child)
                s.depth = rec.depth
                valid = timed
                if rec.row >= 0:
                    v = host[rec.row * N_STATS : (rec.row + 1) * N_STATS]
                    s.sample_count, s.nan_count, s.inf_count = int(v[0]), int(v[1]), int(v[2])
                    s.mean, s.stddev, s.rms = v[4], v[5], v[6]
                    s.min_val, s.max_val, s.abs_max, s.sparsity = v[7], v[8], v[9], v[10]
                    valid |= F.STATS_BASIC
                    if v[12] > 0:
                        s.kurtosis = v[11]
                        valid |= F.STATS_EXTRAS
                s.stats_valid = valid
                self._call(True, lib.publish_layer_stats, s)
                if k and rec.row >= 0:
                    step_k, length = sketch_layout(rec.count, k)
                    base = sketch_base + rec.row * k
                    self._call(
                        True,
                        lib.publish_sketch,
                        rec.slot.name_bytes,
                        array.array("f", host[base : base + length]),
                        phase=step.phase,
                        token_index=token,
                        dtype=rec.dtype,
                        stride=rec.stride * step_k,
                        numel=rec.numel,
                    )
            n_tokens = step.n_tokens if step.n_tokens > 0 else 1
            self._call(True, lib.end_token, token, step.phase, n_tokens, max(1, root.incl))

    def _call(
        self, packet: bool, fn: Callable[..., object], *args: object, **kwargs: object
    ) -> None:
        try:
            fn(*args, **kwargs)
            if packet:
                self.packets += 1
        except F.TensorTraceError as exc:
            self.publish_errors += 1
            if self.strict:
                raise
            self._warn_once("publish", f"tensortrace: publishing failed ({exc}); continuing")

    # ---- failures ----------------------------------------------------------------------------
    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            warnings.warn(message, RuntimeWarning, stacklevel=3)

    def _fail(self, exc: BaseException) -> None:
        self.errors.append(f"{type(exc).__name__}: {exc}")
        self._lane.reset()
        if self.strict:
            raise exc
        self._active = False
        self._warn_once("internal", f"tensortrace: tracing disabled after an internal error: {exc}")


@contextlib.contextmanager
def trace_session(model: nn.Module, mode: str = "fast", **options: object) -> Iterator[Tracer]:
    """Traces ``model`` inside the ``with`` block (see :class:`Tracer` for the options); every
    hook is removed in ``finally``, also when the block or the model raises."""
    tracer = Tracer(model, mode, **options)  # type: ignore[arg-type]
    tracer.install()
    try:
        yield tracer
    finally:
        tracer.remove()


def synthetic_tiny_model(
    *,
    seed: int = 0,
    layers: int = 2,
    hidden: int = 64,
    heads: int = 4,
    kv_heads: int = 2,
    intermediate: int = 128,
    vocab: int = 256,
    max_positions: int = 512,
    attn_implementation: str = "eager",
    dtype: torch.dtype = torch.float32,
) -> nn.Module:
    """A randomly initialised Qwen2-architecture causal LM for offline tests and demos (needs
    ``transformers``; nothing is downloaded). The weights depend only on ``seed``; the caller's
    RNG state is left untouched."""
    import transformers

    config = transformers.Qwen2Config(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        max_position_embeddings=max_positions,
        tie_word_embeddings=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=None,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = transformers.Qwen2ForCausalLM(config)
    model.set_attn_implementation(attn_implementation)
    model.config._name_or_path = f"tensortrace/synthetic-tiny-qwen2-{layers}L"
    return model.to(dtype).eval()
