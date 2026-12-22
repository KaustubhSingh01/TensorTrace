"""PyTorch producer (``tensortrace.torch_hook``).

Runs on a synthetic tiny Qwen2 model built offline (CPU always, CUDA when a GPU is present).
Traced packets are read back with the production C++ ``ShmReader`` (``tt_ring_dump``); the
statistics are checked against the C library's own ``ttrc_compute_stats_f32``.
"""

from __future__ import annotations

import array
import json
import math
import sys

import pytest
from conftest import ring_name
from ringdump import decoded, dump_ring, shm_path
from tensortrace import _ffi as F

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
TH = pytest.importorskip("tensortrace.torch_hook")
nn = torch.nn

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="TensorTrace rings are POSIX shared memory (Linux)"
)

LAYERS = 2
PROMPT = [[1, 5, 9, 14, 3, 7, 22]]
STAT_NAMES = ("mean", "stddev", "rms", "sparsity", "kurtosis")
EXACT_NAMES = ("min_val", "max_val", "abs_max")


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tiny():
    model = TH.synthetic_tiny_model(seed=0, layers=LAYERS)
    # transformers installs its own output-capturing hooks on the first forward: run one now so
    # that hook counts below only change because of the tracer.
    with torch.no_grad():
        model(torch.tensor(PROMPT))
    return model


def prompt(device: str = "cpu"):
    ids = torch.tensor(PROMPT, device=device)
    return ids, torch.ones_like(ids)


def generate(model, tokens: int, *, device: str = "cpu", **kw):
    ids, mask = prompt(device)
    kw.setdefault("do_sample", False)
    return model.generate(ids, attention_mask=mask, max_new_tokens=tokens, **kw)


def hook_count(model) -> int:
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())


def traced_packets(ffi, exe, tmp_path, model, run, *, mode="fast", **opts):
    """Runs ``run()`` under ``trace_session`` on a ring of our own and reads it back."""
    name = ring_name("torch")
    ffi.session_open(4096, name)
    with TH.trace_session(model, mode, lib=ffi, strict=True, **opts) as tracer:
        result = run()
    dump = dump_ring(exe, name, tmp_path / f"{mode}.jsonl")
    assert dump.returncode == 0, (dump.events, dump.stderr)
    s = dump.summary
    assert (s["dropped"], s["corrupt"], s["sanitized"]) == (0, 0, 0), s
    assert s["read"] == len(dump.packets) == tracer.packets
    assert ffi.session_close() and not shm_path(name).exists()
    return tracer, result, [decoded(p) for p in dump.packets]


def manifest_of(meta: dict) -> dict:
    words = {i: bits for i, bits in meta["data_nz"]}
    n = meta["data_count"]
    raw = b"".join(words.get(i, 0).to_bytes(4, "little") for i in range((n + 3) // 4))
    return json.loads(raw[:n].decode("utf-8"))


def by_type(packets: list[dict], kind: int) -> list[dict]:
    return [p for p in packets if p["packet_type"] == kind]


def steps_of(packets: list[dict]) -> list[list[dict]]:
    """The LayerStats packets of each step, in publication order, keyed by token index."""
    tokens = sorted({p["token_index"] for p in by_type(packets, F.PKT_TOKEN_BOUNDARY)})
    layers = by_type(packets, F.PKT_LAYER_STATS)
    return [[p for p in layers if p["token_index"] == t] for t in tokens]


def same_float(a: float, b: float, rel: float = 1e-6) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return a == b or math.isclose(a, b, rel_tol=rel, abs_tol=1e-30)


def assert_stats_like_c(got: dict, want, what: str) -> None:
    """``got``: a decoded packet or a dict of batched_stats columns; ``want``: ttrc_layer_stats."""
    assert got["sample_count"] == want.sample_count, what
    assert (got["nan_count"], got["inf_count"]) == (want.nan_count, want.inf_count), what
    for name in EXACT_NAMES:
        g, w = got[name], getattr(want, name)
        assert (math.isnan(g) and math.isnan(w)) or g == w, (what, name, g, w)
    for name in STAT_NAMES:
        g, w = got[name], getattr(want, name)
        assert same_float(g, w), (what, name, g, w)
    assert bool(got["stats_valid"] & F.STATS_EXTRAS) == bool(want.stats_valid & F.STATS_EXTRAS), (
        what
    )


def expected_frames() -> list[tuple[str, int, int]]:
    """(name, depth, kind) of one fast-mode step of the tiny model, in end (publication) order."""
    out: list[tuple[str, int, int]] = []
    for i in range(LAYERS):
        out += [
            (f"model.layers.{i}.input_layernorm", 2, F.KIND_NORM),
            (f"model.layers.{i}.post_attention_layernorm", 2, F.KIND_NORM),
            (f"model.layers.{i}", 1, F.KIND_BLOCK),
        ]
    return out + [
        ("model.norm", 1, F.KIND_NORM),
        ("lm_head", 1, F.KIND_LM_HEAD),
        ("Qwen2ForCausalLM", 0, F.KIND_MODEL),
    ]


# --------------------------------------------------------------------------------------------
# Selection and lifecycle
# --------------------------------------------------------------------------------------------
def test_default_selection_is_blocks_norms_and_lm_head(tiny):
    fast = [n for n, m in tiny.named_modules() if TH.default_filter("fast")(n, m)]
    deep = [n for n, m in tiny.named_modules() if TH.default_filter("deep")(n, m)]
    blocks = [f"model.layers.{i}" for i in range(LAYERS)]
    want_fast, want_deep = [], []
    for b in blocks:
        norms = [f"{b}.input_layernorm", f"{b}.post_attention_layernorm"]
        want_fast += [b, *norms]
        want_deep += [b, f"{b}.self_attn", f"{b}.mlp", *norms]
    assert fast == [*want_fast, "model.norm", "lm_head"]
    assert deep == [*want_deep, "model.norm", "lm_head"]
    with pytest.raises(ValueError):
        TH.default_filter("turbo")


def test_include_exclude_and_double_install(tiny, producer):
    before = hook_count(tiny)
    name = ring_name("select")
    tracer = TH.Tracer(
        tiny, lib=producer, shm_name=name, include=r"model\.layers\.\d+", exclude=[r".*\.1"]
    )
    with tracer:
        assert tracer.hooked == ["model.layers.0"]
        assert producer.session_name() == name
        with pytest.raises(RuntimeError, match="already being traced"):
            TH.Tracer(tiny, lib=producer).install()
        with pytest.raises(RuntimeError, match="already installed"):
            tracer.install()
    assert not producer.session_is_open(), "the tracer closes the session it opened"
    assert hook_count(tiny) == before
    for bad in ({"mode": "turbo"}, {"max_samples": 0}, {"sketch": True, "sketch_values": 0}):
        with pytest.raises(ValueError):
            TH.Tracer(tiny, **bad)
    with pytest.raises(TypeError):
        TH.Tracer(object())


def test_hooks_are_removed_when_the_block_or_the_model_raises(
    tiny, producer, ring_dump_exe, tmp_path
):
    before = hook_count(tiny)
    with pytest.raises(KeyError):
        with TH.trace_session(tiny, lib=producer, shm_name=ring_name("raise")) as tracer:
            assert hook_count(tiny) == before + 2 * (len(tracer.hooked) + 1)
            raise KeyError("body failed")
    assert hook_count(tiny) == before
    assert not hasattr(tiny, "_tensortrace_tracer")
    assert not producer.session_is_open()

    name = ring_name("abort")
    producer.session_open(1024, name)
    with TH.trace_session(tiny, lib=producer, strict=True) as tracer:
        with pytest.raises(IndexError):
            tiny(torch.tensor([[10**6]]))  # token id outside the vocabulary
        assert (tracer.aborted_steps, tracer.steps) == (1, 0)
        with torch.no_grad():
            tiny(prompt()[0])
        assert (tracer.aborted_steps, tracer.steps) == (1, 1)
    assert hook_count(tiny) == before
    packets = [decoded(p) for p in dump_ring(ring_dump_exe, name, tmp_path / "a.jsonl").packets]
    assert [p["packet_type"] for p in packets[:1]] == [F.PKT_SESSION_META]
    tbs = by_type(packets, F.PKT_TOKEN_BOUNDARY)
    assert [(t["token_index"], t["phase"]) for t in tbs] == [(0, F.PHASE_PREFILL)]
    assert len(by_type(packets, F.PKT_LAYER_STATS)) == len(expected_frames())
    assert producer.session_close()


# --------------------------------------------------------------------------------------------
# Fast mode end to end
# --------------------------------------------------------------------------------------------
def test_fast_mode_round_trips_through_the_cpp_reader(tiny, ffi, ring_dump_exe, tmp_path):
    plain = generate(tiny, 4)
    tracer, traced, packets = traced_packets(
        ffi, ring_dump_exe, tmp_path, tiny, lambda: generate(tiny, 4)
    )
    assert torch.equal(plain, traced), "tracing must not change the model's output"
    assert tracer.timing == "perf_counter" and tracer.steps == 4 and tracer.errors == []

    meta = packets[0]
    assert meta["packet_type"] == F.PKT_SESSION_META
    assert (meta["name"], meta["tag"]) == ("tensortrace/synthetic-tiny-qwen2-2L", "f32")
    assert meta["layer_index"] == LAYERS and meta["device_kind"] == F.DEV_CPU
    manifest = manifest_of(meta)
    assert manifest["producer"] == "tensortrace.torch_hook" and manifest["mode"] == "fast"
    assert manifest["timing"] == "perf_counter" and manifest["max_samples"] == 65536
    assert manifest["hooked_modules"] == 3 * LAYERS + 2 and manifest["sketch_values"] == 0

    tbs = by_type(packets, F.PKT_TOKEN_BOUNDARY)
    assert [t["token_index"] for t in tbs] == [0, 1, 2, 3]
    assert [t["phase"] for t in tbs] == [F.PHASE_PREFILL] + [F.PHASE_DECODE] * 3
    assert [t["sample_count"] for t in tbs] == [len(PROMPT[0]), 1, 1, 1]
    assert (
        by_type(packets, F.PKT_ACTIVATION_SKETCH) == [] and by_type(packets, F.PKT_ATTN_HEAD) == []
    )

    frames = expected_frames()
    for step, (tb, layers) in enumerate(zip(tbs, steps_of(packets), strict=True)):
        assert [(p["name"], p["depth"], p["layer_kind"]) for p in layers] == frames
        root = layers[-1]
        assert tb["inclusive_ns"] == root["inclusive_ns"] > 0, "step latency = model call time"
        assert sum(p["exclusive_ns"] for p in layers) == root["inclusive_ns"], "no double counting"
        q = len(PROMPT[0]) if step == 0 else 1
        for p in layers:
            assert p["phase"] == tb["phase"] and p["device_kind"] == F.DEV_CPU
            assert p["dtype"] == F.DTYPE_F32
            assert p["stats_valid"] & F.STATS_EXCLUSIVE_VALID
            assert not p["stats_valid"] & F.STATS_GPU_TIMED
            assert p["inclusive_ns"] >= p["exclusive_ns"] >= 0
            if p is root:
                assert not p["stats_valid"] & F.STATS_BASIC
                continue
            assert p["stats_valid"] & F.STATS_BASIC and p["stats_valid"] & F.STATS_EXTRAS
            assert p["sample_count"] == p["numel"] == math.prod(p["shape"][: p["shape_ndim"]])
            assert p["nan_count"] == p["inf_count"] == 0 and p["anomaly_mask"] == 0
            width = 256 if p["name"] == "lm_head" else 64
            assert p["shape"][: p["shape_ndim"]][-1] == width
            if p["name"] != "lm_head":
                assert p["shape"][: p["shape_ndim"]] == [1, q, width]
            assert p["min_val"] <= p["mean"] <= p["max_val"]
            assert p["abs_max"] == max(-p["min_val"], p["max_val"])


def test_batched_statistics_equal_ttrc_compute_stats(ffi):
    gen = torch.Generator().manual_seed(7)
    nan, inf = math.nan, math.inf
    rows = [
        torch.randn(1000, generator=gen).tolist(),
        [0.0, 1e-7, -1e-7, 1e-6, 2e-6, -3.0, 5.0, 0.0],
        [nan, inf, -inf, 1.0, 2.0, nan, 3.5],
        [nan, nan, nan],
        [inf, -inf, inf],
        [2.5],
        [0.1] * 1000,
        [1e30, -1e30, 3e29, 7e28],
        [1e-45, 2e-45, -1e-44, 0.0],
        (torch.randn(4096, generator=gen) * 40 + 3).tolist(),
    ]
    width = max(len(r) for r in rows)
    samples = torch.full((len(rows), width), 123.0)  # padding must be ignored
    for i, r in enumerate(rows):
        samples[i, : len(r)] = torch.tensor(r, dtype=torch.float32)
    counts = torch.tensor([len(r) for r in rows], dtype=torch.int32)
    got = TH.batched_stats(samples, counts, ffi.sparsity_eps()).tolist()
    for i, r in enumerate(rows):
        want = ffi.compute_stats_f32(array.array("f", r))
        g = dict(zip(TH.STAT_FIELDS, got[i], strict=True))
        g["sample_count"] = int(g["count"])
        g["nan_count"], g["inf_count"] = int(g["nan_count"]), int(g["inf_count"])
        g["stats_valid"] = F.STATS_EXTRAS if g["kurtosis_valid"] else 0
        assert_stats_like_c(g, want, f"row {i}")


class _Emit(nn.Module):
    def __init__(self, value) -> None:
        super().__init__()
        self.value = value

    def forward(self, x):
        return self.value


class _Outputs(nn.Module):
    def __init__(self, values) -> None:
        super().__init__()
        self.parts = nn.ModuleList(_Emit(v) for v in values)

    def forward(self, x):
        return [part(x) for part in self.parts]


def test_traced_statistics_use_the_c_sampling_rule(ffi, ring_dump_exe, tmp_path):
    gen = torch.Generator().manual_seed(3)
    big = torch.randn(100_003, generator=gen)
    big[::997] = math.nan
    big[4] = math.inf  # even indices are sampled (stride 2)
    big[100_000] = -math.inf
    base = torch.randn(300, 401, generator=gen)
    values = [
        big,  # contiguous, sampled with stride 2
        base.t(),  # non-contiguous view: sampled by index, never copied whole
        (torch.randn(70_000, generator=gen) * 3).to(torch.bfloat16),
        torch.tensor([[0.0, -2.0], [7.5, 1e-9]]),
    ]
    model = _Outputs(values)
    _, _, packets = traced_packets(
        ffi,
        ring_dump_exe,
        tmp_path,
        model,
        lambda: model(torch.zeros(1, 3)),
        include=r"parts\.\d+",
    )
    layers = steps_of(packets)[0][:-1]
    assert [p["name"] for p in layers] == [f"parts.{i}" for i in range(len(values))]
    dtypes = [F.DTYPE_F32, F.DTYPE_F32, F.DTYPE_BF16, F.DTYPE_F32]
    for p, v, dtype in zip(layers, values, dtypes, strict=True):
        flat = v.contiguous().view(-1).float()
        want = ffi.compute_stats_f32(array.array("f", flat.tolist()), max_samples=65536)
        assert p["numel"] == v.numel() and p["dtype"] == dtype
        assert p["shape"][: p["shape_ndim"]] == list(v.shape)
        assert_stats_like_c(p, want, p["name"])
    assert layers[0]["sample_count"] == 50_002 and layers[0]["nan_count"] > 0
    assert layers[0]["inf_count"] == 2
    assert layers[1]["sample_count"] == 60_150


def test_tracing_never_touches_the_rng(tiny, producer, monkeypatch):
    def run(traced: bool):
        torch.manual_seed(1234)
        if traced:
            with TH.trace_session(tiny, lib=producer, shm_name=ring_name("rng"), strict=True) as t:
                out = generate(tiny, 8, do_sample=True)
            assert t.steps == 8
        else:
            out = generate(tiny, 8, do_sample=True)
        return out, torch.get_rng_state()

    plain_out, plain_state = run(False)

    def forbidden(*args, **kwargs):
        raise AssertionError("tracing must not call torch.randperm")

    monkeypatch.setattr(torch, "randperm", forbidden)
    traced_out, traced_state = run(True)
    assert torch.equal(plain_out, traced_out), "sampled tokens differ"
    assert torch.equal(plain_state, traced_state), "torch.get_rng_state() differs"


class _Leaf(nn.Module):
    def forward(self, x):
        return torch.tanh(x @ x) + 1


class _Node(nn.Module):
    def __init__(self, leaf: nn.Module) -> None:
        super().__init__()
        self.leaf = leaf

    def forward(self, x, depth: int = 2):
        y = self.leaf(x)
        return self(y, depth - 1) if depth else y


class _Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.leaf = _Leaf()
        self.a = _Node(self.leaf)  # the leaf is shared by a, b and the net itself
        self.b = _Node(self.leaf)

    def forward(self, x):
        return self.b(self.a(x)) + self.leaf(x)


def test_reentrant_stack_times_shared_and_recursive_calls(ffi, ring_dump_exe, tmp_path):
    net = _Net()
    x = torch.full((96, 96), 0.01)
    _, _, packets = traced_packets(
        ffi, ring_dump_exe, tmp_path, net, lambda: net(x), include=["leaf", "a", "b"]
    )
    layers = steps_of(packets)[0]
    chain = [("leaf", 2), ("leaf", 3), ("leaf", 4)]
    want = [*chain, ("a", 3), ("a", 2), ("a", 1)] + [*chain, ("b", 3), ("b", 2), ("b", 1)]
    want += [("leaf", 1), ("_Net", 0)]
    assert [(p["name"], p["depth"]) for p in layers] == want
    for p in layers:
        assert p["inclusive_ns"] >= p["exclusive_ns"] >= 0
    root = layers[-1]
    assert sum(p["exclusive_ns"] for p in layers) == root["inclusive_ns"]
    # a(depth 0) contains exactly one leaf call: its exclusive time excludes it
    a0, leaf4 = layers[3], layers[2]
    assert a0["exclusive_ns"] == a0["inclusive_ns"] - leaf4["inclusive_ns"]


def test_deep_mode_publishes_attention_and_mlp_stats_and_sketches(
    tiny, ffi, ring_dump_exe, tmp_path
):
    captured: dict[str, list] = {}

    def keep(name):
        def hook(module, args, output):
            t = output[0] if isinstance(output, tuple) else output
            captured.setdefault(name, []).append(t.detach().clone())

        return hook

    handles = [
        m.register_forward_hook(keep(n)) for n, m in tiny.named_modules() if n.endswith(".mlp")
    ]
    try:
        tracer, _, packets = traced_packets(
            ffi, ring_dump_exe, tmp_path, tiny, lambda: generate(tiny, 3), mode="deep"
        )
    finally:
        for h in handles:
            h.remove()
    assert manifest_of(packets[0])["sketch_values"] == 256
    layers = by_type(packets, F.PKT_LAYER_STATS)
    sketches = by_type(packets, F.PKT_ACTIVATION_SKETCH)
    stats = [p for p in layers if p["stats_valid"] & F.STATS_BASIC]
    assert len(sketches) == len(stats) == 3 * (5 * LAYERS + 2)
    assert {p["name"] for p in layers} >= {"model.layers.0.self_attn", "model.layers.1.mlp"}
    for sk in sketches:
        assert sk["data_count"] == sk["sample_count"] <= 256 and sk["numel"] > 0
    # the sketch of an MLP output holds exactly its evenly spaced elements
    for step, token in enumerate(sorted({s["token_index"] for s in sketches})):
        for name in ("model.layers.0.mlp", "model.layers.1.mlp"):
            sk = next(s for s in sketches if s["name"] == name and s["token_index"] == token)
            flat = captured[name][step].reshape(-1)
            assert sk["numel"] == flat.numel()
            assert sk["data"] == flat[:: sk["aux_u64"]][:256].tolist()


# --------------------------------------------------------------------------------------------
# CUDA
# --------------------------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_cuda_fast_mode_one_copy_and_one_sync_per_step(ffi, ring_dump_exe, tmp_path, monkeypatch):
    model = TH.synthetic_tiny_model(seed=0, layers=LAYERS, dtype=torch.bfloat16).to("cuda")
    plain = generate(model, 6, device="cuda")
    syncs = []
    original = torch.cuda.Stream.synchronize

    def counting(self):
        syncs.append(1)
        return original(self)

    monkeypatch.setattr(torch.cuda.Stream, "synchronize", counting)
    tracer, traced, packets = traced_packets(
        ffi, ring_dump_exe, tmp_path, model, lambda: generate(model, 6, device="cuda")
    )
    assert torch.equal(plain, traced)
    assert tracer.timing == "cuda_event" and tracer.steps == 6
    assert tracer.syncs == tracer.d2h_copies == len(syncs) == 6, "one sync + one copy per step"
    meta = packets[0]
    assert meta["tag"] == "bf16" and meta["device_kind"] == F.DEV_CUDA
    assert manifest_of(meta)["timing"] == "cuda_event"
    for layers in steps_of(packets):
        assert [p["name"] for p in layers] == [n for n, _, _ in expected_frames()]
        root = layers[-1]
        total = sum(p["exclusive_ns"] for p in layers)
        assert root["inclusive_ns"] <= total <= root["inclusive_ns"] + 1000 * len(layers)
        for p in layers:
            assert (
                p["stats_valid"] & F.STATS_GPU_TIMED and p["stats_valid"] & F.STATS_EXCLUSIVE_VALID
            )
            assert p["device_kind"] == F.DEV_CUDA and p["inclusive_ns"] >= p["exclusive_ns"]
            if p is not root:
                assert p["dtype"] == F.DTYPE_BF16 and p["stats_valid"] & F.STATS_BASIC
                assert p["sample_count"] == p["numel"] and p["nan_count"] == 0
