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
import warnings

import pytest
from conftest import ring_name
from ringdump import decoded, dump_ring, from_bits, shm_path
from tensortrace import _ffi as F

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
TH = pytest.importorskip("tensortrace.torch_hook")
nn = torch.nn

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="TensorTrace rings are POSIX shared memory (Linux)"
)

LAYERS = 2
HEADS = 4
PROMPT = [[1, 5, 9, 14, 3, 7, 22]]
LONG_PROMPT = [[(7 * i + 3) % 250 + 2 for i in range(40)]]  # > 32 keys: tiles are downsampled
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


def generate(model, tokens: int, *, device: str = "cpu", ids=None, **kw):
    ids = torch.tensor(PROMPT if ids is None else ids, device=device)
    kw.setdefault("do_sample", False)
    return model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=tokens, **kw)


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


def tile_of(p: dict) -> list[list[float]]:
    """The attention tile of a decoded packet (row r, column c at data[r * 32 + c])."""
    words = {i: bits for i, bits in p["data_nz"]}
    dim = F.MAX_ATTN_DIM
    return [
        [from_bits(words.get(r * dim + c, 0)) for c in range(p["attn_cols"])]
        for r in range(p["attn_rows"])
    ]


def capture_attention(model):
    """Records the full attention probabilities [B, H, Q, K] of every self_attn call."""
    captured: dict[str, list] = {}

    def keep(name):
        def hook(module, args, output):
            captured.setdefault(name, []).append(output[1].detach().clone())

        return hook

    handles = [
        m.register_forward_hook(keep(n))
        for n, m in model.named_modules()
        if n.endswith(".self_attn")
    ]
    return captured, handles


def reference_metrics(w) -> list[tuple[float, float, float]]:
    """(entropy, max weight, sink mass) per head of w [H, Q, K], in float64 on the CPU."""
    p = w.detach().cpu().double()
    entropy = torch.special.entr(p).sum(dim=-1).mean(dim=-1)
    peak = p.amax(dim=(1, 2))
    sink = p[:, :, 0].mean(dim=-1)
    return list(zip(entropy.tolist(), peak.tolist(), sink.tolist(), strict=True))


def close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-7)


def c_library_tiles(ffi, exe, tmp_path, items) -> list[dict]:
    """Publishes full [Q, K] matrices through ``ttrc_publish_attn_tile``, which downsamples
    them itself, and returns the packets read back by the C++ reader."""
    name = ring_name("cref")
    ffi.session_open(4096, name)
    for layer, token, phase, head, heads, full in items:
        q, k = full.shape
        data = array.array("f", full.float().reshape(-1).tolist())
        ffi.publish_attn_tile(
            layer, data, q, k, token_index=token, phase=phase, head_idx=head, total_heads=heads
        )
    dump = dump_ring(exe, name, tmp_path / "cref.jsonl")
    assert dump.returncode == 0 and dump.summary["read"] == len(items), dump.events
    assert ffi.session_close()
    return [decoded(p) for p in dump.packets]


def check_attention(ffi, exe, tmp_path, packets, captured, shown, shapes) -> None:
    """AttnHead tiles and metrics against the captured weights: metrics against a float64
    reference, tiles bit for bit against the C library's own downsampling."""
    tbs = by_type(packets, F.PKT_TOKEN_BOUNDARY)
    heads = by_type(packets, F.PKT_ATTN_HEAD)
    assert len(tbs) == len(shapes) and len(heads) == len(shapes) * LAYERS * shown
    layer_stats = {
        (p["name"], p["token_index"]): p
        for p in by_type(packets, F.PKT_LAYER_STATS)
        if p["name"].endswith(".self_attn")
    }
    items, it = [], iter(heads)
    for step, (tb, (q_len, k_len)) in enumerate(zip(tbs, shapes, strict=True)):
        token, phase = tb["token_index"], tb["phase"]
        assert phase == (F.PHASE_PREFILL if q_len > 1 else F.PHASE_DECODE)
        for layer in range(LAYERS):
            name = f"model.layers.{layer}.self_attn"
            full = captured[name][step][0]  # batch element 0: [H, Q, K]
            assert tuple(full.shape) == (HEADS, q_len, k_len)
            ref = reference_metrics(full)
            for h in range(shown):
                p = next(it)
                assert (p["name"], p["token_index"], p["phase"]) == (name, token, phase)
                assert (p["attn_head_idx"], p["attn_total_heads"]) == (h, HEADS)
                assert p["aux_u64"] == (q_len << 32) | k_len
                assert (p["attn_rows"], p["attn_cols"]) == (min(q_len, 32), min(k_len, 32))
                down = bool(p["flags"] & F.FLAG_ATTN_DOWNSAMPLED)
                assert down == (q_len > 32 or k_len > 32)
                assert (
                    p["stats_valid"] & F.STATS_ATTN_TILE and p["stats_valid"] & F.STATS_ATTN_METRICS
                )
                got = (p["attn_entropy"], p["attn_max"], p["attn_sink_mass"])
                assert all(close(g, w) for g, w in zip(got, ref[h], strict=True)), (got, ref[h])
                if not down:
                    assert tile_of(p) == full[h].float().tolist(), "a small tile is copied as is"
                items.append((name, token, phase, h, HEADS, full[h]))
            ls = layer_stats[(name, token)]
            assert ls["stats_valid"] & F.STATS_ATTN_METRICS and ls["attn_total_heads"] == HEADS
            layer_ref = (
                math.fsum(m[0] for m in ref) / HEADS,
                max(m[1] for m in ref),
                math.fsum(m[2] for m in ref) / HEADS,
            )
            got = (ls["attn_entropy"], ls["attn_max"], ls["attn_sink_mass"])
            assert all(close(g, w) for g, w in zip(got, layer_ref, strict=True)), (got, layer_ref)
    reference = c_library_tiles(ffi, exe, tmp_path, items)
    for p, r in zip(heads, reference, strict=True):
        assert (p["attn_rows"], p["attn_cols"], p["aux_u64"]) == (
            r["attn_rows"],
            r["attn_cols"],
            r["aux_u64"],
        )
        assert p["flags"] & F.FLAG_ATTN_DOWNSAMPLED == r["flags"] & F.FLAG_ATTN_DOWNSAMPLED
        assert p["data_nz"] == r["data_nz"], f"tile differs from the C downsampling: {p['name']}"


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
    bad_options = ({"mode": "turbo"}, {"max_samples": 0}, {"sketch": True, "sketch_values": 0})
    for bad in (*bad_options, {"max_heads": -1}, {"max_heads": 1 << 16}):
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
    assert tracer.timing == "cpu_clock" and tracer.steps == 4 and tracer.errors == []

    meta = packets[0]
    assert meta["packet_type"] == F.PKT_SESSION_META
    assert (meta["name"], meta["tag"]) == ("tensortrace/synthetic-tiny-qwen2-2L", "f32")
    assert meta["layer_index"] == LAYERS and meta["device_kind"] == F.DEV_CPU
    manifest = manifest_of(meta)
    assert manifest["producer"] == "tensortrace.torch_hook" and manifest["mode"] == "fast"
    assert manifest["timing_source"] == "cpu_clock" and manifest["max_samples"] == 65536
    assert manifest["backend"] == "pytorch"
    assert manifest["hooked_modules"] == 3 * LAYERS + 2 and manifest["sketch_values"] == 0

    tbs = by_type(packets, F.PKT_TOKEN_BOUNDARY)
    assert [t["token_index"] for t in tbs] == [0, 1, 2, 3]
    assert [t["phase"] for t in tbs] == [F.PHASE_PREFILL] + [F.PHASE_DECODE] * 3
    assert [t["sample_count"] for t in tbs] == [len(PROMPT[0]), 1, 1, 1]
    assert [t["stats_valid"] for t in tbs] == [0] * 4, "CPU-clock steps are not GPU timed"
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


def test_statistics_rows_are_reduced_per_width_class():
    # a decode step of a 0.5B model: norms / blocks of 896 values, lm_head of ~50k
    order, classes = TH.stats_layout([896, 896, 50646, 896, 5, 300])
    assert order == [4, 5, 0, 1, 3, 2]  # classes 256, 512, 1024, 65536
    assert classes == [(0, 1, 5), (1, 1, 300), (2, 3, 896), (5, 1, 50646)]
    assert TH.stats_layout([256, 1]) == ([0, 1], [(0, 2, 256)])
    assert TH.stats_layout([]) == ([], [])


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


def strict_json(line: str):
    """``json.loads`` that rejects NaN / Infinity, which RFC 8259 does not allow."""

    def reject(name: str):
        raise ValueError(f"non-RFC 8259 constant {name} in {line[:120]}")

    return json.loads(line, parse_constant=reject)


def test_injected_nan_exports_valid_jsonl(tiny, ffi, ring_dump_exe, tmp_path):
    """NaN injected into one activation spreads through the model; the ring carries NaN
    statistics, attention metrics, tiles and sketch values, and the production JSONL export
    (``tt::jsonl_header_line`` / ``tt::packet_to_json``) stays strict JSON: null for NaN."""

    def poison(module, args, output):
        out = output.clone()
        out[..., ::5] = math.nan
        return out

    handle = tiny.model.layers[0].post_attention_layernorm.register_forward_hook(poison)
    name = ring_name("nan")
    ffi.session_open(4096, name)
    try:
        with TH.trace_session(tiny, "deep", lib=ffi, strict=True) as tracer:
            with torch.no_grad():
                tiny(torch.tensor(PROMPT))
    finally:
        handle.remove()
    export = tmp_path / "export.jsonl"
    dump = dump_ring(ring_dump_exe, name, tmp_path / "nan.jsonl", jsonl=export)
    assert dump.returncode == 0 and dump.summary["read"] == tracer.packets, dump.events
    assert ffi.session_close()

    lines = export.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + tracer.packets
    records = [strict_json(line) for line in lines]  # every line: one strict JSON object
    header, packets = records[0], records[1:]
    assert (header["type"], header["format"]) == ("header", "tensortrace-jsonl")
    manifest = header["manifest"]
    assert manifest["model_id"] == "tensortrace/synthetic-tiny-qwen2-2L"
    assert (manifest["backend"], manifest["timing_source"]) == ("pytorch", "cpu_clock")
    assert manifest["producer_manifest"]["mode"] == "deep" and manifest["session"] == name

    def layer(kind: str, layer_name: str) -> dict:
        return next(p for p in packets if p["type"] == kind and p["layer"] == layer_name)

    norm = layer("layer_stats", "model.layers.0.post_attention_layernorm")
    assert 0 < norm["stats"]["nan_count"] < norm["stats"]["sample_count"]
    assert "nan" in norm["anomalies"] and norm["stats"]["mean"] is not None
    mlp = layer("layer_stats", "model.layers.1.mlp")  # downstream of the NaN: all NaN
    assert mlp["stats"]["nan_count"] == mlp["stats"]["sample_count"] > 0
    assert all(mlp["stats"][k] is None for k in ("mean", "std", "rms", "min", "max", "abs_max"))
    attn = layer("layer_stats", "model.layers.1.self_attn")
    assert attn["attn_metrics"] == {"entropy": None, "max": None, "sink_mass": None}
    head = layer("attn_head", "model.layers.1.self_attn")
    assert head["attn"]["rows"] == head["attn"]["cols"] == len(PROMPT[0])
    assert None in head["attn"]["tile"][0]
    sketch = layer("activation_sketch", "model.layers.1.mlp")
    assert sketch["sketch"]["nan_count"] == sketch["sketch"]["count"] > 0
    assert set(sketch["sketch"]["values"]) == {None}


def test_attention_downsampling_matches_the_c_rule():
    gen = torch.Generator().manual_seed(11)
    for q_len, k_len in ((1, 33), (1, 100), (40, 40), (33, 77), (64, 32), (5, 7)):
        full = torch.rand(3, q_len, k_len, generator=gen)
        full[0, :, 1::5] = math.nan  # NaN wins its bin
        tile = TH.downsample_tile(full)
        rows, cols = min(q_len, 32), min(k_len, 32)
        assert tuple(tile.shape) == (3, rows, cols) and tile.dtype == torch.float32
        for h in range(3):
            for i in range(rows):
                src = i if q_len <= 32 else (i * (q_len - 1) + 15) // 31
                row = full[h, src].tolist()
                if k_len <= 32:
                    want = row
                else:  # column 0 kept, then 31 max-pooled bins (NaN propagating)
                    want = [row[0]]
                    for b in range(31):
                        lo, hi = 1 + b * (k_len - 1) // 31, 1 + (b + 1) * (k_len - 1) // 31
                        part = row[lo:hi]
                        want.append(math.nan if any(map(math.isnan, part)) else max(part))
                got = tile[h, i].tolist()
                assert all(same_float(g, w, 0.0) for g, w in zip(got, want, strict=True))


def test_attention_metrics_are_exact_per_head():
    gen = torch.Generator().manual_seed(5)
    w = torch.softmax(torch.randn(4, 9, 13, generator=gen) * 3, dim=-1)
    w[2] = 0.0
    w[2, :, 0] = 1.0  # a pure sink head: entropy 0, sink mass 1
    w[3, 4, 6] = math.nan
    got = TH.attention_metrics(w, chunk=13 * 4 * 2).tolist()  # 2 query rows per chunk
    ref = reference_metrics(w)
    for h in range(3):
        assert all(close(g, r) for g, r in zip(got[h], ref[h], strict=True)), (h, got[h], ref[h])
    assert got[2] == [0.0, 1.0, 1.0]
    assert math.isnan(got[3][0]) and math.isnan(got[3][1]), "NaN weights give NaN metrics"


def test_deep_mode_attention_prefill_and_decode_match_the_c_library(
    tiny, ffi, ring_dump_exe, tmp_path
):
    """Prefill (Q == K) and decode (Q == 1) attention of the eager tiny model: 7 and 8 keys
    (tiles kept whole) and 40 and 41 keys (downsampled to 32 rows and columns, sink kept)."""

    def run():
        return generate(tiny, 2), generate(tiny, 2, ids=LONG_PROMPT)

    plain = run()
    captured, handles = capture_attention(tiny)
    try:
        tracer, traced, packets = traced_packets(
            ffi, ring_dump_exe, tmp_path, tiny, run, mode="deep", max_heads=3
        )
    finally:
        for h in handles:
            h.remove()
    assert all(torch.equal(a, b) for a, b in zip(plain, traced, strict=True))
    assert tracer.errors == [] and tracer.steps == 4
    manifest = manifest_of(packets[0])
    assert (manifest["max_heads"], manifest["attn_implementation"]) == (3, "eager")
    shapes = [(7, 7), (1, 8), (40, 40), (1, 41)]
    check_attention(ffi, ring_dump_exe, tmp_path, packets, captured, 3, shapes)
    # every head of a layer is published before the layer's own LayerStats packet
    order = [
        (p["packet_type"], p["name"]) for p in packets if p["name"] == "model.layers.1.self_attn"
    ]
    assert order[:4] == [(F.PKT_ATTN_HEAD, "model.layers.1.self_attn")] * 3 + [
        (F.PKT_LAYER_STATS, "model.layers.1.self_attn")
    ]


def test_deep_mode_without_attention_weights_warns_once(ffi, ring_dump_exe, tmp_path):
    model = TH.synthetic_tiny_model(seed=0, layers=LAYERS, attn_implementation="sdpa")
    with pytest.warns(RuntimeWarning, match="returned no attention weights") as caught:
        tracer, _, packets = traced_packets(
            ffi, ring_dump_exe, tmp_path, model, lambda: generate(model, 3), mode="deep"
        )
    assert len([w for w in caught if "attention weights" in str(w.message)]) == 1
    assert tracer.errors == [] and tracer.steps == 3
    assert manifest_of(packets[0])["attn_implementation"] == "sdpa"
    assert by_type(packets, F.PKT_ATTN_HEAD) == [], "no made-up attention data"
    attn = [p for p in by_type(packets, F.PKT_LAYER_STATS) if p["name"].endswith(".self_attn")]
    assert len(attn) == 3 * LAYERS
    for p in attn:
        assert p["stats_valid"] & F.STATS_BASIC and not p["stats_valid"] & F.STATS_ATTN_METRICS
        assert p["attn_total_heads"] == 0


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
    assert tracer.timing == "cuda_events" and tracer.steps == 6
    assert tracer.syncs == tracer.d2h_copies == len(syncs) == 6, "one sync + one copy per step"
    meta = packets[0]
    assert meta["tag"] == "bf16" and meta["device_kind"] == F.DEV_CUDA
    assert manifest_of(meta)["timing_source"] == "cuda_events"
    tbs = by_type(packets, F.PKT_TOKEN_BOUNDARY)
    assert [t["stats_valid"] for t in tbs] == [F.STATS_GPU_TIMED] * 6, "step latency: CUDA events"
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_cuda_deep_mode_attention_rides_in_the_single_copy(
    ffi, ring_dump_exe, tmp_path, monkeypatch
):
    model = TH.synthetic_tiny_model(seed=0, layers=LAYERS, dtype=torch.bfloat16).to("cuda")
    plain = generate(model, 3, device="cuda", ids=LONG_PROMPT)
    syncs = []
    original = torch.cuda.Stream.synchronize

    def counting(self):
        syncs.append(1)
        return original(self)

    monkeypatch.setattr(torch.cuda.Stream, "synchronize", counting)
    captured, handles = capture_attention(model)
    try:
        tracer, traced, packets = traced_packets(
            ffi,
            ring_dump_exe,
            tmp_path,
            model,
            lambda: generate(model, 3, device="cuda", ids=LONG_PROMPT),
            mode="deep",
        )
    finally:
        for h in handles:
            h.remove()
    assert torch.equal(plain, traced)
    assert tracer.syncs == tracer.d2h_copies == len(syncs) == 3, "one sync + one copy per step"
    assert {p["device_kind"] for p in by_type(packets, F.PKT_LAYER_STATS)} == {F.DEV_CUDA}
    check_attention(
        ffi, ring_dump_exe, tmp_path, packets, captured, 4, [(40, 40), (1, 41), (1, 42)]
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("mode", ["fast", "deep"])
def test_cuda_tracing_adds_no_hidden_syncs(producer, mode):
    """torch's sync debug mode flags every synchronising CUDA call, also the implicit ones
    (``.item()``, blocking copies): a traced step makes exactly one, its end-of-step sync."""
    model = TH.synthetic_tiny_model(seed=0, layers=LAYERS, dtype=torch.bfloat16).to("cuda")
    ids = torch.tensor(LONG_PROMPT, device="cuda")

    def two_steps():
        with torch.no_grad():
            model(ids)
            model(ids[:, :3])

    def synchronising(fn) -> int:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode("warn")
            try:
                fn()
            finally:
                torch.cuda.set_sync_debug_mode("default")
        return sum("synchronizing CUDA operation" in str(w.message) for w in caught)

    def traced():
        name = ring_name("sync")
        with TH.trace_session(model, mode, lib=producer, shm_name=name, strict=True) as tracer:
            two_steps()
        assert tracer.steps == tracer.syncs == tracer.d2h_copies == 2

    two_steps()  # lazy initialisation may synchronise once: not counted
    traced()
    torch.cuda.synchronize()
    baseline = synchronising(two_steps)
    assert synchronising(traced) == baseline + 2, "one synchronisation per step, nothing hidden"
