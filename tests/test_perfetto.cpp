// Perfetto / Chrome Trace Event export (P3.4): every document is checked against the rules of
// Perfetto's JSON importer (valid JSON, one process, the four metadata events it reads, "X"
// slices with ts / dur in whole nanoseconds that llround(us * 1000) reads back exactly, events
// in time order, slices on one thread nested without partial overlaps), plus the exact layout
// of reconstructed call trees (back to back children, exclusive time last, clipping, orphans,
// step placement on the TokenBoundary clock), anomalies from the producer and from the
// adaptive detector (the same verdict as a SessionState), metadata, hostile input and the
// memory guard.
#include "tensortrace/exporters.hpp"
#include "tensortrace/perfetto.hpp"
#include "tensortrace/session_state.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace {

int g_pass = 0, g_fail = 0;

void check(bool cond, const std::string& msg) {
    std::printf("  %s  %s\n", cond ? "PASS" : "FAIL", msg.c_str());
    ++(cond ? g_pass : g_fail);
}
#define CHECK(cond, msg) check((cond), (msg))

using tt::PacketPayload;

bool has(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

// ---------------------------------------------------------------------------------------
// Packets
// ---------------------------------------------------------------------------------------
PacketPayload pkt(uint8_t type, const std::string& name, uint64_t token, uint8_t phase, uint64_t mono) {
    PacketPayload p{};
    p.packet_type = type;
    std::memcpy(p.layer_name, name.data(), std::min(name.size(), sizeof p.layer_name - 1));
    p.token_index = token;
    p.phase = phase;
    p.t_mono_ns = mono;
    return p;
}

uint64_t g_packet_id = 0;

PacketPayload layer(const std::string& name, uint64_t token, uint8_t phase, uint32_t depth, uint64_t incl,
                    uint64_t excl, uint64_t mono) {
    PacketPayload p = pkt(TTRC_PKT_LAYER_STATS, name, token, phase, mono);
    p.packet_id = ++g_packet_id;
    p.depth = depth;
    p.inclusive_ns = incl;
    p.exclusive_ns = excl;
    p.stats_valid = TTRC_STATS_BASIC | TTRC_STATS_EXCLUSIVE_VALID;
    p.layer_kind = TTRC_KIND_BLOCK;
    p.mean = 0.5f;
    p.stddev = 1.0f;
    p.rms = 1.0f;
    p.min_val = -2.0f;
    p.max_val = 2.0f;
    p.abs_max = 2.0f;
    p.sparsity = 0.25f;
    p.sample_count = 64;
    p.dtype = TTRC_DTYPE_F32;
    p.device_kind = TTRC_DEV_CUDA;
    p.shape_ndim = 2;
    p.shape[0] = 1;
    p.shape[1] = 64;
    p.numel = 64;
    return p;
}

PacketPayload boundary(uint64_t token, uint8_t phase, uint64_t latency, uint64_t mono, uint32_t n_tokens = 1) {
    PacketPayload p = pkt(TTRC_PKT_TOKEN_BOUNDARY, "", token, phase, mono);
    p.packet_id = ++g_packet_id;
    p.inclusive_ns = latency;
    p.sample_count = n_tokens;
    return p;
}

tt::RunManifest manifest() {
    tt::RunManifest m;
    m.model_id = "m-test";
    m.backend = "unit";
    m.dtype = "f32";
    m.device = "cuda:0";
    m.n_layers = 2;
    m.seed = std::numeric_limits<uint64_t>::max();
    m.has_seed = true;
    m.started_realtime_ns = 1766400000123456789ull;
    m.session = "/tt_unit";
    m.hostname = "host";
    return m;
}

tt::PerfettoOptions options(bool detect = true) {
    tt::PerfettoOptions o;
    o.source = "unit.ttrc";
    o.detect = detect;
    return o;
}

// ---------------------------------------------------------------------------------------
// The document as Perfetto's importer reads it
// ---------------------------------------------------------------------------------------
using Members = std::map<std::string, tt::JsonMember>;

Members members_of(const std::string& json) {
    std::vector<tt::JsonMember> v;
    Members m;
    if (!tt::json_object_members(json, v)) return m;
    for (tt::JsonMember& x : v) m[x.key] = x;
    return m;
}

// "1234.567" -> 1234567 ns; false unless digits, '.', exactly three digits.
bool us_to_ns(const std::string& raw, uint64_t& ns) {
    const size_t dot = raw.find('.');
    if (dot == std::string::npos || dot == 0 || raw.size() - dot - 1 != 3) return false;
    uint64_t v = 0;
    for (size_t i = 0; i < raw.size(); ++i) {
        if (i == dot) continue;
        if (raw[i] < '0' || raw[i] > '9') return false;
        v = v * 10 + uint64_t(raw[i] - '0');
    }
    ns = v;
    // Perfetto's json_trace_tokenizer: llround(value * 1000.0) for a non-integral double.
    return std::llround(std::strtod(raw.c_str(), nullptr) * 1000.0) == (long long)v;
}

struct Ev {
    Members m, args;
    std::string name, cat, ph, s;
    uint64_t ts = 0, dur = 0;
    uint64_t tid = 0;
    bool timed = false;
};

struct Doc {
    std::string text;
    bool valid = false;
    std::vector<Ev> ev;
    Members top, meta;
    tt::PerfettoStats stats;

    std::vector<const Ev*> find(const std::string& name, const std::string& ph = "X") const {
        std::vector<const Ev*> r;
        for (const Ev& e : ev) {
            if (e.name == name && e.ph == ph) r.push_back(&e);
        }
        return r;
    }
    const Ev* one(const std::string& name, const std::string& ph = "X") const {
        const auto r = find(name, ph);
        return r.size() == 1 ? r[0] : nullptr;
    }
};

std::string arg(const Ev* e, const std::string& key) {
    if (e == nullptr) return "<no event>";
    const auto it = e->args.find(key);
    return it == e->args.end() ? "<absent>" : it->second.value;
}

// Parses the document and checks every importer rule; `what` names it in the messages.
Doc parse(const std::string& text, const std::string& what) {
    Doc d;
    d.text = text;
    d.valid = tt::json_is_valid(text);
    CHECK(d.valid, what + ": the document is valid JSON (RFC 8259, UTF-8)");
    d.top = members_of(text);
    CHECK(d.top.size() == 3 && d.top.count("traceEvents") && d.top.count("displayTimeUnit") && d.top.count("metadata"),
          what + ": top level is exactly traceEvents, displayTimeUnit, metadata");
    CHECK(d.top["displayTimeUnit"].is_string && d.top["displayTimeUnit"].value == "ns", what + ": displayTimeUnit ns");
    d.meta = members_of(d.top["metadata"].value);
    CHECK(!d.meta.empty(), what + ": metadata is an object");

    const std::string head = "{\"traceEvents\":[\n";
    const size_t end = text.find("\n],\n");
    bool framed = text.compare(0, head.size(), head) == 0 && end != std::string::npos;
    CHECK(framed, what + ": one event per line between the brackets");
    if (!framed) return d;
    std::string body = text.substr(head.size(), end - head.size());
    size_t pos = 0;
    bool fields_ok = true, ts_ok = true, meta_ok = true, pid_ok = true, instant_ok = true, counter_ok = true;
    while (pos <= body.size()) {
        size_t nl = body.find('\n', pos);
        if (nl == std::string::npos) nl = body.size();
        std::string line = body.substr(pos, nl - pos);
        pos = nl + 1;
        if (!line.empty() && line.back() == ',') line.pop_back();
        if (line.empty()) continue;
        Ev e;
        e.m = members_of(line);
        e.name = e.m["name"].value;
        e.ph = e.m["ph"].value;
        e.cat = e.m.count("cat") ? e.m["cat"].value : "";
        e.s = e.m.count("s") ? e.m["s"].value : "";
        e.args = members_of(e.m["args"].value);
        e.tid = std::strtoull(e.m["tid"].value.c_str(), nullptr, 10);
        if (e.name.empty() || !e.m["name"].is_string || !e.m.count("tid") || !e.m.count("args")) fields_ok = false;
        if (e.m["pid"].value != "1") pid_ok = false;
        if (e.ph == "M") {
            const bool known = e.name == "process_name" || e.name == "thread_name" || e.name == "thread_sort_index";
            const bool named = e.name == "thread_sort_index" ? e.args.count("sort_index") == 1
                                                              : (e.args.count("name") == 1 && !e.args["name"].value.empty());
            if (!known || !named || e.m.count("ts")) meta_ok = false;
        } else {
            e.timed = true;
            if (!us_to_ns(e.m["ts"].value, e.ts)) ts_ok = false;
            if (e.ph == "X") {
                if (!us_to_ns(e.m["dur"].value, e.dur)) ts_ok = false;
            } else if (e.ph == "i") {
                if (e.s != "p" || e.m.count("dur")) instant_ok = false;
            } else if (e.ph == "C") {
                for (const auto& [k, v] : e.args) {
                    if (v.is_string || v.value.empty() || (v.value[0] != '-' && (v.value[0] < '0' || v.value[0] > '9'))) {
                        counter_ok = false;
                    }
                }
            } else {
                fields_ok = false; // only X, i, C, M are written
            }
        }
        d.ev.push_back(std::move(e));
    }
    CHECK(fields_ok, what + ": every event has a name, ph X/i/C/M, a tid and args");
    CHECK(pid_ok, what + ": every event is in process 1");
    CHECK(meta_ok, what + ": metadata events are process_name / thread_name / thread_sort_index with their args");
    CHECK(ts_ok, what + ": ts / dur are whole nanoseconds that llround(us * 1000) reads back exactly");
    CHECK(instant_ok, what + ": instant events have process scope");
    CHECK(counter_ok, what + ": counter args are numbers");

    // Time order and strict nesting per thread (Perfetto spills partial overlaps to another track).
    bool sorted = true, nested = true;
    uint64_t last = 0;
    std::map<uint64_t, std::vector<std::pair<uint64_t, uint64_t>>> stacks; // tid -> [start, end]
    for (const Ev& e : d.ev) {
        if (!e.timed) continue;
        if (e.ts < last) sorted = false;
        last = e.ts;
        if (e.ph != "X") continue;
        auto& st = stacks[e.tid];
        while (!st.empty() && st.back().second <= e.ts) st.pop_back(); // ended: Perfetto pops it
        const uint64_t end_ns = e.ts + e.dur;
        if (!st.empty() && end_ns > st.back().second) nested = false;
        st.emplace_back(e.ts, end_ns);
    }
    CHECK(sorted, what + ": events are in time order");
    CHECK(nested, what + ": slices on each thread nest without partial overlaps");
    return d;
}

Doc trace(const std::vector<PacketPayload>& packets, const std::string& what, const tt::PerfettoOptions& o = options(),
          const tt::RunManifest& m = manifest()) {
    tt::PerfettoStats st;
    Doc d = parse(tt::perfetto_trace(packets, m, o, &st), what);
    d.stats = st;
    return d;
}

bool slice_at(const Doc& d, const std::string& name, uint64_t ts, uint64_t dur, uint64_t tid) {
    for (const Ev* e : d.find(name)) {
        if (e->ts == ts && e->dur == dur && e->tid == tid) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------------------
void test_layout() {
    std::printf("[layout: nesting by completion order and depth, step placement]\n");
    const uint8_t P = TTRC_PHASE_PREFILL, D = TTRC_PHASE_DECODE;
    std::vector<PacketPayload> v;
    // Step 0 (prefill): model{ block0{attn0, mlp0}, block1{attn1, mlp1} }, latency 1200 ns.
    const uint64_t t0 = 1000000;
    v.push_back(layer("attn0", 0, P, 2, 150, 150, t0 + 150));
    v.push_back(layer("mlp0", 0, P, 2, 200, 200, t0 + 350));
    v.push_back(layer("block0", 0, P, 1, 400, 50, t0 + 400));
    v.push_back(layer("attn1", 0, P, 2, 200, 200, t0 + 600));
    v.push_back(layer("mlp1", 0, P, 2, 250, 250, t0 + 850));
    v.push_back(layer("block1", 0, P, 1, 500, 50, t0 + 900));
    v.push_back(layer("model", 0, P, 0, 1000, 100, t0 + 1000));
    v.push_back(boundary(0, P, 1200, t0 + 1200, 43));
    // Step 1 (decode): starts 5 us after step 0 ended.
    v.push_back(layer("lm_head", 1, D, 1, 100, 100, t0 + 6300));
    v.push_back(layer("model", 1, D, 0, 300, 200, t0 + 6500));
    v.push_back(boundary(1, D, 350, t0 + 1200 + 5000 + 350));
    // Step 2: its TokenBoundary time minus the latency is before step 1 ended -> shifted.
    v.push_back(layer("model", 2, D, 0, 300, 300, t0 + 6700));
    v.push_back(boundary(2, D, 400, t0 + 6550 + 100));
    // Step 3: no TokenBoundary; closed when token 4 begins; placed at t_mono - inclusive.
    v.push_back(layer("model", 3, D, 0, 700, 700, 2000000));
    // Step 4: a latency below the layers' total -> the step lasts the layers' total.
    v.push_back(layer("model", 4, D, 0, 100, 100, 2000600));
    v.push_back(boundary(4, D, 50, 2000650));
    const Doc d = trace(v, "layout");

    CHECK(slice_at(d, "prefill step", 0, 1200, 11), "step 0: prefill step [0, 1.200 us] on the prefill thread");
    CHECK(slice_at(d, "model", 0, 1000, 11), "model [0, 1000] ns");
    CHECK(slice_at(d, "block0", 0, 400, 11) && slice_at(d, "block1", 400, 500, 11),
          "blocks back to back from the model's start: [0, 400], [400, 900]");
    CHECK(slice_at(d, "attn0", 0, 150, 11) && slice_at(d, "mlp0", 150, 200, 11),
          "block0's children in completion order: attn0 [0, 150], mlp0 [150, 350]");
    CHECK(slice_at(d, "attn1", 400, 200, 11) && slice_at(d, "mlp1", 600, 250, 11),
          "block1's children: attn1 [400, 600], mlp1 [600, 850] (exclusive time after them)");
    const Ev* step0 = d.one("prefill step");
    CHECK(arg(step0, "dur_from") == "latency" && arg(step0, "n_tokens") == "43" && arg(step0, "latency_ns") == "1200" &&
              arg(step0, "layer_calls") == "7" && arg(step0, "packets") == "8" && arg(step0, "token") == "0",
          "step 0 args: dur_from latency, n_tokens 43, latency_ns 1200, 7 layer calls, 8 packets");
    const Ev* attn0 = d.one("attn0");
    CHECK(arg(attn0, "inclusive_ns") == "150" && arg(attn0, "exclusive_ns") == "150" && arg(attn0, "depth") == "2" &&
              arg(attn0, "shape") == "1x64" && arg(attn0, "dtype") == "f32" && arg(attn0, "device") == "cuda:0" &&
              arg(attn0, "mean") == "0.5" && arg(attn0, "sparsity") == "0.25" && arg(attn0, "gpu_timed") == "false",
          "layer args: inclusive / exclusive ns, depth, shape, dtype, device, statistics");
    CHECK(slice_at(d, "decode step", 6200, 350, 12) && slice_at(d, "model", 6200, 300, 12) &&
              slice_at(d, "lm_head", 6200, 100, 12),
          "step 1 at its TokenBoundary time minus the latency (6.200 us) on the decode thread");
    CHECK(slice_at(d, "decode step", 6550, 400, 12) && d.stats.steps_shifted == 1,
          "step 2 would start before step 1 ended: moved to 6.550 us (steps_shifted 1)");
    CHECK(slice_at(d, "decode step", 1000000 - 700, 700, 12) && slice_at(d, "model", 1000000 - 700, 700, 12),
          "step 3 (no TokenBoundary) at t_mono - inclusive and as long as its layers");
    bool step3_layers = false, step4_layers = false;
    for (const Ev* e : d.find("decode step")) {
        if (arg(e, "token") == "3") step3_layers = arg(e, "dur_from") == "layers" && !e->args.count("latency_ns");
        if (arg(e, "token") == "4") step4_layers = arg(e, "dur_from") == "layers" && e->dur == 100 && arg(e, "latency_ns") == "50";
    }
    CHECK(step3_layers, "step 3: dur_from layers, no latency");
    CHECK(step4_layers, "step 4: latency 50 ns below the layers' 100 ns: the step lasts 100 ns, latency_ns kept");
    CHECK(d.stats.steps == 5 && d.stats.layer_calls == 12 && d.stats.token_boundaries == 4 && d.stats.packets == 16,
          "stats: 5 steps, 12 layer calls, 4 boundaries, 16 packets");

    const auto counters = d.find("step latency (ms)", "C");
    CHECK(counters.size() == 4 && arg(counters[0], "prefill") == "0.0012" && arg(counters[1], "decode") == "0.00035",
          "a step latency counter per timed step, one series per phase");
    const Ev* proc = d.one("process_name", "M");
    CHECK(proc != nullptr && arg(proc, "name") == "m-test (f32, cuda:0)" && proc->tid == 1,
          "process_name: model (dtype, device)");
    bool threads = false;
    for (const Ev* e : d.find("thread_name", "M")) {
        if (e->tid == 11) threads = arg(e, "name") == "prefill";
    }
    for (const Ev* e : d.find("thread_name", "M")) {
        if (e->tid == 12) threads = threads && arg(e, "name") == "decode";
    }
    CHECK(threads && d.find("thread_name", "M").size() == 2 && d.find("thread_sort_index", "M").size() == 2,
          "one named, sorted thread per phase that occurs");
    CHECK(d.find("anomaly: nan", "i").empty() && d.stats.anomalies == 0, "a clean run has no anomaly events");
}

void test_clip_and_orphans() {
    std::printf("[clipping and orphans]\n");
    const uint8_t D = TTRC_PHASE_DECODE;
    std::vector<PacketPayload> v;
    // c1 + c2 = 130 ns in a 100 ns parent: c2 is cut to 20 ns, and its child g with it.
    v.push_back(layer("c1", 0, D, 1, 80, 80, 1000));
    v.push_back(layer("g", 0, D, 2, 40, 40, 1000));
    v.push_back(layer("c2", 0, D, 1, 50, 10, 1000));
    v.push_back(layer("p", 0, D, 0, 100, 0, 1100));
    v.push_back(boundary(0, D, 100, 1100));
    // b (depth 2) completes after a (depth 1) and nothing adopts it: an orphan at the top level.
    v.push_back(layer("a", 1, D, 1, 30, 30, 5000));
    v.push_back(layer("b", 1, D, 2, 20, 20, 5000));
    v.push_back(boundary(1, D, 60, 5060));
    const Doc d = trace(v, "clip");
    CHECK(slice_at(d, "c1", 0, 80, 12) && slice_at(d, "c2", 80, 20, 12) && slice_at(d, "g", 80, 20, 12),
          "c2 cut at its parent's end (80 + 20 = 100), g cut inside c2");
    CHECK(arg(d.one("c2"), "clipped") == "true" && arg(d.one("g"), "clipped") == "true" &&
              arg(d.one("c1"), "clipped") == "<absent>" && arg(d.one("c2"), "inclusive_ns") == "50",
          "clipped slices say so and keep their measured inclusive_ns");
    CHECK(d.stats.clipped == 2, "stats: 2 clipped");
    const uint64_t s1 = 5060 - 60 - (1100 - 100);
    CHECK(slice_at(d, "a", s1, 30, 12) && slice_at(d, "b", s1 + 30, 20, 12) && d.stats.orphans == 1,
          "the orphan b follows a at the top level (orphans 1)");
}

// ---------------------------------------------------------------------------------------
// Anomalies
// ---------------------------------------------------------------------------------------
void test_anomalies() {
    std::printf("[anomalies: producer bits, detector verdicts, instants]\n");
    const uint8_t D = TTRC_PHASE_DECODE;
    std::vector<PacketPayload> v;
    PacketPayload nan_layer = layer("attn", 0, D, 1, 100, 100, 1000);
    nan_layer.nan_count = 3;
    nan_layer.layer_kind = TTRC_KIND_ATTENTION;
    v.push_back(nan_layer);
    PacketPayload head = pkt(TTRC_PKT_ATTN_HEAD, "attn", 0, D, 1000);
    head.packet_id = ++g_packet_id;
    head.attn_head_idx = 3;
    head.attn_total_heads = 8;
    head.anomaly_mask = TTRC_ANOM_ATTN_SINK;
    v.push_back(head);
    PacketPayload oom = layer("mlp", 0, D, 1, 50, 50, 1050);
    oom.anomaly_mask = TTRC_ANOM_OOM_FALLBACK;
    v.push_back(oom);
    PacketPayload sk = pkt(TTRC_PKT_ACTIVATION_SKETCH, "nowhere", 0, D, 1050);
    sk.packet_id = ++g_packet_id;
    sk.nan_count = 1;
    v.push_back(sk);
    v.push_back(layer("model", 0, D, 0, 200, 50, 1100));
    PacketPayload b = boundary(0, D, 250, 1150);
    b.anomaly_mask = TTRC_ANOM_LATENCY_SPIKE;
    v.push_back(b);
    Doc d = trace(v, "anomalies");

    const Ev* attn = d.one("attn");
    CHECK(arg(attn, "anomalies") == "nan" && arg(attn, "detected") == "nan" && arg(attn, "nan_count") == "3",
          "nan_count 3: the detector flags NaN on the slice (anomalies / detected)");
    const Ev* mlp = d.one("mlp");
    CHECK(arg(mlp, "anomalies") == "oom_fallback" && arg(mlp, "detected") == "<absent>",
          "a producer bit stays the producer's (no detected key)");
    const auto nan_i = d.find("anomaly: nan", "i");
    bool nan_layer_i = false, nan_sketch_i = false;
    for (const Ev* e : nan_i) {
        if (arg(e, "packet") == "layer_stats") nan_layer_i = e->ts == attn->ts && arg(e, "layer") == "attn" && e->tid == 12;
        if (arg(e, "packet") == "activation_sketch") nan_sketch_i = e->ts == 0 && arg(e, "layer") == "nowhere";
    }
    CHECK(nan_layer_i, "instant 'anomaly: nan' at the attn slice's start on the decode thread");
    CHECK(nan_sketch_i, "a sketch whose layer has no slice: instant at the step's start");
    const Ev* sink = d.one("anomaly: attn_sink", "i");
    CHECK(sink != nullptr && sink->ts == attn->ts && arg(sink, "head") == "3" && arg(sink, "heads") == "8" &&
              arg(sink, "packet") == "attn_head",
          "an AttnHead anomaly at its attention slice with head / heads");
    const Ev* spike = d.one("anomaly: latency_spike", "i");
    CHECK(spike != nullptr && spike->ts == 0 && arg(spike, "packet") == "token_boundary" &&
              arg(spike, "latency_ns") == "250",
          "a TokenBoundary anomaly at the step's start");
    CHECK(d.one("anomaly: oom_fallback", "i") != nullptr, "the producer's OOM_FALLBACK becomes an instant");
    CHECK(d.stats.anomalies == 5 && arg(d.one("decode step"), "anomalies") == "5",
          "5 anomalous packets: stats and the step's args agree");

    tt::PerfettoOptions off = options(false);
    Doc raw = trace(v, "anomalies, detector off", off);
    CHECK(arg(raw.one("attn"), "anomalies") == "<absent>" && raw.find("anomaly: nan", "i").empty() &&
              raw.stats.anomalies == 3,
          "--no-detect: only the producer's bits (no NaN verdict from the counts), 3 instants");
    CHECK(has(raw.meta["anomaly_detector"].value, "producer bits only") &&
              has(d.meta["anomaly_detector"].value, "adaptive detector (drift window 16 tokens)"),
          "the metadata says which verdicts the trace shows");

    // An adaptive finding: 24 steady tokens, then |x| max jumps from about 1 to 100.
    std::vector<PacketPayload> w;
    for (uint64_t t = 0; t < 25; ++t) {
        PacketPayload p = layer("blk", t, D, 0, 1000, 1000, 1000000 + t * 10000);
        p.abs_max = t < 24 ? 1.0f + 0.01f * float(t % 5) : 100.0f;
        p.max_val = p.abs_max;
        w.push_back(p);
        w.push_back(boundary(t, D, 1000, 1000000 + t * 10000 + 1000));
    }
    const Doc z = trace(w, "adaptive finding");
    tt::SessionState s(options().limits);
    const tt::AnomalyEvent* ev = nullptr;
    uint64_t before = 0;
    for (const PacketPayload& p : w) {
        before = s.anomaly_total();
        s.ingest(p, p.t_mono_ns);
        if (s.anomaly_total() != before && p.token_index == 24 && p.packet_type == TTRC_PKT_LAYER_STATS) {
            ev = &s.anomalies().back();
            break;
        }
    }
    const Ev* last = nullptr;
    for (const Ev* e : z.find("blk")) {
        if (arg(e, "token") == "24") last = e;
    }
    std::string value, expected, score;
    if (ev != nullptr) {
        tt::json_append_number(value, ev->value);
        tt::json_append_number(expected, ev->expected);
        tt::json_append_number(score, ev->score);
    }
    CHECK(ev != nullptr && arg(last, "check") == tt::anomaly_bit_str(ev->finding) && arg(last, "value") == value &&
              arg(last, "expected") == expected && arg(last, "score") == score,
          "the spike's finding (check " + arg(last, "check") + ", value " + arg(last, "value") + ", z " +
              arg(last, "score") + ") equals a SessionState's verdict");
    CHECK(has(arg(last, "anomalies"), "absmax_z") && z.find("anomaly: absmax_z", "i").size() == 1,
          "the |x| max spike is flagged once (absmax_z)");
}

// ---------------------------------------------------------------------------------------
// Metadata, hostile input, limits
// ---------------------------------------------------------------------------------------
void test_metadata_and_hostile() {
    std::printf("[metadata, hostile names, non-finite values, caps]\n");
    CHECK(tt::perfetto_us(0) == "0.000" && tt::perfetto_us(1) == "0.001" && tt::perfetto_us(1234567) == "1234.567" &&
              tt::perfetto_us(tt::kPerfettoMaxNs) == "1000000000000.000",
          "perfetto_us: microseconds with three decimals");
    const uint8_t D = TTRC_PHASE_DECODE;
    std::vector<PacketPayload> v;
    PacketPayload bad = layer(std::string("bad\x01\xff name\"x\\"), 0, D, 0, 100, 100, 1000);
    bad.mean = std::numeric_limits<float>::quiet_NaN();
    bad.rms = std::numeric_limits<float>::infinity();
    bad.min_val = -std::numeric_limits<float>::infinity();
    bad.nan_count = 1;
    v.push_back(bad);
    v.push_back(layer("", 0, D, 0, 100, 100, 1100));
    v.push_back(boundary(0, D, 200, 1100));
    Doc d = trace(v, "hostile");
    bool named = false;
    for (const Ev& e : d.ev) {
        if (e.ph == "X" && has(e.name, "bad") && has(e.name, "\xEF\xBF\xBD") && has(e.name, "\x01") &&
            has(e.name, "\"x\\")) {
            named = true;
        }
    }
    CHECK(named, "control bytes escaped, invalid UTF-8 -> U+FFFD, quotes and backslashes round-trip");
    CHECK(d.one("(unnamed)") != nullptr, "an empty layer name becomes (unnamed)");
    const Ev* b = nullptr;
    for (const Ev& e : d.ev) {
        if (e.ph == "X" && has(e.name, "bad")) b = &e;
    }
    CHECK(arg(b, "mean") == "nan" && arg(b, "rms") == "inf" && arg(b, "min") == "-inf" &&
              b != nullptr && b->args.at("mean").is_string,
          "non-finite statistics are the strings nan / inf / -inf");

    CHECK(d.meta["tensortrace_format"].value == "tensortrace-perfetto" &&
              d.meta["tensortrace_format_version"].value == "1" && d.meta["source"].value == "unit.ttrc" &&
              d.meta["model"].value == "m-test" && d.meta["backend"].value == "unit" &&
              d.meta["device"].value == "cuda:0" && d.meta["n_layers"].value == "2",
          "metadata: format, version, source, model, backend, device, n_layers");
    CHECK(d.meta["seed"].is_string && d.meta["seed"].value == "18446744073709551615" &&
              d.meta["started_realtime_ns"].is_string && d.meta["started_realtime_ns"].value == "1766400000123456789",
          "64-bit seed and start time are strings (exact beyond 2^53)");
    CHECK(d.meta["packets"].value == "3" && d.meta["steps"].value == "1" && d.meta["layer_calls"].value == "2" &&
              d.meta["anomalies"].value == "1" && d.meta.count("timeline") && d.meta.count("manifest") &&
              !d.meta["manifest"].is_string && has(d.meta["manifest"].value, "\"model_id\":\"m-test\""),
          "metadata: counts, the timeline note and the whole manifest object");
    CHECK(d.meta.count("quant") == 0 && d.meta.count("git_sha") == 0, "empty manifest fields are left out");

    Doc empty = trace({}, "empty recording", options(), tt::RunManifest{});
    CHECK(empty.ev.size() == 1 && empty.one("process_name", "M") != nullptr &&
              arg(empty.one("process_name", "M"), "name") == "tensortrace run" && empty.meta["packets"].value == "0",
          "an empty recording: only the process name, 0 packets");

    std::vector<PacketPayload> huge;
    huge.push_back(layer("model", 0, D, 0, uint64_t(1) << 62, 0, uint64_t(1) << 63));
    huge.push_back(boundary(0, D, uint64_t(1) << 63, (uint64_t(1) << 63) + 5));
    huge.push_back(layer("model", 1, D, 0, 100, 100, 100));
    huge.push_back(boundary(1, D, 100, 200));
    const Doc h = trace(huge, "huge values");
    CHECK(h.stats.capped >= 1 && slice_at(h, "decode step", 0, tt::kPerfettoMaxNs, 12),
          "a 2^63 ns latency is capped at kPerfettoMaxNs (capped " + std::to_string(h.stats.capped) + ")");
    bool later_capped = false;
    for (const Ev* e : h.find("decode step")) {
        if (arg(e, "token") == "1") later_capped = e->ts == tt::kPerfettoMaxNs && e->dur == 0;
    }
    CHECK(later_capped, "a step after the cap starts at the cap with no room left");
}

void test_memory_guard_and_sink() {
    std::printf("[memory guard, failing sink]\n");
    const uint8_t D = TTRC_PHASE_DECODE;
    std::string out;
    tt::PerfettoWriter w(
        [&out](std::string_view s) {
            out += s;
            return true;
        },
        manifest(), options(false));
    const size_t n = (size_t(1) << 16) + 10;
    for (size_t i = 0; i < n; ++i) w.add(layer("leaf", 0, D, 1, 1, 1, 1000 + i));
    w.add(boundary(0, D, 100000, 1000 + n));
    CHECK(w.finish() && w.ok(), "finish() succeeds");
    const Doc d = parse(out, "memory guard");
    const auto steps = d.find("decode step");
    CHECK(w.stats().steps == 2 && steps.size() == 2 && arg(steps[1], "continued") == "true" &&
              arg(steps[0], "layer_calls") == "65536" && arg(steps[1], "layer_calls") == "10",
          "a step past 65536 layer calls is written out and continued (65536 + 10)");

    int calls = 0;
    tt::PerfettoWriter f(
        [&calls](std::string_view) {
            ++calls;
            return false;
        },
        manifest(), options(false));
    for (int i = 0; i < 2000; ++i) f.add(layer("x", uint64_t(i), D, 0, 10, 10, 1000 + uint64_t(i) * 100));
    CHECK(!f.finish() && !f.ok() && calls == 1, "a failing sink stops the writer after its first call");
}

} // namespace

int main() {
    test_layout();
    test_clip_and_orphans();
    test_anomalies();
    test_metadata_and_hostile();
    test_memory_guard_and_sink();
    std::printf("=== %d passed  %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
