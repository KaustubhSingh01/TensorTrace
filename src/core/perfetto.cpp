// Perfetto / Chrome Trace Event Format export of a recording (P3.4). The layout rules are
// documented in include/tensortrace/perfetto.hpp.
#include "tensortrace/perfetto.hpp"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <limits>
#include <unordered_map>
#include <utility>

namespace tt {

namespace {

constexpr uint32_t kTidUnknown = 10;
constexpr uint32_t kTidPrefill = 11;
constexpr uint32_t kTidDecode = 12;
constexpr size_t kFlushBytes = size_t(1) << 16;
// Memory guard against hostile files: a step that grows past this many layer calls is
// written out and continued as a new step of the same token.
constexpr size_t kMaxStepNodes = size_t(1) << 16;

uint32_t tid_of(uint8_t phase) noexcept {
    switch (phase) {
    case TTRC_PHASE_PREFILL: return kTidPrefill;
    case TTRC_PHASE_DECODE: return kTidDecode;
    default: return kTidUnknown;
    }
}

uint32_t sort_index_of(uint32_t tid) noexcept {
    switch (tid) {
    case kTidPrefill: return 1;
    case kTidDecode: return 2;
    default: return 3;
    }
}

uint64_t sat_add(uint64_t a, uint64_t b) noexcept {
    return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
}

void append_us(std::string& o, uint64_t ns) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%" PRIu64 ".%03u", ns / 1000u, unsigned(ns % 1000u));
    o += buf;
}

// A flat "args" object: strings, numbers and booleans only.
struct Args {
    std::string& o;
    bool first = true;

    void key(const char* k) {
        if (!first) o += ',';
        first = false;
        o += '"';
        o += k; // fixed ASCII identifiers
        o += "\":";
    }
    void str(const char* k, std::string_view v) {
        key(k);
        json_append_string(o, v);
    }
    void u64(const char* k, uint64_t v) {
        key(k);
        json_append_uint(o, v);
    }
    void u64_str(const char* k, uint64_t v) { // may exceed 2^53
        key(k);
        o += '"';
        json_append_uint(o, v);
        o += '"';
    }
    void i64(const char* k, int64_t v) {
        key(k);
        json_append_int(o, v);
    }
    void boolean(const char* k, bool v) {
        key(k);
        o += v ? "true" : "false";
    }
    template <typename F>
    void num(const char* k, F v) {
        key(k);
        if (std::isfinite(v)) {
            json_append_number(o, v);
        } else if (std::isnan(v)) {
            o += "\"nan\"";
        } else {
            o += v > 0 ? "\"inf\"" : "\"-inf\"";
        }
    }
};

struct Verdict {
    uint32_t mask = 0;     // the producer's bits plus the detector's (TTRC_ANOM_ALL_MASK)
    uint32_t detected = 0; // bits the detector derived
    uint32_t check = 0;    // the check the finding describes (0 = none)
    double value = 0, expected = 0, score = 0;
};

void append_anomaly_args(Args& a, const Verdict& v) {
    a.str("anomalies", anomaly_list(v.mask));
    if (v.detected != 0) a.str("detected", anomaly_list(v.detected));
    if (v.check != 0) {
        a.str("check", anomaly_bit_str(v.check));
        a.num("value", v.value);
        a.num("expected", v.expected);
        a.num("score", v.score);
    }
}

std::string slice_name(std::string_view layer) {
    return layer.empty() ? std::string("(unnamed)") : std::string(layer);
}

// One LayerStats packet: what its slice needs, rendered when it arrives.
struct Node {
    std::string name;
    std::string cat;
    std::string args; // the args object's members, without the braces
    uint32_t depth = 0;
    uint64_t inclusive = 0;
    Verdict v;
    std::vector<uint32_t> children;
    uint64_t start = 0, dur = 0; // relative to the step's start, after the layout
    bool clipped = false;
};

// An anomalous packet that is not drawn as a slice (AttnHead, ActivationSketch).
struct Mark {
    std::string layer;
    std::string args;
    Verdict v;
    int64_t node = -1; // the slice of its layer (-1: resolved when the step closes)
};

struct Step {
    bool open = false;
    uint64_t token = 0;
    uint8_t phase = 0;
    std::vector<Node> nodes;      // arrival (completion) order
    std::vector<uint32_t> pending; // nodes still waiting for their parent
    std::vector<Mark> marks;
    std::unordered_map<std::string, uint32_t> last_by_name;
    bool has_boundary = false;
    uint64_t latency = 0, n_tokens = 0, boundary_mono = 0;
    bool gpu_timed = false;
    Verdict boundary_v;
    std::string boundary_args;
    uint64_t est_start = std::numeric_limits<uint64_t>::max(); // from the layer packets
    bool has_mono = false;
    uint64_t first_mono = 0;
    uint64_t packets = 0, anomalous = 0;
    bool continued = false; // split from the previous step by the memory guard

    void reset(uint64_t t, uint8_t ph) {
        open = true;
        token = t;
        phase = ph;
        nodes.clear();
        pending.clear();
        marks.clear();
        last_by_name.clear();
        has_boundary = false;
        latency = n_tokens = boundary_mono = 0;
        gpu_timed = false;
        boundary_v = Verdict{};
        boundary_args.clear();
        est_start = std::numeric_limits<uint64_t>::max();
        has_mono = false;
        first_mono = 0;
        packets = anomalous = 0;
        continued = false;
    }
};

struct Event {
    uint64_t ts = 0;
    std::string line;
};

} // namespace

struct PerfettoWriter::Impl {
    Sink sink;
    RunManifest manifest;
    PerfettoOptions opt;
    std::unique_ptr<SessionState> state; // the detector (opt.detect)
    PerfettoStats stats;
    std::string buf;
    bool failed = false;
    bool finished = false;
    uint64_t events = 0;
    bool tid_named[3] = {false, false, false};
    Step step;
    bool have_base = false;
    uint64_t base = 0; // monotonic start of the first step: ts 0
    bool have_prev = false;
    uint64_t prev_end = 0; // monotonic end of the previous step
    std::vector<Event> evs;

    Impl(Sink s, RunManifest m, PerfettoOptions o) : sink(std::move(s)), manifest(std::move(m)), opt(std::move(o)) {
        if (opt.detect) state = std::make_unique<SessionState>(opt.limits);
        buf += "{\"traceEvents\":[\n";
        std::string name = manifest.model_id.empty() ? std::string("tensortrace run") : manifest.model_id;
        std::string detail = manifest.dtype;
        if (!manifest.device.empty()) {
            if (!detail.empty()) detail += ", ";
            detail += manifest.device;
        }
        if (!detail.empty()) name += " (" + detail + ")";
        std::string line = "{\"name\":\"process_name\",\"ph\":\"M\",\"pid\":";
        json_append_uint(line, kPerfettoPid);
        line += ",\"tid\":";
        json_append_uint(line, kPerfettoPid);
        line += ",\"args\":{\"name\":";
        json_append_string(line, name);
        line += "}}";
        emit(line);
    }

    void write(std::string_view s) {
        if (failed) return;
        buf += s;
        if (buf.size() >= kFlushBytes) flush();
    }
    void flush() {
        if (failed || buf.empty()) return;
        if (!sink(buf)) failed = true;
        buf.clear();
    }
    void emit(const std::string& line) {
        if (events > 0) write(",\n");
        write(line);
        ++events;
    }

    Verdict judge(const PacketPayload& p) {
        Verdict v;
        if (!state) {
            v.mask = p.anomaly_mask & TTRC_ANOM_ALL_MASK;
            return v;
        }
        const uint64_t before = state->anomaly_total();
        state->ingest(p, p.t_mono_ns);
        v.mask = state->stream().back().anomaly_mask & TTRC_ANOM_ALL_MASK;
        if (state->anomaly_total() != before && !state->anomalies().empty()) {
            const AnomalyEvent& e = state->anomalies().back();
            v.detected = e.detected;
            v.check = e.finding;
            v.value = e.value;
            v.expected = e.expected;
            v.score = e.score;
        }
        return v;
    }

    void note_mono(const PacketPayload& p) {
        if (!step.has_mono) {
            step.has_mono = true;
            step.first_mono = p.t_mono_ns;
        }
    }

    // The open step, switched when the packet belongs to another (token, phase).
    void ensure_step(const PacketPayload& p) {
        if (step.open && (step.token != p.token_index || step.phase != p.phase)) close_step();
        if (!step.open) step.reset(p.token_index, p.phase);
        note_mono(p);
    }

    void add_node(const PacketPayload& p, const Verdict& v) {
        if (step.nodes.size() >= kMaxStepNodes) {
            const uint64_t t = step.token;
            const uint8_t ph = step.phase;
            close_step();
            step.reset(t, ph);
            step.continued = true;
            note_mono(p);
        }
        ++step.packets;
        if (v.mask != 0) ++step.anomalous;
        const uint64_t est = p.t_mono_ns >= p.inclusive_ns ? p.t_mono_ns - p.inclusive_ns : 0;
        step.est_start = std::min(step.est_start, est);

        Node n;
        n.name = slice_name(layer_name_of(p));
        n.cat = std::string(layer_kind_str(p.layer_kind));
        n.depth = p.depth;
        n.inclusive = p.inclusive_ns;
        n.v = v;
        Args a{n.args};
        a.u64("token", p.token_index);
        a.u64("packet_id", p.packet_id);
        a.str("kind", layer_kind_str(p.layer_kind));
        a.i64("layer_index", p.layer_index);
        a.u64("depth", p.depth);
        const std::string shape = shape_str(p);
        if (!shape.empty()) a.str("shape", shape);
        a.u64("numel", p.numel);
        a.str("dtype", dtype_str(p.dtype));
        a.str("device", device_label(p.device_kind, p.device_index));
        a.u64("inclusive_ns", p.inclusive_ns);
        if ((p.stats_valid & TTRC_STATS_EXCLUSIVE_VALID) != 0) a.u64("exclusive_ns", p.exclusive_ns);
        a.boolean("gpu_timed", (p.stats_valid & TTRC_STATS_GPU_TIMED) != 0);
        if ((p.stats_valid & TTRC_STATS_BASIC) != 0) {
            a.num("mean", p.mean);
            a.num("std", p.stddev);
            a.num("rms", p.rms);
            a.num("min", p.min_val);
            a.num("max", p.max_val);
            a.num("abs_max", p.abs_max);
            a.num("sparsity", p.sparsity);
            if ((p.stats_valid & TTRC_STATS_EXTRAS) != 0) a.num("kurtosis", p.kurtosis);
            a.u64("sample_count", p.sample_count);
            a.u64("nan_count", p.nan_count);
            a.u64("inf_count", p.inf_count);
        }
        if ((p.stats_valid & TTRC_STATS_ATTN_METRICS) != 0) {
            a.num("attn_entropy", p.attn_entropy);
            a.num("attn_max", p.attn_max);
            a.num("attn_sink_mass", p.attn_sink_mass);
        }
        const std::string_view tag = extra_tag_of(p);
        if (!tag.empty()) a.str("extra_tag", tag);
        if (p.flags != 0) a.str("flags", flag_list(p.flags));
        if (v.mask != 0) append_anomaly_args(a, v);

        // Children: the deeper packets completed since the previous one at this depth or above.
        size_t k = step.pending.size();
        while (k > 0 && step.nodes[step.pending[k - 1]].depth > p.depth) --k;
        n.children.assign(step.pending.begin() + std::ptrdiff_t(k), step.pending.end());
        step.pending.resize(k);
        const auto idx = uint32_t(step.nodes.size());
        step.last_by_name[n.name] = idx;
        step.nodes.push_back(std::move(n));
        step.pending.push_back(idx);
        ++stats.layer_calls;
    }

    void add_mark(const PacketPayload& p, const Verdict& v) {
        ++step.packets;
        if (v.mask == 0) return;
        ++step.anomalous;
        Mark m;
        m.layer = slice_name(layer_name_of(p));
        m.v = v;
        Args a{m.args};
        a.str("layer", m.layer);
        a.str("packet", packet_type_str(p.packet_type));
        a.u64("token", p.token_index);
        a.u64("packet_id", p.packet_id);
        if (p.packet_type == TTRC_PKT_ATTN_HEAD) {
            a.u64("head", p.attn_head_idx);
            a.u64("heads", p.attn_total_heads);
            if ((p.stats_valid & TTRC_STATS_ATTN_METRICS) != 0) {
                a.num("attn_entropy", p.attn_entropy);
                a.num("attn_max", p.attn_max);
                a.num("attn_sink_mass", p.attn_sink_mass);
            }
        }
        a.u64("nan_count", p.nan_count);
        a.u64("inf_count", p.inf_count);
        append_anomaly_args(a, v);
        const auto it = step.last_by_name.find(m.layer);
        if (it != step.last_by_name.end()) m.node = int64_t(it->second);
        step.marks.push_back(std::move(m));
    }

    void add_boundary(const PacketPayload& p, const Verdict& v) {
        ++stats.token_boundaries;
        if (step.open && (step.token != p.token_index || step.phase != p.phase)) close_step();
        if (!step.open) step.reset(p.token_index, p.phase);
        note_mono(p);
        ++step.packets;
        step.has_boundary = true;
        step.latency = p.inclusive_ns;
        step.n_tokens = p.sample_count;
        step.boundary_mono = p.t_mono_ns;
        step.gpu_timed = (p.stats_valid & TTRC_STATS_GPU_TIMED) != 0;
        if (v.mask != 0) {
            ++step.anomalous;
            step.boundary_v = v;
            Args a{step.boundary_args};
            a.str("packet", packet_type_str(p.packet_type));
            a.u64("token", p.token_index);
            a.u64("packet_id", p.packet_id);
            a.u64("latency_ns", p.inclusive_ns);
            append_anomaly_args(a, v);
        }
        close_step();
    }

    void name_thread(uint32_t tid, uint8_t phase) {
        const size_t slot = tid - kTidUnknown;
        if (tid_named[slot]) return;
        tid_named[slot] = true;
        std::string line = "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":";
        json_append_uint(line, kPerfettoPid);
        line += ",\"tid\":";
        json_append_uint(line, tid);
        line += ",\"args\":{\"name\":";
        json_append_string(line, tid == kTidUnknown ? std::string_view("unknown phase") : phase_str(phase));
        line += "}}";
        emit(line);
        line = "{\"name\":\"thread_sort_index\",\"ph\":\"M\",\"pid\":";
        json_append_uint(line, kPerfettoPid);
        line += ",\"tid\":";
        json_append_uint(line, tid);
        line += ",\"args\":{\"sort_index\":";
        json_append_uint(line, sort_index_of(tid));
        line += "}}";
        emit(line);
    }

    static void head(std::string& line, std::string_view name, std::string_view cat, const char* ph, uint64_t ts) {
        line += "{\"name\":";
        json_append_string(line, name);
        if (!cat.empty()) {
            line += ",\"cat\":";
            json_append_string(line, cat);
        }
        line += ",\"ph\":\"";
        line += ph;
        line += "\"";
        if (ph[0] == 'i') line += ",\"s\":\"p\"";
        line += ",\"ts\":";
        append_us(line, ts);
    }

    static void tail(std::string& line, uint32_t tid) {
        line += ",\"pid\":";
        json_append_uint(line, kPerfettoPid);
        line += ",\"tid\":";
        json_append_uint(line, tid);
    }

    void instant(uint64_t ts, uint32_t tid, const Verdict& v, const std::string& args) {
        Event e;
        e.ts = ts;
        head(e.line, "anomaly: " + anomaly_list(v.mask), "anomaly", "i", ts);
        tail(e.line, tid);
        e.line += ",\"args\":{";
        e.line += args;
        e.line += "}}";
        evs.push_back(std::move(e));
        ++stats.anomalies;
    }

    // Lays the step out, renders its events in time order and forgets it.
    void close_step() {
        if (!step.open) return;
        step.open = false;
        ++stats.steps;
        std::vector<Node>& nodes = step.nodes;
        const std::vector<uint32_t> roots = step.pending; // in completion order

        uint32_t min_depth = std::numeric_limits<uint32_t>::max();
        uint64_t roots_sum = 0;
        for (const uint32_t r : roots) {
            min_depth = std::min(min_depth, nodes[r].depth);
            roots_sum = sat_add(roots_sum, nodes[r].inclusive);
        }
        for (const uint32_t r : roots) {
            if (nodes[r].depth > min_depth) ++stats.orphans;
        }

        // Where the step starts on the monotonic clock, and how long it lasts.
        uint64_t est = step.first_mono;
        if (step.has_boundary && step.boundary_mono != 0) {
            est = step.boundary_mono >= step.latency ? step.boundary_mono - step.latency : 0;
        } else if (step.est_start != std::numeric_limits<uint64_t>::max()) {
            est = step.est_start;
        }
        if (!have_base) {
            have_base = true;
            base = est;
        }
        uint64_t start = std::max(est, base);
        if (have_prev && start < prev_end) {
            start = prev_end;
            ++stats.steps_shifted;
        }
        uint64_t rel = start - base;
        if (rel > kPerfettoMaxNs) {
            rel = kPerfettoMaxNs;
            ++stats.capped;
        }
        const char* dur_from = "none";
        uint64_t dur = 0;
        if (step.has_boundary && step.latency >= roots_sum && step.latency > 0) {
            dur = step.latency;
            dur_from = "latency";
        } else if (roots_sum > 0) {
            dur = roots_sum;
            dur_from = "layers";
        }
        if (dur > kPerfettoMaxNs - rel) {
            dur = kPerfettoMaxNs - rel;
            ++stats.capped;
        }
        have_prev = true;
        prev_end = base + rel + dur;

        // Layout: children back to back from their parent's start, cut at the parent's end.
        std::vector<uint32_t> work;
        const auto place = [&](const std::vector<uint32_t>& list, uint64_t from, uint64_t to) {
            uint64_t cursor = from;
            for (const uint32_t c : list) {
                Node& n = nodes[c];
                uint64_t d = n.inclusive;
                if (d > to - cursor) {
                    d = to - cursor;
                    n.clipped = true;
                    ++stats.clipped;
                }
                n.start = cursor;
                n.dur = d;
                cursor += d;
                work.push_back(c);
            }
        };
        place(roots, 0, dur);
        while (!work.empty()) {
            const uint32_t i = work.back();
            work.pop_back();
            const Node& n = nodes[i];
            place(n.children, n.start, n.start + n.dur);
        }

        const uint32_t tid = tid_of(step.phase);
        name_thread(tid, step.phase);
        const std::string_view phase = phase_str(step.phase);

        evs.clear();
        if (step.has_boundary && step.latency > 0) {
            Event e;
            e.ts = rel;
            head(e.line, "step latency (ms)", "", "C", rel);
            tail(e.line, tid);
            e.line += ",\"args\":{";
            json_append_string(e.line, phase);
            e.line += ':';
            json_append_number(e.line, double(step.latency) / 1e6);
            e.line += "}}";
            evs.push_back(std::move(e));
        }
        {
            Event e;
            e.ts = rel;
            head(e.line, std::string(phase) + " step", "step", "X", rel);
            e.line += ",\"dur\":";
            append_us(e.line, dur);
            tail(e.line, tid);
            e.line += ",\"args\":{";
            Args a{e.line};
            a.u64("token", step.token);
            a.str("phase", phase);
            if (step.has_boundary) {
                a.u64("n_tokens", step.n_tokens);
                a.u64("latency_ns", step.latency);
                a.boolean("gpu_timed", step.gpu_timed);
            }
            a.str("dur_from", dur_from);
            a.u64("layer_calls", nodes.size());
            a.u64("packets", step.packets);
            a.u64("anomalies", step.anomalous);
            if (step.continued) a.boolean("continued", true);
            e.line += "}}";
            evs.push_back(std::move(e));
        }
        if (step.boundary_v.mask != 0) instant(rel, tid, step.boundary_v, step.boundary_args);

        // Slices in pre-order (time order: a subtree lies inside its root, siblings follow).
        std::vector<uint32_t> stack(roots.rbegin(), roots.rend());
        while (!stack.empty()) {
            const uint32_t i = stack.back();
            stack.pop_back();
            const Node& n = nodes[i];
            const uint64_t ts = rel + n.start;
            Event e;
            e.ts = ts;
            head(e.line, n.name, n.cat, "X", ts);
            e.line += ",\"dur\":";
            append_us(e.line, n.dur);
            tail(e.line, tid);
            e.line += ",\"args\":{";
            e.line += n.args;
            if (n.clipped) e.line += ",\"clipped\":true";
            e.line += "}}";
            evs.push_back(std::move(e));
            if (n.v.mask != 0) {
                std::string a;
                Args w{a};
                w.str("layer", n.name);
                w.str("packet", "layer_stats");
                a += ',';
                a += n.args;
                instant(ts, tid, n.v, a);
            }
            for (auto it = n.children.rbegin(); it != n.children.rend(); ++it) stack.push_back(*it);
        }
        for (Mark& m : step.marks) {
            if (m.node < 0) {
                const auto it = step.last_by_name.find(m.layer);
                if (it != step.last_by_name.end()) m.node = int64_t(it->second);
            }
            const uint64_t ts = rel + (m.node >= 0 ? nodes[size_t(m.node)].start : 0);
            instant(ts, tid, m.v, m.args);
        }
        std::stable_sort(evs.begin(), evs.end(), [](const Event& a, const Event& b) { return a.ts < b.ts; });
        for (const Event& e : evs) emit(e.line);
        evs.clear();
    }

    void add(const PacketPayload& p) {
        if (finished) return;
        ++stats.packets;
        const Verdict v = judge(p);
        switch (p.packet_type) {
        case TTRC_PKT_SESSION_META: ++stats.session_meta; break;
        case TTRC_PKT_LAYER_STATS:
            ensure_step(p);
            add_node(p, v);
            break;
        case TTRC_PKT_ATTN_HEAD:
            ++stats.attn_heads;
            ensure_step(p);
            add_mark(p, v);
            break;
        case TTRC_PKT_ACTIVATION_SKETCH:
            ++stats.sketches;
            ensure_step(p);
            add_mark(p, v);
            break;
        case TTRC_PKT_TOKEN_BOUNDARY: add_boundary(p, v); break;
        default: break;
        }
    }

    std::string metadata() const {
        std::string o = "{";
        Args a{o};
        a.str("tensortrace_format", "tensortrace-perfetto");
        a.u64("tensortrace_format_version", uint64_t(kPerfettoFormatVersion));
        a.str("tensortrace_version", library_version());
        if (!opt.source.empty()) a.str("source", opt.source);
        const auto text = [&](const char* k, const std::string& v) {
            if (!v.empty()) a.str(k, v);
        };
        text("model", manifest.model_id);
        text("backend", manifest.backend);
        text("dtype", manifest.dtype);
        text("quant", manifest.quant);
        text("device", manifest.device);
        text("timing_source", manifest.timing_source);
        if (manifest.n_layers > 0) a.u64("n_layers", manifest.n_layers);
        if (manifest.has_seed) a.u64_str("seed", manifest.seed);
        text("git_sha", manifest.git_sha);
        text("hostname", manifest.hostname);
        text("prompt_hash", manifest.prompt_hash);
        text("notes", manifest.notes);
        text("session", manifest.session);
        if (manifest.started_realtime_ns != 0) a.u64_str("started_realtime_ns", manifest.started_realtime_ns);
        a.u64("packets", stats.packets);
        a.u64("steps", stats.steps);
        a.u64("layer_calls", stats.layer_calls);
        a.u64("activation_sketches", stats.sketches);
        a.u64("attention_heads", stats.attn_heads);
        a.u64("token_boundaries", stats.token_boundaries);
        a.u64("anomalies", stats.anomalies);
        a.u64("clipped", stats.clipped);
        a.u64("orphans", stats.orphans);
        a.u64("steps_shifted", stats.steps_shifted);
        a.u64("capped", stats.capped);
        std::string detector;
        if (opt.detect) {
            detector = "producer bits + adaptive detector (drift window ";
            detector += std::to_string(opt.limits.window_tokens);
            detector += " tokens), as tensortrace replay";
        } else {
            detector = "producer bits only";
        }
        a.str("anomaly_detector", detector);
        a.str("timeline", "reconstructed: children back to back from their parent's start in completion order; "
                          "dur = inclusive time; steps at their TokenBoundary time minus the latency");
        a.key("manifest");
        o += manifest_to_json(manifest);
        o += '}';
        return o;
    }

    bool finish() {
        if (finished) return !failed;
        close_step();
        finished = true;
        write("\n],\n\"displayTimeUnit\":\"ns\",\n\"metadata\":");
        write(metadata());
        write("}\n");
        flush();
        return !failed;
    }
};

PerfettoWriter::PerfettoWriter(Sink sink, RunManifest manifest, PerfettoOptions o)
    : impl_(std::make_unique<Impl>(std::move(sink), std::move(manifest), std::move(o))) {}

PerfettoWriter::~PerfettoWriter() = default;

void PerfettoWriter::add(const PacketPayload& p) { impl_->add(p); }
bool PerfettoWriter::finish() { return impl_->finish(); }
bool PerfettoWriter::ok() const noexcept { return !impl_->failed; }
const PerfettoStats& PerfettoWriter::stats() const noexcept { return impl_->stats; }

std::string perfetto_trace(const std::vector<PacketPayload>& packets, const RunManifest& m, const PerfettoOptions& o,
                           PerfettoStats* stats) {
    std::string out;
    PerfettoWriter w(
        [&out](std::string_view s) {
            out += s;
            return true;
        },
        m, o);
    for (const PacketPayload& p : packets) w.add(p);
    w.finish();
    if (stats != nullptr) *stats = w.stats();
    return out;
}

std::string perfetto_us(uint64_t ns) {
    std::string s;
    append_us(s, ns);
    return s;
}

} // namespace tt
