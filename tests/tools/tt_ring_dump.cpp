// tt_ring_dump: test helper for tests/python/test_cross_lang_contract.py.
//
// Attaches to one ring with the production tt::ShmReader and writes every packet it reads to
// --out as one JSON object per line, with every PacketPayload field in lossless form: floats
// as their IEEE-754 bit patterns, the name / tag fields as hex of all their bytes, data[] as
// [index, bits] pairs of its non-zero words. The Python side never parses the wire format.
//
// Usage: tt_ring_dump --name /tt_x --out FILE [--until caught-up|closed] [--timeout-ms N]
//                     [--from-tail] [--wait-stdin] [--jsonl FILE]
//   caught-up  stop once every committed packet was read (the producer is idle)
//   closed     stop once the producer closed the ring and it was drained
//   --wait-stdin  after attaching, read one line from stdin before draining further (lets a
//                 test overrun the ring deterministically while the reader is attached)
//   --jsonl FILE  also write the production JSONL export of the packets read (header line
//                 with the run manifest merged from SessionMeta packets, then
//                 tt::packet_to_json per packet), as the TUI's export does
// stdout: {"event":"attached",...} when attached, {"event":"done"|"timeout",...} at the end.
// Exit status: 0 done, 2 usage error, 3 timeout, 4 output error.
#include "tensortrace/exporters.hpp"
#include "tensortrace/protocol.hpp"
#include "tensortrace/reader.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

namespace {

uint32_t bits_of(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof u);
    return u;
}

void append_hex(std::string& out, const char* bytes, size_t n) {
    static constexpr char kDigits[] = "0123456789abcdef";
    out.push_back('"');
    for (size_t i = 0; i < n; ++i) {
        const auto b = static_cast<unsigned char>(bytes[i]);
        out.push_back(kDigits[b >> 4]);
        out.push_back(kDigits[b & 15u]);
    }
    out.push_back('"');
}

void key(std::string& out, const char* k) {
    out.push_back(',');
    out.push_back('"');
    out += k;
    out += "\":";
}

void u64(std::string& out, const char* k, uint64_t v) {
    key(out, k);
    tt::json_append_uint(out, v);
}

void i64(std::string& out, const char* k, int64_t v) {
    key(out, k);
    tt::json_append_int(out, v);
}

void f32(std::string& out, const char* k, float v) { u64(out, k, bits_of(v)); }

std::string packet_line(const tt::PacketPayload& p) {
    std::string s = "{\"packet_id\":";
    tt::json_append_uint(s, p.packet_id);
    u64(s, "producer_epoch", p.producer_epoch);
    u64(s, "t_mono_ns", p.t_mono_ns);
    u64(s, "t_real_ns", p.t_real_ns);
    u64(s, "inclusive_ns", p.inclusive_ns);
    u64(s, "exclusive_ns", p.exclusive_ns);
    u64(s, "token_index", p.token_index);
    u64(s, "numel", p.numel);
    u64(s, "aux_u64", p.aux_u64);
    key(s, "shape");
    s.push_back('[');
    for (size_t i = 0; i < tt::kMaxShapeDims; ++i) {
        if (i != 0) s.push_back(',');
        tt::json_append_int(s, p.shape[i]);
    }
    s.push_back(']');
    f32(s, "mean", p.mean);
    f32(s, "stddev", p.stddev);
    f32(s, "rms", p.rms);
    f32(s, "min_val", p.min_val);
    f32(s, "max_val", p.max_val);
    f32(s, "abs_max", p.abs_max);
    f32(s, "sparsity", p.sparsity);
    f32(s, "kurtosis", p.kurtosis);
    f32(s, "attn_entropy", p.attn_entropy);
    f32(s, "attn_max", p.attn_max);
    f32(s, "attn_sink_mass", p.attn_sink_mass);
    f32(s, "aux_f32", p.aux_f32);
    u64(s, "sample_count", p.sample_count);
    u64(s, "nan_count", p.nan_count);
    u64(s, "inf_count", p.inf_count);
    u64(s, "anomaly_mask", p.anomaly_mask);
    u64(s, "stats_valid", p.stats_valid);
    i64(s, "layer_index", p.layer_index);
    u64(s, "depth", p.depth);
    u64(s, "attn_head_idx", p.attn_head_idx);
    u64(s, "attn_total_heads", p.attn_total_heads);
    u64(s, "data_count", p.data_count);
    u64(s, "packet_type", p.packet_type);
    u64(s, "layer_kind", p.layer_kind);
    u64(s, "device_kind", p.device_kind);
    u64(s, "device_index", p.device_index);
    u64(s, "phase", p.phase);
    u64(s, "dtype", p.dtype);
    u64(s, "shape_ndim", p.shape_ndim);
    u64(s, "attn_rows", p.attn_rows);
    u64(s, "attn_cols", p.attn_cols);
    u64(s, "flags", p.flags);
    u64(s, "reserved0", p.reserved0);
    key(s, "layer_name_hex");
    append_hex(s, p.layer_name, sizeof p.layer_name);
    key(s, "extra_tag_hex");
    append_hex(s, p.extra_tag, sizeof p.extra_tag);
    key(s, "data_nz");
    s.push_back('[');
    bool first = true;
    for (size_t i = 0; i < tt::kDataElems; ++i) {
        const uint32_t b = bits_of(p.data[i]);
        if (b == 0) continue;
        if (!first) s.push_back(',');
        first = false;
        s.push_back('[');
        tt::json_append_uint(s, i);
        s.push_back(',');
        tt::json_append_uint(s, b);
        s.push_back(']');
    }
    s += "]}";
    return s;
}

std::string stats_json(const char* event, const tt::ShmReader& r) {
    const tt::ReaderStats& st = r.stats();
    std::string s = "{\"event\":";
    tt::json_append_string(s, event);
    key(s, "session");
    tt::json_append_string(s, r.session_name());
    key(s, "state");
    tt::json_append_string(s, tt::reader_state_str(r.state()));
    key(s, "status");
    tt::json_append_string(s, r.status());
    u64(s, "epoch", r.epoch());
    u64(s, "capacity", r.capacity());
    i64(s, "producer_pid", r.producer_pid());
    u64(s, "generation", r.generation());
    u64(s, "read", st.packets_read);
    u64(s, "dropped", st.dropped_packets);
    u64(s, "corrupt", st.corrupt_packets);
    u64(s, "sanitized", st.sanitized_packets);
    u64(s, "retries", st.retries);
    u64(s, "attaches", st.attaches);
    s += "}";
    return s;
}

int usage() {
    std::fprintf(stderr, "usage: tt_ring_dump --name /tt_x --out FILE [--until caught-up|closed] "
                         "[--timeout-ms N] [--from-tail] [--wait-stdin] [--jsonl FILE]\n");
    return 2;
}

uint64_t realtime_ns() noexcept {
    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    return uint64_t(ts.tv_sec) * 1'000'000'000ull + uint64_t(ts.tv_nsec);
}

// The production JSONL export of `packets` (header first, so it is written at the end).
bool write_jsonl(const std::string& path, const std::string& session, const std::vector<std::string>& lines,
                 tt::RunManifest manifest) {
    std::string err;
    tt::FileWriter f(tt::open_export_file(path, true, &err));
    if (!f.is_open()) {
        std::fprintf(stderr, "tt_ring_dump: %s\n", err.c_str());
        return false;
    }
    manifest.session = session;
    f.write_line(tt::jsonl_header_line(manifest, realtime_ns()));
    for (const std::string& line : lines) f.write_line(line);
    if (!f.close()) {
        std::fprintf(stderr, "tt_ring_dump: writing %s: %s\n", path.c_str(), f.error().c_str());
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string name, out_path, jsonl_path, until = "caught-up";
    uint64_t timeout_ms = 10000;
    bool from_tail = false;
    bool wait_stdin = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        if (a == "--name") {
            const char* v = value();
            if (v == nullptr) return usage();
            name = v;
        } else if (a == "--out") {
            const char* v = value();
            if (v == nullptr) return usage();
            out_path = v;
        } else if (a == "--until") {
            const char* v = value();
            if (v == nullptr) return usage();
            until = v;
        } else if (a == "--timeout-ms") {
            const char* v = value();
            if (v == nullptr) return usage();
            char* end = nullptr;
            errno = 0;
            timeout_ms = std::strtoull(v, &end, 10);
            if (errno != 0 || end == v || *end != '\0') return usage();
        } else if (a == "--from-tail") {
            from_tail = true;
        } else if (a == "--wait-stdin") {
            wait_stdin = true;
        } else if (a == "--jsonl") {
            const char* v = value();
            if (v == nullptr) return usage();
            jsonl_path = v;
        } else {
            return usage();
        }
    }
    if (name.empty() || out_path.empty() || (until != "caught-up" && until != "closed")) return usage();

    std::string err;
    tt::FileWriter out = tt::FileWriter(tt::open_export_file(out_path, true, &err));
    if (!out.is_open()) {
        std::fprintf(stderr, "tt_ring_dump: %s\n", err.c_str());
        return 4;
    }

    tt::ReaderOptions opts;
    opts.name = name;
    opts.from_tail = from_tail;
    opts.attach_retry_ns = 5'000'000;
    opts.check_interval_ns = 50'000'000;
    tt::ShmReader reader(opts);

    const uint64_t deadline = tt::monotonic_ns() + timeout_ms * 1'000'000ull;
    std::vector<tt::PacketPayload> batch;
    std::vector<std::string> jsonl;
    tt::RunManifest manifest;
    bool announced = false;
    const char* event = "done";
    for (;;) {
        batch.clear();
        const size_t n = reader.poll(batch, 4096);
        for (const tt::PacketPayload& p : batch) {
            out.write_line(packet_line(p));
            if (!jsonl_path.empty()) {
                tt::manifest_merge_session_meta(manifest, p);
                jsonl.push_back(tt::packet_to_json(p));
            }
        }
        if (!announced && reader.generation() >= 1) {
            std::printf("%s\n", stats_json("attached", reader).c_str());
            std::fflush(stdout);
            announced = true;
            if (wait_stdin) {
                char line[64];
                if (std::fgets(line, sizeof line, stdin) == nullptr) {
                    std::fprintf(stderr, "tt_ring_dump: stdin closed before the go signal\n");
                }
                continue; // drain from here on
            }
        }
        if (reader.generation() >= 1) {
            if (until == "caught-up" && n == 0 && reader.read_head() >= reader.write_head()) break;
            if (until == "closed" && reader.state() == tt::ReaderState::Waiting) break;
        }
        if (tt::monotonic_ns() > deadline) {
            event = "timeout";
            break;
        }
        if (n == 0) {
            const timespec pause{0, 1'000'000};
            nanosleep(&pause, nullptr);
        }
    }
    out.close();
    if (!out.ok()) {
        std::fprintf(stderr, "tt_ring_dump: writing %s: %s\n", out_path.c_str(), out.error().c_str());
        return 4;
    }
    if (!jsonl_path.empty() && !write_jsonl(jsonl_path, reader.session_name(), jsonl, manifest)) return 4;
    std::printf("%s\n", stats_json(event, reader).c_str());
    std::fflush(stdout);
    return std::strcmp(event, "done") == 0 ? 0 : 3;
}
