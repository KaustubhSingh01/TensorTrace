// Session-state and export tests.
//   P1.3: thread-safe names (L4), RFC 8259 JSON / JSONL with NaN/Inf -> null (M7), run
//         manifest header (S3-7), RFC 4180 CSV, private export files (L5).
//   P1.4: SessionState: deque stream with 64-bit ids (M10, L3), unlimited ordered topology
//         (M10), exclusive-time flame (M3), rolling window vs cumulative stats (M2
//         foundation), multi-head attention cache, tokens and clocks (L7), compare reset (L3).
#include "tensortrace/c_api.h"
#include "tensortrace/exporters.hpp"
#include "tensortrace/protocol.hpp"
#include "tensortrace/reader.hpp"
#include "tensortrace/session_state.hpp"

#include <fcntl.h>
#include <ftw.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

static int pass = 0, fail = 0;
#define CHECK(cond, msg)                                                                     \
    do {                                                                                     \
        if (cond) {                                                                          \
            std::printf("  PASS  %s\n", msg);                                                \
            pass++;                                                                          \
        } else {                                                                             \
            std::printf("  FAIL  %s  (line %d)\n", msg, __LINE__);                           \
            fail++;                                                                          \
        }                                                                                    \
    } while (0)

namespace {

std::string num(float v) {
    std::string s;
    tt::json_append_number(s, v);
    return s;
}

std::string jstr(std::string_view v) {
    std::string s;
    tt::json_append_string(s, v);
    return s;
}

const tt::JsonMember* find_member(const std::vector<tt::JsonMember>& ms, std::string_view key) {
    for (const auto& m : ms) {
        if (m.key == key) return &m;
    }
    return nullptr;
}

std::string member_value(std::string_view json, std::string_view key) {
    std::vector<tt::JsonMember> ms;
    if (!tt::json_object_members(json, ms)) return "<invalid>";
    const tt::JsonMember* m = find_member(ms, key);
    return m == nullptr ? "<missing>" : m->value;
}

// RFC 4180 line splitter (the line must end in CRLF).
bool split_csv(const std::string& line, std::vector<std::string>& fields) {
    fields.clear();
    if (line.size() < 2 || line.compare(line.size() - 2, 2, "\r\n") != 0) return false;
    const std::string body = line.substr(0, line.size() - 2);
    std::string cur;
    size_t i = 0;
    for (;;) {
        cur.clear();
        if (i < body.size() && body[i] == '"') {
            ++i;
            for (;;) {
                if (i >= body.size()) return false;
                if (body[i] == '"') {
                    if (i + 1 < body.size() && body[i + 1] == '"') {
                        cur += '"';
                        i += 2;
                        continue;
                    }
                    ++i;
                    break;
                }
                cur += body[i++];
            }
        } else {
            while (i < body.size() && body[i] != ',') {
                if (body[i] == '"' || body[i] == '\r' || body[i] == '\n') return false;
                cur += body[i++];
            }
        }
        fields.push_back(cur);
        if (i == body.size()) return true;
        if (body[i] != ',') return false;
        ++i;
    }
}

tt::PacketPayload base_packet(uint8_t type) {
    tt::PacketPayload p{};
    p.packet_id = 42;
    p.producer_epoch = 7;
    p.t_mono_ns = 123456789;
    p.t_real_ns = 1766361600000000000ull;
    p.packet_type = type;
    p.token_index = 3;
    p.phase = TTRC_PHASE_DECODE;
    p.layer_index = -1;
    return p;
}

std::string read_file(const std::string& path) {
    std::string s;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return "<unreadable>";
    char buf[4096];
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof buf);
        if (n <= 0) break;
        s.append(buf, size_t(n));
    }
    ::close(fd);
    return s;
}

unsigned mode_of(const std::string& path) {
    struct stat st{};
    if (::lstat(path.c_str(), &st) != 0) return 0xFFFF;
    return unsigned(st.st_mode); // file type + permission bits
}

int remove_entry(const char* path, const struct stat*, int, struct FTW*) { return ::remove(path); }

// rm -r without a shell; FTW_PHYS: symlinks are removed, never followed.
bool remove_tree(const std::string& root) { return ::nftw(root.c_str(), remove_entry, 16, FTW_DEPTH | FTW_PHYS) == 0; }

bool starts_with(const std::string& s, const std::string& prefix) { return s.compare(0, prefix.size(), prefix) == 0; }

// The JSON text with the contents of every string literal removed: what is left are the
// structural characters, numbers and literals.
std::string outside_strings(const std::string& json) {
    std::string o;
    bool in_string = false;
    for (size_t i = 0; i < json.size(); ++i) {
        const char c = json[i];
        if (in_string) {
            if (c == '\\') {
                ++i;
            } else if (c == '"') {
                in_string = false;
            }
        } else if (c == '"') {
            in_string = true;
        } else {
            o += c;
        }
    }
    return o;
}

// ---------------------------------------------------------------------------------------
void test_names() {
    std::printf("\n[thread-safe names (L4)]\n");
    CHECK(tt::packet_type_str(TTRC_PKT_LAYER_STATS) == "layer_stats" && tt::packet_type_str(TTRC_PKT_ATTN_HEAD) == "attn_head" &&
              tt::packet_type_str(TTRC_PKT_TOKEN_BOUNDARY) == "token_boundary" &&
              tt::packet_type_str(TTRC_PKT_SESSION_META) == "session_meta" &&
              tt::packet_type_str(TTRC_PKT_ACTIVATION_SKETCH) == "activation_sketch" && tt::packet_type_str(9) == "unknown",
          "packet type names");
    CHECK(tt::layer_kind_str(TTRC_KIND_MLP) == "mlp" && tt::layer_kind_str(TTRC_KIND_LM_HEAD) == "lm_head" &&
              tt::layer_kind_str(200) == "unknown",
          "layer kind names");
    CHECK(tt::dtype_str(TTRC_DTYPE_BF16) == "bf16" && tt::dtype_str(TTRC_DTYPE_Q4_K) == "q4_k" && tt::dtype_str(99) == "other",
          "dtype names");
    CHECK(tt::phase_str(TTRC_PHASE_PREFILL) == "prefill" && tt::phase_str(7) == "unknown", "phase names");
    // The v1 helper returned one static buffer, so two labels in one expression aliased.
    CHECK(tt::device_label(TTRC_DEV_CUDA, 0) != tt::device_label(TTRC_DEV_CUDA, 1) &&
              tt::device_label(TTRC_DEV_CUDA, 1) == "cuda:1" && tt::device_label(TTRC_DEV_CPU, 0) == "cpu" &&
              tt::device_label(99, 2) == "other:2",
          "device labels are independent values");
    CHECK(tt::anomaly_list(TTRC_ANOM_NAN | TTRC_ANOM_ABSMAX_Z | (1u << 12)) == "nan,absmax_z,bit12" &&
              tt::anomaly_list(0).empty() && tt::anomaly_list(TTRC_ANOM_ALL_MASK, '|').find("quant_error") != std::string::npos,
          "anomaly lists");
    CHECK(tt::flag_list(TTRC_FLAG_NAME_TRUNCATED | TTRC_FLAG_ATTN_DOWNSAMPLED) == "name_truncated,attn_downsampled",
          "flag lists");
    tt::PacketPayload p{};
    p.shape_ndim = 3;
    p.shape[0] = 1;
    p.shape[1] = 32;
    p.shape[2] = 4096;
    CHECK(tt::shape_str(p) == "1x32x4096", "shape string");
    p.shape_ndim = 200; // hostile: clamped to 8 dims
    const std::string clamped = tt::shape_str(p);
    CHECK(std::count(clamped.begin(), clamped.end(), 'x') == 7, "hostile ndim clamped to 8 dims");

    std::atomic<int> bad{0};
    std::vector<std::thread> th;
    for (int t = 0; t < 8; ++t) {
        th.emplace_back([t, &bad] {
            for (int i = 0; i < 20000; ++i) {
                const uint8_t idx = uint8_t((t * 31 + i) & 0xFF);
                const std::string want = "cuda:" + std::to_string(unsigned(idx));
                if (tt::device_label(TTRC_DEV_CUDA, idx) != want || tt::device_kind_str(TTRC_DEV_MPS) != "mps") {
                    bad.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& x : th) x.join();
    CHECK(bad.load() == 0, "8 threads x 20000 labels: every result correct (TSan-clean)");
}

void test_json_writer() {
    std::printf("\n[JSON writer: escaping, UTF-8, NaN/Inf -> null (M7)]\n");
    CHECK(jstr("a\"b\\c\nd\te\x01\x1f\x7f/") == "\"a\\\"b\\\\c\\nd\\te\\u0001\\u001f\\u007f/\"",
          "quotes, backslash, control characters and DEL escaped");
    CHECK(jstr(std::string_view("x\0y", 3)) == "\"x\\u0000y\"", "embedded NUL escaped");
    CHECK(jstr("\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80") == "\"\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80\"",
          "valid 2/3/4-byte UTF-8 kept as is");
    const std::string bad = jstr("a\xFF" "b\xE2\x82" "c\xC0\xAF" "d\xED\xA0\x80" "e\xF4\x90\x80\x80");
    const std::string fffd = "\xEF\xBF\xBD";
    CHECK(bad == "\"a" + fffd + "b" + fffd + fffd + "c" + fffd + fffd + "d" + fffd + fffd + fffd + "e" + fffd + fffd +
                     fffd + fffd + "\"",
          "invalid, truncated, overlong, surrogate and >U+10FFFF bytes -> U+FFFD each");
    CHECK(tt::json_is_valid(bad), "escaped invalid input is valid JSON");
    CHECK(num(std::numeric_limits<float>::quiet_NaN()) == "null" && num(std::numeric_limits<float>::infinity()) == "null" &&
              num(-std::numeric_limits<float>::infinity()) == "null",
          "NaN, +Inf, -Inf -> null");
    std::string d;
    tt::json_append_number(d, std::nan(""));
    CHECK(d == "null", "double NaN -> null");
    CHECK(num(0.1f) == "0.1" && num(-0.0f) == "-0" && num(1e-7f) == "1e-07" && num(3.0f) == "3" && num(-2.5f) == "-2.5",
          "shortest round-trip spelling");
    std::mt19937 rng(1234);
    int round_trip_bad = 0, invalid = 0;
    for (int i = 0; i < 200000; ++i) {
        uint32_t bits = rng();
        float f;
        std::memcpy(&f, &bits, sizeof f);
        if (!std::isfinite(f)) continue;
        const std::string s = num(f);
        if (!tt::json_is_valid(s)) ++invalid;
        const float back = std::strtof(s.c_str(), nullptr);
        if (std::memcmp(&back, &f, sizeof f) != 0) ++round_trip_bad;
    }
    CHECK(invalid == 0 && round_trip_bad == 0, "200k random finite floats: valid JSON numbers, bit-exact round trip");
    std::string big;
    tt::json_append_uint(big, UINT64_MAX);
    tt::json_append_int(big, INT64_MIN);
    CHECK(big == "18446744073709551615-9223372036854775808", "64-bit integers written exactly");
}

void test_json_validator() {
    std::printf("\n[strict RFC 8259 validator]\n");
    const char* good[] = {"{}", "[]", "0", "-0", "-0.5e+10", "1E5", "\"x\"", " true ", "null",
                          "{\"a\":[1,2,{\"b\":null}],\"c\":false}", "\"\\ud83d\\ude00\\u00e9\\/\"", "[\"\xC3\xA9\"]"};
    bool all_good = true;
    for (const char* g : good) all_good = all_good && tt::json_is_valid(g);
    CHECK(all_good, "valid documents accepted");
    const char* badv[] = {"",           "NaN",      "Infinity",       "-Infinity", "nan",          "[1,]",
                          "{\"a\":1,}", "01",       "1.",             ".5",        "+1",           "1e",
                          "\"\x01\"",   "\"\\ud800\"", "\"\\udc00\"", "\"\\ud800\\u0041\"",          "{\"a\" 1}",
                          "[1 2]",      "\"abc",    "{} {}",          "[]x",       "\"\xFF\"",     "tru",
                          "nul",        "{1:2}",    "[\"a\\x\"]",     "'a'",       "\"\\u12\"",    "/*c*/1"};
    int accepted = 0;
    for (const char* b : badv) {
        if (tt::json_is_valid(b)) {
            std::printf("        wrongly accepted: %s\n", b);
            ++accepted;
        }
    }
    CHECK(accepted == 0, "29 invalid documents rejected (NaN/Infinity, trailing commas, lone surrogates, ...)");
    std::string deep(64, '[');
    deep += std::string(64, ']');
    std::string deeper(65, '[');
    deeper += std::string(65, ']');
    CHECK(tt::json_is_valid(deep) && !tt::json_is_valid(deeper), "nesting depth limited to 64");

    std::vector<tt::JsonMember> ms;
    const bool ok = tt::json_object_members(
        " {\"backend\" : \"pytorch\", \"seed\":42, \"nested\":{\"a\":[1, 2]}, \"esc\":\"a\\u00e9\\ud83d\\ude00\\n\"} ", ms);
    CHECK(ok && ms.size() == 4, "top-level members extracted");
    CHECK(ok && ms[0].is_string && ms[0].value == "pytorch" && !ms[1].is_string && ms[1].value == "42" &&
              ms[2].value == "{\"a\":[1, 2]}" && ms[3].value == "a\xC3\xA9\xF0\x9F\x98\x80\n",
          "strings unescaped to UTF-8, other values raw");
    std::vector<tt::JsonMember> none;
    CHECK(!tt::json_object_members("[1]", none) && !tt::json_object_members("{\"a\":1,}", none) && none.empty(),
          "non-objects and invalid objects rejected");
}

void test_jsonl_packets() {
    std::printf("\n[JSONL packet records]\n");
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    tt::PacketPayload p = base_packet(TTRC_PKT_LAYER_STATS);
    const char name[] = "layers.3.\"attn\"\\x\n\t\x01\xFF\xC3\xA9";
    std::memcpy(p.layer_name, name, sizeof name);
    p.layer_index = 3;
    p.layer_kind = TTRC_KIND_ATTENTION;
    p.device_kind = TTRC_DEV_CUDA;
    p.device_index = 0;
    p.dtype = TTRC_DTYPE_BF16;
    p.shape_ndim = 3;
    p.shape[0] = 1;
    p.shape[1] = 1;
    p.shape[2] = 896;
    p.numel = 896;
    p.inclusive_ns = 5000;
    p.exclusive_ns = 4000;
    p.stats_valid = TTRC_STATS_BASIC | TTRC_STATS_EXTRAS | TTRC_STATS_ATTN_TILE | TTRC_STATS_ATTN_METRICS |
                    TTRC_STATS_EXCLUSIVE_VALID | TTRC_STATS_GPU_TIMED;
    p.mean = qnan;
    p.stddev = 1.5f;
    p.rms = 2.0f;
    p.min_val = -inf;
    p.max_val = inf;
    p.abs_max = inf;
    p.sparsity = 0.25f;
    p.kurtosis = 3.0f;
    p.sample_count = 896;
    p.nan_count = 2;
    p.inf_count = 1;
    p.attn_entropy = 1.25f;
    p.attn_max = 0.5f;
    p.attn_sink_mass = 0.75f;
    p.attn_rows = 1; // decode: 1 x 32 tile
    p.attn_cols = 32;
    p.aux_u64 = (uint64_t(1) << 32) | 77;
    p.attn_head_idx = 2;
    p.attn_total_heads = 14;
    for (uint32_t c = 0; c < 32; ++c) p.data[tt::ttrc_attn_index(0, c)] = c == 5 ? qnan : float(c) / 32.0f;
    p.anomaly_mask = TTRC_ANOM_NAN | TTRC_ANOM_INF;
    p.flags = TTRC_FLAG_ATTN_DOWNSAMPLED;
    std::memcpy(p.extra_tag, "bf16", 5);
    const std::string j = tt::packet_to_json(p);
    CHECK(tt::json_is_valid(j) && j.find('\n') == std::string::npos, "layer_stats record: valid JSON on one line");
    const std::string bare = outside_strings(j);
    CHECK(bare.find("nan") == std::string::npos && bare.find("NaN") == std::string::npos &&
              bare.find("inf") == std::string::npos && bare.find("Inf") == std::string::npos &&
              bare.find("null") != std::string::npos,
          "no NaN/Infinity tokens outside strings (non-finite values are null)");
    std::vector<tt::JsonMember> ms;
    tt::json_object_members(j, ms);
    const tt::JsonMember* layer = find_member(ms, "layer");
    CHECK(layer != nullptr && layer->value == "layers.3.\"attn\"\\x\n\t\x01\xEF\xBF\xBD\xC3\xA9",
          "hostile layer name survives escaping (invalid byte -> U+FFFD)");
    const std::string stats = member_value(j, "stats");
    CHECK(member_value(stats, "mean") == "null" && member_value(stats, "max") == "null" &&
              member_value(stats, "min") == "null" && member_value(stats, "std") == "1.5" &&
              member_value(stats, "kurtosis") == "3" && member_value(stats, "nan_count") == "2",
          "stats: NaN/Inf -> null, finite values exact");
    const std::string attn = member_value(j, "attn");
    const std::string tile = member_value(attn, "tile");
    CHECK(member_value(attn, "rows") == "1" && member_value(attn, "cols") == "32" && member_value(attn, "q_len") == "1" &&
              member_value(attn, "k_len") == "77" && member_value(attn, "head") == "2" &&
              member_value(attn, "heads") == "14" && member_value(attn, "downsampled") == "true",
          "1x32 decode tile metadata");
    CHECK(std::count(tile.begin(), tile.end(), '[') == 2 && std::count(tile.begin(), tile.end(), ',') == 31 &&
              tile.find("null") != std::string::npos && starts_with(tile, "[[0,0.03125,"),
          "tile: one row of 32 values, NaN entry -> null");
    CHECK(member_value(j, "exclusive_ns") == "4000" && member_value(j, "gpu_timed") == "true" &&
              member_value(j, "device") == "cuda:0" && member_value(j, "shape") == "[1,1,896]" &&
              member_value(j, "anomalies") == "[\"nan\",\"inf\"]" &&
              member_value(j, "flags") == "[\"attn_downsampled\"]" && member_value(j, "extra_tag") == "bf16",
          "timing, device, shape, anomalies, flags, tag");

    p.stats_valid = 0; // nothing valid: no stats object, exclusive -> null
    const std::string j0 = tt::packet_to_json(p);
    CHECK(tt::json_is_valid(j0) && member_value(j0, "stats") == "<missing>" && member_value(j0, "attn") == "<missing>" &&
              member_value(j0, "exclusive_ns") == "null",
          "fields without a valid bit are omitted or null");

    tt::PacketPayload t = base_packet(TTRC_PKT_TOKEN_BOUNDARY);
    t.inclusive_ns = 31000000;
    t.sample_count = 64;
    const std::string jt = tt::packet_to_json(t);
    CHECK(tt::json_is_valid(jt) && member_value(jt, "type") == "token_boundary" && member_value(jt, "latency_ns") == "31000000" &&
              member_value(jt, "n_tokens") == "64" && member_value(jt, "phase") == "decode",
          "token_boundary record");

    tt::PacketPayload s = base_packet(TTRC_PKT_ACTIVATION_SKETCH);
    std::memcpy(s.layer_name, "layers.0.mlp", 13);
    s.data_count = 4;
    s.data[0] = 1.0f;
    s.data[1] = qnan;
    s.data[2] = -inf;
    s.data[3] = 0.5f;
    s.aux_u64 = 16;
    s.numel = 64;
    const std::string js = tt::packet_to_json(s);
    CHECK(tt::json_is_valid(js) && member_value(member_value(js, "sketch"), "values") == "[1,null,null,0.5]" &&
              member_value(member_value(js, "sketch"), "stride") == "16",
          "activation_sketch record: values with NaN/Inf -> null");

    tt::PacketPayload m = base_packet(TTRC_PKT_SESSION_META);
    std::memcpy(m.layer_name, "Qwen/Qwen2.5-0.5B-Instruct", 27);
    std::memcpy(m.extra_tag, "bf16", 5);
    m.layer_index = 24;
    m.device_kind = TTRC_DEV_CUDA;
    m.aux_u64 = 42;
    const char manifest[] = "{\n  \"backend\": \"pytorch\",\n  \"timing_source\": \"cuda_events\",\n  \"x\": [1, 2]\n}";
    std::memcpy(m.data, manifest, sizeof manifest - 1);
    m.data_count = uint16_t(sizeof manifest - 1);
    const std::string jm = tt::packet_to_json(m);
    CHECK(tt::json_is_valid(jm) && jm.find('\n') == std::string::npos &&
              member_value(jm, "manifest") == "{\"backend\":\"pytorch\",\"timing_source\":\"cuda_events\",\"x\":[1,2]}" &&
              member_value(jm, "model") == "Qwen/Qwen2.5-0.5B-Instruct" && member_value(jm, "n_layers") == "24" &&
              member_value(jm, "seed") == "42",
          "session_meta: multi-line producer manifest embedded minified on one line");
    const char broken[] = "{\"backend\": \"pyt\norch\"";
    std::memcpy(m.data, broken, sizeof broken - 1);
    m.data_count = uint16_t(sizeof broken - 1);
    const std::string jb = tt::packet_to_json(m);
    std::vector<tt::JsonMember> bm;
    CHECK(tt::json_is_valid(jb) && tt::json_object_members(jb, bm) && find_member(bm, "manifest") != nullptr &&
              find_member(bm, "manifest")->is_string && find_member(bm, "manifest")->value == broken,
          "invalid producer manifest kept as an escaped string");

    // Hostile, unsanitized bytes: the writer must stay in bounds and emit valid JSON.
    std::mt19937_64 rng(99);
    int invalid_json = 0, bad_csv = 0;
    std::vector<std::string> fields;
    const size_t columns = [] {
        std::vector<std::string> h;
        split_csv(tt::csv_header_line(), h);
        return h.size();
    }();
    for (int i = 0; i < 3000; ++i) {
        tt::PacketPayload h;
        auto* w = reinterpret_cast<unsigned char*>(&h);
        for (size_t k = 0; k < sizeof h; ++k) w[k] = static_cast<unsigned char>(rng());
        if (i % 2 == 0) h.packet_type = uint8_t(i % 6);
        if (i % 3 == 0) tt::sanitize_packet(h);
        if (!tt::json_is_valid(tt::packet_to_json(h))) ++invalid_json;
        if (!split_csv(tt::packet_to_csv(h), fields) || fields.size() != columns) ++bad_csv;
    }
    CHECK(invalid_json == 0, "3000 random hostile packets -> valid JSON (ASan: no out-of-bounds read)");
    CHECK(bad_csv == 0, "3000 random hostile packets -> well-formed CSV rows with the header's column count");
}

void test_manifest() {
    std::printf("\n[run manifest + JSONL header (S3-7)]\n");
    tt::PacketPayload m = base_packet(TTRC_PKT_SESSION_META);
    const std::string long_id(95, 'm');
    std::memcpy(m.layer_name, long_id.data(), long_id.size());
    m.flags = TTRC_FLAG_NAME_TRUNCATED;
    std::memcpy(m.extra_tag, "q4_k_m", 7);
    m.layer_index = 24;
    m.device_kind = TTRC_DEV_CUDA;
    m.device_index = 1;
    m.aux_u64 = 0xFFFFFFFFFFull;
    const std::string full_id = long_id + "-full-name";
    const std::string manifest = "{\"backend\":\"llama.cpp\",\"timing_source\":\"ggml_cb_eval\",\"git_sha\":\"abc123\","
                                 "\"model_id\":\"" + full_id + "\",\"quant\":\"Q4_K_M\",\"n\":1}";
    std::memcpy(m.data, manifest.data(), manifest.size());
    m.data_count = uint16_t(manifest.size());
    tt::RunManifest rm;
    rm.session = "/tt_1_00000001";
    rm.hostname = "recorder-host";
    tt::manifest_merge_session_meta(rm, m);
    CHECK(rm.model_id == full_id && rm.dtype == "q4_k_m" && rm.n_layers == 24 && rm.device == "cuda:1" && rm.has_seed &&
              rm.seed == 0xFFFFFFFFFFull && rm.started_realtime_ns == m.t_real_ns,
          "packet fields merged; truncated model id replaced by the manifest's full id");
    CHECK(rm.backend == "llama.cpp" && rm.timing_source == "ggml_cb_eval" && rm.git_sha == "abc123" && rm.quant == "Q4_K_M" &&
              rm.hostname == "recorder-host" && rm.session == "/tt_1_00000001" && rm.producer_manifest == manifest,
          "manifest strings merged, fields set by the consumer kept");
    tt::RunManifest again = rm;
    tt::PacketPayload other = m;
    std::memcpy(other.extra_tag, "f32", 4);
    tt::manifest_merge_session_meta(again, other);
    tt::manifest_merge_session_meta(again, base_packet(TTRC_PKT_LAYER_STATS));
    CHECK(again.dtype == "q4_k_m" && again.model_id == full_id, "a second SessionMeta never overwrites; other types ignored");

    const std::string mj = tt::manifest_to_json(rm);
    CHECK(tt::json_is_valid(mj) && member_value(mj, "seed") == "1099511627775" &&
              member_value(mj, "producer_manifest") == manifest && member_value(mj, "notes") == "null",
          "manifest JSON: exact seed, producer manifest embedded, empty -> null");
    const std::string hdr = tt::jsonl_header_line(rm, 1766361600123456789ull);
    CHECK(tt::json_is_valid(hdr) && hdr.find('\n') == std::string::npos && member_value(hdr, "type") == "header" &&
              member_value(hdr, "format") == "tensortrace-jsonl" && member_value(hdr, "format_version") == "1" &&
              member_value(hdr, "tensortrace_version") == std::string(tt::library_version()) &&
              member_value(hdr, "exported_realtime_ns") == "1766361600123456789" &&
              member_value(member_value(hdr, "manifest"), "backend") == "llama.cpp",
          "JSONL header line");
    CHECK(tt::library_version() == "2.0.0", "library version comes from the CMake project version");
    tt::RunManifest empty;
    const std::string ej = tt::manifest_to_json(empty);
    CHECK(tt::json_is_valid(ej) && member_value(ej, "model_id") == "null" && member_value(ej, "seed") == "null" &&
              member_value(ej, "producer_manifest") == "null",
          "empty manifest: all nulls");
    tt::RunManifest weird;
    weird.producer_manifest = "[1,2]";
    weird.model_id = "a\"b\xFF";
    const std::string wj = tt::manifest_to_json(weird);
    std::vector<tt::JsonMember> wm;
    CHECK(tt::json_is_valid(wj) && tt::json_object_members(wj, wm) && find_member(wm, "producer_manifest") != nullptr &&
              find_member(wm, "producer_manifest")->is_string,
          "non-object producer manifest embedded as a string");
}

void test_csv() {
    std::printf("\n[CSV (RFC 4180, injection-safe)]\n");
    std::vector<std::string> f;
    CHECK(split_csv(tt::csv_header_line(), f) && f.size() == 39 && f[0] == "packet_id" && f[38] == "extra_tag",
          "header: 39 columns, CRLF");
    std::string o;
    tt::csv_append_field(o, "plain");
    o += ',';
    tt::csv_append_field(o, "a,b");
    o += ',';
    tt::csv_append_field(o, "say \"hi\"");
    o += ',';
    tt::csv_append_field(o, "line\nbreak");
    o += ',';
    tt::csv_append_field(o, "=HYPERLINK(\"x\")");
    o += ',';
    tt::csv_append_field(o, "-1+2");
    o += ',';
    tt::csv_append_field(o, "@sum");
    o += ',';
    tt::csv_append_field(o, "bad\xFF");
    CHECK(o == "plain,\"a,b\",\"say \"\"hi\"\"\",\"line\nbreak\",\"'=HYPERLINK(\"\"x\"\")\",'-1+2,'@sum,bad\xEF\xBF\xBD",
          "quoting, doubled quotes, formula prefixes neutralized, invalid UTF-8 replaced");

    tt::PacketPayload p = base_packet(TTRC_PKT_LAYER_STATS);
    std::memcpy(p.layer_name, "=cmd|' /C calc'!A0", 19);
    p.stats_valid = TTRC_STATS_BASIC;
    p.mean = std::numeric_limits<float>::quiet_NaN();
    p.max_val = std::numeric_limits<float>::infinity();
    p.min_val = -std::numeric_limits<float>::infinity();
    p.stddev = 0.5f;
    p.kurtosis = 9.0f; // EXTRAS not valid -> empty
    p.anomaly_mask = TTRC_ANOM_NAN | TTRC_ANOM_LATENCY_SPIKE;
    const std::string row = tt::packet_to_csv(p);
    CHECK(split_csv(row, f) && f.size() == 39, "packet row: 39 fields, CRLF");
    CHECK(f.size() == 39 && f[0] == "42" && f[1] == "layer_stats" && f[5] == "decode" && f[6] == "-1" &&
              f[7] == "'=cmd|' /C calc'!A0",
          "numeric -1 untouched, formula-like layer name neutralized");
    CHECK(f.size() == 39 && f[17] == "nan" && f[18] == "0.5" && f[20] == "-inf" && f[21] == "inf" && f[24].empty() &&
              f[15].empty(),
          "nan/inf spelled out, invalid fields empty");
    CHECK(f.size() == 39 && f[35] == "129" && f[36] == "nan|latency_spike", "anomaly mask and names");
}

// ---------------------------------------------------------------------------------------
// Private export files (L5). Modes are checked on tmpfs (/dev/shm), because /mnt/d (DrvFS
// without metadata) does not store Unix modes.
// ---------------------------------------------------------------------------------------
void test_private_files() {
    std::printf("\n[private export dir + symlink-safe files (L5)]\n");
    const mode_t old_umask = ::umask(0); // prove 0700 / 0600 do not depend on the umask
    char basebuf[96];
    std::snprintf(basebuf, sizeof basebuf, "/dev/shm/tensortrace-test-%d", int(getpid()));
    const std::string base = basebuf;
    const auto mk = [](const std::string& dir, mode_t mode) {
        return ::mkdir(dir.c_str(), mode) == 0 && ::chmod(dir.c_str(), mode) == 0;
    };
    CHECK(mk(base, 0700) && mk(base + "/xdg", 0700) && mk(base + "/tmp", 0700) && mk(base + "/elsewhere", 0755) &&
              mk(base + "/xdg_link", 0700) && mk(base + "/xdg_open", 0777),
          "test directories on tmpfs");
    ::setenv("TMPDIR", (base + "/tmp").c_str(), 1);

    ::setenv("XDG_RUNTIME_DIR", (base + "/xdg/").c_str(), 1);
    std::string err;
    const std::string d1 = tt::private_export_dir(&err);
    CHECK(d1 == base + "/xdg/tensortrace" && mode_of(d1) == 040700, "$XDG_RUNTIME_DIR/tensortrace created 0700");
    CHECK(tt::private_export_dir() == d1, "reused on the next call");
    ::chmod(d1.c_str(), 0755);
    CHECK(tt::private_export_dir() == d1 && mode_of(d1) == 040700, "a loosened mode is tightened back to 0700");

    CHECK(::symlink((base + "/elsewhere").c_str(), (base + "/xdg_link/tensortrace").c_str()) == 0, "planted symlink");
    ::setenv("XDG_RUNTIME_DIR", (base + "/xdg_link").c_str(), 1);
    const std::string d2 = tt::private_export_dir(&err);
    CHECK(starts_with(d2, base + "/tmp/tensortrace-") && mode_of(d2) == 040700 && mode_of(base + "/elsewhere") == 040755,
          "symlinked subdirectory refused (target untouched) -> fresh mkdtemp dir (0700)");
    ::setenv("XDG_RUNTIME_DIR", (base + "/xdg_open").c_str(), 1);
    const std::string d3 = tt::private_export_dir();
    ::setenv("XDG_RUNTIME_DIR", "relative/dir", 1);
    const std::string d4 = tt::private_export_dir();
    ::unsetenv("XDG_RUNTIME_DIR");
    const std::string d5 = tt::private_export_dir();
    CHECK(starts_with(d3, base + "/tmp/tensortrace-") && starts_with(d4, base + "/tmp/tensortrace-") &&
              starts_with(d5, base + "/tmp/tensortrace-") && d3 != d4 && d4 != d5 && mode_of(d5) == 040700,
          "world-writable, relative or unset $XDG_RUNTIME_DIR -> unique private mkdtemp dirs");
    CHECK(::access((base + "/xdg_open/tensortrace").c_str(), F_OK) != 0, "nothing created in a world-writable runtime dir");

    const std::string f1 = d1 + "/out.jsonl";
    int fd = tt::open_export_file(f1, false, &err);
    CHECK(fd >= 0 && mode_of(f1) == 0100600, "new export file created 0600");
    tt::FileWriter w(fd);
    std::string big;
    for (int i = 0; i < 10000; ++i) big += "{\"i\":" + std::to_string(i) + "}\n";
    CHECK(w.write(big) && w.write_line("last") && w.close() && w.bytes_written() == big.size() + 5 &&
              read_file(f1) == big + "last\n",
          "FileWriter: >64 KiB buffered output written exactly");
    CHECK(!w.write("x") && !w.ok(), "writing after close reports an error");
    CHECK(tt::open_export_file(f1, false, &err) < 0 && err.find("File exists") != std::string::npos,
          "no silent overwrite without --force (O_EXCL)");
    ::chmod(f1.c_str(), 0644);
    fd = tt::open_export_file(f1, true, &err);
    CHECK(fd >= 0 && mode_of(f1) == 0100600 && read_file(f1).empty(), "overwrite: truncated and reset to 0600");
    if (fd >= 0) ::close(fd);

    const std::string victim = base + "/elsewhere/victim.txt";
    fd = ::open(victim.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd >= 0) {
        (void)!::write(fd, "secret", 6);
        ::close(fd);
    }
    const std::string link = d1 + "/link.jsonl";
    CHECK(::symlink(victim.c_str(), link.c_str()) == 0, "planted symlink to a victim file");
    const int a = tt::open_export_file(link, false, &err);
    const int b = tt::open_export_file(link, true, &err);
    CHECK(a < 0 && b < 0 && err.find("symlink") != std::string::npos && read_file(victim) == "secret",
          "symlink refused with and without overwrite; victim untouched");
    const std::string fifo = d1 + "/fifo.jsonl";
    CHECK(::mkfifo(fifo.c_str(), 0600) == 0 && tt::open_export_file(fifo, true, &err) < 0 &&
              err.find("not a regular file") != std::string::npos,
          "FIFO refused without blocking");
    CHECK(tt::open_export_file(d1, true, &err) < 0 && err.find("not a regular file") != std::string::npos,
          "directory refused");

    std::string pa, pb;
    const int ua = tt::create_unique_export_file(d1, "tensortrace", ".csv", &pa, &err);
    const int ub = tt::create_unique_export_file(d1, "tensortrace", ".csv", &pb, &err);
    CHECK(ua >= 0 && ub >= 0 && pa != pb && mode_of(pa) == 0100600 && mode_of(pb) == 0100600 && pa.size() > 4 &&
              pa.compare(pa.size() - 4, 4, ".csv") == 0,
          "unique timestamped names, both 0600");
    if (ua >= 0) ::close(ua);
    if (ub >= 0) ::close(ub);

    const int full = ::open("/dev/full", O_WRONLY | O_CLOEXEC);
    if (full >= 0) {
        tt::FileWriter fw(full);
        fw.write(std::string(70000, 'x'));
        CHECK(!fw.ok() && fw.error().find("No space left") != std::string::npos && !fw.close(),
              "write errors are reported (/dev/full)");
    } else {
        CHECK(false, "/dev/full available");
    }

    ::umask(old_umask);
    CHECK(remove_tree(base) && ::access(base.c_str(), F_OK) != 0, "test directories removed");
}

// =========================================================================================
// P1.4: SessionState
// =========================================================================================
constexpr uint64_t kMs = 1000000ull;

struct LayerSpec {
    const char* name;
    int32_t layer_index;
    uint64_t token;
    uint8_t phase = TTRC_PHASE_DECODE;
    uint64_t inclusive_ns = 0;
    uint64_t exclusive_ns = 0;
    bool exclusive_valid = true;
    uint32_t depth = 0;
    float rms = 1.0f;
    float abs_max = 1.0f;
    float sparsity = 0.1f;
    uint32_t anomaly_mask = 0;
};

class Feeder {
public:
    explicit Feeder(tt::SessionState& s, uint64_t epoch = 1, uint64_t first_id = 1) : s_(s), epoch_(epoch), id_(first_id) {}

    tt::PacketPayload base(uint8_t type, uint64_t token, uint8_t phase) {
        tt::PacketPayload p{};
        p.packet_id = id_++;
        p.producer_epoch = epoch_;
        p.packet_type = type;
        p.token_index = token;
        p.phase = phase;
        p.t_mono_ns = mono_ += 1000;
        p.t_real_ns = 1766361600000000000ull + mono_;
        p.layer_index = -1;
        return p;
    }
    uint64_t layer(const LayerSpec& l) {
        tt::PacketPayload p = base(TTRC_PKT_LAYER_STATS, l.token, l.phase);
        std::snprintf(p.layer_name, sizeof p.layer_name, "%s", l.name);
        p.layer_index = l.layer_index;
        p.layer_kind = TTRC_KIND_MLP;
        p.inclusive_ns = l.inclusive_ns;
        p.exclusive_ns = l.exclusive_ns;
        p.depth = l.depth;
        p.stats_valid = TTRC_STATS_BASIC | (l.exclusive_valid ? TTRC_STATS_EXCLUSIVE_VALID : 0u);
        p.rms = l.rms;
        p.abs_max = l.abs_max;
        p.mean = 0.5f;
        p.max_val = l.abs_max;
        p.min_val = -l.abs_max;
        p.sparsity = l.sparsity;
        p.anomaly_mask = l.anomaly_mask;
        s_.ingest(p, arrival_ += kMs);
        return p.packet_id;
    }
    void token(uint64_t token, uint8_t phase, uint64_t latency_ns, uint32_t n_tokens = 1) {
        tt::PacketPayload p = base(TTRC_PKT_TOKEN_BOUNDARY, token, phase);
        std::snprintf(p.layer_name, sizeof p.layer_name, "token");
        p.inclusive_ns = latency_ns;
        p.sample_count = n_tokens;
        s_.ingest(p, arrival_ += kMs);
    }
    void attn(const char* name, uint64_t token, uint16_t head, uint16_t heads, uint32_t rows, uint32_t cols,
              float base_value) {
        tt::PacketPayload p = base(TTRC_PKT_ATTN_HEAD, token, rows == cols ? TTRC_PHASE_PREFILL : TTRC_PHASE_DECODE);
        std::snprintf(p.layer_name, sizeof p.layer_name, "%s", name);
        p.attn_head_idx = head;
        p.attn_total_heads = heads;
        p.attn_rows = uint8_t(rows);
        p.attn_cols = uint8_t(cols);
        p.aux_u64 = (uint64_t(rows) << 32) | (cols * 4u);
        p.stats_valid = TTRC_STATS_ATTN_TILE | TTRC_STATS_ATTN_METRICS;
        p.attn_entropy = 0.5f + float(head);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < cols; ++c) p.data[tt::ttrc_attn_index(r, c)] = base_value + float(r * 100 + c);
        }
        s_.ingest(p, arrival_ += kMs);
    }
    void raw(tt::PacketPayload p) {
        p.packet_id = id_++;
        p.producer_epoch = epoch_;
        s_.ingest(p, arrival_ += kMs);
    }
    uint64_t next_id() const { return id_; }

private:
    tt::SessionState& s_;
    uint64_t epoch_;
    uint64_t id_;
    uint64_t mono_ = 1000000;
    uint64_t arrival_ = 0;
};

std::vector<std::string> child_labels(const tt::SessionState& s, int32_t node) {
    std::vector<std::string> out;
    if (node < -1 || (node >= 0 && size_t(node) >= s.topology().size())) return {"<missing node>"};
    const auto& list = node < 0 ? s.topology_roots() : s.topology()[size_t(node)].children;
    for (int32_t c : list) out.push_back(s.topology()[size_t(c)].label);
    return out;
}

int32_t node_of(const tt::SessionState& s, const std::string& full) {
    for (size_t i = 0; i < s.topology().size(); ++i) {
        if (s.topology()[i].full == full) return int32_t(i);
    }
    return -2;
}

void test_session_stream() {
    std::printf("\n[SessionState: deque stream, 64-bit packet ids (M10, L3)]\n");
    tt::SessionLimits lim;
    lim.stream_capacity = 64;
    tt::SessionState s(lim);
    const uint64_t base_id = 5000000000ull; // > 2^32: the v1 int ids truncated these
    Feeder f(s, 9, base_id);
    for (int i = 0; i < 200; ++i) f.layer({"model.layers.0.mlp", 0, uint64_t(i), TTRC_PHASE_DECODE, 1000, 1000});
    CHECK(s.stream().size() == 64 && s.stream().front().packet_id == base_id + 136 && s.stream().back().packet_id == base_id + 199,
          "bounded deque keeps the newest 64 packets");
    const tt::PacketPayload* last = s.find_packet(base_id + 199);
    CHECK(last != nullptr && last->packet_id == base_id + 199 && s.find_packet(base_id + 100) == nullptr &&
              s.find_packet(base_id + 136) != nullptr,
          "find_packet: exact 64-bit lookup, evicted ids return null");
    CHECK(s.packets_total() == 200 && s.packets_of_type(TTRC_PKT_LAYER_STATS) == 200 && s.packets_of_type(77) == 0 &&
              s.epoch() == 9 && s.sessions_seen() == 1,
          "counters and epoch");

    tt::SessionLimits small;
    small.stream_capacity = 3;
    tt::SessionState u(small);
    tt::PacketPayload q{};
    q.producer_epoch = 4;
    q.packet_type = TTRC_PKT_LAYER_STATS;
    bool found_all = true;
    for (uint64_t id : {10ull, 5ull, 20ull}) {
        q.packet_id = id;
        u.ingest(q, 0);
    }
    for (uint64_t id : {10ull, 5ull, 20ull}) found_all = found_all && u.find_packet(id) != nullptr && u.find_packet(id)->packet_id == id;
    CHECK(found_all && u.find_packet(7) == nullptr, "out-of-order ids (replay/hostile): linear lookup still exact");
    for (uint64_t id : {30ull, 40ull, 50ull}) {
        q.packet_id = id;
        u.ingest(q, 0);
    }
    CHECK(u.find_packet(5) == nullptr && u.find_packet(40) != nullptr && u.find_packet(50)->packet_id == 50,
          "after the inversion is evicted, lookups stay exact");
}

void test_session_topology() {
    std::printf("\n[SessionState: unlimited topology ordered by layer index (M10)]\n");
    tt::SessionState s;
    Feeder f(s);
    char name[96];
    f.layer({"model.embed_tokens", -1, 0, TTRC_PHASE_PREFILL, 10, 10});
    for (int i = 0; i < 40; ++i) { // forward hooks fire post-order: children first
        std::snprintf(name, sizeof name, "model.layers.%d.self_attn", i);
        f.layer({name, i, 0, TTRC_PHASE_PREFILL, 10, 10, true, 1});
        std::snprintf(name, sizeof name, "model.layers.%d.mlp", i);
        f.layer({name, i, 0, TTRC_PHASE_PREFILL, 10, 10, true, 1});
        std::snprintf(name, sizeof name, "model.layers.%d", i);
        f.layer({name, i, 0, TTRC_PHASE_PREFILL, 25, 5});
    }
    f.layer({"model.norm", -1, 0, TTRC_PHASE_PREFILL, 3, 3});
    f.layer({"lm_head", -1, 0, TTRC_PHASE_PREFILL, 7, 7});
    for (int i = 0; i < 600; ++i) {
        std::snprintf(name, sizeof name, "extra.k%d", i);
        f.layer({name, -1, 0, TTRC_PHASE_PREFILL, 1, 1});
    }
    CHECK(s.topology().size() == 726 && s.layers().size() == 723 && s.dropped_layer_names() == 0,
          "726 nodes / 723 traced layers: no 512 cap");
    CHECK(child_labels(s, -1) == std::vector<std::string>({"model", "lm_head", "extra"}), "roots in execution order");
    CHECK(child_labels(s, node_of(s, "model")) == std::vector<std::string>({"embed_tokens", "layers", "norm"}),
          "embedding first, norm after the last layer");
    const std::vector<std::string> layer_labels = child_labels(s, node_of(s, "model.layers"));
    CHECK(layer_labels.size() == 40 && layer_labels[2] == "2" && layer_labels[10] == "10" && layer_labels[39] == "39",
          "layers 0..39 in numeric order");
    CHECK(child_labels(s, node_of(s, "model.layers.7")) == std::vector<std::string>({"self_attn", "mlp"}),
          "siblings in first-seen order");
    const tt::TopologyNode& blk = s.topology()[size_t(node_of(s, "model.layers.7"))];
    CHECK(blk.layer >= 0 && s.layers()[size_t(blk.layer)].name == "model.layers.7" && blk.depth == 2 && blk.label == "7",
          "a block is both a traced layer and an inner node");

    tt::SessionState o;
    Feeder g(o);
    g.layer({"model.layers.10.mlp", 10, 0});
    g.layer({"model.layers.2.mlp", 2, 0});
    g.layer({"model.layers.1.mlp", 1, 0});
    g.layer({"attn_norm-1", 1, 0});
    g.layer({"attn_norm-0", 0, 0});
    CHECK(child_labels(o, node_of(o, "model.layers")) == std::vector<std::string>({"1", "2", "10"}),
          "late arrivals still sorted by layer index (1, 2, 10 - not 1, 10, 2)");
    CHECK(child_labels(o, -1) == std::vector<std::string>({"attn_norm-0", "attn_norm-1", "model"}),
          "flat ggml-style names sorted by their -N layer index");

    const size_t all = s.visible_nodes().size();
    s.set_expanded(node_of(s, "model.layers"), false);
    const size_t collapsed = s.visible_nodes().size();
    s.set_all_expanded(true);
    CHECK(all == 726 && collapsed == 726 - 120 && s.visible_nodes().size() == 726, "collapse hides the 120 layer nodes");
    CHECK(s.visible_nodes()[0] == node_of(s, "model") && s.visible_nodes()[1] == node_of(s, "model.embed_tokens"),
          "visible list is depth-first");

    tt::SessionLimits lim;
    lim.topology_nodes = 10;
    tt::SessionState guard(lim);
    Feeder h(guard);
    for (int i = 0; i < 20; ++i) {
        std::snprintf(name, sizeof name, "n%d", i);
        h.layer({name, -1, 0});
    }
    CHECK(guard.topology().size() == 10 && guard.layers().size() == 10 && guard.dropped_layer_names() == 10 &&
              guard.packets_total() == 20,
          "memory guard: names beyond the node budget are counted, never silently lost");
}

void test_session_flame() {
    std::printf("\n[SessionState: exclusive-time flame, no double counting (M3)]\n");
    tt::SessionState s;
    Feeder f(s);
    f.layer({"model.layers.0.self_attn", 0, 0, TTRC_PHASE_PREFILL, 35, 35, true, 1});
    f.layer({"model.layers.0.mlp", 0, 0, TTRC_PHASE_PREFILL, 25, 25, true, 1});
    f.layer({"model.layers.0", 0, 0, TTRC_PHASE_PREFILL, 100, 40, true, 0});
    f.token(0, TTRC_PHASE_PREFILL, 120, 7);
    const std::vector<tt::FlameEntry> fl = s.flame(tt::FlameScope::Session);
    uint64_t incl = 0;
    for (const auto& e : fl) incl += e.inclusive_ns;
    CHECK(s.flame_total_ns(tt::FlameScope::Session) == 100 && incl == 160,
          "flame total 100 ns = root inclusive (sum of inclusive would double-count: 160)");
    CHECK(fl.size() == 3 && fl[0].flame_ns == 40 && fl[1].flame_ns == 35 && fl[2].flame_ns == 25 &&
              std::fabs(fl[0].share - 0.40) < 1e-9 && std::fabs(fl[2].share - 0.25) < 1e-9 &&
              s.layers()[size_t(fl[0].layer)].name == "model.layers.0",
          "entries sorted by exclusive time with shares");
    CHECK(s.tokens().size() == 1 && s.tokens()[0].flame_ns == 100 && s.tokens()[0].latency_ns == 120 &&
              s.tokens()[0].n_tokens == 7,
          "token record: latency 120 ns, traced exclusive time 100 ns");

    tt::SessionState t;
    Feeder g(t);
    g.layer({"root", -1, 0, TTRC_PHASE_DECODE, 50, 0, false, 0});
    g.layer({"root.child", -1, 0, TTRC_PHASE_DECODE, 20, 0, false, 1});
    CHECK(t.flame_total_ns(tt::FlameScope::Session) == 50 && t.find_layer("root.child")->untimed_nested == 1 &&
              t.find_layer("root.child")->total_flame_ns == 0,
          "without exclusive times only root frames count; nested ones are flagged");

    tt::SessionLimits lim;
    lim.window_tokens = 4;
    tt::SessionState w(lim);
    Feeder h(w);
    h.layer({"blk", 0, 0, TTRC_PHASE_PREFILL, 1000, 1000});
    h.token(0, TTRC_PHASE_PREFILL, 1000, 16);
    for (uint64_t tok = 1; tok <= 20; ++tok) {
        h.layer({"blk", 0, tok, TTRC_PHASE_DECODE, tok * 10, tok * 10});
        h.token(tok, TTRC_PHASE_DECODE, tok * 10);
    }
    CHECK(w.latest_token() == 20 && w.flame_total_ns(tt::FlameScope::LastToken) == 200 &&
              w.flame_total_ns(tt::FlameScope::Window) == 170 + 180 + 190 + 200 &&
              w.flame_total_ns(tt::FlameScope::Session) == 1000 + 2100,
          "scopes: last token 200, window (tokens 17..20) 740, session 3100");
}

void test_session_window() {
    std::printf("\n[SessionState: rolling per-token window vs cumulative stats (M2 foundation)]\n");
    tt::SessionLimits lim;
    lim.window_tokens = 8;
    tt::SessionState s(lim);
    Feeder f(s);
    f.layer({"model.layers.5.mlp", 5, 0, TTRC_PHASE_PREFILL, 900, 900, true, 0, 9.0f, 50.0f});
    for (uint64_t tok = 1; tok <= 40; ++tok) {
        const bool late = tok > 32;
        f.layer({"model.layers.5.mlp", 5, tok, TTRC_PHASE_DECODE, late ? 200u : 100u, late ? 200u : 100u, true, 0,
                 late ? 2.0f : 1.0f, late ? 5.0f : 1.0f, late ? 0.3f : 0.1f});
    }
    const tt::LayerSummary* l = s.find_layer("model.layers.5.mlp");
    const tt::LayerDrift d = s.layer_drift(*l);
    CHECK(d.valid && d.current.tokens == 8 && d.previous.tokens == 8 && d.current.first_token == 33 &&
              d.current.last_token == 40 && d.previous.first_token == 25 && d.previous.last_token == 32,
          "windows: [33..40] vs [25..32] of the decode phase");
    CHECK(std::fabs(d.abs_max_delta - 4.0) < 1e-9 && std::fabs(d.rms_delta - 1.0) < 1e-6 &&
              std::fabs(d.sparsity_delta - 0.2) < 1e-6 && std::fabs(d.latency_ratio - 2.0) < 1e-9,
          "real MaxAct delta 4.0, rms +1.0, sparsity +0.2, latency x2");
    CHECK(l->cum_abs_max.n == 41 && std::fabs(l->cum_abs_max.mean - (50.0 + 32.0 + 40.0) / 41.0) < 1e-9 &&
              l->cum_abs_max.max == 50.0,
          "cumulative stats are kept separately (mean 2.98 includes the prefill outlier)");
    CHECK(l->recent.size() <= 2 * 8 + 1 && l->recent.back().token_index == 40, "rolling samples bounded to 2W+1");

    // A module called twice in one token (tied weights) is one sample.
    tt::SessionState t;
    Feeder g(t);
    g.layer({"shared.proj", -1, 3, TTRC_PHASE_DECODE, 30, 30, true, 0, 1.0f, 2.0f, 0.2f});
    g.layer({"shared.proj", -1, 3, TTRC_PHASE_DECODE, 50, 50, true, 0, 3.0f, 7.0f, 0.4f});
    const tt::MetricSample* ms = t.last_sample(*t.find_layer("shared.proj"));
    CHECK(ms != nullptr && t.find_layer("shared.proj")->recent.size() == 1 && ms->calls == 2 && ms->inclusive_ns == 80 &&
              ms->flame_ns == 80 && std::fabs(ms->rms - 2.0f) < 1e-6f && ms->abs_max == 7.0f &&
              std::fabs(ms->sparsity - 0.3f) < 1e-6f,
          "two calls in one token: times summed, rms/sparsity averaged, max kept");
    g.layer({"shared.proj", -1, 3, TTRC_PHASE_DECODE, 5, 5, true, 0, 1.0f, std::numeric_limits<float>::quiet_NaN()});
    g.layer({"shared.proj", -1, 3, TTRC_PHASE_DECODE, 5, 5, true, 0, 1.0f, 9.0f});
    CHECK(std::isnan(t.last_sample(*t.find_layer("shared.proj"))->abs_max) &&
              t.find_layer("shared.proj")->cum_abs_max.nonfinite == 1,
          "a NaN stays visible in the token sample and is counted, not averaged, cumulatively");

    // Excess kurtosis is averaged over the calls that carried it (TTRC_STATS_EXTRAS) only.
    const float kurt[] = {1.0f, 9.0f, 3.0f};
    const bool extras[] = {true, false, true};
    for (int i = 0; i < 3; ++i) {
        tt::PacketPayload p = g.base(TTRC_PKT_LAYER_STATS, 4, TTRC_PHASE_DECODE);
        std::snprintf(p.layer_name, sizeof p.layer_name, "shared.proj");
        p.stats_valid = TTRC_STATS_BASIC | (extras[i] ? TTRC_STATS_EXTRAS : 0u);
        p.kurtosis = kurt[i];
        p.rms = 1.0f;
        p.abs_max = 1.0f;
        t.ingest(p, p.t_mono_ns);
    }
    const tt::MetricSample* ks = t.last_sample(*t.find_layer("shared.proj"));
    CHECK(ks != nullptr && ks->token_index == 4 && ks->calls == 3 && ks->kurt_calls == 2 &&
              std::fabs(ks->kurtosis - 2.0f) < 1e-6f,
          "excess kurtosis averaged over the 2 of 3 calls that carried it");
}

void test_session_attention() {
    std::printf("\n[SessionState: multi-head attention cache (layer, token, head)]\n");
    tt::SessionLimits lim;
    lim.attention_tiles = 6;
    tt::SessionState s(lim);
    Feeder f(s);
    const char* L = "model.layers.3.self_attn";
    for (uint16_t h = 0; h < 4; ++h) f.attn(L, 7, h, 14, 32, 32, 0.0f); // prefill: causal 32x32
    for (uint16_t h = 0; h < 4; ++h) f.attn(L, 8, h, 14, 1, 32, 0.5f);  // decode: 1x32
    CHECK(s.attention_cache_size() == 6 && s.attention(L, 7, 0) == nullptr && s.attention(L, 7, 1) == nullptr &&
              s.attention(L, 7, 2) != nullptr,
          "oldest tiles evicted at the cache limit");
    CHECK(s.attention_heads(L, 8) == std::vector<uint16_t>({0, 1, 2, 3}) &&
              s.attention_tokens(L) == std::vector<uint64_t>({7, 8}) && s.attention_layers() == std::vector<std::string>({L}),
          "heads of (layer, token) listed for n/p head switching");
    const tt::AttnTile* t = s.attention(L, 8, 2);
    CHECK(t != nullptr && t->rows == 1 && t->cols == 32 && t->data.size() == 32 && t->at(0, 5) == 5.5f &&
              t->heads == 14 && t->k_len == 128 && t->q_len == 1 && t->metrics_valid && t->entropy == 2.5f &&
              t->phase == TTRC_PHASE_DECODE,
          "1x32 decode tile stored compactly with its metrics");
    const tt::AttnTile* p = s.attention(L, 7, 3);
    CHECK(p != nullptr && p->rows == 32 && p->data.size() == 1024 && p->at(31, 31) == 3131.0f && p->at(40, 0) == 0.0f,
          "32x32 prefill tile intact, out-of-range reads return 0");
    CHECK(s.latest_attention().has_value() && s.latest_attention()->token_index == 8 && s.latest_attention()->head == 3,
          "latest tile tracked for the default view");
    CHECK(s.find_layer(L) != nullptr && s.find_layer(L)->attn_packets == 8 && s.find_layer(L)->attn_heads == 14 &&
              s.find_layer(L)->packets == 0 && s.flame_total_ns(tt::FlameScope::Session) == 0,
          "AttnHead packets never enter timing or flame totals");
    for (int i = 0; i < 1000; ++i) f.attn(L, 9, 0, 14, 1, 32, float(i));
    CHECK(s.attention_cache_size() == 6 && s.attention(L, 9, 0) != nullptr && s.attention(L, 9, 0)->at(0, 0) == 999.0f,
          "re-published key overwritten in place; eviction order stays bounded");

    // Opt-in: the newest prefill tiles of each layer survive a long decode.
    tt::SessionLimits keep;
    keep.attention_tiles = 12;
    keep.prefill_keep_tiles = 100; // clamped to attention_tiles / 2 = 6
    tt::SessionState k(keep);
    CHECK(k.limits().prefill_keep_tiles == 6, "prefill budget clamped to half of the cache");
    Feeder g(k);
    const char* A = "model.layers.0.self_attn";
    const char* B = "model.layers.1.self_attn";
    for (uint16_t h = 0; h < 2; ++h) g.attn(A, 0, h, 8, 4, 4, 0.0f); // prefill of request 1
    for (uint16_t h = 0; h < 2; ++h) g.attn(B, 0, h, 8, 4, 4, 0.0f);
    for (uint64_t tok = 1; tok <= 50; ++tok) {
        for (uint16_t h = 0; h < 2; ++h) {
            g.attn(A, tok, h, 8, 1, 8, 0.0f);
            g.attn(B, tok, h, 8, 1, 8, 0.0f);
        }
    }
    CHECK(k.attention_cache_size() == 12 && k.attention(A, 0, 0) != nullptr && k.attention(A, 0, 1) != nullptr &&
              k.attention(B, 0, 1) != nullptr && k.attention(A, 50, 1) != nullptr && k.attention(A, 48, 0) == nullptr,
          "50 decode tokens later the prompt tiles are still cached beside the newest decode tiles");
    CHECK(k.attention_tokens(A).front() == 0 && k.attention_tokens(A).back() == 50, "prefill and newest decode listed");
    for (uint16_t h = 0; h < 2; ++h) g.attn(A, 51, h, 8, 4, 4, 1.0f); // prefill of request 2 (layer A only)
    for (uint64_t tok = 52; tok <= 60; ++tok) g.attn(A, tok, 0, 8, 1, 8, 0.0f);
    CHECK(k.attention(A, 0, 0) == nullptr && k.attention(A, 0, 1) == nullptr && k.attention(A, 51, 0) != nullptr &&
              k.attention(A, 51, 1) != nullptr && k.attention(B, 0, 0) != nullptr,
          "a newer prefill of a layer releases that layer's previous prompt tiles first");
    for (int i = 0; i < 1000; ++i) g.attn(B, 61, 0, 8, 1, 8, float(i)); // stale entries -> compaction
    for (uint64_t tok = 62; tok <= 100; ++tok) g.attn(B, tok, uint16_t(tok % 3), 8, 1, 8, 0.0f);
    CHECK(k.attention_cache_size() == 12 && k.attention(A, 51, 1) != nullptr && k.attention(B, 0, 0) != nullptr &&
              k.attention(B, 0, 1) != nullptr && k.attention(B, 100, 1) != nullptr,
          "kept tiles survive the compaction of the eviction order");
    for (uint64_t tok = 0; tok < 40; ++tok) {
        for (uint16_t h = 0; h < 4; ++h) g.attn(("wide.layer" + std::to_string(tok)).c_str(), 3000, h, 4, 4, 4, 0.0f);
    }
    CHECK(k.attention_cache_size() == 12, "many prefill layers never exceed the cache (budget of 6 kept tiles)");
}

void test_session_tokens_and_clock() {
    std::printf("\n[SessionState: tokens, wall clock vs monotonic (L7), rate]\n");
    ::setenv("TZ", "UTC", 1);
    ::tzset();
    CHECK(tt::format_wall_clock(1766361600123000000ull) == "00:00:00.123" && tt::format_wall_clock(1766365261999999999ull) ==
                                                                                  "01:01:01.999" &&
              tt::format_wall_clock(0) == "--:--:--.---",
          "HH:MM:SS.mmm from CLOCK_REALTIME");
    CHECK(tt::format_duration_ns(850) == "850 ns" && tt::format_duration_ns(12345) == "12.3 us" &&
              tt::format_duration_ns(4560000) == "4.56 ms" && tt::format_duration_ns(1230000000) == "1.23 s",
          "duration formatting");
    tt::SessionState s;
    Feeder f(s);
    tt::PacketPayload a = f.base(TTRC_PKT_LAYER_STATS, 0, TTRC_PHASE_DECODE);
    a.t_mono_ns = 1000;
    a.t_real_ns = 1766361600000000000ull;
    std::snprintf(a.layer_name, sizeof a.layer_name, "x");
    tt::PacketPayload b = a;
    b.t_mono_ns = 5000;
    b.t_real_ns = 1766361500000000000ull; // wall clock stepped back 100 s (NTP)
    f.raw(a);
    f.raw(b);
    CHECK(s.session_elapsed_ns() == 4000, "elapsed time from CLOCK_MONOTONIC, immune to wall-clock steps");
    tt::SessionState r;
    tt::PacketPayload q{};
    q.producer_epoch = 1;
    q.packet_type = TTRC_PKT_LAYER_STATS;
    for (uint64_t i = 0; i < 30; ++i) {
        q.packet_id = i + 1;
        r.ingest(q, 10000000000ull + i * 10 * kMs);
    }
    CHECK(r.rate_hz(10000000000ull + 300 * kMs) == 30.0 && r.rate_hz(10000000000ull + 2500 * kMs) == 0.0,
          "rate meter: packets over the last second");
    CHECK(!s.has_tokens() && s.latest_token() == 0, "no TokenBoundary yet");
    f.token(4, TTRC_PHASE_DECODE, 3 * kMs);
    CHECK(s.has_tokens() && s.latest_token() == 4 && s.tokens().back().t_real_ns != 0 && s.tokens().back().latency_ns == 3 * kMs,
          "TokenBoundary history");
}

void test_session_compare_and_reset() {
    std::printf("\n[SessionState: compare selection and session changes (L3)]\n");
    tt::CompareState c;
    c.toggle();
    CHECK(c.picking() && !c.active() && !c.a(), "toggle starts picking");
    c.pick(5000000001ull);
    c.toggle(); // leave before picking B
    CHECK(!c.picking() && !c.active() && !c.a() && !c.b(), "leaving clears A (v1 kept a stale cmp_a)");
    c.toggle();
    CHECK(c.picking() && !c.a(), "re-entering starts clean");
    c.pick(5000000001ull);
    c.pick(5000000001ull);
    CHECK(c.picking() && !c.b(), "B must differ from A");
    c.pick(7000000002ull);
    CHECK(c.active() && !c.picking() && *c.a() == 5000000001ull && *c.b() == 7000000002ull, "A/B keep full 64-bit ids");
    c.pick(9);
    CHECK(*c.b() == 7000000002ull, "picks are ignored once both are set");
    c.toggle();
    CHECK(!c.active() && !c.a() && !c.b(), "toggle off clears both");
    c.begin();
    c.pick(1);
    c.cancel();
    CHECK(!c.picking() && !c.active() && !c.a(), "Esc cancels and clears");

    tt::SessionState s;
    Feeder f(s, 1);
    const uint64_t old_id = f.layer({"model.layers.0.mlp", 0, 0});
    f.layer({"model.layers.0.mlp", 0, 1, TTRC_PHASE_DECODE, 0, 0, true, 0, 1.0f, 1.0f, 0.1f, TTRC_ANOM_NAN});
    s.compare().begin();
    s.compare().pick(old_id);
    Feeder g(s, 2); // the producer restarted: new epoch, ids restart at 1
    g.layer({"other.layer", -1, 0});
    CHECK(s.sessions_seen() == 2 && s.epoch() == 2 && s.stream().size() == 1 && s.layers().size() == 1 &&
              s.find_layer("model.layers.0.mlp") == nullptr && !s.compare().a() && !s.compare().picking() &&
              s.anomalies().empty() && s.packets_total() == 1,
          "new epoch: fresh session, stale selection and history dropped");
    s.reset();
    CHECK(!s.has_epoch() && s.sessions_seen() == 0 && s.stream().empty() && s.topology().empty(), "reset() forgets everything");
}

void test_session_meta_and_anomalies() {
    std::printf("\n[SessionState: run metadata and anomaly log]\n");
    tt::SessionLimits lim;
    lim.anomaly_capacity = 3;
    tt::SessionState s(lim);
    Feeder f(s);
    tt::PacketPayload m = f.base(TTRC_PKT_SESSION_META, 0, TTRC_PHASE_UNKNOWN);
    std::snprintf(m.layer_name, sizeof m.layer_name, "Qwen/Qwen2.5-0.5B-Instruct");
    std::snprintf(m.extra_tag, sizeof m.extra_tag, "bf16");
    m.layer_index = 24;
    m.device_kind = TTRC_DEV_CUDA;
    const char man[] = "{\"backend\":\"pytorch\",\"timing_source\":\"cuda_events\"}";
    std::memcpy(m.data, man, sizeof man - 1);
    m.data_count = uint16_t(sizeof man - 1);
    s.ingest(m, 1);
    CHECK(s.has_meta() && s.manifest().model_id == "Qwen/Qwen2.5-0.5B-Instruct" && s.manifest().n_layers == 24 &&
              s.manifest().timing_source == "cuda_events" && s.manifest().device == "cuda:0",
          "SessionMeta merged into the run manifest");
    for (int i = 0; i < 5; ++i) {
        f.layer({"model.layers.1.mlp", 1, uint64_t(i), TTRC_PHASE_DECODE, 10, 10, true, 0, 1.0f, 1.0f, 0.1f,
                 i % 2 == 0 ? TTRC_ANOM_NAN : TTRC_ANOM_ABSMAX_Z});
    }
    f.layer({"model.layers.1.mlp", 1, 9, TTRC_PHASE_DECODE, 10, 10});
    CHECK(s.anomaly_total() == 5 && s.anomalies().size() == 3 && s.anomalies().front().token_index == 2 &&
              s.anomalies().back().mask == TTRC_ANOM_NAN && s.anomalies().back().layer == "model.layers.1.mlp",
          "anomaly log bounded, newest kept, total counted");
    const tt::LayerSummary* l = s.find_layer("model.layers.1.mlp");
    CHECK(l->anomaly_packets == 5 && l->anomaly_mask_any == (TTRC_ANOM_NAN | TTRC_ANOM_ABSMAX_Z), "per-layer anomaly summary");
}

void test_session_fuzz() {
    std::printf("\n[SessionState: hostile packet fuzz]\n");
    tt::SessionLimits lim;
    lim.stream_capacity = 128;
    lim.topology_nodes = 512;
    lim.attention_tiles = 64;
    tt::SessionState s(lim);
    std::mt19937_64 rng(7);
    bool ok = true;
    for (int i = 0; i < 6000; ++i) {
        tt::PacketPayload h;
        auto* w = reinterpret_cast<unsigned char*>(&h);
        for (size_t k = 0; k < sizeof h; ++k) w[k] = static_cast<unsigned char>(rng());
        h.producer_epoch = 1 + rng() % 2 * (i > 3000 ? 1 : 0);
        h.packet_type = uint8_t(rng() % 6);
        if (i % 4 != 0) {
            h.layer_name[rng() % 12] = '\0'; // mostly short names so they repeat
            for (size_t k = 0; k < 12; ++k) {
                if (h.layer_name[k] != '\0') h.layer_name[k] = "ab.c."[rng() % 5];
            }
        }
        if (i % 2 == 0) tt::sanitize_packet(h);
        s.ingest(h, uint64_t(i) * kMs);
        if (s.stream().size() > 128 || s.topology().size() > 512 || s.attention_cache_size() > 64) ok = false;
    }
    double share = 0;
    for (const auto& e : s.flame(tt::FlameScope::Session)) share += e.share;
    CHECK(ok && s.visible_nodes().size() <= s.topology().size() && share <= 1.0 + 1e-9,
          "6000 random packets: bounds hold, no crash (ASan/UBSan)");
}

} // namespace

int main() {
    std::printf("\n=== session-state and export tests ===\n");
    test_names();
    test_json_writer();
    test_json_validator();
    test_jsonl_packets();
    test_manifest();
    test_csv();
    test_private_files();
    test_session_stream();
    test_session_topology();
    test_session_flame();
    test_session_window();
    test_session_attention();
    test_session_tokens_and_clock();
    test_session_compare_and_reset();
    test_session_meta_and_anomalies();
    test_session_fuzz();
    std::printf("\n=== %d passed  %d failed ===\n\n", pass, fail);
    return fail == 0 ? 0 : 1;
}
