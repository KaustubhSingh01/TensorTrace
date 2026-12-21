// Session-state and export tests.
//   P1.3: thread-safe names (L4), RFC 8259 JSON / JSONL with NaN/Inf -> null (M7), run
//         manifest header (S3-7), RFC 4180 CSV, private export files (L5).
#include "tensortrace/c_api.h"
#include "tensortrace/exporters.hpp"
#include "tensortrace/protocol.hpp"
#include "tensortrace/reader.hpp"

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
    std::printf("\n=== %d passed  %d failed ===\n\n", pass, fail);
    return fail == 0 ? 0 : 1;
}
