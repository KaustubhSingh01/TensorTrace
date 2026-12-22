// Exporters: thread-safe names (L4), RFC 8259 JSON (M7), the JSONL / CSV packet formats and
// run manifest (S3-7), and private, symlink-safe output files (L5).
#include "tensortrace/exporters.hpp"

#include "tensortrace/c_api.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <utility>

#ifndef TENSORTRACE_VERSION_STRING
#error "TENSORTRACE_VERSION_STRING must be defined by the build"
#endif

namespace tt {
namespace {

std::string errno_text(int err) {
    char buf[256];
    return ::strerror_r(err, buf, sizeof buf); // GNU variant: returns the message pointer
}

template <typename T> void append_chars(std::string& out, T v) {
    char buf[64];
    const std::to_chars_result r = std::to_chars(buf, buf + sizeof buf, v);
    out.append(buf, r.ptr);
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out += char(cp);
    } else if (cp < 0x800) {
        out += char(0xC0 | (cp >> 6));
        out += char(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += char(0xE0 | (cp >> 12));
        out += char(0x80 | ((cp >> 6) & 0x3F));
        out += char(0x80 | (cp & 0x3F));
    } else {
        out += char(0xF0 | (cp >> 18));
        out += char(0x80 | ((cp >> 12) & 0x3F));
        out += char(0x80 | ((cp >> 6) & 0x3F));
        out += char(0x80 | (cp & 0x3F));
    }
}

constexpr bool is_digit(char c) noexcept { return c >= '0' && c <= '9'; }

int hex_value(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// Recursive-descent RFC 8259 parser used for validation and top-level member extraction.
class JsonParser {
public:
    explicit JsonParser(std::string_view text) : p_(text.data()), e_(text.data() + text.size()) {}

    bool document() {
        ws();
        if (!value(0)) return false;
        ws();
        return p_ == e_;
    }

    bool object_members(std::vector<JsonMember>& out) {
        std::vector<JsonMember> members;
        ws();
        if (p_ >= e_ || *p_ != '{') return false;
        ++p_;
        ws();
        if (p_ < e_ && *p_ == '}') {
            ++p_;
        } else {
            for (;;) {
                JsonMember m;
                if (p_ >= e_ || *p_ != '"' || !string(&m.key)) return false;
                ws();
                if (p_ >= e_ || *p_ != ':') return false;
                ++p_;
                ws();
                if (p_ < e_ && *p_ == '"') {
                    m.is_string = true;
                    if (!string(&m.value)) return false;
                } else {
                    const char* start = p_;
                    if (!value(1)) return false;
                    m.value.assign(start, p_);
                }
                members.push_back(std::move(m));
                ws();
                if (p_ >= e_) return false;
                if (*p_ == ',') {
                    ++p_;
                    ws();
                    continue;
                }
                if (*p_ != '}') return false;
                ++p_;
                break;
            }
        }
        ws();
        if (p_ != e_) return false;
        out = std::move(members);
        return true;
    }

private:
    static constexpr int kMaxDepth = 64;

    void ws() {
        while (p_ < e_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }

    bool value(int depth) {
        if (p_ >= e_) return false;
        switch (*p_) {
        case '{': return object(depth + 1);
        case '[': return array(depth + 1);
        case '"': return string(nullptr);
        case 't': return literal("true");
        case 'f': return literal("false");
        case 'n': return literal("null");
        default: return number();
        }
    }

    bool object(int depth) {
        if (depth > kMaxDepth) return false;
        ++p_; // '{'
        ws();
        if (p_ < e_ && *p_ == '}') {
            ++p_;
            return true;
        }
        for (;;) {
            if (p_ >= e_ || *p_ != '"' || !string(nullptr)) return false;
            ws();
            if (p_ >= e_ || *p_ != ':') return false;
            ++p_;
            ws();
            if (!value(depth)) return false;
            ws();
            if (p_ >= e_) return false;
            if (*p_ == ',') {
                ++p_;
                ws();
                continue;
            }
            if (*p_ != '}') return false;
            ++p_;
            return true;
        }
    }

    bool array(int depth) {
        if (depth > kMaxDepth) return false;
        ++p_; // '['
        ws();
        if (p_ < e_ && *p_ == ']') {
            ++p_;
            return true;
        }
        for (;;) {
            if (!value(depth)) return false;
            ws();
            if (p_ >= e_) return false;
            if (*p_ == ',') {
                ++p_;
                ws();
                continue;
            }
            if (*p_ != ']') return false;
            ++p_;
            return true;
        }
    }

    bool hex4(uint32_t& v) {
        if (e_ - p_ < 4) return false;
        v = 0;
        for (int i = 0; i < 4; ++i) {
            const int h = hex_value(p_[i]);
            if (h < 0) return false;
            v = (v << 4) | uint32_t(h);
        }
        p_ += 4;
        return true;
    }

    bool string(std::string* out) {
        ++p_; // opening quote
        while (p_ < e_) {
            const unsigned char c = static_cast<unsigned char>(*p_);
            if (c == '"') {
                ++p_;
                return true;
            }
            if (c < 0x20) return false; // raw control characters are not allowed
            if (c == '\\') {
                ++p_;
                if (p_ >= e_) return false;
                const char esc = *p_++;
                char simple = 0;
                switch (esc) {
                case '"': simple = '"'; break;
                case '\\': simple = '\\'; break;
                case '/': simple = '/'; break;
                case 'b': simple = '\b'; break;
                case 'f': simple = '\f'; break;
                case 'n': simple = '\n'; break;
                case 'r': simple = '\r'; break;
                case 't': simple = '\t'; break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) { // must be followed by a low surrogate
                        if (e_ - p_ < 6 || p_[0] != '\\' || p_[1] != 'u') return false;
                        p_ += 2;
                        uint32_t lo = 0;
                        if (!hex4(lo) || lo < 0xDC00 || lo > 0xDFFF) return false;
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        return false; // lone low surrogate
                    }
                    if (out != nullptr) append_utf8(*out, cp);
                    continue;
                }
                default: return false;
                }
                if (out != nullptr) *out += simple;
                continue;
            }
            if (c < 0x80) {
                if (out != nullptr) *out += char(c);
                ++p_;
                continue;
            }
            const size_t n = utf8_sequence_length(std::string_view(p_, size_t(e_ - p_)), 0);
            if (n == 0) return false;
            if (out != nullptr) out->append(p_, n);
            p_ += n;
        }
        return false; // unterminated
    }

    bool number() {
        if (p_ < e_ && *p_ == '-') ++p_;
        if (p_ >= e_) return false;
        if (*p_ == '0') {
            ++p_;
        } else if (*p_ >= '1' && *p_ <= '9') {
            while (p_ < e_ && is_digit(*p_)) ++p_;
        } else {
            return false;
        }
        if (p_ < e_ && *p_ == '.') {
            ++p_;
            if (p_ >= e_ || !is_digit(*p_)) return false;
            while (p_ < e_ && is_digit(*p_)) ++p_;
        }
        if (p_ < e_ && (*p_ == 'e' || *p_ == 'E')) {
            ++p_;
            if (p_ < e_ && (*p_ == '+' || *p_ == '-')) ++p_;
            if (p_ >= e_ || !is_digit(*p_)) return false;
            while (p_ < e_ && is_digit(*p_)) ++p_;
        }
        return true;
    }

    bool literal(std::string_view lit) {
        if (size_t(e_ - p_) < lit.size() || std::string_view(p_, lit.size()) != lit) return false;
        p_ += lit.size();
        return true;
    }

    const char* p_;
    const char* e_;
};

// Valid JSON with the insignificant whitespace removed, so it can be embedded in one JSONL
// line (raw control characters cannot occur inside strings of valid JSON).
std::string json_minify(std::string_view valid) {
    std::string out;
    out.reserve(valid.size());
    bool in_string = false;
    for (size_t i = 0; i < valid.size(); ++i) {
        const char c = valid[i];
        if (in_string) {
            out += c;
            if (c == '\\' && i + 1 < valid.size()) {
                out += valid[++i];
            } else if (c == '"') {
                in_string = false;
            }
        } else if (c == '"') {
            in_string = true;
            out += c;
        } else if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
            out += c;
        }
    }
    return out;
}

bool is_json_object(std::string_view text) {
    size_t i = 0;
    while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n' || text[i] == '\r')) ++i;
    return i < text.size() && text[i] == '{' && json_is_valid(text);
}

std::string_view manifest_bytes(const PacketPayload& p) noexcept {
    const size_t n = std::min<size_t>(p.data_count, kMaxManifestBytes);
    return {reinterpret_cast<const char*>(p.data), n};
}

void append_key(std::string& o, const char* key) {
    o += ',';
    o += '"';
    o += key; // keys are fixed ASCII identifiers
    o += "\":";
}

void append_float_csv(std::string& o, float v) {
    if (std::isnan(v)) {
        o += "nan";
    } else if (std::isinf(v)) {
        o += v > 0 ? "inf" : "-inf";
    } else {
        append_chars(o, v);
    }
}

void append_layer_json(std::string& o, const PacketPayload& p) {
    append_key(o, "layer");
    json_append_string(o, layer_name_of(p));
    append_key(o, "layer_index");
    json_append_int(o, p.layer_index);
    append_key(o, "kind");
    json_append_string(o, layer_kind_str(p.layer_kind));
    append_key(o, "device");
    json_append_string(o, device_label(p.device_kind, p.device_index));
    append_key(o, "dtype");
    json_append_string(o, dtype_str(p.dtype));
    append_key(o, "shape");
    o += '[';
    const uint32_t ndim = std::min<uint32_t>(p.shape_ndim, kMaxShapeDims);
    for (uint32_t i = 0; i < ndim; ++i) {
        if (i > 0) o += ',';
        json_append_int(o, p.shape[i]);
    }
    o += ']';
    append_key(o, "numel");
    json_append_uint(o, p.numel);
    append_key(o, "depth");
    json_append_uint(o, p.depth);
    append_key(o, "inclusive_ns");
    json_append_uint(o, p.inclusive_ns);
    append_key(o, "exclusive_ns");
    if ((p.stats_valid & TTRC_STATS_EXCLUSIVE_VALID) != 0) {
        json_append_uint(o, p.exclusive_ns);
    } else {
        o += "null";
    }
    append_key(o, "gpu_timed");
    o += (p.stats_valid & TTRC_STATS_GPU_TIMED) != 0 ? "true" : "false";

    if ((p.stats_valid & TTRC_STATS_BASIC) != 0) {
        o += ",\"stats\":{\"mean\":";
        json_append_number(o, p.mean);
        o += ",\"std\":";
        json_append_number(o, p.stddev);
        o += ",\"rms\":";
        json_append_number(o, p.rms);
        o += ",\"min\":";
        json_append_number(o, p.min_val);
        o += ",\"max\":";
        json_append_number(o, p.max_val);
        o += ",\"abs_max\":";
        json_append_number(o, p.abs_max);
        o += ",\"sparsity\":";
        json_append_number(o, p.sparsity);
        o += ",\"kurtosis\":";
        if ((p.stats_valid & TTRC_STATS_EXTRAS) != 0) {
            json_append_number(o, p.kurtosis);
        } else {
            o += "null";
        }
        o += ",\"sample_count\":";
        json_append_uint(o, p.sample_count);
        o += ",\"nan_count\":";
        json_append_uint(o, p.nan_count);
        o += ",\"inf_count\":";
        json_append_uint(o, p.inf_count);
        o += '}';
    }
    if ((p.stats_valid & TTRC_STATS_ATTN_METRICS) != 0) {
        o += ",\"attn_metrics\":{\"entropy\":";
        json_append_number(o, p.attn_entropy);
        o += ",\"max\":";
        json_append_number(o, p.attn_max);
        o += ",\"sink_mass\":";
        json_append_number(o, p.attn_sink_mass);
        o += '}';
    }
    const uint32_t rows = std::min<uint32_t>(p.attn_rows, kMaxAttnDim);
    const uint32_t cols = std::min<uint32_t>(p.attn_cols, kMaxAttnDim);
    if ((p.stats_valid & TTRC_STATS_ATTN_TILE) != 0 && rows > 0 && cols > 0 &&
        p.packet_type != TTRC_PKT_ACTIVATION_SKETCH) {
        o += ",\"attn\":{\"rows\":";
        json_append_uint(o, rows);
        o += ",\"cols\":";
        json_append_uint(o, cols);
        o += ",\"q_len\":";
        json_append_uint(o, p.aux_u64 >> 32);
        o += ",\"k_len\":";
        json_append_uint(o, p.aux_u64 & 0xffffffffu);
        o += ",\"head\":";
        json_append_uint(o, p.attn_head_idx);
        o += ",\"heads\":";
        json_append_uint(o, p.attn_total_heads);
        o += ",\"downsampled\":";
        o += (p.flags & TTRC_FLAG_ATTN_DOWNSAMPLED) != 0 ? "true" : "false";
        o += ",\"tile\":[";
        for (uint32_t r = 0; r < rows; ++r) {
            if (r > 0) o += ',';
            o += '[';
            for (uint32_t c = 0; c < cols; ++c) {
                if (c > 0) o += ',';
                json_append_number(o, p.data[ttrc_attn_index(r, c)]);
            }
            o += ']';
        }
        o += "]}";
    }
    if (p.packet_type == TTRC_PKT_ACTIVATION_SKETCH) {
        const uint32_t n = std::min<uint32_t>(p.data_count, uint32_t(kDataElems));
        o += ",\"sketch\":{\"stride\":";
        json_append_uint(o, p.aux_u64);
        o += ",\"count\":";
        json_append_uint(o, n);
        o += ",\"nan_count\":";
        json_append_uint(o, p.nan_count);
        o += ",\"inf_count\":";
        json_append_uint(o, p.inf_count);
        o += ",\"values\":[";
        for (uint32_t i = 0; i < n; ++i) {
            if (i > 0) o += ',';
            json_append_number(o, p.data[i]);
        }
        o += "]}";
    }
}

} // namespace

// =========================================================================================
// Names
// =========================================================================================
std::string_view library_version() noexcept { return TENSORTRACE_VERSION_STRING; }

std::string_view packet_type_str(uint8_t type) noexcept {
    switch (type) {
    case TTRC_PKT_LAYER_STATS: return "layer_stats";
    case TTRC_PKT_ATTN_HEAD: return "attn_head";
    case TTRC_PKT_TOKEN_BOUNDARY: return "token_boundary";
    case TTRC_PKT_SESSION_META: return "session_meta";
    case TTRC_PKT_ACTIVATION_SKETCH: return "activation_sketch";
    default: return "unknown";
    }
}

std::string_view layer_kind_str(uint8_t kind) noexcept {
    switch (kind) {
    case TTRC_KIND_EMBEDDING: return "embedding";
    case TTRC_KIND_ATTENTION: return "attention";
    case TTRC_KIND_MLP: return "mlp";
    case TTRC_KIND_NORM: return "norm";
    case TTRC_KIND_LINEAR: return "linear";
    case TTRC_KIND_ACTIVATION: return "activation";
    case TTRC_KIND_BLOCK: return "block";
    case TTRC_KIND_LM_HEAD: return "lm_head";
    case TTRC_KIND_MODEL: return "model";
    default: return "unknown";
    }
}

std::string_view device_kind_str(uint8_t kind) noexcept {
    switch (kind) {
    case TTRC_DEV_CPU: return "cpu";
    case TTRC_DEV_CUDA: return "cuda";
    case TTRC_DEV_MPS: return "mps";
    case TTRC_DEV_METAL: return "metal";
    case TTRC_DEV_VULKAN: return "vulkan";
    default: return "other";
    }
}

std::string_view phase_str(uint8_t phase) noexcept {
    switch (phase) {
    case TTRC_PHASE_PREFILL: return "prefill";
    case TTRC_PHASE_DECODE: return "decode";
    default: return "unknown";
    }
}

std::string_view dtype_str(uint8_t dtype) noexcept {
    switch (dtype) {
    case TTRC_DTYPE_F32: return "f32";
    case TTRC_DTYPE_F16: return "f16";
    case TTRC_DTYPE_BF16: return "bf16";
    case TTRC_DTYPE_I8: return "i8";
    case TTRC_DTYPE_I32: return "i32";
    case TTRC_DTYPE_F64: return "f64";
    case TTRC_DTYPE_Q4_0: return "q4_0";
    case TTRC_DTYPE_Q4_1: return "q4_1";
    case TTRC_DTYPE_Q8_0: return "q8_0";
    case TTRC_DTYPE_Q4_K: return "q4_k";
    case TTRC_DTYPE_Q5_K: return "q5_k";
    case TTRC_DTYPE_Q6_K: return "q6_k";
    default: return "other";
    }
}

std::string_view anomaly_bit_str(uint32_t bit) noexcept {
    switch (bit) {
    case TTRC_ANOM_NAN: return "nan";
    case TTRC_ANOM_INF: return "inf";
    case TTRC_ANOM_ABSMAX_Z: return "absmax_z";
    case TTRC_ANOM_RMS_DRIFT: return "rms_drift";
    case TTRC_ANOM_SPARSITY_SHIFT: return "sparsity_shift";
    case TTRC_ANOM_ATTN_ENTROPY_COLLAPSE: return "attn_entropy_collapse";
    case TTRC_ANOM_ATTN_SINK: return "attn_sink";
    case TTRC_ANOM_LATENCY_SPIKE: return "latency_spike";
    case TTRC_ANOM_OOM_FALLBACK: return "oom_fallback";
    case TTRC_ANOM_QUANT_ERROR: return "quant_error";
    default: return "unknown";
    }
}

std::string_view flag_bit_str(uint32_t bit) noexcept {
    switch (bit) {
    case TTRC_FLAG_NAME_TRUNCATED: return "name_truncated";
    case TTRC_FLAG_SHAPE_TRUNCATED: return "shape_truncated";
    case TTRC_FLAG_ATTN_DOWNSAMPLED: return "attn_downsampled";
    case TTRC_FLAG_TAG_TRUNCATED: return "tag_truncated";
    default: return "unknown";
    }
}

std::string device_label(uint8_t kind, uint8_t index) {
    std::string s(device_kind_str(kind));
    if (kind != TTRC_DEV_CPU) {
        s += ':';
        append_chars(s, unsigned(index));
    }
    return s;
}

static std::string bit_list(uint32_t mask, char sep, std::string_view (*name)(uint32_t) noexcept) {
    std::string s;
    for (uint32_t k = 0; k < 32; ++k) {
        const uint32_t bit = 1u << k;
        if ((mask & bit) == 0) continue;
        if (!s.empty()) s += sep;
        const std::string_view n = name(bit);
        if (n == "unknown") {
            s += "bit";
            append_chars(s, k);
        } else {
            s += n;
        }
    }
    return s;
}

std::string anomaly_list(uint32_t mask, char sep) { return bit_list(mask, sep, &anomaly_bit_str); }
std::string flag_list(uint32_t flags, char sep) { return bit_list(flags, sep, &flag_bit_str); }

std::string shape_str(const PacketPayload& p) {
    std::string s;
    const uint32_t ndim = std::min<uint32_t>(p.shape_ndim, kMaxShapeDims);
    for (uint32_t i = 0; i < ndim; ++i) {
        if (i > 0) s += 'x';
        append_chars(s, p.shape[i]);
    }
    return s;
}

// =========================================================================================
// JSON
// =========================================================================================
size_t utf8_sequence_length(std::string_view s, size_t i) noexcept {
    if (i >= s.size()) return 0;
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) return 1;
    size_t n = 0;
    unsigned char lo = 0x80, hi = 0xBF; // allowed range of the second byte
    if (c >= 0xC2 && c <= 0xDF) {
        n = 2;
    } else if (c == 0xE0) {
        n = 3;
        lo = 0xA0; // no overlong forms
    } else if ((c >= 0xE1 && c <= 0xEC) || c == 0xEE || c == 0xEF) {
        n = 3;
    } else if (c == 0xED) {
        n = 3;
        hi = 0x9F; // no UTF-16 surrogates
    } else if (c == 0xF0) {
        n = 4;
        lo = 0x90;
    } else if (c >= 0xF1 && c <= 0xF3) {
        n = 4;
    } else if (c == 0xF4) {
        n = 4;
        hi = 0x8F; // nothing above U+10FFFF
    } else {
        return 0;
    }
    if (s.size() - i < n) return 0;
    const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
    if (c1 < lo || c1 > hi) return 0;
    for (size_t k = 2; k < n; ++k) {
        const unsigned char ck = static_cast<unsigned char>(s[i + k]);
        if (ck < 0x80 || ck > 0xBF) return 0;
    }
    return n;
}

void json_append_escaped(std::string& out, std::string_view s) {
    static constexpr char kHex[] = "0123456789abcdef";
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20 || c == 0x7F) {
                    out += "\\u00";
                    out += kHex[c >> 4];
                    out += kHex[c & 0xF];
                } else {
                    out += char(c);
                }
            }
            ++i;
            continue;
        }
        const size_t n = utf8_sequence_length(s, i);
        if (n == 0) {
            out += "\xEF\xBF\xBD"; // U+FFFD for each invalid byte
            ++i;
        } else {
            out.append(s.data() + i, n);
            i += n;
        }
    }
}

void json_append_string(std::string& out, std::string_view s) {
    out += '"';
    json_append_escaped(out, s);
    out += '"';
}

void json_append_number(std::string& out, float v) {
    if (!std::isfinite(v)) {
        out += "null";
        return;
    }
    append_chars(out, v);
}

void json_append_number(std::string& out, double v) {
    if (!std::isfinite(v)) {
        out += "null";
        return;
    }
    append_chars(out, v);
}

void json_append_uint(std::string& out, uint64_t v) { append_chars(out, v); }
void json_append_int(std::string& out, int64_t v) { append_chars(out, v); }

bool json_is_valid(std::string_view text) { return JsonParser(text).document(); }

bool json_object_members(std::string_view text, std::vector<JsonMember>& out) {
    return JsonParser(text).object_members(out);
}

// =========================================================================================
// Run manifest
// =========================================================================================
void manifest_merge_session_meta(RunManifest& m, const PacketPayload& p) {
    if (p.packet_type != TTRC_PKT_SESSION_META) return;
    const auto fill = [](std::string& dst, std::string_view src) {
        if (dst.empty() && !src.empty()) dst.assign(src.data(), src.size());
    };
    const std::string_view raw = manifest_bytes(p);
    std::vector<JsonMember> members;
    const bool parsed = !raw.empty() && json_object_members(raw, members);
    const auto member = [&](std::string_view key) -> std::string_view {
        for (const JsonMember& jm : members) {
            if (jm.is_string && jm.key == key) return jm.value;
        }
        return {};
    };
    // The packet's 95-byte model id may be cut; the manifest can carry the full one.
    if ((p.flags & TTRC_FLAG_NAME_TRUNCATED) != 0 && parsed) fill(m.model_id, member("model_id"));
    fill(m.model_id, layer_name_of(p));
    fill(m.dtype, extra_tag_of(p));
    if (m.n_layers == 0 && p.layer_index > 0) m.n_layers = uint32_t(p.layer_index);
    fill(m.device, device_label(p.device_kind, p.device_index));
    if (!m.has_seed) {
        m.seed = p.aux_u64;
        m.has_seed = true;
    }
    if (m.started_realtime_ns == 0) m.started_realtime_ns = p.t_real_ns;
    fill(m.producer_manifest, raw);
    if (parsed) {
        fill(m.model_id, member("model_id"));
        fill(m.backend, member("backend"));
        fill(m.quant, member("quant"));
        fill(m.timing_source, member("timing_source"));
        fill(m.git_sha, member("git_sha"));
        fill(m.hostname, member("hostname"));
        fill(m.prompt_hash, member("prompt_hash"));
        fill(m.notes, member("notes"));
    }
}

std::string manifest_to_json(const RunManifest& m) {
    std::string o = "{\"tensortrace_version\":";
    json_append_string(o, library_version());
    const auto str = [&](const char* key, const std::string& v) {
        append_key(o, key);
        if (v.empty()) {
            o += "null";
        } else {
            json_append_string(o, v);
        }
    };
    str("model_id", m.model_id);
    str("backend", m.backend);
    str("dtype", m.dtype);
    str("quant", m.quant);
    str("device", m.device);
    append_key(o, "n_layers");
    if (m.n_layers > 0) {
        json_append_uint(o, m.n_layers);
    } else {
        o += "null";
    }
    append_key(o, "seed");
    if (m.has_seed) {
        json_append_uint(o, m.seed);
    } else {
        o += "null";
    }
    str("timing_source", m.timing_source);
    str("git_sha", m.git_sha);
    str("hostname", m.hostname);
    str("prompt_hash", m.prompt_hash);
    str("session", m.session);
    append_key(o, "started_realtime_ns");
    if (m.started_realtime_ns > 0) {
        json_append_uint(o, m.started_realtime_ns);
    } else {
        o += "null";
    }
    str("notes", m.notes);
    append_key(o, "producer_manifest");
    if (m.producer_manifest.empty()) {
        o += "null";
    } else if (is_json_object(m.producer_manifest)) {
        o += json_minify(m.producer_manifest); // validated: safe to embed, made single-line
    } else {
        json_append_string(o, m.producer_manifest); // not a JSON object: kept as text
    }
    o += '}';
    return o;
}

bool manifest_from_json(std::string_view json, RunManifest& out) {
    std::vector<JsonMember> members;
    if (!json_object_members(json, members)) return false;
    RunManifest m;
    // An unsigned decimal integer; JSON null leaves the field unset.
    const auto uint_member = [](const JsonMember& jm, uint64_t limit, uint64_t& v, bool& set) {
        if (!jm.is_string && jm.value == "null") return true;
        if (jm.is_string || jm.value.empty() || jm.value.size() > 20) return false;
        uint64_t x = 0;
        for (const char c : jm.value) {
            if (c < '0' || c > '9') return false;
            const uint64_t d = uint64_t(c - '0');
            if (x > (limit - d) / 10) return false;
            x = x * 10 + d;
        }
        v = x;
        set = true;
        return true;
    };
    for (const JsonMember& jm : members) {
        std::string* text = nullptr;
        if (jm.key == "model_id") text = &m.model_id;
        else if (jm.key == "backend") text = &m.backend;
        else if (jm.key == "dtype") text = &m.dtype;
        else if (jm.key == "quant") text = &m.quant;
        else if (jm.key == "device") text = &m.device;
        else if (jm.key == "timing_source") text = &m.timing_source;
        else if (jm.key == "git_sha") text = &m.git_sha;
        else if (jm.key == "hostname") text = &m.hostname;
        else if (jm.key == "prompt_hash") text = &m.prompt_hash;
        else if (jm.key == "session") text = &m.session;
        else if (jm.key == "notes") text = &m.notes;
        if (text != nullptr) {
            if (jm.is_string) *text = jm.value;
            else if (jm.value != "null") return false;
            continue;
        }
        bool set = false;
        uint64_t v = 0;
        if (jm.key == "n_layers") {
            if (!uint_member(jm, UINT32_MAX, v, set)) return false;
            m.n_layers = uint32_t(v);
        } else if (jm.key == "seed") {
            if (!uint_member(jm, UINT64_MAX, v, set)) return false;
            m.seed = v;
            m.has_seed = set;
        } else if (jm.key == "started_realtime_ns") {
            if (!uint_member(jm, UINT64_MAX, v, set)) return false;
            m.started_realtime_ns = v;
        } else if (jm.key == "producer_manifest") {
            // manifest_to_json embeds an object as JSON and anything else as a string.
            if (jm.is_string) m.producer_manifest = jm.value;
            else if (jm.value.size() >= 2 && jm.value.front() == '{') m.producer_manifest = jm.value;
            else if (jm.value != "null") return false;
        }
    }
    out = std::move(m);
    return true;
}

// =========================================================================================
// JSONL / CSV
// =========================================================================================
std::string jsonl_header_line(const RunManifest& m, uint64_t exported_realtime_ns) {
    std::string o = "{\"type\":\"header\",\"format\":\"tensortrace-jsonl\",\"format_version\":";
    json_append_int(o, kJsonlFormatVersion);
    o += ",\"tensortrace_version\":";
    json_append_string(o, library_version());
    o += ",\"exported_realtime_ns\":";
    json_append_uint(o, exported_realtime_ns);
    o += ",\"manifest\":";
    o += manifest_to_json(m);
    o += '}';
    return o;
}

std::string packet_to_json(const PacketPayload& p) {
    std::string o;
    o.reserve(640);
    o += "{\"type\":";
    json_append_string(o, packet_type_str(p.packet_type));
    append_key(o, "packet_id");
    json_append_uint(o, p.packet_id);
    append_key(o, "t_mono_ns");
    json_append_uint(o, p.t_mono_ns);
    append_key(o, "t_real_ns");
    json_append_uint(o, p.t_real_ns);
    append_key(o, "token");
    json_append_uint(o, p.token_index);
    append_key(o, "phase");
    json_append_string(o, phase_str(p.phase));
    switch (p.packet_type) {
    case TTRC_PKT_TOKEN_BOUNDARY:
        append_key(o, "latency_ns");
        json_append_uint(o, p.inclusive_ns);
        append_key(o, "n_tokens");
        json_append_uint(o, p.sample_count);
        append_key(o, "gpu_timed");
        o += (p.stats_valid & TTRC_STATS_GPU_TIMED) != 0 ? "true" : "false";
        break;
    case TTRC_PKT_SESSION_META: {
        append_key(o, "model");
        json_append_string(o, layer_name_of(p));
        append_key(o, "dtype");
        json_append_string(o, extra_tag_of(p));
        append_key(o, "n_layers");
        json_append_int(o, p.layer_index);
        append_key(o, "device");
        json_append_string(o, device_label(p.device_kind, p.device_index));
        append_key(o, "seed");
        json_append_uint(o, p.aux_u64);
        append_key(o, "manifest");
        const std::string_view raw = manifest_bytes(p);
        if (raw.empty()) {
            o += "null";
        } else if (is_json_object(raw)) {
            o += json_minify(raw);
        } else {
            json_append_string(o, raw);
        }
        break;
    }
    default: append_layer_json(o, p); break;
    }
    const std::string_view tag = extra_tag_of(p);
    if (!tag.empty() && p.packet_type != TTRC_PKT_SESSION_META) {
        append_key(o, "extra_tag");
        json_append_string(o, tag);
    }
    append_key(o, "anomaly_mask");
    json_append_uint(o, p.anomaly_mask);
    append_key(o, "anomalies");
    o += '[';
    bool first = true;
    for (uint32_t k = 0; k < 32; ++k) {
        if ((p.anomaly_mask & (1u << k)) == 0) continue;
        if (!first) o += ',';
        first = false;
        const std::string_view n = anomaly_bit_str(1u << k);
        if (n == "unknown") {
            std::string b = "bit";
            append_chars(b, k);
            json_append_string(o, b);
        } else {
            json_append_string(o, n);
        }
    }
    o += ']';
    append_key(o, "flags");
    o += '[';
    first = true;
    for (uint32_t k = 0; k < 8; ++k) {
        if ((p.flags & (1u << k)) == 0) continue;
        if (!first) o += ',';
        first = false;
        const std::string_view n = flag_bit_str(1u << k);
        if (n == "unknown") {
            std::string b = "bit";
            append_chars(b, k);
            json_append_string(o, b);
        } else {
            json_append_string(o, n);
        }
    }
    o += "]}";
    return o;
}

void csv_append_field(std::string& out, std::string_view s, bool text) {
    std::string clean;
    clean.reserve(s.size() + 1);
    for (size_t i = 0; i < s.size();) { // keep the output valid UTF-8
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            clean += char(c);
            ++i;
            continue;
        }
        const size_t n = utf8_sequence_length(s, i);
        if (n == 0) {
            clean += "\xEF\xBF\xBD";
            ++i;
        } else {
            clean.append(s.data() + i, n);
            i += n;
        }
    }
    if (text && !clean.empty() &&
        (clean[0] == '=' || clean[0] == '+' || clean[0] == '-' || clean[0] == '@' || clean[0] == '\t' ||
         clean[0] == '\r')) {
        clean.insert(clean.begin(), '\'');
    }
    if (clean.find_first_of(",\"\r\n") == std::string::npos) {
        out += clean;
        return;
    }
    out += '"';
    for (const char c : clean) {
        if (c == '"') out += '"';
        out += c;
    }
    out += '"';
}

std::string csv_header_line() {
    return "packet_id,type,t_mono_ns,t_real_ns,token,phase,layer_index,layer,kind,device,dtype,shape,"
           "numel,depth,inclusive_ns,exclusive_ns,gpu_timed,mean,std,rms,min,max,abs_max,sparsity,"
           "kurtosis,sample_count,nan_count,inf_count,attn_entropy,attn_max,attn_sink_mass,attn_rows,"
           "attn_cols,attn_head,attn_heads,anomaly_mask,anomalies,flags,extra_tag\r\n";
}

std::string packet_to_csv(const PacketPayload& p) {
    std::string o;
    o.reserve(320);
    const auto sep = [&] { o += ','; };
    const auto u = [&](uint64_t v) {
        append_chars(o, v);
        sep();
    };
    const auto f = [&](bool valid, float v) {
        if (valid) append_float_csv(o, v);
        sep();
    };
    const auto t = [&](std::string_view s) {
        csv_append_field(o, s);
        sep();
    };
    u(p.packet_id);
    t(packet_type_str(p.packet_type));
    u(p.t_mono_ns);
    u(p.t_real_ns);
    u(p.token_index);
    t(phase_str(p.phase));
    append_chars(o, p.layer_index);
    sep();
    t(layer_name_of(p));
    t(layer_kind_str(p.layer_kind));
    t(device_label(p.device_kind, p.device_index));
    t(dtype_str(p.dtype));
    t(shape_str(p));
    u(p.numel);
    u(p.depth);
    u(p.inclusive_ns);
    if ((p.stats_valid & TTRC_STATS_EXCLUSIVE_VALID) != 0) append_chars(o, p.exclusive_ns);
    sep();
    u((p.stats_valid & TTRC_STATS_GPU_TIMED) != 0 ? 1 : 0);
    const bool basic = (p.stats_valid & TTRC_STATS_BASIC) != 0;
    f(basic, p.mean);
    f(basic, p.stddev);
    f(basic, p.rms);
    f(basic, p.min_val);
    f(basic, p.max_val);
    f(basic, p.abs_max);
    f(basic, p.sparsity);
    f((p.stats_valid & TTRC_STATS_EXTRAS) != 0, p.kurtosis);
    u(p.sample_count);
    u(p.nan_count);
    u(p.inf_count);
    const bool attn = (p.stats_valid & TTRC_STATS_ATTN_METRICS) != 0;
    f(attn, p.attn_entropy);
    f(attn, p.attn_max);
    f(attn, p.attn_sink_mass);
    u(p.attn_rows);
    u(p.attn_cols);
    u(p.attn_head_idx);
    u(p.attn_total_heads);
    u(p.anomaly_mask);
    t(anomaly_list(p.anomaly_mask, '|'));
    t(flag_list(p.flags, '|'));
    csv_append_field(o, extra_tag_of(p));
    o += "\r\n";
    return o;
}

// =========================================================================================
// Private output files
// =========================================================================================
std::string private_export_dir(std::string* error) {
    const uid_t me = ::geteuid();
    const char* xdg = std::getenv("XDG_RUNTIME_DIR");
    if (xdg != nullptr && xdg[0] == '/') {
        struct stat st{};
        if (::stat(xdg, &st) == 0 && S_ISDIR(st.st_mode) && st.st_uid == me && (st.st_mode & 022) == 0) {
            std::string dir(xdg);
            while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
            dir += "/tensortrace";
            if (::mkdir(dir.c_str(), 0700) == 0 || errno == EEXIST) {
                struct stat ds{};
                if (::lstat(dir.c_str(), &ds) == 0 && S_ISDIR(ds.st_mode) && ds.st_uid == me &&
                    ((ds.st_mode & 077) == 0 || ::chmod(dir.c_str(), 0700) == 0)) {
                    return dir;
                }
            }
        }
    }
    const char* tmp = std::getenv("TMPDIR");
    std::string base = (tmp != nullptr && tmp[0] == '/') ? std::string(tmp) : std::string("/tmp");
    while (base.size() > 1 && base.back() == '/') base.pop_back();
    std::string templ = base + "/tensortrace-XXXXXX";
    if (::mkdtemp(templ.data()) == nullptr) {
        const int err = errno;
        if (error != nullptr) *error = "cannot create a private export directory in " + base + ": " + errno_text(err);
        return {};
    }
    return templ;
}

static int open_export_impl(const std::string& path, bool overwrite, std::string* error, int* err_out) {
    const auto fail = [&](const char* what, int err) {
        if (err_out != nullptr) *err_out = err;
        if (error != nullptr) *error = std::string(what) + " '" + path + "': " + errno_text(err);
        return -1;
    };
    if (path.empty()) return fail("cannot create", ENOENT);
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd >= 0) return fd;
    const int err = errno;
    if (err != EEXIST || !overwrite) return fail("cannot create", err);
    // Existing file and overwrite requested: never follow a symlink, never block on a FIFO,
    // and only touch a regular file we own (checked before truncating anything). lstat()
    // gives the clear message; fstat() on the opened descriptor is the authoritative check.
    struct stat ls{};
    if (::lstat(path.c_str(), &ls) == 0) {
        if (S_ISLNK(ls.st_mode)) return fail("refusing to follow a symlink at", ELOOP);
        if (!S_ISREG(ls.st_mode)) {
            if (err_out != nullptr) *err_out = EPERM;
            if (error != nullptr) *error = "refusing to overwrite '" + path + "': not a regular file";
            return -1;
        }
    }
    const int ofd = ::open(path.c_str(), O_WRONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (ofd < 0) {
        const int e = errno;
        return fail(e == ELOOP ? "refusing to follow a symlink at" : "cannot open", e);
    }
    struct stat st{};
    if (::fstat(ofd, &st) != 0) {
        const int e = errno;
        ::close(ofd);
        return fail("cannot stat", e);
    }
    if (!S_ISREG(st.st_mode) || st.st_uid != ::geteuid()) {
        ::close(ofd);
        if (err_out != nullptr) *err_out = EPERM;
        if (error != nullptr) {
            *error = "refusing to overwrite '" + path + "': " +
                     (S_ISREG(st.st_mode) ? "owned by another user" : "not a regular file");
        }
        return -1;
    }
    if (::ftruncate(ofd, 0) != 0) {
        const int e = errno;
        ::close(ofd);
        return fail("cannot truncate", e);
    }
    // Filesystems without Unix modes (e.g. DrvFS without metadata) may refuse this; the
    // file is still ours, so that is not fatal.
    if (::fchmod(ofd, 0600) != 0 && errno != EPERM && errno != ENOTSUP && errno != EROFS) {
        const int e = errno;
        ::close(ofd);
        return fail("cannot chmod", e);
    }
    const int fl = ::fcntl(ofd, F_GETFL);
    if (fl >= 0) ::fcntl(ofd, F_SETFL, fl & ~O_NONBLOCK);
    return ofd;
}

int open_export_file(const std::string& path, bool overwrite, std::string* error) {
    return open_export_impl(path, overwrite, error, nullptr);
}

int create_unique_export_file(const std::string& dir, const std::string& stem, const std::string& ext,
                              std::string* path_out, std::string* error) {
    const time_t now = ::time(nullptr);
    struct tm tmv{};
    char stamp[32] = "00000000-000000";
    if (::localtime_r(&now, &tmv) != nullptr) std::strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", &tmv);
    std::string base = dir;
    while (base.size() > 1 && base.back() == '/') base.pop_back();
    base += '/';
    base += stem;
    base += '-';
    base += stamp;
    base += '-';
    append_chars(base, long(::getpid()));
    for (int k = 1; k <= 1000; ++k) {
        std::string path = base;
        if (k > 1) {
            path += '-';
            append_chars(path, k);
        }
        path += ext;
        int err = 0;
        const int fd = open_export_impl(path, false, error, &err);
        if (fd >= 0) {
            if (path_out != nullptr) *path_out = path;
            if (error != nullptr) error->clear();
            return fd;
        }
        if (err != EEXIST) return -1;
    }
    if (error != nullptr) *error = "no free export file name for " + base + ext;
    return -1;
}

// =========================================================================================
// FileWriter
// =========================================================================================
namespace {
constexpr size_t kFlushBytes = 1u << 16;
}

FileWriter::~FileWriter() { close(); }

FileWriter::FileWriter(FileWriter&& other) noexcept
    : fd_(std::exchange(other.fd_, -1)), buf_(std::move(other.buf_)), error_(std::move(other.error_)),
      written_(std::exchange(other.written_, 0)) {}

FileWriter& FileWriter::operator=(FileWriter&& other) noexcept {
    if (this != &other) {
        close();
        fd_ = std::exchange(other.fd_, -1);
        buf_ = std::move(other.buf_);
        error_ = std::move(other.error_);
        written_ = std::exchange(other.written_, 0);
    }
    return *this;
}

bool FileWriter::write_all(const char* data, size_t n) {
    while (n > 0) {
        const ssize_t w = ::write(fd_, data, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            const int err = errno;
            error_ = "write failed: " + errno_text(err);
            return false;
        }
        data += w;
        n -= size_t(w);
        written_ += uint64_t(w);
    }
    return true;
}

bool FileWriter::write(std::string_view bytes) {
    if (fd_ < 0) {
        if (error_.empty()) error_ = "file is not open";
        return false;
    }
    if (!error_.empty()) return false;
    buf_.append(bytes.data(), bytes.size());
    if (buf_.size() >= kFlushBytes) return flush();
    return true;
}

bool FileWriter::write_line(std::string_view line) {
    if (!write(line)) return false;
    return write("\n");
}

bool FileWriter::flush() {
    if (fd_ < 0 || !error_.empty()) {
        buf_.clear();
        return error_.empty();
    }
    const bool ok = buf_.empty() || write_all(buf_.data(), buf_.size());
    buf_.clear();
    return ok;
}

bool FileWriter::close() {
    if (fd_ < 0) return error_.empty();
    flush();
    if (::close(fd_) != 0 && error_.empty()) {
        const int err = errno;
        error_ = "close failed: " + errno_text(err);
    }
    fd_ = -1;
    return error_.empty();
}

} // namespace tt
