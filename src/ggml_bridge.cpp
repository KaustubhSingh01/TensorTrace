// TensorTrace llama.cpp / ggml producer bridge (libtensortrace_ggml).
// The contract and its caveats are documented in include/tensortrace/ggml_bridge.h.
//
// With TTRC_WITH_GGML (CMake: -DTENSORTRACE_WITH_LLAMA=ON) this file is compiled against the ggml
// headers of the llama.cpp tree in LLAMA_CPP_DIR. Every ggml declaration used below was read from
// llama.cpp v1.2.0 (ggml 1.3.0, commit 7b923e6) before this code was written:
//   ggml-backend.h  ggml_backend_sched_eval_callback, ggml_backend_buffer_is_host,
//                   ggml_backend_buffer_get_type, ggml_backend_buft_get_device,
//                   ggml_backend_dev_name, ggml_backend_tensor_get
//   ggml.h          struct ggml_tensor {type, buffer, ne[4], nb[4], view_src, data, name},
//                   ggml_get_type_traits {blck_size, type_size, to_float}, ggml_fp16_to_fp32,
//                   ggml_bf16_to_fp32, ggml_nelements, ggml_nbytes, ggml_type_name,
//                   ggml_get_name, ggml_op_desc, ggml_version, ggml_commit
// The scheduler contract relied on (ggml/src/ggml-backend.cpp, the callback_eval loop of
// ggml_backend_sched_compute_splits): for each node of a split the scheduler asks the callback
// (ask = true) until one is wanted, computes the nodes up to and including that one, calls
// ggml_backend_synchronize and only then calls back with ask = false; returning false there
// would skip the rest of the split, so this bridge always returns true.
//
// Without TTRC_WITH_GGML the same symbols are a stub: ttrc_ggml_available() == 0 and no tracer
// can be created (TTRC_GGML_E_UNAVAILABLE).

#include "tensortrace/ggml_bridge.h"

#if defined(TTRC_WITH_GGML)

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

// ttrc_ggml_eval_callback must be usable as llama_context_params::cb_eval.
[[maybe_unused]] constexpr ggml_backend_sched_eval_callback kEvalCallback = &ttrc_ggml_eval_callback;

constexpr uint32_t kMaxSamplesLimit = 1u << 24;
constexpr uint32_t kMinStagingBytes = 4096;
constexpr size_t kMaxAllowEntries = 64;
constexpr uint32_t kKnownFlags = TTRC_GGML_FORCE_TENSOR_GET | TTRC_GGML_METRICS_ONLY;
constexpr uint32_t kTileDim = TTRC_MAX_ATTN_DIM;
constexpr const char* kDefaultRootName = "llama_process";
constexpr std::string_view kAttentionBase = "kq_soft_max";
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

constexpr const char* kTimingNote =
    "ggml_cb_eval: host wall clock. A tensor's time is its segment: from the first graph node "
    "computed after the previous observed tensor (or the step start) through this tensor, read "
    "after the backend synchronized; unobserved nodes in between belong to the segment. Each "
    "observed tensor splits the graph (one more synchronization). The step root's exclusive time "
    "is llama.cpp's host work (graph build, allocation, copies) plus the tracer's own sampling.";

uint64_t now_ns() noexcept {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count());
}

// ---- Allowlist ----------------------------------------------------------------------------

struct AllowEntry {
    std::string text;
    bool prefix = false;
};

struct AllowList {
    bool all = false;
    std::vector<AllowEntry> entries;
    std::string spec; // normalized, for the manifest
};

std::string_view trim(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    return s;
}

// "a, b*, *" -> entries; empty entries, '*' anywhere but at the end, names longer than a ggml
// tensor name and more than 64 entries are TTRC_E_INVAL.
int parse_allow(std::string_view spec, AllowList& out) {
    AllowList list;
    size_t count = 0;
    while (true) {
        const size_t comma = spec.find(',');
        const std::string_view item = trim(spec.substr(0, comma));
        if (item.empty() || ++count > kMaxAllowEntries) return TTRC_E_INVAL;
        std::string_view text = item;
        const bool prefix = text.back() == '*';
        if (prefix) text.remove_suffix(1);
        if (text.find('*') != std::string_view::npos || text.size() >= GGML_MAX_NAME) {
            return TTRC_E_INVAL;
        }
        if (prefix && text.empty()) {
            list.all = true;
        } else {
            AllowEntry e;
            e.text.assign(text);
            e.prefix = prefix;
            list.entries.push_back(std::move(e));
        }
        if (!list.spec.empty()) list.spec += ',';
        list.spec.append(item);
        if (comma == std::string_view::npos) break;
        spec.remove_prefix(comma + 1);
    }
    out = std::move(list);
    return TTRC_OK;
}

// llama.cpp names per-layer tensors "<name>-<layer>" (ggml_format_name "%s-%d"):
// "attn_norm-12" -> "attn_norm". Other names are their own base.
std::string_view base_name(std::string_view name) noexcept {
    size_t i = name.size();
    while (i > 0 && name[i - 1] >= '0' && name[i - 1] <= '9') --i;
    if (i > 1 && i < name.size() && name[i - 1] == '-') return name.substr(0, i - 1);
    return name;
}

bool allowed(const AllowList& a, std::string_view name) noexcept {
    if (a.all) return true;
    const std::string_view base = base_name(name);
    for (const AllowEntry& e : a.entries) {
        if (e.prefix ? name.substr(0, e.text.size()) == e.text : (name == e.text || base == e.text)) {
            return true;
        }
    }
    return false;
}

// ---- Types --------------------------------------------------------------------------------

enum class Decode : uint8_t { None, F32, F16, BF16, F64, I8, I16, I32, I64, Block };

struct TypeInfo {
    Decode decode = Decode::None;
    uint64_t blck = 1;  // elements per block
    uint64_t size = 0;  // bytes of one element (blck == 1) or of one block
    ggml_to_float_t to_float = nullptr;
};

TypeInfo type_info(ggml_type type) noexcept {
    TypeInfo ti;
    if (int(type) < 0 || int(type) >= int(GGML_TYPE_COUNT)) return ti;
    const ggml_type_traits* tr = ggml_get_type_traits(type);
    if (tr == nullptr || tr->blck_size <= 0 || tr->type_size == 0) return ti; // removed types
    ti.blck = uint64_t(tr->blck_size);
    ti.size = tr->type_size;
    switch (type) {
    case GGML_TYPE_F32: ti.decode = Decode::F32; break;
    case GGML_TYPE_F16: ti.decode = Decode::F16; break;
    case GGML_TYPE_BF16: ti.decode = Decode::BF16; break;
    case GGML_TYPE_F64: ti.decode = Decode::F64; break;
    case GGML_TYPE_I8: ti.decode = Decode::I8; break;
    case GGML_TYPE_I16: ti.decode = Decode::I16; break;
    case GGML_TYPE_I32: ti.decode = Decode::I32; break;
    case GGML_TYPE_I64: ti.decode = Decode::I64; break;
    default:
        if (tr->to_float != nullptr) {
            ti.decode = Decode::Block; // Q4_0, Q4_K, Q8_0, ...: dequantized block by block
            ti.to_float = tr->to_float;
        }
        break;
    }
    if (ti.decode != Decode::Block && ti.blck != 1) ti.decode = Decode::None;
    return ti;
}

uint32_t dtype_of(ggml_type type) noexcept {
    switch (type) {
    case GGML_TYPE_F32: return TTRC_DTYPE_F32;
    case GGML_TYPE_F16: return TTRC_DTYPE_F16;
    case GGML_TYPE_BF16: return TTRC_DTYPE_BF16;
    case GGML_TYPE_I8: return TTRC_DTYPE_I8;
    case GGML_TYPE_I32: return TTRC_DTYPE_I32;
    case GGML_TYPE_F64: return TTRC_DTYPE_F64;
    case GGML_TYPE_Q4_0: return TTRC_DTYPE_Q4_0;
    case GGML_TYPE_Q4_1: return TTRC_DTYPE_Q4_1;
    case GGML_TYPE_Q8_0: return TTRC_DTYPE_Q8_0;
    case GGML_TYPE_Q4_K: return TTRC_DTYPE_Q4_K;
    case GGML_TYPE_Q5_K: return TTRC_DTYPE_Q5_K;
    case GGML_TYPE_Q6_K: return TTRC_DTYPE_Q6_K;
    default: return TTRC_DTYPE_OTHER;
    }
}

template <typename T>
T load(const uint8_t* p) noexcept {
    T v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

float load_scalar(Decode d, const uint8_t* p) noexcept {
    switch (d) {
    case Decode::F32: return load<float>(p);
    case Decode::F16: return ggml_fp16_to_fp32(load<ggml_fp16_t>(p));
    case Decode::BF16: return ggml_bf16_to_fp32(load<ggml_bf16_t>(p));
    case Decode::F64: return float(load<double>(p));
    case Decode::I8: return float(load<int8_t>(p));
    case Decode::I16: return float(load<int16_t>(p));
    case Decode::I32: return float(load<int32_t>(p));
    case Decode::I64: return float(load<int64_t>(p));
    case Decode::None:
    case Decode::Block: break;
    }
    return kNaN;
}

// ---- Residency ----------------------------------------------------------------------------

struct Residency {
    bool readable = false; // the tensor has data at all
    bool direct = false;   // read through t->data (host memory) rather than tensor_get
    uint32_t device_kind = TTRC_DEV_CPU;
    uint32_t device_index = 0;
};

bool starts_with(const char* s, const char* prefix) noexcept {
    return std::strncmp(s, prefix, std::strlen(prefix)) == 0;
}

uint32_t trailing_index(const char* s) noexcept {
    const size_t n = std::strlen(s);
    size_t i = n;
    while (i > 0 && s[i - 1] >= '0' && s[i - 1] <= '9') --i;
    uint32_t v = 0;
    for (size_t k = i; k < n && v <= 255; ++k) v = v * 10 + uint32_t(s[k] - '0');
    return std::min<uint32_t>(v, 255);
}

Residency residency_of(const ggml_tensor* t, uint32_t flags) noexcept {
    Residency r;
    ggml_backend_buffer_t buf = t->buffer;
    if (buf == nullptr && t->view_src != nullptr) buf = t->view_src->buffer;
    if (t->data == nullptr) return r; // not allocated
    r.readable = true;
    if (buf == nullptr) { // plain ggml_context memory: host, and not readable via tensor_get
        r.direct = true;
        return r;
    }
    if (ggml_backend_buffer_is_host(buf)) {
        r.direct = (flags & TTRC_GGML_FORCE_TENSOR_GET) == 0;
        return r;
    }
    r.device_kind = TTRC_DEV_OTHER;
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf));
    const char* name = dev != nullptr ? ggml_backend_dev_name(dev) : nullptr;
    if (name != nullptr) {
        if (starts_with(name, "CUDA")) {
            r.device_kind = TTRC_DEV_CUDA;
        } else if (starts_with(name, "Metal") || starts_with(name, "MTL")) {
            r.device_kind = TTRC_DEV_METAL;
        } else if (starts_with(name, "Vulkan")) {
            r.device_kind = TTRC_DEV_VULKAN;
        }
        r.device_index = trailing_index(name);
    }
    return r;
}

// Byte offset of logical element i (ne0 fastest) in t: of the element itself when blck == 1,
// of its block otherwise (in_block = the element's index inside the block). Honours nb[], so
// permuted and strided views are read correctly.
uint64_t elem_offset(const ggml_tensor* t, uint64_t blck, uint64_t i, uint64_t& in_block) noexcept {
    const uint64_t ne0 = uint64_t(t->ne[0]);
    const uint64_t ne1 = uint64_t(t->ne[1]);
    const uint64_t ne2 = uint64_t(t->ne[2]);
    const uint64_t i0 = i % ne0;
    uint64_t r = i / ne0;
    const uint64_t i1 = r % ne1;
    r /= ne1;
    const uint64_t i2 = r % ne2;
    const uint64_t i3 = r / ne2;
    in_block = i0 % blck;
    return (i0 / blck) * uint64_t(t->nb[0]) + i1 * uint64_t(t->nb[1]) + i2 * uint64_t(t->nb[2]) +
           i3 * uint64_t(t->nb[3]);
}

std::string json_string(std::string_view s) {
    std::string out = "\"";
    for (const char ch : s) {
        const auto c = static_cast<unsigned char>(ch);
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char b[8];
                std::snprintf(b, sizeof b, "\\u%04x", unsigned(c));
                out += b;
            } else {
                out += ch;
            }
        }
    }
    out += '"';
    return out;
}

} // namespace

struct ttrc_ggml_tracer {
    std::mutex mu;
    AllowList allow;
    std::string root_name;
    uint32_t max_samples = TTRC_GGML_DEFAULT_MAX_SAMPLES;
    uint32_t sketch_values = 0;
    uint32_t max_heads = TTRC_GGML_DEFAULT_MAX_HEADS;
    uint32_t staging_bytes = TTRC_GGML_DEFAULT_STAGING_BYTES;
    uint32_t flags = 0;

    // Current step (ttrc_ggml_step_begin .. _end).
    bool in_step = false;
    uint64_t token = 0;
    uint32_t phase = TTRC_PHASE_UNKNOWN;
    uint32_t n_past = 0;
    uint32_t n_tokens = 0;
    uint64_t step_start = 0;
    uint64_t seg_start = 0; // 0: no node computed since the last observed tensor
    uint64_t seg_sum = 0;
    uint32_t device_kind = TTRC_DEV_CPU;
    uint32_t device_index = 0;

    ttrc_ggml_stats stats{};

    // Scratch, reused across tensors (no allocation once warm).
    std::vector<float> vals;
    std::vector<float> sketch;
    std::vector<float> block;
    std::vector<float> row;
    std::vector<float> tile;
    std::vector<uint8_t> staging;
    std::vector<std::pair<uint64_t, uint32_t>> order;
    uint64_t block_off = UINT64_MAX;  // byte offset of the block dequantized into `block`
    const ggml_tensor* cache_t = nullptr; // `staging` holds bytes [cache_lo, cache_hi) of cache_t
    uint64_t cache_lo = 0;
    uint64_t cache_hi = 0;
};

namespace {

void count_publish(ttrc_ggml_tracer& tr, int rc) noexcept {
    if (rc == TTRC_OK) {
        ++tr.stats.published;
    } else {
        ++tr.stats.errors;
    }
}

// Pointer to `span` bytes at byte offset `off` of t. Direct tensors are read in place; others
// are copied with ggml_backend_tensor_get into the staging buffer, at most
// max(staging_bytes, span) bytes per call, and served from it while the window covers the
// request (callers walk offsets in increasing order). nullptr: out of the tensor's bounds.
const uint8_t* bytes_at(ttrc_ggml_tracer& tr, const ggml_tensor* t, const Residency& res,
                        uint64_t nbytes, uint64_t off, uint64_t span) {
    if (span == 0 || off > nbytes || span > nbytes - off) return nullptr;
    if (res.direct) return static_cast<const uint8_t*>(t->data) + off;
    if (tr.cache_t == t && off >= tr.cache_lo && off + span <= tr.cache_hi) {
        return tr.staging.data() + (off - tr.cache_lo);
    }
    const uint64_t len = std::min<uint64_t>(std::max<uint64_t>(tr.staging_bytes, span), nbytes - off);
    if (tr.staging.size() < len) tr.staging.resize(len);
    ggml_backend_tensor_get(t, tr.staging.data(), size_t(off), size_t(len));
    ++tr.stats.device_reads;
    tr.stats.device_bytes += len;
    tr.cache_t = t;
    tr.cache_lo = off;
    tr.cache_hi = off + len;
    return tr.staging.data();
}

float decode_at(ttrc_ggml_tracer& tr, const TypeInfo& ti, const uint8_t* p, uint64_t off,
                uint64_t in_block) {
    if (ti.decode != Decode::Block) return load_scalar(ti.decode, p);
    if (off != tr.block_off) {
        ti.to_float(p, tr.block.data(), int64_t(ti.blck));
        tr.block_off = off;
    }
    return tr.block[in_block];
}

struct Sampled {
    bool ok = false;
    uint64_t count = 0;
    uint64_t stride = 1;
};

// tr.vals = logical elements 0, stride, 2 * stride, ... of t as float, stride =
// ceil(n / max_samples) (the rule of ttrc_compute_stats_f32 and the PyTorch tracer).
Sampled sample_values(ttrc_ggml_tracer& tr, const ggml_tensor* t, const TypeInfo& ti,
                      const Residency& res, uint64_t n) {
    Sampled s;
    if (!res.readable || ti.decode == Decode::None || n == 0) return s;
    // Contiguous tensors (ggml_is_contiguous) keep element i at byte (i / blck) * size, which
    // spares the general index arithmetic; views fall back to the nb[] walk of elem_offset.
    const bool linear = ggml_is_contiguous(t);
    if (ti.decode == Decode::Block && !linear &&
        (uint64_t(t->nb[0]) != ti.size || uint64_t(t->ne[0]) % ti.blck != 0)) {
        return s; // quantized data whose blocks are not laid out along ne0
    }
    const auto offset_of = [&](uint64_t i, uint64_t& in_block) -> uint64_t {
        if (!linear) return elem_offset(t, ti.blck, i, in_block);
        if (ti.blck == 1) {
            in_block = 0;
            return i * ti.size;
        }
        in_block = i % ti.blck;
        return (i / ti.blck) * ti.size;
    };
    const uint64_t cap = tr.max_samples;
    s.stride = n <= cap ? 1 : (n + cap - 1) / cap;
    s.count = (n + s.stride - 1) / s.stride;
    const uint64_t nbytes = ggml_nbytes(t);
    tr.vals.resize(s.count);
    tr.block.resize(ti.blck);
    tr.block_off = UINT64_MAX;
    uint64_t in_block = 0;
    if (res.direct) {
        for (uint64_t k = 0; k < s.count; ++k) {
            const uint64_t off = offset_of(k * s.stride, in_block);
            const uint8_t* p = bytes_at(tr, t, res, nbytes, off, ti.size);
            if (p == nullptr) return Sampled{};
            tr.vals[k] = decode_at(tr, ti, p, off, in_block);
        }
    } else {
        // Device memory: visit the samples in address order so every window is read once.
        tr.order.resize(s.count);
        for (uint64_t k = 0; k < s.count; ++k) tr.order[k] = {offset_of(k * s.stride, in_block), uint32_t(k)};
        if (!std::is_sorted(tr.order.begin(), tr.order.end())) std::sort(tr.order.begin(), tr.order.end());
        for (const auto& [off, k] : tr.order) {
            offset_of(uint64_t(k) * s.stride, in_block);
            const uint8_t* p = bytes_at(tr, t, res, nbytes, off, ti.size);
            if (p == nullptr) return Sampled{};
            tr.vals[k] = decode_at(tr, ti, p, off, in_block);
        }
    }
    s.ok = true;
    return s;
}

// The tile rows ttrc_publish_attn_tile keeps from a source with `rows` rows
// (hook.cpp copy_attn_tile): evenly spaced, the first and the last included.
uint64_t tile_row(uint64_t i, uint64_t rows) noexcept {
    return rows <= kTileDim ? i : (i * (rows - 1) + (kTileDim - 1) / 2) / (kTileDim - 1);
}

// Attention probabilities "kq_soft_max-N" ([n_kv, n_tokens, n_head, n_stream] in ggml order):
// exact per-head metrics over every query row and key, AttnHead tiles for the first heads, and
// the layer aggregates (mean entropy, max weight, mean sink mass over all heads) on `st`.
void attention(ttrc_ggml_tracer& tr, const ggml_tensor* t, const TypeInfo& ti, const Residency& res,
               const char* name, ttrc_layer_stats& st) {
    if (!res.readable || ti.blck != 1 ||
        (ti.decode != Decode::F32 && ti.decode != Decode::F16 && ti.decode != Decode::BF16)) {
        return;
    }
    const uint64_t kv = uint64_t(t->ne[0]);
    const uint64_t q_len = uint64_t(t->ne[1]);
    const uint64_t ne2 = uint64_t(t->ne[2]);
    const uint64_t heads = ne2 * uint64_t(t->ne[3]);
    if (kv == 0 || q_len == 0 || heads == 0 || heads > 0xFFFF || kv > UINT32_MAX || q_len > UINT32_MAX) {
        return;
    }
    const uint64_t nbytes = ggml_nbytes(t);
    const uint64_t nb0 = t->nb[0], nb1 = t->nb[1], nb2 = t->nb[2], nb3 = t->nb[3];
    const auto row_ptr = [&](uint64_t h, uint64_t r, uint64_t cols) -> const float* {
        const uint64_t off = (h % ne2) * nb2 + (h / ne2) * nb3 + r * nb1;
        const uint8_t* p = bytes_at(tr, t, res, nbytes, off, (cols - 1) * nb0 + ti.size);
        if (p == nullptr) return nullptr;
        tr.row.resize(cols);
        for (uint64_t c = 0; c < cols; ++c) tr.row[c] = load_scalar(ti.decode, p + c * nb0);
        return tr.row.data();
    };

    // Keys: the step's context when this tensor holds all of the step's tokens; otherwise
    // (several ubatches) up to the last non-zero weight of the last query row.
    uint64_t k_len = 0;
    if (tr.n_tokens != 0 && q_len == tr.n_tokens && uint64_t(tr.n_past) + tr.n_tokens <= kv) {
        k_len = uint64_t(tr.n_past) + tr.n_tokens;
    } else {
        const float* last = row_ptr(0, q_len - 1, kv);
        if (last == nullptr) return;
        k_len = kv;
        while (k_len > 1 && last[k_len - 1] == 0.0f) --k_len;
    }

    const uint64_t shown =
        (tr.flags & TTRC_GGML_METRICS_ONLY) != 0 ? 0 : std::min<uint64_t>(tr.max_heads, heads);
    const uint64_t rows_kept = std::min<uint64_t>(q_len, kTileDim);
    double sum_entropy = 0.0, sum_sink = 0.0;
    float layer_peak = -std::numeric_limits<float>::infinity();
    bool layer_nan = false;
    for (uint64_t h = 0; h < heads; ++h) {
        const bool tiled = h < shown;
        if (tiled) tr.tile.assign(rows_kept * k_len, 0.0f);
        double entropy = 0.0, sink = 0.0;
        float peak = -std::numeric_limits<float>::infinity();
        bool nan = false;
        uint64_t next = 0; // next tile row to fill
        for (uint64_t r = 0; r < q_len; ++r) {
            const float* row = row_ptr(h, r, k_len);
            if (row == nullptr) return;
            for (uint64_t c = 0; c < k_len; ++c) {
                const float p = row[c];
                if (std::isnan(p)) {
                    nan = true;
                } else {
                    if (p > 0.0f) {
                        entropy -= double(p) * std::log(double(p));
                    } else if (p < 0.0f) {
                        entropy = -std::numeric_limits<double>::infinity(); // like torch.special.entr
                    }
                    peak = std::max(peak, p);
                }
            }
            sink += double(row[0]);
            if (tiled && next < rows_kept && tile_row(next, q_len) == r) {
                std::copy(row, row + k_len, tr.tile.begin() + std::ptrdiff_t(next * k_len));
                ++next;
            }
        }
        const float head_entropy = nan ? kNaN : float(entropy / double(q_len));
        const float head_peak = nan ? kNaN : peak;
        const float head_sink = float(sink / double(q_len));
        sum_entropy += double(head_entropy);
        sum_sink += double(head_sink);
        if (nan) {
            layer_nan = true;
        } else {
            layer_peak = std::max(layer_peak, head_peak);
        }
        if (tiled) {
            ttrc_attn_tile at{};
            at.struct_size = sizeof at;
            at.abi_version = TTRC_ABI_VERSION;
            at.name = name;
            at.layer_index = TTRC_LAYER_INDEX_AUTO;
            at.phase = tr.phase;
            at.token_index = tr.token;
            at.head_idx = uint32_t(h);
            at.total_heads = uint32_t(heads);
            at.data = tr.tile.data();
            at.rows = uint32_t(rows_kept);
            at.cols = uint32_t(k_len);
            at.row_stride = uint32_t(k_len);
            at.q_len = uint32_t(q_len);
            at.k_len = uint32_t(k_len);
            at.entropy = head_entropy;
            at.max_weight = head_peak;
            at.sink_mass = head_sink;
            count_publish(tr, ttrc_publish_attn_tile(&at));
        }
    }
    st.attn_total_heads = uint32_t(heads);
    st.attn_head_idx = 0;
    st.attn_entropy = float(sum_entropy / double(heads));
    st.attn_max = layer_nan ? kNaN : layer_peak;
    st.attn_sink_mass = float(sum_sink / double(heads));
    st.stats_valid |= TTRC_STATS_ATTN_METRICS;
}

void publish_sketch(ttrc_ggml_tracer& tr, const char* name, const Sampled& s, uint32_t dtype, uint64_t n) {
    const uint64_t k = tr.sketch_values;
    const uint64_t step = std::max<uint64_t>(1, (s.count + k - 1) / k);
    const uint64_t length = (s.count + step - 1) / step;
    tr.sketch.resize(length);
    for (uint64_t j = 0; j < length; ++j) tr.sketch[j] = tr.vals[j * step];
    ttrc_sketch sk{};
    sk.struct_size = sizeof sk;
    sk.abi_version = TTRC_ABI_VERSION;
    sk.name = name;
    sk.layer_index = TTRC_LAYER_INDEX_AUTO;
    sk.phase = tr.phase;
    sk.token_index = tr.token;
    sk.values = tr.sketch.data();
    sk.count = uint32_t(length);
    sk.dtype = dtype;
    sk.stride = s.stride * step;
    sk.numel = n;
    count_publish(tr, ttrc_publish_sketch(&sk));
}

// One observed tensor: AttnHead tiles (attention weights only), then its LayerStats, then its
// ActivationSketch: the order of the PyTorch tracer.
void observe(ttrc_ggml_tracer& tr, const ggml_tensor* t, uint64_t segment_ns) {
    ++tr.stats.observed;
    tr.cache_t = nullptr; // a tensor's bytes are only valid during its own callback
    const char* raw = ggml_get_name(t);
    const char* name = raw != nullptr && raw[0] != '\0' ? raw : ggml_op_desc(t);
    const TypeInfo ti = type_info(t->type);
    const Residency res = residency_of(t, tr.flags);
    tr.device_kind = res.device_kind;
    tr.device_index = res.device_index;
    const int64_t ne = ggml_nelements(t);
    const uint64_t n = ne > 0 ? uint64_t(ne) : 0;

    ttrc_layer_stats st{};
    st.struct_size = sizeof st;
    st.abi_version = TTRC_ABI_VERSION;
    st.name = name;
    st.extra_tag = ggml_type_name(t->type);
    st.layer_index = TTRC_LAYER_INDEX_AUTO;
    st.layer_kind = TTRC_KIND_AUTO;
    st.device_kind = res.device_kind;
    st.device_index = res.device_index;
    st.dtype = dtype_of(t->type);
    st.phase = tr.phase;
    st.token_index = tr.token;
    // Trailing 1s of ne[] are dropped, but two dimensions are kept: llama.cpp activations are
    // [features, tokens, ...] in ggml order, so a one-token step is published as [1, features],
    // with the same rank as the prompt's [n_tokens, features].
    uint32_t ndim = GGML_MAX_DIMS;
    while (ndim > 2 && t->ne[ndim - 1] == 1) --ndim;
    st.shape_ndim = ndim;
    for (uint32_t k = 0; k < ndim; ++k) st.shape[k] = t->ne[ndim - 1 - k];
    st.depth = 1;
    st.inclusive_ns = segment_ns;
    st.exclusive_ns = segment_ns;
    st.stats_valid = TTRC_STATS_EXCLUSIVE_VALID;

    const Sampled s = sample_values(tr, t, ti, res, n);
    if (!s.ok || ttrc_compute_stats_f32(tr.vals.data(), s.count, uint32_t(s.count), &st) != TTRC_OK) {
        ++tr.stats.no_values;
    }
    st.numel = n; // the whole tensor; sample_count says how many values were read
    if (base_name(name) == kAttentionBase) attention(tr, t, ti, res, name, st);
    count_publish(tr, ttrc_publish_layer_stats(&st));
    if (s.ok && tr.sketch_values != 0) publish_sketch(tr, name, s, st.dtype, n);
}

} // namespace

extern "C" {

int ttrc_ggml_available(void) { return 1; }

int ttrc_ggml_tracer_create(const ttrc_ggml_options* opts, ttrc_ggml_tracer** out) {
    if (out == nullptr) return TTRC_E_INVAL;
    *out = nullptr;
    ttrc_ggml_options o{};
    if (opts != nullptr) {
        if (opts->struct_size != sizeof(ttrc_ggml_options) || opts->abi_version != TTRC_ABI_VERSION) {
            return TTRC_E_ABI;
        }
        o = *opts;
    }
    if ((o.flags & ~kKnownFlags) != 0 || o.max_samples > kMaxSamplesLimit ||
        o.sketch_values > TTRC_DATA_ELEMS || o.max_heads > 0xFFFF ||
        (o.staging_bytes != 0 && o.staging_bytes < kMinStagingBytes) ||
        (o.root_name != nullptr && o.root_name[0] == '\0')) {
        return TTRC_E_INVAL;
    }
    try {
        const char* spec = o.allow;
        if (spec == nullptr) {
            spec = std::getenv("TENSORTRACE_GGML_ALLOW");
            if (spec == nullptr || spec[0] == '\0') spec = TTRC_GGML_ALLOW_FAST;
        }
        AllowList allow;
        const int rc = parse_allow(spec, allow);
        if (rc != TTRC_OK) return rc;
        auto tr = std::make_unique<ttrc_ggml_tracer>();
        tr->allow = std::move(allow);
        tr->root_name = o.root_name != nullptr ? o.root_name : kDefaultRootName;
        tr->max_samples = o.max_samples != 0 ? o.max_samples : TTRC_GGML_DEFAULT_MAX_SAMPLES;
        tr->sketch_values = o.sketch_values;
        tr->max_heads = o.max_heads != 0 ? o.max_heads : TTRC_GGML_DEFAULT_MAX_HEADS;
        tr->staging_bytes = o.staging_bytes != 0 ? o.staging_bytes : TTRC_GGML_DEFAULT_STAGING_BYTES;
        tr->flags = o.flags;
        tr->stats.struct_size = sizeof(ttrc_ggml_stats);
        tr->stats.abi_version = TTRC_ABI_VERSION;
        *out = tr.release();
        return TTRC_OK;
    } catch (const std::bad_alloc&) {
        return TTRC_E_NOSPC;
    } catch (...) {
        return TTRC_E_IO;
    }
}

void ttrc_ggml_tracer_destroy(ttrc_ggml_tracer* tracer) { delete tracer; }

bool ttrc_ggml_eval_callback(struct ggml_tensor* t, bool ask, void* user_data) {
    auto* tr = static_cast<ttrc_ggml_tracer*>(user_data);
    if (tr == nullptr || t == nullptr) return !ask;
    std::lock_guard<std::mutex> lock(tr->mu);
    if (!tr->in_step) return !ask; // outside a step: want nothing, never stop the graph
    if (ask) {
        if (tr->seg_start == 0) tr->seg_start = now_ns();
        return allowed(tr->allow, std::string_view(t->name, ::strnlen(t->name, GGML_MAX_NAME)));
    }
    const uint64_t end = now_ns();
    const uint64_t segment = tr->seg_start != 0 && end > tr->seg_start ? end - tr->seg_start : 0;
    tr->seg_sum += segment;
    try {
        observe(*tr, t, segment);
    } catch (...) { // never let an exception cross into ggml's C code
        ++tr->stats.errors;
    }
    tr->seg_start = 0;
    return true;
}

int ttrc_ggml_step_begin(ttrc_ggml_tracer* tracer, uint64_t token_index, uint32_t phase,
                         uint32_t n_past, uint32_t n_tokens) {
    if (tracer == nullptr || phase > TTRC_PHASE_DECODE || token_index == TTRC_TOKEN_CURRENT ||
        n_tokens == 0) {
        return TTRC_E_INVAL;
    }
    std::lock_guard<std::mutex> lock(tracer->mu);
    if (tracer->in_step) return TTRC_E_INVAL;
    const int rc = ttrc_begin_token(token_index, phase);
    if (rc != TTRC_OK) return rc;
    tracer->in_step = true;
    tracer->token = token_index;
    tracer->phase = phase;
    tracer->n_past = n_past;
    tracer->n_tokens = n_tokens;
    tracer->seg_start = 0;
    tracer->seg_sum = 0;
    tracer->device_kind = TTRC_DEV_CPU;
    tracer->device_index = 0;
    tracer->step_start = now_ns();
    return TTRC_OK;
}

int ttrc_ggml_step_end(ttrc_ggml_tracer* tracer) {
    if (tracer == nullptr) return TTRC_E_INVAL;
    std::lock_guard<std::mutex> lock(tracer->mu);
    if (!tracer->in_step) return TTRC_E_INVAL;
    const uint64_t end = now_ns();
    const uint64_t root = end > tracer->step_start ? end - tracer->step_start : 1;
    tracer->in_step = false;
    tracer->seg_start = 0;

    ttrc_layer_stats st{};
    st.struct_size = sizeof st;
    st.abi_version = TTRC_ABI_VERSION;
    st.name = tracer->root_name.c_str();
    st.layer_index = -1;
    st.layer_kind = TTRC_KIND_MODEL;
    st.device_kind = tracer->device_kind;
    st.device_index = tracer->device_index;
    st.dtype = TTRC_DTYPE_OTHER;
    st.phase = tracer->phase;
    st.token_index = tracer->token;
    st.depth = 0;
    st.inclusive_ns = root;
    st.exclusive_ns = root > tracer->seg_sum ? root - tracer->seg_sum : 0;
    st.stats_valid = TTRC_STATS_EXCLUSIVE_VALID;
    const int rc = ttrc_publish_layer_stats(&st);
    count_publish(*tracer, rc);
    const int rc_token = ttrc_end_token(tracer->token, tracer->phase, tracer->n_tokens, root);
    count_publish(*tracer, rc_token);
    ++tracer->stats.steps;
    return rc != TTRC_OK ? rc : rc_token;
}

int ttrc_ggml_publish_session_meta(ttrc_ggml_tracer* tracer, const char* model_id,
                                   const char* dtype_tag, uint32_t n_layers, uint32_t device_kind,
                                   uint64_t seed, const char* extra_members) {
    if (tracer == nullptr || model_id == nullptr) return TTRC_E_INVAL;
    try {
        std::lock_guard<std::mutex> lock(tracer->mu);
        std::string m = "{\"producer\":\"tensortrace.ggml_bridge\",\"backend\":\"llama.cpp\"";
        m += ",\"timing_source\":\"ggml_cb_eval\",\"notes\":";
        m += json_string(kTimingNote);
        m += ",\"ggml_version\":" + json_string(ggml_version());
        m += ",\"ggml_commit\":" + json_string(ggml_commit());
        m += ",\"allow\":" + json_string(tracer->allow.spec);
        m += ",\"max_samples\":" + std::to_string(tracer->max_samples);
        m += ",\"sketch_values\":" + std::to_string(tracer->sketch_values);
        m += ",\"max_heads\":" +
             std::to_string((tracer->flags & TTRC_GGML_METRICS_ONLY) != 0 ? 0u : tracer->max_heads);
        m += ",\"staging_bytes\":" + std::to_string(tracer->staging_bytes);
        if (extra_members != nullptr && extra_members[0] != '\0') {
            m += ',';
            m += extra_members;
        }
        m += '}';
        if (m.size() > TTRC_MAX_MANIFEST_BYTES) return TTRC_E_NOSPC;
        ttrc_session_meta meta{};
        meta.struct_size = sizeof meta;
        meta.abi_version = TTRC_ABI_VERSION;
        meta.model_id = model_id;
        meta.dtype_tag = dtype_tag;
        meta.manifest_json = m.c_str();
        meta.n_layers = n_layers;
        meta.device_kind = device_kind;
        meta.seed = seed;
        const int rc = ttrc_publish_session_meta(&meta);
        count_publish(*tracer, rc);
        return rc;
    } catch (const std::bad_alloc&) {
        return TTRC_E_NOSPC;
    } catch (...) {
        return TTRC_E_IO;
    }
}

int ttrc_ggml_get_stats(ttrc_ggml_tracer* tracer, ttrc_ggml_stats* out) {
    if (tracer == nullptr || out == nullptr) return TTRC_E_INVAL;
    if (out->struct_size != sizeof(ttrc_ggml_stats) || out->abi_version != TTRC_ABI_VERSION) {
        return TTRC_E_ABI;
    }
    std::lock_guard<std::mutex> lock(tracer->mu);
    *out = tracer->stats;
    return TTRC_OK;
}

} // extern "C"

#else // !TTRC_WITH_GGML: the stub of a build without llama.cpp

extern "C" {

int ttrc_ggml_available(void) { return 0; }

int ttrc_ggml_tracer_create(const ttrc_ggml_options*, ttrc_ggml_tracer** out) {
    if (out != nullptr) *out = nullptr;
    return TTRC_GGML_E_UNAVAILABLE;
}

void ttrc_ggml_tracer_destroy(ttrc_ggml_tracer*) {}

bool ttrc_ggml_eval_callback(struct ggml_tensor*, bool ask, void*) { return !ask; }

int ttrc_ggml_step_begin(ttrc_ggml_tracer*, uint64_t, uint32_t, uint32_t, uint32_t) {
    return TTRC_GGML_E_UNAVAILABLE;
}

int ttrc_ggml_step_end(ttrc_ggml_tracer*) { return TTRC_GGML_E_UNAVAILABLE; }

int ttrc_ggml_publish_session_meta(ttrc_ggml_tracer*, const char*, const char*, uint32_t, uint32_t,
                                   uint64_t, const char*) {
    return TTRC_GGML_E_UNAVAILABLE;
}

int ttrc_ggml_get_stats(ttrc_ggml_tracer*, ttrc_ggml_stats*) { return TTRC_GGML_E_UNAVAILABLE; }

} // extern "C"

#endif
