// TensorTrace wire protocol v2: the single source of truth for the shared-memory layout.
//
// Shared-memory segment ("/tt_<pid>_<epoch8hex>", mode 0600):
//
//   [RingHeader: 192 B][Slot 0][Slot 1]...[Slot capacity-1]      Slot = 4480 B
//
// Each Slot is a seqlock: a 64-bit sequence word followed by the PacketPayload stored as
// uint64_t words. Writers and readers access payload words ONLY with relaxed atomic word
// operations (__atomic_store_n / __atomic_load_n); conversion to and from PacketPayload is a
// memcpy between *local* buffers, so racing shared memory is never memcpy'd and no object of
// type PacketPayload ever lives in shared memory (no strict-aliasing UB, TSan-clean).
//
// Sequence numbering for logical packet index w (single writer, capacity is a power of 2):
//   slot = w % capacity, lap = w / capacity, seq = 2*lap + 1 while writing, 2*lap + 2 when done.
// A reader that wants index r therefore expects seq == (r / capacity) * 2 + 2.
#pragma once

#include "tensortrace/c_api.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <type_traits>

namespace tt {

inline constexpr uint32_t kMagic = TTRC_MAGIC;
inline constexpr uint32_t kAbiVersion = TTRC_ABI_VERSION;
inline constexpr uint32_t kDefaultCapacity = TTRC_DEFAULT_CAPACITY;
inline constexpr uint32_t kMinCapacity = TTRC_MIN_CAPACITY;
inline constexpr uint32_t kMaxCapacity = TTRC_MAX_CAPACITY;
inline constexpr size_t kMaxLayerName = TTRC_MAX_LAYER_NAME;
inline constexpr size_t kMaxExtraTag = TTRC_MAX_EXTRA_TAG;
inline constexpr size_t kMaxShapeDims = TTRC_MAX_SHAPE_DIMS;
inline constexpr uint32_t kMaxAttnDim = TTRC_MAX_ATTN_DIM;
inline constexpr size_t kDataElems = TTRC_DATA_ELEMS;
inline constexpr size_t kMaxManifestBytes = TTRC_MAX_MANIFEST_BYTES;
inline constexpr float kSparsityEps = TTRC_SPARSITY_EPS;
static_assert(kDataElems == size_t(kMaxAttnDim) * kMaxAttnDim, "data[] holds one 32x32 tile");
static_assert(kMaxManifestBytes == kDataElems * sizeof(float), "manifest fills data[] exactly");

enum class PacketType : uint8_t {
    LayerStats = TTRC_PKT_LAYER_STATS,
    AttnHead = TTRC_PKT_ATTN_HEAD,
    TokenBoundary = TTRC_PKT_TOKEN_BOUNDARY,
    SessionMeta = TTRC_PKT_SESSION_META,
    ActivationSketch = TTRC_PKT_ACTIVATION_SKETCH,
};

enum class LayerKind : uint8_t {
    Unknown = TTRC_KIND_UNKNOWN,
    Embedding = TTRC_KIND_EMBEDDING,
    Attention = TTRC_KIND_ATTENTION,
    MLP = TTRC_KIND_MLP,
    Norm = TTRC_KIND_NORM,
    Linear = TTRC_KIND_LINEAR,
    Activation = TTRC_KIND_ACTIVATION,
    Block = TTRC_KIND_BLOCK,
    LMHead = TTRC_KIND_LM_HEAD,
    Model = TTRC_KIND_MODEL,
};

enum class DeviceKind : uint8_t {
    CPU = TTRC_DEV_CPU,
    CUDA = TTRC_DEV_CUDA,
    MPS = TTRC_DEV_MPS,
    Metal = TTRC_DEV_METAL,
    Vulkan = TTRC_DEV_VULKAN,
    Other = TTRC_DEV_OTHER,
};

enum class Phase : uint8_t {
    Unknown = TTRC_PHASE_UNKNOWN,
    Prefill = TTRC_PHASE_PREFILL,
    Decode = TTRC_PHASE_DECODE,
};

// ---------------------------------------------------------------------------------------
// PacketPayload: 4456 bytes, every field at an explicit offset, no implicit padding.
//
// Per-type use of the multi-purpose fields:
//   LayerStats        stats + optional representative attention tile in data[] (row stride
//                     32, attn_rows x attn_cols); aux_u64 = (q_len << 32) | k_len of the tile.
//   AttnHead          one extra head's tile (attn_head_idx / attn_total_heads), aux_u64 as
//                     above, attention metrics in attn_entropy / attn_max / attn_sink_mass.
//   TokenBoundary     token_index, phase, inclusive_ns = token latency, sample_count = tokens
//                     processed in the step.
//   SessionMeta       layer_name = model id, extra_tag = dtype/quant, layer_index = n_layers,
//                     sample_count = low 32 bits of the seed, aux_u64 = full seed,
//                     data[] = UTF-8 JSON manifest bytes, data_count = its length in bytes.
//   ActivationSketch  data[0..data_count) = fixed-stride sample, aux_u64 = stride,
//                     numel = source element count.
// ---------------------------------------------------------------------------------------
struct alignas(8) PacketPayload {
    uint64_t packet_id;      // 1-based, per session, strictly increasing
    uint64_t producer_epoch; // random per session; changes when a producer restarts
    uint64_t t_mono_ns;      // CLOCK_MONOTONIC at publish: deltas and ordering
    uint64_t t_real_ns;      // CLOCK_REALTIME at publish: wall-clock display only
    uint64_t inclusive_ns;
    uint64_t exclusive_ns;
    uint64_t token_index;
    uint64_t numel;
    uint64_t aux_u64;
    int64_t shape[kMaxShapeDims];
    float mean;
    float stddev;
    float rms;
    float min_val;
    float max_val;
    float abs_max;
    float sparsity;
    float kurtosis;
    float attn_entropy;
    float attn_max;
    float attn_sink_mass;
    float aux_f32;
    uint32_t sample_count;
    uint32_t nan_count;
    uint32_t inf_count;
    uint32_t anomaly_mask; // TTRC_ANOM_*
    uint32_t stats_valid;  // TTRC_STATS_*
    int32_t layer_index;   // -1 when unknown
    uint32_t depth;
    uint16_t attn_head_idx;
    uint16_t attn_total_heads;
    uint16_t data_count;
    uint8_t packet_type; // PacketType
    uint8_t layer_kind;  // LayerKind
    uint8_t device_kind; // DeviceKind
    uint8_t device_index;
    uint8_t phase; // Phase
    uint8_t dtype; // TTRC_DTYPE_*
    uint8_t shape_ndim;
    uint8_t attn_rows;
    uint8_t attn_cols;
    uint8_t flags; // TTRC_FLAG_*
    uint32_t reserved0;
    char layer_name[kMaxLayerName]; // NUL-terminated by producers; readers must not rely on it
    char extra_tag[kMaxExtraTag];
    float data[kDataElems];
};

static_assert(std::is_trivially_copyable_v<PacketPayload>, "payload is copied as raw words");
static_assert(std::is_standard_layout_v<PacketPayload>, "payload layout must be C-compatible");
static_assert(alignof(PacketPayload) == 8, "payload is alignas(8)");
static_assert(sizeof(PacketPayload) % sizeof(uint64_t) == 0, "payload is whole 64-bit words");
static_assert(sizeof(PacketPayload) == 4456, "wire format v2 payload size");
static_assert(offsetof(PacketPayload, packet_id) == 0);
static_assert(offsetof(PacketPayload, producer_epoch) == 8);
static_assert(offsetof(PacketPayload, t_mono_ns) == 16);
static_assert(offsetof(PacketPayload, t_real_ns) == 24);
static_assert(offsetof(PacketPayload, inclusive_ns) == 32);
static_assert(offsetof(PacketPayload, exclusive_ns) == 40);
static_assert(offsetof(PacketPayload, token_index) == 48);
static_assert(offsetof(PacketPayload, numel) == 56);
static_assert(offsetof(PacketPayload, aux_u64) == 64);
static_assert(offsetof(PacketPayload, shape) == 72);
static_assert(offsetof(PacketPayload, mean) == 136);
static_assert(offsetof(PacketPayload, stddev) == 140);
static_assert(offsetof(PacketPayload, rms) == 144);
static_assert(offsetof(PacketPayload, min_val) == 148);
static_assert(offsetof(PacketPayload, max_val) == 152);
static_assert(offsetof(PacketPayload, abs_max) == 156);
static_assert(offsetof(PacketPayload, sparsity) == 160);
static_assert(offsetof(PacketPayload, kurtosis) == 164);
static_assert(offsetof(PacketPayload, attn_entropy) == 168);
static_assert(offsetof(PacketPayload, attn_max) == 172);
static_assert(offsetof(PacketPayload, attn_sink_mass) == 176);
static_assert(offsetof(PacketPayload, aux_f32) == 180);
static_assert(offsetof(PacketPayload, sample_count) == 184);
static_assert(offsetof(PacketPayload, nan_count) == 188);
static_assert(offsetof(PacketPayload, inf_count) == 192);
static_assert(offsetof(PacketPayload, anomaly_mask) == 196);
static_assert(offsetof(PacketPayload, stats_valid) == 200);
static_assert(offsetof(PacketPayload, layer_index) == 204);
static_assert(offsetof(PacketPayload, depth) == 208);
static_assert(offsetof(PacketPayload, attn_head_idx) == 212);
static_assert(offsetof(PacketPayload, attn_total_heads) == 214);
static_assert(offsetof(PacketPayload, data_count) == 216);
static_assert(offsetof(PacketPayload, packet_type) == 218);
static_assert(offsetof(PacketPayload, layer_kind) == 219);
static_assert(offsetof(PacketPayload, device_kind) == 220);
static_assert(offsetof(PacketPayload, device_index) == 221);
static_assert(offsetof(PacketPayload, phase) == 222);
static_assert(offsetof(PacketPayload, dtype) == 223);
static_assert(offsetof(PacketPayload, shape_ndim) == 224);
static_assert(offsetof(PacketPayload, attn_rows) == 225);
static_assert(offsetof(PacketPayload, attn_cols) == 226);
static_assert(offsetof(PacketPayload, flags) == 227);
static_assert(offsetof(PacketPayload, reserved0) == 228);
static_assert(offsetof(PacketPayload, layer_name) == 232);
static_assert(offsetof(PacketPayload, extra_tag) == 328);
static_assert(offsetof(PacketPayload, data) == 360);

inline constexpr size_t kPayloadWords = sizeof(PacketPayload) / sizeof(uint64_t); // 557

// ---------------------------------------------------------------------------------------
// Shared-memory structures. These contain std::atomic and are therefore NOT asserted to be
// trivially copyable; they are only ever accessed in place.
// ---------------------------------------------------------------------------------------
static_assert(std::atomic<uint64_t>::is_always_lock_free, "seqlock needs lock-free 64-bit atomics");
static_assert(sizeof(std::atomic<uint64_t>) == 8 && alignof(std::atomic<uint64_t>) == 8);
static_assert(std::atomic<uint32_t>::is_always_lock_free, "header_state must be lock-free");
static_assert(sizeof(std::atomic<uint32_t>) == 4 && alignof(std::atomic<uint32_t>) == 4);

struct alignas(64) Slot {
    std::atomic<uint64_t> seq; // 0 = never written; odd = write in progress; even = committed
    uint64_t words[kPayloadWords];
};
static_assert(std::is_standard_layout_v<Slot>);
static_assert(offsetof(Slot, words) == 8);
static_assert(sizeof(Slot) == 4480 && alignof(Slot) == 64, "slot stride is 70 cache lines");

struct alignas(64) RingHeader {
    uint32_t magic;       // TTRC_MAGIC
    uint32_t abi_version; // TTRC_ABI_VERSION
    uint32_t header_size; // sizeof(RingHeader)
    uint32_t payload_size;
    uint32_t slot_stride;
    uint32_t capacity; // power of two in [16, 1 << 20]
    uint64_t producer_epoch;
    uint64_t created_mono_ns;
    uint64_t created_real_ns;
    int32_t producer_pid;
    uint32_t flags;                     // reserved, 0
    std::atomic<uint32_t> header_state; // TTRC_STATE_*; READY is stored last (release)
    uint32_t reserved0;
    char session_name[64]; // the SHM name, NUL-terminated
    alignas(64) std::atomic<uint64_t> write_head; // next logical index; own cache line
    uint8_t reserved1[56];
};
static_assert(std::is_standard_layout_v<RingHeader>);
static_assert(offsetof(RingHeader, producer_epoch) == 24);
static_assert(offsetof(RingHeader, header_state) == 56);
static_assert(offsetof(RingHeader, session_name) == 64);
static_assert(offsetof(RingHeader, write_head) == 128);
static_assert(sizeof(RingHeader) == 192 && alignof(RingHeader) == 64);

inline constexpr uint32_t kHeaderSize = sizeof(RingHeader);
inline constexpr uint32_t kSlotStride = sizeof(Slot);
inline constexpr uint32_t kPayloadSize = sizeof(PacketPayload);

// ---------------------------------------------------------------------------------------
// Validation helpers (used by producers, readers and tests).
// ---------------------------------------------------------------------------------------
constexpr bool is_valid_capacity(uint64_t capacity) noexcept {
    return capacity >= kMinCapacity && capacity <= kMaxCapacity &&
           (capacity & (capacity - 1)) == 0;
}

// Total segment size for `capacity` slots; false on overflow.
inline bool ring_bytes(uint64_t header_size, uint64_t capacity, uint64_t slot_stride,
                       uint64_t& out) noexcept {
    uint64_t slots = 0;
    if (__builtin_mul_overflow(capacity, slot_stride, &slots)) return false;
    return !__builtin_add_overflow(slots, header_size, &out);
}

// POSIX shared-memory name: one leading '/', 2..63 chars, [A-Za-z0-9._-], not "/." or "/..".
constexpr bool is_valid_shm_name(std::string_view name) noexcept {
    if (name.size() < 2 || name.size() > TTRC_MAX_SHM_NAME || name[0] != '/') return false;
    const std::string_view rest = name.substr(1);
    if (rest == "." || rest == "..") return false;
    for (const char ch : rest) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') || ch == '.' || ch == '_' || ch == '-';
        if (!ok) return false;
    }
    return true;
}

enum class HeaderCheck : uint8_t {
    Ok,
    TooSmall,
    BadMagic,
    BadAbi,
    BadHeaderSize,
    BadPayloadSize,
    BadSlotStride,
    BadCapacity,
    SizeOverflow,
    Truncated,
};

constexpr std::string_view header_check_str(HeaderCheck c) noexcept {
    switch (c) {
    case HeaderCheck::Ok: return "ok";
    case HeaderCheck::TooSmall: return "segment smaller than the ring header";
    case HeaderCheck::BadMagic: return "bad magic (not a TensorTrace ring)";
    case HeaderCheck::BadAbi: return "unsupported ABI version";
    case HeaderCheck::BadHeaderSize: return "header size mismatch";
    case HeaderCheck::BadPayloadSize: return "payload size mismatch";
    case HeaderCheck::BadSlotStride: return "slot stride mismatch";
    case HeaderCheck::BadCapacity: return "capacity not a power of two in [16, 1<<20]";
    case HeaderCheck::SizeOverflow: return "ring size overflows";
    case HeaderCheck::Truncated: return "segment truncated (smaller than header + slots)";
    }
    return "unknown";
}

struct HeaderFields {
    uint32_t magic;
    uint32_t abi_version;
    uint32_t header_size;
    uint32_t payload_size;
    uint32_t slot_stride;
    uint32_t capacity;
};

// Validates header constants against this build and the real segment size (from fstat).
// Must pass before any slot is touched.
inline HeaderCheck validate_header_fields(const HeaderFields& h, uint64_t file_size) noexcept {
    if (file_size < kHeaderSize) return HeaderCheck::TooSmall;
    if (h.magic != kMagic) return HeaderCheck::BadMagic;
    if (h.abi_version != kAbiVersion) return HeaderCheck::BadAbi;
    if (h.header_size != kHeaderSize) return HeaderCheck::BadHeaderSize;
    if (h.payload_size != kPayloadSize) return HeaderCheck::BadPayloadSize;
    if (h.slot_stride != kSlotStride) return HeaderCheck::BadSlotStride;
    if (!is_valid_capacity(h.capacity)) return HeaderCheck::BadCapacity;
    uint64_t needed = 0;
    if (!ring_bytes(h.header_size, h.capacity, h.slot_stride, needed)) {
        return HeaderCheck::SizeOverflow;
    }
    if (needed > file_size) return HeaderCheck::Truncated;
    return HeaderCheck::Ok;
}

// ---------------------------------------------------------------------------------------
// Attention tile convention: element (r, c) lives at data[r * 32 + c].
// ---------------------------------------------------------------------------------------
constexpr size_t ttrc_attn_index(uint32_t r, uint32_t c) noexcept {
    return size_t(r) * kMaxAttnDim + c;
}

inline float ttrc_attn_at(const PacketPayload& p, uint32_t r, uint32_t c) noexcept {
    if (r >= p.attn_rows || c >= p.attn_cols || r >= kMaxAttnDim || c >= kMaxAttnDim) return 0.0f;
    return p.data[ttrc_attn_index(r, c)];
}

// Bounded views of the fixed-size strings (never rely on the NUL terminator).
inline std::string_view layer_name_of(const PacketPayload& p) noexcept {
    return {p.layer_name, ::strnlen(p.layer_name, sizeof p.layer_name)};
}
inline std::string_view extra_tag_of(const PacketPayload& p) noexcept {
    return {p.extra_tag, ::strnlen(p.extra_tag, sizeof p.extra_tag)};
}

// ---------------------------------------------------------------------------------------
// Seqlock (Boehm/Rigtorp). Payload words are accessed only with relaxed atomic word ops.
// ---------------------------------------------------------------------------------------
inline void atomic_store_words(uint64_t* dst, const uint64_t* src, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) __atomic_store_n(&dst[i], src[i], __ATOMIC_RELAXED);
}

inline void atomic_load_words(uint64_t* dst, const uint64_t* src, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) dst[i] = __atomic_load_n(&src[i], __ATOMIC_RELAXED);
}

// Single writer (caller holds the intra-process write mutex; flock excludes other processes).
inline void seqlock_write(RingHeader& hdr, Slot* slots, uint32_t capacity,
                          const PacketPayload& payload) noexcept {
    const uint64_t w = hdr.write_head.load(std::memory_order_relaxed);
    Slot& slot = slots[w & (uint64_t(capacity) - 1)];
    const uint64_t odd = (w / capacity) * 2 + 1;
    slot.seq.store(odd, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release); // F1: odd before payload stores
    uint64_t words[kPayloadWords];
    std::memcpy(words, &payload, sizeof(PacketPayload)); // local -> local
    atomic_store_words(slot.words, words, kPayloadWords);
    slot.seq.store(odd + 1, std::memory_order_release); // payload before even
    hdr.write_head.store(w + 1, std::memory_order_release); // publish after commit
}

enum class ReadStatus : uint8_t {
    Ok,      // `out` holds a consistent copy of logical index rhead
    Retry,   // slot being written or torn read: try again (re-check write_head for a lap)
    Lapped,  // slot already holds a newer lap: resync to write_head - capacity
    Corrupt, // slot holds an older lap than write_head promises: resync to write_head
};

inline ReadStatus seqlock_read(const Slot& slot, uint64_t rhead, uint32_t capacity,
                               PacketPayload& out) noexcept {
    const uint64_t expected_even = (rhead / capacity) * 2 + 2;
    const uint64_t seq1 = slot.seq.load(std::memory_order_acquire);
    if (seq1 == 0 || (seq1 & 1u) != 0) return ReadStatus::Retry;
    if (seq1 > expected_even) return ReadStatus::Lapped;
    if (seq1 < expected_even) return ReadStatus::Corrupt;
    uint64_t words[kPayloadWords];
    atomic_load_words(words, slot.words, kPayloadWords);
    std::atomic_thread_fence(std::memory_order_acquire); // pairs with F1
    const uint64_t seq2 = slot.seq.load(std::memory_order_relaxed);
    if (seq2 != seq1) return ReadStatus::Retry;
    std::memcpy(&out, words, sizeof(PacketPayload)); // local -> local
    return ReadStatus::Ok;
}

} // namespace tt
