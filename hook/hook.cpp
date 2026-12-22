// libtensortrace_hook.so: the protocol v2 producer behind the stable C ABI (tensortrace/c_api.h).
//
// Concurrency model
//   * One writer process per ring: flock(LOCK_EX | LOCK_NB) on the SHM fd for the ring's life.
//     The ring is mapped through a second, unlocked open of the object (map_unlocked), so the
//     lock ends with the writer's own fd, never with a mapping that outlives it.
//   * One writer at a time inside the process: g_write_mutex around every ring write.
//   * Slot writes follow the exact seqlock protocol in tensortrace/protocol.hpp.
//   * The ring header is fully initialized before header_state = READY is stored (release).
//   * fork(): the pthread_atfork child handler only sets an atomic flag and close()s the fd
//     (async-signal-safe); the child is permanently detached and never touches the ring,
//     the mutex, or the heap state it inherited. The mapping it inherits holds no lock.
#include "tensortrace/c_api.h"
#include "tensortrace/protocol.hpp"

#include <fcntl.h>
#include <pthread.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <string_view>

namespace {

using tt::PacketPayload;

constexpr uint64_t kLazyOpenRetryNs = 1000000000ull; // after a failed lazy open, wait 1 s
constexpr uint32_t kMaxFrames = 128;                 // timing stack depth per thread
constexpr uint32_t kDefaultMaxSamples = 65536;

uint64_t clock_ns(clockid_t id) noexcept {
    timespec ts{};
    clock_gettime(id, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}
uint64_t mono_ns() noexcept { return clock_ns(CLOCK_MONOTONIC); }
uint64_t real_ns() noexcept { return clock_ns(CLOCK_REALTIME); }

template <typename T> bool abi_ok(const T* s) noexcept {
    return s != nullptr && s->struct_size == sizeof(T) && s->abi_version == TTRC_ABI_VERSION;
}

// ---- process state ------------------------------------------------------------------------
struct Session {
    int fd = -1;
    void* base = nullptr;
    size_t map_bytes = 0;
    tt::RingHeader* hdr = nullptr;
    tt::Slot* slots = nullptr;
    uint32_t capacity = 0;
    uint64_t epoch = 0;
    uint64_t next_packet_id = 1;
    char name[TTRC_MAX_SHM_NAME + 1] = {};
};

std::mutex g_write_mutex; // guards g_session, g_lazy_* and every ring write
Session g_session;
int g_lazy_open_error = TTRC_OK;
uint64_t g_lazy_retry_after_ns = 0;

std::atomic<bool> g_detached{false};
std::atomic<int> g_fd_for_child{-1};
std::atomic<uint64_t> g_published{0};
std::atomic<uint64_t> g_publish_errors{0};
std::atomic<uint64_t> g_unmatched{0};
std::atomic<uint64_t> g_sessions_opened{0};
std::atomic<uint64_t> g_cur_token{0};
std::atomic<uint32_t> g_cur_phase{TTRC_PHASE_UNKNOWN};
std::atomic<uint64_t> g_token_begin_ns{0};
pthread_once_t g_atfork_once = PTHREAD_ONCE_INIT;
static_assert(std::atomic<int>::is_always_lock_free && std::atomic<bool>::is_always_lock_free,
              "atfork child handler must be async-signal-safe");

// Async-signal-safe: an atomic store and close(2) only.
void atfork_child() noexcept {
    g_detached.store(true, std::memory_order_relaxed);
    const int fd = g_fd_for_child.exchange(-1, std::memory_order_relaxed);
    if (fd >= 0) close(fd);
}
void register_atfork() noexcept { pthread_atfork(nullptr, nullptr, &atfork_child); }

bool detached() noexcept { return g_detached.load(std::memory_order_acquire); }

// ---- helpers ------------------------------------------------------------------------------
int errno_to_ttrc(int e) noexcept {
    return (e == ENOSPC || e == EFBIG || e == EDQUOT) ? TTRC_E_NOSPC : TTRC_E_IO;
}

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

uint64_t new_epoch() noexcept {
    uint64_t e = 0;
    if (getrandom(&e, sizeof e, GRND_NONBLOCK) != ssize_t(sizeof e)) {
        int local = 0;
        e = splitmix64(real_ns() ^ (mono_ns() << 1) ^ (uint64_t(getpid()) << 32) ^
                       uint64_t(reinterpret_cast<uintptr_t>(&local)));
    }
    return e != 0 ? e : 0x9e3779b97f4a7c15ull;
}

// Copies src into dst[cap] NUL-terminated, cutting on a UTF-8 code-point boundary.
// Returns true when the input was truncated. Reads at most `cap` bytes of src.
bool copy_utf8(char* dst, size_t cap, const char* src) noexcept {
    std::memset(dst, 0, cap);
    if (src == nullptr || cap == 0) return false;
    const size_t max = cap - 1;
    size_t n = ::strnlen(src, cap);
    const bool truncated = n > max;
    if (truncated) {
        n = max;
        while (n > 0 && (static_cast<unsigned char>(src[n]) & 0xC0u) == 0x80u) --n;
    }
    std::memcpy(dst, src, n);
    dst[n] = '\0';
    return truncated;
}

uint8_t sanitize_phase(uint32_t phase) noexcept {
    if (phase == TTRC_PHASE_CURRENT) return uint8_t(g_cur_phase.load(std::memory_order_relaxed));
    return phase <= TTRC_PHASE_DECODE ? uint8_t(phase) : uint8_t(TTRC_PHASE_UNKNOWN);
}

uint64_t resolve_token(uint64_t token) noexcept {
    return token == TTRC_TOKEN_CURRENT ? g_cur_token.load(std::memory_order_relaxed) : token;
}

uint8_t sanitize_kind(uint32_t kind, const char* name) noexcept {
    if (kind == TTRC_KIND_AUTO) return uint8_t(ttrc_classify_layer_name(name));
    return kind < TTRC_KIND_COUNT ? uint8_t(kind) : uint8_t(TTRC_KIND_UNKNOWN);
}

int32_t resolve_index(int32_t index, const char* name) noexcept {
    return index == TTRC_LAYER_INDEX_AUTO ? ttrc_layer_index_from_name(name) : index;
}

uint16_t clamp_u16(uint32_t v) noexcept { return v > 0xFFFFu ? uint16_t(0xFFFFu) : uint16_t(v); }

// Attention head identity: total_heads 0 means unknown; otherwise head_idx names one of the
// heads. Both must fit the 16-bit wire fields. Anything else would reach every reader as a
// packet it has to repair, so the producer rejects it (TTRC_E_INVAL).
bool valid_heads(uint32_t head_idx, uint32_t total_heads) noexcept {
    return head_idx <= 0xFFFFu && total_heads <= 0xFFFFu && (total_heads == 0 || head_idx < total_heads);
}
uint8_t clamp_u8(uint32_t v) noexcept { return v > 0xFFu ? uint8_t(0xFFu) : uint8_t(v); }

void stamp(PacketPayload& p, tt::PacketType type) noexcept {
    p.packet_type = uint8_t(type);
    p.t_mono_ns = mono_ns();
    p.t_real_ns = real_ns();
}

uint32_t derived_anomalies(const PacketPayload& p) noexcept {
    uint32_t m = 0;
    if (p.nan_count != 0) m |= TTRC_ANOM_NAN;
    if (p.inf_count != 0) m |= TTRC_ANOM_INF;
    return m;
}

// Copies a row-major tile (rows x cols, row_stride floats per row) into data[] with the fixed
// row stride 32. Larger sources are downsampled: rows are sampled evenly (first and last kept),
// column 0 (the attention sink) is kept exactly, the remaining columns are max-pooled into 31
// contiguous bins (NaN propagates). Unused entries stay zero.
int copy_attn_tile(PacketPayload& p, const float* src, uint32_t rows, uint32_t cols,
                   uint32_t row_stride) noexcept {
    if (src == nullptr || rows == 0 || cols == 0) return TTRC_OK; // no tile
    if (row_stride < cols) return TTRC_E_INVAL;
    constexpr uint32_t D = tt::kMaxAttnDim;
    const uint32_t out_rows = std::min(rows, D);
    const uint32_t out_cols = std::min(cols, D);
    for (uint32_t i = 0; i < out_rows; ++i) {
        const uint32_t sr =
            rows <= D ? i : uint32_t((uint64_t(i) * (rows - 1) + (D - 1) / 2) / (D - 1));
        const float* row = src + size_t(sr) * row_stride;
        if (cols <= D) {
            for (uint32_t c = 0; c < cols; ++c) p.data[tt::ttrc_attn_index(i, c)] = row[c];
            continue;
        }
        p.data[tt::ttrc_attn_index(i, 0)] = row[0];
        for (uint32_t b = 0; b + 1 < D; ++b) {
            const uint64_t lo = 1 + uint64_t(b) * (cols - 1) / (D - 1);
            const uint64_t hi = 1 + uint64_t(b + 1) * (cols - 1) / (D - 1);
            float v = row[lo];
            for (uint64_t c = lo + 1; c < hi && !std::isnan(v); ++c) {
                const float x = row[c];
                if (std::isnan(x) || x > v) v = x;
            }
            p.data[tt::ttrc_attn_index(i, b + 1)] = v;
        }
    }
    p.attn_rows = uint8_t(out_rows);
    p.attn_cols = uint8_t(out_cols);
    if (rows > D || cols > D) p.flags |= TTRC_FLAG_ATTN_DOWNSAMPLED;
    p.stats_valid |= TTRC_STATS_ATTN_TILE;
    p.aux_u64 = (uint64_t(rows) << 32) | cols;
    return TTRC_OK;
}

int fill_layer_stats(PacketPayload& p, const ttrc_layer_stats& s) noexcept {
    if (!valid_heads(s.attn_head_idx, s.attn_total_heads)) return TTRC_E_INVAL;
    stamp(p, tt::PacketType::LayerStats);
    if (copy_utf8(p.layer_name, sizeof p.layer_name, s.name)) p.flags |= TTRC_FLAG_NAME_TRUNCATED;
    if (copy_utf8(p.extra_tag, sizeof p.extra_tag, s.extra_tag)) p.flags |= TTRC_FLAG_TAG_TRUNCATED;
    p.layer_index = resolve_index(s.layer_index, s.name);
    p.layer_kind = sanitize_kind(s.layer_kind, s.name);
    p.device_kind = s.device_kind <= TTRC_DEV_OTHER ? uint8_t(s.device_kind) : uint8_t(TTRC_DEV_OTHER);
    p.device_index = clamp_u8(s.device_index);
    p.dtype = clamp_u8(s.dtype);
    p.phase = sanitize_phase(s.phase);
    p.token_index = resolve_token(s.token_index);
    const uint32_t ndim = std::min<uint32_t>(s.shape_ndim, tt::kMaxShapeDims);
    if (s.shape_ndim > tt::kMaxShapeDims) p.flags |= TTRC_FLAG_SHAPE_TRUNCATED;
    p.shape_ndim = uint8_t(ndim);
    for (uint32_t i = 0; i < ndim; ++i) p.shape[i] = s.shape[i];
    p.numel = s.numel;
    p.inclusive_ns = s.inclusive_ns;
    p.exclusive_ns = s.exclusive_ns;
    p.depth = s.depth;
    p.mean = s.mean;
    p.stddev = s.stddev;
    p.rms = s.rms;
    p.min_val = s.min_val;
    p.max_val = s.max_val;
    p.abs_max = s.abs_max;
    p.sparsity = s.sparsity;
    p.kurtosis = s.kurtosis;
    p.sample_count = s.sample_count;
    p.nan_count = s.nan_count;
    p.inf_count = s.inf_count;
    p.attn_head_idx = clamp_u16(s.attn_head_idx);
    p.attn_total_heads = clamp_u16(s.attn_total_heads);
    p.attn_entropy = s.attn_entropy;
    p.attn_max = s.attn_max;
    p.attn_sink_mass = s.attn_sink_mass;
    // ATTN_TILE is set only when a tile is actually copied below.
    p.stats_valid = s.stats_valid & TTRC_STATS_ALL_MASK & ~TTRC_STATS_ATTN_TILE;
    const int rc = copy_attn_tile(p, s.attn, s.attn_rows, s.attn_cols, s.attn_row_stride);
    if (rc != TTRC_OK) return rc;
    p.anomaly_mask = (s.anomaly_mask & TTRC_ANOM_ALL_MASK) | derived_anomalies(p);
    return TTRC_OK;
}

// ---- ring lifecycle (caller holds g_write_mutex) ------------------------------------------
int resolve_capacity(uint32_t requested, uint32_t& out) noexcept {
    uint64_t cap = requested;
    if (cap == 0) {
        const char* env = std::getenv("TENSORTRACE_CAPACITY");
        if (env != nullptr && *env != '\0') {
            char* end = nullptr;
            errno = 0;
            const unsigned long long v = std::strtoull(env, &end, 10);
            if (errno != 0 || end == env || *end != '\0') return TTRC_E_INVAL;
            cap = v;
        } else {
            cap = tt::kDefaultCapacity;
        }
    }
    if (!tt::is_valid_capacity(cap)) return TTRC_E_INVAL;
    out = uint32_t(cap);
    return TTRC_OK;
}

int resolve_name(const char* requested, uint64_t epoch, char (&out)[TTRC_MAX_SHM_NAME + 1]) noexcept {
    const char* src = requested != nullptr ? requested : std::getenv("TENSORTRACE_SHM_NAME");
    if (src != nullptr && *src != '\0') {
        const std::string_view sv(src, ::strnlen(src, TTRC_MAX_SHM_NAME + 1));
        if (!tt::is_valid_shm_name(sv)) return TTRC_E_INVAL;
        std::memcpy(out, sv.data(), sv.size());
        out[sv.size()] = '\0';
        return TTRC_OK;
    }
    std::snprintf(out, sizeof out, "/tt_%d_%08x", int(getpid()), unsigned(epoch & 0xffffffffu));
    return TTRC_OK;
}

// True when fd is a TensorTrace ring (so a stale one may be replaced, a foreign object not).
bool looks_like_ring(int fd) noexcept {
    struct stat st{};
    if (fstat(fd, &st) != 0 || uint64_t(st.st_size) < tt::kHeaderSize) return false;
    void* m = mmap(nullptr, tt::kHeaderSize, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) return false;
    uint32_t magic = 0;
    std::memcpy(&magic, m, sizeof magic); // header is not written by anyone (writer is dead)
    munmap(m, tt::kHeaderSize);
    return magic == tt::kMagic;
}

int allocate(int fd, uint64_t bytes) noexcept {
    const int rc = posix_fallocate(fd, 0, off_t(bytes));
    if (rc == 0) return TTRC_OK;
    if (rc != EOPNOTSUPP && rc != EINVAL && rc != ENOSYS) return errno_to_ttrc(rc);
    // Checked fallback for filesystems without fallocate: size the file, then write every
    // page so that a full /dev/shm fails here with ENOSPC instead of SIGBUS on first touch.
    if (ftruncate(fd, off_t(bytes)) != 0) return errno_to_ttrc(errno);
    char zeros[4096] = {};
    for (uint64_t off = 0; off < bytes; off += sizeof zeros) {
        const size_t n = size_t(std::min<uint64_t>(sizeof zeros, bytes - off));
        const ssize_t w = pwrite(fd, zeros, n, off_t(off));
        if (w != ssize_t(n)) return errno_to_ttrc(w < 0 ? errno : ENOSPC);
    }
    return TTRC_OK;
}

// Maps the ring through a second open of the object, never through the locked fd. A flock
// lasts as long as its open file description, and a mapping holds its description too: had
// the locked fd been mapped, the lock (with it "writer alive" and the ring's name) would
// outlive this process while a child forked from it still ran, or while anything held its
// memory as it exited (a process monitor reading /proc/<pid>/stat, say).
void* map_unlocked(const char* name, int lock_fd, uint64_t bytes) noexcept {
    const int fd = shm_open(name, O_RDWR | O_CLOEXEC, 0);
    if (fd < 0) return MAP_FAILED;
    struct stat lock_st{}, map_st{};
    void* base = MAP_FAILED;
    if (fstat(lock_fd, &lock_st) == 0 && fstat(fd, &map_st) == 0 &&
        lock_st.st_dev == map_st.st_dev && lock_st.st_ino == map_st.st_ino) { // same object
        base = mmap(nullptr, size_t(bytes), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    }
    close(fd); // the mapping keeps its own, unlocked description
    return base;
}

int open_locked(const ttrc_session_config* cfg) noexcept {
    if (g_session.hdr != nullptr) return TTRC_OK;
    pthread_once(&g_atfork_once, register_atfork);

    uint32_t capacity = 0;
    int rc = resolve_capacity(cfg != nullptr ? cfg->capacity : 0, capacity);
    if (rc != TTRC_OK) return rc;
    const uint64_t epoch = new_epoch();
    char name[TTRC_MAX_SHM_NAME + 1] = {};
    rc = resolve_name(cfg != nullptr ? cfg->shm_name : nullptr, epoch, name);
    if (rc != TTRC_OK) return rc;
    uint64_t bytes = 0;
    if (!tt::ring_bytes(tt::kHeaderSize, capacity, tt::kSlotStride, bytes)) return TTRC_E_INVAL;

    int fd = -1;
    for (int attempt = 0; attempt < 2 && fd < 0; ++attempt) {
        fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, S_IRUSR | S_IWUSR);
        if (fd >= 0) break;
        if (errno != EEXIST) return TTRC_E_IO;
        // The name exists: either a live writer holds its flock, or a crashed producer left
        // a stale ring behind. Only a stale *TensorTrace* ring is replaced.
        const int old = shm_open(name, O_RDWR | O_CLOEXEC, 0);
        if (old < 0) {
            if (errno == ENOENT) continue; // vanished meanwhile: retry the exclusive create
            return TTRC_E_BUSY;
        }
        // Readers probe liveness with a LOCK_SH held for microseconds: retry briefly before
        // concluding that a live writer owns the name.
        bool locked = false;
        for (int i = 0; i < 5 && !locked; ++i) {
            if (flock(old, LOCK_EX | LOCK_NB) == 0) {
                locked = true;
            } else if (errno == EWOULDBLOCK) {
                const timespec pause{0, 1000000}; // 1 ms
                nanosleep(&pause, nullptr);
            } else {
                break;
            }
        }
        if (!locked || !looks_like_ring(old)) {
            close(old);
            return TTRC_E_BUSY;
        }
        shm_unlink(name); // we hold its lock, so no live writer uses it
        close(old);
    }
    if (fd < 0) return TTRC_E_BUSY;

    auto fail = [&](int code) noexcept {
        shm_unlink(name);
        close(fd);
        return code;
    };
    if (fchmod(fd, S_IRUSR | S_IWUSR) != 0) return fail(TTRC_E_IO);
    if (flock(fd, LOCK_EX | LOCK_NB) != 0) return fail(TTRC_E_BUSY);
    rc = allocate(fd, bytes);
    if (rc != TTRC_OK) return fail(rc);
    void* base = map_unlocked(name, fd, bytes);
    if (base == MAP_FAILED) return fail(TTRC_E_IO);

    auto* hdr = new (base) tt::RingHeader{};
    auto* slots = reinterpret_cast<tt::Slot*>(static_cast<char*>(base) + tt::kHeaderSize);
    for (uint32_t i = 0; i < capacity; ++i) {
        tt::Slot* s = new (&slots[i]) tt::Slot;
        s->seq.store(0, std::memory_order_relaxed);
    }
    hdr->magic = tt::kMagic;
    hdr->abi_version = tt::kAbiVersion;
    hdr->header_size = tt::kHeaderSize;
    hdr->payload_size = tt::kPayloadSize;
    hdr->slot_stride = tt::kSlotStride;
    hdr->capacity = capacity;
    hdr->producer_epoch = epoch;
    hdr->created_mono_ns = mono_ns();
    hdr->created_real_ns = real_ns();
    hdr->producer_pid = int32_t(getpid());
    hdr->flags = 0;
    std::memcpy(hdr->session_name, name, sizeof name);
    hdr->write_head.store(0, std::memory_order_relaxed);
    hdr->header_state.store(TTRC_STATE_READY, std::memory_order_release); // last

    g_session.fd = fd;
    g_session.base = base;
    g_session.map_bytes = size_t(bytes);
    g_session.hdr = hdr;
    g_session.slots = slots;
    g_session.capacity = capacity;
    g_session.epoch = epoch;
    g_session.next_packet_id = 1;
    std::memcpy(g_session.name, name, sizeof name);
    g_fd_for_child.store(fd, std::memory_order_relaxed);
    g_sessions_opened.fetch_add(1, std::memory_order_relaxed);
    g_lazy_open_error = TTRC_OK;
    g_lazy_retry_after_ns = 0;
    return TTRC_OK;
}

int close_locked() noexcept {
    if (g_session.hdr == nullptr) return TTRC_E_NOSESSION;
    g_session.hdr->header_state.store(TTRC_STATE_CLOSING, std::memory_order_release);
    munmap(g_session.base, g_session.map_bytes);
    shm_unlink(g_session.name); // still holding the flock: nobody else can own the name yet
    g_fd_for_child.store(-1, std::memory_order_relaxed);
    close(g_session.fd); // releases the flock
    g_session = Session{};
    return TTRC_OK;
}

int publish(PacketPayload& p) noexcept {
    if (detached()) return TTRC_E_DETACHED;
    std::lock_guard<std::mutex> lock(g_write_mutex);
    if (detached()) return TTRC_E_DETACHED;
    if (g_session.hdr == nullptr) {
        const uint64_t now = mono_ns();
        if (g_lazy_open_error != TTRC_OK && now < g_lazy_retry_after_ns) {
            g_publish_errors.fetch_add(1, std::memory_order_relaxed);
            return g_lazy_open_error;
        }
        const int rc = open_locked(nullptr);
        if (rc != TTRC_OK) {
            g_lazy_open_error = rc;
            g_lazy_retry_after_ns = now + kLazyOpenRetryNs;
            g_publish_errors.fetch_add(1, std::memory_order_relaxed);
            return rc;
        }
    }
    p.packet_id = g_session.next_packet_id++;
    p.producer_epoch = g_session.epoch;
    tt::seqlock_write(*g_session.hdr, g_session.slots, g_session.capacity, p);
    g_published.fetch_add(1, std::memory_order_relaxed);
    return TTRC_OK;
}

// ---- thread-local timing stack -----------------------------------------------------------
struct Frame {
    uint64_t start_ns;
    uint64_t child_ns; // inclusive time of direct children
    char name[TTRC_MAX_LAYER_NAME];
};
thread_local Frame t_frames[kMaxFrames];
thread_local uint32_t t_depth = 0;

// ---- classification helpers --------------------------------------------------------------
bool all_digits(std::string_view s) noexcept {
    if (s.empty()) return false;
    for (const char c : s) {
        if (c < '0' || c > '9') return false;
    }
    return true;
}
bool contains(std::string_view s, std::string_view t) noexcept {
    return s.find(t) != std::string_view::npos;
}
bool starts_with(std::string_view s, std::string_view t) noexcept {
    return s.substr(0, t.size()) == t;
}
bool one_of(std::string_view s, std::initializer_list<std::string_view> list) noexcept {
    return std::find(list.begin(), list.end(), s) != list.end();
}
int32_t parse_index(std::string_view digits) noexcept {
    int32_t v = 0;
    for (const char c : digits) v = v * 10 + (c - '0');
    return v;
}

// ---- struct introspection tables for FFI bindings ----------------------------------------
struct FieldInfo {
    const char* name;
    size_t offset;
};
struct StructInfo {
    const char* name;
    size_t size;
    const FieldInfo* fields;
    size_t n_fields;
};
#define TTRC_FIELD(S, F) FieldInfo{#F, offsetof(S, F)}

const FieldInfo kSessionConfigFields[] = {
    TTRC_FIELD(ttrc_session_config, struct_size), TTRC_FIELD(ttrc_session_config, abi_version),
    TTRC_FIELD(ttrc_session_config, capacity),    TTRC_FIELD(ttrc_session_config, flags),
    TTRC_FIELD(ttrc_session_config, shm_name),
};
const FieldInfo kLayerStatsFields[] = {
    TTRC_FIELD(ttrc_layer_stats, struct_size),      TTRC_FIELD(ttrc_layer_stats, abi_version),
    TTRC_FIELD(ttrc_layer_stats, name),             TTRC_FIELD(ttrc_layer_stats, extra_tag),
    TTRC_FIELD(ttrc_layer_stats, layer_index),      TTRC_FIELD(ttrc_layer_stats, layer_kind),
    TTRC_FIELD(ttrc_layer_stats, device_kind),      TTRC_FIELD(ttrc_layer_stats, device_index),
    TTRC_FIELD(ttrc_layer_stats, dtype),            TTRC_FIELD(ttrc_layer_stats, phase),
    TTRC_FIELD(ttrc_layer_stats, shape_ndim),       TTRC_FIELD(ttrc_layer_stats, depth),
    TTRC_FIELD(ttrc_layer_stats, shape),            TTRC_FIELD(ttrc_layer_stats, numel),
    TTRC_FIELD(ttrc_layer_stats, token_index),      TTRC_FIELD(ttrc_layer_stats, inclusive_ns),
    TTRC_FIELD(ttrc_layer_stats, exclusive_ns),     TTRC_FIELD(ttrc_layer_stats, stats_valid),
    TTRC_FIELD(ttrc_layer_stats, anomaly_mask),     TTRC_FIELD(ttrc_layer_stats, sample_count),
    TTRC_FIELD(ttrc_layer_stats, nan_count),        TTRC_FIELD(ttrc_layer_stats, inf_count),
    TTRC_FIELD(ttrc_layer_stats, mean),             TTRC_FIELD(ttrc_layer_stats, stddev),
    TTRC_FIELD(ttrc_layer_stats, rms),              TTRC_FIELD(ttrc_layer_stats, min_val),
    TTRC_FIELD(ttrc_layer_stats, max_val),          TTRC_FIELD(ttrc_layer_stats, abs_max),
    TTRC_FIELD(ttrc_layer_stats, sparsity),         TTRC_FIELD(ttrc_layer_stats, kurtosis),
    TTRC_FIELD(ttrc_layer_stats, attn),             TTRC_FIELD(ttrc_layer_stats, attn_rows),
    TTRC_FIELD(ttrc_layer_stats, attn_cols),        TTRC_FIELD(ttrc_layer_stats, attn_row_stride),
    TTRC_FIELD(ttrc_layer_stats, attn_head_idx),    TTRC_FIELD(ttrc_layer_stats, attn_total_heads),
    TTRC_FIELD(ttrc_layer_stats, attn_entropy),     TTRC_FIELD(ttrc_layer_stats, attn_max),
    TTRC_FIELD(ttrc_layer_stats, attn_sink_mass),
};
const FieldInfo kAttnTileFields[] = {
    TTRC_FIELD(ttrc_attn_tile, struct_size), TTRC_FIELD(ttrc_attn_tile, abi_version),
    TTRC_FIELD(ttrc_attn_tile, name),        TTRC_FIELD(ttrc_attn_tile, layer_index),
    TTRC_FIELD(ttrc_attn_tile, phase),       TTRC_FIELD(ttrc_attn_tile, token_index),
    TTRC_FIELD(ttrc_attn_tile, head_idx),    TTRC_FIELD(ttrc_attn_tile, total_heads),
    TTRC_FIELD(ttrc_attn_tile, data),        TTRC_FIELD(ttrc_attn_tile, rows),
    TTRC_FIELD(ttrc_attn_tile, cols),        TTRC_FIELD(ttrc_attn_tile, row_stride),
    TTRC_FIELD(ttrc_attn_tile, q_len),       TTRC_FIELD(ttrc_attn_tile, k_len),
    TTRC_FIELD(ttrc_attn_tile, entropy),     TTRC_FIELD(ttrc_attn_tile, max_weight),
    TTRC_FIELD(ttrc_attn_tile, sink_mass),   TTRC_FIELD(ttrc_attn_tile, anomaly_mask),
};
const FieldInfo kSketchFields[] = {
    TTRC_FIELD(ttrc_sketch, struct_size), TTRC_FIELD(ttrc_sketch, abi_version),
    TTRC_FIELD(ttrc_sketch, name),        TTRC_FIELD(ttrc_sketch, layer_index),
    TTRC_FIELD(ttrc_sketch, phase),       TTRC_FIELD(ttrc_sketch, token_index),
    TTRC_FIELD(ttrc_sketch, values),      TTRC_FIELD(ttrc_sketch, count),
    TTRC_FIELD(ttrc_sketch, dtype),       TTRC_FIELD(ttrc_sketch, stride),
    TTRC_FIELD(ttrc_sketch, numel),
};
const FieldInfo kSessionMetaFields[] = {
    TTRC_FIELD(ttrc_session_meta, struct_size),   TTRC_FIELD(ttrc_session_meta, abi_version),
    TTRC_FIELD(ttrc_session_meta, model_id),      TTRC_FIELD(ttrc_session_meta, dtype_tag),
    TTRC_FIELD(ttrc_session_meta, manifest_json), TTRC_FIELD(ttrc_session_meta, n_layers),
    TTRC_FIELD(ttrc_session_meta, device_kind),   TTRC_FIELD(ttrc_session_meta, seed),
};
const FieldInfo kProducerStatsFields[] = {
    TTRC_FIELD(ttrc_producer_stats, struct_size),
    TTRC_FIELD(ttrc_producer_stats, abi_version),
    TTRC_FIELD(ttrc_producer_stats, packets_published),
    TTRC_FIELD(ttrc_producer_stats, publish_errors),
    TTRC_FIELD(ttrc_producer_stats, unmatched_ends),
    TTRC_FIELD(ttrc_producer_stats, sessions_opened),
};
#undef TTRC_FIELD

#define TTRC_STRUCT(S, F) StructInfo{#S, sizeof(S), F, sizeof(F) / sizeof(F[0])}
const StructInfo kStructs[] = {
    TTRC_STRUCT(ttrc_session_config, kSessionConfigFields),
    TTRC_STRUCT(ttrc_layer_stats, kLayerStatsFields),
    TTRC_STRUCT(ttrc_attn_tile, kAttnTileFields),
    TTRC_STRUCT(ttrc_sketch, kSketchFields),
    TTRC_STRUCT(ttrc_session_meta, kSessionMetaFields),
    TTRC_STRUCT(ttrc_producer_stats, kProducerStatsFields),
};
#undef TTRC_STRUCT

const StructInfo* find_struct(const char* name) noexcept {
    if (name == nullptr) return nullptr;
    for (const StructInfo& s : kStructs) {
        if (std::strcmp(s.name, name) == 0) return &s;
    }
    return nullptr;
}

struct ConstantInfo {
    const char* name;
    long long value;
};
#define TTRC_CONST(C) ConstantInfo{#C, static_cast<long long>(C)}
const ConstantInfo kConstants[] = {
    TTRC_CONST(TTRC_ABI_VERSION), TTRC_CONST(TTRC_MAGIC), TTRC_CONST(TTRC_DEFAULT_CAPACITY),
    TTRC_CONST(TTRC_MIN_CAPACITY), TTRC_CONST(TTRC_MAX_CAPACITY), TTRC_CONST(TTRC_MAX_LAYER_NAME),
    TTRC_CONST(TTRC_MAX_EXTRA_TAG), TTRC_CONST(TTRC_MAX_SHAPE_DIMS), TTRC_CONST(TTRC_MAX_ATTN_DIM),
    TTRC_CONST(TTRC_DATA_ELEMS), TTRC_CONST(TTRC_MAX_SHM_NAME), TTRC_CONST(TTRC_MAX_MANIFEST_BYTES),
    TTRC_CONST(TTRC_PKT_LAYER_STATS), TTRC_CONST(TTRC_PKT_ATTN_HEAD),
    TTRC_CONST(TTRC_PKT_TOKEN_BOUNDARY), TTRC_CONST(TTRC_PKT_SESSION_META),
    TTRC_CONST(TTRC_PKT_ACTIVATION_SKETCH), TTRC_CONST(TTRC_PKT_COUNT),
    TTRC_CONST(TTRC_ANOM_NAN), TTRC_CONST(TTRC_ANOM_INF), TTRC_CONST(TTRC_ANOM_ABSMAX_Z),
    TTRC_CONST(TTRC_ANOM_RMS_DRIFT), TTRC_CONST(TTRC_ANOM_SPARSITY_SHIFT),
    TTRC_CONST(TTRC_ANOM_ATTN_ENTROPY_COLLAPSE), TTRC_CONST(TTRC_ANOM_ATTN_SINK),
    TTRC_CONST(TTRC_ANOM_LATENCY_SPIKE), TTRC_CONST(TTRC_ANOM_OOM_FALLBACK),
    TTRC_CONST(TTRC_ANOM_QUANT_ERROR), TTRC_CONST(TTRC_ANOM_ALL_MASK),
    TTRC_CONST(TTRC_STATS_BASIC), TTRC_CONST(TTRC_STATS_EXTRAS), TTRC_CONST(TTRC_STATS_GPU_TIMED),
    TTRC_CONST(TTRC_STATS_ATTN_TILE), TTRC_CONST(TTRC_STATS_ATTN_METRICS),
    TTRC_CONST(TTRC_STATS_EXCLUSIVE_VALID), TTRC_CONST(TTRC_STATS_ALL_MASK),
    TTRC_CONST(TTRC_FLAG_NAME_TRUNCATED), TTRC_CONST(TTRC_FLAG_SHAPE_TRUNCATED),
    TTRC_CONST(TTRC_FLAG_ATTN_DOWNSAMPLED), TTRC_CONST(TTRC_FLAG_TAG_TRUNCATED),
    TTRC_CONST(TTRC_KIND_UNKNOWN), TTRC_CONST(TTRC_KIND_EMBEDDING), TTRC_CONST(TTRC_KIND_ATTENTION),
    TTRC_CONST(TTRC_KIND_MLP), TTRC_CONST(TTRC_KIND_NORM), TTRC_CONST(TTRC_KIND_LINEAR),
    TTRC_CONST(TTRC_KIND_ACTIVATION), TTRC_CONST(TTRC_KIND_BLOCK), TTRC_CONST(TTRC_KIND_LM_HEAD),
    TTRC_CONST(TTRC_KIND_MODEL), TTRC_CONST(TTRC_KIND_COUNT), TTRC_CONST(TTRC_KIND_AUTO),
    TTRC_CONST(TTRC_DEV_CPU), TTRC_CONST(TTRC_DEV_CUDA), TTRC_CONST(TTRC_DEV_MPS),
    TTRC_CONST(TTRC_DEV_METAL), TTRC_CONST(TTRC_DEV_VULKAN), TTRC_CONST(TTRC_DEV_OTHER),
    TTRC_CONST(TTRC_PHASE_UNKNOWN), TTRC_CONST(TTRC_PHASE_PREFILL), TTRC_CONST(TTRC_PHASE_DECODE),
    TTRC_CONST(TTRC_PHASE_CURRENT),
    TTRC_CONST(TTRC_DTYPE_F32), TTRC_CONST(TTRC_DTYPE_F16), TTRC_CONST(TTRC_DTYPE_BF16),
    TTRC_CONST(TTRC_DTYPE_I8), TTRC_CONST(TTRC_DTYPE_I32), TTRC_CONST(TTRC_DTYPE_F64),
    TTRC_CONST(TTRC_DTYPE_Q4_0), TTRC_CONST(TTRC_DTYPE_Q4_1), TTRC_CONST(TTRC_DTYPE_Q8_0),
    TTRC_CONST(TTRC_DTYPE_Q4_K), TTRC_CONST(TTRC_DTYPE_Q5_K), TTRC_CONST(TTRC_DTYPE_Q6_K),
    TTRC_CONST(TTRC_DTYPE_OTHER),
    TTRC_CONST(TTRC_LAYER_INDEX_AUTO),
    TTRC_CONST(TTRC_STATE_INIT), TTRC_CONST(TTRC_STATE_READY), TTRC_CONST(TTRC_STATE_CLOSING),
    TTRC_CONST(TTRC_OK), TTRC_CONST(TTRC_E_IO), TTRC_CONST(TTRC_E_INVAL), TTRC_CONST(TTRC_E_NOSPC),
    TTRC_CONST(TTRC_E_ABI), TTRC_CONST(TTRC_E_NOSESSION), TTRC_CONST(TTRC_E_DETACHED),
    TTRC_CONST(TTRC_E_BUSY), TTRC_CONST(TTRC_E_UNMATCHED),
    // UINT64_MAX does not fit a long long: reported as -1, i.e. the same 64-bit pattern.
    ConstantInfo{"TTRC_TOKEN_CURRENT", -1},
};
#undef TTRC_CONST

} // namespace

// ==========================================================================================
// C ABI
// ==========================================================================================
extern "C" {

uint32_t ttrc_abi_version(void) { return TTRC_ABI_VERSION; }

int ttrc_session_open(const ttrc_session_config* cfg) {
    if (cfg != nullptr && !abi_ok(cfg)) return TTRC_E_ABI;
    if (cfg != nullptr && cfg->flags != 0) return TTRC_E_INVAL;
    if (detached()) return TTRC_E_DETACHED;
    std::lock_guard<std::mutex> lock(g_write_mutex);
    if (detached()) return TTRC_E_DETACHED;
    const int rc = open_locked(cfg);
    if (rc != TTRC_OK) g_publish_errors.fetch_add(1, std::memory_order_relaxed);
    return rc;
}

int ttrc_session_close(void) {
    if (detached()) return TTRC_E_DETACHED;
    std::lock_guard<std::mutex> lock(g_write_mutex);
    if (detached()) return TTRC_E_DETACHED;
    return close_locked();
}

int ttrc_session_is_open(void) {
    if (detached()) return 0;
    std::lock_guard<std::mutex> lock(g_write_mutex);
    return g_session.hdr != nullptr ? 1 : 0;
}

int ttrc_session_name(char* buf, size_t buf_len) {
    if (buf == nullptr || buf_len == 0) return TTRC_E_INVAL;
    buf[0] = '\0';
    if (detached()) return TTRC_E_DETACHED;
    std::lock_guard<std::mutex> lock(g_write_mutex);
    if (g_session.hdr == nullptr) return TTRC_E_NOSESSION;
    const size_t n = std::strlen(g_session.name);
    if (n + 1 > buf_len) return TTRC_E_NOSPC;
    std::memcpy(buf, g_session.name, n + 1);
    return int(n);
}

uint64_t ttrc_session_epoch(void) {
    if (detached()) return 0;
    std::lock_guard<std::mutex> lock(g_write_mutex);
    return g_session.hdr != nullptr ? g_session.epoch : 0;
}

uint32_t ttrc_session_capacity(void) {
    if (detached()) return 0;
    std::lock_guard<std::mutex> lock(g_write_mutex);
    return g_session.hdr != nullptr ? g_session.capacity : 0;
}

int ttrc_producer_get_stats(ttrc_producer_stats* out) {
    if (!abi_ok(out)) return TTRC_E_ABI;
    out->packets_published = g_published.load(std::memory_order_relaxed);
    out->publish_errors = g_publish_errors.load(std::memory_order_relaxed);
    out->unmatched_ends = g_unmatched.load(std::memory_order_relaxed);
    out->sessions_opened = g_sessions_opened.load(std::memory_order_relaxed);
    return TTRC_OK;
}

const char* ttrc_strerror(int code) {
    switch (code) {
    case TTRC_OK: return "ok";
    case TTRC_E_IO: return "I/O error creating or mapping the shared-memory ring";
    case TTRC_E_INVAL: return "invalid argument";
    case TTRC_E_NOSPC: return "no space left (shared memory full or size limit reached)";
    case TTRC_E_ABI: return "struct_size / abi_version mismatch";
    case TTRC_E_NOSESSION: return "no open session";
    case TTRC_E_DETACHED: return "detached (forked child or library shutting down)";
    case TTRC_E_BUSY: return "ring name is owned by another live writer (or not a TensorTrace ring)";
    case TTRC_E_UNMATCHED: return "ttrc_layer_end without a matching ttrc_layer_begin";
    default: return "unknown error";
    }
}

int ttrc_publish_layer_stats(const ttrc_layer_stats* stats) {
    if (!abi_ok(stats)) return TTRC_E_ABI;
    if (stats->name == nullptr) return TTRC_E_INVAL;
    PacketPayload p{};
    const int rc = fill_layer_stats(p, *stats);
    if (rc != TTRC_OK) return rc;
    return publish(p);
}

int ttrc_publish_attn_tile(const ttrc_attn_tile* tile) {
    if (!abi_ok(tile)) return TTRC_E_ABI;
    if (tile->name == nullptr || tile->data == nullptr || tile->rows == 0 || tile->cols == 0 ||
        !valid_heads(tile->head_idx, tile->total_heads)) {
        return TTRC_E_INVAL;
    }
    PacketPayload p{};
    stamp(p, tt::PacketType::AttnHead);
    if (copy_utf8(p.layer_name, sizeof p.layer_name, tile->name)) p.flags |= TTRC_FLAG_NAME_TRUNCATED;
    p.layer_index = resolve_index(tile->layer_index, tile->name);
    p.layer_kind = sanitize_kind(TTRC_KIND_AUTO, tile->name);
    p.phase = sanitize_phase(tile->phase);
    p.token_index = resolve_token(tile->token_index);
    p.attn_head_idx = clamp_u16(tile->head_idx);
    p.attn_total_heads = clamp_u16(tile->total_heads);
    p.attn_entropy = tile->entropy;
    p.attn_max = tile->max_weight;
    p.attn_sink_mass = tile->sink_mass;
    const int rc = copy_attn_tile(p, tile->data, tile->rows, tile->cols, tile->row_stride);
    if (rc != TTRC_OK) return rc;
    const uint32_t q = tile->q_len != 0 ? tile->q_len : tile->rows;
    const uint32_t k = tile->k_len != 0 ? tile->k_len : tile->cols;
    p.aux_u64 = (uint64_t(q) << 32) | k;
    // A tile that shows fewer rows or columns than its declared source was downsampled, here
    // or already by the producer (e.g. on the GPU with the same rule).
    if (q > p.attn_rows || k > p.attn_cols) p.flags |= TTRC_FLAG_ATTN_DOWNSAMPLED;
    p.stats_valid |= TTRC_STATS_ATTN_METRICS;
    p.anomaly_mask = tile->anomaly_mask & TTRC_ANOM_ALL_MASK;
    return publish(p);
}

int ttrc_publish_sketch(const ttrc_sketch* sketch) {
    if (!abi_ok(sketch)) return TTRC_E_ABI;
    if (sketch->name == nullptr || sketch->count > tt::kDataElems ||
        (sketch->count > 0 && sketch->values == nullptr)) {
        return TTRC_E_INVAL;
    }
    PacketPayload p{};
    stamp(p, tt::PacketType::ActivationSketch);
    if (copy_utf8(p.layer_name, sizeof p.layer_name, sketch->name)) p.flags |= TTRC_FLAG_NAME_TRUNCATED;
    p.layer_index = resolve_index(sketch->layer_index, sketch->name);
    p.layer_kind = sanitize_kind(TTRC_KIND_AUTO, sketch->name);
    p.phase = sanitize_phase(sketch->phase);
    p.token_index = resolve_token(sketch->token_index);
    p.dtype = clamp_u8(sketch->dtype);
    p.numel = sketch->numel;
    p.aux_u64 = sketch->stride;
    p.data_count = uint16_t(sketch->count);
    p.sample_count = sketch->count;
    for (uint32_t i = 0; i < sketch->count; ++i) {
        const float v = sketch->values[i];
        p.data[i] = v;
        if (std::isnan(v)) ++p.nan_count;
        else if (std::isinf(v)) ++p.inf_count;
    }
    p.anomaly_mask = derived_anomalies(p);
    return publish(p);
}

int ttrc_publish_session_meta(const ttrc_session_meta* meta) {
    if (!abi_ok(meta)) return TTRC_E_ABI;
    size_t json_len = 0;
    if (meta->manifest_json != nullptr) {
        json_len = ::strnlen(meta->manifest_json, tt::kMaxManifestBytes + 1);
        if (json_len > tt::kMaxManifestBytes) return TTRC_E_INVAL;
    }
    PacketPayload p{};
    stamp(p, tt::PacketType::SessionMeta);
    if (copy_utf8(p.layer_name, sizeof p.layer_name, meta->model_id)) p.flags |= TTRC_FLAG_NAME_TRUNCATED;
    if (copy_utf8(p.extra_tag, sizeof p.extra_tag, meta->dtype_tag)) p.flags |= TTRC_FLAG_TAG_TRUNCATED;
    p.layer_index = meta->n_layers > uint32_t(INT32_MAX) ? INT32_MAX : int32_t(meta->n_layers);
    p.layer_kind = TTRC_KIND_MODEL;
    p.device_kind = meta->device_kind <= TTRC_DEV_OTHER ? uint8_t(meta->device_kind) : uint8_t(TTRC_DEV_OTHER);
    p.sample_count = uint32_t(meta->seed & 0xffffffffu);
    p.aux_u64 = meta->seed;
    if (json_len > 0) std::memcpy(p.data, meta->manifest_json, json_len);
    p.data_count = uint16_t(json_len);
    return publish(p);
}

int ttrc_begin_token(uint64_t token_index, uint32_t phase) {
    if (detached()) return TTRC_E_DETACHED;
    g_cur_token.store(token_index, std::memory_order_relaxed);
    g_cur_phase.store(phase <= TTRC_PHASE_DECODE ? phase : TTRC_PHASE_UNKNOWN, std::memory_order_relaxed);
    g_token_begin_ns.store(mono_ns(), std::memory_order_relaxed);
    return TTRC_OK;
}

int ttrc_end_token(uint64_t token_index, uint32_t phase, uint32_t n_tokens, uint64_t override_ns) {
    return ttrc_end_token_ex(token_index, phase, n_tokens, override_ns, 0);
}

int ttrc_end_token_ex(uint64_t token_index, uint32_t phase, uint32_t n_tokens, uint64_t override_ns,
                      uint32_t stats_valid) {
    if ((stats_valid & ~TTRC_STATS_GPU_TIMED) != 0) return TTRC_E_INVAL;
    // a device-timed boundary carries its device time; end - begin would be a CPU interval
    if ((stats_valid & TTRC_STATS_GPU_TIMED) != 0 && override_ns == 0) return TTRC_E_INVAL;
    if (detached()) return TTRC_E_DETACHED;
    PacketPayload p{};
    stamp(p, tt::PacketType::TokenBoundary);
    copy_utf8(p.layer_name, sizeof p.layer_name, "token");
    p.layer_index = -1;
    p.token_index = resolve_token(token_index);
    p.phase = sanitize_phase(phase);
    const uint64_t begin = g_token_begin_ns.load(std::memory_order_relaxed);
    p.inclusive_ns = override_ns != 0 ? override_ns
                                      : (begin != 0 && p.t_mono_ns >= begin ? p.t_mono_ns - begin : 0);
    p.sample_count = n_tokens;
    p.stats_valid = stats_valid;
    return publish(p);
}

int ttrc_layer_begin(const char* name) {
    if (name == nullptr) return TTRC_E_INVAL;
    if (detached()) return TTRC_E_DETACHED;
    if (t_depth >= kMaxFrames) return TTRC_E_NOSPC;
    Frame& f = t_frames[t_depth++];
    copy_utf8(f.name, sizeof f.name, name);
    f.child_ns = 0;
    f.start_ns = mono_ns();
    return TTRC_OK;
}

int ttrc_layer_end(const char* name, const ttrc_layer_stats* stats) {
    const uint64_t now = mono_ns();
    if (name == nullptr) return TTRC_E_INVAL;
    if (stats != nullptr && !abi_ok(stats)) return TTRC_E_ABI;
    char key[TTRC_MAX_LAYER_NAME];
    copy_utf8(key, sizeof key, name);
    int64_t k = int64_t(t_depth) - 1;
    while (k >= 0 && std::strcmp(t_frames[k].name, key) != 0) --k;
    if (k < 0) {
        g_unmatched.fetch_add(1, std::memory_order_relaxed);
        return TTRC_E_UNMATCHED;
    }
    // Frames opened after the matching one were never ended: drop them.
    const uint32_t dropped = t_depth - uint32_t(k) - 1;
    if (dropped != 0) g_unmatched.fetch_add(dropped, std::memory_order_relaxed);
    const Frame f = t_frames[k];
    t_depth = uint32_t(k);
    const uint64_t inclusive = now >= f.start_ns ? now - f.start_ns : 0;
    const uint64_t exclusive = inclusive >= f.child_ns ? inclusive - f.child_ns : 0;
    if (t_depth > 0) t_frames[t_depth - 1].child_ns += inclusive;

    ttrc_layer_stats local{};
    if (stats != nullptr) {
        local = *stats;
    } else {
        local.struct_size = sizeof local;
        local.abi_version = TTRC_ABI_VERSION;
        local.layer_index = TTRC_LAYER_INDEX_AUTO;
        local.layer_kind = TTRC_KIND_AUTO;
        local.phase = TTRC_PHASE_CURRENT;
        local.token_index = TTRC_TOKEN_CURRENT;
    }
    local.name = name;
    local.inclusive_ns = inclusive;
    local.exclusive_ns = exclusive;
    local.depth = t_depth;
    local.stats_valid |= TTRC_STATS_EXCLUSIVE_VALID;
    PacketPayload p{};
    const int rc = fill_layer_stats(p, local);
    if (rc != TTRC_OK) return rc;
    // No fixed outlier threshold here (audit M4): the producer reports what it measured and
    // the consumer judges it against the layer's own baseline (tt::AnomalyDetector).
    return publish(p);
}

uint32_t ttrc_timing_depth(void) { return t_depth; }

uint32_t ttrc_classify_layer_name(const char* name) {
    if (name == nullptr) return TTRC_KIND_UNKNOWN;
    char buf[256];
    const size_t n = ::strnlen(name, sizeof buf - 1);
    for (size_t i = 0; i < n; ++i) {
        const char c = name[i];
        buf[i] = (c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c;
    }
    buf[n] = '\0';
    const std::string_view full(buf, n);
    if (full.empty()) return TTRC_KIND_UNKNOWN;
    const size_t dot = full.rfind('.');
    const std::string_view last = dot == std::string_view::npos ? full : full.substr(dot + 1);
    if (last.empty()) return TTRC_KIND_UNKNOWN;

    // Order matters: norms first ("post_attention_layernorm", "attn_norm-0"), then the
    // specific leaf kinds, then the containers.
    if (contains(last, "norm") || starts_with(last, "ln_") || last == "ln") return TTRC_KIND_NORM;
    if (contains(last, "embed") || contains(last, "embd") || one_of(last, {"wte", "wpe"})) {
        return TTRC_KIND_EMBEDDING;
    }
    if (contains(last, "lm_head") || one_of(last, {"result_output", "output"})) return TTRC_KIND_LM_HEAD;
    if (contains(last, "proj") || contains(last, "linear") ||
        one_of(last, {"c_attn", "c_proj", "c_fc", "query", "key", "value", "dense", "fc1", "fc2",
                      "wq", "wk", "wv", "wo", "qkv", "w1", "w2", "w3"})) {
        return TTRC_KIND_LINEAR;
    }
    if (starts_with(last, "act") || one_of(last, {"gelu", "gelu_new", "silu", "relu", "swiglu"})) {
        return TTRC_KIND_ACTIVATION;
    }
    if (contains(last, "attn") || contains(last, "attention") || starts_with(last, "kq") ||
        starts_with(last, "qcur") || starts_with(last, "kcur") || starts_with(last, "vcur")) {
        return TTRC_KIND_ATTENTION;
    }
    if (contains(last, "mlp") || contains(last, "ffn") || contains(last, "feed_forward")) {
        return TTRC_KIND_MLP;
    }
    if (all_digits(last) || starts_with(last, "l_out") || one_of(last, {"block", "layer"})) {
        return TTRC_KIND_BLOCK;
    }
    if (one_of(last, {"model", "transformer"})) return TTRC_KIND_MODEL;
    return TTRC_KIND_UNKNOWN;
}

int32_t ttrc_layer_index_from_name(const char* name) {
    if (name == nullptr) return -1;
    const std::string_view s(name, ::strnlen(name, 4096));
    // HF / PyTorch style: first purely numeric dotted component ("model.layers.12.mlp" -> 12).
    size_t i = 0;
    while (i <= s.size()) {
        size_t j = s.find('.', i);
        if (j == std::string_view::npos) j = s.size();
        const std::string_view comp = s.substr(i, j - i);
        if (comp.size() <= 9 && all_digits(comp)) return parse_index(comp);
        i = j + 1;
    }
    // ggml style: "-<digits>" suffix ("attn_norm-12" -> 12).
    const size_t dash = s.rfind('-');
    if (dash != std::string_view::npos) {
        const std::string_view tail = s.substr(dash + 1);
        if (tail.size() <= 9 && all_digits(tail)) return parse_index(tail);
    }
    return -1;
}

float ttrc_sparsity_eps(void) { return TTRC_SPARSITY_EPS; }

int ttrc_compute_stats_f32(const float* data, uint64_t n, uint32_t max_samples,
                           ttrc_layer_stats* out) {
    if (!abi_ok(out)) return TTRC_E_ABI;
    if (data == nullptr && n != 0) return TTRC_E_INVAL;
    const uint64_t cap = max_samples != 0 ? max_samples : kDefaultMaxSamples;
    const uint64_t stride = n <= cap ? 1 : (n + cap - 1) / cap;
    constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

    uint64_t count = 0, finite = 0, zeros = 0, nans = 0, infs = 0, ordered = 0;
    double sum = 0.0, sumsq = 0.0;
    float lo = 0.0f, hi = 0.0f, amax = 0.0f;
    for (uint64_t i = 0; i < n; i += stride) {
        ++count;
        const float v = data[i];
        if (std::isnan(v)) {
            ++nans;
            continue;
        }
        if (ordered++ == 0) {
            lo = hi = v;
        } else {
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        amax = std::max(amax, std::fabs(v));
        if (std::isinf(v)) {
            ++infs;
            continue;
        }
        ++finite;
        sum += double(v);
        sumsq += double(v) * double(v);
        if (std::fabs(v) < TTRC_SPARSITY_EPS) ++zeros;
    }
    double m2 = 0.0, m4 = 0.0;
    const double mean = finite != 0 ? sum / double(finite) : 0.0;
    if (finite != 0) {
        for (uint64_t i = 0; i < n; i += stride) {
            const float v = data[i];
            if (!std::isfinite(v)) continue;
            const double d = double(v) - mean;
            const double d2 = d * d;
            m2 += d2;
            m4 += d2 * d2;
        }
        m2 /= double(finite);
        m4 /= double(finite);
    }
    out->numel = n;
    out->sample_count = count > UINT32_MAX ? UINT32_MAX : uint32_t(count);
    out->nan_count = nans > UINT32_MAX ? UINT32_MAX : uint32_t(nans);
    out->inf_count = infs > UINT32_MAX ? UINT32_MAX : uint32_t(infs);
    out->mean = finite != 0 ? float(mean) : kNaN;
    out->stddev = finite != 0 ? float(std::sqrt(m2)) : kNaN;
    out->rms = finite != 0 ? float(std::sqrt(sumsq / double(finite))) : kNaN;
    out->min_val = ordered != 0 ? lo : kNaN;
    out->max_val = ordered != 0 ? hi : kNaN;
    out->abs_max = ordered != 0 ? amax : kNaN;
    out->sparsity = finite != 0 ? float(double(zeros) / double(finite)) : kNaN;
    out->stats_valid |= TTRC_STATS_BASIC;
    if (finite >= 2 && m2 > 0.0) {
        out->kurtosis = float(m4 / (m2 * m2) - 3.0);
        out->stats_valid |= TTRC_STATS_EXTRAS;
    } else {
        out->kurtosis = 0.0f;
        out->stats_valid &= ~TTRC_STATS_EXTRAS;
    }
    return TTRC_OK;
}

size_t ttrc_api_struct_size(const char* struct_name) {
    const StructInfo* s = find_struct(struct_name);
    return s != nullptr ? s->size : 0;
}

long long ttrc_api_field_offset(const char* struct_name, const char* field) {
    const StructInfo* s = find_struct(struct_name);
    if (s == nullptr || field == nullptr) return -1;
    for (size_t i = 0; i < s->n_fields; ++i) {
        if (std::strcmp(s->fields[i].name, field) == 0) return static_cast<long long>(s->fields[i].offset);
    }
    return -1;
}

int ttrc_constant(const char* name, long long* out_value) {
    if (name == nullptr || out_value == nullptr) return TTRC_E_INVAL;
    for (const ConstantInfo& c : kConstants) {
        if (std::strcmp(c.name, name) == 0) {
            *out_value = c.value;
            return TTRC_OK;
        }
    }
    return TTRC_E_INVAL;
}

} // extern "C"

namespace {
// Clean shutdown at exit/unload: mark CLOSING and unlink. Skipped in a detached (forked) child
// and when another thread is mid-publish (the ring is then left for flock-based staleness
// detection by readers and by the next producer).
__attribute__((destructor)) void ttrc_library_fini() {
    if (detached()) return;
    std::unique_lock<std::mutex> lock(g_write_mutex, std::try_to_lock);
    if (!lock.owns_lock()) return;
    g_detached.store(true, std::memory_order_release);
    if (g_session.hdr != nullptr) close_locked();
}
} // namespace
