// Protocol v2 layout, validation and producer (C ABI) tests.
#include "tensortrace/c_api.h"
#include "tensortrace/protocol.hpp"

#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;
#define CHECK(cond, msg)                                                                     \
    do {                                                                                     \
        if (cond) {                                                                          \
            std::printf("  PASS  %s\n", msg);                                                \
            ++g_pass;                                                                        \
        } else {                                                                             \
            std::printf("  FAIL  %s   (%s:%d)\n", msg, __FILE__, __LINE__);                  \
            ++g_fail;                                                                        \
        }                                                                                    \
    } while (0)

// The wire format is locked here on purpose: changing it must be a deliberate, visible edit.
static_assert(sizeof(tt::PacketPayload) == 4456);
static_assert(tt::kPayloadWords == 557);
static_assert(tt::kSlotStride == 4480);
static_assert(tt::kHeaderSize == 192);
static_assert(offsetof(tt::PacketPayload, layer_name) == 232);
static_assert(offsetof(tt::PacketPayload, data) == 360);

bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

template <typename T> T make() {
    T s{};
    s.struct_size = sizeof(T);
    s.abi_version = TTRC_ABI_VERSION;
    return s;
}

ttrc_layer_stats basic_stats(const char* name) {
    auto s = make<ttrc_layer_stats>();
    s.name = name;
    s.layer_index = TTRC_LAYER_INDEX_AUTO;
    s.layer_kind = TTRC_KIND_AUTO;
    s.phase = TTRC_PHASE_CURRENT;
    s.token_index = TTRC_TOKEN_CURRENT;
    return s;
}

std::string current_name() {
    char buf[TTRC_MAX_SHM_NAME + 1];
    const int n = ttrc_session_name(buf, sizeof buf);
    return n > 0 ? std::string(buf, size_t(n)) : std::string();
}

bool shm_exists(const std::string& name, struct stat* out = nullptr) {
    struct stat st{};
    const bool ok = ::stat(("/dev/shm" + name).c_str(), &st) == 0;
    if (out != nullptr) *out = st;
    return ok;
}

// Read-only view of a ring (what a consumer sees); validates before touching slots.
struct Ring {
    int fd = -1;
    void* base = nullptr;
    size_t size = 0;
    const tt::RingHeader* hdr = nullptr;
    const tt::Slot* slots = nullptr;
    uint32_t capacity = 0;
    bool open(const std::string& name) {
        fd = shm_open(name.c_str(), O_RDONLY | O_CLOEXEC, 0);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || uint64_t(st.st_size) < tt::kHeaderSize) return false;
        size = size_t(st.st_size);
        base = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        if (base == MAP_FAILED) {
            base = nullptr;
            return false;
        }
        hdr = static_cast<const tt::RingHeader*>(base);
        if (hdr->header_state.load(std::memory_order_acquire) == TTRC_STATE_INIT) return false;
        const tt::HeaderFields f{hdr->magic,        hdr->abi_version, hdr->header_size,
                                 hdr->payload_size, hdr->slot_stride, hdr->capacity};
        if (tt::validate_header_fields(f, uint64_t(st.st_size)) != tt::HeaderCheck::Ok) return false;
        capacity = hdr->capacity;
        slots = reinterpret_cast<const tt::Slot*>(static_cast<const char*>(base) + tt::kHeaderSize);
        return true;
    }
    uint64_t write_head() const { return hdr->write_head.load(std::memory_order_acquire); }
    std::vector<tt::PacketPayload> read_all() const {
        std::vector<tt::PacketPayload> out;
        const uint64_t wh = write_head();
        const uint64_t start = wh > capacity ? wh - capacity : 0;
        for (uint64_t r = start; r < wh; ++r) {
            tt::PacketPayload p;
            if (tt::seqlock_read(slots[r & (capacity - 1)], r, capacity, p) == tt::ReadStatus::Ok) {
                out.push_back(p);
            }
        }
        return out;
    }
    bool last(tt::PacketPayload& p) const {
        const uint64_t wh = write_head();
        return wh != 0 &&
               tt::seqlock_read(slots[(wh - 1) & (capacity - 1)], wh - 1, capacity, p) ==
                   tt::ReadStatus::Ok;
    }
    ~Ring() {
        if (base != nullptr) munmap(base, size);
        if (fd >= 0) close(fd);
    }
};

bool valid_utf8(std::string_view s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        const size_t len = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 0;
        if (len == 0 || i + len > s.size()) return false;
        for (size_t k = 1; k < len; ++k) {
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0u) != 0x80u) return false;
        }
        i += len;
    }
    return true;
}

int run_child(const char* mode, const std::string& name) {
    const pid_t pid = fork();
    if (pid == 0) {
        execl("/proc/self/exe", "test_protocol_layout", "--child", mode, name.c_str(),
              static_cast<char*>(nullptr));
        _exit(127);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

// ---- child modes (fresh process image, fresh library state) ---------------------------------
int child_main(const std::string& mode, const std::string& name) {
    auto cfg = make<ttrc_session_config>();
    cfg.shm_name = name.c_str();
    if (mode == "busy") return ttrc_session_open(&cfg) == TTRC_E_BUSY ? 0 : 1;
    if (mode == "crash") {
        cfg.capacity = 16;
        if (ttrc_session_open(&cfg) != TTRC_OK) return 2;
        auto s = basic_stats("child.layer");
        for (int i = 0; i < 3; ++i) ttrc_publish_layer_stats(&s);
        _exit(0); // no destructors: simulates a crashed producer leaving its ring behind
    }
    if (mode == "enospc") {
        signal(SIGXFSZ, SIG_IGN);
        rlimit lim{};
        lim.rlim_cur = lim.rlim_max = 64 * 1024; // far below 192 + 1024 * 4480 bytes
        if (setrlimit(RLIMIT_FSIZE, &lim) != 0) return 3;
        cfg.capacity = 1024;
        const int rc = ttrc_session_open(&cfg);
        const bool leftover = shm_exists(name);
        std::printf("    child: open rc=%d (%s), leftover=%d\n", rc, ttrc_strerror(rc), int(leftover));
        return (rc == TTRC_E_NOSPC && !leftover) ? 0 : 1;
    }
    return 64;
}

// ---- tests -------------------------------------------------------------------------------
void test_abi_introspection() {
    std::printf("\n[abi introspection]\n");
    CHECK(ttrc_abi_version() == 2, "ttrc_abi_version() == 2");
    CHECK(ttrc_api_struct_size("ttrc_layer_stats") == sizeof(ttrc_layer_stats), "struct size: layer_stats");
    CHECK(ttrc_api_struct_size("ttrc_attn_tile") == sizeof(ttrc_attn_tile), "struct size: attn_tile");
    CHECK(ttrc_api_struct_size("ttrc_sketch") == sizeof(ttrc_sketch), "struct size: sketch");
    CHECK(ttrc_api_struct_size("ttrc_session_meta") == sizeof(ttrc_session_meta), "struct size: session_meta");
    CHECK(ttrc_api_struct_size("ttrc_session_config") == sizeof(ttrc_session_config), "struct size: session_config");
    CHECK(ttrc_api_struct_size("ttrc_producer_stats") == sizeof(ttrc_producer_stats), "struct size: producer_stats");
    CHECK(ttrc_api_struct_size("nope") == 0, "unknown struct -> 0");
    CHECK(ttrc_api_field_offset("ttrc_layer_stats", "attn_sink_mass") ==
              (long long)offsetof(ttrc_layer_stats, attn_sink_mass), "field offset: layer_stats.attn_sink_mass");
    CHECK(ttrc_api_field_offset("ttrc_layer_stats", "shape") == (long long)offsetof(ttrc_layer_stats, shape),
          "field offset: layer_stats.shape");
    CHECK(ttrc_api_field_offset("ttrc_attn_tile", "k_len") == (long long)offsetof(ttrc_attn_tile, k_len),
          "field offset: attn_tile.k_len");
    CHECK(ttrc_api_field_offset("ttrc_layer_stats", "bogus") == -1, "unknown field -> -1");
    long long v = 0;
    CHECK(ttrc_constant("TTRC_PKT_ATTN_HEAD", &v) == TTRC_OK && v == 1, "constant TTRC_PKT_ATTN_HEAD == 1");
    CHECK(ttrc_constant("TTRC_ANOM_OOM_FALLBACK", &v) == TTRC_OK && v == 256, "constant TTRC_ANOM_OOM_FALLBACK == 256");
    CHECK(ttrc_constant("TTRC_TOKEN_CURRENT", &v) == TTRC_OK && uint64_t(v) == UINT64_MAX,
          "constant TTRC_TOKEN_CURRENT round-trips as UINT64_MAX");
    CHECK(ttrc_constant("NOT_A_CONSTANT", &v) == TTRC_E_INVAL, "unknown constant -> TTRC_E_INVAL");
    CHECK(ttrc_sparsity_eps() == 1e-6f, "ttrc_sparsity_eps() == 1e-6f");
}

void test_header_validation() {
    std::printf("\n[header validation]\n");
    const tt::HeaderFields good{tt::kMagic, tt::kAbiVersion, tt::kHeaderSize, tt::kPayloadSize, tt::kSlotStride, 16};
    const uint64_t exact = uint64_t(tt::kHeaderSize) + 16ull * tt::kSlotStride;
    auto with = [&](auto mutate) {
        tt::HeaderFields h = good;
        mutate(h);
        return tt::validate_header_fields(h, exact);
    };
    CHECK(tt::validate_header_fields(good, exact) == tt::HeaderCheck::Ok, "exact-size valid header -> Ok");
    CHECK(tt::validate_header_fields(good, exact - 1) == tt::HeaderCheck::Truncated, "one byte short -> Truncated");
    CHECK(tt::validate_header_fields(good, 100) == tt::HeaderCheck::TooSmall, "smaller than header -> TooSmall");
    CHECK(with([](tt::HeaderFields& h) { h.magic = 0x12345678; }) == tt::HeaderCheck::BadMagic, "bad magic");
    CHECK(with([](tt::HeaderFields& h) { h.abi_version = 1; }) == tt::HeaderCheck::BadAbi, "ABI v1 rejected");
    CHECK(with([](tt::HeaderFields& h) { h.header_size = 64; }) == tt::HeaderCheck::BadHeaderSize, "bad header size");
    CHECK(with([](tt::HeaderFields& h) { h.payload_size = 4284; }) == tt::HeaderCheck::BadPayloadSize,
          "v1 Python payload size (4284) rejected");
    CHECK(with([](tt::HeaderFields& h) { h.slot_stride = 4288; }) == tt::HeaderCheck::BadSlotStride, "bad slot stride");
    for (uint32_t cap : {0u, 8u, 15u, 17u, 1000u, (1u << 20) + 1u, 1u << 21, 0xFFFFFFFFu}) {
        char msg[64];
        std::snprintf(msg, sizeof msg, "capacity %u rejected", cap);
        CHECK(with([cap](tt::HeaderFields& h) { h.capacity = cap; }) == tt::HeaderCheck::BadCapacity, msg);
    }
    tt::HeaderFields big = good;
    big.capacity = 1u << 20;
    CHECK(tt::validate_header_fields(big, exact) == tt::HeaderCheck::Truncated,
          "huge capacity in a small file -> Truncated (no out-of-bounds slot access)");
    uint64_t out = 0;
    CHECK(!tt::ring_bytes(1, UINT64_MAX, 2, out), "ring_bytes detects multiplication overflow");
    CHECK(!tt::ring_bytes(UINT64_MAX, 1, 1, out), "ring_bytes detects addition overflow");
    CHECK(tt::ring_bytes(tt::kHeaderSize, 1024, tt::kSlotStride, out) && out == 192u + 1024u * 4480u,
          "ring_bytes(1024) == 4,587,712");
}

void test_shm_names() {
    std::printf("\n[shm name validation]\n");
    CHECK(tt::is_valid_shm_name("/tt_123_0badf00d"), "default-style name valid");
    CHECK(tt::is_valid_shm_name("/a"), "shortest name valid");
    CHECK(tt::is_valid_shm_name("/" + std::string(62, 'x')), "63-char name valid");
    CHECK(!tt::is_valid_shm_name("/" + std::string(63, 'x')), "64-char name rejected");
    for (const char* bad : {"", "/", "tt", "//x", "/a/b", "/.", "/..", "/bad name", "/bad$", "/ü"}) {
        char msg[64];
        std::snprintf(msg, sizeof msg, "invalid name '%s' rejected", bad);
        CHECK(!tt::is_valid_shm_name(bad), msg);
    }
}

void test_classification() {
    std::printf("\n[layer classification and index]\n");
    struct Case {
        const char* name;
        uint32_t kind;
        int32_t index;
    };
    const Case cases[] = {
        {"model.embed_tokens", TTRC_KIND_EMBEDDING, -1},
        {"model.layers.12", TTRC_KIND_BLOCK, 12},
        {"model.layers.3.input_layernorm", TTRC_KIND_NORM, 3},
        {"model.layers.3.post_attention_layernorm", TTRC_KIND_NORM, 3},
        {"model.layers.3.self_attn", TTRC_KIND_ATTENTION, 3},
        {"model.layers.3.self_attn.q_proj", TTRC_KIND_LINEAR, 3},
        {"model.layers.3.mlp", TTRC_KIND_MLP, 3},
        {"model.layers.3.mlp.act_fn", TTRC_KIND_ACTIVATION, 3},
        {"model.norm", TTRC_KIND_NORM, -1},
        {"lm_head", TTRC_KIND_LM_HEAD, -1},
        {"model", TTRC_KIND_MODEL, -1},
        {"transformer.h.7.attn", TTRC_KIND_ATTENTION, 7},
        {"transformer.ln_f", TTRC_KIND_NORM, -1},
        {"transformer.wte", TTRC_KIND_EMBEDDING, -1},
        {"layers.4.mlp", TTRC_KIND_MLP, 4},
        {"attn_norm-5", TTRC_KIND_NORM, 5},
        {"kq_soft_max-5", TTRC_KIND_ATTENTION, 5},
        {"Qcur-2", TTRC_KIND_ATTENTION, 2},
        {"ffn_out-9", TTRC_KIND_MLP, 9},
        {"l_out-11", TTRC_KIND_BLOCK, 11},
        {"inp_embd", TTRC_KIND_EMBEDDING, -1},
        {"result_norm", TTRC_KIND_NORM, -1},
        {"result_output", TTRC_KIND_LM_HEAD, -1},
        {"", TTRC_KIND_UNKNOWN, -1},
        {"mystery", TTRC_KIND_UNKNOWN, -1},
    };
    for (const Case& c : cases) {
        char msg[160];
        std::snprintf(msg, sizeof msg, "'%s' -> kind %u, index %d", c.name, c.kind, c.index);
        CHECK(ttrc_classify_layer_name(c.name) == c.kind && ttrc_layer_index_from_name(c.name) == c.index, msg);
    }
    CHECK(ttrc_classify_layer_name(nullptr) == TTRC_KIND_UNKNOWN && ttrc_layer_index_from_name(nullptr) == -1,
          "NULL name handled");
}

void test_compute_stats() {
    std::printf("\n[statistics]\n");
    const float v4[] = {1, 2, 3, 4};
    auto s = make<ttrc_layer_stats>();
    CHECK(ttrc_compute_stats_f32(v4, 4, 0, &s) == TTRC_OK, "compute_stats OK");
    CHECK(near(s.mean, 2.5, 1e-6) && near(s.stddev, std::sqrt(1.25), 1e-6) && near(s.rms, std::sqrt(7.5), 1e-6),
          "mean / stddev / rms exact for {1,2,3,4}");
    CHECK(s.min_val == 1 && s.max_val == 4 && s.abs_max == 4 && s.sparsity == 0, "min / max / abs_max / sparsity");
    CHECK(near(s.kurtosis, -1.36, 1e-5) && (s.stats_valid & TTRC_STATS_EXTRAS), "excess kurtosis == -1.36");
    CHECK(s.sample_count == 4 && s.numel == 4 && (s.stats_valid & TTRC_STATS_BASIC), "counts and BASIC flag");

    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float hostile[] = {0.0f, nan, inf, 1e-7f, -2.0f};
    auto h = make<ttrc_layer_stats>();
    ttrc_compute_stats_f32(hostile, 5, 0, &h);
    CHECK(h.nan_count == 1 && h.inf_count == 1 && h.sample_count == 5, "NaN / Inf counted");
    CHECK(near(h.mean, (0.0 + 1e-7 - 2.0) / 3.0, 1e-6) && std::isfinite(h.stddev),
          "moments use finite values only");
    CHECK(h.min_val == -2.0f && std::isinf(h.max_val) && std::isinf(h.abs_max), "Inf shows in max / abs_max");
    CHECK(near(h.sparsity, 2.0 / 3.0, 1e-6), "sparsity uses TTRC_SPARSITY_EPS on finite values");

    std::vector<float> big(1000000);
    for (size_t i = 0; i < big.size(); ++i) big[i] = float(i % 1000) * 0.001f;
    auto b1 = make<ttrc_layer_stats>(), b2 = make<ttrc_layer_stats>();
    ttrc_compute_stats_f32(big.data(), big.size(), 1000, &b1);
    ttrc_compute_stats_f32(big.data(), big.size(), 1000, &b2);
    CHECK(b1.sample_count == 1000 && b1.numel == 1000000, "strided sampling caps samples at max_samples");
    // Field-wise bit comparison (the struct has a padding hole before `attn`).
    const float f1[] = {b1.mean, b1.stddev, b1.rms, b1.min_val, b1.max_val, b1.abs_max, b1.sparsity, b1.kurtosis};
    const float f2[] = {b2.mean, b2.stddev, b2.rms, b2.min_val, b2.max_val, b2.abs_max, b2.sparsity, b2.kurtosis};
    CHECK(std::memcmp(f1, f2, sizeof f1) == 0 && b1.sample_count == b2.sample_count &&
              b1.stats_valid == b2.stats_valid,
          "sampling is deterministic");
    auto nul = make<ttrc_layer_stats>();
    CHECK(ttrc_compute_stats_f32(nullptr, 3, 0, &nul) == TTRC_E_INVAL, "NULL data rejected");
    nul.struct_size = 8;
    CHECK(ttrc_compute_stats_f32(v4, 4, 0, &nul) == TTRC_E_ABI, "bad struct_size rejected");
}

void test_session_and_publish() {
    std::printf("\n[session + publish round trip]\n");
    unsetenv("TENSORTRACE_SHM_NAME");
    auto cfg = make<ttrc_session_config>();
    cfg.capacity = 16;
    CHECK(ttrc_session_open(&cfg) == TTRC_OK, "explicit session open (capacity 16)");
    const std::string name = current_name();
    char expect_prefix[32];
    std::snprintf(expect_prefix, sizeof expect_prefix, "/tt_%d_", int(getpid()));
    CHECK(name.rfind(expect_prefix, 0) == 0 && name.size() == std::strlen(expect_prefix) + 8,
          "default name is /tt_<pid>_<8hex>");
    CHECK(ttrc_session_capacity() == 16 && ttrc_session_epoch() != 0, "capacity and non-zero epoch");
    struct stat st{};
    CHECK(shm_exists(name, &st) && (st.st_mode & 0777) == 0600, "segment mode is 0600");
    CHECK(uint64_t(st.st_size) == 192u + 16u * 4480u, "segment sized header + capacity * stride");

    Ring ring;
    CHECK(ring.open(name), "reader validates header (fstat + bounds) and maps");
    CHECK(ring.hdr->header_state.load() == TTRC_STATE_READY, "header_state == READY");
    CHECK(ring.hdr->producer_pid == int32_t(getpid()) && ring.hdr->producer_epoch == ttrc_session_epoch(),
          "header pid / epoch");
    CHECK(std::strcmp(ring.hdr->session_name, name.c_str()) == 0, "header session_name");

    auto bad = basic_stats("x");
    bad.struct_size -= 8;
    CHECK(ttrc_publish_layer_stats(&bad) == TTRC_E_ABI, "struct_size mismatch -> TTRC_E_ABI");
    bad = basic_stats("x");
    bad.abi_version = 1;
    CHECK(ttrc_publish_layer_stats(&bad) == TTRC_E_ABI, "abi_version mismatch -> TTRC_E_ABI");
    bad = basic_stats(nullptr);
    CHECK(ttrc_publish_layer_stats(&bad) == TTRC_E_INVAL, "NULL name -> TTRC_E_INVAL");

    ttrc_begin_token(7, TTRC_PHASE_DECODE);
    auto s = basic_stats("model.layers.5.self_attn");
    s.extra_tag = "bf16";
    s.device_kind = TTRC_DEV_CUDA;
    s.device_index = 1;
    s.dtype = TTRC_DTYPE_BF16;
    s.shape_ndim = 10;
    for (int i = 0; i < 8; ++i) s.shape[i] = i + 1;
    s.numel = 123456789;
    s.inclusive_ns = 5000;
    s.exclusive_ns = 3000;
    s.stats_valid = TTRC_STATS_BASIC | TTRC_STATS_GPU_TIMED | TTRC_STATS_EXCLUSIVE_VALID | TTRC_STATS_ATTN_TILE;
    s.anomaly_mask = TTRC_ANOM_OOM_FALLBACK;
    s.nan_count = 2;
    s.mean = 0.25f;
    s.abs_max = 9.5f;
    const uint64_t before_real = uint64_t(time(nullptr)) * 1000000000ull;
    CHECK(ttrc_publish_layer_stats(&s) == TTRC_OK, "publish layer stats");
    tt::PacketPayload p{};
    CHECK(ring.last(p), "seqlock read of the newest packet");
    CHECK(p.packet_id == 1 && p.producer_epoch == ttrc_session_epoch(), "packet_id 1 and epoch stamped");
    CHECK(p.packet_type == TTRC_PKT_LAYER_STATS && tt::layer_name_of(p) == "model.layers.5.self_attn",
          "type and name");
    CHECK(tt::extra_tag_of(p) == "bf16" && p.layer_kind == TTRC_KIND_ATTENTION && p.layer_index == 5,
          "tag, auto kind, auto index");
    CHECK(p.token_index == 7 && p.phase == TTRC_PHASE_DECODE, "TOKEN_CURRENT / PHASE_CURRENT resolved");
    CHECK(p.device_kind == TTRC_DEV_CUDA && p.device_index == 1 && p.dtype == TTRC_DTYPE_BF16, "device / dtype");
    CHECK(p.shape_ndim == 8 && (p.flags & TTRC_FLAG_SHAPE_TRUNCATED) && p.shape[7] == 8,
          "ndim 10 clamped to 8 with flag");
    CHECK(p.numel == 123456789 && p.inclusive_ns == 5000 && p.exclusive_ns == 3000, "numel / timings");
    CHECK((p.stats_valid & TTRC_STATS_ATTN_TILE) == 0, "ATTN_TILE cleared when no tile was given");
    CHECK((p.anomaly_mask & TTRC_ANOM_OOM_FALLBACK) && (p.anomaly_mask & TTRC_ANOM_NAN),
          "explicit OOM flag kept, NaN derived from counts");
    CHECK((p.anomaly_mask & TTRC_ANOM_ABSMAX_Z) == 0, "raw publish never applies threshold heuristics");
    CHECK(p.t_mono_ns > 0 && p.t_real_ns + 86400000000000ull > before_real &&
              p.t_real_ns < before_real + 86400000000000ull,
          "CLOCK_MONOTONIC and CLOCK_REALTIME stamped");

    std::printf("\n[UTF-8-safe truncation]\n");
    std::string longname = "layers.0.";
    for (int i = 0; i < 60; ++i) longname += "\xC3\xA9"; // U+00E9, 2 bytes
    s = basic_stats(longname.c_str());
    ttrc_publish_layer_stats(&s);
    ring.last(p);
    CHECK(tt::layer_name_of(p).size() <= 95 && valid_utf8(tt::layer_name_of(p)), "cut on a code-point boundary");
    CHECK((p.flags & TTRC_FLAG_NAME_TRUNCATED) && p.layer_name[95] == '\0', "truncation flag and NUL");
    const std::string exact95(95, 'n');
    s = basic_stats(exact95.c_str());
    ttrc_publish_layer_stats(&s);
    ring.last(p);
    CHECK(tt::layer_name_of(p) == exact95 && (p.flags & TTRC_FLAG_NAME_TRUNCATED) == 0, "95-byte name kept exactly");
    const std::string len96(96, 'n');
    s = basic_stats(len96.c_str());
    ttrc_publish_layer_stats(&s);
    ring.last(p);
    CHECK(tt::layer_name_of(p).size() == 95 && (p.flags & TTRC_FLAG_NAME_TRUNCATED), "96-byte name cut to 95");

    std::printf("\n[attention tile copy (M9)]\n");
    const float small[] = {0.9f, 0.1f, -1, -1, -1, -1, -1, 0.2f, 0.8f, -1, -1, -1, -1, -1};
    s = basic_stats("layers.0.self_attn");
    s.attn = small;
    s.attn_rows = 2;
    s.attn_cols = 2;
    s.attn_row_stride = 7;
    ttrc_publish_layer_stats(&s);
    ring.last(p);
    CHECK(p.attn_rows == 2 && p.attn_cols == 2 && (p.stats_valid & TTRC_STATS_ATTN_TILE), "2x2 tile, stride 7");
    CHECK(tt::ttrc_attn_at(p, 0, 0) == 0.9f && tt::ttrc_attn_at(p, 1, 0) == 0.2f && tt::ttrc_attn_at(p, 1, 1) == 0.8f,
          "row stride respected (no padding read)");
    CHECK(p.data[2] == 0.0f && p.data[32 + 2] == 0.0f && tt::ttrc_attn_at(p, 5, 5) == 0.0f,
          "unused entries zero, out-of-range access returns 0");

    constexpr uint32_t R = 4, C = 40, S = 48;
    std::vector<float> wide(R * S, 999.0f); // padding columns are poison
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t c = 0; c < C; ++c) wide[r * S + c] = float(r * 100 + c);
    }
    s.attn = wide.data();
    s.attn_rows = R;
    s.attn_cols = C;
    s.attn_row_stride = S;
    ttrc_publish_layer_stats(&s);
    ring.last(p);
    bool poison = false, bins_ok = true;
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t c = 0; c < 32; ++c) poison |= tt::ttrc_attn_at(p, r, c) == 999.0f;
        for (uint32_t b = 0; b < 31; ++b) {
            const uint32_t hi = 1 + (b + 1) * (C - 1) / 31; // exclusive end of bin b
            bins_ok &= tt::ttrc_attn_at(p, r, b + 1) == float(r * 100 + hi - 1);
        }
    }
    CHECK(p.attn_rows == 4 && p.attn_cols == 32 && (p.flags & TTRC_FLAG_ATTN_DOWNSAMPLED), "4x40 -> 4x32 downsampled");
    CHECK(tt::ttrc_attn_at(p, 2, 0) == 200.0f, "sink column 0 preserved exactly");
    CHECK(bins_ok && !poison, "31 max-pooled bins, padding never read");
    CHECK(p.aux_u64 == ((uint64_t(R) << 32) | C), "source dims recorded in aux_u64");

    std::vector<float> tall(64 * 8);
    for (uint32_t r = 0; r < 64; ++r) {
        for (uint32_t c = 0; c < 8; ++c) tall[r * 8 + c] = float(r);
    }
    s.attn = tall.data();
    s.attn_rows = 64;
    s.attn_cols = 8;
    s.attn_row_stride = 8;
    ttrc_publish_layer_stats(&s);
    ring.last(p);
    CHECK(p.attn_rows == 32 && tt::ttrc_attn_at(p, 0, 0) == 0.0f && tt::ttrc_attn_at(p, 31, 0) == 63.0f &&
              tt::ttrc_attn_at(p, 16, 3) == float((16 * 63 + 15) / 31),
          "64 rows sampled evenly to 32 (first and last kept)");
    s.attn_row_stride = 4; // < cols
    CHECK(ttrc_publish_layer_stats(&s) == TTRC_E_INVAL, "row_stride < cols rejected");

    std::printf("\n[attn head / sketch / session meta / token]\n");
    const float decode_row[] = {0.5f, 0.25f, 0.25f};
    auto at = make<ttrc_attn_tile>();
    at.name = "model.layers.2.self_attn";
    at.layer_index = TTRC_LAYER_INDEX_AUTO;
    at.phase = TTRC_PHASE_DECODE;
    at.token_index = 9;
    at.head_idx = 3;
    at.total_heads = 14;
    at.data = decode_row;
    at.rows = 1;
    at.cols = 3;
    at.row_stride = 3;
    at.q_len = 1;
    at.k_len = 300;
    at.entropy = 1.04f;
    at.max_weight = 0.5f;
    at.sink_mass = 0.5f;
    CHECK(ttrc_publish_attn_tile(&at) == TTRC_OK, "publish AttnHead (1x3 decode tile)");
    ring.last(p);
    CHECK(p.packet_type == TTRC_PKT_ATTN_HEAD && p.attn_head_idx == 3 && p.attn_total_heads == 14 &&
              p.layer_index == 2,
          "head index / total / layer index");
    CHECK(p.aux_u64 == ((1ull << 32) | 300u) && p.attn_rows == 1 && p.attn_cols == 3, "q_len/k_len kept");
    CHECK((p.flags & TTRC_FLAG_ATTN_DOWNSAMPLED) != 0,
          "a 1x3 tile of a 1x300 source is flagged downsampled (producer-side downsampling)");
    {
        auto whole = at;
        whole.k_len = 3; // the tile is the whole source
        CHECK(ttrc_publish_attn_tile(&whole) == TTRC_OK, "publish a complete 1x3 tile");
        ring.last(p);
        CHECK((p.flags & TTRC_FLAG_ATTN_DOWNSAMPLED) == 0 && p.aux_u64 == ((1ull << 32) | 3u),
              "a tile equal to its source is not flagged");
    }
    {
        const uint64_t before = p.packet_id;
        auto bad = at;
        bad.head_idx = 14; // == total_heads
        const int rc_head = ttrc_publish_attn_tile(&bad);
        bad.head_idx = 0;
        bad.total_heads = 0x10000;
        const int rc_total = ttrc_publish_attn_tile(&bad);
        bad.total_heads = 0;
        bad.head_idx = 7; // unknown total: any 16-bit index
        const int rc_unknown = ttrc_publish_attn_tile(&bad);
        auto ls = make<ttrc_layer_stats>();
        ls.name = "model.layers.2.self_attn";
        ls.attn_head_idx = 4;
        ls.attn_total_heads = 4;
        const int rc_layer = ttrc_publish_layer_stats(&ls);
        ring.last(p);
        CHECK(rc_head == TTRC_E_INVAL && rc_total == TTRC_E_INVAL && rc_layer == TTRC_E_INVAL &&
                  rc_unknown == TTRC_OK && p.packet_id == before + 1 && p.attn_head_idx == 7,
              "head_idx >= total_heads and > 16-bit head counts rejected at the producer");
    }
    CHECK(p.attn_entropy == 1.04f && p.attn_sink_mass == 0.5f &&
              (p.stats_valid & (TTRC_STATS_ATTN_TILE | TTRC_STATS_ATTN_METRICS)) ==
                  (TTRC_STATS_ATTN_TILE | TTRC_STATS_ATTN_METRICS),
          "attention metrics and validity bits");

    std::vector<float> vals(1024);
    for (size_t i = 0; i < vals.size(); ++i) vals[i] = float(i) * 0.5f;
    vals[10] = std::numeric_limits<float>::quiet_NaN();
    auto sk = make<ttrc_sketch>();
    sk.name = "model.layers.1.mlp";
    sk.layer_index = TTRC_LAYER_INDEX_AUTO;
    sk.phase = TTRC_PHASE_PREFILL;
    sk.values = vals.data();
    sk.count = 1024;
    sk.stride = 37;
    sk.numel = 37888;
    CHECK(ttrc_publish_sketch(&sk) == TTRC_OK, "publish ActivationSketch with 1024 values");
    ring.last(p);
    CHECK(p.packet_type == TTRC_PKT_ACTIVATION_SKETCH && p.data_count == 1024 && p.aux_u64 == 37 &&
              p.numel == 37888 && p.data[1023] == 511.5f && std::isnan(p.data[10]),
          "sketch values / stride / numel round trip");
    CHECK(p.nan_count == 1 && (p.anomaly_mask & TTRC_ANOM_NAN), "NaN in sketch counted");
    sk.count = 1025;
    CHECK(ttrc_publish_sketch(&sk) == TTRC_E_INVAL, "sketch with 1025 values rejected");

    const std::string manifest = R"({"model_id":"tiny","seed":42,"note":"\u00e9"})";
    auto meta = make<ttrc_session_meta>();
    meta.model_id = "Qwen/Qwen2.5-0.5B-Instruct";
    meta.dtype_tag = "bf16";
    meta.manifest_json = manifest.c_str();
    meta.n_layers = 24;
    meta.device_kind = TTRC_DEV_CUDA;
    meta.seed = 0x1234567890ull;
    CHECK(ttrc_publish_session_meta(&meta) == TTRC_OK, "publish SessionMeta");
    ring.last(p);
    CHECK(p.packet_type == TTRC_PKT_SESSION_META && tt::layer_name_of(p) == "Qwen/Qwen2.5-0.5B-Instruct" &&
              tt::extra_tag_of(p) == "bf16" && p.layer_index == 24,
          "model id / dtype / n_layers");
    CHECK(p.aux_u64 == 0x1234567890ull && p.sample_count == 0x34567890u, "seed in aux_u64 and sample_count");
    CHECK(size_t(p.data_count) == manifest.size() &&
              std::memcmp(reinterpret_cast<const char*>(p.data), manifest.data(), manifest.size()) == 0,
          "manifest bytes round trip");
    const std::string too_big(4097, 'x');
    meta.manifest_json = too_big.c_str();
    CHECK(ttrc_publish_session_meta(&meta) == TTRC_E_INVAL, "manifest > 4096 bytes rejected");

    ttrc_begin_token(11, TTRC_PHASE_DECODE);
    usleep(2000);
    CHECK(ttrc_end_token(11, TTRC_PHASE_DECODE, 1, 0) == TTRC_OK, "end_token publishes");
    ring.last(p);
    CHECK(p.packet_type == TTRC_PKT_TOKEN_BOUNDARY && p.token_index == 11 && p.inclusive_ns >= 2000000 &&
              p.sample_count == 1,
          "TokenBoundary latency >= 2 ms");
    CHECK(p.stats_valid == 0, "a CPU-timed TokenBoundary is not GPU_TIMED");
    ttrc_end_token(12, TTRC_PHASE_PREFILL, 37, 12345);
    ring.last(p);
    CHECK(p.inclusive_ns == 12345 && p.phase == TTRC_PHASE_PREFILL && p.sample_count == 37, "override_ns honoured");
    CHECK(p.stats_valid == 0, "override_ns alone does not claim device timing");
    CHECK(ttrc_end_token_ex(13, TTRC_PHASE_DECODE, 1, 4321, TTRC_STATS_GPU_TIMED) == TTRC_OK,
          "end_token_ex publishes");
    ring.last(p);
    CHECK(p.packet_type == TTRC_PKT_TOKEN_BOUNDARY && p.token_index == 13 && p.inclusive_ns == 4321 &&
              p.stats_valid == TTRC_STATS_GPU_TIMED,
          "a device-timed TokenBoundary is flagged GPU_TIMED");
    CHECK(ttrc_end_token_ex(14, TTRC_PHASE_DECODE, 1, 0, TTRC_STATS_GPU_TIMED) == TTRC_E_INVAL,
          "GPU_TIMED without a device time rejected");
    CHECK(ttrc_end_token_ex(14, TTRC_PHASE_DECODE, 1, 5, TTRC_STATS_BASIC) == TTRC_E_INVAL,
          "stats bits other than GPU_TIMED rejected");
    ring.last(p);
    CHECK(p.token_index == 13, "rejected boundaries publish nothing");

    std::printf("\n[timing stack (inclusive / exclusive)]\n");
    ttrc_layer_begin("model.layers.0");
    ttrc_layer_begin("model.layers.0.mlp");
    usleep(3000);
    ttrc_layer_end("model.layers.0.mlp", nullptr);
    tt::PacketPayload inner{};
    ring.last(inner);
    usleep(2000);
    ttrc_layer_end("model.layers.0", nullptr);
    tt::PacketPayload outer{};
    ring.last(outer);
    CHECK(inner.inclusive_ns >= 3000000 && inner.exclusive_ns == inner.inclusive_ns && inner.depth == 1,
          "leaf: exclusive == inclusive, depth 1");
    CHECK(outer.inclusive_ns >= inner.inclusive_ns + 2000000 && outer.depth == 0, "parent includes child, depth 0");
    CHECK(outer.exclusive_ns == outer.inclusive_ns - inner.inclusive_ns &&
              (outer.stats_valid & TTRC_STATS_EXCLUSIVE_VALID),
          "parent exclusive == inclusive - child inclusive");
    ttrc_layer_begin("blk");
    ttrc_layer_begin("blk");
    const bool depth2 = ttrc_timing_depth() == 2;
    ttrc_layer_end("blk", nullptr);
    ttrc_layer_end("blk", nullptr);
    CHECK(depth2 && ttrc_timing_depth() == 0, "re-entrant same-name frames (tied modules)");
    auto ps = make<ttrc_producer_stats>();
    ttrc_producer_get_stats(&ps);
    const uint64_t unmatched_before = ps.unmatched_ends;
    CHECK(ttrc_layer_end("never_begun", nullptr) == TTRC_E_UNMATCHED, "unmatched end -> TTRC_E_UNMATCHED");
    ttrc_producer_get_stats(&ps);
    CHECK(ps.unmatched_ends == unmatched_before + 1, "unmatched ends counted");

    std::printf("\n[wrap-around + lap detection]\n");
    const uint64_t wh0 = ring.write_head();
    s = basic_stats("layers.9.mlp");
    for (int i = 0; i < 16 + 5; ++i) ttrc_publish_layer_stats(&s);
    const uint64_t wh1 = ring.write_head();
    CHECK(wh1 == wh0 + 21, "write_head advanced by 21 over a 16-slot ring");
    const auto all = ring.read_all();
    bool ids_ok = all.size() == 16;
    for (size_t i = 1; i < all.size(); ++i) ids_ok &= all[i].packet_id == all[i - 1].packet_id + 1;
    CHECK(ids_ok && all.back().packet_id == wh1, "newest 16 packets readable, ids contiguous");
    tt::PacketPayload old{};
    CHECK(tt::seqlock_read(ring.slots[(wh1 - 17) & 15], wh1 - 17, 16, old) == tt::ReadStatus::Lapped,
          "overwritten index reports Lapped");

    ttrc_producer_get_stats(&ps);
    const uint64_t opened_before = ps.sessions_opened;
    const uint64_t epoch_before = ttrc_session_epoch();
    CHECK(ttrc_session_close() == TTRC_OK, "session close");
    CHECK(ring.hdr->header_state.load(std::memory_order_acquire) == TTRC_STATE_CLOSING,
          "attached reader sees CLOSING");
    CHECK(!shm_exists(name) && ttrc_session_is_open() == 0, "segment unlinked on close");
    CHECK(ttrc_session_close() == TTRC_E_NOSESSION, "second close -> TTRC_E_NOSESSION");
    s = basic_stats("layers.0.mlp");
    CHECK(ttrc_publish_layer_stats(&s) == TTRC_OK, "publish after close re-opens lazily");
    ttrc_producer_get_stats(&ps);
    CHECK(ps.sessions_opened == opened_before + 1 && ttrc_session_epoch() != epoch_before &&
              current_name() != name,
          "new session has a new epoch and name");
    ttrc_session_close();
}

void test_cross_process() {
    std::printf("\n[cross-process ownership]\n");
    char nbuf[64];
    std::snprintf(nbuf, sizeof nbuf, "/tt_test_%d_own", int(getpid()));
    const std::string name = nbuf;
    auto cfg = make<ttrc_session_config>();
    cfg.capacity = 16;
    cfg.shm_name = nbuf;
    CHECK(ttrc_session_open(&cfg) == TTRC_OK, "parent owns a fixed-name ring");
    CHECK(run_child("busy", name) == 0, "second process gets TTRC_E_BUSY (flock)");
    ttrc_session_close();

    CHECK(run_child("crash", name) == 0, "child producer exits without cleanup");
    struct stat before{};
    CHECK(shm_exists(name, &before), "crashed producer left its ring behind");
    uint64_t stale_epoch = 0;
    {
        Ring stale;
        if (stale.open(name)) stale_epoch = stale.hdr->producer_epoch;
    }
    CHECK(ttrc_session_open(&cfg) == TTRC_OK, "stale ring (no flock holder) is taken over");
    struct stat after{};
    shm_exists(name, &after);
    CHECK(after.st_ino != before.st_ino || after.st_dev != before.st_dev, "takeover creates a new inode");
    CHECK(stale_epoch != 0 && ttrc_session_epoch() != stale_epoch, "takeover gets a new epoch");
    ttrc_session_close();

    const int foreign = shm_open(nbuf, O_CREAT | O_EXCL | O_RDWR, 0600);
    const bool made = foreign >= 0 && ftruncate(foreign, 8192) == 0;
    CHECK(made && ttrc_session_open(&cfg) == TTRC_E_BUSY, "foreign SHM object with the name is never replaced");
    CHECK(shm_exists(name), "foreign object still exists");
    if (foreign >= 0) close(foreign);
    shm_unlink(nbuf);

    std::snprintf(nbuf, sizeof nbuf, "/tt_test_%d_nospc", int(getpid()));
    CHECK(run_child("enospc", nbuf) == 0, "allocation failure -> TTRC_E_NOSPC, no SIGBUS, no leftover");
}

void test_fork_detach() {
    std::printf("\n[fork safety]\n");
    auto cfg = make<ttrc_session_config>();
    cfg.capacity = 16;
    CHECK(ttrc_session_open(&cfg) == TTRC_OK, "parent session open");
    const std::string name = current_name();
    std::fflush(nullptr); // the child exits normally: it must not re-emit buffered parent output
    const pid_t pid = fork();
    if (pid == 0) {
        auto s = basic_stats("child.layer");
        const bool ok = ttrc_publish_layer_stats(&s) == TTRC_E_DETACHED && ttrc_session_is_open() == 0 &&
                        ttrc_session_close() == TTRC_E_DETACHED;
        std::exit(ok ? 0 : 1); // normal exit: library destructor must not touch the parent's ring
    }
    int status = 0;
    waitpid(pid, &status, 0);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0, "forked child is detached (TTRC_E_DETACHED)");
    Ring ring;
    CHECK(shm_exists(name) && ring.open(name) && ring.hdr->header_state.load() == TTRC_STATE_READY,
          "child exit left the parent's ring intact");
    const uint64_t wh = ring.write_head();
    auto s = basic_stats("parent.layer");
    CHECK(ttrc_publish_layer_stats(&s) == TTRC_OK && ring.write_head() == wh + 1, "parent keeps publishing");
    ttrc_session_close();
}

void test_threads() {
    std::printf("\n[multi-threaded producers]\n");
    auto cfg = make<ttrc_session_config>();
    cfg.capacity = 1024;
    ttrc_session_open(&cfg);
    const std::string name = current_name();
    constexpr int kThreads = 8, kPer = 2000;
    std::atomic<int> errors{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([t, &errors] {
            char nm[64];
            std::snprintf(nm, sizeof nm, "model.layers.%d.mlp", t);
            for (int i = 0; i < kPer; ++i) {
                ttrc_layer_begin(nm);
                auto s = basic_stats(nm);
                s.mean = float(i);
                if (ttrc_layer_end(nm, &s) != TTRC_OK) errors.fetch_add(1);
            }
        });
    }
    for (auto& th : threads) th.join();
    Ring ring;
    ring.open(name);
    CHECK(errors.load() == 0 && ring.write_head() == uint64_t(kThreads) * kPer, "16000 packets from 8 threads");
    const auto all = ring.read_all();
    bool ok = all.size() == 1024;
    for (size_t i = 1; i < all.size(); ++i) ok &= all[i].packet_id == all[i - 1].packet_id + 1;
    CHECK(ok, "last 1024 packets consistent, ids strictly increasing");
    ttrc_session_close();
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 4 && std::strcmp(argv[1], "--child") == 0) return child_main(argv[2], argv[3]);
    std::printf("\n=== protocol v2 layout + producer tests ===\n");
    test_abi_introspection();
    test_header_validation();
    test_shm_names();
    test_classification();
    test_compute_stats();
    test_session_and_publish();
    test_cross_process();
    test_fork_detach();
    test_threads();
    std::printf("\n=== %d passed  %d failed ===\n\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
