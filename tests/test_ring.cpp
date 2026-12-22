// Ring transport tests. Part 1 ports every v1 check to protocol v2 with the same intent and
// message (the buggy OOMFallback assertion was replaced in P0.3, audit H4; the fixed |x| > 6.0
// outlier rule became the adaptive detector's check in P3.1, audit M4). Part 2 (P1.2)
// covers the ShmReader: sanitizing, multi-threaded bursts, lap/drop accounting, clean close,
// crash + takeover (epoch / inode flip, also while a child the producer forked still runs),
// hostile segments and live corruption fuzzing.
#include "tensortrace/anomaly.hpp"
#include "tensortrace/c_api.h"
#include "tensortrace/protocol.hpp"
#include "tensortrace/reader.hpp"

#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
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
            std::printf("  FAIL  %s\n", msg);                                                \
            fail++;                                                                          \
        }                                                                                    \
    } while (0)

namespace {

// Minimal read-only view of this process's ring, validated before any slot is touched.
struct RingView {
    int fd = -1;
    void* base = nullptr;
    size_t size = 0;
    const tt::RingHeader* hdr = nullptr;
    const tt::Slot* slots = nullptr;
    uint32_t cap = 0;

    bool open() {
        char name[TTRC_MAX_SHM_NAME + 1];
        if (ttrc_session_name(name, sizeof name) <= 0) return false;
        fd = shm_open(name, O_RDONLY | O_CLOEXEC, 0);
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
        if (hdr->header_state.load(std::memory_order_acquire) != TTRC_STATE_READY) return false;
        const tt::HeaderFields f{hdr->magic,        hdr->abi_version, hdr->header_size,
                                 hdr->payload_size, hdr->slot_stride, hdr->capacity};
        if (tt::validate_header_fields(f, uint64_t(st.st_size)) != tt::HeaderCheck::Ok) return false;
        cap = hdr->capacity;
        slots = reinterpret_cast<const tt::Slot*>(static_cast<const char*>(base) + tt::kHeaderSize);
        return true;
    }
    uint64_t write_head() const { return hdr->write_head.load(std::memory_order_acquire); }
    uint64_t oldest() const {
        const uint64_t wh = write_head();
        return wh > cap ? wh - cap : 0;
    }
    bool read(uint64_t idx, tt::PacketPayload& p) const {
        return tt::seqlock_read(slots[idx & (cap - 1)], idx, cap, p) == tt::ReadStatus::Ok;
    }
    ~RingView() {
        if (base != nullptr) munmap(base, size);
        if (fd >= 0) close(fd);
    }
};

// v1: llm_hook_layer_begin + llm_hook_layer_end(name, shape {1,32,128,128}, ndim 4, dtype 1,
// is_cuda, device 0, data[8], attn 2x2). v2: the same data through the C ABI.
void emit(const char* name, float mean, float mx, float mn, bool attn, bool cuda = true) {
    const int64_t shape[4] = {1, 32, 128, 128};
    const float data[8] = {mean, mx, mn, mean, mx, mn, mean, mx};
    const float abuf[4] = {0.9f, 0.1f, 0.1f, 0.9f};
    ttrc_layer_begin(name);
    ttrc_layer_stats s{};
    s.struct_size = sizeof s;
    s.abi_version = TTRC_ABI_VERSION;
    s.name = name;
    s.layer_index = TTRC_LAYER_INDEX_AUTO;
    s.layer_kind = TTRC_KIND_AUTO;
    s.device_kind = cuda ? TTRC_DEV_CUDA : TTRC_DEV_CPU;
    s.dtype = TTRC_DTYPE_F16;
    s.phase = TTRC_PHASE_CURRENT;
    s.token_index = TTRC_TOKEN_CURRENT;
    s.shape_ndim = 4;
    for (int i = 0; i < 4; ++i) s.shape[i] = shape[i];
    ttrc_compute_stats_f32(data, 8, 0, &s);
    s.numel = 1 * 32 * 128 * 128;
    if (attn) {
        s.attn = abuf;
        s.attn_rows = 2;
        s.attn_cols = 2;
        s.attn_row_stride = 2;
    }
    ttrc_layer_end(name, &s);
}

} // namespace

// [1] Every v1 check, unchanged in intent and message.
static bool v1_port_checks() {
    std::printf("\n[v1 checks ported to protocol v2]\n");

    emit("layers.0.self_attn", 0.5f, 1.2f, -0.3f, true);
    emit("layers.0.mlp", 0.1f, 0.9f, -0.8f, false);
    emit("layers.1.self_attn", 0.4f, 1.1f, -0.2f, true);
    emit("layers.1.mlp", 0.2f, 0.7f, -0.6f, false);
    emit("embed_tokens", 0.0f, 0.3f, 0.0f, false);
    emit("layers.0.input_layernorm", 1.0f, 2.0f, -1.0f, false);

    RingView ring;
    CHECK(ring.open(), "shm_open succeeds after hook writes");
    if (ring.hdr == nullptr || ring.slots == nullptr) {
        std::printf("\ncannot open shm\n");
        return false;
    }

    const uint64_t wh = ring.write_head();
    CHECK(wh >= 6, "write_head >= 6 after 6 emissions");

    tt::PacketPayload p0{};
    ring.read(0, p0);
    CHECK(p0.t_mono_ns > 0 && p0.t_real_ns > 0, "timestamp_ns is non-zero");
    CHECK(p0.shape_ndim == 4, "ndim == 4");
    CHECK(p0.shape[0] == 1, "shape[0] == 1");
    CHECK(p0.shape[1] == 32, "shape[1] == 32");
    CHECK(p0.inclusive_ns > 0, "latency_ns is non-zero");

    bool found_attn = false;
    tt::PacketPayload ap{};
    for (uint64_t i = ring.oldest(); i < wh; i++) {
        if (ring.read(i, ap) && (ap.stats_valid & TTRC_STATS_ATTN_TILE)) {
            found_attn = true;
            break;
        }
    }
    CHECK(found_attn, "at least one packet has attention data");
    if (found_attn) {
        CHECK(ap.attn_rows == 2 && ap.attn_cols == 2, "attn matrix is 2x2");
        CHECK(tt::ttrc_attn_at(ap, 0, 0) > 0.8f, "attn[0][0] near 0.9");
    }

    // v1 checked a fixed |x| > 6.0 rule inside the hook (audit M4). P3.1 replaces that rule with
    // the adaptive per-(layer, phase) detector: the producer reports what it measured and the
    // consumer judges it against the layer's own baseline. The check keeps its intent: after a
    // normal baseline, the 9.0 activation in layers.2.mlp is flagged OutlierMax (ABSMAX_Z); the
    // baseline itself is not, and the hook sets no outlier bit on its own any more.
    for (int i = 0; i < 12; ++i) emit("layers.2.mlp", 0.0f, 0.90f + 0.01f * float(i % 3), -0.1f, false);
    emit("layers.2.mlp", 0.0f, 9.0f, -0.1f, false);
    const uint64_t wh2 = ring.write_head();
    tt::AnomalyDetector detector; // default thresholds, as the TUI uses them
    int mlp_packets = 0, baseline_flagged = 0;
    bool found_outlier = false, producer_flagged = false;
    tt::PacketPayload p{};
    for (uint64_t i = ring.oldest(); i < wh2; i++) {
        if (!ring.read(i, p)) continue;
        const uint32_t bits = detector.observe(p);
        if (tt::layer_name_of(p) != "layers.2.mlp") continue;
        ++mlp_packets;
        if ((p.anomaly_mask & TTRC_ANOM_ABSMAX_Z) != 0) producer_flagged = true;
        if (p.abs_max > 6.0f) {
            found_outlier = (bits & TTRC_ANOM_ABSMAX_Z) != 0;
        } else if ((bits & TTRC_ANOM_ABSMAX_Z) != 0) {
            ++baseline_flagged;
        }
    }
    CHECK(mlp_packets == 13, "12 baseline packets and one spike of layers.2.mlp in the ring");
    CHECK(found_outlier, "OutlierMax flagged for a 9.0 spike over a 0.9 baseline (adaptive ABSMAX_Z, M4)");
    CHECK(baseline_flagged == 0, "no OutlierMax on the baseline packets");
    CHECK(!producer_flagged, "the hook applies no fixed |x| > 6.0 rule any more (M4)");

    emit("layers.2.norm", 0.5f, 1.0f, -1.0f, false, /*cuda=*/false);
    const uint64_t wh3 = ring.write_head();
    // H4: the v1 assertion here required a normal CPU LayerNorm to be flagged OOMFallback,
    // i.e. it asserted the bug. A healthy CPU layer must carry no anomaly, and nothing in
    // this run may be flagged OOMFallback because no producer opted into that flag.
    bool norm_seen = false, norm_clean = true, any_oom = false;
    for (uint64_t i = ring.oldest(); i < wh3; i++) {
        if (!ring.read(i, p)) continue;
        if (p.anomaly_mask & TTRC_ANOM_OOM_FALLBACK) any_oom = true;
        if (tt::layer_name_of(p) == "layers.2.norm") {
            norm_seen = true;
            if (p.anomaly_mask != 0 || p.device_kind != TTRC_DEV_CPU) norm_clean = false;
        }
    }
    CHECK(norm_seen, "CPU LayerNorm packet published");
    CHECK(norm_clean, "normal CPU LayerNorm carries AnomalyFlag::None");
    CHECK(!any_oom, "OOMFallback never inferred from the CPU device");

    const uint32_t capacity = ttrc_session_capacity();
    for (uint32_t i = 0; i < capacity + 10; i++) {
        char name[64];
        std::snprintf(name, sizeof(name), "layers.%u.mlp", i);
        emit(name, 0.1f, 0.5f, -0.5f, false);
    }
    const uint64_t wh4 = ring.write_head();
    CHECK(wh4 > capacity, "write_head exceeds capacity (wrap-around works)");

    tt::PacketPayload newest{};
    CHECK(ring.read(wh4 - 1, newest) && newest.packet_id > 0, "newest packet has non-zero id");

    bool kind_ok = false;
    for (uint64_t i = ring.oldest(); i < wh4; i++) {
        if (ring.read(i, p) && p.layer_kind == TTRC_KIND_MLP) {
            kind_ok = true;
            break;
        }
    }
    CHECK(kind_ok, "LayerKind::MLP correctly inferred from name");
    return true;
}

// =========================================================================================
// P1.2: ShmReader / RingCursor
// =========================================================================================
namespace {

std::string unique_name(const char* tag) {
    char b[64];
    std::snprintf(b, sizeof b, "/tt_test_%d_%s", int(getpid()), tag);
    return b;
}

ttrc_session_config config_for(const std::string& name, uint32_t capacity) {
    ttrc_session_config c{};
    c.struct_size = sizeof c;
    c.abi_version = TTRC_ABI_VERSION;
    c.capacity = capacity;
    c.shm_name = name.empty() ? nullptr : name.c_str();
    return c;
}

// Sketch packets carry a self-checking pattern keyed by `numel`, so any torn or mixed read
// is detectable by the consumer.
float pattern(uint64_t key, uint32_t j) { return float((key * 7 + j) & 0xFFFFFFu); }

int publish_sketch(uint64_t key, uint32_t count) {
    float vals[256];
    for (uint32_t j = 0; j < count && j < 256; ++j) vals[j] = pattern(key, j);
    ttrc_sketch sk{};
    sk.struct_size = sizeof sk;
    sk.abi_version = TTRC_ABI_VERSION;
    sk.name = "burst.sketch";
    sk.layer_index = TTRC_LAYER_INDEX_AUTO;
    sk.phase = TTRC_PHASE_CURRENT;
    sk.token_index = TTRC_TOKEN_CURRENT;
    sk.values = vals;
    sk.count = count;
    sk.dtype = TTRC_DTYPE_F32;
    sk.stride = 1;
    sk.numel = key;
    return ttrc_publish_sketch(&sk);
}

bool sketch_ok(const tt::PacketPayload& p, uint32_t count) {
    if (p.packet_type != TTRC_PKT_ACTIVATION_SKETCH || p.data_count != count) return false;
    for (uint32_t j = 0; j < count; ++j) {
        if (p.data[j] != pattern(p.numel, j)) return false;
    }
    return true;
}

int run_child(const char* mode, const std::string& name, const char* arg) {
    const pid_t pid = fork();
    if (pid == 0) {
        execl("/proc/self/exe", "test_ring", "--child", mode, name.c_str(), arg,
              static_cast<char*>(nullptr));
        _exit(127);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

int child_main(const std::string& mode, const std::string& name, const std::string& arg) {
    if (mode == "crash") { // publish, then die without any cleanup (stale ring)
        auto cfg = config_for(name, 64);
        if (ttrc_session_open(&cfg) != TTRC_OK) return 2;
        const int count = std::atoi(arg.c_str());
        for (int i = 0; i < count; ++i) publish_sketch(uint64_t(i), 16);
        _exit(0);
    }
    if (mode == "crash-fork") { // publish, fork a child that outlives us, then die (stale ring)
        // arg = "count:release_fd:report_fd": the forked child waits for EOF on release_fd;
        // its pid is reported on report_fd.
        int count = 0, release_fd = -1, report_fd = -1;
        if (std::sscanf(arg.c_str(), "%d:%d:%d", &count, &release_fd, &report_fd) != 3) return 3;
        auto cfg = config_for(name, 64);
        if (ttrc_session_open(&cfg) != TTRC_OK) return 2;
        for (int i = 0; i < count; ++i) publish_sketch(uint64_t(i), 16);
        const pid_t worker = fork(); // inherits the mapping of the ring, as a forked worker does
        if (worker < 0) return 4;
        if (worker == 0) {
            char c = 0;
            while (read(release_fd, &c, 1) < 0 && errno == EINTR) {
            }
            _exit(0);
        }
        const int32_t pid = int32_t(worker);
        if (write(report_fd, &pid, sizeof pid) != ssize_t(sizeof pid)) return 5;
        _exit(0);
    }
    return 64;
}

void test_sanitize() {
    std::printf("\n[sanitize (M1)]\n");
    tt::PacketPayload p{};
    p.packet_type = TTRC_PKT_LAYER_STATS;
    std::strcpy(p.layer_name, "layers.0.mlp");
    tt::SanitizeResult r = tt::sanitize_packet(p);
    CHECK(r.usable && r.fixes == 0, "well-formed packet passes untouched");

    tt::PacketPayload h;
    std::memset(&h, 0x7F, sizeof h); // hostile: every byte 0x7F
    h.packet_type = TTRC_PKT_LAYER_STATS;
    r = tt::sanitize_packet(h);
    CHECK(r.usable && h.shape_ndim == 8 && h.attn_rows == 32 && h.attn_cols == 32, "ndim and tile dims clamped");
    CHECK(h.layer_name[95] == '\0' && h.extra_tag[31] == '\0' && std::strlen(h.layer_name) == 95,
          "unterminated strings force-terminated");
    CHECK(h.data_count == 1024 && h.layer_kind == TTRC_KIND_UNKNOWN && h.phase == TTRC_PHASE_UNKNOWN &&
              h.device_kind == TTRC_DEV_OTHER,
          "data_count and enums clamped");
    CHECK((h.anomaly_mask & ~TTRC_ANOM_ALL_MASK) == 0 && (h.stats_valid & ~TTRC_STATS_ALL_MASK) == 0 &&
              h.attn_head_idx < h.attn_total_heads,
          "unknown mask bits stripped, head index bounded");
    CHECK(h.layer_index == -1 && h.depth == 255, "absurd layer index and depth clamped");
    h.packet_type = 9;
    CHECK(!tt::sanitize_packet(h).usable, "unknown packet type rejected");

    tt::PacketPayload m{};
    m.packet_type = TTRC_PKT_SESSION_META;
    m.data_count = 4096;
    CHECK(tt::sanitize_packet(m).fixes == 0, "4096-byte manifest allowed in SessionMeta");
    m.data_count = 5000;
    CHECK(tt::sanitize_packet(m).fixes == tt::kFixDataCount && m.data_count == 4096, "oversized manifest clamped");
    tt::PacketPayload t{};
    t.packet_type = TTRC_PKT_ATTN_HEAD;
    t.attn_rows = 4;
    t.stats_valid = TTRC_STATS_ATTN_TILE;
    tt::sanitize_packet(t);
    CHECK(t.attn_rows == 0 && (t.stats_valid & TTRC_STATS_ATTN_TILE) == 0, "half-empty tile removed");
}

// [TSan-visible] writers and readers share one in-process mapping, so ThreadSanitizer checks
// the seqlock itself (all racing accesses must be atomic word operations).
void fill_pattern(tt::PacketPayload& p, uint64_t w, uint64_t epoch) {
    p = tt::PacketPayload{};
    p.packet_id = w + 1;
    p.producer_epoch = epoch;
    p.packet_type = TTRC_PKT_LAYER_STATS;
    p.numel = w;
    p.token_index = w * 7 + 3;
    for (uint32_t j = 0; j < tt::kDataElems; ++j) p.data[j] = float((w + j) & 0xFFFFFu);
    std::snprintf(p.layer_name, sizeof p.layer_name, "stress.%llu", static_cast<unsigned long long>(w));
}

bool pattern_ok(const tt::PacketPayload& p) {
    const uint64_t w = p.packet_id - 1;
    if (p.numel != w || p.token_index != w * 7 + 3) return false;
    for (uint32_t j = 0; j < tt::kDataElems; ++j) {
        if (p.data[j] != float((w + j) & 0xFFFFFu)) return false;
    }
    char expect[40];
    std::snprintf(expect, sizeof expect, "stress.%llu", static_cast<unsigned long long>(w));
    return std::strcmp(p.layer_name, expect) == 0;
}

void test_inprocess_seqlock() {
    std::printf("\n[seqlock stress on one mapping: 2 writers + a fast and a slow reader]\n");
    constexpr uint32_t cap = 32;
    constexpr uint64_t kPerWriter = 6000;
    constexpr uint64_t epoch = 0xfeedfaceull;
    const size_t bytes = tt::kHeaderSize + size_t(cap) * tt::kSlotStride; // multiple of 64
    void* mem = std::aligned_alloc(64, bytes);
    std::memset(mem, 0, bytes);
    auto* hdr = new (mem) tt::RingHeader{};
    auto* slots = reinterpret_cast<tt::Slot*>(static_cast<char*>(mem) + tt::kHeaderSize);
    for (uint32_t i = 0; i < cap; ++i) {
        tt::Slot* s = new (&slots[i]) tt::Slot;
        s->seq.store(0, std::memory_order_relaxed);
    }
    hdr->capacity = cap;
    hdr->producer_epoch = epoch;
    hdr->write_head.store(0, std::memory_order_relaxed);
    hdr->header_state.store(TTRC_STATE_READY, std::memory_order_release);

    struct Result {
        bool slow = false; // small batches + pauses: gets lapped, exercising Lapped / Retry
        tt::ReaderStats st;
        uint64_t read = 0, bad = 0, order_bad = 0, start = 0, end = 0;
    };
    Result res[2];
    res[1].slow = true;
    std::mutex write_mutex;
    std::atomic<int> writers_left{2};
    auto reader_fn = [&](Result& R) {
        tt::RingCursor c;
        c.reset(hdr, slots, cap, epoch, false);
        R.start = c.read_head();
        std::vector<tt::PacketPayload> buf;
        uint64_t last = 0;
        for (;;) {
            const bool fin = writers_left.load(std::memory_order_acquire) == 0;
            buf.clear();
            c.drain(buf, R.slow ? 4 : 64, R.st, tt::monotonic_ns(), 64, 1000000000ull);
            for (const auto& p : buf) {
                if (!pattern_ok(p)) ++R.bad;
                if (p.packet_id <= last) ++R.order_bad;
                last = p.packet_id;
                ++R.read;
            }
            if (fin && c.caught_up() && buf.empty()) {
                R.end = c.read_head();
                break;
            }
            if (R.slow) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            else if (buf.empty()) std::this_thread::yield();
        }
    };
    auto writer_fn = [&] {
        tt::PacketPayload p{};
        for (uint64_t i = 0; i < kPerWriter; ++i) {
            std::lock_guard<std::mutex> lk(write_mutex);
            const uint64_t w = hdr->write_head.load(std::memory_order_relaxed);
            fill_pattern(p, w, epoch);
            tt::seqlock_write(*hdr, slots, cap, p);
        }
        writers_left.fetch_sub(1, std::memory_order_release);
    };
    std::thread r0(reader_fn, std::ref(res[0])), r1(reader_fn, std::ref(res[1]));
    std::thread w0(writer_fn), w1(writer_fn);
    w0.join();
    w1.join();
    r0.join();
    r1.join();
    const uint64_t total = 2 * kPerWriter;
    for (const Result& R : res) {
        std::printf("    %s reader: read=%llu dropped=%llu retries=%llu\n", R.slow ? "slow" : "fast",
                    static_cast<unsigned long long>(R.st.packets_read),
                    static_cast<unsigned long long>(R.st.dropped_packets),
                    static_cast<unsigned long long>(R.st.retries));
        CHECK(R.bad == 0 && R.st.corrupt_packets == 0 && R.read == R.st.packets_read && R.read > 0,
              "no torn or mixed-lap read is ever accepted");
        CHECK(R.order_bad == 0, "packet ids strictly increasing");
        CHECK(R.end == total && R.st.packets_read + R.st.dropped_packets == total - R.start,
              "read + dropped == written (exact accounting)");
    }
    hdr->~RingHeader();
    std::free(mem);
}

void test_shm_burst() {
    std::printf("\n[ShmReader: 4 producer threads + concurrent reader]\n");
    const std::string name = unique_name("burst");
    auto cfg = config_for(name, 256);
    CHECK(ttrc_session_open(&cfg) == TTRC_OK, "burst session open (capacity 256)");
    tt::ReaderOptions o;
    o.name = name;
    tt::ShmReader reader(o);
    std::vector<tt::PacketPayload> pkts;
    reader.poll(pkts);
    CHECK(reader.state() == tt::ReaderState::Attached && reader.generation() == 1 && reader.capacity() == 256,
          "reader attached before the burst");
    bool listed = false;
    for (const tt::SessionInfo& s : tt::list_sessions()) {
        if (s.name == name) {
            listed = s.writer_alive && s.error.empty() && s.producer_pid == int32_t(getpid()) &&
                     s.capacity == 256 && s.state == TTRC_STATE_READY;
        }
    }
    CHECK(listed, "list_sessions: live, valid, own pid");

    constexpr uint64_t kThreads = 4, kPer = 5000;
    constexpr uint32_t kCount = 64;
    std::atomic<bool> done{false};
    uint64_t read = 0, bad = 0, order_bad = 0;
    std::thread rd([&] {
        std::vector<tt::PacketPayload> buf;
        int64_t last[kThreads] = {-1, -1, -1, -1};
        for (;;) {
            const bool fin = done.load(std::memory_order_acquire);
            buf.clear();
            reader.poll(buf, 4096);
            for (const auto& p : buf) {
                const uint64_t t = p.numel / kPer, i = p.numel % kPer;
                if (!sketch_ok(p, kCount) || t >= kThreads) {
                    ++bad;
                    continue;
                }
                if (int64_t(i) <= last[t]) ++order_bad;
                last[t] = int64_t(i);
                ++read;
            }
            if (fin && buf.empty() && reader.read_head() >= reader.write_head()) break;
            if (buf.empty()) std::this_thread::yield();
        }
    });
    std::vector<std::thread> producers;
    for (uint64_t t = 0; t < kThreads; ++t) {
        producers.emplace_back([t] {
            for (uint64_t i = 0; i < kPer; ++i) publish_sketch(t * kPer + i, kCount);
        });
    }
    for (auto& th : producers) th.join();
    done.store(true, std::memory_order_release);
    rd.join();
    const tt::ReaderStats& st = reader.stats();
    std::printf("    read=%llu dropped=%llu retries=%llu\n", static_cast<unsigned long long>(st.packets_read),
                static_cast<unsigned long long>(st.dropped_packets), static_cast<unsigned long long>(st.retries));
    CHECK(bad == 0 && st.corrupt_packets == 0, "no torn or corrupt packet across mappings");
    CHECK(order_bad == 0, "per-thread publish order preserved");
    CHECK(reader.write_head() == kThreads * kPer && st.packets_read + st.dropped_packets == kThreads * kPer,
          "read + dropped == published (exact accounting)");
    CHECK(read == st.packets_read && read > 0, "packets delivered to the consumer");
    ttrc_session_close();
}

void test_lap_and_tail() {
    std::printf("\n[lap / drop accounting + --from-tail]\n");
    const std::string name = unique_name("lap");
    auto cfg = config_for(name, 16);
    ttrc_session_open(&cfg);
    for (uint64_t i = 0; i < 5; ++i) publish_sketch(i, 8);
    tt::ReaderOptions o;
    o.name = name;
    tt::ShmReader a(o);
    std::vector<tt::PacketPayload> out;
    CHECK(a.poll(out) == 5 && out.size() == 5 && out[0].packet_id == 1, "attach drains the 5 packets already there");
    for (uint64_t i = 5; i < 53; ++i) publish_sketch(i, 8);
    out.clear();
    const size_t got = a.poll(out);
    CHECK(got == 16 && out.front().numel == 37 && out.back().numel == 52, "lapped reader resumes at the oldest slot");
    CHECK(a.stats().dropped_packets == 32 && a.stats().packets_read == 21 && a.stats().corrupt_packets == 0,
          "exactly 32 drops counted, nothing corrupt");
    out.clear();
    for (uint64_t i = 53; i < 63; ++i) publish_sketch(i, 8);
    CHECK(a.poll(out, 4) == 4 && a.poll(out, 100) == 6 && out.size() == 10, "max_packets bounds one poll");

    tt::ReaderOptions ot = o;
    ot.from_tail = true;
    tt::ShmReader b(ot);
    out.clear();
    CHECK(b.poll(out) == 0 && b.state() == tt::ReaderState::Attached && b.read_head() == 63,
          "--from-tail skips the backlog");
    publish_sketch(63, 8);
    publish_sketch(64, 8);
    out.clear();
    CHECK(b.poll(out) == 2 && out[0].numel == 63 && sketch_ok(out[1], 8), "--from-tail then streams new packets");
    ttrc_session_close();
}

void test_close_and_restart() {
    std::printf("\n[clean close -> drain + detach; restart -> re-attach with new epoch]\n");
    const std::string name = unique_name("restart");
    auto cfg = config_for(name, 64);
    ttrc_session_open(&cfg);
    for (uint64_t i = 0; i < 10; ++i) publish_sketch(i, 8);
    tt::ReaderOptions o;
    o.name = name;
    o.attach_retry_ns = 0;
    tt::ShmReader r(o);
    std::vector<tt::PacketPayload> out;
    CHECK(r.poll(out) == 10 && r.generation() == 1, "first session: 10 packets");
    const uint64_t e1 = r.epoch();
    for (uint64_t i = 10; i < 15; ++i) publish_sketch(i, 8);
    ttrc_session_close();
    out.clear();
    CHECK(r.poll(out) == 5 && r.state() == tt::ReaderState::Waiting, "CLOSING: last 5 packets drained, then detached");
    CHECK(r.status().find("closed") != std::string::npos, "status explains the clean close");
    out.clear();
    CHECK(r.poll(out) == 0 && r.state() == tt::ReaderState::Waiting, "no session: the reader waits");
    ttrc_session_open(&cfg);
    for (uint64_t i = 0; i < 7; ++i) publish_sketch(100 + i, 8);
    out.clear();
    CHECK(r.poll(out) == 7 && out[0].packet_id == 1 && r.generation() == 2 && r.stats().reattaches == 1,
          "restart: re-attached and read from the new session's start");
    CHECK(r.epoch() != e1 && r.epoch() == ttrc_session_epoch(), "new producer epoch picked up");
    ttrc_session_close();
}

void test_crash_and_takeover() {
    std::printf("\n[producer crash -> stale; takeover -> re-attach]\n");
    const std::string name = unique_name("crash");
    CHECK(run_child("crash", name, "20") == 0, "child producer published 20 packets and died");
    tt::ReaderOptions o;
    o.name = name;
    o.check_interval_ns = 0;
    o.attach_retry_ns = 0;
    tt::ShmReader r(o);
    std::vector<tt::PacketPayload> out;
    CHECK(r.poll(out) == 20 && sketch_ok(out[19], 16), "stale ring is still readable (20 packets)");
    const int32_t child_pid = r.producer_pid();
    const uint64_t e1 = r.epoch();
    out.clear();
    r.poll(out);
    CHECK(r.state() == tt::ReaderState::Stale && child_pid != int32_t(getpid()), "dead producer detected via flock");
    bool dead_listed = false;
    for (const tt::SessionInfo& s : tt::list_sessions()) {
        if (s.name == name) {
            dead_listed = !s.writer_alive && s.error.empty() && s.producer_pid == child_pid && s.write_head == 20;
        }
    }
    CHECK(dead_listed, "list_sessions reports it as not alive");
    auto cfg = config_for(name, 64);
    CHECK(ttrc_session_open(&cfg) == TTRC_OK, "a new producer takes the stale name over");
    for (uint64_t i = 0; i < 4; ++i) publish_sketch(500 + i, 8);
    out.clear();
    const size_t got = r.poll(out);
    CHECK(got == 4 && r.generation() == 2 && r.epoch() != e1 && r.state() == tt::ReaderState::Attached,
          "reader follows the inode flip to the new session");
    ttrc_session_close();
}

// A child forked by a producer (a data-loader worker, say) inherits its mapping of the ring. A
// flock lasts as long as its open file description, and a mapping holds one too, so the
// writer's lock must not sit on the description the ring is mapped through: else a crashed
// producer looks alive, and its name cannot be taken over, for as long as such a child runs.
void test_crash_with_forked_child() {
    std::printf("\n[producer crash while a child it forked still runs -> stale; takeover]\n");
    const std::string name = unique_name("crashfork");
    int release[2] = {-1, -1}; // the forked child exits on EOF of release[0]
    int report[2] = {-1, -1};  // the producer writes the forked child's pid to report[1]
    if (pipe2(release, O_CLOEXEC) != 0 || pipe2(report, O_CLOEXEC) != 0) {
        CHECK(false, "pipes to the forked child");
        return;
    }
    fcntl(release[0], F_SETFD, 0); // the two ends the producer uses survive its exec
    fcntl(report[1], F_SETFD, 0);
    char arg[64];
    std::snprintf(arg, sizeof arg, "20:%d:%d", release[0], report[1]);
    const int rc = run_child("crash-fork", name, arg);
    close(release[0]);
    close(report[1]);
    int32_t worker = 0;
    const bool got_pid =
        read(report[0], &worker, sizeof worker) == ssize_t(sizeof worker) && worker > 0;
    close(report[0]);
    CHECK(rc == 0 && got_pid, "child producer published 20 packets, forked a child and died");
    CHECK(got_pid && kill(pid_t(worker), 0) == 0,
          "the child it forked still runs, mapping the ring");
    tt::ReaderOptions o;
    o.name = name;
    o.check_interval_ns = 0;
    o.attach_retry_ns = 0;
    tt::ShmReader r(o);
    std::vector<tt::PacketPayload> out;
    CHECK(r.poll(out) == 20 && sketch_ok(out[19], 16), "stale ring is still readable (20 packets)");
    out.clear();
    r.poll(out);
    CHECK(r.state() == tt::ReaderState::Stale,
          "dead producer detected via flock, its child still running");
    bool dead_listed = false;
    for (const tt::SessionInfo& s : tt::list_sessions()) {
        if (s.name == name) dead_listed = !s.writer_alive && s.error.empty() && s.write_head == 20;
    }
    CHECK(dead_listed, "list_sessions reports it as not alive");
    auto cfg = config_for(name, 64);
    CHECK(ttrc_session_open(&cfg) == TTRC_OK,
          "a new producer takes the name over while that child runs");
    ttrc_session_close();
    close(release[1]); // EOF: the forked child exits
}

void test_hostile_segments() {
    std::printf("\n[hostile segments are rejected before any slot is touched]\n");
    struct Case {
        const char* tag;
        int mutation;
        int64_t size_delta; // INT64_MIN: empty; -1: 100 bytes; -2: one byte short; 0: exact
        const char* expect;
    };
    const Case cases[] = {
        {"empty", 0, INT64_MIN, "smaller than the ring header"},
        {"tiny", 0, -1, "smaller than the ring header"},
        {"magic", 1, 0, "bad magic"},
        {"abi", 2, 0, "unsupported ABI"},
        {"payload", 3, 0, "payload size"},
        {"stride", 4, 0, "slot stride"},
        {"capacity", 5, 0, "power of two"},
        {"huge", 6, 0, "truncated"},
        {"oneshort", 0, -2, "truncated"},
        {"init", 7, 0, "initializing"},
    };
    const uint64_t exact = uint64_t(tt::kHeaderSize) + 16ull * tt::kSlotStride;
    for (const Case& c : cases) {
        const std::string name = unique_name(c.tag);
        const int fd = shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
        uint64_t size = exact;
        if (c.size_delta == INT64_MIN) size = 0;
        else if (c.size_delta == -1) size = 100;
        else if (c.size_delta == -2) size = exact - 1;
        bool made = fd >= 0 && ftruncate(fd, off_t(size)) == 0;
        if (made && size >= tt::kHeaderSize) {
            alignas(64) unsigned char buf[tt::kHeaderSize] = {};
            auto* h = new (buf) tt::RingHeader{};
            h->magic = tt::kMagic;
            h->abi_version = tt::kAbiVersion;
            h->header_size = tt::kHeaderSize;
            h->payload_size = tt::kPayloadSize;
            h->slot_stride = tt::kSlotStride;
            h->capacity = 16;
            h->header_state.store(TTRC_STATE_READY, std::memory_order_relaxed);
            switch (c.mutation) {
            case 1: h->magic = 0xdeadbeefu; break;
            case 2: h->abi_version = 1; break;
            case 3: h->payload_size = 4284; break;
            case 4: h->slot_stride = 4288; break;
            case 5: h->capacity = 1000; break;
            case 6: h->capacity = 1u << 20; break;
            case 7: h->header_state.store(TTRC_STATE_INIT, std::memory_order_relaxed); break;
            default: break;
            }
            made = pwrite(fd, buf, sizeof buf, 0) == ssize_t(sizeof buf);
            h->~RingHeader();
        }
        if (fd >= 0) close(fd);
        tt::ReaderOptions o;
        o.name = name;
        o.attach_retry_ns = 0;
        tt::ShmReader r(o);
        std::vector<tt::PacketPayload> out;
        r.poll(out);
        r.poll(out);
        char msg[200];
        std::snprintf(msg, sizeof msg, "'%s' rejected: %s", c.tag, r.status().c_str());
        CHECK(made && out.empty() && r.state() == tt::ReaderState::Waiting && r.generation() == 0 &&
                  r.status().find(c.expect) != std::string::npos,
              msg);
        shm_unlink(name.c_str());
    }
}

void test_live_fuzz() {
    std::printf("\n[live corruption fuzz: scribbling over a ring while it is read]\n");
    const std::string name = unique_name("fuzz");
    auto cfg = config_for(name, 64);
    ttrc_session_open(&cfg);
    tt::ReaderOptions o;
    o.name = name;
    o.stuck_timeout_ns = 0;
    tt::ShmReader r(o);
    std::vector<tt::PacketPayload> out;
    publish_sketch(1, 8);
    r.poll(out);
    const int fd = shm_open(name.c_str(), O_RDWR | O_CLOEXEC, 0);
    struct stat st{};
    fstat(fd, &st);
    void* m = mmap(nullptr, size_t(st.st_size), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    CHECK(r.state() == tt::ReaderState::Attached && m != MAP_FAILED, "attacker maps the live ring read-write");
    if (m == MAP_FAILED) return;
    auto* hdr = static_cast<tt::RingHeader*>(m);
    auto* slots = reinterpret_cast<tt::Slot*>(static_cast<char*>(m) + tt::kHeaderSize);
    std::mt19937_64 rng(0x5eedull);
    uint64_t returned = 0, invariant_bad = 0;
    auto check = [&](const std::vector<tt::PacketPayload>& v) {
        for (const auto& p : v) {
            ++returned;
            const uint32_t max_count = p.packet_type == TTRC_PKT_SESSION_META ? 4096u : 1024u;
            const bool ok = p.packet_type < TTRC_PKT_COUNT && p.shape_ndim <= 8 && p.attn_rows <= 32 &&
                            p.attn_cols <= 32 && std::memchr(p.layer_name, 0, sizeof p.layer_name) != nullptr &&
                            std::memchr(p.extra_tag, 0, sizeof p.extra_tag) != nullptr &&
                            p.data_count <= max_count && p.layer_kind < TTRC_KIND_COUNT &&
                            p.phase <= TTRC_PHASE_DECODE && p.device_kind <= TTRC_DEV_OTHER &&
                            (p.anomaly_mask & ~TTRC_ANOM_ALL_MASK) == 0 &&
                            (p.stats_valid & ~TTRC_STATS_ALL_MASK) == 0 && p.producer_epoch == r.epoch();
            if (!ok) ++invariant_bad;
        }
    };
    const float tile[4] = {0.9f, 0.1f, 0.2f, 0.8f};
    for (int iter = 0; iter < 2500; ++iter) {
        const int n = 1 + int(rng() % 3);
        for (int k = 0; k < n; ++k) {
            if (k == 0) {
                ttrc_layer_stats s{};
                s.struct_size = sizeof s;
                s.abi_version = TTRC_ABI_VERSION;
                s.name = "layers.3.self_attn";
                s.layer_index = TTRC_LAYER_INDEX_AUTO;
                s.layer_kind = TTRC_KIND_AUTO;
                s.phase = TTRC_PHASE_CURRENT;
                s.token_index = TTRC_TOKEN_CURRENT;
                s.attn = tile;
                s.attn_rows = 2;
                s.attn_cols = 2;
                s.attn_row_stride = 2;
                ttrc_publish_layer_stats(&s);
            } else {
                publish_sketch(uint64_t(iter), 16);
            }
        }
        const int ops = iter < 2000 ? 4 : 7; // the last 500 iterations also corrupt write_head
        const uint64_t victim = rng() % 64;
        switch (int(rng() % uint64_t(ops))) {
        case 0: slots[victim].seq.store(rng(), std::memory_order_relaxed); break;
        case 1: __atomic_store_n(&slots[victim].words[rng() % tt::kPayloadWords], rng(), __ATOMIC_RELAXED); break;
        case 2: // the small-field / string region: dims, enums, names
            __atomic_store_n(&slots[victim].words[27 + rng() % 18], rng(), __ATOMIC_RELAXED);
            break;
        case 3: hdr->capacity = uint32_t(rng()); break; // attach-time field: readers keep their copy
        case 4: hdr->write_head.fetch_add(rng() % 300, std::memory_order_relaxed); break;
        case 5: hdr->write_head.store(rng(), std::memory_order_relaxed); break;
        default: hdr->write_head.fetch_sub(rng() % 50, std::memory_order_relaxed); break;
        }
        out.clear();
        r.poll(out, 1024);
        check(out);
        if (iter == 1999) {
            CHECK(returned > 0 && r.stats().corrupt_packets > 0, "slot corruption detected and counted");
            CHECK(invariant_bad == 0, "every packet returned under slot corruption is within sanitized bounds");
            CHECK(r.state() == tt::ReaderState::Attached, "reader stays attached through slot corruption");
        }
    }
    std::printf("    returned=%llu corrupt=%llu sanitized=%llu\n", static_cast<unsigned long long>(returned),
                static_cast<unsigned long long>(r.stats().corrupt_packets),
                static_cast<unsigned long long>(r.stats().sanitized_packets));
    CHECK(invariant_bad == 0, "write_head corruption: still no out-of-bounds packet, no crash");
    munmap(m, size_t(st.st_size));
    close(fd);
    ttrc_session_close();
}

void test_auto_discovery() {
    std::printf("\n[auto discovery: newest live session]\n");
    unsetenv("TENSORTRACE_SHM_NAME");
    auto cfg = config_for("", 16);
    ttrc_session_open(&cfg);
    char nm[TTRC_MAX_SHM_NAME + 1] = {};
    ttrc_session_name(nm, sizeof nm);
    for (uint64_t i = 0; i < 3; ++i) publish_sketch(i, 8);
    tt::ShmReader r;
    std::vector<tt::PacketPayload> out;
    r.poll(out);
    CHECK(r.auto_discovery() && r.session_name() == nm && out.size() == 3, "auto mode attaches to the live session");
    ttrc_session_close();
    out.clear();
    r.poll(out);
    CHECK(r.state() == tt::ReaderState::Waiting, "and detaches when it closes");
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 5 && std::strcmp(argv[1], "--child") == 0) return child_main(argv[2], argv[3], argv[4]);
    std::printf("\n=== ring buffer tests (protocol v2) ===\n");
    if (!v1_port_checks()) return 1;
    ttrc_session_close(); // the v1 section used the lazily opened default session
    test_sanitize();
    test_inprocess_seqlock();
    test_shm_burst();
    test_lap_and_tail();
    test_close_and_restart();
    test_crash_and_takeover();
    test_crash_with_forked_child();
    test_hostile_segments();
    test_live_fuzz();
    test_auto_discovery();
    std::printf("\n=== %d passed  %d failed ===\n\n", pass, fail);
    return fail == 0 ? 0 : 1;
}
