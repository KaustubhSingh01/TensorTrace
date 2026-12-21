// Ring transport tests, ported from the v1 layout to protocol v2. Every v1 check is kept with
// the same intent and message (the buggy OOMFallback assertion was replaced in P0.3, audit H4).
// P1.2 extends this file with ShmReader-based burst / lap / epoch / corrupt-segment tests.
#include "tensortrace/c_api.h"
#include "tensortrace/protocol.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>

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

int main() {
    std::printf("\n=== ring buffer tests (protocol v2) ===\n\n");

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
        return 1;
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

    // v1 fixed |x| > 6.0 rule (audit M4), kept as an interim guard in ttrc_layer_end until the
    // adaptive detector replaces it in P3.1.
    emit("layers.2.mlp", 0.0f, 9.0f, -0.1f, false);
    const uint64_t wh2 = ring.write_head();
    bool found_outlier = false;
    tt::PacketPayload p{};
    for (uint64_t i = ring.oldest(); i < wh2; i++) {
        if (ring.read(i, p) && tt::layer_name_of(p) == "layers.2.mlp" &&
            (p.anomaly_mask & TTRC_ANOM_ABSMAX_Z)) {
            found_outlier = true;
            break;
        }
    }
    CHECK(found_outlier, "OutlierMax flagged when max > 6.0");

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

    std::printf("\n=== %d passed  %d failed ===\n\n", pass, fail);
    return fail == 0 ? 0 : 1;
}
