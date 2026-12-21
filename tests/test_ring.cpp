#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
#include <cassert>
#include <string>

#include "shm_protocol.hpp"

extern "C" {
    void llm_hook_layer_begin(const char*);
    void llm_hook_layer_end(const char*, int64_t*, int, int, int, int,
                            const float*, size_t, const float*, int, int);
}

static int pass = 0, fail = 0;
#define CHECK(cond, msg) do { \
    if(cond){printf("  PASS  %s\n",msg);pass++;} \
    else{printf("  FAIL  %s\n",msg);fail++;} \
} while(0)

static RingBuffer* open_ring() {
    int fd = shm_open(SHM_NAME, O_RDWR, 0666);
    if (fd < 0) return nullptr;
    void* p = mmap(nullptr, shm_total_size(), PROT_READ|PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    return (p == MAP_FAILED) ? nullptr : (RingBuffer*)p;
}

static void emit(const char* name, float mean, float mx, float mn, bool attn) {
    int64_t shape[4] = {1, 32, 128, 128};
    float data[8] = {mean, mx, mn, mean, mx, mn, mean, mx};
    static float abuf[4] = {0.9f, 0.1f, 0.1f, 0.9f};
    llm_hook_layer_begin(name);
    llm_hook_layer_end(name, shape, 4, 1, 1, 0, data, 8,
                       attn ? abuf : nullptr, attn ? 2 : 0, attn ? 2 : 0);
}

int main() {
    printf("\n=== ring buffer tests ===\n\n");

    emit("layers.0.self_attn",  0.5f,  1.2f, -0.3f, true);
    emit("layers.0.mlp",        0.1f,  0.9f, -0.8f, false);
    emit("layers.1.self_attn",  0.4f,  1.1f, -0.2f, true);
    emit("layers.1.mlp",        0.2f,  0.7f, -0.6f, false);
    emit("embed_tokens",        0.0f,  0.3f,  0.0f, false);
    emit("layers.0.input_layernorm", 1.0f, 2.0f, -1.0f, false);
    usleep(50000);

    RingBuffer* ring = open_ring();
    CHECK(ring != nullptr, "shm_open succeeds after hook writes");

    if (!ring) { printf("\ncannot open shm\n"); return 1; }

    uint64_t wh = ring->write_head.load();
    CHECK(wh >= 6, "write_head >= 6 after 6 emissions");

    LayerPacket& p0 = ring->slots[0];
    CHECK(p0.timestamp_ns > 0,  "timestamp_ns is non-zero");
    CHECK(p0.ndim == 4,          "ndim == 4");
    CHECK(p0.shape[0] == 1,      "shape[0] == 1");
    CHECK(p0.shape[1] == 32,     "shape[1] == 32");
    CHECK(p0.latency_ns > 0,     "latency_ns is non-zero");

    bool found_attn = false;
    for (uint64_t i=0; i<wh; i++) {
        if (ring->slots[i%RING_CAPACITY].has_attn) { found_attn=true; break; }
    }
    CHECK(found_attn, "at least one packet has attention data");

    for (uint64_t i=0; i<wh; i++) {
        LayerPacket& p = ring->slots[i%RING_CAPACITY];
        if (p.has_attn) {
            CHECK(p.attn_rows == 2 && p.attn_cols == 2, "attn matrix is 2x2");
            CHECK(p.attn[0] > 0.8f, "attn[0][0] near 0.9");
            break;
        }
    }

    emit("layers.2.mlp", 0.0f, 9.0f, -0.1f, false);
    usleep(20000);
    ring = open_ring();
    uint64_t wh2 = ring->write_head.load();
    bool found_outlier = false;
    for (uint64_t i=0; i<wh2; i++)
        if (ring->slots[i%RING_CAPACITY].anomaly == AnomalyFlag::OutlierMax) { found_outlier=true; break; }
    CHECK(found_outlier, "OutlierMax flagged when max > 6.0");

    {
        int64_t shape[4]={1,32,128,128};
        float data[4]={0.5f,1.0f,-1.0f,0.5f};
        llm_hook_layer_begin("layers.2.norm");
        llm_hook_layer_end("layers.2.norm", shape, 4, 0, 0, 0, data, 4, nullptr, 0, 0);
    }
    usleep(20000);
    ring = open_ring();
    uint64_t wh3 = ring->write_head.load();
    // H4: the v1 assertion here required a normal CPU LayerNorm to be flagged OOMFallback,
    // i.e. it asserted the bug. A healthy CPU layer must carry no anomaly, and nothing in
    // this run may be flagged OOMFallback because no producer opted into that flag.
    bool norm_seen = false, norm_clean = true, any_oom = false;
    for (uint64_t i=0; i<wh3; i++) {
        const LayerPacket& pp = ring->slots[i%RING_CAPACITY];
        if (pp.anomaly == AnomalyFlag::OOMFallback) any_oom = true;
        if (strcmp(pp.layer_name, "layers.2.norm") == 0) {
            norm_seen = true;
            if (pp.anomaly != AnomalyFlag::None) norm_clean = false;
        }
    }
    CHECK(norm_seen, "CPU LayerNorm packet published");
    CHECK(norm_clean, "normal CPU LayerNorm carries AnomalyFlag::None");
    CHECK(!any_oom, "OOMFallback never inferred from the CPU device");

    for (size_t i=0; i<RING_CAPACITY+10; i++) {
        char name[64]; snprintf(name, sizeof(name), "layers.%zu.mlp", i);
        int64_t shape[4]={1,32,128,128};
        float data[4]={0.1f,0.5f,-0.5f,0.1f};
        llm_hook_layer_begin(name);
        llm_hook_layer_end(name, shape, 4, 1, 1, 0, data, 4, nullptr, 0, 0);
    }
    usleep(50000);
    ring = open_ring();
    uint64_t wh4 = ring->write_head.load();
    CHECK(wh4 > RING_CAPACITY, "write_head exceeds capacity (wrap-around works)");

    LayerPacket& newest = ring->slots[(wh4-1) % RING_CAPACITY];
    CHECK(newest.packet_id > 0, "newest packet has non-zero id");

    bool kind_ok = false;
    for (uint64_t i=0; i<wh4; i++) {
        LayerPacket& pp = ring->slots[i%RING_CAPACITY];
        if (pp.kind == LayerKind::MLP) { kind_ok=true; break; }
    }
    CHECK(kind_ok, "LayerKind::MLP correctly inferred from name");

    munmap(ring, shm_total_size());
    printf("\n=== %d passed  %d failed ===\n\n", pass, fail);
    return fail > 0 ? 1 : 0;
}
