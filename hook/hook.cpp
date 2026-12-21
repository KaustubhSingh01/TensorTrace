#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <ctime>
#include <atomic>
#include <string>
#include <unordered_map>
#include <mutex>

#include "shm_protocol.hpp"

static RingBuffer*           g_ring   = nullptr;
static int                   g_shm_fd = -1;
static std::atomic<uint64_t> g_pkt_id {0};
static std::mutex            g_mu;
static std::unordered_map<std::string, uint64_t> g_start_ns;

static uint64_t mono_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void shm_init() {
    int fd = shm_open(SHM_NAME, O_CREAT | O_RDWR, 0666);
    if (fd < 0) { perror("[tensortrace-hook] shm_open"); return; }
    if (ftruncate(fd, (off_t)shm_total_size()) < 0) {
        perror("[tensortrace-hook] ftruncate"); close(fd); return;
    }
    void* ptr = mmap(nullptr, shm_total_size(), PROT_READ|PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) { perror("[tensortrace-hook] mmap"); close(fd); return; }
    g_ring   = new(ptr) RingBuffer{};
    g_shm_fd = fd;
}

static void shm_fini() {
    if (g_ring)        { munmap(g_ring, shm_total_size()); g_ring = nullptr; }
    if (g_shm_fd >= 0) { close(g_shm_fd); shm_unlink(SHM_NAME); g_shm_fd = -1; }
}

static LayerKind infer_kind(const std::string& n) {
    if (n.find("embed")     != std::string::npos) return LayerKind::Embedding;
    if (n.find("self_attn") != std::string::npos) return LayerKind::Attention;
    if (n.find("attn")      != std::string::npos) return LayerKind::Attention;
    if (n.find("mlp")       != std::string::npos) return LayerKind::MLP;
    if (n.find("norm")      != std::string::npos) return LayerKind::LayerNorm;
    if (n.find("linear")    != std::string::npos) return LayerKind::Linear;
    if (n.find("act")       != std::string::npos) return LayerKind::Activation;
    if (n.find("silu")      != std::string::npos) return LayerKind::Activation;
    if (n.find("gelu")      != std::string::npos) return LayerKind::Activation;
    return LayerKind::Unknown;
}

static void compute_stats(const float* data, size_t n,
                           float& mean, float& mx, float& mn, float& sparsity) {
    if (!data || n == 0) { mean = mx = mn = sparsity = 0.f; return; }
    double sum = 0.0;
    float  lo  = data[0], hi = data[0];
    size_t zeros = 0;
    for (size_t i = 0; i < n; i++) {
        float v = data[i];
        sum += (double)v;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
        if (fabsf(v) < 1e-6f) zeros++;
    }
    mean     = (float)(sum / (double)n);
    mn       = lo;
    mx       = hi;
    sparsity = (float)zeros / (float)n;
}

static void publish(const char* name, LayerKind kind,
                    int64_t* shape, int ndim, uint8_t dtype,
                    DeviceKind dev, uint8_t dev_idx,
                    float mean, float mx, float mn, float sparsity,
                    uint64_t latency_ns, AnomalyFlag anomaly,
                    const float* attn, int ar, int ac) {
    if (!g_ring) return;
    uint64_t    w    = g_ring->write_head.load(std::memory_order_relaxed);
    uint64_t    slot = w % RING_CAPACITY;
    LayerPacket& p   = g_ring->slots[slot];
    memset(&p, 0, sizeof(LayerPacket));

    p.packet_id    = g_pkt_id.fetch_add(1, std::memory_order_relaxed);
    p.timestamp_ns = mono_ns();
    p.latency_ns   = latency_ns;
    p.kind         = kind;
    p.device       = dev;
    p.device_index = dev_idx;
    p.anomaly      = anomaly;
    p.ndim         = (uint8_t)(ndim > (int)MAX_SHAPE_DIMS ? (int)MAX_SHAPE_DIMS : ndim);
    p.dtype        = dtype;
    p.mean         = mean;
    p.max_val      = mx;
    p.min_val      = mn;
    p.sparsity     = sparsity;
    strncpy(p.layer_name, name, MAX_LAYER_NAME - 1);
    for (int i = 0; i < (int)p.ndim; i++) p.shape[i] = shape[i];

    if (attn && ar > 0 && ac > 0) {
        p.has_attn  = 1;
        p.attn_rows = (uint8_t)(ar > (int)MAX_ATTN_DIM ? (int)MAX_ATTN_DIM : ar);
        p.attn_cols = (uint8_t)(ac > (int)MAX_ATTN_DIM ? (int)MAX_ATTN_DIM : ac);
        memcpy(p.attn, attn, (size_t)p.attn_rows * p.attn_cols * sizeof(float));
    }
    g_ring->write_head.store(w + 1, std::memory_order_release);
}

extern "C" {

void llm_hook_layer_begin(const char* name) {
    if (!g_ring || !name) return;
    std::lock_guard<std::mutex> lk(g_mu);
    g_start_ns[name] = mono_ns();
}

void llm_hook_layer_end(const char* name,
                        int64_t* shape, int ndim, int dtype_code,
                        int is_cuda, int device_idx,
                        const float* data, size_t data_n,
                        const float* attn_data, int attn_rows, int attn_cols) {
    if (!g_ring || !name) return;
    uint64_t end_ns = mono_ns(), start_ns = end_ns;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_start_ns.find(name);
        if (it != g_start_ns.end()) { start_ns = it->second; g_start_ns.erase(it); }
    }
    float mean = 0.f, mx = 0.f, mn = 0.f, sparsity = 0.f;
    compute_stats(data, data_n, mean, mx, mn, sparsity);

    LayerKind  kind    = infer_kind(name);
    DeviceKind dev     = is_cuda ? DeviceKind::CUDA : DeviceKind::CPU;
    uint64_t   latency = end_ns - start_ns;

    AnomalyFlag anomaly = AnomalyFlag::None;
    if      (std::isnan(mean) || std::isnan(mx))   anomaly = AnomalyFlag::NaNDetected;
    else if (std::isinf(mx)   || std::isinf(mn))   anomaly = AnomalyFlag::InfDetected;
    else if (mx > 6.0f)                             anomaly = AnomalyFlag::OutlierMax;
    else if (mn < -6.0f)                            anomaly = AnomalyFlag::OutlierMin;
    // H4: running on the CPU is not evidence of an OOM fallback, so OOMFallback is never
    // inferred from the device. Producers must flag it explicitly (protocol v2 opt-in bit).

    publish(name, kind, shape, ndim, (uint8_t)dtype_code,
            dev, (uint8_t)device_idx,
            mean, mx, mn, sparsity,
            latency, anomaly,
            attn_data, attn_rows, attn_cols);
}

void __attribute__((constructor)) llm_hook_init() { shm_init(); }
void __attribute__((destructor))  llm_hook_fini() { shm_fini(); }

}
