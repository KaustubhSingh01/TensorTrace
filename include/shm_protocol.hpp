#pragma once
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <atomic>
#include <string>

constexpr const char* SHM_NAME       = "/tensortrace";
constexpr size_t      RING_CAPACITY  = 512;
constexpr size_t      MAX_LAYER_NAME = 64;
constexpr size_t      MAX_ATTN_DIM   = 32;
constexpr size_t      MAX_SHAPE_DIMS = 8;

enum class LayerKind : uint8_t {
    Unknown    = 0,
    Embedding  = 1,
    Attention  = 2,
    MLP        = 3,
    LayerNorm  = 4,
    Linear     = 5,
    Activation = 6,
};

enum class DeviceKind : uint8_t {
    CPU  = 0,
    CUDA = 1,
    MPS  = 2,
};

enum class AnomalyFlag : uint8_t {
    None        = 0,
    OutlierMax  = 1,
    OutlierMin  = 2,
    NaNDetected = 3,
    InfDetected = 4,
    OOMFallback = 5,
};

struct alignas(64) LayerPacket {
    uint64_t    packet_id;
    uint64_t    timestamp_ns;
    uint64_t    latency_ns;
    char        layer_name[MAX_LAYER_NAME];
    LayerKind   kind;
    DeviceKind  device;
    uint8_t     device_index;
    AnomalyFlag anomaly;
    uint8_t     ndim;
    int64_t     shape[MAX_SHAPE_DIMS];
    uint8_t     dtype;
    float       mean;
    float       max_val;
    float       min_val;
    float       sparsity;
    uint8_t     has_attn;
    uint8_t     attn_rows;
    uint8_t     attn_cols;
    float       attn[MAX_ATTN_DIM * MAX_ATTN_DIM];
    uint8_t     _pad[3];
};

struct alignas(64) RingBuffer {
    std::atomic<uint64_t> write_head;
    std::atomic<uint64_t> read_head;
    uint8_t               _pad[48];
    LayerPacket           slots[RING_CAPACITY];
};

inline size_t shm_total_size() { return sizeof(RingBuffer); }

inline const char* layer_kind_str(LayerKind k) {
    switch (k) {
        case LayerKind::Embedding:  return "Embedding";
        case LayerKind::Attention:  return "Attn(Self)";
        case LayerKind::MLP:        return "MLP";
        case LayerKind::LayerNorm:  return "LayerNorm";
        case LayerKind::Linear:     return "Linear";
        case LayerKind::Activation: return "Activation";
        default:                    return "Unknown";
    }
}

// Thread-safe (audit L4): returns a value instead of a pointer into one static buffer, so two
// calls in one expression or from two threads can no longer clobber each other.
inline std::string device_kind_str(DeviceKind d, uint8_t idx) {
    if (d == DeviceKind::CUDA) return "CUDA[GPU " + std::to_string(unsigned(idx)) + "]";
    if (d == DeviceKind::MPS)  return "MPS";
    return "CPU";
}

inline const char* anomaly_str(AnomalyFlag a) {
    switch (a) {
        case AnomalyFlag::OutlierMax:  return "Outlier Max > 6.0";
        case AnomalyFlag::OutlierMin:  return "Outlier Min < -6.0";
        case AnomalyFlag::NaNDetected: return "NaN Detected";
        case AnomalyFlag::InfDetected: return "Inf Detected";
        case AnomalyFlag::OOMFallback: return "CUDA OOM Fallback";
        default:                       return "";
    }
}

inline const char* dtype_str(uint8_t d) {
    switch (d) {
        case 0:  return "float32";
        case 1:  return "float16";
        case 2:  return "bfloat16";
        case 3:  return "int8";
        case 4:  return "int32";
        case 16: return "q4_0";
        case 17: return "q4_1";
        case 18: return "q8_0";
        default: return "unknown";
    }
}
