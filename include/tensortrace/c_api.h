/*
 * TensorTrace stable C ABI (libtensortrace_hook.so), ABI version 2.
 *
 * Every producer (C/C++ code, the llama.cpp bridge, the Python ctypes wrapper) talks to the
 * shared-memory ring ONLY through these functions; nobody else writes the wire format, which
 * is defined in tensortrace/protocol.hpp.
 *
 * Versioning: every parameter struct starts with {struct_size, abi_version}. A call whose
 * struct_size or abi_version does not match this library is rejected with TTRC_E_ABI instead
 * of being misread.
 *
 * Threading: all functions may be called from any thread. Publishing is serialized by an
 * internal mutex; one writer *process* per ring is enforced with flock(LOCK_EX | LOCK_NB).
 * A process forked from a process that used this library is permanently detached: its calls
 * return TTRC_E_DETACHED and it never touches the parent's ring.
 *
 * Sessions are opened lazily by the first publish (or explicitly with ttrc_session_open) and
 * closed at ttrc_session_close() or library unload: the ring is then marked CLOSING and
 * unlinked; readers that are already attached keep their mapping and drain it.
 */
#ifndef TENSORTRACE_C_API_H
#define TENSORTRACE_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__)
#define TTRC_API __attribute__((visibility("default")))
#else
#define TTRC_API
#endif

/* ---- Protocol constants ---------------------------------------------------------------- */
#define TTRC_ABI_VERSION 2u
#define TTRC_MAGIC 0x43525454u /* "TTRC" little-endian */
#define TTRC_DEFAULT_CAPACITY 1024u
#define TTRC_MIN_CAPACITY 16u
#define TTRC_MAX_CAPACITY (1u << 20)
#define TTRC_MAX_LAYER_NAME 96 /* bytes incl. the terminating NUL */
#define TTRC_MAX_EXTRA_TAG 32  /* bytes incl. the terminating NUL */
#define TTRC_MAX_SHAPE_DIMS 8
#define TTRC_MAX_ATTN_DIM 32
#define TTRC_DATA_ELEMS 1024 /* TTRC_MAX_ATTN_DIM * TTRC_MAX_ATTN_DIM */
#define TTRC_SPARSITY_EPS 1e-6f
#define TTRC_MAX_SHM_NAME 63 /* chars incl. the leading '/', excl. NUL */
#define TTRC_MAX_MANIFEST_BYTES 4096

/* ---- Packet types ---------------------------------------------------------------------- */
#define TTRC_PKT_LAYER_STATS 0u
#define TTRC_PKT_ATTN_HEAD 1u
#define TTRC_PKT_TOKEN_BOUNDARY 2u
#define TTRC_PKT_SESSION_META 3u
#define TTRC_PKT_ACTIVATION_SKETCH 4u
#define TTRC_PKT_COUNT 5u

/* ---- Anomaly bitmask (uint32_t) -------------------------------------------------------- */
#define TTRC_ANOM_NAN (1u << 0)
#define TTRC_ANOM_INF (1u << 1)
#define TTRC_ANOM_ABSMAX_Z (1u << 2)
#define TTRC_ANOM_RMS_DRIFT (1u << 3)
#define TTRC_ANOM_SPARSITY_SHIFT (1u << 4)
#define TTRC_ANOM_ATTN_ENTROPY_COLLAPSE (1u << 5)
#define TTRC_ANOM_ATTN_SINK (1u << 6)
#define TTRC_ANOM_LATENCY_SPIKE (1u << 7)
#define TTRC_ANOM_OOM_FALLBACK (1u << 8) /* explicit producer opt-in only; never inferred */
#define TTRC_ANOM_QUANT_ERROR (1u << 9)
#define TTRC_ANOM_ALL_MASK ((1u << 10) - 1u)

/* ---- Stats-valid bitmask (uint32_t) ---------------------------------------------------- */
#define TTRC_STATS_BASIC (1u << 0)           /* mean/stddev/rms/min/max/abs_max/sparsity/counts */
#define TTRC_STATS_EXTRAS (1u << 1)          /* kurtosis */
#define TTRC_STATS_GPU_TIMED (1u << 2)       /* timings come from device events */
#define TTRC_STATS_ATTN_TILE (1u << 3)       /* data[] holds an attention tile (row stride 32) */
#define TTRC_STATS_ATTN_METRICS (1u << 4)    /* attn_entropy / attn_max / attn_sink_mass valid */
#define TTRC_STATS_EXCLUSIVE_VALID (1u << 5) /* exclusive_ns valid */
#define TTRC_STATS_ALL_MASK ((1u << 6) - 1u)

/* ---- Packet flags (uint8_t) ------------------------------------------------------------ */
#define TTRC_FLAG_NAME_TRUNCATED (1u << 0)   /* layer_name was cut on a UTF-8 boundary */
#define TTRC_FLAG_SHAPE_TRUNCATED (1u << 1)  /* more than 8 dims; first 8 kept */
#define TTRC_FLAG_ATTN_DOWNSAMPLED (1u << 2) /* tile shows fewer rows/cols than its source */
#define TTRC_FLAG_TAG_TRUNCATED (1u << 3)    /* extra_tag was cut on a UTF-8 boundary */

/* ---- Layer kinds ----------------------------------------------------------------------- */
#define TTRC_KIND_UNKNOWN 0u
#define TTRC_KIND_EMBEDDING 1u
#define TTRC_KIND_ATTENTION 2u
#define TTRC_KIND_MLP 3u
#define TTRC_KIND_NORM 4u
#define TTRC_KIND_LINEAR 5u
#define TTRC_KIND_ACTIVATION 6u
#define TTRC_KIND_BLOCK 7u
#define TTRC_KIND_LM_HEAD 8u
#define TTRC_KIND_MODEL 9u
#define TTRC_KIND_COUNT 10u
#define TTRC_KIND_AUTO 255u /* classify from the name with ttrc_classify_layer_name() */

/* ---- Devices --------------------------------------------------------------------------- */
#define TTRC_DEV_CPU 0u
#define TTRC_DEV_CUDA 1u
#define TTRC_DEV_MPS 2u
#define TTRC_DEV_METAL 3u
#define TTRC_DEV_VULKAN 4u
#define TTRC_DEV_OTHER 15u

/* ---- Phases ---------------------------------------------------------------------------- */
#define TTRC_PHASE_UNKNOWN 0u
#define TTRC_PHASE_PREFILL 1u
#define TTRC_PHASE_DECODE 2u
#define TTRC_PHASE_CURRENT 255u /* use the phase set by ttrc_begin_token() */

/* ---- Data types ------------------------------------------------------------------------ */
#define TTRC_DTYPE_F32 0u
#define TTRC_DTYPE_F16 1u
#define TTRC_DTYPE_BF16 2u
#define TTRC_DTYPE_I8 3u
#define TTRC_DTYPE_I32 4u
#define TTRC_DTYPE_F64 5u
#define TTRC_DTYPE_Q4_0 16u
#define TTRC_DTYPE_Q4_1 17u
#define TTRC_DTYPE_Q8_0 18u
#define TTRC_DTYPE_Q4_K 19u
#define TTRC_DTYPE_Q5_K 20u
#define TTRC_DTYPE_Q6_K 21u
#define TTRC_DTYPE_OTHER 255u

/* ---- Special values -------------------------------------------------------------------- */
#define TTRC_TOKEN_CURRENT UINT64_MAX /* use the token index set by ttrc_begin_token() */
#define TTRC_LAYER_INDEX_AUTO (-1)    /* derive from the name ("layers.12.mlp", "attn_norm-12") */

/* ---- Ring header state (shared memory) ------------------------------------------------- */
#define TTRC_STATE_INIT 0u
#define TTRC_STATE_READY 1u
#define TTRC_STATE_CLOSING 2u

/* ---- Return codes ---------------------------------------------------------------------- */
#define TTRC_OK 0
#define TTRC_E_IO (-5)
#define TTRC_E_INVAL (-22)
#define TTRC_E_NOSPC (-28)
#define TTRC_E_ABI (-1001)       /* struct_size / abi_version mismatch */
#define TTRC_E_NOSESSION (-1002) /* no open session (query functions) */
#define TTRC_E_DETACHED (-1003)  /* forked child, or library shutting down */
#define TTRC_E_BUSY (-1004)      /* another live writer owns the ring name */
#define TTRC_E_UNMATCHED (-1005) /* ttrc_layer_end() without a matching ttrc_layer_begin() */

/* ---- Parameter structs ------------------------------------------------------------------ */
typedef struct ttrc_session_config {
    uint32_t struct_size; /* = sizeof(ttrc_session_config) */
    uint32_t abi_version; /* = TTRC_ABI_VERSION */
    uint32_t capacity;    /* 0: env TENSORTRACE_CAPACITY, else 1024; power of 2 in [16, 1<<20] */
    uint32_t flags;       /* reserved, must be 0 */
    const char* shm_name; /* NULL: env TENSORTRACE_SHM_NAME, else "/tt_<pid>_<epoch8hex>" */
} ttrc_session_config;

typedef struct ttrc_layer_stats {
    uint32_t struct_size; /* = sizeof(ttrc_layer_stats) */
    uint32_t abi_version; /* = TTRC_ABI_VERSION */
    const char* name;      /* required, UTF-8; cut to 95 bytes on a code-point boundary */
    const char* extra_tag; /* optional, e.g. "bf16" / "q4_k"; cut to 31 bytes */
    int32_t layer_index;   /* TTRC_LAYER_INDEX_AUTO: parse from name */
    uint32_t layer_kind;   /* TTRC_KIND_AUTO: classify from name */
    uint32_t device_kind;  /* TTRC_DEV_* */
    uint32_t device_index;
    uint32_t dtype;        /* TTRC_DTYPE_* */
    uint32_t phase;        /* TTRC_PHASE_*; TTRC_PHASE_CURRENT: phase of the current token */
    uint32_t shape_ndim;   /* > 8: first 8 kept, TTRC_FLAG_SHAPE_TRUNCATED */
    uint32_t depth;        /* module nesting depth (filled by ttrc_layer_end) */
    int64_t shape[TTRC_MAX_SHAPE_DIMS];
    uint64_t numel;        /* elements in the whole tensor (not only the sample) */
    uint64_t token_index;  /* TTRC_TOKEN_CURRENT: the current token */
    uint64_t inclusive_ns; /* time including nested traced modules */
    uint64_t exclusive_ns; /* time excluding nested traced modules */
    uint32_t stats_valid;  /* TTRC_STATS_* bits describing which fields are meaningful */
    uint32_t anomaly_mask; /* producer-detected TTRC_ANOM_* (NaN/Inf also derived from counts) */
    uint32_t sample_count; /* elements actually sampled for the statistics */
    uint32_t nan_count;
    uint32_t inf_count;
    float mean, stddev, rms, min_val, max_val, abs_max, sparsity, kurtosis;
    /* Optional representative attention tile, row-major, attn_row_stride floats per row.
     * Tiles larger than 32x32 are downsampled (see ttrc_attn_tile). */
    const float* attn;
    uint32_t attn_rows;
    uint32_t attn_cols;
    uint32_t attn_row_stride;
    uint32_t attn_head_idx;    /* < attn_total_heads, or any value <= 0xFFFF when it is 0 */
    uint32_t attn_total_heads; /* 0: unknown; <= 0xFFFF (else TTRC_E_INVAL) */
    float attn_entropy; /* exact metrics computed before any downsampling */
    float attn_max;
    float attn_sink_mass;
} ttrc_layer_stats;

/* Extra attention head (Deep mode). Tiles larger than 32x32 are downsampled: rows are sampled
 * evenly (first and last kept), column 0 (the attention sink) is kept exactly and the other
 * columns are max-pooled into 31 contiguous bins. */
typedef struct ttrc_attn_tile {
    uint32_t struct_size;
    uint32_t abi_version;
    const char* name;
    int32_t layer_index;
    uint32_t phase;
    uint64_t token_index;
    uint32_t head_idx;    /* < total_heads when total_heads != 0 (else TTRC_E_INVAL) */
    uint32_t total_heads; /* 0: unknown; <= 0xFFFF */
    const float* data; /* row-major, rows x cols, row_stride floats per row */
    uint32_t rows;
    uint32_t cols;
    uint32_t row_stride;
    uint32_t q_len; /* query length of the source attention before any downsampling (0 = rows) */
    uint32_t k_len; /* key length of the source attention before any downsampling (0 = cols);
                       a tile smaller than q_len x k_len is flagged TTRC_FLAG_ATTN_DOWNSAMPLED */
    float entropy;  /* exact per-head metrics computed before downsampling */
    float max_weight;
    float sink_mass;
    uint32_t anomaly_mask;
} ttrc_attn_tile;

/* Deterministic fixed-stride activation sample used by `tensortrace diff`. */
typedef struct ttrc_sketch {
    uint32_t struct_size;
    uint32_t abi_version;
    const char* name;
    int32_t layer_index;
    uint32_t phase;
    uint64_t token_index;
    const float* values; /* count <= TTRC_DATA_ELEMS */
    uint32_t count;
    uint32_t dtype;  /* dtype of the source tensor */
    uint64_t stride; /* element stride used for sampling */
    uint64_t numel;  /* elements in the source tensor */
} ttrc_sketch;

typedef struct ttrc_session_meta {
    uint32_t struct_size;
    uint32_t abi_version;
    const char* model_id;      /* cut to 95 bytes */
    const char* dtype_tag;     /* e.g. "bf16", "q4_k_m"; cut to 31 bytes */
    const char* manifest_json; /* optional UTF-8 JSON object, <= TTRC_MAX_MANIFEST_BYTES */
    uint32_t n_layers;
    uint32_t device_kind;
    uint64_t seed;
} ttrc_session_meta;

typedef struct ttrc_producer_stats {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t packets_published;
    uint64_t publish_errors;
    uint64_t unmatched_ends;
    uint64_t sessions_opened;
} ttrc_producer_stats;

/* ---- Session lifecycle ------------------------------------------------------------------- */
TTRC_API uint32_t ttrc_abi_version(void);
TTRC_API int ttrc_session_open(const ttrc_session_config* cfg); /* NULL = defaults */
TTRC_API int ttrc_session_close(void);
TTRC_API int ttrc_session_is_open(void);
/* Copies the ring name (e.g. "/tt_123_0badf00d") into buf; returns its length or < 0. */
TTRC_API int ttrc_session_name(char* buf, size_t buf_len);
TTRC_API uint64_t ttrc_session_epoch(void);   /* 0 when no session is open */
TTRC_API uint32_t ttrc_session_capacity(void); /* 0 when no session is open */
TTRC_API int ttrc_producer_get_stats(ttrc_producer_stats* out);
TTRC_API const char* ttrc_strerror(int code);

/* ---- Publishing -------------------------------------------------------------------------- */
TTRC_API int ttrc_publish_layer_stats(const ttrc_layer_stats* stats);
TTRC_API int ttrc_publish_attn_tile(const ttrc_attn_tile* tile);
TTRC_API int ttrc_publish_sketch(const ttrc_sketch* sketch);
TTRC_API int ttrc_publish_session_meta(const ttrc_session_meta* meta);

/* Token boundaries: begin records the start time and makes (token_index, phase) current;
 * end publishes a TokenBoundary packet whose inclusive_ns is end - begin, or override_ns when
 * non-zero (e.g. device-measured). n_tokens = tokens processed in the step (prefill: prompt).
 * end_token_ex also sets the packet's stats_valid: TTRC_STATS_GPU_TIMED says override_ns was
 * measured on the device (it must then be non-zero); any other bit is TTRC_E_INVAL.
 * ttrc_end_token(t, p, n, o) == ttrc_end_token_ex(t, p, n, o, 0). */
TTRC_API int ttrc_begin_token(uint64_t token_index, uint32_t phase);
TTRC_API int ttrc_end_token(uint64_t token_index, uint32_t phase, uint32_t n_tokens,
                            uint64_t override_ns);
TTRC_API int ttrc_end_token_ex(uint64_t token_index, uint32_t phase, uint32_t n_tokens,
                               uint64_t override_ns, uint32_t stats_valid);

/* Thread-local CPU timing stack: begin pushes a frame; end pops the matching frame, fills
 * inclusive_ns / exclusive_ns / depth into a copy of *stats (NULL: timing only) and publishes
 * it as a LayerStats packet named `name`. */
TTRC_API int ttrc_layer_begin(const char* name);
TTRC_API int ttrc_layer_end(const char* name, const ttrc_layer_stats* stats);
TTRC_API uint32_t ttrc_timing_depth(void); /* open frames on the calling thread */

/* ---- Shared helpers (single source of truth for every language) -------------------------- */
TTRC_API uint32_t ttrc_classify_layer_name(const char* name);
TTRC_API int32_t ttrc_layer_index_from_name(const char* name);
TTRC_API float ttrc_sparsity_eps(void);
/* Deterministic strided statistics over float32 data: samples at most max_samples elements
 * (0 = 65536) uniformly across [0, n) and fills the statistics fields of *out (which must be
 * an initialized ttrc_layer_stats); NaN/Inf are counted and excluded from the moments. */
TTRC_API int ttrc_compute_stats_f32(const float* data, uint64_t n, uint32_t max_samples,
                                    ttrc_layer_stats* out);

/* ---- Introspection for FFI bindings ------------------------------------------------------ */
TTRC_API size_t ttrc_api_struct_size(const char* struct_name);                   /* 0: unknown */
TTRC_API long long ttrc_api_field_offset(const char* struct_name, const char* field); /* -1 */
TTRC_API int ttrc_constant(const char* name, long long* out_value); /* TTRC_OK / TTRC_E_INVAL */

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TENSORTRACE_C_API_H */
