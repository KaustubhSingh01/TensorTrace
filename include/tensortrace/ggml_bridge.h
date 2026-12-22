/* TensorTrace optional llama.cpp / ggml producer (libtensortrace_ggml).
 *
 * The library is always built. With -DTENSORTRACE_WITH_LLAMA=ON it is compiled against the
 * ggml headers found under LLAMA_CPP_DIR and ttrc_ggml_available() returns 1; otherwise it is a
 * stub with the same symbols whose tracers cannot be created (TTRC_GGML_E_UNAVAILABLE).
 *
 * Use with llama.cpp (see examples/llama_cli_example.cpp):
 *
 *     ttrc_session_open(NULL);                       // the ring (c_api.h)
 *     ttrc_ggml_tracer* tr = NULL;
 *     ttrc_ggml_tracer_create(NULL, &tr);           // NULL options: defaults
 *     cparams.cb_eval = ttrc_ggml_eval_callback;     // llama_context_params, before
 *     cparams.cb_eval_user_data = tr;                // llama_init_from_model()
 *     ...
 *     ttrc_ggml_step_begin(tr, token, TTRC_PHASE_PREFILL, n_past, n_tokens);
 *     llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
 *     ttrc_ggml_step_end(tr);
 *     ...
 *     ttrc_ggml_tracer_destroy(tr);                  // after llama_free(ctx)
 *     ttrc_session_close();
 *
 * How it works. For every graph node, ggml's scheduler first asks the callback whether it wants
 * the node (ask = true). The tracer says yes only inside a step and only for nodes whose name
 * matches the allowlist. The scheduler then computes the graph up to that node, synchronizes
 * the backend and calls back with ask = false; the tracer samples the tensor and publishes it.
 *
 * Semantics and caveats (also recorded in the session manifest):
 *  - Timing (timing_source "ggml_cb_eval") is host wall clock. A published tensor's time is its
 *    segment: from the first node computed after the previous observed tensor (or the step
 *    start) up to and including this tensor, after the backend synchronized. Unobserved nodes
 *    in between belong to the segment. Each observed tensor splits the graph, so tracing more
 *    tensors costs more synchronizations (and, on GPU, less overlap). The tracer's own work and
 *    llama.cpp's host-side setup are the step root's exclusive time.
 *  - Packets per step: one LayerStats per observed tensor (depth 1, exclusive = inclusive), the
 *    step root (depth 0, kind MODEL, exclusive = root - sum of segments), then a TokenBoundary
 *    whose latency is the root's inclusive time.
 *  - Values: a uniform strided sample over the whole tensor (stride = ceil(numel / max_samples),
 *    logical row-major order, ggml nb[] strides honoured, so non-contiguous views are sampled
 *    correctly). F32, F16, BF16, F64, I8, I16, I32 are converted directly; block-quantized types
 *    with a ggml to_float trait (Q4_0, Q4_K, Q8_0, ...) are dequantized block by block. Tensors
 *    outside host memory are read with ggml_backend_tensor_get through a bounded staging buffer.
 *  - Attention: for "kq_soft_max-N" tensors ([n_kv, n_tokens, n_head, 1] in ggml order, present
 *    only when flash attention is off) the tracer publishes exact per-head entropy, max weight
 *    and sink mass over all heads, and AttnHead tiles for the first max_heads heads. Key column
 *    j is KV-cache cell j; for a single sequence decoded from an empty cache (the example) that
 *    is position j. The key length is n_past + n_tokens of the step when the tensor holds all of
 *    the step's tokens, otherwise the last non-zero weight of the last query row.
 *  - Shapes are published outermost first: ggml ne[] reversed, trailing 1s of ne[] dropped but
 *    at least two dimensions kept, so a one-token activation is [1, n_embd] like the prompt's
 *    [n_tokens, n_embd] (a 1-D ggml tensor of n values is published as [1, n]).
 *  - One tracer serves one llama_context; calls are serialized by an internal mutex. Outside
 *    ttrc_ggml_step_begin / _end the callback asks for nothing, so the graph is not split. */
#ifndef TENSORTRACE_GGML_BRIDGE_H
#define TENSORTRACE_GGML_BRIDGE_H

#include <stdbool.h>
#include <stdint.h>

#include "tensortrace/c_api.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_tensor;

/* Returned by ttrc_ggml_tracer_create() when the library was built without llama.cpp. */
#define TTRC_GGML_E_UNAVAILABLE (-2001)

/* Allowlist presets (comma-separated base names; a base name is the tensor name without its
 * "-<layer>" suffix), taken from the graph builders of llama.cpp v1.2.0: "embd" is the token
 * embedding output of every model built with build_inp_embd ("inp_embd" is a computed node only
 * in a few models, e.g. BERT; elsewhere it is an input leaf the scheduler never reports), then
 * per layer the attention norm, attention output, residual, FFN norm, FFN output and block
 * output, and the final norm and logits. FAST mirrors the PyTorch fast mode's norms / blocks /
 * lm_head plus the attention and MLP outputs, so every segment is one sub-module; DEEP adds the
 * attention weights. ggml may give several nodes one name (e.g. the four "Qcur-N" nodes of
 * matmul, bias, reshape and RoPE): each observed node is its own packet. */
#define TTRC_GGML_ALLOW_FAST                                                                      \
    "embd,inp_embd,attn_norm,kqv_out,ffn_inp,ffn_norm,ffn_out,l_out,result_norm,result_output"
#define TTRC_GGML_ALLOW_DEEP TTRC_GGML_ALLOW_FAST ",kq_soft_max"

#define TTRC_GGML_DEFAULT_MAX_SAMPLES 65536u
#define TTRC_GGML_DEFAULT_MAX_HEADS 4u
#define TTRC_GGML_DEFAULT_STAGING_BYTES (4u << 20)

/* ttrc_ggml_options.flags */
#define TTRC_GGML_FORCE_TENSOR_GET (1u << 0) /* read host tensors with ggml_backend_tensor_get
                                                  too (exercises the device path; tests) */
#define TTRC_GGML_METRICS_ONLY (1u << 1)     /* attention metrics without AttnHead tiles */

typedef struct ttrc_ggml_options {
    uint32_t struct_size; /* = sizeof(ttrc_ggml_options) */
    uint32_t abi_version; /* = TTRC_ABI_VERSION */
    /* Comma-separated entries: "name" matches a tensor whose name or base name (the name without
     * its "-<layer>" suffix) is name; "prefix*" matches names starting with prefix; "*" matches
     * every tensor. NULL: env TENSORTRACE_GGML_ALLOW when set and non-empty, else
     * TTRC_GGML_ALLOW_FAST. At most 64 entries, each shorter than 64 bytes. */
    const char* allow;
    const char* root_name;  /* name of the per-step root frame; NULL: "llama_process" */
    uint32_t max_samples;   /* values sampled per tensor; 0: 65536; at most 1 << 24 */
    uint32_t sketch_values; /* ActivationSketch values per tensor; 0: none; at most 1024 */
    uint32_t max_heads;     /* AttnHead tiles per attention tensor (first heads); 0: 4;
                               at most 65535; TTRC_GGML_METRICS_ONLY: none */
    uint32_t staging_bytes; /* bound for one ggml_backend_tensor_get; 0: 4 MiB; >= 4096 */
    uint32_t flags;         /* TTRC_GGML_* */
} ttrc_ggml_options;

typedef struct ttrc_ggml_stats {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t steps;            /* completed steps */
    uint64_t observed;         /* tensors sampled (ask = false calls) */
    uint64_t published;        /* packets published by the tracer */
    uint64_t no_values;        /* observed tensors published without statistics (type/layout) */
    uint64_t device_reads;     /* ggml_backend_tensor_get calls */
    uint64_t device_bytes;     /* bytes read with them */
    uint64_t errors;           /* failed publishes or internal errors (tracing continues) */
} ttrc_ggml_stats;

typedef struct ttrc_ggml_tracer ttrc_ggml_tracer;

/* 1 when built against llama.cpp / ggml, 0 for the stub. */
TTRC_API int ttrc_ggml_available(void);

/* opts may be NULL (all defaults). On success *out is a new tracer and TTRC_OK is returned. */
TTRC_API int ttrc_ggml_tracer_create(const ttrc_ggml_options* opts, ttrc_ggml_tracer** out);
TTRC_API void ttrc_ggml_tracer_destroy(ttrc_ggml_tracer* tracer); /* NULL is a no-op */

/* The ggml_backend_sched_eval_callback (llama_context_params.cb_eval); user_data is the tracer.
 * Never stops the graph: always returns true for ask = false. */
TTRC_API bool ttrc_ggml_eval_callback(struct ggml_tensor* t, bool ask, void* user_data);

/* Brackets one llama_process() call. step_begin makes (token_index, phase) current
 * (ttrc_begin_token); n_past = tokens already in the context, n_tokens = tokens in this call.
 * step_end publishes the root frame and the TokenBoundary. */
TTRC_API int ttrc_ggml_step_begin(ttrc_ggml_tracer* tracer, uint64_t token_index, uint32_t phase,
                                  uint32_t n_past, uint32_t n_tokens);
TTRC_API int ttrc_ggml_step_end(ttrc_ggml_tracer* tracer);

/* Publishes the SessionMeta: manifest {"producer":"tensortrace.ggml_bridge","backend":
 * "llama.cpp","timing_source":"ggml_cb_eval",...tracer settings..., <extra_members>}.
 * extra_members: NULL or JSON object members without braces, e.g. "\"quant\":\"q4_k_m\"";
 * the caller keeps it valid JSON and must not repeat the tracer's keys. */
TTRC_API int ttrc_ggml_publish_session_meta(ttrc_ggml_tracer* tracer, const char* model_id,
                                            const char* dtype_tag, uint32_t n_layers,
                                            uint32_t device_kind, uint64_t seed,
                                            const char* extra_members);

TTRC_API int ttrc_ggml_get_stats(ttrc_ggml_tracer* tracer, ttrc_ggml_stats* out);

#ifdef __cplusplus
}
#endif

#endif /* TENSORTRACE_GGML_BRIDGE_H */
