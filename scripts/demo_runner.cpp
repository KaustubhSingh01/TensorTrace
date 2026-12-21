// Minimal protocol-v2 port of the v1 demo producer (same layers, timings and anomalies).
// P1.6 replaces it with the seeded, deterministic 16-layer prefill + decode simulator.
#include "tensortrace/c_api.h"

#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>

static float g_attn[32 * 32];
static volatile sig_atomic_t g_stop = 0;

static void on_signal(int) { g_stop = 1; } // async-signal-safe: flag only

static void make_causal_attn(int seq, float noise) {
    for (int r = 0; r < seq; r++) {
        float s = 0.f;
        for (int c = 0; c < seq; c++) {
            float v = 0.f;
            if (c <= r) {
                v = (c == r) ? 1.8f : 0.25f * expf(-0.5f * (float)(r - c));
                v += ((float)(rand() % 200 - 100) / 100.f) * noise;
                if (v < 0) v = 0;
            }
            g_attn[r * seq + c] = v;
            s += v;
        }
        for (int c = 0; c < seq; c++) g_attn[r * seq + c] /= (s > 0 ? s : 1.f);
    }
}

static void emit_layer(const char* name, const int64_t* shape, int ndim, float mean, float mx,
                       float mn, int is_cuda, int usec, bool has_attn, int aseq, float anoise,
                       uint32_t explicit_anomaly = 0) {
    ttrc_layer_begin(name);
    size_t n = 1;
    for (int i = 0; i < ndim; i++) n *= (size_t)shape[i];
    const uint64_t numel = n;
    if (n > 16384) n = 16384;
    std::vector<float> data(n);
    float rng = mx - mn;
    // Warp the ramp t^p so the sample mean lands on the requested `mean`:
    // mean(mn + rng * t^p) over t in [0,1] = mn + rng / (p + 1).
    float p = 1.f;
    if (rng > 0.f && mean > mn && mean < mx) p = rng / (mean - mn) - 1.f;
    p = std::min(10.f, std::max(0.1f, p));
    for (size_t i = 0; i < n; i++) {
        float t = (float)i / (float)(n > 1 ? n - 1 : 1);
        data[i] = mn + powf(t, p) * rng + ((float)(rand() % 200 - 100) / 100.f) * 0.03f * rng;
    }
    usleep((useconds_t)usec);
    if (has_attn) make_causal_attn(aseq, anoise);

    ttrc_layer_stats s{};
    s.struct_size = sizeof s;
    s.abi_version = TTRC_ABI_VERSION;
    s.name = name;
    s.layer_index = TTRC_LAYER_INDEX_AUTO;
    s.layer_kind = TTRC_KIND_AUTO;
    s.device_kind = is_cuda ? TTRC_DEV_CUDA : TTRC_DEV_CPU;
    s.dtype = TTRC_DTYPE_F16;
    s.phase = TTRC_PHASE_CURRENT;
    s.token_index = TTRC_TOKEN_CURRENT;
    s.shape_ndim = (uint32_t)ndim;
    for (int i = 0; i < ndim && i < TTRC_MAX_SHAPE_DIMS; i++) s.shape[i] = shape[i];
    ttrc_compute_stats_f32(data.data(), n, 0, &s);
    s.numel = numel;
    s.anomaly_mask = explicit_anomaly;
    if (has_attn) {
        s.attn = g_attn;
        s.attn_rows = (uint32_t)aseq;
        s.attn_cols = (uint32_t)aseq;
        s.attn_row_stride = (uint32_t)aseq;
    }
    ttrc_layer_end(name, &s);
}

int main() {
    struct sigaction sa {};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    srand((unsigned)time(nullptr));
    int seq = 4;
    printf("[TensorTrace-demo] emitting transformer packets - open tensortrace in another terminal\n");
    for (uint64_t token = 0; !g_stop; token++) {
        ttrc_begin_token(token, token == 0 ? TTRC_PHASE_PREFILL : TTRC_PHASE_DECODE);
        float jit = 0.02f * (float)(rand() % 10);
        {
            int64_t s[4] = {1, seq, 4096, 1};
            emit_layer("embed_tokens", s, 4, jit, 0.5f, -0.5f, 0, 900, false, 0, 0);
        }
        for (int layer = 0; layer < 8; layer++) {
            char nm[80];
            int64_t s4k[4] = {1, seq, 4096, 1};
            int64_t s11k[4] = {1, seq, 11008, 1};
            int aseq = std::min(seq, 32);
            int64_t sa[4] = {1, aseq, aseq, 32};

            snprintf(nm, sizeof(nm), "layers.%d.input_layernorm", layer);
            emit_layer(nm, s4k, 4, 1.f, 2.f + jit, -1.f, 1, 400, false, 0, 0);

            snprintf(nm, sizeof(nm), "layers.%d.self_attn", layer);
            float attn_mx = (layer == 5 && token == 7) ? 7.4f : 1.6f + jit;
            emit_layer(nm, sa, 4, 0.2f, attn_mx, -0.8f, 1, layer < 4 ? 1200 : 2600, true, aseq, 0.07f);

            snprintf(nm, sizeof(nm), "layers.%d.self_attn.q_proj", layer);
            emit_layer(nm, s4k, 4, 0.f, 1.2f, -1.2f, 1, 300, false, 0, 0);
            snprintf(nm, sizeof(nm), "layers.%d.self_attn.k_proj", layer);
            emit_layer(nm, s4k, 4, 0.f, 1.1f, -1.1f, 1, 300, false, 0, 0);
            snprintf(nm, sizeof(nm), "layers.%d.self_attn.v_proj", layer);
            emit_layer(nm, s4k, 4, 0.f, 1.3f, -1.3f, 1, 300, false, 0, 0);
            snprintf(nm, sizeof(nm), "layers.%d.self_attn.o_proj", layer);
            emit_layer(nm, s4k, 4, 0.f, 1.0f, -1.0f, 1, 300, false, 0, 0);

            snprintf(nm, sizeof(nm), "layers.%d.post_attn_layernorm", layer);
            emit_layer(nm, s4k, 4, 1.f, 2.1f, -1.f, 1, 400, false, 0, 0);

            snprintf(nm, sizeof(nm), "layers.%d.mlp", layer);
            // Scripted CPU fallback: flagged explicitly (v2 never infers it from the device).
            bool cpu_fall = (layer == 7 && token == 12);
            emit_layer(nm, s11k, 4, 0.05f, 3.5f, -3.5f, cpu_fall ? 0 : 1, layer < 4 ? 1800 : 3600,
                       false, 0, 0, cpu_fall ? TTRC_ANOM_OOM_FALLBACK : 0u);

            snprintf(nm, sizeof(nm), "layers.%d.mlp.gate_proj", layer);
            emit_layer(nm, s11k, 4, 0.1f, 2.8f, -0.1f, 1, 600, false, 0, 0);
            snprintf(nm, sizeof(nm), "layers.%d.mlp.down_proj", layer);
            emit_layer(nm, s4k, 4, 0.f, 1.8f, -1.8f, 1, 600, false, 0, 0);
        }
        {
            int64_t s[4] = {1, seq, 4096, 1};
            emit_layer("norm", s, 4, 1.f, 2.f, -1.f, 1, 400, false, 0, 0);
        }
        {
            int64_t s[4] = {1, seq, 32000, 1};
            emit_layer("lm_head", s, 4, 0.f, 3.5f, -3.5f, 1, 1000, false, 0, 0);
        }
        ttrc_end_token(token, TTRC_PHASE_CURRENT, token == 0 ? (uint32_t)seq : 1u, 0);
        printf("[TensorTrace-demo] token %llu  seq_len=%d\n", (unsigned long long)token, seq);
        seq = std::min(seq + 1, 32);
        usleep(10000);
    }
    ttrc_session_close(); // marks the ring CLOSING and unlinks it
    printf("[TensorTrace-demo] stopped\n");
    return 0;
}
