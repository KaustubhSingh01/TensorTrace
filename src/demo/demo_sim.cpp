// Deterministic demo producer (see include/tensortrace/demo_sim.hpp).
#include "tensortrace/demo_sim.hpp"

#include "tensortrace/c_api.h"

#include <time.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace tt::demo {
namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr float kClip = 5.5f; // normal activations stay well inside |x| < 6

// ---- deterministic random numbers --------------------------------------------------------
uint64_t splitmix64(uint64_t& x) noexcept {
    uint64_t z = (x += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

class Rng {
public:
    explicit Rng(uint64_t seed) noexcept : s_(seed) {}
    uint64_t next() noexcept { return splitmix64(s_); }
    double uniform() noexcept { return double(next() >> 11) * 0x1.0p-53; } // [0, 1)
    double normal() noexcept {                                               // Box-Muller
        if (has_spare_) {
            has_spare_ = false;
            return spare_;
        }
        double u1 = uniform();
        if (u1 < 1e-300) u1 = 1e-300;
        const double u2 = uniform();
        const double r = std::sqrt(-2.0 * std::log(u1));
        spare_ = r * std::sin(kTwoPi * u2);
        has_spare_ = true;
        return r * std::cos(kTwoPi * u2);
    }

private:
    uint64_t s_;
    double spare_ = 0.0;
    bool has_spare_ = false;
};

// Salts: one independent stream per kind of value.
enum : uint64_t {
    kSaltEmbed = 1,
    kSaltInputNorm,
    kSaltAttnOut,
    kSaltPostNorm,
    kSaltMlp,
    kSaltBlock,
    kSaltFinalNorm,
    kSaltLmHead,
    kSaltHead = 100, // + head index
};

// A stream that depends only on its coordinates, never on call order.
Rng stream(uint64_t seed, uint64_t request, uint64_t token, uint64_t layer, uint64_t salt) noexcept {
    uint64_t x = seed ^ 0x7E5A0B5E7E5A0B5Eull;
    uint64_t h = splitmix64(x);
    for (const uint64_t v : {request, token, layer, salt}) {
        x = h ^ v;
        h = splitmix64(x);
    }
    return Rng(h);
}

// n samples of a (sparse) clipped normal distribution.
void fill(std::vector<float>& out, size_t n, Rng& rng, double mean, double sd, double sparsity) {
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        if (sparsity > 0.0 && rng.uniform() < sparsity) {
            out[i] = 0.0f;
            continue;
        }
        const double v = mean + sd * rng.normal();
        out[i] = std::clamp(float(v), -kClip, kClip);
    }
}

std::string block_name(uint32_t layer) { return "model.layers." + std::to_string(layer); }

uint32_t clamp_layer(const DemoOptions& o, uint32_t want) { return std::min(want, o.layers - 1); }
uint32_t clamp_head(const DemoOptions& o, uint32_t want) { return std::min(want, std::max<uint32_t>(o.heads, 1) - 1); }

// Scripted event steps (decode step within each request, 1-based).
constexpr uint32_t kStepNaN = 6;
constexpr uint32_t kStepOutlier = 14;
constexpr uint32_t kStepSink = 22;
constexpr uint32_t kStepLatency = 30;
constexpr uint32_t kStepInf = 38;

template <typename T> T make_struct() {
    T s{};
    s.struct_size = sizeof(T);
    s.abi_version = TTRC_ABI_VERSION;
    return s;
}

} // namespace

// ---- options ------------------------------------------------------------------------------
std::string validate_options(const DemoOptions& o) {
    if (o.layers < 1 || o.layers > 64) return "layers must be in [1, 64]";
    if (o.heads > 16) return "heads must be in [0, 16]";
    if (o.model_heads < 1 || o.model_heads > 1024 || o.model_heads < o.heads) {
        return "model heads must be in [max(1, heads), 1024]";
    }
    if (o.hidden < 1 || o.ffn < 1 || o.vocab < 1) return "hidden, ffn and vocab must be positive";
    if (o.prompt_len < 1 || o.prompt_len > 512) return "prompt length must be in [1, 512]";
    if (o.decode_tokens > 100000) return "decode tokens must be in [0, 100000]";
    if (o.samples < 16 || o.samples > 65536) return "samples must be in [16, 65536]";
    if (o.sketch_values > 1024) return "sketch values must be in [0, 1024]";
    if (!(o.speed >= 0.0) || o.speed > 1000.0) return "speed must be in [0, 1000]";
    return "";
}

std::vector<ScriptedEvent> scripted_events(const DemoOptions& o) {
    std::vector<ScriptedEvent> ev;
    if (!o.anomalies) return ev;
    const std::string nan_layer = block_name(clamp_layer(o, 7)) + ".mlp";
    const std::string outlier_layer = block_name(clamp_layer(o, 11)) + ".mlp";
    const std::string sink_layer = block_name(clamp_layer(o, 3)) + ".self_attn";
    const std::string slow_layer = block_name(clamp_layer(o, 9)) + ".mlp";
    ev.push_back({kStepNaN, TTRC_ANOM_NAN, nan_layer, "3 NaN activations"});
    ev.push_back({kStepOutlier, TTRC_ANOM_ABSMAX_Z, outlier_layer, "massive activation |x| = 48"});
    ev.push_back({kStepSink, TTRC_ANOM_ATTN_SINK, sink_layer,
                  "head " + std::to_string(clamp_head(o, 2)) + " puts 92% of its attention on token 0"});
    ev.push_back({kStepLatency, TTRC_ANOM_LATENCY_SPIKE, slow_layer, "12x slower than usual"});
    ev.push_back({kStepInf, TTRC_ANOM_INF, "lm_head", "2 +Inf logits"});
    return ev;
}

StepPackets packets_per_step(const DemoOptions& o) {
    StepPackets p;
    p.layer_stats = 1 + 5 * o.layers + 2; // embed, 5 per block, final norm, lm_head
    p.attn_heads = o.heads * o.layers;
    p.sketches = o.sketch_values > 0 ? o.layers + 1 : 0; // block outputs + lm_head
    p.token_boundaries = 1;
    return p;
}

// ---- simulator ----------------------------------------------------------------------------
Simulator::Simulator(DemoOptions o) : o_(std::move(o)) {}

bool Simulator::finished() const noexcept { return o_.requests != 0 && request_ >= o_.requests; }

std::string Simulator::model_id() const { return "tensortrace-demo/sim-" + std::to_string(o_.layers) + "L"; }

int Simulator::publish_session_meta() {
    char manifest[512];
    std::snprintf(manifest, sizeof manifest,
                  "{\"backend\":\"demo\",\"timing_source\":\"cpu_clock\",\"quant\":\"none\","
                  "\"notes\":\"seeded simulator: %u layers, %u of %u heads traced, prompt %u, "
                  "%u decode tokens per request\"}",
                  o_.layers, o_.heads, o_.model_heads, o_.prompt_len, o_.decode_tokens);
    const std::string id = model_id();
    auto m = make_struct<ttrc_session_meta>();
    m.model_id = id.c_str();
    m.dtype_tag = "bf16";
    m.manifest_json = manifest;
    m.n_layers = o_.layers;
    m.device_kind = TTRC_DEV_CPU;
    m.seed = o_.seed;
    return ttrc_publish_session_meta(&m);
}

void Simulator::work(uint64_t ns) const {
    if (o_.speed <= 0.0 || ns == 0) return;
    const double scaled = double(ns) * o_.speed;
    timespec ts{};
    ts.tv_sec = time_t(scaled / 1e9);
    ts.tv_nsec = long(scaled - double(ts.tv_sec) * 1e9);
    while (clock_nanosleep(CLOCK_MONOTONIC, 0, &ts, &ts) == EINTR) {
    }
}

int Simulator::publish_layer(const std::string& name, const std::vector<float>& values, uint32_t ndim,
                             const int64_t* shape, uint32_t anomaly_mask, float attn_entropy,
                             float attn_max, float attn_sink, bool attn_metrics) {
    auto s = make_struct<ttrc_layer_stats>();
    s.name = name.c_str();
    s.layer_index = TTRC_LAYER_INDEX_AUTO;
    s.layer_kind = TTRC_KIND_AUTO;
    s.device_kind = TTRC_DEV_CPU;
    s.dtype = TTRC_DTYPE_BF16;
    s.phase = TTRC_PHASE_CURRENT;
    s.token_index = TTRC_TOKEN_CURRENT;
    s.shape_ndim = ndim;
    uint64_t numel = 1;
    for (uint32_t d = 0; d < ndim; ++d) {
        s.shape[d] = shape[d];
        numel *= uint64_t(shape[d]);
    }
    const int rc = ttrc_compute_stats_f32(values.data(), values.size(), 0, &s);
    if (rc != TTRC_OK) {
        (void)ttrc_layer_end(name.c_str(), nullptr); // keep the timing stack balanced
        return rc;
    }
    s.numel = numel;
    s.anomaly_mask = anomaly_mask;
    if (attn_metrics) {
        s.attn_entropy = attn_entropy;
        s.attn_max = attn_max;
        s.attn_sink_mass = attn_sink;
        s.attn_total_heads = o_.model_heads;
        s.stats_valid |= TTRC_STATS_ATTN_METRICS;
    }
    return ttrc_layer_end(name.c_str(), &s);
}

int Simulator::publish_sketch(const std::string& name, const std::vector<float>& values, uint64_t numel) {
    if (o_.sketch_values == 0) return TTRC_OK;
    const uint32_t n = uint32_t(std::min<size_t>(o_.sketch_values, values.size()));
    auto k = make_struct<ttrc_sketch>();
    k.name = name.c_str();
    k.layer_index = TTRC_LAYER_INDEX_AUTO;
    k.phase = TTRC_PHASE_CURRENT;
    k.token_index = TTRC_TOKEN_CURRENT;
    k.values = values.data();
    k.count = n;
    k.dtype = TTRC_DTYPE_BF16;
    k.stride = std::max<uint64_t>(1, numel / std::max<uint32_t>(n, 1));
    k.numel = numel;
    return ttrc_publish_sketch(&k);
}

int Simulator::publish_attention(uint32_t layer, uint32_t q_len, uint32_t k_len, bool prefill,
                                 float* entropy, float* max_weight, float* sink_mass) {
    const uint32_t heads = std::max<uint32_t>(o_.heads, 1); // metrics need at least one head
    const bool sink_event = o_.anomalies && !prefill && decode_step_ == kStepSink && layer == clamp_layer(o_, 3);
    const uint32_t sink_head = clamp_head(o_, 2);
    const std::string name = block_name(layer) + ".self_attn";
    double ent_sum = 0.0, sink_sum = 0.0;
    float max_all = 0.0f;
    tile_.assign(size_t(q_len) * k_len, 0.0f);
    for (uint32_t h = 0; h < heads; ++h) {
        Rng rng = stream(o_.seed, request_, token_, layer, kSaltHead + h);
        const uint32_t pattern = (h + layer) % 4;
        const double tau = 1.5 + double(layer % 5);
        const bool sink_now = sink_event && h == sink_head;
        double ent_rows = 0.0, sink_rows = 0.0;
        float max_h = 0.0f;
        for (uint32_t q = 0; q < q_len; ++q) {
            const uint32_t pos = k_len - q_len + q; // absolute position of this query
            float* row = tile_.data() + size_t(q) * k_len;
            double sum = 0.0;
            for (uint32_t k = 0; k < k_len; ++k) {
                double w = 0.0;
                if (k <= pos) {
                    const double dist = double(pos - k);
                    switch (pattern) {
                    case 0: w = std::exp(-dist / tau); break;                               // recency
                    case 1: w = (k == 0 ? 2.5 : 0.0) + std::exp(-dist / (2.0 * tau)); break; // sink + local
                    case 2: w = 1.0; break;                                                 // broad
                    default:                                                                // previous token
                        w = (dist == 1.0 ? 5.0 : 0.0) + (dist == 0.0 ? 1.0 : 0.0) + 0.25 * std::exp(-dist / tau);
                        break;
                    }
                    w *= std::exp(0.2 * rng.normal());
                }
                row[k] = float(w);
                sum += w;
            }
            if (sink_now && pos > 0) { // scripted sink: 92% of the mass on key 0
                const double rest = sum - row[0];
                for (uint32_t k = 1; k <= pos; ++k) row[k] = float(rest > 0.0 ? 0.08 * row[k] / rest : 0.0);
                row[0] = 0.92f;
                sum = 1.0;
            }
            double ent = 0.0;
            for (uint32_t k = 0; k < k_len; ++k) {
                const float p = sum > 0.0 ? float(row[k] / sum) : 0.0f;
                row[k] = p;
                if (p > 0.0f) ent -= double(p) * std::log(double(p));
                max_h = std::max(max_h, p);
            }
            ent_rows += ent;
            sink_rows += row[0];
        }
        const float ent_h = float(ent_rows / q_len);
        const float sink_h = float(sink_rows / q_len);
        ent_sum += ent_h;
        sink_sum += sink_h;
        max_all = std::max(max_all, max_h);
        if (h < o_.heads) {
            auto t = make_struct<ttrc_attn_tile>();
            t.name = name.c_str();
            t.layer_index = int32_t(layer);
            t.phase = prefill ? TTRC_PHASE_PREFILL : TTRC_PHASE_DECODE;
            t.token_index = token_;
            t.head_idx = h;
            t.total_heads = o_.model_heads;
            t.data = tile_.data();
            t.rows = q_len;
            t.cols = k_len;
            t.row_stride = k_len;
            t.q_len = q_len;
            t.k_len = k_len;
            t.entropy = ent_h;
            t.max_weight = max_h;
            t.sink_mass = sink_h;
            t.anomaly_mask = sink_now ? TTRC_ANOM_ATTN_SINK : 0u;
            const int rc = ttrc_publish_attn_tile(&t);
            if (rc != TTRC_OK) return rc;
        }
    }
    *entropy = float(ent_sum / heads);
    *max_weight = max_all;
    *sink_mass = float(sink_sum / heads);
    return TTRC_OK;
}

int Simulator::run_block(uint32_t layer, uint32_t q_len, uint32_t k_len, bool prefill) {
    const double u = (double(layer) + 0.5) / double(o_.layers); // depth fraction
    const double d = prefill ? 0.0 : double(decode_step_);       // decode progress (drift)
    const double f_attn = prefill ? 1.0 + double(o_.prompt_len) / 12.0 : 1.0;
    const double f_mlp = prefill ? 1.0 + double(o_.prompt_len) / 24.0 : 1.0;
    const int64_t shape[3] = {1, int64_t(q_len), int64_t(o_.hidden)};
    const uint64_t numel = uint64_t(q_len) * o_.hidden;
    const std::string block = block_name(layer);
    const bool ev = o_.anomalies && !prefill;
    int rc = TTRC_OK;
    auto check = [&rc](int r) {
        if (rc == TTRC_OK && r != TTRC_OK) rc = r;
    };

    check(ttrc_layer_begin(block.c_str()));

    {
        const std::string name = block + ".input_layernorm";
        Rng rng = stream(o_.seed, request_, token_, layer, kSaltInputNorm);
        check(ttrc_layer_begin(name.c_str()));
        work(uint64_t(35'000 * f_attn));
        fill(buf_, o_.samples, rng, 0.01, 0.95 + 0.05 * u, 0.0);
        check(publish_layer(name, buf_, 3, shape, 0, 0, 0, 0, false));
    }
    {
        const std::string name = block + ".self_attn";
        Rng rng = stream(o_.seed, request_, token_, layer, kSaltAttnOut);
        check(ttrc_layer_begin(name.c_str()));
        work(uint64_t((380'000 + 3'000 * double(k_len)) * f_attn));
        float ent = 0, mx = 0, sink = 0;
        check(publish_attention(layer, q_len, k_len, prefill, &ent, &mx, &sink));
        fill(buf_, o_.samples, rng, 0.0, 0.35 + 0.25 * u, 0.0);
        const bool sink_event = ev && decode_step_ == kStepSink && layer == clamp_layer(o_, 3);
        check(publish_layer(name, buf_, 3, shape, sink_event ? TTRC_ANOM_ATTN_SINK : 0u, ent, mx, sink, true));
    }
    {
        const std::string name = block + ".post_attention_layernorm";
        Rng rng = stream(o_.seed, request_, token_, layer, kSaltPostNorm);
        check(ttrc_layer_begin(name.c_str()));
        work(uint64_t(35'000 * f_attn));
        fill(buf_, o_.samples, rng, 0.01, 1.0, 0.0);
        check(publish_layer(name, buf_, 3, shape, 0, 0, 0, 0, false));
    }
    {
        const std::string name = block + ".mlp";
        Rng rng = stream(o_.seed, request_, token_, layer, kSaltMlp);
        const bool slow = ev && decode_step_ == kStepLatency && layer == clamp_layer(o_, 9);
        check(ttrc_layer_begin(name.c_str()));
        work(uint64_t(820'000 * f_mlp * (slow ? 12.0 : 1.0)));
        const double sparsity = std::min(0.9, 0.28 + 0.12 * u + 0.0015 * d * u);
        fill(buf_, o_.samples, rng, 0.0, 0.75 + 0.35 * u + 0.004 * d * u, sparsity);
        uint32_t mask = slow ? TTRC_ANOM_LATENCY_SPIKE : 0u;
        if (ev && decode_step_ == kStepNaN && layer == clamp_layer(o_, 7)) {
            for (size_t i : {size_t(3), size_t(97), size_t(1001)}) buf_[i % buf_.size()] = std::nanf("");
        }
        if (ev && decode_step_ == kStepOutlier && layer == clamp_layer(o_, 11)) {
            buf_[buf_.size() / 2] = 48.0f;
            mask |= TTRC_ANOM_ABSMAX_Z;
        }
        check(publish_layer(name, buf_, 3, shape, mask, 0, 0, 0, false));
    }

    // The block's own work (residual adds) and its output: the residual stream.
    Rng rng = stream(o_.seed, request_, token_, layer, kSaltBlock);
    work(25'000);
    fill(buf_, o_.samples, rng, 0.0, 0.45 + 0.9 * u + 0.002 * d, 0.0);
    check(publish_sketch(block, buf_, numel));
    check(publish_layer(block, buf_, 3, shape, 0, 0, 0, 0, false));
    return rc;
}

int Simulator::step() {
    if (finished()) return TTRC_OK;
    const bool prefill = !in_request_;
    uint32_t q_len = o_.prompt_len, k_len = o_.prompt_len;
    if (prefill) {
        decode_step_ = 0;
    } else {
        ++decode_step_;
        q_len = 1;
        k_len = o_.prompt_len + decode_step_;
    }
    const uint32_t phase = prefill ? TTRC_PHASE_PREFILL : TTRC_PHASE_DECODE;
    const bool ev = o_.anomalies && !prefill;
    const double p_len = double(o_.prompt_len);
    const int64_t shape[3] = {1, int64_t(q_len), int64_t(o_.hidden)};
    int rc = TTRC_OK;
    auto check = [&rc](int r) {
        if (rc == TTRC_OK && r != TTRC_OK) rc = r;
    };

    check(ttrc_begin_token(token_, phase));
    {
        const std::string name = "model.embed_tokens";
        Rng rng = stream(o_.seed, request_, token_, 0xFFFF, kSaltEmbed);
        check(ttrc_layer_begin(name.c_str()));
        work(uint64_t(120'000 * (prefill ? 1.0 + p_len / 64.0 : 1.0)));
        fill(buf_, o_.samples, rng, 0.0, 0.55, 0.0);
        check(publish_layer(name, buf_, 3, shape, 0, 0, 0, 0, false));
    }
    for (uint32_t layer = 0; layer < o_.layers; ++layer) check(run_block(layer, q_len, k_len, prefill));
    {
        const std::string name = "model.norm";
        Rng rng = stream(o_.seed, request_, token_, 0xFFFF, kSaltFinalNorm);
        check(ttrc_layer_begin(name.c_str()));
        work(uint64_t(35'000 * (prefill ? 1.0 + p_len / 64.0 : 1.0)));
        fill(buf_, o_.samples, rng, 0.0, 1.0, 0.0);
        check(publish_layer(name, buf_, 3, shape, 0, 0, 0, 0, false));
    }
    {
        const std::string name = "lm_head";
        const int64_t logits[3] = {1, int64_t(q_len), int64_t(o_.vocab)};
        Rng rng = stream(o_.seed, request_, token_, 0xFFFF, kSaltLmHead);
        check(ttrc_layer_begin(name.c_str()));
        work(uint64_t(1'100'000 * (prefill ? 1.0 + p_len / 32.0 : 1.0)));
        fill(buf_, o_.samples, rng, -0.6, 1.5, 0.0);
        if (ev && decode_step_ == kStepInf) {
            buf_[5 % buf_.size()] = INFINITY;
            buf_[77 % buf_.size()] = INFINITY;
        }
        check(publish_sketch(name, buf_, uint64_t(q_len) * o_.vocab));
        check(publish_layer(name, buf_, 3, logits, 0, 0, 0, 0, false));
    }
    check(ttrc_end_token(token_, phase, prefill ? o_.prompt_len : 1u, 0));

    ++token_;
    ++steps_;
    in_request_ = prefill ? o_.decode_tokens > 0 : decode_step_ < o_.decode_tokens;
    if (!in_request_) ++request_;
    return rc;
}

} // namespace tt::demo
