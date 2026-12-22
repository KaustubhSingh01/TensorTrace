// Deterministic demo producer: a seeded simulation of a decoder-only transformer that publishes
// through the C ABI (libtensortrace_hook.so) exactly like a real producer does.
//
// Every value is a pure function of (seed, request, token, layer, head): two runs with the same
// options publish bit-identical statistics, attention tiles and sketches. Only the measured
// timings (CPU timing stack, token latencies) differ between runs, because the simulated layer
// work is real sleeping.
//
// Each request is one prefill step (prompt_len tokens, causal prompt_len x prompt_len attention)
// followed by decode_tokens decode steps (1 x K attention, K = prompt_len + step). Token indices
// grow across requests. Scripted anomalies fire at fixed decode steps of every request (see
// scripted_events()).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tt::demo {

struct DemoOptions {
    uint64_t seed = 42;
    uint32_t layers = 16;        // transformer blocks, 1..64
    uint32_t heads = 4;          // AttnHead packets per attention layer and token, 0..16
    uint32_t model_heads = 16;   // heads of the simulated model (attn_total_heads), >= heads
    uint32_t hidden = 2048;      // hidden size (shapes and numel)
    uint32_t ffn = 5632;         // MLP intermediate size
    uint32_t vocab = 32000;      // lm_head output size
    uint32_t prompt_len = 28;    // prefill tokens per request, 1..4096
    uint32_t decode_tokens = 48; // decode steps per request, 0..1000000
    uint32_t requests = 0;       // requests to run; 0 = until stopped
    uint32_t samples = 2048;     // activation samples per LayerStats packet, 16..65536
    uint32_t sketch_values = 256; // ActivationSketch values (0 = no sketches), <= 1024
    double speed = 1.0;          // scale of the simulated layer times; 0 = do not sleep
    bool anomalies = true;       // scripted NaN / Inf / outlier / sink / latency events
};

// "" when the options are usable, else what is wrong.
std::string validate_options(const DemoOptions& o);

// One scripted anomaly: fires at `decode_step` (1-based) of every request.
struct ScriptedEvent {
    uint32_t decode_step;
    uint32_t anomaly_bit; // the TTRC_ANOM_* bit the packet carries
    std::string layer;    // full layer name for the given options
    std::string what;     // human-readable description
};
// The schedule for these options (empty when anomalies are off). Steps beyond decode_tokens
// never fire.
std::vector<ScriptedEvent> scripted_events(const DemoOptions& o);

// Packets one step publishes (for sizing rings and for tests).
struct StepPackets {
    uint32_t layer_stats = 0;
    uint32_t attn_heads = 0;
    uint32_t sketches = 0;
    uint32_t token_boundaries = 1;
    uint32_t total() const noexcept { return layer_stats + attn_heads + sketches + token_boundaries; }
};
StepPackets packets_per_step(const DemoOptions& o);

class Simulator {
public:
    explicit Simulator(DemoOptions o); // o must pass validate_options()

    // Publishes the SessionMeta packet (model id, dtype, layers, seed and a JSON manifest).
    // Returns a TTRC_* code.
    int publish_session_meta();
    // Publishes one step: the prefill of the next request, or its next decode step. Requires an
    // open session (ttrc_session_open). Returns TTRC_OK or the first TTRC_* error.
    int step();

    bool finished() const noexcept; // all requested requests are done (never with requests = 0)
    uint64_t next_token() const noexcept { return token_; }
    uint32_t request() const noexcept { return request_; } // 0-based request of the next step
    bool next_is_prefill() const noexcept { return !in_request_; }
    uint32_t decode_step() const noexcept { return decode_step_; } // of the last step; 0 = prefill
    uint64_t steps_done() const noexcept { return steps_; }
    const DemoOptions& options() const noexcept { return o_; }
    std::string model_id() const;

private:
    int run_block(uint32_t layer, uint32_t q_len, uint32_t k_len, bool prefill);
    int publish_attention(uint32_t layer, uint32_t q_len, uint32_t k_len, bool prefill,
                          float* entropy, float* max_weight, float* sink_mass);
    int publish_layer(const std::string& name, const std::vector<float>& values, uint32_t ndim,
                      const int64_t* shape, uint32_t anomaly_mask, float attn_entropy,
                      float attn_max, float attn_sink, bool attn_metrics);
    int publish_sketch(const std::string& name, const std::vector<float>& values, uint64_t numel);
    void work(uint64_t ns) const; // simulated layer time

    DemoOptions o_;
    uint64_t token_ = 0;
    uint32_t request_ = 0;
    uint32_t decode_step_ = 0; // 1-based decode step being (or last) published; 0 = prefill
    bool in_request_ = false;  // the current request's prefill is done and decode steps remain
    uint64_t steps_ = 0;
    std::vector<float> buf_;
    std::vector<float> tile_;
};

} // namespace tt::demo
