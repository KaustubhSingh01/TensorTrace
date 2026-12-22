// Cross-run diff (P3.3): two recordings of the same prompt and seed, typically a reference
// (run A) and a quantized or lower-precision candidate (run B).
//
// Alignment. LayerStats packets, ActivationSketch packets and TokenBoundary packets are
// matched by (packet type, phase, token_index, layer_name) and, when a key repeats (a module
// called twice in one step, or a token index reused by a later request), by the order of
// its occurrences. AttnHead and SessionMeta packets are not aligned: the per-layer attention
// metrics are on LayerStats, the manifest is in the file header.
//
// Per layer (B - A over the aligned pairs): inclusive time, mean, rms, |x| max, sparsity and
// attention entropy deltas, NaN / Inf counts, and over the activation sketches (fixed-stride
// samples of the same tensor) the exact SNR, cosine similarity, relative L2 error, max abs
// difference and outlier amplification, summed in double over every value pair.
#pragma once

#include "tensortrace/exporters.hpp"
#include "tensortrace/protocol.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace tt {

// One scalar metric over aligned pairs (a = run A, b = run B). Pairs where both values are
// finite are summed; a value that is non-finite in one run only (or a different non-finite
// value in each) is counted in nonfinite_diff, the same NaN / infinity in both in
// nonfinite_same.
struct MetricDelta {
    uint64_t n = 0;
    uint64_t nonfinite_same = 0;
    uint64_t nonfinite_diff = 0;
    double sum_a = 0.0, sum_b = 0.0;
    double max_abs_delta = 0.0; // max |b - a| over the finite pairs

    void add(double a, double b) noexcept;
    double mean_a() const noexcept; // NaN when n == 0
    double mean_b() const noexcept;
    double delta() const noexcept; // mean_b - mean_a
    // (sum_b - sum_a) / |sum_a|: 0 when both sums are 0, +-inf when only sum_a is 0, NaN
    // when n == 0.
    double rel() const noexcept;
};

// Exact comparison of aligned activation sketches. With e = b - a over the value pairs that
// are finite in both runs:
//   snr_db                10 * log10(sum a^2 / sum e^2)
//   cosine                sum a*b / sqrt(sum a^2 * sum b^2)
//   rel_l2                sqrt(sum e^2 / sum a^2)
//   max_abs_diff          max |e|
//   outlier_amplification max |b| / max |a|
// Edge cases: e == 0 gives snr +inf and rel_l2 0; a == 0 != e gives snr -inf and rel_l2
// +inf; cosine is 1 when a and b are both all zero and 0 when only one is; amplification is
// 1 when both maxima are 0 and +inf when only max |a| is. A value finite in one run only is
// an unbounded error: snr -inf, rel_l2 / max_abs_diff +inf, cosine NaN (the amplification
// stays over the finite pairs). Every metric is NaN when no finite value pair was compared
// and none diverged.
struct SketchDelta {
    uint64_t pairs = 0;          // sketches compared
    uint64_t values = 0;         // value pairs finite in both runs
    uint64_t nonfinite_same = 0; // value pairs that are the same NaN / infinity in both runs
    uint64_t nonfinite_diff = 0; // value pairs finite in one run only, or different non-finite
    uint64_t mismatched = 0;     // aligned sketches of another length, stride or size: skipped
    double sum_aa = 0.0, sum_bb = 0.0, sum_ab = 0.0, sum_ee = 0.0;
    double max_abs_e = 0.0, max_abs_a = 0.0, max_abs_b = 0.0;

    void add(const float* a, const float* b, size_t n) noexcept; // one sketch pair
    void merge(const SketchDelta& o) noexcept;                   // pooled: as if concatenated
    double snr_db() const noexcept;
    double cosine() const noexcept;
    double rel_l2() const noexcept;
    double max_abs_diff() const noexcept;
    double outlier_amplification() const noexcept;
    // Every compared value pair is equal (and at least one sketch pair was compared).
    bool identical() const noexcept { return pairs > 0 && sum_ee == 0.0 && nonfinite_diff == 0; }
    // Something finite was compared, or a value diverged: the metrics say something.
    bool measured() const noexcept { return values > 0 || nonfinite_diff > 0; }
};

struct LayerDiff {
    std::string name;
    uint8_t kind = 0;            // layer_kind of the first packet seen
    uint64_t stat_pairs = 0;     // aligned LayerStats packets
    uint64_t unmatched_a = 0;    // LayerStats / sketches of A without a counterpart in B
    uint64_t unmatched_b = 0;    // ... of B without a counterpart in A
    MetricDelta time_ns;         // inclusive time, pairs where both runs timed the call
    MetricDelta mean, rms, abs_max, sparsity; // pairs where both have TTRC_STATS_BASIC
    MetricDelta attn_entropy;    // pairs where both have TTRC_STATS_ATTN_METRICS
    uint64_t nan_a = 0, nan_b = 0, inf_a = 0, inf_b = 0; // nan_count / inf_count of its
                                                         // LayerStats and AttnHead packets
    SketchDelta sketch;
    // The aligned sketch pair with the largest relative L2 error (diverged values first).
    bool has_worst = false;
    uint64_t worst_token = 0;
    uint8_t worst_phase = 0;
    double worst_snr_db = 0.0, worst_cosine = 0.0, worst_rel_l2 = 0.0;
};

struct DiffRun {
    std::string path;
    RunManifest manifest;
    uint64_t packets = 0, layer_stats = 0, attn_heads = 0, sketches = 0, token_boundaries = 0;
    uint64_t nan_values = 0, inf_values = 0; // nan_count / inf_count of LayerStats + AttnHead
    uint64_t sketch_nonfinite = 0;           // NaN / Inf values in its activation sketches
    uint64_t unmatched = 0;                  // LayerStats / sketches / tokens with no counterpart
    uint64_t sanitized = 0, skipped = 0;     // from the file reader
    std::string first_nonfinite_layer;       // first layer with a NaN / Inf ("" if none)
};

struct DiffOptions {
    bool fail_on_nan = false;          // fail when run B has any NaN or Inf value
    std::optional<double> max_l2;      // fail when a layer's relative L2 error exceeds it
    std::optional<double> min_cosine;  // fail when a layer's cosine similarity is below it
};

struct DiffGate {
    std::string name;  // "fail_on_nan", "max_l2", "min_cosine"
    double threshold = 0.0;
    bool ok = true;
    double value = 0.0; // the worst value (fail_on_nan: B's non-finite values); NaN if none
    std::string layer;  // where the worst value is ("" if none)
    std::string detail; // one line for people
};

struct DiffResult {
    DiffRun a, b;
    std::vector<LayerDiff> layers; // order of first appearance: A's, then layers only in B
    SketchDelta overall;           // every compared sketch, pooled
    MetricDelta token_time_ns;     // TokenBoundary latencies of the aligned steps
    uint64_t stat_pairs = 0, sketch_pairs = 0, token_pairs = 0;
    uint64_t sketch_mismatched = 0;
    std::vector<std::string> warnings;
    std::vector<DiffGate> gates; // in the order fail_on_nan, max_l2, min_cosine (those set)
    bool ok = true;              // every gate passed
};

// Feed every packet of run A, then every packet of run B, then call finish() once.
class DiffBuilder {
public:
    DiffBuilder();
    void add_a(const PacketPayload& p);
    void add_b(const PacketPayload& p);
    DiffRun& run_a() noexcept { return r_.a; }
    DiffRun& run_b() noexcept { return r_.b; }
    DiffResult finish(const DiffOptions& o);

private:
    struct StatEntry {
        uint32_t layer = 0;
        bool matched = false;
        uint32_t stats_valid = 0;
        uint64_t inclusive_ns = 0;
        float mean = 0.f, rms = 0.f, abs_max = 0.f, sparsity = 0.f, attn_entropy = 0.f;
    };
    struct SketchEntry {
        uint32_t layer = 0;
        bool matched = false;
        uint64_t stride = 0, numel = 0;
        std::vector<float> values;
    };
    struct TokenEntry {
        bool matched = false;
        uint64_t inclusive_ns = 0;
    };
    void add(bool side_b, const PacketPayload& p);
    uint32_t layer_id(const PacketPayload& p);
    std::string key(const PacketPayload& p, bool side_b);
    void note_nonfinite(bool side_b, uint32_t layer, uint64_t nan, uint64_t inf);
    void compare_stats(const StatEntry& a, const PacketPayload& b);
    void compare_sketch(const SketchEntry& a, const PacketPayload& b);

    DiffResult r_;
    std::unordered_map<std::string, uint32_t> layer_ids_;
    std::unordered_map<std::string, uint32_t> occurrences_a_, occurrences_b_;
    std::unordered_map<std::string, uint32_t> stat_index_, sketch_index_, token_index_;
    std::vector<StatEntry> stats_;
    std::vector<SketchEntry> sketches_;
    std::vector<TokenEntry> tokens_;
};

// Reads both files completely (A first). False with `error` set when a file cannot be opened
// or is damaged (a truncated record, a bad length or a checksum mismatch): a verdict on part
// of a run is not given.
bool diff_files(const std::string& path_a, const std::string& path_b, const DiffOptions& o, DiffResult& out,
                std::string& error);

std::string diff_to_json(const DiffResult& r);  // one RFC 8259 object; non-finite -> null
std::string diff_to_table(const DiffResult& r); // the human-readable report (ASCII)

} // namespace tt
