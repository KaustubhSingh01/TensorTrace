// Adaptive anomaly detection (audit H4, M2, M4, S3-5).
//
// A packet is judged against its own layer's recent behaviour, never against a fixed global
// threshold such as the v1 "|x| > 6.0" rule. One detector serves the live TUI (SessionState
// over the ring) and the offline analysis of a recording (replay, export), so the same packets
// and thresholds always give the same verdicts.
//
// Point checks run per series: (layer name, phase) for LayerStats packets, (layer name, phase,
// head) for AttnHead packets. Every metric of a series keeps a RobustBaseline:
//   warmup   the first `warmup` samples only train the baseline
//   Welford  online mean / variance of the learned values (shown next to the robust figures)
//   EWMA     centre c that follows slow trends (weight `ewma_alpha` for the newest sample)
//   MAD      robust scale of the last `mad_window` residuals r = x - c, each taken before the
//            update:  z = (r - median(R)) / max(1.4826 * MAD(R), floor)
// A check fires when z passes `z` in the check's direction and an effect-size guard holds, so
// a very steady series does not alarm on a tiny change:
//   ABSMAX_Z               log |x|max    upward    and |x|max >= absmax_ratio x baseline
//   LATENCY_SPIKE          log time      upward    and time >= latency_ratio x baseline
//                          (exclusive time when the producer measured it, else inclusive)
//   ATTN_ENTROPY_COLLAPSE  entropy       downward  and H <= entropy_ratio x baseline
//   ATTN_SINK              sink mass     upward    and mass >= sink_mass
// The baseline learns a winsorized value (the residual clamped to the z band), so one spike
// cannot poison it. kRelearnAfter consecutive out-of-band samples (either direction) are a
// regime change: the metric starts over with a new warmup instead of alarming forever.
//
// Drift checks run per (layer name, phase) over the rolling per-token windows [t-W+1, t] and
// [t-2W+1, t-W] (SessionState::layer_drift), never over decaying cumulative averages:
//   RMS_DRIFT       |change of the window mean rms| >= rms_drift x |previous window mean|
//   SPARSITY_SHIFT  |change of the window mean sparsity| >= sparsity_shift
// Both need two full windows and a change of at least drift_z standard errors (Welch). Both are
// edge-triggered: one alarm per crossing, re-armed once the change falls below half the
// threshold.
//
// From the counts, for every packet type: NAN when nan_count > 0, INF when inf_count > 0.
// OOM_FALLBACK and QUANT_ERROR are explicit producer bits: passed through, never inferred.
//
// Not thread-safe: the owner serializes calls (SessionState does).
#pragma once

#include "tensortrace/c_api.h"
#include "tensortrace/protocol.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tt {

// Welford mean / variance over finite values; non-finite values are only counted.
struct RunningStats {
    uint64_t n = 0;
    uint64_t nonfinite = 0;
    double mean = 0.0;
    double m2 = 0.0;
    double min = std::numeric_limits<double>::infinity();
    double max = -std::numeric_limits<double>::infinity();

    void add(double x) noexcept;
    double variance() const noexcept { return n > 1 ? m2 / double(n - 1) : 0.0; }
    double stddev() const noexcept;
    bool empty() const noexcept { return n == 0; }
};

// Aggregate of one window of per-token samples (one phase only).
struct WindowSummary {
    size_t tokens = 0;
    uint64_t first_token = 0, last_token = 0;
    RunningStats inclusive_ns, flame_ns, mean, rms, abs_max, sparsity, attn_entropy;
    float max_abs_max = 0; // the window's largest activation
};

// Current window [t-W+1, t] versus the previous one [t-2W+1, t-W] of the newest phase.
struct LayerDrift {
    bool valid = false; // both windows hold at least 2 tokens
    WindowSummary current, previous;
    double rms_delta = 0;       // mean rms: current - previous
    double abs_max_delta = 0;   // real MaxAct delta: max |x| current - max |x| previous
    double sparsity_delta = 0;  // mean sparsity: current - previous
    double latency_ratio = 0;   // mean inclusive time: current / previous (0 if unknown)
};

// The adaptive checks the detector can run (TTRC_ANOM_* bits).
inline constexpr uint32_t kAdaptiveChecks = TTRC_ANOM_ABSMAX_Z | TTRC_ANOM_RMS_DRIFT | TTRC_ANOM_SPARSITY_SHIFT |
                                            TTRC_ANOM_ATTN_ENTROPY_COLLAPSE | TTRC_ANOM_ATTN_SINK |
                                            TTRC_ANOM_LATENCY_SPIKE;
// Consecutive out-of-band samples after which a metric re-learns its baseline.
inline constexpr uint32_t kRelearnAfter = 4;
// Largest score reported (a perfectly steady drift window would otherwise give infinity).
inline constexpr double kScoreCap = 1e9;

struct AnomalyConfig {
    uint32_t checks = kAdaptiveChecks; // adaptive checks to run; 0 = only NaN / Inf from counts
    uint32_t warmup = 8;               // samples a metric learns before it may alarm, 2..100000
    uint32_t mad_window = 32;          // residuals kept for the MAD scale, 4..256
    double ewma_alpha = 0.1;           // weight of the newest sample in the EWMA centre, (0, 1]
    double z = 6.0;                    // robust z-score threshold, 1..1000
    double absmax_ratio = 2.0;         // ABSMAX_Z: |x|max >= ratio x baseline, >= 1
    double latency_ratio = 5.0;        // LATENCY_SPIKE: time >= ratio x baseline, >= 1 (5: OS
                                       // jitter adds ~0.3-2 ms, i.e. 3-4x on 0.2 ms layers)
    double entropy_ratio = 0.5;        // ATTN_ENTROPY_COLLAPSE: H <= ratio x baseline, 0..1
    double sink_mass = 0.5;            // ATTN_SINK: sink mass >= this, 0..1
    double rms_drift = 0.25;           // RMS_DRIFT: relative change of the window mean, > 0
    double sparsity_shift = 0.15;      // SPARSITY_SHIFT: change of the window mean, 0..1
    double drift_z = 4.0;              // drift: change in standard errors (Welch), 0..1000
    size_t max_series = size_t(1) << 16; // memory guard against hostile producers
};

// "" when the configuration is usable, else what is wrong.
std::string validate_anomaly_config(const AnomalyConfig& c);
// "absmax,latency,entropy,sink,rms,sparsity" for the given checks ("none" for 0).
std::string anomaly_checks_str(uint32_t checks);

// Command-line options of the detector, shared by every command that analyses packets.
// Returns 1 when `flag` is one of them and `value` was applied, 0 when `flag` is not one of
// them, -1 when the value is invalid (*err says why). window_tokens receives --drift-window.
int parse_anomaly_option(std::string_view flag, std::string_view value, AnomalyConfig& c, size_t& window_tokens,
                         std::string* err);
std::string_view anomaly_options_help(); // usage lines for those options

// Warmup + Welford + EWMA centre + MAD scale of one metric of one series.
class RobustBaseline {
public:
    struct Score {
        bool ready = false; // past warmup: the check may fire
        double z = 0;       // robust z-score of the value
        double center = 0;  // expected value: EWMA + median residual (check units)
        double scale = 0;   // robust scale used (check units)
    };
    // floor = max(floor_abs, floor_rel x |centre|) keeps z finite for a perfectly steady series.
    Score score(double x, const AnomalyConfig& c, double floor_abs, double floor_rel) const;
    // Learns x, winsorized to the z band once ready; kRelearnAfter consecutive out-of-band
    // samples restart the metric from x.
    void learn(double x, const Score& s, const AnomalyConfig& c);
    uint64_t samples() const noexcept { return n_; }
    double ewma() const noexcept { return ewma_; }
    const RunningStats& welford() const noexcept { return welford_; }
    uint64_t relearned() const noexcept { return relearned_; } // regime changes so far

private:
    void restart() noexcept;
    uint64_t n_ = 0;
    double ewma_ = 0;
    RunningStats welford_;
    std::vector<float> resid_; // ring of the newest mad_window residuals
    size_t pos_ = 0;
    uint32_t out_run_ = 0;
    uint64_t relearned_ = 0;
};

// One series: point-check baselines, the newest scores, and the drift latches.
struct SeriesState {
    RobustBaseline absmax, latency, entropy, sink; // check units: log |x|max, log ns, nats, mass
    RobustBaseline::Score last_absmax, last_latency, last_entropy, last_sink;
    bool rms_armed = true, sparsity_armed = true; // drift: may fire on the next crossing
    bool drift_full = false;    // the newest drift evaluation had two full windows
    double rms_change = 0;      // newest relative change of the window mean rms
    double rms_se = 0;          // ... in standard errors
    double sparsity_change = 0; // newest absolute change of the window mean sparsity
    double sparsity_se = 0;
    uint64_t alarms = 0;        // adaptive alarms of this series
};

// The adaptive finding behind an alarm.
struct AnomalyFinding {
    uint32_t bit = 0;    // TTRC_ANOM_* (0 = none)
    double value = 0;    // seen: |x|max, ns, nats, mass; drift: current window mean
    double expected = 0; // baseline in the same units; drift: previous window mean
    double score = 0;    // robust z (magnitude); drift: standard errors of the change
};

class AnomalyDetector {
public:
    explicit AnomalyDetector(AnomalyConfig c = {});
    const AnomalyConfig& config() const noexcept { return cfg_; }
    void reset(); // forget every series (a new session)

    // NaN / Inf from the counts of any packet, and the point checks of LayerStats and AttnHead
    // packets. Returns the bits the detector sets (the producer's own bits are not repeated);
    // *strongest receives the adaptive finding with the largest score (bit 0 when none).
    uint32_t observe(const PacketPayload& p, AnomalyFinding* strongest = nullptr);
    // Drift checks of one layer whose rolling windows (window_tokens each) just took a sample.
    uint32_t observe_drift(std::string_view layer, uint8_t phase, const LayerDrift& d, size_t window_tokens,
                           AnomalyFinding* strongest = nullptr);

    // The series of (layer, phase, head); head -1 = the layer's LayerStats. nullptr if unseen.
    const SeriesState* series(std::string_view layer, uint8_t phase, int32_t head = -1) const;
    size_t series_count() const noexcept { return series_.size(); }
    uint64_t series_dropped() const noexcept { return dropped_; } // max_series reached
    uint64_t alarms() const noexcept { return alarms_; }          // packets given adaptive bits

private:
    SeriesState* series_for(std::string_view layer, uint8_t phase, int32_t head);

    AnomalyConfig cfg_;
    std::unordered_map<std::string, SeriesState> series_; // key: name '\0' phase head
    uint64_t dropped_ = 0;
    uint64_t alarms_ = 0;
};

} // namespace tt
