// Adaptive anomaly detector (P3.1, audit H4 / M2 / M4 / S3-5).
//   * RobustBaseline math by hand: Welford, median / MAD, the robust z, warmup, winsorizing
//     and the relearn after a regime change
//   * every point check: a synthetic baseline plus a sudden spike fires once, at the spike;
//     the effect-size guards hold back statistically large but small changes
//   * zero false positives on normal variance (seeded noise and slow trends, 48,000 packets),
//     then the same stream with injected faults: exactly those are reported
//   * drift over rolling windows (never cumulative averages), edge-triggered and re-armed
//   * SessionState: one merged mask, the anomaly log carries the finding, explicit producer
//     bits pass through, a new epoch forgets the baselines
//   * the command-line options shared by the CLI commands
#include "tensortrace/anomaly.hpp"
#include "tensortrace/c_api.h"
#include "tensortrace/session_state.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

int g_pass = 0, g_fail = 0;

void check(bool cond, const std::string& msg) {
    std::printf("  %s  %s\n", cond ? "PASS" : "FAIL", msg.c_str());
    ++(cond ? g_pass : g_fail);
}
#define CHECK(cond, msg) check((cond), (msg))

bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

uint64_t g_id = 1;
uint64_t g_mono = 1000;

tt::PacketPayload layer_packet(const std::string& name, uint64_t token, uint8_t phase = TTRC_PHASE_DECODE) {
    tt::PacketPayload p{};
    p.packet_id = g_id++;
    p.producer_epoch = 1;
    p.packet_type = TTRC_PKT_LAYER_STATS;
    std::snprintf(p.layer_name, sizeof p.layer_name, "%s", name.c_str());
    p.layer_index = -1;
    p.token_index = token;
    p.phase = phase;
    p.t_mono_ns = g_mono += 1000;
    p.t_real_ns = 1766361600000000000ull + g_mono;
    p.stats_valid = TTRC_STATS_BASIC | TTRC_STATS_EXCLUSIVE_VALID;
    p.abs_max = 3.0f;
    p.max_val = 3.0f;
    p.min_val = -3.0f;
    p.rms = 1.0f;
    p.sparsity = 0.3f;
    p.inclusive_ns = 100000;
    p.exclusive_ns = 100000;
    return p;
}

tt::PacketPayload head_packet(const std::string& name, uint64_t token, uint16_t head, float entropy, float sink) {
    tt::PacketPayload p = layer_packet(name, token);
    p.packet_type = TTRC_PKT_ATTN_HEAD;
    p.stats_valid = TTRC_STATS_ATTN_METRICS;
    p.attn_head_idx = head;
    p.attn_total_heads = 16;
    p.attn_entropy = entropy;
    p.attn_sink_mass = sink;
    p.attn_max = sink;
    p.inclusive_ns = p.exclusive_ns = 0;
    return p;
}

// ---- RobustBaseline by hand ----------------------------------------------------------------
void test_baseline_math() {
    std::printf("\n[RobustBaseline: Welford, median / MAD, robust z, winsorizing, relearn]\n");
    tt::RunningStats w;
    for (double x : {2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0}) w.add(x);
    w.add(std::nan(""));
    w.add(INFINITY);
    CHECK(w.n == 8 && w.nonfinite == 2 && near(w.mean, 5.0, 1e-12) && near(w.variance(), 32.0 / 7.0, 1e-12) &&
              w.min == 2.0 && w.max == 9.0,
          "Welford: mean 5, sample variance 32/7, extremes, non-finite only counted");

    tt::AnomalyConfig c;
    c.warmup = 4;
    c.ewma_alpha = 0.5;
    c.mad_window = 8;
    c.z = 3.0;
    tt::RobustBaseline b;
    for (double x : {10.0, 12.0, 10.0, 12.0}) b.learn(x, b.score(x, c, 0.0, 0.0), c);
    // EWMA 10 -> 11 -> 10.5 -> 11.25; residuals {2, -1, 1.5}: median 1.5, MAD median{0.5, 2.5, 0} = 0.5.
    CHECK(b.samples() == 4 && near(b.ewma(), 11.25, 1e-12) && near(b.welford().mean, 11.0, 1e-12),
          "EWMA 11.25 after 10, 12, 10, 12 (alpha 0.5); Welford mean 11");
    const tt::RobustBaseline::Score s = b.score(20.0, c, 0.0, 0.0);
    CHECK(s.ready && near(s.center, 12.75, 1e-12) && near(s.scale, 1.4826 * 0.5, 1e-12) &&
              near(s.z, (20.0 - 12.75) / (1.4826 * 0.5), 1e-9),
          "robust z = (x - (EWMA + median r)) / (1.4826 MAD) = " + std::to_string(s.z));
    b.learn(20.0, s, c);
    // Winsorized: r = 8.75 is clamped to median + z * scale = 1.5 + 3 * 0.7413 = 3.7239.
    CHECK(near(b.ewma(), 11.25 + 0.5 * (1.5 + 3.0 * 1.4826 * 0.5), 1e-6),
          "a spike is learned clamped to the z band: EWMA " + std::to_string(b.ewma()) + ", not 15.625");

    tt::RobustBaseline warm;
    const tt::RobustBaseline::Score w0 = warm.score(5.0, c, 0.1, 0.0);
    warm.learn(5.0, w0, c);
    const tt::RobustBaseline::Score w1 = warm.score(500.0, c, 0.1, 0.0);
    CHECK(!w0.ready && !w1.ready, "no verdict during warmup, whatever the value");

    // A regime change: kRelearnAfter consecutive out-of-band samples restart the metric.
    tt::RobustBaseline r;
    for (double x : {10.0, 12.0, 10.0, 12.0}) r.learn(x, r.score(x, c, 0.0, 0.0), c);
    int out_of_band = 0;
    for (int i = 0; i < int(tt::kRelearnAfter); ++i) {
        const tt::RobustBaseline::Score sc = r.score(100.0, c, 0.0, 0.0);
        if (sc.ready && std::fabs(sc.z) >= c.z) ++out_of_band;
        r.learn(100.0, sc, c);
    }
    CHECK(out_of_band == int(tt::kRelearnAfter) && r.relearned() == 1 && r.samples() == 1 && r.ewma() == 100.0,
          "4 consecutive out-of-band samples: the metric restarts at the new level");
    // Floors keep z finite for a perfectly steady series.
    tt::RobustBaseline flat;
    for (int i = 0; i < 10; ++i) flat.learn(1.0, flat.score(1.0, c, 0.05, 0.0), c);
    const tt::RobustBaseline::Score f = flat.score(1.2, c, 0.05, 0.0);
    CHECK(f.ready && near(f.scale, 0.05, 1e-12) && near(f.z, 4.0, 1e-9), "MAD 0: the floor is the scale (z = 0.2 / 0.05)");
}

// ---- point checks --------------------------------------------------------------------------
// Feeds n baseline tokens (1..n) through `make`, then one spike token; returns the bits of every
// observe() call in token order.
std::vector<uint32_t> run_series(tt::AnomalyDetector& d, int n, const std::function<tt::PacketPayload(uint64_t, bool)>& make,
                                 tt::AnomalyFinding* spike_finding) {
    std::vector<uint32_t> bits;
    for (int t = 1; t <= n + 1; ++t) {
        tt::AnomalyFinding f;
        bits.push_back(d.observe(make(uint64_t(t), t == n + 1), &f));
        if (t == n + 1 && spike_finding != nullptr) *spike_finding = f;
    }
    return bits;
}

int count_bit(const std::vector<uint32_t>& v, uint32_t bit, size_t first, size_t last) {
    int n = 0;
    for (size_t i = first; i < last && i < v.size(); ++i) n += (v[i] & bit) != 0;
    return n;
}

void test_point_checks() {
    std::printf("\n[point checks: synthetic baseline + sudden spike]\n");
    std::mt19937_64 rng(20261222);
    std::normal_distribution<double> N(0.0, 1.0);

    {
        tt::AnomalyDetector d;
        tt::AnomalyFinding f;
        const auto v = run_series(d, 40, [&](uint64_t t, bool spike) {
            tt::PacketPayload p = layer_packet("model.layers.0.mlp", t);
            p.abs_max = spike ? 30.0f : float(3.0 * std::exp(0.05 * N(rng)));
            return p;
        }, &f);
        CHECK(count_bit(v, TTRC_ANOM_ABSMAX_Z, 0, 40) == 0 && (v[40] & TTRC_ANOM_ABSMAX_Z) != 0,
              "ABSMAX_Z: 40 normal tokens quiet, the 10x activation flagged");
        CHECK(f.bit == TTRC_ANOM_ABSMAX_Z && f.value == 30.0 && near(f.expected, 3.0, 0.3) && f.score >= 6.0,
              "finding: |x|max 30 against a baseline near 3, z " + std::to_string(f.score));
    }
    {
        // Statistically far (z > 6 against 2 % noise) but only 1.5x: the effect-size guard holds.
        tt::AnomalyDetector d;
        const auto v = run_series(d, 40, [&](uint64_t t, bool spike) {
            tt::PacketPayload p = layer_packet("model.layers.1.mlp", t);
            p.abs_max = spike ? 4.5f : float(3.0 * std::exp(0.02 * N(rng)));
            return p;
        }, nullptr);
        CHECK(count_bit(v, TTRC_ANOM_ABSMAX_Z, 0, 41) == 0, "ABSMAX_Z needs |x|max >= 2x its baseline: 1.5x is not flagged");
    }
    {
        tt::AnomalyDetector d;
        tt::AnomalyFinding f;
        const auto v = run_series(d, 40, [&](uint64_t t, bool spike) {
            tt::PacketPayload p = layer_packet("model.layers.2.self_attn", t);
            p.exclusive_ns = spike ? 2'000'000 : uint64_t(200'000.0 * std::exp(0.1 * N(rng)));
            p.inclusive_ns = p.exclusive_ns + 50'000;
            return p;
        }, &f);
        CHECK(count_bit(v, TTRC_ANOM_LATENCY_SPIKE, 0, 40) == 0 && (v[40] & TTRC_ANOM_LATENCY_SPIKE) != 0 &&
                  f.bit == TTRC_ANOM_LATENCY_SPIKE && f.value == 2e6 && near(f.expected, 2e5, 3e4),
              "LATENCY_SPIKE: a 10x exclusive time is flagged against its own baseline");
    }
    {
        // Without TTRC_STATS_EXCLUSIVE_VALID the inclusive time is the one judged.
        tt::AnomalyDetector d;
        const auto v = run_series(d, 30, [&](uint64_t t, bool spike) {
            tt::PacketPayload p = layer_packet("model.layers.3", t);
            p.stats_valid = TTRC_STATS_BASIC;
            p.exclusive_ns = 0;
            p.inclusive_ns = spike ? 4'000'000 : uint64_t(400'000.0 * std::exp(0.1 * N(rng)));
            return p;
        }, nullptr);
        CHECK((v[30] & TTRC_ANOM_LATENCY_SPIKE) != 0 && count_bit(v, TTRC_ANOM_LATENCY_SPIKE, 0, 30) == 0,
              "LATENCY_SPIKE on inclusive time when no exclusive time was measured");
    }
    {
        tt::AnomalyDetector d;
        const auto v = run_series(d, 40, [&](uint64_t t, bool spike) {
            tt::PacketPayload p = layer_packet("model.layers.4.mlp", t);
            p.exclusive_ns = spike ? 800'000 : uint64_t(200'000.0 * std::exp(0.05 * N(rng)));
            return p;
        }, nullptr);
        CHECK(count_bit(v, TTRC_ANOM_LATENCY_SPIKE, 0, 41) == 0, "LATENCY_SPIKE needs 5x its baseline: 4x is not flagged");
    }
    {
        // Per head: head 2 collapses, heads 0 and 1 stay normal.
        tt::AnomalyDetector d;
        int head2 = 0, others = 0, sink_bits = 0;
        uint32_t spike_bits = 0;
        tt::AnomalyFinding f;
        for (uint64_t t = 1; t <= 41; ++t) {
            for (uint16_t h = 0; h < 3; ++h) {
                const bool spike = t == 41 && h == 2;
                const float ent = spike ? 0.4f : float(2.5 + 0.2 * h + 0.03 * N(rng));
                tt::AnomalyFinding g;
                const uint32_t b = d.observe(head_packet("model.layers.5.self_attn", t, h, ent, 0.2f), &g);
                if (spike) {
                    spike_bits = b;
                    f = g;
                }
                if ((b & TTRC_ANOM_ATTN_ENTROPY_COLLAPSE) != 0) (h == 2 && t == 41 ? head2 : others)++;
                sink_bits += (b & TTRC_ANOM_ATTN_SINK) != 0;
            }
        }
        CHECK(head2 == 1 && others == 0 && (spike_bits & TTRC_ANOM_ATTN_ENTROPY_COLLAPSE) != 0,
              "ATTN_ENTROPY_COLLAPSE per head: only head 2's drop from 2.9 to 0.4 nats");
        CHECK(f.bit == TTRC_ANOM_ATTN_ENTROPY_COLLAPSE && near(f.value, 0.4, 1e-6) && near(f.expected, 2.9, 0.1) &&
                  sink_bits == 0,
              "finding: H 0.4 against about 2.9; no sink alarm from a steady sink mass");
        CHECK(d.series("model.layers.5.self_attn", TTRC_PHASE_DECODE, 2) != nullptr &&
                  d.series("model.layers.5.self_attn", TTRC_PHASE_DECODE, -1) == nullptr,
              "AttnHead packets keep one series per head");
    }
    {
        tt::AnomalyDetector d;
        int fired = 0, small_fired = 0;
        for (uint64_t t = 1; t <= 41; ++t) {
            const float sink0 = t == 41 ? 0.9f : float(0.2 + 0.01 * N(rng));
            const float sink1 = t == 41 ? 0.45f : float(0.3 + 0.005 * N(rng)); // z far beyond 6, mass below 0.5
            fired += (d.observe(head_packet("model.layers.6.self_attn", t, 0, 2.0f, sink0)) & TTRC_ANOM_ATTN_SINK) != 0;
            small_fired +=
                (d.observe(head_packet("model.layers.6.self_attn", t, 1, 2.0f, sink1)) & TTRC_ANOM_ATTN_SINK) != 0;
        }
        CHECK(fired == 1 && small_fired == 0, "ATTN_SINK: 0.2 -> 0.9 flagged; 0.3 -> 0.45 stays below the 0.5 mass floor");
    }
    {
        tt::AnomalyDetector d;
        tt::PacketPayload sk = layer_packet("model.layers.7", 3);
        sk.packet_type = TTRC_PKT_ACTIVATION_SKETCH;
        sk.nan_count = 2;
        tt::PacketPayload tb = layer_packet("token", 3);
        tb.packet_type = TTRC_PKT_TOKEN_BOUNDARY;
        tb.inf_count = 1;
        CHECK(d.observe(sk) == TTRC_ANOM_NAN && d.observe(tb) == TTRC_ANOM_INF && d.alarms() == 0,
              "NaN / Inf from the counts of any packet type (not adaptive alarms)");
    }
    {
        // A fresh series is quiet through its warmup even if it starts with a spike.
        tt::AnomalyDetector d;
        int fired = 0;
        for (uint64_t t = 1; t <= 8; ++t) {
            tt::PacketPayload p = layer_packet("model.layers.8.mlp", t);
            p.abs_max = t == 3 ? 300.0f : 3.0f;
            fired += (d.observe(p) & tt::kAdaptiveChecks) != 0;
        }
        CHECK(fired == 0, "warmup: the first 8 samples never alarm");
    }
    {
        // A permanent level shift: kRelearnAfter alarms, then the new level is the baseline.
        tt::AnomalyDetector d;
        std::vector<uint32_t> v;
        for (uint64_t t = 1; t <= 80; ++t) {
            tt::PacketPayload p = layer_packet("model.layers.9.mlp", t);
            p.abs_max = float((t <= 30 ? 3.0 : 30.0) * std::exp(0.03 * N(rng)));
            v.push_back(d.observe(p));
        }
        const int alarms = count_bit(v, TTRC_ANOM_ABSMAX_Z, 0, v.size());
        CHECK(alarms == int(tt::kRelearnAfter) && count_bit(v, TTRC_ANOM_ABSMAX_Z, 30, 34) == int(tt::kRelearnAfter),
              "level shift 3 -> 30: " + std::to_string(alarms) + " alarms (tokens 31-34), then the new level is learned");
        const tt::SeriesState* s = d.series("model.layers.9.mlp", TTRC_PHASE_DECODE);
        CHECK(s != nullptr && s->absmax.relearned() == 1 && near(std::exp(s->absmax.ewma()), 30.0, 3.0),
              "one relearn; the baseline sits at the new level");
    }
    {
        // Phases are separate series: a decode level does not judge prefill packets.
        tt::AnomalyDetector d;
        for (uint64_t t = 1; t <= 20; ++t) d.observe(layer_packet("model.layers.10.mlp", t));
        tt::PacketPayload pre = layer_packet("model.layers.10.mlp", 21, TTRC_PHASE_PREFILL);
        pre.abs_max = 60.0f;
        pre.exclusive_ns = 5'000'000;
        CHECK(d.observe(pre) == 0 && d.series("model.layers.10.mlp", TTRC_PHASE_PREFILL) != nullptr,
              "per (layer, phase): a prefill packet starts its own series");
    }
    {
        tt::AnomalyConfig c;
        c.max_series = 4;
        tt::AnomalyDetector d(c);
        for (int i = 0; i < 10; ++i) d.observe(layer_packet("model.layers." + std::to_string(i), 1));
        CHECK(d.series_count() == 4 && d.series_dropped() == 6, "max_series bounds the memory a producer can cost");
    }
}

// ---- normal variance and injected faults ----------------------------------------------------
// A 16-layer synthetic model with log-normal noise on |x|max and time, normal noise on rms,
// sparsity and attention metrics, and slow trends (time grows with the KV length, entropy
// drifts). With the default thresholds the expected number of false alarms is far below one:
// the effect-size guards alone sit 8.7 (|x|max), 13.4 (time), 25 (entropy) and 10 (sink)
// standard deviations out, and the drift thresholds are > 20 standard errors of the windows.
struct Fault {
    uint32_t layer;
    uint64_t token;
    int head; // -1 = the layer's LayerStats
    uint32_t bit;
};

uint64_t run_model(tt::SessionState& s, uint64_t seed, const std::vector<Fault>& faults) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> N(0.0, 1.0);
    constexpr uint32_t kLayers = 16;
    constexpr uint16_t kHeads = 2;
    uint64_t packets = 0;
    auto fault_at = [&](uint32_t l, uint64_t t, int h) -> uint32_t {
        uint32_t bits = 0;
        for (const Fault& f : faults) {
            if (f.layer == l && f.head == h && (f.token == t || (f.bit == TTRC_ANOM_RMS_DRIFT && t >= f.token))) bits |= f.bit;
        }
        return bits;
    };
    for (uint64_t t = 1; t <= 1000; ++t) {
        for (uint32_t l = 0; l < kLayers; ++l) {
            const std::string name = "model.layers." + std::to_string(l) + ".self_attn";
            tt::PacketPayload p = layer_packet(name, t);
            p.layer_index = int32_t(l);
            p.stats_valid |= TTRC_STATS_ATTN_METRICS;
            p.abs_max = float((2.0 + 0.1 * l) * std::exp(0.08 * N(rng)) * (1.0 + 0.0002 * double(t)));
            p.rms = float((0.8 + 0.02 * l) * (1.0 + 0.03 * N(rng)) * (1.0 + 0.0001 * double(t)));
            p.sparsity = float(0.25 + 0.01 * N(rng));
            p.exclusive_ns = uint64_t((150'000.0 + 2'000.0 * l) * std::exp(0.12 * N(rng)) * (1.0 + 0.0005 * double(t)));
            p.inclusive_ns = p.exclusive_ns + 20'000;
            p.attn_entropy = float(2.4 + 0.05 * N(rng) - 0.0002 * double(t));
            p.attn_sink_mass = float(0.3 + 0.02 * N(rng));
            const uint32_t fb = fault_at(l, t, -1);
            if (fb & TTRC_ANOM_ABSMAX_Z) p.abs_max *= 10.0f;
            if (fb & TTRC_ANOM_LATENCY_SPIKE) p.exclusive_ns *= 10;
            if (fb & TTRC_ANOM_NAN) p.nan_count = 3;
            if (fb & TTRC_ANOM_RMS_DRIFT) p.rms *= 1.8f;
            s.ingest(p, g_mono);
            ++packets;
            for (uint16_t h = 0; h < kHeads; ++h) {
                float ent = float(2.0 + 0.2 * h + 0.05 * N(rng));
                float sink = float(0.2 + 0.05 * h + 0.02 * N(rng));
                const uint32_t hb = fault_at(l, t, h);
                if (hb & TTRC_ANOM_ATTN_ENTROPY_COLLAPSE) ent = 0.3f;
                if (hb & TTRC_ANOM_ATTN_SINK) sink = 0.9f;
                tt::PacketPayload a = head_packet(name, t, h, ent, sink);
                a.layer_index = int32_t(l);
                s.ingest(a, g_mono);
                ++packets;
            }
        }
    }
    return packets;
}

void test_normal_variance_and_faults() {
    std::printf("\n[zero false positives on normal variance; injected faults found exactly]\n");
    {
        tt::SessionState s; // the defaults: every check, W = 16
        const uint64_t n = run_model(s, 11, {});
        CHECK(n == 48000 && s.packets_total() == 48000, "48,000 packets: 16 layers x (LayerStats + 2 heads) x 1000 tokens");
        CHECK(s.anomaly_total() == 0 && s.detector().alarms() == 0,
              "zero false positives with the default thresholds (" + std::to_string(s.anomaly_total()) + " anomalies)");
        const tt::SeriesState* ss = s.detector().series("model.layers.3.self_attn", TTRC_PHASE_DECODE);
        CHECK(ss != nullptr && ss->last_absmax.ready && ss->last_latency.ready && ss->drift_full && ss->rms_armed,
              "baselines ready and drift evaluated over full windows");
    }
    {
        const std::vector<Fault> faults = {
            {3, 300, -1, TTRC_ANOM_ABSMAX_Z},           {7, 450, -1, TTRC_ANOM_LATENCY_SPIKE},
            {5, 600, 1, TTRC_ANOM_ATTN_ENTROPY_COLLAPSE}, {11, 700, 0, TTRC_ANOM_ATTN_SINK},
            {2, 800, -1, TTRC_ANOM_NAN},                {9, 850, -1, TTRC_ANOM_RMS_DRIFT},
        };
        tt::SessionState s;
        run_model(s, 11, faults);
        bool all = true;
        for (const Fault& f : faults) {
            bool found = false;
            for (const tt::AnomalyEvent& e : s.anomalies()) {
                const bool layer = e.layer == "model.layers." + std::to_string(f.layer) + ".self_attn";
                const bool when = f.bit == TTRC_ANOM_RMS_DRIFT ? (e.token_index >= f.token && e.token_index < f.token + 16)
                                                               : e.token_index == f.token;
                const bool type = (f.head < 0) == (e.packet_type == TTRC_PKT_LAYER_STATS);
                if (layer && when && type && (e.mask & f.bit) != 0) found = true;
            }
            if (!found) std::printf("    missing fault: layer %u token %llu bit 0x%x\n", f.layer, (unsigned long long)f.token, f.bit);
            all = all && found;
        }
        CHECK(all, "outlier, latency spike, entropy collapse, sink, NaN and an rms level shift found where injected");
        const bool six = s.anomaly_total() == 6;
        CHECK(six, "exactly six anomalies, nothing else: " + std::to_string(s.anomaly_total()));
        if (!six) {
            for (const tt::AnomalyEvent& e : s.anomalies()) {
                std::printf("    anomaly: %s token %llu type %u mask 0x%x z %.1f\n", e.layer.c_str(),
                            (unsigned long long)e.token_index, unsigned(e.packet_type), e.mask, e.score);
            }
        }
    }
}

// ---- drift ---------------------------------------------------------------------------------
void test_drift() {
    std::printf("\n[drift: rolling windows [t-W+1, t] vs [t-2W+1, t-W], edge-triggered]\n");
    std::mt19937_64 rng(5);
    std::normal_distribution<double> N(0.0, 1.0);
    tt::SessionLimits lim;
    lim.window_tokens = 8;
    {
        tt::SessionState s(lim);
        std::vector<uint64_t> fired;
        double cum_at_fire = 0;
        for (uint64_t t = 1; t <= 120; ++t) {
            tt::PacketPayload p = layer_packet("model.layers.3.mlp", t);
            const double level = (t <= 40 || t > 80) ? 1.0 : 1.6; // up at 41, back down at 81
            p.rms = float(level * (1.0 + 0.005 * N(rng)));
            const uint64_t before = s.anomaly_total();
            s.ingest(p, g_mono);
            if (s.anomaly_total() != before && (s.anomalies().back().mask & TTRC_ANOM_RMS_DRIFT) != 0) {
                fired.push_back(t);
                if (fired.size() == 1) cum_at_fire = s.find_layer("model.layers.3.mlp")->cum_rms.mean;
            }
        }
        CHECK(fired.size() == 2, "two level shifts, two RMS_DRIFT alarms: " + std::to_string(fired.size()));
        CHECK(fired.size() == 2 && fired[0] >= 41 && fired[0] < 49 && fired[1] >= 81 && fired[1] < 89,
              "each alarm within one window after its shift");
        CHECK(cum_at_fire > 0 && cum_at_fire < 1.25,
              "at the first alarm the cumulative mean rms had moved only " + std::to_string(cum_at_fire) +
                  ": a cumulative average would not have fired");
        const tt::AnomalyEvent* e = nullptr;
        for (const auto& a : s.anomalies()) {
            if ((a.mask & TTRC_ANOM_RMS_DRIFT) != 0) {
                e = &a;
                break;
            }
        }
        CHECK(e != nullptr && e->finding == TTRC_ANOM_RMS_DRIFT && e->value > e->expected * 1.25 && e->score >= 4.0,
              "finding: current window mean against the previous one, in standard errors");
    }
    {
        tt::SessionState s(lim);
        int fired = 0;
        for (uint64_t t = 1; t <= 100; ++t) {
            tt::PacketPayload p = layer_packet("model.layers.4.mlp", t);
            p.sparsity = float((t <= 40 ? 0.30 : 0.55) + 0.005 * N(rng));
            s.ingest(p, g_mono);
        }
        for (const auto& a : s.anomalies()) fired += (a.mask & TTRC_ANOM_SPARSITY_SHIFT) != 0;
        CHECK(fired == 1, "SPARSITY_SHIFT: 0.30 -> 0.55 fires once");
    }
    {
        // The demo's gradual drift (+0.4 % rms per token) stays below 25 % between windows.
        tt::SessionLimits w16;
        tt::SessionState s(w16);
        for (uint64_t t = 1; t <= 200; ++t) {
            tt::PacketPayload p = layer_packet("model.layers.5.mlp", t);
            p.rms = float((1.0 + 0.004 * double(t)) * (1.0 + 0.01 * N(rng)));
            s.ingest(p, g_mono);
        }
        CHECK(s.anomaly_total() == 0, "a slow trend is not drift: no alarm over 200 tokens");
    }
    {
        // Drift needs two full windows of the same phase.
        tt::SessionState s(lim);
        for (uint64_t t = 1; t <= 12; ++t) {
            tt::PacketPayload p = layer_packet("model.layers.6.mlp", t);
            p.rms = t <= 6 ? 1.0f : 3.0f;
            p.abs_max = 3.0f;
            s.ingest(p, g_mono);
        }
        const tt::SeriesState* ss = s.detector().series("model.layers.6.mlp", TTRC_PHASE_DECODE);
        CHECK(ss != nullptr && !ss->drift_full && s.anomaly_total() == 0, "12 tokens at W = 8: no drift verdict yet");
    }
}

// ---- SessionState --------------------------------------------------------------------------
void test_session_integration() {
    std::printf("\n[SessionState: merged mask, finding in the anomaly log, explicit bits, epochs]\n");
    std::mt19937_64 rng(9);
    std::normal_distribution<double> N(0.0, 1.0);
    tt::SessionState s;
    for (uint64_t t = 1; t <= 30; ++t) {
        tt::PacketPayload p = layer_packet("model.layers.5.mlp", t);
        p.abs_max = float(2.0 * std::exp(0.05 * N(rng)));
        s.ingest(p, g_mono);
    }
    tt::PacketPayload spike = layer_packet("model.layers.5.mlp", 31);
    spike.abs_max = 40.0f;
    s.ingest(spike, g_mono);
    CHECK(s.anomaly_total() == 1, "one anomaly after 30 normal tokens and a spike");
    if (s.anomaly_total() == 1) {
        const tt::AnomalyEvent& e = s.anomalies().back();
        CHECK(e.token_index == 31 && (e.mask & TTRC_ANOM_ABSMAX_Z) != 0 && (e.detected & TTRC_ANOM_ABSMAX_Z) != 0 &&
                  e.finding == TTRC_ANOM_ABSMAX_Z && e.value == 40.0 && near(e.expected, 2.0, 0.2) && e.score >= 6.0,
              "the log carries the detector's finding: |x|max 40 against about 2");
    }
    const tt::PacketPayload* stored = s.find_packet(spike.packet_id);
    const tt::LayerSummary* l = s.find_layer("model.layers.5.mlp");
    CHECK(stored != nullptr && (stored->anomaly_mask & TTRC_ANOM_ABSMAX_Z) != 0, "the stored stream copy carries the bit");
    CHECK(l != nullptr && l->anomaly_packets == 1 && (l->anomaly_mask_any & TTRC_ANOM_ABSMAX_Z) != 0 &&
              (s.last_sample(*l)->anomaly_mask & TTRC_ANOM_ABSMAX_Z) != 0,
          "layer summary and the token's sample carry it");

    tt::PacketPayload oom = layer_packet("model.layers.6.mlp", 31);
    oom.anomaly_mask = TTRC_ANOM_OOM_FALLBACK;
    s.ingest(oom, g_mono);
    const tt::AnomalyEvent& o = s.anomalies().back();
    CHECK(o.mask == TTRC_ANOM_OOM_FALLBACK && o.detected == 0 && o.finding == 0,
          "an explicit producer bit passes through and is never inferred");

    // A new producer epoch is a new session: the baselines start over.
    tt::PacketPayload next = layer_packet("model.layers.5.mlp", 1);
    next.producer_epoch = 2;
    next.abs_max = 40.0f;
    s.ingest(next, g_mono);
    CHECK(s.anomaly_total() == 0 && s.detector().series_count() == 1, "a new epoch forgets the old baselines");

    tt::SessionLimits off;
    off.anomaly.checks = 0;
    tt::SessionState q(off);
    for (uint64_t t = 1; t <= 30; ++t) q.ingest(layer_packet("model.layers.5.mlp", t), g_mono);
    tt::PacketPayload big = layer_packet("model.layers.5.mlp", 31);
    big.abs_max = 400.0f;
    big.nan_count = 1;
    q.ingest(big, g_mono);
    CHECK(q.anomaly_total() == 1 && q.anomalies().back().mask == TTRC_ANOM_NAN,
          "checks off: only NaN / Inf from the counts (and the producer's bits)");
}

// ---- options -------------------------------------------------------------------------------
void test_options() {
    std::printf("\n[command-line options of the detector]\n");
    tt::AnomalyConfig c;
    size_t w = 16;
    std::string err;
    CHECK(tt::validate_anomaly_config(c).empty(), "the defaults validate");
    CHECK(tt::parse_anomaly_option("--anomaly-z", "8", c, w, &err) == 1 && c.z == 8.0, "--anomaly-z 8");
    CHECK(tt::parse_anomaly_option("--anomaly-warmup", "16", c, w, &err) == 1 && c.warmup == 16, "--anomaly-warmup 16");
    CHECK(tt::parse_anomaly_option("--anomaly-alpha", "0.25", c, w, &err) == 1 && c.ewma_alpha == 0.25,
          "--anomaly-alpha 0.25");
    CHECK(tt::parse_anomaly_option("--absmax-ratio", "4", c, w, &err) == 1 && c.absmax_ratio == 4.0, "--absmax-ratio 4");
    CHECK(tt::parse_anomaly_option("--latency-ratio", "2.5", c, w, &err) == 1 && c.latency_ratio == 2.5,
          "--latency-ratio 2.5");
    CHECK(tt::parse_anomaly_option("--entropy-ratio", "0.3", c, w, &err) == 1 && c.entropy_ratio == 0.3,
          "--entropy-ratio 0.3");
    CHECK(tt::parse_anomaly_option("--sink-mass", "0.7", c, w, &err) == 1 && c.sink_mass == 0.7, "--sink-mass 0.7");
    CHECK(tt::parse_anomaly_option("--rms-drift", "0.5", c, w, &err) == 1 && c.rms_drift == 0.5, "--rms-drift 0.5");
    CHECK(tt::parse_anomaly_option("--sparsity-shift", "0.2", c, w, &err) == 1 && c.sparsity_shift == 0.2,
          "--sparsity-shift 0.2");
    CHECK(tt::parse_anomaly_option("--drift-z", "3", c, w, &err) == 1 && c.drift_z == 3.0, "--drift-z 3");
    CHECK(tt::parse_anomaly_option("--drift-window", "32", c, w, &err) == 1 && w == 32, "--drift-window 32");
    CHECK(tt::parse_anomaly_option("--anomaly-checks", "absmax,sink", c, w, &err) == 1 &&
              c.checks == (TTRC_ANOM_ABSMAX_Z | TTRC_ANOM_ATTN_SINK) && tt::anomaly_checks_str(c.checks) == "absmax,sink",
          "--anomaly-checks absmax,sink");
    CHECK(tt::parse_anomaly_option("--anomaly-checks", "none", c, w, &err) == 1 && c.checks == 0 &&
              tt::anomaly_checks_str(0) == "none",
          "--anomaly-checks none");
    CHECK(tt::parse_anomaly_option("--anomaly-checks", "all", c, w, &err) == 1 && c.checks == tt::kAdaptiveChecks,
          "--anomaly-checks all");
    CHECK(tt::validate_anomaly_config(c).empty(), "parsed values validate");

    const tt::AnomalyConfig before = c;
    const size_t w_before = w;
    struct Bad {
        const char* flag;
        const char* value;
    };
    const Bad bad[] = {{"--anomaly-z", "0.5"},       {"--anomaly-z", "nan"},          {"--anomaly-z", "6x"},
                       {"--anomaly-z", ""},          {"--anomaly-alpha", "0"},        {"--anomaly-alpha", "1.5"},
                       {"--absmax-ratio", "0.9"},    {"--entropy-ratio", "-0.1"},     {"--sink-mass", "2"},
                       {"--rms-drift", "0"},         {"--sparsity-shift", "inf"},     {"--drift-z", "-1"},
                       {"--anomaly-warmup", "1"},    {"--anomaly-warmup", "-3"},      {"--drift-window", "1"},
                       {"--drift-window", "99999"},  {"--anomaly-checks", "absmax,"}, {"--anomaly-checks", "bogus"}};
    bool all_rejected = true;
    for (const Bad& b : bad) {
        err.clear();
        const int rc = tt::parse_anomaly_option(b.flag, b.value, c, w, &err);
        if (rc != -1 || err.empty()) {
            std::printf("    accepted: %s '%s'\n", b.flag, b.value);
            all_rejected = false;
        }
    }
    CHECK(all_rejected, "out-of-range, non-numeric and unknown values are rejected with a message");
    CHECK(c.z == before.z && c.checks == before.checks && c.warmup == before.warmup && w == w_before,
          "a rejected value changes nothing");
    CHECK(tt::parse_anomaly_option("--session", "x", c, w, &err) == 0, "other flags are not the detector's");

    tt::AnomalyConfig wild;
    wild.z = std::nan("");
    wild.warmup = 0;
    wild.mad_window = 100000;
    wild.ewma_alpha = -1.0;
    CHECK(!tt::validate_anomaly_config(wild).empty(), "validation reports an unusable configuration");
    const tt::AnomalyDetector d(wild);
    CHECK(d.config().z == 6.0 && d.config().warmup == 2 && d.config().mad_window == 256 && d.config().ewma_alpha > 0.0,
          "the detector clamps a configuration it is given to the documented ranges");
    CHECK(!tt::anomaly_options_help().empty(), "usage text for the options");
}

} // namespace

int main() {
    std::printf("\n=== adaptive anomaly detector tests ===\n");
    test_baseline_math();
    test_point_checks();
    test_normal_variance_and_faults();
    test_drift();
    test_session_integration();
    test_options();
    std::printf("\n=== %d passed  %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
