// Cross-run diff (P3.3): the exact sketch math against closed forms and a long double
// reference (FP32 vectors and known perturbations), MetricDelta, alignment by (type, phase,
// token, layer, occurrence), unmatched / mismatched packets, every gate with its edge cases
// (no sketches, diverged non-finite values, NaN in B), self-diff = 0 error, .ttrc files
// through diff_files() (damaged, truncated and missing files refused), and both reports.
#include "tensortrace/diff.hpp"
#include "tensortrace/exporters.hpp"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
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

using tt::PacketPayload;

constexpr double kInf = std::numeric_limits<double>::infinity();
const double kNaN = std::numeric_limits<double>::quiet_NaN();

bool has(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

bool close_rel(double got, double want, double tol) {
    if (got == want) return true;
    return std::fabs(got - want) <= tol * std::max(1.0, std::fabs(want));
}

std::string num(double v) {
    char b[64];
    std::snprintf(b, sizeof b, "%.17g", v);
    return b;
}

// ---------------------------------------------------------------------------------------
// Packets
// ---------------------------------------------------------------------------------------
PacketPayload pkt(uint8_t type, const std::string& name, uint64_t token, uint8_t phase) {
    PacketPayload p{};
    p.packet_type = type;
    std::memcpy(p.layer_name, name.data(), std::min(name.size(), sizeof p.layer_name - 1));
    p.token_index = token;
    p.phase = phase;
    return p;
}

PacketPayload stats(const std::string& name, uint64_t token, uint8_t phase, float mean, float rms, float abs_max,
                    float sparsity, uint64_t ns) {
    PacketPayload p = pkt(TTRC_PKT_LAYER_STATS, name, token, phase);
    p.stats_valid = TTRC_STATS_BASIC;
    p.mean = mean;
    p.rms = rms;
    p.abs_max = abs_max;
    p.sparsity = sparsity;
    p.inclusive_ns = ns;
    return p;
}

PacketPayload sketch(const std::string& name, uint64_t token, uint8_t phase, const std::vector<float>& v,
                     uint64_t stride = 4, uint64_t numel = 4096) {
    PacketPayload p = pkt(TTRC_PKT_ACTIVATION_SKETCH, name, token, phase);
    p.data_count = uint16_t(v.size());
    p.sample_count = uint32_t(v.size());
    std::copy(v.begin(), v.end(), p.data);
    p.aux_u64 = stride;
    p.numel = numel;
    return p;
}

PacketPayload boundary(uint64_t token, uint8_t phase, uint64_t ns) {
    PacketPayload p = pkt(TTRC_PKT_TOKEN_BOUNDARY, "", token, phase);
    p.inclusive_ns = ns;
    return p;
}

// k / 1024 for integers k in [-2048, 2047]: 12 significant bits, so k * 257 / 2^18 (the value
// times 257/256) is exact in float and every sum below is exact in double.
std::vector<float> grid_values(size_t n, uint32_t seed) {
    std::mt19937 rng{seed};
    std::uniform_int_distribution<int> d(-2048, 2047);
    std::vector<float> v(n);
    for (float& x : v) x = float(double(d(rng)) / 1024.0);
    return v;
}

std::vector<float> scaled_257_256(const std::vector<float>& a) {
    std::vector<float> b(a.size());
    for (size_t i = 0; i < a.size(); ++i) b[i] = float(double(a[i]) * 257.0 / 256.0);
    return b;
}

std::vector<float> pattern(size_t n, float even, float odd) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = (i % 2 == 0) ? even : odd;
    return v;
}

// ---------------------------------------------------------------------------------------
// SketchDelta: closed forms, a long double reference, edge cases
// ---------------------------------------------------------------------------------------
struct Reference {
    long double aa = 0, bb = 0, ab = 0, ee = 0, max_e = 0, max_a = 0, max_b = 0;
};

Reference reference(const std::vector<float>& a, const std::vector<float>& b) {
    Reference r;
    for (size_t i = 0; i < a.size(); ++i) {
        const long double x = a[i], y = b[i], e = y - x;
        r.aa += x * x;
        r.bb += y * y;
        r.ab += x * y;
        r.ee += e * e;
        r.max_e = std::max(r.max_e, std::fabs(e));
        r.max_a = std::max(r.max_a, std::fabs(x));
        r.max_b = std::max(r.max_b, std::fabs(y));
    }
    return r;
}

tt::SketchDelta delta_of(const std::vector<float>& a, const std::vector<float>& b) {
    tt::SketchDelta s;
    s.add(a.data(), b.data(), a.size());
    return s;
}

void test_sketch_math() {
    std::printf("\n[SketchDelta: exact SNR / cosine / L2 / max abs / outlier amplification]\n");

    // 1. A known perturbation of FP32 vectors: b = a * 257/256, so e = a / 256 exactly and
    //    SNR = 10 log10(2^16) = 160 log10(2) dB, rel L2 = 2^-8, amplification = 257/256.
    {
        const std::vector<float> a = grid_values(1024, 1234);
        const std::vector<float> b = scaled_257_256(a);
        const tt::SketchDelta s = delta_of(a, b);
        const double snr_want = 160.0 * std::log10(2.0);
        CHECK(s.pairs == 1 && s.values == 1024 && s.nonfinite_same == 0 && s.nonfinite_diff == 0,
              "b = a * 257/256: 1024 finite value pairs");
        CHECK(s.sum_ee * 65536.0 == s.sum_aa, "sum e^2 is exactly sum a^2 / 2^16 (exact double sums)");
        CHECK(close_rel(s.snr_db(), snr_want, 1e-14), "SNR " + num(s.snr_db()) + " dB = 160 log10(2) = " + num(snr_want));
        CHECK(s.rel_l2() == 0.00390625, "relative L2 error exactly 2^-8 (" + num(s.rel_l2()) + ")");
        CHECK(s.cosine() <= 1.0 && s.cosine() >= 1.0 - 1e-15, "cosine 1 for a positive scaling (" + num(s.cosine()) + ")");
        CHECK(s.outlier_amplification() == 257.0 / 256.0, "outlier amplification exactly 257/256");
        const Reference r = reference(a, b);
        CHECK(s.max_abs_diff() == double(r.max_e) && s.max_abs_diff() == double(r.max_a) / 256.0,
              "max abs diff = max |a| / 256 (" + num(s.max_abs_diff()) + ")");
        CHECK(!s.identical() && s.measured(), "not identical, measured");
    }
    // 2. Random FP32 vectors with additive noise: every metric against a long double reference.
    {
        std::mt19937 rng{20261222u};
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> a(1024), b(1024);
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] = nd(rng) * 3.0f;
            b[i] = a[i] + 0.01f * nd(rng);
        }
        const tt::SketchDelta s = delta_of(a, b);
        const Reference r = reference(a, b);
        const double snr = double(10.0L * std::log10(r.aa / r.ee));
        const double cos = double(r.ab / std::sqrt(r.aa * r.bb));
        const double rel = double(std::sqrt(r.ee / r.aa));
        CHECK(close_rel(s.snr_db(), snr, 1e-12), "random FP32 + noise: SNR " + num(s.snr_db()) + " = reference " + num(snr));
        CHECK(close_rel(s.cosine(), cos, 1e-12), "cosine " + num(s.cosine()) + " = reference " + num(cos));
        CHECK(close_rel(s.rel_l2(), rel, 1e-12), "relative L2 " + num(s.rel_l2()) + " = reference " + num(rel));
        CHECK(s.max_abs_diff() == double(r.max_e), "max abs diff = reference (exact)");
        CHECK(s.outlier_amplification() == double(r.max_b) / double(r.max_a), "outlier amplification = max|b| / max|a|");
        CHECK(s.snr_db() > 45.0 && s.snr_db() < 55.0, "the SNR is in the range the noise level implies (~49.5 dB)");
    }
    // 3. Negation, orthogonal and half-overlapping samples.
    {
        const std::vector<float> a = grid_values(512, 7);
        std::vector<float> neg(a.size());
        for (size_t i = 0; i < a.size(); ++i) neg[i] = -a[i];
        const tt::SketchDelta s = delta_of(a, neg);
        CHECK(s.cosine() >= -1.0 && s.cosine() <= -1.0 + 1e-15, "b = -a: cosine -1 (" + num(s.cosine()) + ")");
        CHECK(s.rel_l2() == 2.0, "b = -a: relative L2 exactly 2");
        CHECK(s.snr_db() == 10.0 * std::log10(0.25), "b = -a: SNR 10 log10(1/4) = " + num(s.snr_db()) + " dB");
        CHECK(s.outlier_amplification() == 1.0, "b = -a: amplification 1");
    }
    {
        const tt::SketchDelta s = delta_of(pattern(1024, 1.f, 0.f), pattern(1024, 0.f, 1.f));
        CHECK(s.cosine() == 0.0, "orthogonal samples: cosine exactly 0");
        CHECK(s.rel_l2() == std::sqrt(2.0), "orthogonal samples: relative L2 sqrt(2)");
        CHECK(s.snr_db() == 10.0 * std::log10(0.5), "orthogonal samples: SNR 10 log10(1/2) dB");
        CHECK(s.max_abs_diff() == 1.0, "orthogonal samples: max abs diff 1");
    }
    {
        const tt::SketchDelta s = delta_of(pattern(1024, 1.f, 0.f), pattern(1024, 1.f, 1.f));
        CHECK(close_rel(s.cosine(), std::sqrt(0.5), 1e-15), "half overlap: cosine 1/sqrt(2) (" + num(s.cosine()) + ")");
        CHECK(s.rel_l2() == 1.0 && s.snr_db() == 0.0, "half overlap: relative L2 1, SNR 0 dB");
    }
    // 4. Identity and all-zero samples.
    {
        const std::vector<float> a = grid_values(1000, 99);
        const tt::SketchDelta s = delta_of(a, a);
        CHECK(s.identical() && s.snr_db() == kInf && s.cosine() == 1.0 && s.rel_l2() == 0.0 && s.max_abs_diff() == 0.0 &&
                  s.outlier_amplification() == 1.0,
              "a vs a: identical, SNR +inf, cosine exactly 1, rel L2 0, max abs 0, amplification 1");
        const std::vector<float> z(64, 0.f), one = pattern(64, 1.f, -1.f);
        const tt::SketchDelta zz = delta_of(z, z);
        CHECK(zz.identical() && zz.cosine() == 1.0 && zz.rel_l2() == 0.0 && zz.snr_db() == kInf &&
                  zz.outlier_amplification() == 1.0,
              "two all-zero samples: identical, cosine 1, rel L2 0, amplification 1");
        const tt::SketchDelta zb = delta_of(z, one);
        CHECK(zb.cosine() == 0.0 && zb.rel_l2() == kInf && zb.snr_db() == -kInf && zb.outlier_amplification() == kInf &&
                  zb.max_abs_diff() == 1.0,
              "a = 0, b != 0: cosine 0, rel L2 +inf, SNR -inf, amplification +inf");
        const tt::SketchDelta bz = delta_of(one, z);
        CHECK(bz.cosine() == 0.0 && bz.rel_l2() == 1.0 && bz.snr_db() == 0.0 && bz.outlier_amplification() == 0.0,
              "a != 0, b = 0: cosine 0, rel L2 1, SNR 0 dB, amplification 0");
    }
    // 5. Non-finite values: the same NaN / infinity is equal; a value finite in one run only
    //    is an unbounded error.
    {
        std::vector<float> a = grid_values(256, 5), b = a;
        a[3] = b[3] = std::numeric_limits<float>::quiet_NaN();
        a[5] = b[5] = std::numeric_limits<float>::infinity();
        const tt::SketchDelta same = delta_of(a, b);
        CHECK(same.nonfinite_same == 2 && same.values == 254 && same.identical() && same.rel_l2() == 0.0 &&
                  same.cosine() == 1.0,
              "the same NaN and +inf in both runs: 2 equal non-finite pairs, still identical");
        b[7] = std::numeric_limits<float>::quiet_NaN();
        b[9] = -std::numeric_limits<float>::infinity();
        a[11] = std::numeric_limits<float>::infinity();
        b[11] = -std::numeric_limits<float>::infinity();
        const tt::SketchDelta d = delta_of(a, b);
        CHECK(d.nonfinite_diff == 3 && d.nonfinite_same == 2 && !d.identical() && d.measured(),
              "NaN / -inf in B only and +inf vs -inf: 3 diverged pairs");
        CHECK(d.snr_db() == -kInf && d.rel_l2() == kInf && d.max_abs_diff() == kInf && std::isnan(d.cosine()),
              "diverged: SNR -inf, rel L2 +inf, max abs +inf, cosine undefined");
        std::vector<float> nan_a(8, std::numeric_limits<float>::quiet_NaN());
        const tt::SketchDelta all_nan = delta_of(nan_a, nan_a);
        CHECK(all_nan.values == 0 && all_nan.nonfinite_same == 8 && !all_nan.measured() && std::isnan(all_nan.snr_db()) &&
                  std::isnan(all_nan.rel_l2()) && std::isnan(all_nan.outlier_amplification()),
              "all NaN in both: nothing measured, every metric NaN");
        const tt::SketchDelta empty;
        CHECK(!empty.identical() && !empty.measured() && std::isnan(empty.cosine()), "nothing added: not identical, NaN");
    }
    // 6. Pooling: merge() equals one pass over the concatenation.
    {
        const std::vector<float> a1 = grid_values(300, 1), a2 = grid_values(200, 2);
        std::vector<float> b1 = scaled_257_256(a1), b2 = a2;
        b2[17] += 0.5f;
        tt::SketchDelta pooled = delta_of(a1, b1);
        pooled.merge(delta_of(a2, b2));
        std::vector<float> a = a1, b = b1;
        a.insert(a.end(), a2.begin(), a2.end());
        b.insert(b.end(), b2.begin(), b2.end());
        const tt::SketchDelta one = delta_of(a, b);
        CHECK(pooled.pairs == 2 && pooled.values == 500, "merge: 2 pairs, 500 values");
        CHECK(pooled.sum_aa == one.sum_aa && pooled.sum_ee == one.sum_ee && pooled.sum_ab == one.sum_ab &&
                  pooled.snr_db() == one.snr_db() && pooled.max_abs_diff() == one.max_abs_diff(),
              "merge: the pooled sums and metrics equal a single pass (exact grid values)");
    }
}

void test_metric_delta() {
    std::printf("\n[MetricDelta: means, deltas, relative change, non-finite pairs]\n");
    tt::MetricDelta d;
    d.add(1, 2);
    d.add(3, 5);
    CHECK(d.n == 2 && d.mean_a() == 2.0 && d.mean_b() == 3.5 && d.delta() == 1.5, "means 2 / 3.5, delta +1.5");
    CHECK(d.rel() == 0.75 && d.max_abs_delta == 2.0, "rel (7 - 4) / 4 = 0.75, max |delta| 2");
    d.add(kNaN, kNaN);
    d.add(kInf, kInf);
    d.add(1.0, kNaN);
    d.add(kInf, -kInf);
    CHECK(d.n == 2 && d.nonfinite_same == 2 && d.nonfinite_diff == 2, "NaN/NaN, inf/inf same; 1/NaN, inf/-inf diverged");
    const tt::MetricDelta empty;
    CHECK(std::isnan(empty.mean_a()) && std::isnan(empty.delta()) && std::isnan(empty.rel()), "no pairs: NaN");
    tt::MetricDelta z;
    z.add(0, 0);
    CHECK(z.rel() == 0.0, "0 vs 0: rel 0");
    z.add(0, 1);
    CHECK(z.rel() == kInf, "sum a 0, sum b 1: rel +inf");
    tt::MetricDelta neg;
    neg.add(-2, -1);
    CHECK(neg.rel() == 0.5, "-2 -> -1: rel +0.5 (relative to |sum a|)");
}

// ---------------------------------------------------------------------------------------
// Two synthetic runs
// ---------------------------------------------------------------------------------------
const std::string kAttn = "model.layers.0.self_attn";
const std::string kMlp = "model.layers.0.mlp";
const std::string kHead = "lm_head";
constexpr size_t kAttnValues = 64, kMlpValues = 256, kHeadValues = 128;

// Run A (side_b false) or B. 5 steps (token 0 prefill, 1..4 decode). Per step: self_attn
// (entropy, a half-overlapping sketch), mlp (called twice in step 2; B: rms 2 -> 3, mean 0.5
// -> 0.25, |x| max 4 -> 8, sparsity 0.25 -> 0.5, sketch * 257/256, a 255-value sketch in
// step 3), lm_head (identical; B drops its statistics in step 4), and B adds "extra.layer"
// in step 1. Step time 10 us in A, 12.5 us in B; self_attn 1 us in A, 2 us in B.
std::vector<PacketPayload> run(bool side_b) {
    std::vector<PacketPayload> out;
    const std::vector<float> mlp_a = grid_values(kMlpValues, 42);
    const std::vector<float> head = grid_values(kHeadValues, 43);
    for (uint64_t t = 0; t < 5; ++t) {
        const uint8_t ph = t == 0 ? TTRC_PHASE_PREFILL : TTRC_PHASE_DECODE;
        PacketPayload at = stats(kAttn, t, ph, 0.1f, 1.0f, 2.0f, 0.0f, side_b ? 2000 : 1000);
        at.stats_valid |= TTRC_STATS_ATTN_METRICS;
        at.attn_entropy = side_b ? 1.5f : 2.0f;
        at.layer_kind = TTRC_KIND_ATTENTION;
        out.push_back(at);
        out.push_back(sketch(kAttn, t, ph, side_b ? pattern(kAttnValues, 1.f, 1.f) : pattern(kAttnValues, 1.f, 0.f)));
        for (int call = 0; call < (t == 2 ? 2 : 1); ++call) {
            PacketPayload m = side_b ? stats(kMlp, t, ph, 0.25f, 3.0f, 8.0f, 0.5f, 500)
                                     : stats(kMlp, t, ph, 0.5f, 2.0f, 4.0f, 0.25f, 500);
            m.layer_kind = TTRC_KIND_MLP;
            out.push_back(m);
            std::vector<float> v = side_b ? scaled_257_256(mlp_a) : mlp_a;
            if (side_b && t == 3) v.pop_back(); // another length: not comparable
            out.push_back(sketch(kMlp, t, ph, v));
        }
        if (!(side_b && t == 4)) out.push_back(stats(kHead, t, ph, 0.0f, 1.0f, 3.0f, 0.0f, 300));
        out.push_back(sketch(kHead, t, ph, head));
        if (side_b && t == 1) out.push_back(stats("extra.layer", t, ph, 0.f, 1.f, 1.f, 0.f, 100));
        out.push_back(boundary(t, ph, side_b ? 12500 : 10000));
    }
    return out;
}

tt::DiffResult diff_runs(const std::vector<PacketPayload>& a, const std::vector<PacketPayload>& b,
                         const tt::DiffOptions& o = {}) {
    tt::DiffBuilder builder;
    builder.run_a().path = "a.ttrc";
    builder.run_b().path = "b.ttrc";
    for (const PacketPayload& p : a) builder.add_a(p);
    for (const PacketPayload& p : b) builder.add_b(p);
    return builder.finish(o);
}

const tt::LayerDiff* layer(const tt::DiffResult& r, const std::string& name) {
    for (const tt::LayerDiff& l : r.layers) {
        if (l.name == name) return &l;
    }
    return nullptr;
}

const tt::DiffGate* gate(const tt::DiffResult& r, const std::string& name) {
    for (const tt::DiffGate& g : r.gates) {
        if (g.name == name) return &g;
    }
    return nullptr;
}

void test_alignment() {
    std::printf("\n[alignment by (type, phase, token, layer, occurrence)]\n");
    const tt::DiffResult r = diff_runs(run(false), run(true));
    CHECK(r.a.packets == 37 && r.b.packets == 37, "37 packets in each run");
    CHECK(r.a.layer_stats == 16 && r.b.layer_stats == 16 && r.a.sketches == 16 && r.b.sketches == 16 &&
              r.a.token_boundaries == 5,
          "16 layer statistics, 16 sketches, 5 steps per run");
    CHECK(r.stat_pairs == 15, "15 aligned layer statistics (5 + 6 + 4): " + std::to_string(r.stat_pairs));
    CHECK(r.sketch_pairs == 15 && r.sketch_mismatched == 1, "15 aligned sketches, 1 of another length");
    CHECK(r.token_pairs == 5, "5 aligned steps");
    CHECK(r.a.unmatched == 1 && r.b.unmatched == 1, "unmatched: lm_head step 4 in A, extra.layer in B");
    CHECK(r.layers.size() == 4 && r.layers[0].name == kAttn && r.layers[1].name == kMlp && r.layers[2].name == kHead &&
              r.layers[3].name == "extra.layer",
          "layers in A's order of first appearance, then the layer only B has");

    const tt::LayerDiff* at = layer(r, kAttn);
    const tt::LayerDiff* m = layer(r, kMlp);
    const tt::LayerDiff* h = layer(r, kHead);
    const tt::LayerDiff* x = layer(r, "extra.layer");
    CHECK(at != nullptr && m != nullptr && h != nullptr && x != nullptr, "all four layers listed");
    if (at == nullptr || m == nullptr || h == nullptr || x == nullptr) return;

    CHECK(at->stat_pairs == 5 && at->time_ns.n == 5 && at->time_ns.rel() == 1.0, "self_attn: 5 calls, time +100% (1 -> 2 us)");
    CHECK(at->attn_entropy.n == 5 && at->attn_entropy.delta() == -0.5, "self_attn: entropy delta exactly -0.5");
    CHECK(at->sketch.pairs == 5 && close_rel(at->sketch.cosine(), std::sqrt(0.5), 1e-15) && at->sketch.rel_l2() == 1.0 &&
              at->sketch.snr_db() == 0.0,
          "self_attn sketches pooled over 5 steps: cosine 1/sqrt(2), rel L2 1, SNR 0 dB");
    CHECK(at->kind == TTRC_KIND_ATTENTION, "self_attn: kind from the packet");

    CHECK(m->stat_pairs == 6, "mlp: 6 calls aligned (called twice in step 2: matched by occurrence)");
    CHECK(m->rms.rel() == 0.5 && m->mean.delta() == -0.25 && m->abs_max.rel() == 1.0 && m->sparsity.delta() == 0.25,
          "mlp: rms +50%, mean -0.25, |x| max +100%, sparsity +0.25 (exact)");
    CHECK(m->time_ns.n == 6 && m->time_ns.rel() == 0.0, "mlp: time unchanged");
    CHECK(m->attn_entropy.n == 0, "mlp: no attention metrics");
    CHECK(m->sketch.pairs == 5 && m->sketch.mismatched == 1 && m->sketch.values == 5 * kMlpValues,
          "mlp: 5 sketches compared (1280 values), the 255-value one skipped");
    CHECK(close_rel(m->sketch.snr_db(), 160.0 * std::log10(2.0), 1e-14) && m->sketch.rel_l2() == 0.00390625 &&
              m->sketch.outlier_amplification() == 257.0 / 256.0,
          "mlp sketches: SNR 160 log10(2) dB, rel L2 2^-8, amplification 257/256");
    CHECK(m->has_worst && m->worst_token == 0 && m->worst_phase == TTRC_PHASE_PREFILL && m->worst_rel_l2 == 0.00390625,
          "mlp: the worst pair is the first of the equal ones (step 0, prefill)");

    CHECK(h->stat_pairs == 4 && h->unmatched_a == 1 && h->sketch.identical() && h->sketch.snr_db() == kInf,
          "lm_head: 4 statistics aligned, 1 only in A; sketches identical (SNR +inf)");
    CHECK(x->stat_pairs == 0 && x->unmatched_b == 1, "extra.layer: only in B");

    CHECK(r.token_time_ns.n == 5 && r.token_time_ns.rel() == 0.25, "step time +25% (10 -> 12.5 us)");
    CHECK(r.overall.pairs == 15 && r.overall.mismatched == 1, "overall: 15 sketches pooled, 1 mismatched");
    bool counterpart = false, mismatch = false;
    for (const std::string& w : r.warnings) {
        counterpart |= has(w, "packets without a counterpart: A 1, B 1");
        mismatch |= has(w, "aligned sketches of another length, stride or tensor size, not compared: 1");
    }
    CHECK(counterpart && mismatch, "warnings: packets without a counterpart, a mismatched sketch");
    CHECK(r.gates.empty() && r.ok, "no gate given: ok");
}

void test_gates() {
    std::printf("\n[gates: --max-l2, --min-cosine, --fail-on-nan]\n");
    const std::vector<PacketPayload> a = run(false), b = run(true);
    tt::DiffOptions o;
    o.max_l2 = 1.0;
    o.min_cosine = 0.7;
    o.fail_on_nan = true;
    tt::DiffResult r = diff_runs(a, b, o);
    CHECK(r.ok && r.gates.size() == 3, "max-l2 1.0, min-cosine 0.7, fail-on-nan: all pass");
    const tt::DiffGate* l2 = gate(r, "max_l2");
    const tt::DiffGate* cs = gate(r, "min_cosine");
    CHECK(l2 != nullptr && l2->value == 1.0 && l2->layer == kAttn, "max-l2: the worst layer is self_attn (rel L2 1)");
    CHECK(cs != nullptr && close_rel(cs->value, std::sqrt(0.5), 1e-15) && cs->layer == kAttn,
          "min-cosine: the worst layer is self_attn (1/sqrt(2))");
    CHECK(r.gates[0].name == "fail_on_nan" && r.gates[1].name == "max_l2" && r.gates[2].name == "min_cosine",
          "gates in the order fail_on_nan, max_l2, min_cosine");

    o = {};
    o.max_l2 = 0.999;
    r = diff_runs(a, b, o);
    CHECK(!r.ok && !r.gates[0].ok && r.gates[0].layer == kAttn, "max-l2 0.999: fails at self_attn");
    o = {};
    o.min_cosine = 0.71;
    r = diff_runs(a, b, o);
    CHECK(!r.ok && !r.gates[0].ok && has(r.gates[0].detail, "lowest cosine similarity 0.70710678"),
          "min-cosine 0.71: fails, detail names the cosine");

    // Without the half-overlapping self_attn sketches the worst layer is the mlp.
    std::vector<PacketPayload> a2, b2;
    for (const PacketPayload& p : a) {
        if (!(p.packet_type == TTRC_PKT_ACTIVATION_SKETCH && kAttn == p.layer_name)) a2.push_back(p);
    }
    for (const PacketPayload& p : b) {
        if (!(p.packet_type == TTRC_PKT_ACTIVATION_SKETCH && kAttn == p.layer_name)) b2.push_back(p);
    }
    o = {};
    o.max_l2 = 0.00390625;
    r = diff_runs(a2, b2, o);
    CHECK(r.ok && r.gates[0].value == 0.00390625 && r.gates[0].layer == kMlp, "max-l2 2^-8: passes at exactly the limit");
    o.max_l2 = 0.0039;
    r = diff_runs(a2, b2, o);
    CHECK(!r.ok && r.gates[0].layer == kMlp, "max-l2 0.0039: fails at the mlp");

    // NaN in B: statistics counts and sketch values.
    std::vector<PacketPayload> bn = b;
    for (PacketPayload& p : bn) {
        if (p.packet_type == TTRC_PKT_LAYER_STATS && kMlp == p.layer_name && p.token_index == 2) p.nan_count = 2;
        if (p.packet_type == TTRC_PKT_LAYER_STATS && kHead == p.layer_name && p.token_index == 3) p.inf_count = 1;
    }
    o = {};
    o.fail_on_nan = true;
    r = diff_runs(a, bn, o);
    CHECK(!r.ok && r.gates[0].value == 5.0 && r.gates[0].layer == kMlp && r.b.nan_values == 4 && r.b.inf_values == 1,
          "fail-on-nan: 4 NaN (2 calls x 2) + 1 Inf in B's statistics fail, first in the mlp");
    CHECK(has(r.gates[0].detail, "run B has 4 NaN and 1 Inf values in its statistics and 0 in its sketches"),
          "fail-on-nan detail: " + r.gates[0].detail);
    const tt::LayerDiff* m = layer(r, kMlp);
    CHECK(m != nullptr && m->nan_b == 4 && m->nan_a == 0, "per-layer NaN counts (2 calls x 2 in step 2)");
    r = diff_runs(bn, a, o);
    CHECK(r.ok && r.a.nan_values == 4, "the same NaN in A (the reference) does not fail --fail-on-nan");

    // A value finite in one run only.
    std::vector<PacketPayload> bd = b;
    for (PacketPayload& p : bd) {
        if (p.packet_type == TTRC_PKT_ACTIVATION_SKETCH && kHead == p.layer_name && p.token_index == 1) {
            p.data[0] = std::numeric_limits<float>::quiet_NaN();
        }
    }
    o = {};
    o.max_l2 = 1e9;
    o.min_cosine = -1.0;
    o.fail_on_nan = true;
    r = diff_runs(a, bd, o);
    const tt::LayerDiff* h = layer(r, kHead);
    CHECK(h != nullptr && h->sketch.nonfinite_diff == 1 && h->sketch.rel_l2() == kInf, "a NaN in B's lm_head sketch: rel L2 +inf");
    CHECK(!gate(r, "max_l2")->ok && gate(r, "max_l2")->layer == kHead, "max-l2 1e9 still fails: an unbounded error");
    CHECK(!gate(r, "min_cosine")->ok && has(gate(r, "min_cosine")->detail, "undefined"),
          "min-cosine -1 still fails: the cosine is undefined");
    CHECK(!gate(r, "fail_on_nan")->ok && r.b.sketch_nonfinite == 1 && gate(r, "fail_on_nan")->layer == kHead,
          "fail-on-nan: 1 NaN in B's sketches, in lm_head");

    // Nothing to measure: a vacuous pass would hide a broken pipeline.
    std::vector<PacketPayload> sa, sb;
    for (const PacketPayload& p : a) {
        if (p.packet_type != TTRC_PKT_ACTIVATION_SKETCH) sa.push_back(p);
    }
    for (const PacketPayload& p : b) {
        if (p.packet_type != TTRC_PKT_ACTIVATION_SKETCH) sb.push_back(p);
    }
    o = {};
    o.max_l2 = 1.0;
    o.min_cosine = 0.0;
    r = diff_runs(sa, sb, o);
    CHECK(!r.ok && !r.gates[0].ok && !r.gates[1].ok && has(r.gates[0].detail, "no activation sketch values were compared"),
          "no sketches: --max-l2 and --min-cosine fail");
    bool warned = false;
    for (const std::string& w : r.warnings) warned |= has(w, "neither run has activation sketches");
    CHECK(warned, "no sketches: a warning says what produces them");
}

void test_self_diff() {
    std::printf("\n[self diff: zero error]\n");
    const std::vector<PacketPayload> a = run(false);
    tt::DiffOptions o;
    o.max_l2 = 0.0;
    o.min_cosine = 1.0;
    o.fail_on_nan = true;
    const tt::DiffResult r = diff_runs(a, a, o);
    CHECK(r.ok, "--max-l2 0 --min-cosine 1 --fail-on-nan: every gate passes");
    CHECK(r.a.unmatched == 0 && r.b.unmatched == 0 && r.stat_pairs == 16 && r.sketch_pairs == 16 && r.token_pairs == 5,
          "everything aligned: 16 statistics, 16 sketches, 5 steps");
    bool zero = true;
    for (const tt::LayerDiff& l : r.layers) {
        zero = zero && l.sketch.identical() && l.sketch.snr_db() == kInf && l.sketch.cosine() == 1.0 &&
               l.sketch.rel_l2() == 0.0 && l.sketch.max_abs_diff() == 0.0 && l.sketch.outlier_amplification() == 1.0;
        zero = zero && l.rms.delta() == 0.0 && l.rms.rel() == 0.0 && l.mean.delta() == 0.0 && l.abs_max.rel() == 0.0 &&
               l.sparsity.delta() == 0.0 && l.time_ns.rel() == 0.0 && l.mean.max_abs_delta == 0.0;
    }
    CHECK(zero, "every layer: SNR +inf, cosine 1, rel L2 0, max abs 0, amplification 1, all deltas 0");
    CHECK(r.overall.identical() && r.token_time_ns.rel() == 0.0 && r.warnings.empty(), "overall identical, no warnings");

    // The same NaN in both runs: still identical, but B has a NaN.
    std::vector<PacketPayload> an = a;
    for (PacketPayload& p : an) {
        if (p.packet_type == TTRC_PKT_ACTIVATION_SKETCH && kHead == p.layer_name && p.token_index == 1) {
            p.data[3] = std::numeric_limits<float>::quiet_NaN();
        }
    }
    const tt::DiffResult rn = diff_runs(an, an, o);
    const tt::LayerDiff* h = layer(rn, kHead);
    CHECK(h != nullptr && h->sketch.identical() && h->sketch.nonfinite_same == 1, "the same NaN in both: identical");
    CHECK(!rn.ok && !gate(rn, "fail_on_nan")->ok && gate(rn, "max_l2")->ok && gate(rn, "min_cosine")->ok,
          "only --fail-on-nan fails");
}

// ---------------------------------------------------------------------------------------
// Files and reports
// ---------------------------------------------------------------------------------------
bool write_run(const std::string& path, const std::vector<PacketPayload>& packets, const tt::RunManifest& m) {
    tt::TtrcWriter w;
    const int fd = tt::open_export_file(path, true);
    if (fd < 0 || !w.open(fd, m)) return false;
    for (const PacketPayload& p : packets) w.write(p);
    return w.close();
}

std::string read_all(const std::string& path) {
    std::string s;
    if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
        char buf[65536];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
        std::fclose(f);
    }
    return s;
}

bool write_all(const std::string& path, const std::string& bytes) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    return std::fclose(f) == 0 && ok;
}

void test_files(const std::string& dir) {
    std::printf("\n[diff_files: .ttrc files, manifests, damaged files]\n");
    const std::string pa = dir + "/a.ttrc", pb = dir + "/b.ttrc", pd = dir + "/damaged.ttrc", pt = dir + "/cut.ttrc";
    tt::RunManifest ma, mb;
    ma.model_id = "org/model-bf16";
    ma.prompt_hash = "sha256:aaaa";
    ma.has_seed = true;
    ma.seed = 42;
    mb = ma;
    mb.model_id = "org/model-q4";
    mb.prompt_hash = "sha256:bbbb";
    mb.seed = 7;
    CHECK(write_run(pa, run(false), ma) && write_run(pb, run(true), mb), "two runs written with TtrcWriter");

    tt::DiffResult r;
    std::string err;
    tt::DiffOptions o;
    o.max_l2 = 1.0;
    CHECK(tt::diff_files(pa, pb, o, r, err), "diff_files a b: " + (err.empty() ? std::string("ok") : err));
    const tt::DiffResult mem = diff_runs(run(false), run(true), o);
    CHECK(r.stat_pairs == mem.stat_pairs && r.sketch_pairs == mem.sketch_pairs && r.a.unmatched == mem.a.unmatched &&
              r.layers.size() == mem.layers.size() && r.overall.sum_ee == mem.overall.sum_ee && r.ok == mem.ok,
          "the same result as the packets diffed in memory");
    CHECK(r.a.path == pa && r.b.manifest.model_id == "org/model-q4" && r.a.manifest.seed == 42, "paths and manifests");
    bool models = false, prompts = false, seeds = false;
    for (const std::string& w : r.warnings) {
        models |= has(w, "different models (A: org/model-bf16, B: org/model-q4)");
        prompts |= has(w, "the prompts differ") && has(w, "not comparable");
        seeds |= has(w, "the seeds differ (A 42, B 7)");
    }
    CHECK(models && prompts && seeds, "warnings: different models, prompts and seeds");

    tt::DiffResult self;
    CHECK(tt::diff_files(pa, pa, o, self, err) && self.ok && self.overall.identical() && self.warnings.empty(),
          "diff_files a a: identical, no warnings");

    std::string bytes = read_all(pb);
    const size_t data_off = tt::kTtrcHeaderBytes + tt::manifest_to_json(mb).size();
    CHECK(bytes.size() == data_off + 37 * tt::kTtrcRecordBytes, "b.ttrc holds 37 records");
    std::string damaged = bytes;
    damaged[data_off + 4 * tt::kTtrcRecordBytes + 100] ^= 0x40; // record 5's payload
    CHECK(write_all(pd, damaged), "a copy with one flipped payload bit");
    err.clear();
    CHECK(!tt::diff_files(pa, pd, o, r, err) && has(err, "record 5 at byte") && has(err, "CRC-32 mismatch"),
          "damaged B refused: " + err);
    err.clear();
    CHECK(!tt::diff_files(pd, pa, o, r, err) && has(err, "CRC-32 mismatch"), "damaged A refused too");
    CHECK(write_all(pt, bytes.substr(0, bytes.size() - 10)), "a copy cut 10 bytes short");
    err.clear();
    CHECK(!tt::diff_files(pa, pt, o, r, err) && has(err, "truncated"), "truncated B refused: " + err);
    err.clear();
    CHECK(!tt::diff_files(pa, dir + "/missing.ttrc", o, r, err) && has(err, "cannot open"), "missing file: " + err);
    err.clear();
    CHECK(write_all(dir + "/text.ttrc", "not a recording at all, just text that is long enough\n") &&
              !tt::diff_files(dir + "/text.ttrc", pa, o, r, err) && has(err, "bad magic"),
          "not a .ttrc file: " + err);
    for (const std::string& f : {pa, pb, pd, pt, dir + "/text.ttrc"}) ::unlink(f.c_str());
}

void test_reports() {
    std::printf("\n[reports: JSON and table]\n");
    tt::DiffOptions o;
    o.max_l2 = 0.5;
    o.min_cosine = 0.7;
    o.fail_on_nan = true;
    const tt::DiffResult r = diff_runs(run(false), run(true), o);
    const std::string j = tt::diff_to_json(r);
    CHECK(tt::json_is_valid(j), "the JSON report is valid RFC 8259");
    std::vector<tt::JsonMember> top;
    CHECK(tt::json_object_members(j, top), "one JSON object");
    std::string keys;
    for (const tt::JsonMember& m : top) keys += m.key + ",";
    CHECK(keys == "tool,format_version,a,b,aligned,token_time_ns,layers,overall,warnings,gates,ok,",
          "top-level members: " + keys);
    CHECK(has(j, "\"tool\":\"tensortrace diff\"") && has(j, "\"format_version\":1"), "tool and format version");
    CHECK(has(j, "\"aligned\":{\"layer_stats\":15,\"sketches\":15,\"tokens\":5,\"sketch_mismatched\":1}"),
          "aligned counts");
    CHECK(has(j, "\"rel_l2\":0.00390625"), "the mlp's relative L2 error 2^-8 in shortest form");
    CHECK(has(j, "\"identical\":true,\"snr_db\":null,\"cosine\":1,\"rel_l2\":0,\"max_abs_diff\":0"),
          "lm_head: identical, SNR +inf written as null");
    CHECK(has(j, "{\"gate\":\"max_l2\",\"threshold\":0.5,\"ok\":false,\"value\":1,\"layer\":\"model.layers.0.self_attn\""),
          "the failed max_l2 gate with its value and layer");
    CHECK(has(j, "{\"gate\":\"fail_on_nan\",\"threshold\":null,\"ok\":true,\"value\":0,\"layer\":null"),
          "the passed fail_on_nan gate");
    CHECK(has(j, "\"ok\":false}") && j.back() == '}', "ok false at the end");
    CHECK(has(j, "\"worst\":{\"token\":0,\"phase\":\"prefill\""), "the worst sketch pair: token and phase");

    const std::string t = tt::diff_to_table(r);
    CHECK(has(t, "LAYER STATISTICS") && has(t, "ACTIVATION SKETCHES") && has(t, "NON-FINITE VALUES"), "table sections");
    CHECK(has(t, "model.layers.0.mlp") && has(t, "+50.00%") && has(t, "-0.25") && has(t, "+100.00%"),
          "mlp row: rms +50%, mean -0.25; self_attn time +100%");
    CHECK(has(t, "48.16") && has(t, "0.70710678") && has(t, "identical"), "sketch rows: 48.16 dB, 0.70710678, identical");
    CHECK(has(t, "step time: A 10.0 us, B 12.5 us per step (+25.00%)"), "step time line");
    CHECK(has(t, "--max-l2 0.5") && has(t, "FAIL") && has(t, "result: FAIL (1 of 3 gates failed)"), "gates and result");
    CHECK(has(t, "warning: packets without a counterpart: A 1, B 1") && has(t, "GATES\n"), "warnings and gates in the table");
    std::printf("%s", t.c_str());

    // Hostile and long names: control bytes become '?', long names keep their end.
    std::vector<PacketPayload> a, b;
    const std::string evil = "evil\x1b[31mred\x07";
    const std::string long_name = std::string(80, 'x') + ".the.end";
    for (const std::string& n : {evil, long_name}) {
        a.push_back(stats(n, 0, TTRC_PHASE_DECODE, 0.f, 1.f, 1.f, 0.f, 10));
        b.push_back(stats(n, 0, TTRC_PHASE_DECODE, 0.f, 1.f, 1.f, 0.f, 10));
    }
    const std::string th = tt::diff_to_table(diff_runs(a, b));
    CHECK(!has(th, "\x1b") && !has(th, "\x07") && has(th, "evil?[31mred?"), "control bytes printed as '?'");
    CHECK(has(th, "..") && has(th, "x.the.end") && !has(th, std::string(60, 'x')), "a long name keeps its end after '..'");
    const std::string jh = tt::diff_to_json(diff_runs(a, b));
    CHECK(tt::json_is_valid(jh) && has(jh, "evil\\u001b[31mred\\u0007"), "JSON escapes the control bytes");
}

bool make_private_dir(std::string* out) {
    char buf[96];
    std::snprintf(buf, sizeof buf, "/dev/shm/tensortrace-diff-test-%d", int(getpid()));
    if (::mkdir(buf, 0700) != 0) return false;
    *out = buf;
    return true;
}

} // namespace

int main() {
    std::printf("\n=== cross-run diff tests ===\n");
    std::string dir;
    CHECK(make_private_dir(&dir), "private test directory on tmpfs");
    test_sketch_math();
    test_metric_delta();
    test_alignment();
    test_gates();
    test_self_diff();
    test_files(dir);
    test_reports();
    CHECK(::rmdir(dir.c_str()) == 0, "test directory removed (nothing left behind)");
    std::printf("\n=== %d passed  %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
