// Adaptive anomaly detection (see include/tensortrace/anomaly.hpp).
#include "tensortrace/anomaly.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace tt {
namespace {

constexpr double kMadToSigma = 1.4826; // MAD x 1.4826 estimates sigma for normal data
// Scale floors in check units. Log units for |x|max and time: 0.05 is a 5 % change.
constexpr double kLogFloor = 0.05;
constexpr double kEntropyFloorAbs = 0.01; // nats
constexpr double kEntropyFloorRel = 0.02; // of the baseline entropy
constexpr double kSinkFloor = 0.02;       // attention mass
constexpr uint32_t kMaxMadWindow = 256;
constexpr uint32_t kPointChecks =
    TTRC_ANOM_ABSMAX_Z | TTRC_ANOM_LATENCY_SPIKE | TTRC_ANOM_ATTN_ENTROPY_COLLAPSE | TTRC_ANOM_ATTN_SINK;
constexpr uint32_t kDriftChecks = TTRC_ANOM_RMS_DRIFT | TTRC_ANOM_SPARSITY_SHIFT;

// Median of v[0, n), n >= 1 (reorders v).
double median_of(double* v, size_t n) {
    const size_t mid = n / 2;
    std::nth_element(v, v + mid, v + n);
    const double hi = v[mid];
    if (n % 2 != 0) return hi;
    const double lo = *std::max_element(v, v + mid);
    return 0.5 * (lo + hi);
}

double clamp_finite(double v, double lo, double hi, double fallback) {
    if (!std::isfinite(v)) return fallback;
    return std::clamp(v, lo, hi);
}

// Every field within its documented range (non-finite values take the default).
AnomalyConfig sanitized(AnomalyConfig c) {
    const AnomalyConfig d;
    c.checks &= kAdaptiveChecks;
    c.warmup = std::clamp<uint32_t>(c.warmup, 2, 100000);
    c.mad_window = std::clamp<uint32_t>(c.mad_window, 4, kMaxMadWindow);
    c.ewma_alpha = clamp_finite(c.ewma_alpha, 1e-6, 1.0, d.ewma_alpha);
    c.z = clamp_finite(c.z, 1.0, 1000.0, d.z);
    c.absmax_ratio = clamp_finite(c.absmax_ratio, 1.0, 1e6, d.absmax_ratio);
    c.latency_ratio = clamp_finite(c.latency_ratio, 1.0, 1e6, d.latency_ratio);
    c.entropy_ratio = clamp_finite(c.entropy_ratio, 0.0, 1.0, d.entropy_ratio);
    c.sink_mass = clamp_finite(c.sink_mass, 0.0, 1.0, d.sink_mass);
    c.rms_drift = clamp_finite(c.rms_drift, 1e-9, 1e6, d.rms_drift);
    c.sparsity_shift = clamp_finite(c.sparsity_shift, 1e-9, 1.0, d.sparsity_shift);
    c.drift_z = clamp_finite(c.drift_z, 0.0, 1000.0, d.drift_z);
    c.max_series = std::max<size_t>(c.max_series, 1);
    return c;
}

// Welch statistic of the difference of two window means, capped at kScoreCap.
double welch_se(const RunningStats& a, const RunningStats& b) {
    const double diff = std::fabs(a.mean - b.mean);
    if (a.n == 0 || b.n == 0) return 0.0;
    const double se = std::sqrt(a.variance() / double(a.n) + b.variance() / double(b.n));
    if (se > 0.0 && std::isfinite(se)) return std::min(diff / se, kScoreCap);
    return diff > 0.0 ? kScoreCap : 0.0;
}

std::string series_key(std::string_view layer, uint8_t phase, int32_t head) {
    std::string key;
    key.reserve(layer.size() + 6);
    key.append(layer);
    key.push_back('\0');
    key.push_back(char(phase));
    const uint32_t h = uint32_t(head);
    for (int i = 0; i < 4; ++i) key.push_back(char((h >> (8 * i)) & 0xffu));
    return key;
}

struct CheckName {
    const char* name;
    uint32_t bit;
};
constexpr CheckName kCheckNames[] = {
    {"absmax", TTRC_ANOM_ABSMAX_Z},          {"latency", TTRC_ANOM_LATENCY_SPIKE},
    {"entropy", TTRC_ANOM_ATTN_ENTROPY_COLLAPSE}, {"sink", TTRC_ANOM_ATTN_SINK},
    {"rms", TTRC_ANOM_RMS_DRIFT},            {"sparsity", TTRC_ANOM_SPARSITY_SHIFT},
};

bool parse_real(std::string_view s, double& out) {
    if (s.empty() || s.size() > 64) return false;
    char buf[65];
    std::memcpy(buf, s.data(), s.size());
    buf[s.size()] = '\0';
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(buf, &end);
    if (errno != 0 || end != buf + s.size() || !std::isfinite(v)) return false;
    out = v;
    return true;
}

bool parse_count(std::string_view s, uint64_t& out) {
    if (s.empty() || s.size() > 12) return false;
    uint64_t v = 0;
    for (const char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10 + uint64_t(c - '0');
    }
    out = v;
    return true;
}

std::string fmt_real(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%g", v);
    return b;
}

} // namespace

// =========================================================================================
void RunningStats::add(double x) noexcept {
    if (!std::isfinite(x)) {
        ++nonfinite;
        return;
    }
    ++n;
    const double d = x - mean;
    mean += d / double(n);
    m2 += d * (x - mean);
    if (x < min) min = x;
    if (x > max) max = x;
}

double RunningStats::stddev() const noexcept { return std::sqrt(variance()); }

// =========================================================================================
std::string validate_anomaly_config(const AnomalyConfig& c) {
    auto bad = [](const char* what, double v, const char* range) {
        return std::string(what) + " = " + fmt_real(v) + " is outside " + range;
    };
    if ((c.checks & ~kAdaptiveChecks) != 0) return "checks has bits that are not adaptive checks";
    if (c.warmup < 2 || c.warmup > 100000) return bad("warmup", c.warmup, "2..100000");
    if (c.mad_window < 4 || c.mad_window > kMaxMadWindow) return bad("mad_window", c.mad_window, "4..256");
    if (!(c.ewma_alpha > 0.0 && c.ewma_alpha <= 1.0)) return bad("ewma_alpha", c.ewma_alpha, "(0, 1]");
    if (!(c.z >= 1.0 && c.z <= 1000.0)) return bad("z", c.z, "1..1000");
    if (!(c.absmax_ratio >= 1.0 && c.absmax_ratio <= 1e6)) return bad("absmax_ratio", c.absmax_ratio, "1..1e6");
    if (!(c.latency_ratio >= 1.0 && c.latency_ratio <= 1e6)) return bad("latency_ratio", c.latency_ratio, "1..1e6");
    if (!(c.entropy_ratio >= 0.0 && c.entropy_ratio <= 1.0)) return bad("entropy_ratio", c.entropy_ratio, "0..1");
    if (!(c.sink_mass >= 0.0 && c.sink_mass <= 1.0)) return bad("sink_mass", c.sink_mass, "0..1");
    if (!(c.rms_drift > 0.0 && c.rms_drift <= 1e6)) return bad("rms_drift", c.rms_drift, "(0, 1e6]");
    if (!(c.sparsity_shift > 0.0 && c.sparsity_shift <= 1.0)) return bad("sparsity_shift", c.sparsity_shift, "(0, 1]");
    if (!(c.drift_z >= 0.0 && c.drift_z <= 1000.0)) return bad("drift_z", c.drift_z, "0..1000");
    if (c.max_series == 0) return "max_series must be at least 1";
    return "";
}

std::string anomaly_checks_str(uint32_t checks) {
    std::string out;
    for (const CheckName& c : kCheckNames) {
        if ((checks & c.bit) == 0) continue;
        if (!out.empty()) out += ',';
        out += c.name;
    }
    return out.empty() ? "none" : out;
}

int parse_anomaly_option(std::string_view flag, std::string_view value, AnomalyConfig& c, size_t& window_tokens,
                         std::string* err) {
    auto fail = [&](const std::string& why) {
        if (err != nullptr) *err = std::string(flag) + " " + why + " (got '" + std::string(value) + "')";
        return -1;
    };
    // Applies a real number in [lo, hi] (lo excluded when open_lo).
    auto real = [&](double& dst, double lo, double hi, bool open_lo) {
        double v = 0;
        if (!parse_real(value, v) || v > hi || (open_lo ? v <= lo : v < lo)) {
            return fail("must be a number " + std::string(open_lo ? "above " : "from ") + fmt_real(lo) +
                        (open_lo ? " up to " : " to ") + fmt_real(hi));
        }
        dst = v;
        return 1;
    };
    auto count = [&](uint64_t lo, uint64_t hi, uint64_t& dst) {
        uint64_t v = 0;
        if (!parse_count(value, v) || v < lo || v > hi) {
            return fail("must be a whole number from " + std::to_string(lo) + " to " + std::to_string(hi));
        }
        dst = v;
        return 1;
    };

    if (flag == "--anomaly-checks") {
        if (value == "all") {
            c.checks = kAdaptiveChecks;
            return 1;
        }
        if (value == "none") {
            c.checks = 0;
            return 1;
        }
        uint32_t mask = 0;
        size_t start = 0;
        while (start <= value.size()) {
            const size_t comma = value.find(',', start);
            const std::string_view name = value.substr(start, comma == std::string_view::npos ? value.npos : comma - start);
            uint32_t bit = 0;
            for (const CheckName& k : kCheckNames) {
                if (name == k.name) bit = k.bit;
            }
            if (bit == 0) return fail("expects all, none or a comma list of absmax, latency, entropy, sink, rms, sparsity");
            mask |= bit;
            if (comma == std::string_view::npos) break;
            start = comma + 1;
        }
        c.checks = mask;
        return 1;
    }
    if (flag == "--anomaly-z") return real(c.z, 1.0, 1000.0, false);
    if (flag == "--anomaly-alpha") return real(c.ewma_alpha, 0.0, 1.0, true);
    if (flag == "--absmax-ratio") return real(c.absmax_ratio, 1.0, 1e6, false);
    if (flag == "--latency-ratio") return real(c.latency_ratio, 1.0, 1e6, false);
    if (flag == "--entropy-ratio") return real(c.entropy_ratio, 0.0, 1.0, false);
    if (flag == "--sink-mass") return real(c.sink_mass, 0.0, 1.0, false);
    if (flag == "--rms-drift") return real(c.rms_drift, 0.0, 1e6, true);
    if (flag == "--sparsity-shift") return real(c.sparsity_shift, 0.0, 1.0, true);
    if (flag == "--drift-z") return real(c.drift_z, 0.0, 1000.0, false);
    if (flag == "--anomaly-warmup") {
        uint64_t v = 0;
        const int rc = count(2, 100000, v);
        if (rc == 1) c.warmup = uint32_t(v);
        return rc;
    }
    if (flag == "--drift-window") {
        uint64_t v = 0;
        const int rc = count(2, 4096, v);
        if (rc == 1) window_tokens = size_t(v);
        return rc;
    }
    return 0;
}

std::string_view anomaly_options_help() {
    return "adaptive anomaly detection (each layer against its own baseline, per phase):\n"
           "  --anomaly-checks LIST  all, none or a comma list of absmax, latency, entropy,\n"
           "                         sink, rms, sparsity (default: all)\n"
           "  --anomaly-z Z          robust z-score a point check needs, 1..1000 (default 6)\n"
           "  --anomaly-warmup N     samples a series learns before it may alarm (default 8)\n"
           "  --anomaly-alpha A      EWMA weight of the newest sample, (0, 1] (default 0.1)\n"
           "  --absmax-ratio R       outlier: |x|max at least R x its baseline (default 2)\n"
           "  --latency-ratio R      latency spike: time at least R x its baseline (default 5)\n"
           "  --entropy-ratio R      entropy collapse: at most R x its baseline (default 0.5)\n"
           "  --sink-mass M          attention sink: mass on key 0 at least M (default 0.5)\n"
           "  --rms-drift F          drift: window mean rms changes by F x or more (default 0.25)\n"
           "  --sparsity-shift F     drift: window mean sparsity changes by F or more (default 0.15)\n"
           "  --drift-z Z            drift: change in standard errors, 0..1000 (default 4)\n"
           "  --drift-window W       tokens per drift window, 2..4096 (default 16)\n";
}

// =========================================================================================
RobustBaseline::Score RobustBaseline::score(double x, const AnomalyConfig& c, double floor_abs, double floor_rel) const {
    Score s;
    if (n_ == 0) {
        s.center = x;
        return s;
    }
    const size_t k = std::min<size_t>(resid_.size(), kMaxMadWindow);
    double med = 0.0, mad = 0.0;
    if (k > 0) {
        std::array<double, kMaxMadWindow> a;
        for (size_t i = 0; i < k; ++i) a[i] = double(resid_[i]);
        med = median_of(a.data(), k);
        for (size_t i = 0; i < k; ++i) a[i] = std::fabs(double(resid_[i]) - med);
        mad = median_of(a.data(), k);
    }
    s.center = ewma_ + med;
    s.scale = std::max({kMadToSigma * mad, floor_abs, floor_rel * std::fabs(s.center)});
    if (!(s.scale > 0.0)) s.scale = 1e-12; // floors of 0 with a perfectly steady series
    s.z = (x - s.center) / s.scale;
    s.ready = n_ >= std::max<uint32_t>(c.warmup, 2) && k >= 1;
    return s;
}

void RobustBaseline::restart() noexcept {
    n_ = 0;
    ewma_ = 0.0;
    welford_ = RunningStats{};
    resid_.clear();
    pos_ = 0;
    out_run_ = 0;
}

void RobustBaseline::learn(double x, const Score& s, const AnomalyConfig& c) {
    if (!std::isfinite(x)) return;
    if (s.ready && std::fabs(s.z) >= c.z) {
        if (++out_run_ >= kRelearnAfter) {
            restart(); // a regime change: learn the new level from scratch
            ++relearned_;
        }
    } else {
        out_run_ = 0;
    }
    if (n_ == 0) {
        ewma_ = x;
        welford_.add(x);
        n_ = 1;
        return;
    }
    double r = x - ewma_;
    if (s.ready) {
        const double med = s.center - ewma_;
        const double band = c.z * s.scale;
        r = std::clamp(r, med - band, med + band); // winsorized: one spike cannot poison the baseline
    }
    const size_t cap = std::clamp<size_t>(c.mad_window, 4, kMaxMadWindow);
    if (resid_.size() < cap) {
        resid_.push_back(float(r));
    } else {
        resid_[pos_ % resid_.size()] = float(r);
        pos_ = (pos_ + 1) % resid_.size();
    }
    welford_.add(ewma_ + r);
    ewma_ += c.ewma_alpha * r;
    ++n_;
}

// =========================================================================================
AnomalyDetector::AnomalyDetector(AnomalyConfig c) : cfg_(sanitized(c)) {}

void AnomalyDetector::reset() {
    series_.clear();
    dropped_ = 0;
    alarms_ = 0;
}

SeriesState* AnomalyDetector::series_for(std::string_view layer, uint8_t phase, int32_t head) {
    std::string key = series_key(layer, phase, head);
    const auto it = series_.find(key);
    if (it != series_.end()) return &it->second;
    if (series_.size() >= cfg_.max_series) {
        ++dropped_;
        return nullptr;
    }
    return &series_.emplace(std::move(key), SeriesState{}).first->second;
}

const SeriesState* AnomalyDetector::series(std::string_view layer, uint8_t phase, int32_t head) const {
    const auto it = series_.find(series_key(layer, phase, head));
    return it == series_.end() ? nullptr : &it->second;
}

uint32_t AnomalyDetector::observe(const PacketPayload& p, AnomalyFinding* strongest) {
    if (strongest != nullptr) *strongest = AnomalyFinding{};
    uint32_t bits = 0;
    if (p.nan_count != 0) bits |= TTRC_ANOM_NAN;
    if (p.inf_count != 0) bits |= TTRC_ANOM_INF;

    const bool is_layer = p.packet_type == TTRC_PKT_LAYER_STATS;
    const bool is_head = p.packet_type == TTRC_PKT_ATTN_HEAD;
    const uint32_t checks = cfg_.checks & kPointChecks;
    if (checks == 0 || !(is_layer || is_head)) return bits;
    const bool basic = (p.stats_valid & TTRC_STATS_BASIC) != 0;
    const bool attn = (p.stats_valid & TTRC_STATS_ATTN_METRICS) != 0;
    const uint64_t time_ns = (p.stats_valid & TTRC_STATS_EXCLUSIVE_VALID) != 0 ? p.exclusive_ns : p.inclusive_ns;
    const bool want_absmax = is_layer && basic && (checks & TTRC_ANOM_ABSMAX_Z) != 0;
    const bool want_latency = is_layer && time_ns > 0 && (checks & TTRC_ANOM_LATENCY_SPIKE) != 0;
    const bool want_entropy = attn && (checks & TTRC_ANOM_ATTN_ENTROPY_COLLAPSE) != 0;
    const bool want_sink = attn && (checks & TTRC_ANOM_ATTN_SINK) != 0;
    if (!(want_absmax || want_latency || want_entropy || want_sink)) return bits;
    SeriesState* s = series_for(layer_name_of(p), p.phase, is_head ? int32_t(p.attn_head_idx) : -1);
    if (s == nullptr) return bits;

    uint32_t found = 0;
    AnomalyFinding best;
    auto fire = [&](uint32_t bit, double value, double expected, double score) {
        found |= bit;
        if (best.bit == 0 || score > best.score) best = AnomalyFinding{bit, value, expected, std::min(score, kScoreCap)};
    };

    if (want_absmax && std::isfinite(p.abs_max) && p.abs_max > 0.0f) {
        const double x = double(p.abs_max);
        const double lx = std::log(x);
        const RobustBaseline::Score sc = s->absmax.score(lx, cfg_, kLogFloor, 0.0);
        s->last_absmax = sc;
        if (sc.ready && sc.z >= cfg_.z) {
            const double base = std::exp(sc.center);
            if (x >= cfg_.absmax_ratio * base) fire(TTRC_ANOM_ABSMAX_Z, x, base, sc.z);
        }
        s->absmax.learn(lx, sc, cfg_);
    }
    if (want_latency) {
        const double x = double(time_ns);
        const double lx = std::log(x);
        const RobustBaseline::Score sc = s->latency.score(lx, cfg_, kLogFloor, 0.0);
        s->last_latency = sc;
        if (sc.ready && sc.z >= cfg_.z) {
            const double base = std::exp(sc.center);
            if (x >= cfg_.latency_ratio * base) fire(TTRC_ANOM_LATENCY_SPIKE, x, base, sc.z);
        }
        s->latency.learn(lx, sc, cfg_);
    }
    if (want_entropy && std::isfinite(p.attn_entropy) && p.attn_entropy >= 0.0f) {
        const double h = double(p.attn_entropy);
        const RobustBaseline::Score sc = s->entropy.score(h, cfg_, kEntropyFloorAbs, kEntropyFloorRel);
        s->last_entropy = sc;
        if (sc.ready && sc.z <= -cfg_.z && h <= cfg_.entropy_ratio * sc.center) {
            fire(TTRC_ANOM_ATTN_ENTROPY_COLLAPSE, h, sc.center, -sc.z);
        }
        s->entropy.learn(h, sc, cfg_);
    }
    if (want_sink && std::isfinite(p.attn_sink_mass) && p.attn_sink_mass >= 0.0f) {
        const double m = double(p.attn_sink_mass);
        const RobustBaseline::Score sc = s->sink.score(m, cfg_, kSinkFloor, 0.0);
        s->last_sink = sc;
        if (sc.ready && sc.z >= cfg_.z && m >= cfg_.sink_mass) fire(TTRC_ANOM_ATTN_SINK, m, sc.center, sc.z);
        s->sink.learn(m, sc, cfg_);
    }

    if (found != 0) {
        ++alarms_;
        ++s->alarms;
    }
    if (strongest != nullptr) *strongest = best;
    return bits | found;
}

uint32_t AnomalyDetector::observe_drift(std::string_view layer, uint8_t phase, const LayerDrift& d,
                                        size_t window_tokens, AnomalyFinding* strongest) {
    if (strongest != nullptr) *strongest = AnomalyFinding{};
    const uint32_t checks = cfg_.checks & kDriftChecks;
    if (checks == 0) return 0;
    SeriesState* s = series_for(layer, phase, -1);
    if (s == nullptr) return 0;
    const uint64_t w = std::max<size_t>(window_tokens, 1);
    // Two full windows of samples with statistics (rms and sparsity are added together).
    s->drift_full = d.current.rms.n >= w && d.previous.rms.n >= w;
    if (!s->drift_full) return 0;

    uint32_t found = 0;
    AnomalyFinding best;
    auto fire = [&](uint32_t bit, double value, double expected, double score) {
        found |= bit;
        if (best.bit == 0 || score > best.score) best = AnomalyFinding{bit, value, expected, score};
    };
    if ((checks & TTRC_ANOM_RMS_DRIFT) != 0) {
        const double cur = d.current.rms.mean, prev = d.previous.rms.mean;
        const double rel = std::min(std::fabs(cur - prev) / std::max(std::fabs(prev), 1e-30), kScoreCap);
        s->rms_change = cur >= prev ? rel : -rel;
        s->rms_se = welch_se(d.current.rms, d.previous.rms);
        if (s->rms_armed) {
            if (rel >= cfg_.rms_drift && s->rms_se >= cfg_.drift_z) {
                s->rms_armed = false;
                fire(TTRC_ANOM_RMS_DRIFT, cur, prev, s->rms_se);
            }
        } else if (rel < 0.5 * cfg_.rms_drift) {
            s->rms_armed = true;
        }
    }
    if ((checks & TTRC_ANOM_SPARSITY_SHIFT) != 0) {
        const double cur = d.current.sparsity.mean, prev = d.previous.sparsity.mean;
        const double change = std::fabs(cur - prev);
        s->sparsity_change = cur - prev;
        s->sparsity_se = welch_se(d.current.sparsity, d.previous.sparsity);
        if (s->sparsity_armed) {
            if (change >= cfg_.sparsity_shift && s->sparsity_se >= cfg_.drift_z) {
                s->sparsity_armed = false;
                fire(TTRC_ANOM_SPARSITY_SHIFT, cur, prev, s->sparsity_se);
            }
        } else if (change < 0.5 * cfg_.sparsity_shift) {
            s->sparsity_armed = true;
        }
    }
    if (found != 0) {
        ++alarms_;
        ++s->alarms;
    }
    if (strongest != nullptr) *strongest = best;
    return found;
}

} // namespace tt
