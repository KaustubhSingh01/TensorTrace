// Cross-run diff (P3.3): alignment of two runs, exact sketch metrics, regression gates and
// the JSON / table reports. See include/tensortrace/diff.hpp for the definitions.
#include "tensortrace/diff.hpp"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string_view>
#include <utility>

namespace tt {
namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

// The same NaN / infinity in both runs (a finite value is never "the same non-finite").
bool same_nonfinite(double a, double b) noexcept {
    return (std::isnan(a) && std::isnan(b)) || (std::isinf(a) && a == b);
}

std::string name_of(const PacketPayload& p) {
    return std::string(p.layer_name, strnlen(p.layer_name, sizeof p.layer_name));
}

void put_bytes(std::string& k, uint64_t v, int n) {
    for (int i = 0; i < n; ++i) k += char((v >> (8 * i)) & 0xFF);
}

__attribute__((format(printf, 2, 3))) void appendf(std::string& o, const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    const int n = std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if (size_t(n) < sizeof buf) {
        o.append(buf, size_t(n));
        return;
    }
    std::string big(size_t(n) + 1, '\0');
    va_start(ap, fmt);
    std::vsnprintf(big.data(), big.size(), fmt, ap);
    va_end(ap);
    big.resize(size_t(n));
    o += big;
}

std::string fmtd(const char* fmt, double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, fmt, v);
    return buf;
}

// Terminal-safe text: control bytes become '?'; UTF-8 sequences are kept.
std::string printable(std::string_view s) {
    std::string o;
    o.reserve(s.size());
    for (const char c : s) o += (static_cast<unsigned char>(c) < 0x20 || c == 0x7F) ? '?' : c;
    return o;
}

// The last `w` bytes of a name, marked with ".." when cut (the end is the specific part).
std::string fit_left(const std::string& s, size_t w) {
    if (s.size() <= w) return s;
    if (w <= 2) return s.substr(s.size() - w);
    size_t from = s.size() - (w - 2);
    while (from < s.size() && (static_cast<unsigned char>(s[from]) & 0xC0) == 0x80) ++from; // UTF-8 boundary
    return ".." + s.substr(from);
}

std::string fmt_time(double ns) {
    if (!std::isfinite(ns)) return "-";
    const double a = std::fabs(ns);
    if (a < 1e3) return fmtd("%.0f ns", ns);
    if (a < 1e6) return fmtd("%.1f us", ns / 1e3);
    if (a < 1e9) return fmtd("%.2f ms", ns / 1e6);
    return fmtd("%.2f s", ns / 1e9);
}

std::string fmt_pct(double rel) {
    if (std::isnan(rel)) return "-";
    if (std::isinf(rel)) return rel > 0 ? "+inf%" : "-inf%";
    return fmtd("%+.2f%%", rel * 100.0);
}

std::string fmt_signed(double v) {
    if (std::isnan(v)) return "-";
    if (std::isinf(v)) return v > 0 ? "+inf" : "-inf";
    if (v == 0.0) return "0";
    return fmtd("%+.4g", v);
}

std::string fmt_g(double v, const char* fmt = "%.4g") {
    if (std::isnan(v)) return "-";
    if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
    if (v == 0.0) return "0";
    return fmtd(fmt, v);
}

// JSON object writer: k() writes the comma and the member name.
struct Obj {
    std::string& o;
    bool first = true;
    explicit Obj(std::string& out) : o(out) { o += '{'; }
    std::string& k(const char* key) {
        if (!first) o += ',';
        first = false;
        o += '"';
        o += key;
        o += "\":";
        return o;
    }
    void end() { o += '}'; }
};

void json_str_or_null(std::string& o, const std::string& v) {
    if (v.empty()) o += "null";
    else json_append_string(o, v);
}

void json_bool(std::string& o, bool v) { o += v ? "true" : "false"; }

void metric_json(std::string& o, const MetricDelta& d) {
    Obj m(o);
    json_append_uint(m.k("n"), d.n);
    json_append_number(m.k("a"), d.mean_a());
    json_append_number(m.k("b"), d.mean_b());
    json_append_number(m.k("delta"), d.delta());
    json_append_number(m.k("rel"), d.rel());
    json_append_number(m.k("max_abs_delta"), d.n > 0 ? d.max_abs_delta : kNaN);
    json_append_uint(m.k("nonfinite_same"), d.nonfinite_same);
    json_append_uint(m.k("nonfinite_diff"), d.nonfinite_diff);
    m.end();
}

void sketch_json(std::string& o, const SketchDelta& s) {
    Obj m(o);
    json_append_uint(m.k("pairs"), s.pairs);
    json_append_uint(m.k("values"), s.values);
    json_bool(m.k("identical"), s.identical());
    json_append_number(m.k("snr_db"), s.snr_db());
    json_append_number(m.k("cosine"), s.cosine());
    json_append_number(m.k("rel_l2"), s.rel_l2());
    json_append_number(m.k("max_abs_diff"), s.max_abs_diff());
    json_append_number(m.k("outlier_amplification"), s.outlier_amplification());
    json_append_uint(m.k("nonfinite_same"), s.nonfinite_same);
    json_append_uint(m.k("nonfinite_diff"), s.nonfinite_diff);
    json_append_uint(m.k("mismatched"), s.mismatched);
    m.end();
}

void run_json(std::string& o, const DiffRun& r) {
    Obj m(o);
    json_append_string(m.k("path"), r.path);
    json_str_or_null(m.k("model_id"), r.manifest.model_id);
    json_str_or_null(m.k("backend"), r.manifest.backend);
    json_str_or_null(m.k("dtype"), r.manifest.dtype);
    json_str_or_null(m.k("device"), r.manifest.device);
    json_str_or_null(m.k("prompt_hash"), r.manifest.prompt_hash);
    if (r.manifest.has_seed) json_append_uint(m.k("seed"), r.manifest.seed);
    else m.k("seed") += "null";
    json_append_uint(m.k("packets"), r.packets);
    json_append_uint(m.k("layer_stats"), r.layer_stats);
    json_append_uint(m.k("attn_heads"), r.attn_heads);
    json_append_uint(m.k("sketches"), r.sketches);
    json_append_uint(m.k("token_boundaries"), r.token_boundaries);
    json_append_uint(m.k("nan"), r.nan_values);
    json_append_uint(m.k("inf"), r.inf_values);
    json_append_uint(m.k("sketch_nonfinite"), r.sketch_nonfinite);
    json_append_uint(m.k("unmatched"), r.unmatched);
    json_append_uint(m.k("sanitized"), r.sanitized);
    json_append_uint(m.k("skipped"), r.skipped);
    m.end();
}

// Larger relative L2 error is worse; NaN (nothing measured) is never worse.
bool worse_rel_l2(double x, double current) noexcept {
    if (std::isnan(x)) return false;
    if (std::isnan(current)) return true;
    return x > current;
}

} // namespace

// ---------------------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------------------
void MetricDelta::add(double a, double b) noexcept {
    if (std::isfinite(a) && std::isfinite(b)) {
        ++n;
        sum_a += a;
        sum_b += b;
        max_abs_delta = std::max(max_abs_delta, std::fabs(b - a));
    } else if (same_nonfinite(a, b)) {
        ++nonfinite_same;
    } else {
        ++nonfinite_diff;
    }
}

double MetricDelta::mean_a() const noexcept { return n > 0 ? sum_a / double(n) : kNaN; }
double MetricDelta::mean_b() const noexcept { return n > 0 ? sum_b / double(n) : kNaN; }
double MetricDelta::delta() const noexcept { return n > 0 ? (sum_b - sum_a) / double(n) : kNaN; }

double MetricDelta::rel() const noexcept {
    if (n == 0) return kNaN;
    if (sum_a == 0.0) return sum_b == 0.0 ? 0.0 : (sum_b > 0.0 ? kInf : -kInf);
    return (sum_b - sum_a) / std::fabs(sum_a);
}

void SketchDelta::add(const float* a, const float* b, size_t n) noexcept {
    ++pairs;
    for (size_t i = 0; i < n; ++i) {
        const double x = a[i], y = b[i]; // float -> double is exact; so are the products below
        if (std::isfinite(x) && std::isfinite(y)) {
            ++values;
            sum_aa += x * x;
            sum_bb += y * y;
            sum_ab += x * y;
            const double e = y - x;
            sum_ee += e * e;
            max_abs_e = std::max(max_abs_e, std::fabs(e));
            max_abs_a = std::max(max_abs_a, std::fabs(x));
            max_abs_b = std::max(max_abs_b, std::fabs(y));
        } else if (same_nonfinite(x, y)) {
            ++nonfinite_same;
        } else {
            ++nonfinite_diff;
        }
    }
}

void SketchDelta::merge(const SketchDelta& o) noexcept {
    pairs += o.pairs;
    values += o.values;
    nonfinite_same += o.nonfinite_same;
    nonfinite_diff += o.nonfinite_diff;
    mismatched += o.mismatched;
    sum_aa += o.sum_aa;
    sum_bb += o.sum_bb;
    sum_ab += o.sum_ab;
    sum_ee += o.sum_ee;
    max_abs_e = std::max(max_abs_e, o.max_abs_e);
    max_abs_a = std::max(max_abs_a, o.max_abs_a);
    max_abs_b = std::max(max_abs_b, o.max_abs_b);
}

double SketchDelta::snr_db() const noexcept {
    if (nonfinite_diff > 0) return -kInf;
    if (values == 0) return kNaN;
    if (sum_ee == 0.0) return kInf;
    if (sum_aa == 0.0) return -kInf;
    return 10.0 * std::log10(sum_aa / sum_ee);
}

double SketchDelta::cosine() const noexcept {
    if (nonfinite_diff > 0 || values == 0) return kNaN;
    if (sum_ee == 0.0) return 1.0; // identical (including two all-zero samples)
    if (sum_aa == 0.0 || sum_bb == 0.0) return 0.0;
    const double c = sum_ab / (std::sqrt(sum_aa) * std::sqrt(sum_bb));
    return std::clamp(c, -1.0, 1.0);
}

double SketchDelta::rel_l2() const noexcept {
    if (nonfinite_diff > 0) return kInf;
    if (values == 0) return kNaN;
    if (sum_ee == 0.0) return 0.0;
    if (sum_aa == 0.0) return kInf;
    return std::sqrt(sum_ee / sum_aa);
}

double SketchDelta::max_abs_diff() const noexcept {
    if (nonfinite_diff > 0) return kInf;
    if (values == 0) return kNaN;
    return max_abs_e;
}

double SketchDelta::outlier_amplification() const noexcept {
    if (values == 0) return kNaN;
    if (max_abs_a == 0.0) return max_abs_b == 0.0 ? 1.0 : kInf;
    return max_abs_b / max_abs_a;
}

// ---------------------------------------------------------------------------------------
// Alignment
// ---------------------------------------------------------------------------------------
DiffBuilder::DiffBuilder() = default;

void DiffBuilder::add_a(const PacketPayload& p) { add(false, p); }
void DiffBuilder::add_b(const PacketPayload& p) { add(true, p); }

uint32_t DiffBuilder::layer_id(const PacketPayload& p) {
    std::string name = name_of(p);
    const auto it = layer_ids_.find(name);
    if (it != layer_ids_.end()) return it->second;
    const uint32_t id = uint32_t(r_.layers.size());
    LayerDiff l;
    l.name = name;
    l.kind = p.layer_kind;
    r_.layers.push_back(std::move(l));
    layer_ids_.emplace(std::move(name), id);
    return id;
}

// (type, phase, token_index, layer_name) and the occurrence of that key in its run.
std::string DiffBuilder::key(const PacketPayload& p, bool side_b) {
    std::string k;
    k.reserve(16 + sizeof p.layer_name);
    k += char(p.packet_type);
    k += char(p.phase);
    put_bytes(k, p.token_index, 8);
    k.append(p.layer_name, strnlen(p.layer_name, sizeof p.layer_name));
    const uint32_t occurrence = (side_b ? occurrences_b_ : occurrences_a_)[k]++;
    put_bytes(k, occurrence, 4);
    return k;
}

void DiffBuilder::note_nonfinite(bool side_b, uint32_t layer, uint64_t nan, uint64_t inf) {
    DiffRun& run = side_b ? r_.b : r_.a;
    LayerDiff& l = r_.layers[layer];
    run.nan_values += nan;
    run.inf_values += inf;
    (side_b ? l.nan_b : l.nan_a) += nan;
    (side_b ? l.inf_b : l.inf_a) += inf;
    if ((nan > 0 || inf > 0) && run.first_nonfinite_layer.empty()) run.first_nonfinite_layer = l.name;
}

void DiffBuilder::compare_stats(const StatEntry& a, const PacketPayload& b) {
    LayerDiff& l = r_.layers[a.layer];
    ++l.stat_pairs;
    ++r_.stat_pairs;
    if (a.inclusive_ns > 0 && b.inclusive_ns > 0) l.time_ns.add(double(a.inclusive_ns), double(b.inclusive_ns));
    if ((a.stats_valid & b.stats_valid & TTRC_STATS_BASIC) != 0) {
        l.mean.add(a.mean, b.mean);
        l.rms.add(a.rms, b.rms);
        l.abs_max.add(a.abs_max, b.abs_max);
        l.sparsity.add(a.sparsity, b.sparsity);
    }
    if ((a.stats_valid & b.stats_valid & TTRC_STATS_ATTN_METRICS) != 0) l.attn_entropy.add(a.attn_entropy, b.attn_entropy);
}

void DiffBuilder::compare_sketch(const SketchEntry& a, const PacketPayload& b) {
    LayerDiff& l = r_.layers[a.layer];
    if (a.values.size() != b.data_count || a.stride != b.aux_u64 || a.numel != b.numel) {
        ++l.sketch.mismatched;
        ++r_.overall.mismatched;
        ++r_.sketch_mismatched;
        return;
    }
    SketchDelta one;
    one.add(a.values.data(), b.data, a.values.size());
    if (one.measured() && (!l.has_worst || worse_rel_l2(one.rel_l2(), l.worst_rel_l2))) {
        l.has_worst = true;
        l.worst_token = b.token_index;
        l.worst_phase = b.phase;
        l.worst_snr_db = one.snr_db();
        l.worst_cosine = one.cosine();
        l.worst_rel_l2 = one.rel_l2();
    }
    l.sketch.merge(one);
    r_.overall.merge(one);
    ++r_.sketch_pairs;
}

void DiffBuilder::add(bool side_b, const PacketPayload& p) {
    DiffRun& run = side_b ? r_.b : r_.a;
    ++run.packets;
    switch (p.packet_type) {
    case TTRC_PKT_LAYER_STATS: {
        ++run.layer_stats;
        const uint32_t li = layer_id(p);
        note_nonfinite(side_b, li, p.nan_count, p.inf_count);
        const std::string k = key(p, side_b);
        if (!side_b) {
            StatEntry e;
            e.layer = li;
            e.stats_valid = p.stats_valid;
            e.inclusive_ns = p.inclusive_ns;
            e.mean = p.mean;
            e.rms = p.rms;
            e.abs_max = p.abs_max;
            e.sparsity = p.sparsity;
            e.attn_entropy = p.attn_entropy;
            stat_index_.emplace(k, uint32_t(stats_.size()));
            stats_.push_back(e);
            break;
        }
        const auto it = stat_index_.find(k);
        if (it == stat_index_.end() || stats_[it->second].matched) {
            ++run.unmatched;
            ++r_.layers[li].unmatched_b;
            break;
        }
        stats_[it->second].matched = true;
        compare_stats(stats_[it->second], p);
        break;
    }
    case TTRC_PKT_ATTN_HEAD: {
        ++run.attn_heads;
        note_nonfinite(side_b, layer_id(p), p.nan_count, p.inf_count);
        break;
    }
    case TTRC_PKT_ACTIVATION_SKETCH: {
        ++run.sketches;
        const uint32_t li = layer_id(p);
        const uint32_t n = std::min<uint32_t>(p.data_count, uint32_t(kDataElems));
        uint64_t bad = 0;
        for (uint32_t i = 0; i < n; ++i) bad += std::isfinite(p.data[i]) ? 0 : 1;
        run.sketch_nonfinite += bad;
        if (bad > 0 && run.first_nonfinite_layer.empty()) run.first_nonfinite_layer = r_.layers[li].name;
        const std::string k = key(p, side_b);
        if (!side_b) {
            SketchEntry e;
            e.layer = li;
            e.stride = p.aux_u64;
            e.numel = p.numel;
            e.values.assign(p.data, p.data + n);
            sketch_index_.emplace(k, uint32_t(sketches_.size()));
            sketches_.push_back(std::move(e));
            break;
        }
        const auto it = sketch_index_.find(k);
        if (it == sketch_index_.end() || sketches_[it->second].matched) {
            ++run.unmatched;
            ++r_.layers[li].unmatched_b;
            break;
        }
        SketchEntry& a = sketches_[it->second];
        a.matched = true;
        compare_sketch(a, p);
        std::vector<float>().swap(a.values); // compared: release it
        break;
    }
    case TTRC_PKT_TOKEN_BOUNDARY: {
        ++run.token_boundaries;
        const std::string k = key(p, side_b);
        if (!side_b) {
            token_index_.emplace(k, uint32_t(tokens_.size()));
            tokens_.push_back(TokenEntry{false, p.inclusive_ns});
            break;
        }
        const auto it = token_index_.find(k);
        if (it == token_index_.end() || tokens_[it->second].matched) {
            ++run.unmatched;
            break;
        }
        TokenEntry& a = tokens_[it->second];
        a.matched = true;
        ++r_.token_pairs;
        if (a.inclusive_ns > 0 && p.inclusive_ns > 0) r_.token_time_ns.add(double(a.inclusive_ns), double(p.inclusive_ns));
        break;
    }
    default: break; // SessionMeta: the manifest is in the file header
    }
}

DiffResult DiffBuilder::finish(const DiffOptions& o) {
    for (const StatEntry& e : stats_) {
        if (e.matched) continue;
        ++r_.a.unmatched;
        ++r_.layers[e.layer].unmatched_a;
    }
    for (const SketchEntry& e : sketches_) {
        if (e.matched) continue;
        ++r_.a.unmatched;
        ++r_.layers[e.layer].unmatched_a;
    }
    for (const TokenEntry& e : tokens_) r_.a.unmatched += e.matched ? 0 : 1;

    // Warnings: what makes the comparison weaker than it looks.
    const RunManifest& ma = r_.a.manifest;
    const RunManifest& mb = r_.b.manifest;
    if (!ma.model_id.empty() && !mb.model_id.empty() && ma.model_id != mb.model_id) {
        r_.warnings.push_back("the runs are of different models (A: " + ma.model_id + ", B: " + mb.model_id + ")");
    }
    if (!ma.prompt_hash.empty() && !mb.prompt_hash.empty() && ma.prompt_hash != mb.prompt_hash) {
        r_.warnings.push_back("the prompts differ (prompt hash A " + ma.prompt_hash + ", B " + mb.prompt_hash +
                              "): the activations are not comparable");
    }
    if (ma.has_seed && mb.has_seed && ma.seed != mb.seed) {
        r_.warnings.push_back("the seeds differ (A " + std::to_string(ma.seed) + ", B " + std::to_string(mb.seed) + ")");
    }
    if (r_.a.unmatched > 0 || r_.b.unmatched > 0) {
        r_.warnings.push_back("packets without a counterpart: A " + std::to_string(r_.a.unmatched) + ", B " +
                              std::to_string(r_.b.unmatched) + " (the runs do not cover the same steps and layers)");
    }
    if (r_.sketch_mismatched > 0) {
        r_.warnings.push_back("aligned sketches of another length, stride or tensor size, not compared: " +
                              std::to_string(r_.sketch_mismatched));
    }
    if (r_.a.sketches == 0 || r_.b.sketches == 0) {
        const char* who = (r_.a.sketches == 0 && r_.b.sketches == 0) ? "neither run has" : (r_.a.sketches == 0 ? "run A has no" : "run B has no");
        r_.warnings.push_back(std::string(who) +
                              " activation sketches: SNR, cosine and L2 need them (PyTorch deep mode, the ggml "
                              "bridge's sketch_values, the demo's --sketch-values)");
    }
    for (const DiffRun* run : {&r_.a, &r_.b}) {
        if (run->sanitized == 0 && run->skipped == 0) continue;
        r_.warnings.push_back("run " + std::string(run == &r_.a ? "A" : "B") + ": " + std::to_string(run->sanitized) +
                              " packets had corrupt fields clamped, " + std::to_string(run->skipped) +
                              " of unknown types were skipped");
    }

    // Gates.
    if (o.fail_on_nan) {
        DiffGate g;
        g.name = "fail_on_nan";
        const DiffRun& b = r_.b;
        const uint64_t n = b.nan_values + b.inf_values + b.sketch_nonfinite;
        g.value = double(n);
        g.ok = n == 0;
        g.layer = b.first_nonfinite_layer;
        g.detail = g.ok ? "run B has no NaN or Inf value"
                        : "run B has " + std::to_string(b.nan_values) + " NaN and " + std::to_string(b.inf_values) +
                              " Inf values in its statistics and " + std::to_string(b.sketch_nonfinite) +
                              " in its sketches (first in " + printable(b.first_nonfinite_layer) + ")";
        r_.gates.push_back(std::move(g));
    }
    const auto sketch_gate = [&](const char* name, double threshold, bool want_max) {
        DiffGate g;
        g.name = name;
        g.threshold = threshold;
        g.value = kNaN;
        const LayerDiff* worst = nullptr;
        for (const LayerDiff& l : r_.layers) {
            if (!l.sketch.measured()) continue;
            const double v = want_max ? l.sketch.rel_l2() : l.sketch.cosine();
            // rel_l2 is never NaN here; a NaN cosine (a diverged value) is the worst possible
            const bool w = worst == nullptr ||
                           (want_max ? v > g.value : (std::isnan(v) && !std::isnan(g.value)) || v < g.value);
            if (w) {
                worst = &l;
                g.value = v;
            }
        }
        if (worst == nullptr) {
            g.ok = false;
            g.detail = "no activation sketch values were compared";
        } else {
            g.layer = worst->name;
            g.ok = want_max ? g.value <= threshold : g.value >= threshold; // NaN fails
            const char* what = want_max ? "largest relative L2 error " : "lowest cosine similarity ";
            const std::string value = std::isnan(g.value) ? std::string("undefined (a value is finite in one run only)")
                                                          : fmt_g(g.value, want_max ? "%.6g" : "%.8f");
            g.detail = what + value + " in " + printable(worst->name);
        }
        r_.gates.push_back(std::move(g));
    };
    if (o.max_l2) sketch_gate("max_l2", *o.max_l2, true);
    if (o.min_cosine) sketch_gate("min_cosine", *o.min_cosine, false);
    r_.ok = std::all_of(r_.gates.begin(), r_.gates.end(), [](const DiffGate& g) { return g.ok; });

    stats_.clear();
    sketches_.clear();
    tokens_.clear();
    return std::move(r_);
}

bool diff_files(const std::string& path_a, const std::string& path_b, const DiffOptions& o, DiffResult& out,
                std::string& error) {
    DiffBuilder builder;
    for (const bool side_b : {false, true}) {
        const std::string& path = side_b ? path_b : path_a;
        DiffRun& run = side_b ? builder.run_b() : builder.run_a();
        TtrcReader reader;
        if (!reader.open(path)) {
            error = reader.error();
            return false;
        }
        run.path = path;
        run.manifest = reader.manifest();
        PacketPayload p{};
        TtrcStatus s;
        while ((s = reader.next(p)) == TtrcStatus::Ok) {
            if (side_b) builder.add_b(p);
            else builder.add_a(p);
        }
        if (s != TtrcStatus::End) {
            error = reader.error();
            return false;
        }
        run.sanitized = reader.sanitized();
        run.skipped = reader.skipped();
    }
    out = builder.finish(o);
    return true;
}

// ---------------------------------------------------------------------------------------
// Reports
// ---------------------------------------------------------------------------------------
std::string diff_to_json(const DiffResult& r) {
    std::string o;
    o.reserve(4096 + r.layers.size() * 1024);
    Obj top(o);
    json_append_string(top.k("tool"), "tensortrace diff");
    json_append_uint(top.k("format_version"), 1);
    run_json(top.k("a"), r.a);
    run_json(top.k("b"), r.b);
    {
        Obj al(top.k("aligned"));
        json_append_uint(al.k("layer_stats"), r.stat_pairs);
        json_append_uint(al.k("sketches"), r.sketch_pairs);
        json_append_uint(al.k("tokens"), r.token_pairs);
        json_append_uint(al.k("sketch_mismatched"), r.sketch_mismatched);
        al.end();
    }
    metric_json(top.k("token_time_ns"), r.token_time_ns);
    top.k("layers") += '[';
    for (size_t i = 0; i < r.layers.size(); ++i) {
        const LayerDiff& l = r.layers[i];
        if (i > 0) o += ',';
        Obj m(o);
        json_append_string(m.k("name"), l.name);
        json_append_string(m.k("kind"), layer_kind_str(l.kind));
        json_append_uint(m.k("layer_stats"), l.stat_pairs);
        json_append_uint(m.k("unmatched_a"), l.unmatched_a);
        json_append_uint(m.k("unmatched_b"), l.unmatched_b);
        metric_json(m.k("time_ns"), l.time_ns);
        metric_json(m.k("mean"), l.mean);
        metric_json(m.k("rms"), l.rms);
        metric_json(m.k("abs_max"), l.abs_max);
        metric_json(m.k("sparsity"), l.sparsity);
        metric_json(m.k("attn_entropy"), l.attn_entropy);
        {
            Obj c(m.k("nan"));
            json_append_uint(c.k("a"), l.nan_a);
            json_append_uint(c.k("b"), l.nan_b);
            c.end();
        }
        {
            Obj c(m.k("inf"));
            json_append_uint(c.k("a"), l.inf_a);
            json_append_uint(c.k("b"), l.inf_b);
            c.end();
        }
        sketch_json(m.k("sketch"), l.sketch);
        if (l.has_worst) {
            Obj w(m.k("worst"));
            json_append_uint(w.k("token"), l.worst_token);
            json_append_string(w.k("phase"), phase_str(l.worst_phase));
            json_append_number(w.k("snr_db"), l.worst_snr_db);
            json_append_number(w.k("cosine"), l.worst_cosine);
            json_append_number(w.k("rel_l2"), l.worst_rel_l2);
            w.end();
        } else {
            m.k("worst") += "null";
        }
        m.end();
    }
    o += ']';
    sketch_json(top.k("overall"), r.overall);
    top.k("warnings") += '[';
    for (size_t i = 0; i < r.warnings.size(); ++i) {
        if (i > 0) o += ',';
        json_append_string(o, r.warnings[i]);
    }
    o += ']';
    top.k("gates") += '[';
    for (size_t i = 0; i < r.gates.size(); ++i) {
        const DiffGate& g = r.gates[i];
        if (i > 0) o += ',';
        Obj m(o);
        json_append_string(m.k("gate"), g.name);
        if (g.name == "fail_on_nan") m.k("threshold") += "null";
        else json_append_number(m.k("threshold"), g.threshold);
        json_bool(m.k("ok"), g.ok);
        json_append_number(m.k("value"), g.value);
        json_str_or_null(m.k("layer"), g.layer);
        json_append_string(m.k("detail"), g.detail);
        m.end();
    }
    o += ']';
    json_bool(top.k("ok"), r.ok);
    top.end();
    return o;
}

std::string diff_to_table(const DiffResult& r) {
    std::string o;
    const auto run_lines = [&](const char* label, const DiffRun& run) {
        appendf(o, "  %s  %s\n", label, printable(run.path).c_str());
        std::string facts;
        for (const std::string* v : {&run.manifest.model_id, &run.manifest.dtype, &run.manifest.backend, &run.manifest.device}) {
            if (v->empty()) continue;
            if (!facts.empty()) facts += ", ";
            facts += printable(*v);
        }
        if (run.manifest.has_seed) facts += (facts.empty() ? "seed " : ", seed ") + std::to_string(run.manifest.seed);
        appendf(o, "     %s%s%llu packets: %llu layer statistics, %llu sketches, %llu steps\n", facts.c_str(),
                facts.empty() ? "" : "; ", (unsigned long long)run.packets, (unsigned long long)run.layer_stats,
                (unsigned long long)run.sketches, (unsigned long long)run.token_boundaries);
    };
    o += "tensortrace diff (B - A)\n";
    run_lines("A", r.a);
    run_lines("B", r.b);
    appendf(o, "  aligned: %llu layer statistics, %llu sketches, %llu steps; without a counterpart: A %llu, B %llu\n",
            (unsigned long long)r.stat_pairs, (unsigned long long)r.sketch_pairs, (unsigned long long)r.token_pairs,
            (unsigned long long)r.a.unmatched, (unsigned long long)r.b.unmatched);
    if (r.token_time_ns.n > 0) {
        appendf(o, "  step time: A %s, B %s per step (%s)\n", fmt_time(r.token_time_ns.mean_a()).c_str(),
                fmt_time(r.token_time_ns.mean_b()).c_str(), fmt_pct(r.token_time_ns.rel()).c_str());
    }

    size_t w = 5;
    for (const LayerDiff& l : r.layers) w = std::max(w, printable(l.name).size());
    w = std::min<size_t>(w, 40);
    const auto name_col = [&](const std::string& n) { return fit_left(printable(n), w); };

    o += "\nLAYER STATISTICS: B - A over the aligned calls (time inclusive; rms and |x| max relative)\n";
    appendf(o, "%-*s %6s %10s %10s %9s %10s %9s %9s %10s %9s\n", int(w), "LAYER", "CALLS", "TIME A", "TIME B", "dTIME",
            "dMEAN", "dRMS", "dABSMAX", "dSPARSITY", "dENTROPY");
    size_t rows = 0;
    for (const LayerDiff& l : r.layers) {
        if (l.stat_pairs == 0) continue;
        ++rows;
        appendf(o, "%-*s %6llu %10s %10s %9s %10s %9s %9s %10s %9s\n", int(w), name_col(l.name).c_str(),
                (unsigned long long)l.stat_pairs, fmt_time(l.time_ns.mean_a()).c_str(),
                fmt_time(l.time_ns.mean_b()).c_str(), fmt_pct(l.time_ns.rel()).c_str(),
                fmt_signed(l.mean.delta()).c_str(), fmt_pct(l.rms.rel()).c_str(), fmt_pct(l.abs_max.rel()).c_str(),
                fmt_signed(l.sparsity.delta()).c_str(), fmt_signed(l.attn_entropy.delta()).c_str());
    }
    if (rows == 0) o += "(no layer statistics were aligned)\n";

    o += "\nACTIVATION SKETCHES: B against A over the sampled values\n";
    appendf(o, "%-*s %6s %8s %8s %11s %10s %10s %9s  %s\n", int(w), "LAYER", "PAIRS", "VALUES", "SNR dB", "COSINE",
            "REL L2", "MAX ABS", "OUTLIERx", "WORST");
    rows = 0;
    const auto sketch_row = [&](const std::string& name, const SketchDelta& s, const std::string& worst) {
        const double cos = s.cosine();
        appendf(o, "%-*s %6llu %8llu %8s %11s %10s %10s %9s  %s\n", int(w), name.c_str(), (unsigned long long)s.pairs,
                (unsigned long long)s.values, fmt_g(s.snr_db(), "%.2f").c_str(),
                std::isnan(cos) ? "-" : fmtd("%.8f", cos).c_str(), fmt_g(s.rel_l2()).c_str(),
                fmt_g(s.max_abs_diff()).c_str(), fmt_g(s.outlier_amplification(), "%.3f").c_str(), worst.c_str());
    };
    for (const LayerDiff& l : r.layers) {
        if (l.sketch.pairs == 0 && l.sketch.mismatched == 0) continue;
        ++rows;
        std::string worst;
        if (l.sketch.nonfinite_diff > 0) worst = std::to_string(l.sketch.nonfinite_diff) + " non-finite in one run; ";
        if (l.sketch.mismatched > 0) worst += std::to_string(l.sketch.mismatched) + " mismatched; ";
        if (l.has_worst && !l.sketch.identical()) {
            worst += "token " + std::to_string(l.worst_token) + " " + std::string(phase_str(l.worst_phase)) +
                     " (rel L2 " + fmt_g(l.worst_rel_l2) + ")";
        }
        if (worst.empty()) worst = l.sketch.identical() ? "identical" : "-";
        sketch_row(name_col(l.name), l.sketch, worst);
    }
    if (rows == 0) {
        o += "(no activation sketches were aligned)\n";
    } else {
        sketch_row(fit_left("all layers", w), r.overall, r.overall.identical() ? "identical" : "");
    }

    o += "\nNON-FINITE VALUES (statistics NaN / Inf, sketch values)\n";
    appendf(o, "  A: %llu NaN, %llu Inf, %llu in sketches\n", (unsigned long long)r.a.nan_values,
            (unsigned long long)r.a.inf_values, (unsigned long long)r.a.sketch_nonfinite);
    appendf(o, "  B: %llu NaN, %llu Inf, %llu in sketches%s%s\n", (unsigned long long)r.b.nan_values,
            (unsigned long long)r.b.inf_values, (unsigned long long)r.b.sketch_nonfinite,
            r.b.first_nonfinite_layer.empty() ? "" : "; first in ", printable(r.b.first_nonfinite_layer).c_str());

    if (!r.warnings.empty()) o += '\n';
    for (const std::string& warning : r.warnings) appendf(o, "warning: %s\n", printable(warning).c_str());

    o += "\nGATES\n";
    if (r.gates.empty()) {
        o += "  none given (--fail-on-nan, --max-l2, --min-cosine)\nresult: compared\n";
        return o;
    }
    size_t failed = 0;
    for (const DiffGate& g : r.gates) {
        failed += g.ok ? 0 : 1;
        std::string flag = g.name == "fail_on_nan" ? "--fail-on-nan"
                           : g.name == "max_l2"    ? "--max-l2 " + fmtd("%g", g.threshold)
                                                   : "--min-cosine " + fmtd("%g", g.threshold);
        appendf(o, "  %-22s %s  %s\n", flag.c_str(), g.ok ? "pass" : "FAIL", g.detail.c_str());
    }
    if (failed == 0) appendf(o, "result: pass (%zu of %zu gates)\n", r.gates.size(), r.gates.size());
    else appendf(o, "result: FAIL (%zu of %zu gates failed)\n", failed, r.gates.size());
    return o;
}

} // namespace tt
