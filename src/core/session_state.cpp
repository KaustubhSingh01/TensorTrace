// SessionState: consumer-side session model (see include/tensortrace/session_state.hpp).
#include "tensortrace/session_state.hpp"

#include "tensortrace/c_api.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <utility>

namespace tt {
namespace {

constexpr uint64_t kRateSlotNs = 100'000'000ull; // 100 ms
constexpr size_t kRateSlots = 10;
constexpr size_t kTokenFlameHistory = 64;

uint64_t sat_add(uint64_t a, uint64_t b) noexcept { return a > UINT64_MAX - b ? UINT64_MAX : a + b; }

// NaN-sticky extremes: once a NaN is seen it stays visible.
void keep_max(float& dst, float v) noexcept {
    if (std::isnan(dst)) return;
    if (std::isnan(v) || v > dst) dst = v;
}
void keep_min(float& dst, float v) noexcept {
    if (std::isnan(dst)) return;
    if (std::isnan(v) || v < dst) dst = v;
}
float running_avg(float avg, uint32_t n_before, float v) noexcept {
    return n_before == 0 ? v : float((double(avg) * n_before + v) / double(n_before + 1));
}

bool has_tile(const PacketPayload& p) noexcept {
    return (p.stats_valid & TTRC_STATS_ATTN_TILE) != 0 && p.attn_rows > 0 && p.attn_cols > 0;
}

} // namespace

// =========================================================================================
void CompareState::begin() noexcept {
    a_.reset();
    b_.reset();
    picking_ = true;
    active_ = false;
}

void CompareState::pick(uint64_t packet_id) noexcept {
    if (!picking_) return;
    if (!a_) {
        a_ = packet_id;
        return;
    }
    if (*a_ == packet_id) return; // B must be a different packet
    b_ = packet_id;
    picking_ = false;
    active_ = true;
}

void CompareState::cancel() noexcept { exit(); }

void CompareState::exit() noexcept {
    a_.reset();
    b_.reset();
    picking_ = false;
    active_ = false;
}

void CompareState::toggle() noexcept {
    if (picking_ || active_) {
        exit();
    } else {
        begin();
    }
}

// =========================================================================================
SessionState::SessionState(SessionLimits limits) : limits_(limits), detector_(limits.anomaly) {
    limits_.anomaly = detector_.config(); // the thresholds actually in use (clamped to their ranges)
    limits_.stream_capacity = std::max<size_t>(limits_.stream_capacity, 1);
    limits_.anomaly_capacity = std::max<size_t>(limits_.anomaly_capacity, 1);
    limits_.token_capacity = std::max<size_t>(limits_.token_capacity, 1);
    limits_.window_tokens = std::max<size_t>(limits_.window_tokens, 1);
    limits_.attention_tiles = std::max<size_t>(limits_.attention_tiles, 1);
    limits_.prefill_keep_tiles = std::min(limits_.prefill_keep_tiles, limits_.attention_tiles / 2);
    limits_.topology_nodes = std::max<size_t>(limits_.topology_nodes, 1);
}

void SessionState::reset() {
    const SessionLimits l = limits_;
    *this = SessionState(l);
}

void SessionState::start_session(uint64_t epoch) {
    const SessionLimits l = limits_;
    const uint64_t seen = sessions_seen_;
    *this = SessionState(l); // also clears the compare selection (L3)
    has_epoch_ = true;
    epoch_ = epoch;
    sessions_seen_ = seen + 1;
}

void SessionState::ingest(const PacketPayload& p, uint64_t arrival_mono_ns) {
    if (!has_epoch_ || p.producer_epoch != epoch_) start_session(p.producer_epoch);
    ++seq_;
    ++packets_total_;
    ++type_counts_[p.packet_type < TTRC_PKT_COUNT ? p.packet_type : TTRC_PKT_COUNT];

    const uint64_t slot = arrival_mono_ns / kRateSlotNs;
    const size_t i = size_t(slot % kRateSlots);
    if (rate_slot_[i] != slot) {
        rate_slot_[i] = slot;
        rate_count_[i] = 0;
    }
    ++rate_count_[i];

    if (!has_mono_) {
        first_mono_ = last_mono_ = p.t_mono_ns;
        has_mono_ = true;
    } else {
        first_mono_ = std::min(first_mono_, p.t_mono_ns);
        last_mono_ = std::max(last_mono_, p.t_mono_ns);
    }

    if (!stream_.empty() && stream_.back().packet_id >= p.packet_id) ++stream_inversions_;
    stream_.push_back(p);
    while (stream_.size() > limits_.stream_capacity) {
        if (stream_[0].packet_id >= stream_[1].packet_id) --stream_inversions_;
        stream_.pop_front();
    }
    // The stored copy carries the producer's bits plus the detector's verdict, so the stream,
    // the layer summary, the attention tiles and the anomaly log all see one mask. (A deque keeps
    // references to the remaining elements valid across push_back / pop_front.)
    PacketPayload& q = stream_.back();
    AnomalyFinding finding;
    uint32_t detected = detector_.observe(q, &finding);
    q.anomaly_mask |= detected;

    int32_t li = -1;
    switch (q.packet_type) {
    case TTRC_PKT_SESSION_META:
        manifest_merge_session_meta(manifest_, q);
        has_meta_ = true;
        break;
    case TTRC_PKT_TOKEN_BOUNDARY: ingest_token(q); break;
    case TTRC_PKT_LAYER_STATS:
    case TTRC_PKT_ATTN_HEAD:
    case TTRC_PKT_ACTIVATION_SKETCH: li = ingest_layer(q); break;
    default: break;
    }
    if (li >= 0 && q.packet_type == TTRC_PKT_LAYER_STATS) {
        // Drift over the rolling windows that now include this packet's token.
        LayerSummary& l = layers_[size_t(li)];
        AnomalyFinding df;
        const uint32_t drift = detector_.observe_drift(l.name, q.phase, layer_drift(l), limits_.window_tokens, &df);
        if (drift != 0) {
            q.anomaly_mask |= drift;
            detected |= drift;
            if (!l.recent.empty()) l.recent.back().anomaly_mask |= drift;
            if (finding.bit == 0 || df.score > finding.score) finding = df;
        }
    }
    const uint32_t mask = q.anomaly_mask & TTRC_ANOM_ALL_MASK;
    if (mask == 0) return;
    if (li >= 0) {
        LayerSummary& l = layers_[size_t(li)];
        l.anomaly_mask_any |= mask;
        ++l.anomaly_packets;
    }
    record_anomaly(q, detected, finding);
}

uint64_t SessionState::packets_of_type(uint8_t type) const noexcept {
    return type_counts_[type < TTRC_PKT_COUNT ? type : TTRC_PKT_COUNT];
}

double SessionState::rate_hz(uint64_t now_mono_ns) const noexcept {
    const uint64_t cur = now_mono_ns / kRateSlotNs;
    uint64_t n = 0;
    for (size_t i = 0; i < kRateSlots; ++i) {
        if (rate_slot_[i] <= cur && rate_slot_[i] + kRateSlots > cur) n += rate_count_[i];
    }
    return double(n); // packets in the last ~1 s
}

const PacketPayload* SessionState::find_packet(uint64_t packet_id) const noexcept {
    if (stream_inversions_ != 0) {
        for (auto r = stream_.rbegin(); r != stream_.rend(); ++r) {
            if (r->packet_id == packet_id) return &*r;
        }
        return nullptr;
    }
    const auto it = std::lower_bound(stream_.begin(), stream_.end(), packet_id,
                                     [](const PacketPayload& p, uint64_t id) { return p.packet_id < id; });
    return (it != stream_.end() && it->packet_id == packet_id) ? &*it : nullptr;
}

// =========================================================================================
// Layers
// =========================================================================================
int32_t SessionState::layer_for(const PacketPayload& p) {
    const std::string_view name = layer_name_of(p);
    const std::string key(name);
    const auto it = layer_by_name_.find(key);
    if (it != layer_by_name_.end()) return it->second;
    const int32_t order = p.layer_index >= 0 ? p.layer_index : last_layer_index_;
    const int32_t node = insert_topology(name, order);
    if (node < 0) {
        ++dropped_names_;
        return -1;
    }
    LayerSummary l;
    l.name = key;
    l.layer_index = p.layer_index;
    l.topology_node = node;
    layers_.push_back(std::move(l));
    const int32_t idx = int32_t(layers_.size() - 1);
    nodes_[size_t(node)].layer = idx;
    layer_by_name_.emplace(key, idx);
    return idx;
}

int32_t SessionState::ingest_layer(const PacketPayload& p) {
    const int32_t li = layer_for(p);
    if (p.layer_index >= 0) last_layer_index_ = p.layer_index;
    if (li < 0) return -1;
    LayerSummary& l = layers_[size_t(li)];
    if (l.first_packet_id == 0) l.first_packet_id = p.packet_id;
    l.last_packet_id = p.packet_id;
    if (p.layer_index >= 0) l.layer_index = p.layer_index;
    if (!has_layer_token_ || p.token_index > max_token_) max_token_ = p.token_index;
    has_layer_token_ = true;

    if (p.packet_type == TTRC_PKT_ACTIVATION_SKETCH) {
        ++l.sketch_packets;
        return li;
    }
    if (p.packet_type == TTRC_PKT_ATTN_HEAD) {
        ++l.attn_packets;
        l.attn_heads = std::max(l.attn_heads, p.attn_total_heads);
        ingest_attention(p, li);
        return li;
    }

    // LayerStats.
    ++l.packets;
    l.kind = p.layer_kind;
    l.device_kind = p.device_kind;
    l.device_index = p.device_index;
    l.dtype = p.dtype;
    l.shape_ndim = uint8_t(std::min<uint32_t>(p.shape_ndim, kMaxShapeDims));
    for (size_t d = 0; d < kMaxShapeDims; ++d) l.shape[d] = d < l.shape_ndim ? p.shape[d] : 0;
    l.depth = p.depth;
    l.attn_heads = std::max(l.attn_heads, p.attn_total_heads);
    latest_layer_token_ = p.token_index;
    latest_phase_ = p.phase;

    // Flame time (M3): exclusive time when the producer measured it; otherwise only a root
    // frame's inclusive time counts (a nested frame's time is already inside its parent).
    uint64_t flame = 0;
    if ((p.stats_valid & TTRC_STATS_EXCLUSIVE_VALID) != 0) {
        flame = p.exclusive_ns;
    } else if (p.depth == 0) {
        flame = p.inclusive_ns;
    } else {
        ++l.untimed_nested;
    }
    l.total_inclusive_ns = sat_add(l.total_inclusive_ns, p.inclusive_ns);
    l.total_flame_ns = sat_add(l.total_flame_ns, flame);
    l.cum_latency_ns.add(double(p.inclusive_ns));
    const bool basic = (p.stats_valid & TTRC_STATS_BASIC) != 0;
    const bool attn_metrics = (p.stats_valid & TTRC_STATS_ATTN_METRICS) != 0;
    if (basic) {
        l.cum_mean.add(p.mean);
        l.cum_rms.add(p.rms);
        l.cum_abs_max.add(p.abs_max);
        l.cum_sparsity.add(p.sparsity);
    }
    if (attn_metrics) l.cum_attn_entropy.add(p.attn_entropy);

    // Per-token sample (rolling window), aggregated over calls within the same token.
    if (l.recent.empty() || l.recent.back().token_index != p.token_index || l.recent.back().phase != p.phase) {
        l.recent.emplace_back();
        l.recent.back().token_index = p.token_index;
        l.recent.back().phase = p.phase;
        while (l.recent.size() > 2 * limits_.window_tokens + 1) l.recent.pop_front();
    }
    MetricSample& s = l.recent.back();
    ++s.calls;
    s.stats_valid |= p.stats_valid;
    s.inclusive_ns = sat_add(s.inclusive_ns, p.inclusive_ns);
    s.flame_ns = sat_add(s.flame_ns, flame);
    s.anomaly_mask |= p.anomaly_mask & TTRC_ANOM_ALL_MASK;
    s.last_packet_id = p.packet_id;
    if (basic) {
        const uint32_t n = s.stat_calls;
        s.mean = running_avg(s.mean, n, p.mean);
        s.stddev = running_avg(s.stddev, n, p.stddev);
        s.rms = running_avg(s.rms, n, p.rms);
        s.sparsity = running_avg(s.sparsity, n, p.sparsity);
        if (n == 0) {
            s.abs_max = p.abs_max;
            s.max_val = p.max_val;
            s.min_val = p.min_val;
        } else {
            keep_max(s.abs_max, p.abs_max);
            keep_max(s.max_val, p.max_val);
            keep_min(s.min_val, p.min_val);
        }
        s.nan_count += p.nan_count;
        s.inf_count += p.inf_count;
        ++s.stat_calls;
    }
    if ((p.stats_valid & TTRC_STATS_EXTRAS) != 0) {
        s.kurtosis = running_avg(s.kurtosis, s.kurt_calls, p.kurtosis);
        ++s.kurt_calls;
    }
    if (attn_metrics) {
        const uint32_t n = s.attn_calls;
        s.attn_entropy = running_avg(s.attn_entropy, n, p.attn_entropy);
        s.attn_sink_mass = running_avg(s.attn_sink_mass, n, p.attn_sink_mass);
        if (n == 0) {
            s.attn_max = p.attn_max;
        } else {
            keep_max(s.attn_max, p.attn_max);
        }
        ++s.attn_calls;
    }

    // Per-token flame total (shown next to the TokenBoundary latency).
    bool found = false;
    for (auto it = token_flame_.rbegin(); it != token_flame_.rend(); ++it) {
        if (it->first == p.token_index) {
            it->second = sat_add(it->second, flame);
            found = true;
            break;
        }
    }
    if (!found) {
        token_flame_.emplace_back(p.token_index, flame);
        while (token_flame_.size() > kTokenFlameHistory) token_flame_.pop_front();
    }

    if (has_tile(p)) ingest_attention(p, li);
    return li;
}

const LayerSummary* SessionState::find_layer(std::string_view name) const noexcept {
    const int32_t i = layer_index_of(name);
    return i < 0 ? nullptr : &layers_[size_t(i)];
}

int32_t SessionState::layer_index_of(std::string_view name) const noexcept {
    const auto it = layer_by_name_.find(std::string(name));
    return it == layer_by_name_.end() ? -1 : it->second;
}

const MetricSample* SessionState::last_sample(const LayerSummary& l) const noexcept {
    return l.recent.empty() ? nullptr : &l.recent.back();
}

std::vector<const MetricSample*> SessionState::window_samples(const LayerSummary& l, size_t windows_back) const {
    std::vector<const MetricSample*> out;
    if (l.recent.empty()) return out;
    const uint8_t phase = l.recent.back().phase;
    const size_t w = limits_.window_tokens;
    size_t skip = windows_back * w;
    for (auto it = l.recent.rbegin(); it != l.recent.rend() && out.size() < w; ++it) {
        if (it->phase != phase) continue;
        if (skip > 0) {
            --skip;
            continue;
        }
        out.push_back(&*it);
    }
    std::reverse(out.begin(), out.end());
    return out;
}

WindowSummary SessionState::layer_window(const LayerSummary& l, size_t windows_back) const {
    WindowSummary w;
    const std::vector<const MetricSample*> samples = window_samples(l, windows_back);
    w.tokens = samples.size();
    if (samples.empty()) return w;
    w.first_token = samples.front()->token_index;
    w.last_token = samples.back()->token_index;
    for (const MetricSample* s : samples) {
        w.inclusive_ns.add(double(s->inclusive_ns));
        w.flame_ns.add(double(s->flame_ns));
        if (s->stat_calls > 0) {
            w.mean.add(s->mean);
            w.rms.add(s->rms);
            w.abs_max.add(s->abs_max);
            w.sparsity.add(s->sparsity);
        }
        if (s->attn_calls > 0) w.attn_entropy.add(s->attn_entropy);
    }
    w.max_abs_max = w.abs_max.empty() ? 0.0f : float(w.abs_max.max);
    return w;
}

LayerDrift SessionState::layer_drift(const LayerSummary& l) const {
    LayerDrift d;
    d.current = layer_window(l, 0);
    d.previous = layer_window(l, 1);
    d.valid = d.current.tokens >= 2 && d.previous.tokens >= 2;
    if (!d.current.rms.empty() && !d.previous.rms.empty()) d.rms_delta = d.current.rms.mean - d.previous.rms.mean;
    if (!d.current.abs_max.empty() && !d.previous.abs_max.empty()) {
        d.abs_max_delta = double(d.current.max_abs_max) - double(d.previous.max_abs_max);
    }
    if (!d.current.sparsity.empty() && !d.previous.sparsity.empty()) {
        d.sparsity_delta = d.current.sparsity.mean - d.previous.sparsity.mean;
    }
    if (d.previous.inclusive_ns.mean > 0) d.latency_ratio = d.current.inclusive_ns.mean / d.previous.inclusive_ns.mean;
    return d;
}

// =========================================================================================
// Topology
// =========================================================================================
// Siblings are ordered by (order_index, first_seq); both are fixed at creation, so a sorted
// insert keeps every child list ordered.
void SessionState::insert_child(std::vector<int32_t>& list, int32_t node) {
    const auto pos = std::upper_bound(list.begin(), list.end(), node, [&](int32_t a, int32_t b) {
        const TopologyNode& x = nodes_[size_t(a)];
        const TopologyNode& y = nodes_[size_t(b)];
        if (x.order_index != y.order_index) return x.order_index < y.order_index;
        return x.first_seq < y.first_seq;
    });
    list.insert(pos, node);
}

int32_t SessionState::insert_topology(std::string_view name, int32_t order_index) {
    // Count the missing prefixes first so the memory guard is applied all-or-nothing.
    size_t missing = 0;
    for (size_t end = 0;; ++end) {
        end = name.find('.', end);
        const std::string_view prefix = end == std::string_view::npos ? name : name.substr(0, end);
        if (node_by_path_.find(std::string(prefix)) == node_by_path_.end()) ++missing;
        if (end == std::string_view::npos) break;
    }
    if (missing == 0) return node_by_path_.find(std::string(name))->second;
    if (nodes_.size() + missing > limits_.topology_nodes) return -1;

    int32_t parent = -1;
    uint32_t depth = 0;
    size_t start = 0;
    for (size_t end = 0;; ++end, ++depth) {
        end = name.find('.', end);
        const bool last = end == std::string_view::npos;
        const std::string prefix(last ? name : name.substr(0, end));
        const auto it = node_by_path_.find(prefix);
        int32_t idx;
        if (it != node_by_path_.end()) {
            idx = it->second;
        } else {
            TopologyNode n;
            n.full = prefix;
            n.label = std::string(name.substr(start, (last ? name.size() : end) - start));
            n.parent = parent;
            n.depth = depth;
            n.order_index = order_index;
            n.first_seq = seq_;
            nodes_.push_back(std::move(n));
            idx = int32_t(nodes_.size() - 1);
            node_by_path_.emplace(prefix, idx);
            insert_child(parent < 0 ? roots_ : nodes_[size_t(parent)].children, idx);
            visible_dirty_ = true;
        }
        parent = idx;
        if (last) return idx;
        start = end + 1;
    }
}

const std::vector<int32_t>& SessionState::visible_nodes() {
    if (!visible_dirty_) return visible_;
    visible_.clear();
    std::vector<int32_t> stack(roots_.rbegin(), roots_.rend());
    while (!stack.empty()) {
        const int32_t n = stack.back();
        stack.pop_back();
        visible_.push_back(n);
        const TopologyNode& node = nodes_[size_t(n)];
        if (node.expanded) stack.insert(stack.end(), node.children.rbegin(), node.children.rend());
    }
    visible_dirty_ = false;
    return visible_;
}

void SessionState::set_expanded(int32_t node, bool expanded) {
    if (node < 0 || size_t(node) >= nodes_.size()) return;
    if (nodes_[size_t(node)].expanded != expanded) {
        nodes_[size_t(node)].expanded = expanded;
        visible_dirty_ = true;
    }
}

void SessionState::set_all_expanded(bool expanded) {
    for (TopologyNode& n : nodes_) n.expanded = expanded;
    visible_dirty_ = true;
}

// =========================================================================================
// Flame
// =========================================================================================
std::pair<uint64_t, uint8_t> SessionState::reference_token() const noexcept {
    if (has_token_ && !tokens_.empty()) return {tokens_.back().token_index, tokens_.back().phase};
    return {latest_layer_token_, latest_phase_};
}

std::vector<FlameEntry> SessionState::flame(FlameScope scope) const {
    std::vector<FlameEntry> out;
    const auto [ref_token, ref_phase] = reference_token();
    const uint64_t w = limits_.window_tokens;
    const uint64_t lo = ref_token + 1 >= w ? ref_token + 1 - w : 0;
    uint64_t total = 0;
    for (size_t i = 0; i < layers_.size(); ++i) {
        const LayerSummary& l = layers_[i];
        FlameEntry e;
        e.layer = int32_t(i);
        if (scope == FlameScope::Session) {
            e.flame_ns = l.total_flame_ns;
            e.inclusive_ns = l.total_inclusive_ns;
            e.calls = l.packets;
        } else {
            for (const MetricSample& s : l.recent) {
                if (s.phase != ref_phase) continue;
                const bool in = scope == FlameScope::LastToken ? s.token_index == ref_token
                                                                : (s.token_index >= lo && s.token_index <= ref_token);
                if (!in) continue;
                e.flame_ns = sat_add(e.flame_ns, s.flame_ns);
                e.inclusive_ns = sat_add(e.inclusive_ns, s.inclusive_ns);
                e.calls += s.calls;
            }
        }
        if (e.calls == 0) continue;
        total = sat_add(total, e.flame_ns);
        out.push_back(e);
    }
    std::sort(out.begin(), out.end(), [](const FlameEntry& a, const FlameEntry& b) {
        if (a.flame_ns != b.flame_ns) return a.flame_ns > b.flame_ns;
        return a.layer < b.layer;
    });
    for (FlameEntry& e : out) e.share = total > 0 ? double(e.flame_ns) / double(total) : 0.0;
    return out;
}

uint64_t SessionState::flame_total_ns(FlameScope scope) const {
    uint64_t total = 0;
    for (const FlameEntry& e : flame(scope)) total = sat_add(total, e.flame_ns);
    return total;
}

// =========================================================================================
// Tokens, attention, anomalies
// =========================================================================================
void SessionState::ingest_token(const PacketPayload& p) {
    TokenRecord r;
    r.token_index = p.token_index;
    r.phase = p.phase;
    r.latency_ns = p.inclusive_ns;
    r.n_tokens = p.sample_count;
    r.gpu_timed = (p.stats_valid & TTRC_STATS_GPU_TIMED) != 0;
    r.t_mono_ns = p.t_mono_ns;
    r.t_real_ns = p.t_real_ns;
    r.packet_id = p.packet_id;
    for (auto it = token_flame_.rbegin(); it != token_flame_.rend(); ++it) {
        if (it->first == p.token_index) {
            r.flame_ns = it->second;
            break;
        }
    }
    tokens_.push_back(r);
    while (tokens_.size() > limits_.token_capacity) tokens_.pop_front();
    has_token_ = true;
    last_boundary_token_ = p.token_index;
}

uint64_t SessionState::latest_token() const noexcept { return has_token_ ? last_boundary_token_ : max_token_; }

uint64_t SessionState::session_elapsed_ns() const noexcept { return has_mono_ ? last_mono_ - first_mono_ : 0; }

void SessionState::ingest_attention(const PacketPayload& p, int32_t layer) {
    const uint32_t rows = std::min<uint32_t>(p.attn_rows, kMaxAttnDim);
    const uint32_t cols = std::min<uint32_t>(p.attn_cols, kMaxAttnDim);
    if ((p.stats_valid & TTRC_STATS_ATTN_TILE) == 0 || rows == 0 || cols == 0) return;
    AttnTile t;
    t.packet_id = p.packet_id;
    t.token_index = p.token_index;
    t.phase = p.phase;
    t.packet_type = p.packet_type;
    t.head = p.attn_head_idx;
    t.heads = p.attn_total_heads;
    t.rows = rows;
    t.cols = cols;
    t.q_len = uint32_t(p.aux_u64 >> 32);
    t.k_len = uint32_t(p.aux_u64 & 0xffffffffu);
    t.metrics_valid = (p.stats_valid & TTRC_STATS_ATTN_METRICS) != 0;
    t.downsampled = (p.flags & TTRC_FLAG_ATTN_DOWNSAMPLED) != 0;
    t.entropy = p.attn_entropy;
    t.max_weight = p.attn_max;
    t.sink_mass = p.attn_sink_mass;
    t.anomaly_mask = p.anomaly_mask & TTRC_ANOM_ALL_MASK;
    t.data.resize(size_t(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) t.data[size_t(r) * cols + c] = p.data[ttrc_attn_index(r, c)];
    }
    AttnKey key{layers_[size_t(layer)].name, p.token_index, p.attn_head_idx};
    attn_.insert_or_assign(key, std::move(t));
    latest_attn_ = key;
    if (!(p.phase == TTRC_PHASE_PREFILL && keep_prefill_tile(key, p.packet_id))) attn_order_.emplace_back(key, p.packet_id);
    while (attn_.size() > limits_.attention_tiles && !attn_order_.empty()) {
        const auto& front = attn_order_.front();
        const auto f = attn_.find(front.first);
        if (f != attn_.end() && f->second.packet_id == front.second) attn_.erase(f);
        attn_order_.pop_front();
    }
    if (attn_order_.size() > 4 * limits_.attention_tiles + 16) compact_attn_order();
}

bool SessionState::keep_prefill_tile(const AttnKey& key, uint64_t packet_id) {
    if (limits_.prefill_keep_tiles == 0) return false;
    auto [it, fresh] = prefill_keep_.try_emplace(key.layer);
    PrefillKeep& k = it->second;
    if (fresh) {
        k.token_index = key.token_index;
    } else if (key.token_index > k.token_index) {
        // A newer prefill of this layer: the previous one becomes evictable, before anything else.
        for (auto e = k.tiles.rbegin(); e != k.tiles.rend(); ++e) attn_order_.push_front(std::move(*e));
        prefill_kept_ -= k.tiles.size();
        k.tiles.clear();
        k.token_index = key.token_index;
    } else if (key.token_index < k.token_index) {
        return false; // an older prefill arriving late is evicted like any other tile
    }
    if (prefill_kept_ >= limits_.prefill_keep_tiles) return false;
    k.tiles.emplace_back(key, packet_id);
    ++prefill_kept_;
    return true;
}

void SessionState::compact_attn_order() {
    // Entries for overwritten keys are stale; rebuild the eviction order from the live tiles
    // that are not kept as the newest prefill of their layer.
    std::set<std::pair<AttnKey, uint64_t>> kept;
    for (const auto& [layer, k] : prefill_keep_) kept.insert(k.tiles.begin(), k.tiles.end());
    std::vector<std::pair<uint64_t, const AttnKey*>> live;
    live.reserve(attn_.size());
    for (const auto& [k, t] : attn_) {
        if (kept.count({k, t.packet_id}) == 0) live.emplace_back(t.packet_id, &k);
    }
    std::sort(live.begin(), live.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::deque<std::pair<AttnKey, uint64_t>> order;
    for (const auto& [id, k] : live) order.emplace_back(*k, id);
    attn_order_ = std::move(order);
}

const AttnTile* SessionState::attention(std::string_view layer, uint64_t token_index, uint16_t head) const {
    const auto it = attn_.find(AttnKey{std::string(layer), token_index, head});
    return it == attn_.end() ? nullptr : &it->second;
}

std::vector<uint16_t> SessionState::attention_heads(std::string_view layer, uint64_t token_index) const {
    std::vector<uint16_t> heads;
    for (auto it = attn_.lower_bound(AttnKey{std::string(layer), token_index, 0});
         it != attn_.end() && it->first.layer == layer && it->first.token_index == token_index; ++it) {
        heads.push_back(it->first.head);
    }
    return heads;
}

std::vector<uint64_t> SessionState::attention_tokens(std::string_view layer) const {
    std::vector<uint64_t> tokens;
    for (auto it = attn_.lower_bound(AttnKey{std::string(layer), 0, 0}); it != attn_.end() && it->first.layer == layer;
         ++it) {
        if (tokens.empty() || tokens.back() != it->first.token_index) tokens.push_back(it->first.token_index);
    }
    return tokens;
}

std::vector<std::string> SessionState::attention_layers() const {
    std::vector<std::string> names;
    for (const auto& [k, t] : attn_) {
        if (names.empty() || names.back() != k.layer) names.push_back(k.layer);
    }
    return names;
}

void SessionState::record_anomaly(const PacketPayload& p, uint32_t detected, const AnomalyFinding& f) {
    AnomalyEvent e;
    e.detected = detected & TTRC_ANOM_ALL_MASK;
    e.finding = f.bit;
    e.value = f.value;
    e.expected = f.expected;
    e.score = f.score;
    e.packet_id = p.packet_id;
    e.token_index = p.token_index;
    e.t_mono_ns = p.t_mono_ns;
    e.t_real_ns = p.t_real_ns;
    e.mask = p.anomaly_mask & TTRC_ANOM_ALL_MASK;
    e.packet_type = p.packet_type;
    e.phase = p.phase;
    e.layer = std::string(layer_name_of(p));
    e.abs_max = p.abs_max;
    e.max_val = p.max_val;
    e.min_val = p.min_val;
    e.attn_entropy = p.attn_entropy;
    e.nan_count = p.nan_count;
    e.inf_count = p.inf_count;
    e.inclusive_ns = p.inclusive_ns;
    anomalies_.push_back(std::move(e));
    while (anomalies_.size() > limits_.anomaly_capacity) anomalies_.pop_front();
    ++anomaly_total_;
}

// =========================================================================================
// Formatting (L7)
// =========================================================================================
std::string format_wall_clock(uint64_t real_ns) {
    if (real_ns == 0) return "--:--:--.---";
    const time_t sec = time_t(real_ns / 1000000000ull);
    const unsigned ms = unsigned((real_ns / 1000000ull) % 1000ull);
    struct tm tmv{};
    if (::localtime_r(&sec, &tmv) == nullptr) return "--:--:--.---";
    char buf[32];
    std::snprintf(buf, sizeof buf, "%02d:%02d:%02d.%03u", tmv.tm_hour, tmv.tm_min, tmv.tm_sec, ms);
    return buf;
}

std::string format_duration_ns(uint64_t ns) {
    char buf[32];
    if (ns < 1000ull) {
        std::snprintf(buf, sizeof buf, "%llu ns", static_cast<unsigned long long>(ns));
    } else if (ns < 1000000ull) {
        std::snprintf(buf, sizeof buf, "%.1f us", double(ns) / 1e3);
    } else if (ns < 1000000000ull) {
        std::snprintf(buf, sizeof buf, "%.2f ms", double(ns) / 1e6);
    } else {
        std::snprintf(buf, sizeof buf, "%.2f s", double(ns) / 1e9);
    }
    return buf;
}

} // namespace tt
