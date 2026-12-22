// SessionState: the consumer-side model of one traced session, fed with sanitized packets by
// the live reader or a replay, and read by the TUI panels and the CLI.
//
//   * stream          bounded std::deque of recent packets, uint64_t ids, binary-searchable
//   * topology        unlimited dotted-name tree (memory guard only), siblings ordered by
//                     layer index, then first appearance (execution order)
//   * layers          per-layer cumulative statistics kept apart from a rolling per-token
//                     window, so drift compares [t-W, t] with [t-2W, t-W] (M2 foundation)
//   * flame           exclusive time only: nested frames are never counted twice (M3)
//   * attention       multi-head tile cache keyed by (layer, token, head)
//   * tokens          TokenBoundary history with wall-clock (display) and monotonic (deltas)
//                     stamps (L7)
//   * compare         A/B selection that is cleared on toggle, cancel and session change (L3)
//
// Not thread-safe: the owner serializes ingest() and the readers (the TUI holds one mutex).
#pragma once

#include "tensortrace/exporters.hpp"
#include "tensortrace/protocol.hpp"

#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tt {

struct SessionLimits {
    size_t stream_capacity = 2048;  // recent packets (all types) kept for the stream panel
    size_t anomaly_capacity = 512;  // anomaly log entries
    size_t token_capacity = 1024;   // TokenBoundary records
    size_t window_tokens = 16;      // W of the rolling per-token window
    size_t attention_tiles = 2048;  // cached tiles (oldest evicted first)
    // Newest prefill tiles of each layer kept out of the eviction order (at most
    // attention_tiles / 2), so a prompt heatmap survives long decodes; 0 = strict arrival order.
    size_t prefill_keep_tiles = 0;
    size_t topology_nodes = 1u << 18; // memory guard against hostile producers, not a model limit
};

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

// One layer's metrics for one token. A module called several times in one token (shared or
// tied weights) is aggregated: times summed, mean/rms/std/sparsity averaged, extremes kept.
struct MetricSample {
    uint64_t token_index = 0;
    uint8_t phase = 0;
    uint32_t calls = 0;
    uint32_t stats_valid = 0; // OR of the packets' TTRC_STATS_* bits
    uint64_t inclusive_ns = 0;
    uint64_t flame_ns = 0; // exclusive time (or a root's inclusive time when no exclusive is known)
    float mean = 0, stddev = 0, rms = 0, sparsity = 0;
    float abs_max = 0, max_val = 0, min_val = 0;
    float attn_entropy = 0, attn_max = 0, attn_sink_mass = 0;
    uint32_t nan_count = 0, inf_count = 0;
    uint32_t anomaly_mask = 0;
    uint64_t last_packet_id = 0;
    uint32_t stat_calls = 0; // calls that carried TTRC_STATS_BASIC
    uint32_t attn_calls = 0; // calls that carried TTRC_STATS_ATTN_METRICS
};

struct LayerSummary {
    std::string name;
    int32_t layer_index = -1;
    uint8_t kind = 0, device_kind = 0, device_index = 0, dtype = 0;
    uint8_t shape_ndim = 0;
    int64_t shape[kMaxShapeDims] = {};
    uint32_t depth = 0;
    int32_t topology_node = -1;

    uint64_t packets = 0;        // LayerStats packets
    uint64_t attn_packets = 0;   // AttnHead packets
    uint64_t sketch_packets = 0; // ActivationSketch packets
    uint64_t first_packet_id = 0, last_packet_id = 0;
    uint16_t attn_heads = 0;     // largest attn_total_heads seen

    // Cumulative over the whole session.
    uint64_t total_inclusive_ns = 0;
    uint64_t total_flame_ns = 0;
    uint64_t untimed_nested = 0; // nested packets without exclusive time (not in the flame)
    RunningStats cum_latency_ns, cum_mean, cum_rms, cum_abs_max, cum_sparsity, cum_attn_entropy;
    uint32_t anomaly_mask_any = 0;
    uint64_t anomaly_packets = 0;

    // Rolling per-token samples, oldest first (at most 2 * window_tokens + 1).
    std::deque<MetricSample> recent;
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

struct TopologyNode {
    std::string full;  // "model.layers.3.mlp"
    std::string label; // "mlp"
    int32_t parent = -1;
    uint32_t depth = 0;
    int32_t order_index = -1; // layer index (or the last one seen before it): sort key 1
    uint64_t first_seq = 0;   // arrival order: sort key 2
    int32_t layer = -1;       // index into layers() when packets carry this exact name
    bool expanded = true;
    std::vector<int32_t> children; // sorted by (order_index, first_seq)
};

struct AttnKey {
    std::string layer;
    uint64_t token_index = 0;
    uint16_t head = 0;
    bool operator<(const AttnKey& o) const noexcept {
        if (layer != o.layer) return layer < o.layer;
        if (token_index != o.token_index) return token_index < o.token_index;
        return head < o.head;
    }
    bool operator==(const AttnKey& o) const noexcept {
        return layer == o.layer && token_index == o.token_index && head == o.head;
    }
};

struct AttnTile {
    uint64_t packet_id = 0;
    uint64_t token_index = 0;
    uint8_t phase = 0;
    uint8_t packet_type = 0;
    uint16_t head = 0, heads = 0;
    uint32_t rows = 0, cols = 0;
    uint32_t q_len = 0, k_len = 0;
    bool metrics_valid = false;
    bool downsampled = false;
    float entropy = 0, max_weight = 0, sink_mass = 0;
    uint32_t anomaly_mask = 0;
    std::vector<float> data; // rows * cols, row-major (compact, not the 32-float wire stride)
    float at(uint32_t r, uint32_t c) const noexcept {
        return (r < rows && c < cols) ? data[size_t(r) * cols + c] : 0.0f;
    }
};

struct TokenRecord {
    uint64_t token_index = 0;
    uint8_t phase = 0;
    uint64_t latency_ns = 0;
    uint32_t n_tokens = 0;
    bool gpu_timed = false;
    uint64_t t_mono_ns = 0;
    uint64_t t_real_ns = 0;
    uint64_t flame_ns = 0; // sum of the layers' exclusive time seen for this token
    uint64_t packet_id = 0;
};

struct AnomalyEvent {
    uint64_t packet_id = 0;
    uint64_t token_index = 0;
    uint64_t t_mono_ns = 0;
    uint64_t t_real_ns = 0;
    uint32_t mask = 0;
    uint8_t packet_type = 0;
    uint8_t phase = 0;
    std::string layer;
    float abs_max = 0, max_val = 0, min_val = 0, attn_entropy = 0;
    uint32_t nan_count = 0, inf_count = 0;
    uint64_t inclusive_ns = 0;
};

enum class FlameScope : uint8_t {
    Session,   // cumulative exclusive time per layer
    Window,    // the last W tokens of the newest phase
    LastToken, // the newest token only
};

struct FlameEntry {
    int32_t layer = -1; // index into layers()
    uint64_t flame_ns = 0;
    uint64_t inclusive_ns = 0;
    uint64_t calls = 0;
    double share = 0; // flame_ns / total of the scope
};

// A/B packet selection for the compare view (L3: 64-bit ids, nothing survives a reset).
class CompareState {
public:
    void begin() noexcept; // start picking: A and B cleared
    void pick(uint64_t packet_id) noexcept;
    void cancel() noexcept; // abort picking (Esc)
    void exit() noexcept;   // leave compare mode
    void toggle() noexcept; // begin() when idle, exit() otherwise
    void reset() noexcept { exit(); }
    bool picking() const noexcept { return picking_; }
    bool active() const noexcept { return active_; }
    const std::optional<uint64_t>& a() const noexcept { return a_; }
    const std::optional<uint64_t>& b() const noexcept { return b_; }

private:
    std::optional<uint64_t> a_, b_;
    bool picking_ = false;
    bool active_ = false;
};

class SessionState {
public:
    explicit SessionState(SessionLimits limits = {});

    // Feeds one packet. arrival_mono_ns is the consumer's CLOCK_MONOTONIC (for the rate
    // meter); a new producer epoch starts a fresh session first.
    void ingest(const PacketPayload& p, uint64_t arrival_mono_ns);
    void reset(); // forget everything (keeps the limits)

    const SessionLimits& limits() const noexcept { return limits_; }
    bool has_epoch() const noexcept { return has_epoch_; }
    uint64_t epoch() const noexcept { return epoch_; }
    uint64_t sessions_seen() const noexcept { return sessions_seen_; }

    // Counters.
    uint64_t packets_total() const noexcept { return packets_total_; }
    uint64_t packets_of_type(uint8_t type) const noexcept;
    uint64_t dropped_layer_names() const noexcept { return dropped_names_; }
    double rate_hz(uint64_t now_mono_ns) const noexcept; // packets/s over the last second

    // Stream.
    const std::deque<PacketPayload>& stream() const noexcept { return stream_; }
    // nullptr if evicted. Binary search while ids increase (the reader's invariant); a linear
    // scan once a replayed or hostile stream holds an out-of-order id.
    const PacketPayload* find_packet(uint64_t packet_id) const noexcept;

    // Run metadata (from SessionMeta).
    bool has_meta() const noexcept { return has_meta_; }
    const RunManifest& manifest() const noexcept { return manifest_; }

    // Layers.
    const std::vector<LayerSummary>& layers() const noexcept { return layers_; }
    const LayerSummary* find_layer(std::string_view name) const noexcept;
    int32_t layer_index_of(std::string_view name) const noexcept; // index into layers() or -1
    WindowSummary layer_window(const LayerSummary& l, size_t windows_back = 0) const;
    LayerDrift layer_drift(const LayerSummary& l) const;
    const MetricSample* last_sample(const LayerSummary& l) const noexcept;

    // Topology.
    const std::vector<TopologyNode>& topology() const noexcept { return nodes_; }
    const std::vector<int32_t>& topology_roots() const noexcept { return roots_; }
    const std::vector<int32_t>& visible_nodes(); // depth-first over expanded nodes
    void set_expanded(int32_t node, bool expanded);
    void set_all_expanded(bool expanded);

    // Flame (exclusive time only).
    std::vector<FlameEntry> flame(FlameScope scope) const; // sorted by flame_ns, descending
    uint64_t flame_total_ns(FlameScope scope) const;

    // Tokens.
    const std::deque<TokenRecord>& tokens() const noexcept { return tokens_; }
    bool has_tokens() const noexcept { return has_token_; }
    uint64_t latest_token() const noexcept; // last TokenBoundary, else the newest layer token
    uint64_t max_token() const noexcept { return max_token_; }
    uint64_t session_elapsed_ns() const noexcept; // monotonic, first to last packet

    // Attention.
    const AttnTile* attention(std::string_view layer, uint64_t token_index, uint16_t head) const;
    std::vector<uint16_t> attention_heads(std::string_view layer, uint64_t token_index) const;
    std::vector<uint64_t> attention_tokens(std::string_view layer) const;
    std::vector<std::string> attention_layers() const; // layers with at least one cached tile
    const std::optional<AttnKey>& latest_attention() const noexcept { return latest_attn_; }
    size_t attention_cache_size() const noexcept { return attn_.size(); }

    // Anomalies.
    const std::deque<AnomalyEvent>& anomalies() const noexcept { return anomalies_; }
    uint64_t anomaly_total() const noexcept { return anomaly_total_; }

    CompareState& compare() noexcept { return compare_; }
    const CompareState& compare() const noexcept { return compare_; }

private:
    void start_session(uint64_t epoch);
    void ingest_layer(const PacketPayload& p);
    void ingest_attention(const PacketPayload& p, int32_t layer);
    void ingest_token(const PacketPayload& p);
    void record_anomaly(const PacketPayload& p);
    int32_t layer_for(const PacketPayload& p); // creates the summary + topology path
    int32_t insert_topology(std::string_view name, int32_t order_index);
    void insert_child(std::vector<int32_t>& list, int32_t node);
    std::vector<const MetricSample*> window_samples(const LayerSummary& l, size_t windows_back) const;
    std::pair<uint64_t, uint8_t> reference_token() const noexcept; // (token, phase) flame scopes end at
    void compact_attn_order();
    bool keep_prefill_tile(const AttnKey& key, uint64_t packet_id);

    SessionLimits limits_;
    bool has_epoch_ = false;
    uint64_t epoch_ = 0;
    uint64_t sessions_seen_ = 0;

    uint64_t seq_ = 0;
    uint64_t packets_total_ = 0;
    uint64_t type_counts_[TTRC_PKT_COUNT + 1] = {};
    uint64_t dropped_names_ = 0;
    bool has_mono_ = false;
    uint64_t first_mono_ = 0, last_mono_ = 0;
    uint64_t rate_slot_[10] = {};  // 100 ms buckets of consumer arrival time
    uint64_t rate_count_[10] = {};

    std::deque<PacketPayload> stream_;
    size_t stream_inversions_ = 0; // adjacent pairs in stream_ whose ids do not increase
    bool has_meta_ = false;
    RunManifest manifest_;

    std::vector<LayerSummary> layers_;
    std::unordered_map<std::string, int32_t> layer_by_name_;
    int32_t last_layer_index_ = -1;

    std::vector<TopologyNode> nodes_;
    std::unordered_map<std::string, int32_t> node_by_path_;
    std::vector<int32_t> roots_;
    std::vector<int32_t> visible_;
    bool visible_dirty_ = true;

    std::deque<TokenRecord> tokens_;
    std::deque<std::pair<uint64_t, uint64_t>> token_flame_; // (token, flame ns) of recent tokens
    bool has_token_ = false;
    uint64_t last_boundary_token_ = 0;
    bool has_layer_token_ = false;
    uint64_t max_token_ = 0;
    uint64_t latest_layer_token_ = 0; // token / phase of the newest LayerStats packet
    uint8_t latest_phase_ = 0;

    std::map<AttnKey, AttnTile> attn_;
    std::deque<std::pair<AttnKey, uint64_t>> attn_order_; // (key, packet id) in arrival order
    std::optional<AttnKey> latest_attn_;
    // The newest prefill tiles of each layer stay out of attn_order_, so the causal prompt heatmap
    // survives long decodes. A newer prefill of the layer makes them evictable first.
    struct PrefillKeep {
        uint64_t token_index = 0;
        std::vector<std::pair<AttnKey, uint64_t>> tiles; // (key, packet id)
    };
    std::unordered_map<std::string, PrefillKeep> prefill_keep_;
    size_t prefill_kept_ = 0; // entries in prefill_keep_, at most limits_.prefill_keep_tiles

    std::deque<AnomalyEvent> anomalies_;
    uint64_t anomaly_total_ = 0;

    CompareState compare_;
};

// Display helpers (L7): wall-clock text from CLOCK_REALTIME, durations from monotonic deltas.
std::string format_wall_clock(uint64_t real_ns); // local "HH:MM:SS.mmm"; "--:--:--.---" for 0
std::string format_duration_ns(uint64_t ns);     // "850 ns", "12.3 us", "4.56 ms", "1.23 s"

} // namespace tt
