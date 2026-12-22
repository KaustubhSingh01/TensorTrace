// Perfetto / Chrome Trace Event Format export of a recording (P3.4).
//
// The output is one JSON object with one trace event per line, loadable in ui.perfetto.dev
// (and chrome://tracing):
//
//   {"traceEvents":[
//   {"name":"process_name","ph":"M","pid":1,"tid":1,"args":{"name":"<model> (<dtype>, <device>)"}},
//   {"name":"decode step","cat":"step","ph":"X","ts":1234.567,"dur":405.776,"pid":1,"tid":12,...},
//   ...
//   ],
//   "displayTimeUnit":"ns",
//   "metadata":{"tensortrace_format":"tensortrace-perfetto",...,"manifest":{...}}}
//
// Tracks. One process (pid 1, named after the model) with one thread per phase: prefill
// (tid 11), decode (tid 12) and unknown (tid 10), each named and ordered by thread_name /
// thread_sort_index metadata events. Only the four metadata events Perfetto imports are used.
//
// Slices ("X" complete events). A step is the run of packets of one (token, phase) up to its
// TokenBoundary; it becomes a slice "prefill step" / "decode step" whose duration is the
// step latency (or the layers' total when that is larger). Its LayerStats packets become slices
// nested inside it by their depth. Producers publish a layer when it completes, children before
// their parent, so a packet's children are the deeper packets completed since the previous
// packet at its depth or above. Start offsets are not on the wire, so they are reconstructed:
// children are laid out back to back from their parent's start in completion order, dur is the
// inclusive time, and the parent's exclusive time is the gap after its last child (Perfetto's
// self time). A child that would end after its parent is cut at the parent's end
// (args.clipped). Deeper packets whose parent never arrived are laid out at the top level
// (orphans). A step starts at its TokenBoundary's monotonic time minus the latency, and never
// before the previous step ended. Timestamps count from the start of the first step.
//
// ts / dur are microseconds with exactly three decimals: whole nanoseconds, which Perfetto
// reads back exactly (llround(us * 1000)), so nested slices never overlap partially. Values are
// capped at kPerfettoMaxNs.
//
// Anomalies. A packet's anomaly bits are the producer's plus, unless disabled, the adaptive
// detector's verdict computed by a SessionState exactly as `tensortrace replay` computes it. An
// anomalous LayerStats slice carries args.anomalies, args.detected and the finding
// (args.check / value / expected / score); every anomalous packet also adds an instant event
// "anomaly: <checks>" (process scope) at the start of its layer's slice in the step.
//
// Counters. "step latency (ms)" with one series per phase, set at each step start.
//
// Args are flat: strings, numbers and booleans only (non-finite floats are written as the
// strings "nan", "inf", "-inf"); unsigned 64-bit values that may exceed 2^53 (seed, wall-clock
// start) are strings.
#pragma once

#include "tensortrace/exporters.hpp"
#include "tensortrace/protocol.hpp"
#include "tensortrace/session_state.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace tt {

inline constexpr int kPerfettoFormatVersion = 1;
inline constexpr uint32_t kPerfettoPid = 1;
// Largest timestamp or duration written (about 11.6 days): llround(us * 1000) is exact below it.
inline constexpr uint64_t kPerfettoMaxNs = 1000000000000000ull;

struct PerfettoOptions {
    std::string source;   // shown as metadata "source" (e.g. the recording's file name)
    bool detect = true;   // judge the packets again with the adaptive detector
    SessionLimits limits; // the detector's thresholds and drift window (see view_limits())
};

struct PerfettoStats {
    uint64_t packets = 0;          // add() calls
    uint64_t steps = 0;            // step slices
    uint64_t layer_calls = 0;      // LayerStats slices
    uint64_t sketches = 0;         // ActivationSketch packets (not drawn)
    uint64_t attn_heads = 0;       // AttnHead packets (not drawn)
    uint64_t token_boundaries = 0; // TokenBoundary packets
    uint64_t session_meta = 0;     // SessionMeta packets
    uint64_t anomalies = 0;        // anomalous packets (one instant event each)
    uint64_t clipped = 0;          // slices cut at their parent's end
    uint64_t orphans = 0;          // LayerStats packets whose parent never arrived
    uint64_t steps_shifted = 0;    // steps moved so they start after the previous one ended
    uint64_t capped = 0;           // values capped at kPerfettoMaxNs
};

// Streams the trace to `sink`, which receives the document in order; a sink that returns
// false stops the writer (ok() turns false). Feed the packets in file order, then finish().
class PerfettoWriter {
public:
    using Sink = std::function<bool(std::string_view)>;
    PerfettoWriter(Sink sink, RunManifest manifest, PerfettoOptions o);
    ~PerfettoWriter();
    PerfettoWriter(const PerfettoWriter&) = delete;
    PerfettoWriter& operator=(const PerfettoWriter&) = delete;

    void add(const PacketPayload& p);
    bool finish(); // the last step, the closing bracket and the metadata; false if the sink failed
    bool ok() const noexcept;
    const PerfettoStats& stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// The whole document for a list of packets (tests and small files).
std::string perfetto_trace(const std::vector<PacketPayload>& packets, const RunManifest& m,
                           const PerfettoOptions& o, PerfettoStats* stats = nullptr);

// "1234.567": microseconds with three decimals from nanoseconds.
std::string perfetto_us(uint64_t ns);

} // namespace tt
