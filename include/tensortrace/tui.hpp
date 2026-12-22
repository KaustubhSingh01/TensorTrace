// TensorTrace terminal UI: six panels over one SessionState.
//
//   src/tui/panels.cpp   pure renderers: (SessionState, ViewState, SourceStatus, size) -> Element.
//                        They read the state, clamp cursors and scroll offsets to what exists,
//                        and never touch the terminal, so they can be tested offscreen.
//   src/tui/tui_app.cpp  handle_event() (keys -> view changes), run_live() (the live loop over
//                        ShmReader) and run_replay() (a .ttrc file played back with pause, token
//                        steps and speed), the exports, the ~25 Hz wake-up and the signal-safe
//                        shutdown.
//
// Strings that come from a producer (layer names, model ids, tags) are untrusted: they are
// passed through display_safe() before they reach the terminal.
#pragma once

#include "tensortrace/session_state.hpp"

#include <ftxui/component/event.hpp>
#include <ftxui/dom/elements.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tt::tui {

enum class Panel : uint8_t { Topology = 0, Stream, Attention, Metrics, Anomalies, Flame };
inline constexpr int kPanelCount = 6;
std::string_view panel_title(Panel p) noexcept; // "TOPOLOGY", "STREAM", ...

// Where the packets come from and how healthy that source is (status bar).
struct SourceStatus {
    std::string mode = "live";     // "live" (shared memory) or "replay" (a .ttrc file)
    std::string state = "waiting"; // live: "waiting", "attached", "stale"; replay: "playing",
                                   // "paused", "stepping", "ended", "error"
    std::string session;           // ring name ("" while discovering) or the replayed file
    std::string detail;            // human-readable reader status (replay: the error)
    int32_t producer_pid = 0;
    uint64_t epoch = 0;
    uint64_t generation = 0;       // attaches so far
    uint32_t capacity = 0;
    uint64_t packets_read = 0, dropped = 0, corrupt = 0, sanitized = 0;
    double rate_hz = 0;            // packets in the last second
    bool jsonl = false, csv = false; // exports running
    std::string export_note;       // last export path or error
    bool export_error = false;
    uint64_t now_ns = 0;           // CLOCK_MONOTONIC of this frame
    double speed = 1.0;            // replay speed (0 = as fast as possible)
    uint64_t total = 0;            // replay: records the file holds
};

// UI-only state. The renderers clamp every cursor / offset to what exists.
struct ViewState {
    Panel focus = Panel::Topology;
    bool zoom = false; // the focused panel fills the screen
    bool help = false; // key reference overlay
    bool replay = false; // a .ttrc replay: the replay keys are bound

    int topo_cursor = 0; // index into SessionState::visible_nodes()
    int topo_scroll = 0;

    std::optional<uint64_t> stream_anchor; // packet id of the top row; nullopt = follow live
    int stream_cursor = 0;                 // row under the cursor (0 = top row)

    std::string selected_layer;              // "" = follow the newest LayerStats layer
    std::optional<uint64_t> selected_packet; // highlighted in the stream

    std::string attn_layer;             // "" = follow the newest attention tile
    std::optional<uint64_t> attn_token; // nullopt = newest token of that layer
    uint16_t attn_head = 0;

    int anomaly_cursor = 0; // 0 = newest
    int anomaly_scroll = 0;

    FlameScope flame_scope = FlameScope::Window;
    int flame_cursor = 0;
    int flame_scroll = 0;

    std::string flash; // short feedback shown in the key-hint line
    uint64_t flash_ns = 0;

    int page_rows = 10; // rows of the focused list at the last render (paging keys)
    int help_scroll = 0; // first scrollable help row shown (clamped by render_help)
    int help_rows = 10;  // scrollable help rows shown at the last render (paging keys)
};

enum class Action : uint8_t {
    None,
    Quit,
    ToggleJsonl,
    ToggleCsv,
    PlayPause, // replay only (ViewState::replay)
    StepToken,
    Slower,
    Faster,
    Restart,
};

// Every key the UI reacts to; the help overlay and the key-hint line are built from it.
struct KeyBinding {
    std::string_view keys;
    std::string_view action;
    std::string_view where; // "global", "replay" or the panels it applies to
};
const std::vector<KeyBinding>& key_bindings();        // live and replay
const std::vector<KeyBinding>& replay_key_bindings(); // bound only during a replay
// The keys of a mode: during a replay its own keys first, then key_bindings().
std::vector<KeyBinding> key_bindings(bool replay);

// Layout: all six panels from kFullWidth x kFullHeight up; below that one panel at a time with
// a tab strip; below kMinWidth x kMinHeight only a "terminal too small" notice.
inline constexpr int kMinWidth = 60;
inline constexpr int kMinHeight = 16;
inline constexpr int kFullWidth = 110;
inline constexpr int kFullHeight = 32;
enum class LayoutMode : uint8_t { Full, Compact, TooSmall };
LayoutMode layout_mode(int width, int height) noexcept;

// SessionLimits for interactive views: the newest prefill heatmap of each layer stays available
// during long decodes (SessionLimits::prefill_keep_tiles).
SessionLimits view_limits() noexcept;

// The whole screen for a width x height terminal.
ftxui::Element render_dashboard(SessionState& s, ViewState& v, const SourceStatus& st, int width, int height);
// One panel, framed, exactly width x height cells.
ftxui::Element render_panel(Panel p, SessionState& s, ViewState& v, const SourceStatus& st, int width, int height,
                            bool focused);
// The key reference (? overlay) for a width x height terminal: the bindings of the mode
// (key_bindings(v.replay)) under a heading for each place they apply, every description
// word-wrapped, never cut. When the rows do not fit, j / k, Down / Up, PgUp / PgDn and
// Home / End scroll them (ViewState::help_scroll) and the last row counts the hidden rows.
// A 92-column dialog from 96 columns on, else as wide as the terminal; at most height - 2
// rows; its border never merges with the borders around it.
ftxui::Element render_help(ViewState& v, int width, int height);

// The attention tile the attention panel shows for this view (nullptr when there is none).
struct AttnSelection {
    std::string layer;
    uint64_t token = 0;
    std::vector<uint16_t> heads; // heads cached for (layer, token)
    uint16_t head = 0;
    const AttnTile* tile = nullptr;
};
AttnSelection resolve_attention(const SessionState& s, const ViewState& v);
// The layer the metrics panel describes ("" when no LayerStats arrived yet).
std::string resolve_metrics_layer(const SessionState& s, const ViewState& v);

// Applies one input event. Returns true when the event was consumed; *action receives what
// the caller must do (quit, toggle an export).
bool handle_event(const ftxui::Event& e, SessionState& s, ViewState& v, Action* action);

// Terminal-safe text: C0/C1 controls, DEL and bidi overrides become '?', invalid UTF-8 U+FFFD.
std::string display_safe(std::string_view s);
int display_width(std::string_view s);
std::string fit_width(std::string_view s, int cols); // cut at the end with "…"
std::string fit_tail(std::string_view s, int cols);  // keep the end: "…ers.11.mlp"

// ---- live TUI -----------------------------------------------------------------------------
struct TuiOptions {
    std::string session;     // ring name; "" = $TENSORTRACE_SHM_NAME, else the newest live ring
    bool from_tail = false;  // start at the write head instead of the oldest packet
    double refresh_hz = 25.0; // redraw rate while packets arrive, 1..60
    std::string export_dir;  // "" = private_export_dir()
    AnomalyConfig anomaly;   // adaptive detector thresholds (--anomaly-* flags)
    size_t drift_window = SessionLimits{}.window_tokens; // tokens per drift window (--drift-window)
};
// view_limits() with the given detector thresholds and drift window.
SessionLimits view_limits(const AnomalyConfig& anomaly, size_t drift_window) noexcept;
// view_limits() with the options' detector thresholds and drift window.
SessionLimits live_limits(const TuiOptions& o) noexcept;
// Runs the interactive TUI until q, SIGINT, SIGTERM or SIGHUP. Returns the process exit code:
// 0 after q, 128 + signal number after a signal, 1 when the terminal could not be used.
int run_live(const TuiOptions& o);

// ---- replay of a .ttrc recording --------------------------------------------------------------
struct ReplayOptions {
    std::string path;        // the .ttrc file
    double speed = 1.0;      // 1 = recorded pace, 0 = as fast as possible, else 1/64..64
    bool paused = false;     // start paused (P plays, -> steps one token)
    double refresh_hz = 25.0;
    std::string export_dir;  // "" = private_export_dir()
    AnomalyConfig anomaly;   // the detector judges the recording with these thresholds
    size_t drift_window = SessionLimits{}.window_tokens;
};
// Idle gaps in a recording longer than this are shortened to it during playback.
inline constexpr uint64_t kReplayMaxGapNs = 1'000'000'000ull;
// The next / previous playback speed for > and <: powers of two from x1/64 to x64, then 0
// ("as fast as possible"); from 0, < goes back to x64. Speeds between steps go to the next step.
double replay_speed_step(double speed, int dir) noexcept;
std::string replay_speed_label(double speed); // "×1", "×1/8", "×4", "×max" (speed 0)
// Plays a .ttrc file into the six panels until q / SIGINT / SIGTERM / SIGHUP. Exit codes as
// run_live(); 1 also when the file cannot be opened or is not a valid .ttrc file.
int run_replay(const ReplayOptions& o);

} // namespace tt::tui
