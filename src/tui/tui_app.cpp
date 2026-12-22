// Input handling and the live TUI loop (see include/tensortrace/tui.hpp).
//
// Threads in run_live():
//   main    FTXUI loop: renders (under the state mutex) and handles keys.
//   poller  ShmReader::poll -> SessionState::ingest (+ exports) under the state mutex.
//   waker   posts Event::Custom at most refresh_hz times per second while data changes (and
//           twice a second otherwise), so every panel redraws at ~25 Hz without busy-looping.
//
// Shutdown (q, SIGINT, SIGTERM, SIGHUP): the signal handler only stores the signal number in a
// lock-free std::atomic<sig_atomic_t>; it never calls FTXUI or anything else. The main loop sees
// the flag (FTXUI wakes it at least every ~15 ms), joins the waker so no thread posts to the
// screen any more, then asks FTXUI to exit; FTXUI restores the terminal before run_live()
// stops the poller, flushes and closes the exports and returns.
#include "tensortrace/exporters.hpp"
#include "tensortrace/reader.hpp"
#include "tensortrace/tui.hpp"

#include <ftxui/component/component.hpp>
#include <ftxui/component/event.hpp>
#include <ftxui/component/loop.hpp>
#include <ftxui/component/screen_interactive.hpp>
#include <ftxui/screen/terminal.hpp>

#include <pthread.h>
#include <signal.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<std::sig_atomic_t> g_signal{0};
static_assert(std::atomic<std::sig_atomic_t>::is_always_lock_free,
              "the signal flag must be lock-free to be async-signal-safe");

} // namespace

extern "C" {
// Async-signal-safe: one lock-free atomic store, nothing else.
static void tt_tui_on_signal(int sig) { g_signal.store(sig, std::memory_order_relaxed); }
}

namespace tt::tui {
using namespace ftxui;

const std::vector<KeyBinding>& key_bindings() {
    static const std::vector<KeyBinding> kBindings = {
        {"q", "quit (Ctrl+C, SIGTERM and SIGHUP also exit cleanly)", "global"},
        {"?", "show / hide this help", "global"},
        {"Tab / Shift+Tab", "next / previous panel", "global"},
        {"1 .. 6", "jump to a panel", "global"},
        {"f", "zoom the focused panel to the whole screen", "global"},
        {"Esc", "close help, cancel A/B picking, leave zoom, clear selection", "global"},
        {"c", "compare two packets: pick A then B with Enter", "global"},
        {"e", "start / stop the JSONL export (private file)", "global"},
        {"v", "start / stop the CSV export (private file)", "global"},
        {"n / p", "next / previous attention head (several traced)", "global"},
        {"[ / ]", "older / newer attention token; ] at the newest follows live", "global"},
        {"s", "flame scope: window, last token, session", "global"},
        {"j / k  Down / Up", "move the cursor", "lists"},
        {"PgDn / PgUp", "move one page", "lists"},
        {"Home / End", "first / last row; STREAM: Home follows live", "lists"},
        {"Enter", "select the layer or packet (A / B while comparing)", "lists"},
        {"Space", "fold / unfold the node under the cursor", "topology"},
        {"+ / -", "unfold / fold every node", "topology"},
    };
    return kBindings;
}

namespace {

void flash(ViewState& v, std::string msg) {
    v.flash = std::move(msg);
    v.flash_ns = monotonic_ns();
}

bool is_char(const Event& e, char c) { return e == Event::Character(c); }

// Select a layer for METRICS (and ATTENTION when it has tiles).
void select_layer(SessionState& s, ViewState& v, const std::string& name, std::optional<uint64_t> token) {
    v.selected_layer = name;
    const std::vector<uint64_t> tokens = s.attention_tokens(name);
    if (!tokens.empty()) {
        v.attn_layer = name;
        if (token && std::binary_search(tokens.begin(), tokens.end(), *token)) v.attn_token = token;
        else v.attn_token.reset();
    } else {
        v.attn_layer.clear(); // ATTENTION follows the selected layer's block
        v.attn_token.reset();
    }
}

// The newest LayerStats packet of a layer (what A / B picks for a layer).
std::optional<uint64_t> layer_packet(const SessionState& s, const std::string& name) {
    const LayerSummary* l = s.find_layer(name);
    if (l == nullptr) return std::nullopt;
    const MetricSample* m = s.last_sample(*l);
    if (m == nullptr || m->last_packet_id == 0) return std::nullopt;
    return m->last_packet_id;
}

void pick(SessionState& s, ViewState& v, std::optional<uint64_t> id, const std::string& what) {
    if (!id) {
        flash(v, "nothing to compare here: " + what);
        return;
    }
    CompareState& c = s.compare();
    const bool had_a = c.a().has_value();
    c.pick(*id);
    if (c.active()) {
        flash(v, "comparing A #" + std::to_string(*c.a()) + " with B #" + std::to_string(*c.b()));
        v.focus = Panel::Metrics;
    } else if (!had_a && c.a()) {
        flash(v, "A = #" + std::to_string(*id) + " " + display_safe(what) + " \u00b7 now pick B");
    } else {
        flash(v, "B must be a different packet");
    }
}

// Index of the top stream row (newest-first view).
long stream_top(const SessionState& s, const ViewState& v) {
    const auto& st = s.stream();
    if (st.empty()) return -1;
    if (!v.stream_anchor) return long(st.size()) - 1;
    for (size_t i = st.size(); i-- > 0;) {
        if (st[i].packet_id == *v.stream_anchor) return long(i);
    }
    return long(st.size()) - 1;
}

void stream_move(SessionState& s, ViewState& v, int delta) {
    const auto& st = s.stream();
    if (st.empty()) return;
    long top = stream_top(s, v);
    const int rows = std::max(1, v.page_rows);
    long cur = top - v.stream_cursor; // index of the packet under the cursor
    cur = std::clamp<long>(cur - delta, 0, long(st.size()) - 1); // down = older = lower index
    if (cur > top) top = cur;                                     // scrolled up past the top row
    if (cur < top - (rows - 1)) top = cur + (rows - 1);           // scrolled below the last row
    top = std::min<long>(top, long(st.size()) - 1);
    if (top == long(st.size()) - 1) v.stream_anchor.reset(); // the newest packet is on top: follow live
    else v.stream_anchor = st[size_t(top)].packet_id;
    v.stream_cursor = int(top - cur);
}

bool list_keys(const Event& e, int& cursor, int count, int page) {
    page = std::max(1, page);
    if (is_char(e, 'j') || e == Event::ArrowDown) cursor += 1;
    else if (is_char(e, 'k') || e == Event::ArrowUp) cursor -= 1;
    else if (e == Event::PageDown) cursor += page;
    else if (e == Event::PageUp) cursor -= page;
    else if (e == Event::Home) cursor = 0;
    else if (e == Event::End) cursor = count - 1;
    else return false;
    cursor = std::clamp(cursor, 0, std::max(0, count - 1));
    return true;
}

bool topology_keys(const Event& e, SessionState& s, ViewState& v) {
    const std::vector<int32_t>& vis = s.visible_nodes();
    if (list_keys(e, v.topo_cursor, int(vis.size()), v.page_rows)) return true;
    if (is_char(e, '+')) {
        s.set_all_expanded(true);
        return true;
    }
    if (is_char(e, '-')) {
        s.set_all_expanded(false);
        v.topo_cursor = std::min<int>(v.topo_cursor, int(s.visible_nodes().size()) - 1);
        v.topo_cursor = std::max(v.topo_cursor, 0);
        return true;
    }
    const bool space = is_char(e, ' ');
    if (!space && e != Event::Return) return false;
    if (vis.empty()) return true;
    const int idx = std::clamp(v.topo_cursor, 0, int(vis.size()) - 1);
    const int32_t node_id = vis[size_t(idx)];
    const TopologyNode& node = s.topology()[size_t(node_id)];
    const bool is_layer = node.layer >= 0 && size_t(node.layer) < s.layers().size() &&
                          s.layers()[size_t(node.layer)].packets > 0;
    if (space || !is_layer) {
        if (node.children.empty()) {
            flash(v, "no children to fold");
        } else {
            s.set_expanded(node_id, !node.expanded);
        }
        return true;
    }
    const std::string name = s.layers()[size_t(node.layer)].name;
    if (s.compare().picking()) pick(s, v, layer_packet(s, name), name);
    else select_layer(s, v, name, std::nullopt);
    return true;
}

bool stream_keys(const Event& e, SessionState& s, ViewState& v) {
    const int rows = std::max(1, v.page_rows);
    if (is_char(e, 'j') || e == Event::ArrowDown) stream_move(s, v, 1);
    else if (is_char(e, 'k') || e == Event::ArrowUp) stream_move(s, v, -1);
    else if (e == Event::PageDown) stream_move(s, v, rows);
    else if (e == Event::PageUp) stream_move(s, v, -rows);
    else if (e == Event::Home) {
        v.stream_anchor.reset();
        v.stream_cursor = 0;
    } else if (e == Event::End) {
        stream_move(s, v, int(std::min<size_t>(s.stream().size(), size_t(INT32_MAX / 2))));
    } else if (e == Event::Return) {
        const auto& st = s.stream();
        const long top = stream_top(s, v);
        const long cur = top - v.stream_cursor;
        if (top < 0 || cur < 0 || cur >= long(st.size())) return true;
        const PacketPayload& p = st[size_t(cur)];
        const std::string layer(layer_name_of(p));
        if (s.compare().picking()) {
            if (p.packet_type == TTRC_PKT_LAYER_STATS) pick(s, v, p.packet_id, layer);
            else flash(v, "compare needs LayerStats packets (STAT rows)");
            return true;
        }
        v.selected_packet = p.packet_id;
        const bool layer_packet_type = p.packet_type == TTRC_PKT_LAYER_STATS || p.packet_type == TTRC_PKT_ATTN_HEAD ||
                                       p.packet_type == TTRC_PKT_ACTIVATION_SKETCH;
        if (layer_packet_type && s.find_layer(layer)) select_layer(s, v, layer, p.token_index);
        if (p.packet_type == TTRC_PKT_ATTN_HEAD) v.attn_head = p.attn_head_idx;
    } else {
        return false;
    }
    return true;
}

bool anomaly_keys(const Event& e, SessionState& s, ViewState& v) {
    const auto& an = s.anomalies();
    if (list_keys(e, v.anomaly_cursor, int(an.size()), v.page_rows)) return true;
    if (e != Event::Return) return false;
    if (an.empty()) return true;
    const int i = std::clamp(v.anomaly_cursor, 0, int(an.size()) - 1);
    const AnomalyEvent& a = an[an.size() - 1 - size_t(i)];
    if (s.compare().picking()) {
        const PacketPayload* p = s.find_packet(a.packet_id);
        if (p && p->packet_type == TTRC_PKT_LAYER_STATS) pick(s, v, a.packet_id, a.layer);
        else flash(v, "compare needs a LayerStats packet still in the stream window");
        return true;
    }
    if (s.find_layer(a.layer)) select_layer(s, v, a.layer, a.token_index);
    v.selected_packet = a.packet_id;
    if (const PacketPayload* p = s.find_packet(a.packet_id); p && p->packet_type == TTRC_PKT_ATTN_HEAD) {
        v.attn_head = p->attn_head_idx;
    }
    flash(v, "jumped to " + display_safe(a.layer) + " at token " + std::to_string(a.token_index));
    return true;
}

bool flame_keys(const Event& e, SessionState& s, ViewState& v) {
    const std::vector<FlameEntry> fl = s.flame(v.flame_scope);
    if (list_keys(e, v.flame_cursor, int(fl.size()), v.page_rows)) return true;
    if (e != Event::Return) return false;
    if (fl.empty()) return true;
    const FlameEntry& f = fl[size_t(std::clamp(v.flame_cursor, 0, int(fl.size()) - 1))];
    if (f.layer < 0 || size_t(f.layer) >= s.layers().size()) return true;
    const std::string name = s.layers()[size_t(f.layer)].name;
    if (s.compare().picking()) pick(s, v, layer_packet(s, name), name);
    else select_layer(s, v, name, std::nullopt);
    return true;
}

void cycle_head(const SessionState& s, ViewState& v, int dir) {
    const AttnSelection a = resolve_attention(s, v);
    if (a.tile == nullptr) {
        flash(v, "no attention tiles yet");
        return;
    }
    if (a.heads.size() < 2) {
        flash(v, "only one attention head is traced for this tile");
        return;
    }
    auto it = std::find(a.heads.begin(), a.heads.end(), a.head);
    long i = it == a.heads.end() ? 0 : long(it - a.heads.begin());
    i = (i + dir + long(a.heads.size())) % long(a.heads.size());
    v.attn_head = a.heads[size_t(i)];
    flash(v, "attention head " + std::to_string(v.attn_head));
}

void step_token(const SessionState& s, ViewState& v, int dir) {
    const AttnSelection a = resolve_attention(s, v);
    if (a.tile == nullptr) {
        flash(v, "no attention tiles yet");
        return;
    }
    const std::vector<uint64_t> tokens = s.attention_tokens(a.layer);
    auto it = std::lower_bound(tokens.begin(), tokens.end(), a.token);
    long i = long(it - tokens.begin());
    i += dir;
    if (i < 0) {
        flash(v, "oldest cached token for this layer");
        i = 0;
    }
    v.attn_layer = a.layer; // keep the view on this layer while stepping
    if (i >= long(tokens.size()) - 1) {
        v.attn_token.reset();
        flash(v, "attention follows the newest token");
        return;
    }
    v.attn_token = tokens[size_t(i)];
}

} // namespace

bool handle_event(const Event& e, SessionState& s, ViewState& v, Action* action) {
    Action dummy = Action::None;
    if (action == nullptr) action = &dummy;
    *action = Action::None;
    if (e == Event::Custom || e.is_mouse() || e.is_cursor_reporting()) return false;

    if (v.help) { // the overlay keeps the keyboard until it is closed
        if (is_char(e, '?') || e == Event::Escape) v.help = false;
        else if (is_char(e, 'q') || is_char(e, 'Q')) *action = Action::Quit;
        return true;
    }
    if (is_char(e, 'q') || is_char(e, 'Q')) {
        *action = Action::Quit;
        return true;
    }
    if (is_char(e, '?')) {
        v.help = true;
        return true;
    }
    if (e == Event::Tab || e == Event::TabReverse) {
        const int step = e == Event::Tab ? 1 : kPanelCount - 1;
        v.focus = Panel((int(v.focus) + step) % kPanelCount);
        return true;
    }
    for (int i = 0; i < kPanelCount; ++i) {
        if (is_char(e, char('1' + i))) {
            v.focus = Panel(i);
            return true;
        }
    }
    if (is_char(e, 'f')) {
        v.zoom = !v.zoom;
        return true;
    }
    if (is_char(e, 'c')) {
        s.compare().toggle();
        if (s.compare().picking()) flash(v, "compare: pick A with Enter (Esc cancels)");
        else flash(v, "compare closed");
        return true;
    }
    if (e == Event::Escape) {
        if (s.compare().picking() || s.compare().active()) {
            s.compare().cancel();
            flash(v, "compare closed");
        } else if (v.zoom) {
            v.zoom = false;
        } else {
            v.selected_layer.clear();
            v.selected_packet.reset();
            v.attn_layer.clear();
            v.attn_token.reset();
            flash(v, "selection cleared: panels follow the live data");
        }
        return true;
    }
    if (is_char(e, 'e')) {
        *action = Action::ToggleJsonl;
        return true;
    }
    if (is_char(e, 'v')) {
        *action = Action::ToggleCsv;
        return true;
    }
    if (is_char(e, 'n') || is_char(e, 'p')) {
        cycle_head(s, v, is_char(e, 'n') ? 1 : -1);
        return true;
    }
    if (is_char(e, '[') || is_char(e, ']')) {
        step_token(s, v, is_char(e, ']') ? 1 : -1);
        return true;
    }
    if (is_char(e, 's')) {
        v.flame_scope = v.flame_scope == FlameScope::Window      ? FlameScope::LastToken
                        : v.flame_scope == FlameScope::LastToken ? FlameScope::Session
                                                                 : FlameScope::Window;
        v.flame_cursor = 0;
        v.flame_scroll = 0;
        return true;
    }
    switch (v.focus) {
    case Panel::Topology: return topology_keys(e, s, v);
    case Panel::Stream: return stream_keys(e, s, v);
    case Panel::Anomalies: return anomaly_keys(e, s, v);
    case Panel::Flame: return flame_keys(e, s, v);
    case Panel::Attention:
    case Panel::Metrics: break;
    }
    return false;
}

// ---- live TUI -----------------------------------------------------------------------------
namespace {

uint64_t realtime_ns() {
    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    return uint64_t(ts.tv_sec) * 1'000'000'000ull + uint64_t(ts.tv_nsec);
}

struct Export {
    FileWriter writer;
    std::string path;
    uint64_t packets = 0;
};

struct Live {
    explicit Live(const SessionLimits& limits) : state(limits) {}
    std::mutex mu; // guards everything below
    SessionState state;
    ViewState view;
    SourceStatus status;
    Export jsonl, csv;
    std::string export_dir; // created on the first export
    std::vector<std::string> finished; // "JSONL: path (n packets)" lines for the exit summary

    std::atomic<bool> stop_poller{false};
    std::atomic<bool> stop_waker{false};
    std::atomic<bool> dirty{true};
};

void close_export(Live& L, Export& x, const char* kind) {
    if (!x.writer.is_open()) return;
    const bool ok = x.writer.close();
    std::string line = std::string(kind) + ": " + x.path + " (" + std::to_string(x.packets) + " packets)";
    if (!ok) line += " FAILED: " + x.writer.error();
    L.finished.push_back(line);
    L.status.export_note = std::string(kind) + (ok ? " saved " : " failed ") + x.path;
    L.status.export_error = !ok;
}

void toggle_export(Live& L, bool jsonl, const std::string& dir_option) {
    Export& x = jsonl ? L.jsonl : L.csv;
    const char* kind = jsonl ? "JSONL" : "CSV";
    if (x.writer.is_open()) {
        close_export(L, x, kind);
    } else {
        std::string err;
        if (L.export_dir.empty()) L.export_dir = dir_option.empty() ? private_export_dir(&err) : dir_option;
        std::string path;
        const int fd = L.export_dir.empty()
                           ? -1
                           : create_unique_export_file(L.export_dir, "tensortrace", jsonl ? ".jsonl" : ".csv", &path, &err);
        if (fd < 0) {
            if (dir_option.empty()) L.export_dir.clear();
            L.status.export_note = std::string(kind) + " export failed: " + err;
            L.status.export_error = true;
        } else {
            x.writer = FileWriter(fd);
            x.path = path;
            x.packets = 0;
            if (jsonl) {
                RunManifest m = L.state.manifest();
                if (m.session.empty()) m.session = L.status.session;
                x.writer.write_line(jsonl_header_line(m, realtime_ns()));
            } else {
                x.writer.write(csv_header_line());
            }
            L.status.export_note = std::string(kind) + " \u2192 " + path;
            L.status.export_error = false;
        }
    }
    L.status.jsonl = L.jsonl.writer.is_open();
    L.status.csv = L.csv.writer.is_open();
}

void poll_loop(Live& L, ShmReader& reader) {
    std::vector<PacketPayload> batch;
    batch.reserve(4096);
    std::string last_state, last_detail;
    while (!L.stop_poller.load(std::memory_order_relaxed)) {
        batch.clear();
        const size_t n = reader.poll(batch, 4096);
        const uint64_t now = monotonic_ns();
        bool changed = n > 0;
        {
            std::lock_guard<std::mutex> lk(L.mu);
            for (const PacketPayload& p : batch) {
                L.state.ingest(p, now);
                if (L.jsonl.writer.is_open()) {
                    L.jsonl.writer.write_line(packet_to_json(p));
                    ++L.jsonl.packets;
                }
                if (L.csv.writer.is_open()) {
                    L.csv.writer.write(packet_to_csv(p));
                    ++L.csv.packets;
                }
            }
            if (L.jsonl.writer.is_open() && !L.jsonl.writer.ok()) close_export(L, L.jsonl, "JSONL");
            if (L.csv.writer.is_open() && !L.csv.writer.ok()) close_export(L, L.csv, "CSV");
            L.status.jsonl = L.jsonl.writer.is_open();
            L.status.csv = L.csv.writer.is_open();
            SourceStatus& st = L.status;
            st.state = reader_state_str(reader.state());
            st.session = reader.session_name();
            st.detail = reader.status();
            st.producer_pid = reader.producer_pid();
            st.epoch = reader.epoch();
            st.generation = reader.generation();
            st.capacity = reader.capacity();
            const ReaderStats& rs = reader.stats();
            st.packets_read = rs.packets_read;
            st.dropped = rs.dropped_packets;
            st.corrupt = rs.corrupt_packets;
            st.sanitized = rs.sanitized_packets;
            if (st.state != last_state || st.detail != last_detail) changed = true;
            last_state = st.state;
            last_detail = st.detail;
        }
        if (changed) L.dirty.store(true, std::memory_order_relaxed);
        if (n == 0) std::this_thread::sleep_for(std::chrono::milliseconds(3));
    }
}

void wake_loop(Live& L, ScreenInteractive& screen, double hz) {
    using clock = std::chrono::steady_clock;
    const auto period = std::chrono::nanoseconds(int64_t(1e9 / hz));
    const auto idle = std::chrono::milliseconds(500); // clocks and rates still move when idle
    auto next = clock::now();
    auto last_post = next;
    while (!L.stop_waker.load(std::memory_order_relaxed)) {
        next += period;
        const auto now = clock::now();
        if (next < now) next = now; // fell behind: do not burst
        std::this_thread::sleep_until(next);
        const bool dirty = L.dirty.exchange(false, std::memory_order_relaxed);
        if (dirty || clock::now() - last_post >= idle) {
            screen.PostEvent(Event::Custom);
            last_post = clock::now();
        }
    }
}

const int kStopSignals[] = {SIGINT, SIGTERM, SIGHUP};

void install_handlers() {
    struct sigaction sa {};
    sa.sa_handler = tt_tui_on_signal;
    sigemptyset(&sa.sa_mask);
    for (const int sig : kStopSignals) sigaction(sig, &sa, nullptr);
    // FTXUI suspends on SIGTSTP by uninstalling and re-installing itself from a posted task,
    // which replaces the screen's task sender while the waker may be posting to it. Ctrl+Z is
    // ignored instead (q quits).
    signal(SIGTSTP, SIG_IGN);
}

bool handlers_installed() {
    for (const int sig : kStopSignals) {
        struct sigaction cur {};
        if (sigaction(sig, nullptr, &cur) != 0 || cur.sa_handler != tt_tui_on_signal) return false;
    }
    return true;
}

sigset_t stop_signal_set() {
    sigset_t set;
    sigemptyset(&set);
    for (const int sig : kStopSignals) sigaddset(&set, sig);
    sigaddset(&set, SIGTSTP);
    sigaddset(&set, SIGWINCH);
    return set;
}

// Starts a thread with the stop signals blocked, so they are delivered to the main thread.
template <typename F> std::thread spawn_blocked(F&& f) {
    const sigset_t set = stop_signal_set();
    sigset_t old;
    pthread_sigmask(SIG_BLOCK, &set, &old);
    std::thread t(std::forward<F>(f));
    pthread_sigmask(SIG_SETMASK, &old, nullptr);
    return t;
}

} // namespace

int run_live(const TuiOptions& o) {
    if (!isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO)) {
        std::fprintf(stderr, "tensortrace: the TUI needs a terminal (stdin and stdout must be a TTY)\n");
        return 1;
    }
    const double hz = std::clamp(o.refresh_hz, 1.0, 60.0);
    ReaderOptions ro;
    ro.name = o.session;
    ro.from_tail = o.from_tail;
    ShmReader reader(ro);
    Live L(live_limits(o));
    L.status.session = o.session;
    g_signal.store(0);

    auto screen = ScreenInteractive::Fullscreen();
    screen.TrackMouse(false); // no mouse support: keep the terminal's own text selection
    bool quit = false;

    auto renderer = Renderer([&] {
        const Dimensions d = Terminal::Size();
        std::lock_guard<std::mutex> lk(L.mu);
        L.status.now_ns = monotonic_ns();
        L.status.rate_hz = L.state.rate_hz(L.status.now_ns);
        return render_dashboard(L.state, L.view, L.status, d.dimx, d.dimy);
    });
    auto app = CatchEvent(renderer, [&](Event e) {
        Action a = Action::None;
        std::lock_guard<std::mutex> lk(L.mu);
        const bool handled = handle_event(e, L.state, L.view, &a);
        if (a == Action::ToggleJsonl) toggle_export(L, true, o.export_dir);
        if (a == Action::ToggleCsv) toggle_export(L, false, o.export_dir);
        if (a == Action::Quit) quit = true;
        return handled;
    });

    std::thread poller = spawn_blocked([&] { poll_loop(L, reader); });
    std::thread waker;
    const sigset_t stop_set = stop_signal_set();
    sigset_t old_mask;
    {
        Loop loop(&screen, app); // FTXUI takes over the terminal (and installs its handlers)
        install_handlers();      // ours replace FTXUI's for SIGINT / SIGTERM (+ SIGHUP)
        waker = spawn_blocked([&] { wake_loop(L, screen, hz); });
        bool exiting = false;
        while (!loop.HasQuitted()) {
            loop.RunOnceBlocking();
            if (!exiting && (quit || g_signal.load(std::memory_order_relaxed) != 0)) {
                exiting = true;
                L.stop_waker.store(true);
                waker.join(); // nothing may post to the screen while it shuts down
                screen.Exit();
            } else if (!exiting && !handlers_installed()) {
                install_handlers();
            }
        }
        if (waker.joinable()) {
            L.stop_waker.store(true);
            waker.join();
        }
        // FTXUI restores the default handlers while it uninstalls: keep the stop signals
        // pending (not fatal) until ours are back.
        pthread_sigmask(SIG_BLOCK, &stop_set, &old_mask);
    } // ~Loop: terminal restored
    install_handlers();
    pthread_sigmask(SIG_SETMASK, &old_mask, nullptr);

    L.stop_poller.store(true);
    poller.join();
    std::vector<std::string> lines;
    {
        std::lock_guard<std::mutex> lk(L.mu);
        close_export(L, L.jsonl, "JSONL");
        close_export(L, L.csv, "CSV");
        lines = L.finished;
        const ReaderStats& rs = reader.stats();
        std::fprintf(stderr, "tensortrace: %s: %llu packets read, %llu dropped, %llu corrupt\n",
                     reader.session_name().empty() ? "no session" : display_safe(reader.session_name()).c_str(),
                     (unsigned long long)rs.packets_read, (unsigned long long)rs.dropped_packets,
                     (unsigned long long)rs.corrupt_packets);
    }
    for (const std::string& l : lines) std::fprintf(stderr, "tensortrace: export %s\n", display_safe(l).c_str());
    reader.detach();

    for (const int sig : kStopSignals) signal(sig, SIG_DFL);
    signal(SIGTSTP, SIG_DFL);
    const int sig = g_signal.load();
    return sig != 0 ? 128 + sig : 0;
}

} // namespace tt::tui
