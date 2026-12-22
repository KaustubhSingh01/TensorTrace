// Headless TUI tests (P1.6).
//   * layout modes and the terminal-safe text helpers (display_safe against injection)
//   * all six panels rendered offscreen on an empty session, a demo session (seeded simulator
//     -> real shared-memory ring -> ShmReader -> SessionState) and hostile / edge packets, at
//     sizes from 200x60 down to 1x1, every focus, zoomed and with the help overlay
//   * heatmap semantics: causal prefill tile (upper triangle empty), 1xK decode bars with the
//     sink column 0 highlighted
//   * every key in the help table has an effect (no dead keybindings), compare A/B flow,
//     head switching only when several heads are traced (L2)
//   * seeded determinism of the demo simulator (S3-4)
//   * the real `tensortrace` binary in a pseudo-terminal: attach, redraws without any input
//     (H1 live wake), resize to 80x24, help overlay, and clean exits on q / SIGTERM / Ctrl+C /
//     SIGHUP with the terminal restored (alternate screen left)
//   * scripts/run_demo.sh end to end (when given): attach, q, producer stopped, ring removed.
//   * the unified command line (P4.1): the command table, help / version, strict argument
//     errors, `list` (live, stale after SIGKILL, JSON), `demo` in a pty (q at 80x24, SIGTERM,
//     SIGKILL of the parent, a ring name in use, values the producer rejects) and
//     `demo --headless` recorded by `record`.
//
// usage: test_tui_headless [path/to/tensortrace [path/to/run_demo.sh PRESET]]
//        (ctest passes all three when the build tree is build/<preset>)
#include "tensortrace/c_api.h"
#include "tensortrace/demo_sim.hpp"
#include "tensortrace/exporters.hpp"
#include "tensortrace/protocol.hpp"
#include "tensortrace/reader.hpp"
#include "tensortrace/session_state.hpp"
#include "tensortrace/tui.hpp"

#include <ftxui/component/event.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/dom/node.hpp>
#include <ftxui/screen/color.hpp>
#include <ftxui/screen/screen.hpp>

#include <dirent.h>
#include <fcntl.h>
#include <poll.h>
#include <pty.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <set>
#include <string>
#include <thread>
#include <vector>

extern char** environ;

static int pass = 0, fail = 0;
#define CHECK(cond, msg)                                                                     \
    do {                                                                                     \
        if (cond) {                                                                          \
            std::printf("  PASS  %s\n", std::string(msg).c_str());                           \
            pass++;                                                                          \
        } else {                                                                             \
            std::printf("  FAIL  %s  (line %d)\n", std::string(msg).c_str(), __LINE__);      \
            fail++;                                                                          \
        }                                                                                    \
    } while (0)

namespace {

namespace tui = tt::tui;
using ftxui::Color;
using ftxui::Event;

template <typename T> T make() {
    T s{};
    s.struct_size = sizeof(T);
    s.abi_version = TTRC_ABI_VERSION;
    return s;
}

std::string unique_name(const char* stem) {
    static int counter = 0;
    return "/tt_" + std::string(stem) + "_" + std::to_string(getpid()) + "_" + std::to_string(++counter);
}

// ---- rendering helpers -----------------------------------------------------------------------
ftxui::Screen draw(const ftxui::Element& e, int w, int h) {
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(w), ftxui::Dimension::Fixed(h));
    ftxui::Render(screen, e);
    return screen;
}

std::string line_of(const ftxui::Screen& s, int y) {
    std::string line;
    for (int x = 0; x < s.dimx(); ++x) line += s.PixelAt(x, y).character;
    return line;
}

std::string text_of(const ftxui::Screen& s) {
    std::string out;
    for (int y = 0; y < s.dimy(); ++y) {
        out += line_of(s, y);
        out += '\n';
    }
    return out;
}

bool has(const std::string& hay, std::string_view needle) { return hay.find(needle) != std::string::npos; }

// True when no cell holds a C0/C1 control, DEL, a bidi override or a line separator.
bool terminal_safe(const ftxui::Screen& s) {
    for (int y = 0; y < s.dimy(); ++y) {
        for (int x = 0; x < s.dimx(); ++x) {
            const std::string& c = s.PixelAt(x, y).character;
            for (size_t i = 0; i < c.size(); ++i) {
                const auto b = static_cast<unsigned char>(c[i]);
                if (b < 0x20 || b == 0x7f) return false;
                if (b == 0xC2 && i + 1 < c.size()) {
                    const auto n = static_cast<unsigned char>(c[i + 1]);
                    if (n >= 0x80 && n <= 0x9F) return false; // C1 control
                }
                if (b == 0xE2 && i + 2 < c.size()) {
                    const auto n1 = static_cast<unsigned char>(c[i + 1]);
                    const auto n2 = static_cast<unsigned char>(c[i + 2]);
                    if (n1 == 0x80 && ((n2 >= 0xAA && n2 <= 0xAE) || n2 == 0x8E || n2 == 0x8F || n2 == 0xA8 || n2 == 0xA9)) {
                        return false; // bidi embedding / override, LRM / RLM, line / paragraph separator
                    }
                    if (n1 == 0x81 && n2 >= 0xA6 && n2 <= 0xA9) return false; // bidi isolates
                }
            }
        }
    }
    return true;
}

tui::SourceStatus status_for(const std::string& state, const std::string& session) {
    tui::SourceStatus st;
    st.state = state;
    st.session = session;
    st.producer_pid = 4242;
    st.epoch = 0x1234abcdull;
    st.capacity = 4096;
    st.packets_read = 8086;
    st.rate_hz = 1650.0;
    st.now_ns = tt::monotonic_ns();
    return st;
}

struct Size {
    int w, h;
};
const Size kSizes[] = {{200, 60}, {160, 48}, {120, 40}, {110, 32}, {109, 31}, {80, 24},
                       {79, 23},  {60, 16},  {59, 16},  {20, 5},   {1, 1}};

const char* const kTitles[] = {"TOPOLOGY", "STREAM", "ATTENTION", "METRICS", "ANOMALIES", "FLAME"};

// Renders the dashboard in every layout variant; returns the number of renders that were not
// terminal-safe or broke a layout rule.
int render_matrix(tt::SessionState& s, const tui::SourceStatus& st, const std::string& state_text, const char* label) {
    int bad = 0;
    for (const Size& z : kSizes) {
        const tui::LayoutMode mode = tui::layout_mode(z.w, z.h);
        for (int variant = 0; variant < 2 * tui::kPanelCount + 1; ++variant) {
            tui::ViewState v;
            if (variant < tui::kPanelCount) {
                v.focus = tui::Panel(variant);
            } else if (variant < 2 * tui::kPanelCount) {
                v.focus = tui::Panel(variant - tui::kPanelCount);
                v.zoom = true;
            } else {
                v.help = true;
            }
            const ftxui::Screen scr = draw(tui::render_dashboard(s, v, st, z.w, z.h), z.w, z.h);
            const std::string txt = text_of(scr);
            bool ok = terminal_safe(scr);
            if (mode == tui::LayoutMode::TooSmall) {
                if (z.w >= 18 && z.h >= 3) ok = ok && has(txt, "terminal too small");
            } else {
                // The status bar (last row) always names the reader state.
                ok = ok && has(line_of(scr, z.h - 1), state_text);
                if (!v.help) {
                    const std::string title = kTitles[int(v.focus)];
                    ok = ok && has(txt, title);
                    // The key-hint line always keeps the way out.
                    ok = ok && has(line_of(scr, z.h - 2), "? help") && has(line_of(scr, z.h - 2), "q quit");
                    if (mode == tui::LayoutMode::Full && !v.zoom) {
                        for (const char* t : kTitles) ok = ok && has(txt, t);
                    }
                    if (mode == tui::LayoutMode::Compact && !v.zoom && z.w >= 80) {
                        ok = ok && has(line_of(scr, 0), "1 TOPOLOGY") && has(line_of(scr, 0), "6 FLAME");
                    }
                } else {
                    ok = ok && has(txt, "HELP");
                }
            }
            if (!ok) {
                ++bad;
                std::printf("    [%s] render %dx%d variant %d failed:\n%s\n", label, z.w, z.h, variant, txt.c_str());
            }
        }
    }
    return bad;
}

// ---- feeding a SessionState from a real ring ------------------------------------------------------
struct Feed {
    tt::ShmReader reader;
    std::vector<tt::PacketPayload> batch;
    std::vector<tt::PacketPayload> all; // every packet, in order (determinism test)

    explicit Feed(const std::string& name) : reader(options(name)) {}
    static tt::ReaderOptions options(const std::string& name) {
        tt::ReaderOptions o;
        o.name = name;
        return o;
    }
    bool attach(int timeout_ms = 5000) {
        const uint64_t deadline = tt::monotonic_ns() + uint64_t(timeout_ms) * 1'000'000ull;
        while (reader.state() != tt::ReaderState::Attached && tt::monotonic_ns() < deadline) {
            batch.clear();
            reader.poll(batch, 1);
            all.insert(all.end(), batch.begin(), batch.end());
            if (reader.state() != tt::ReaderState::Attached) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return reader.state() == tt::ReaderState::Attached;
    }
    size_t drain(tt::SessionState* s) {
        size_t total = 0;
        for (;;) {
            batch.clear();
            const size_t n = reader.poll(batch, 65536);
            for (const tt::PacketPayload& p : batch) {
                if (s) s->ingest(p, tt::monotonic_ns());
                all.push_back(p);
            }
            total += n;
            if (n == 0) return total;
        }
    }
};

struct DemoResult {
    bool ok = false;
    std::string session;
    tt::ReaderStats stats;
    std::vector<tt::PacketPayload> packets;
};

// Runs the seeded simulator into a fresh ring and feeds every packet to `s` (may be null).
// 8192 slots (36.7 MB) hold a whole 48-token request (8086 packets) even undrained, and fit
// the 64 MB /dev/shm of a container such as a `docker build` step.
DemoResult run_demo(const tt::demo::DemoOptions& o, tt::SessionState* s) {
    DemoResult r;
    r.session = unique_name("tuitest");
    auto cfg = make<ttrc_session_config>();
    cfg.capacity = 1u << 13;
    cfg.shm_name = r.session.c_str();
    if (ttrc_session_open(&cfg) != TTRC_OK) return r;
    bool ok = true;
    {
        Feed feed(r.session);
        ok = feed.attach();
        tt::demo::Simulator sim(o);
        ok = ok && sim.publish_session_meta() == TTRC_OK;
        feed.drain(s);
        while (ok && !sim.finished()) {
            ok = sim.step() == TTRC_OK;
            feed.drain(s);
        }
        feed.drain(s);
        r.stats = feed.reader.stats();
        r.packets = std::move(feed.all);
        feed.reader.detach();
    }
    ok = (ttrc_session_close() == TTRC_OK) && ok;
    shm_unlink(r.session.c_str()); // normally already unlinked by the close
    r.ok = ok;
    return r;
}

tt::demo::DemoOptions demo_options(uint32_t decode_tokens = 48) {
    tt::demo::DemoOptions o;
    o.seed = 42;
    o.requests = 1;
    o.decode_tokens = decode_tokens;
    o.speed = 0.0; // no simulated sleeping: as fast as possible
    return o;
}

// ---- tests ---------------------------------------------------------------------------------------------
void test_layout_and_text() {
    std::printf("\n-- layout modes and terminal-safe text --\n");
    CHECK(tui::layout_mode(200, 60) == tui::LayoutMode::Full, "200x60 shows all six panels");
    CHECK(tui::layout_mode(110, 32) == tui::LayoutMode::Full, "110x32 is the smallest full layout");
    CHECK(tui::layout_mode(109, 32) == tui::LayoutMode::Compact, "109x32 falls back to one panel + tabs");
    CHECK(tui::layout_mode(110, 31) == tui::LayoutMode::Compact, "110x31 falls back to one panel + tabs");
    CHECK(tui::layout_mode(80, 24) == tui::LayoutMode::Compact, "80x24 is the compact layout");
    CHECK(tui::layout_mode(60, 16) == tui::LayoutMode::Compact, "60x16 is the smallest usable size");
    CHECK(tui::layout_mode(59, 16) == tui::LayoutMode::TooSmall, "59x16 is too small");
    CHECK(tui::layout_mode(60, 15) == tui::LayoutMode::TooSmall, "60x15 is too small");
    CHECK(tui::layout_mode(1, 1) == tui::LayoutMode::TooSmall, "1x1 is too small");
    CHECK(tui::layout_mode(-5, 0) == tui::LayoutMode::TooSmall, "negative sizes are too small");

    CHECK(tui::panel_title(tui::Panel::Topology) == "TOPOLOGY" && tui::panel_title(tui::Panel::Flame) == "FLAME",
          "panel titles");
    CHECK(tui::display_safe("model.layers.3.mlp") == "model.layers.3.mlp", "plain names are unchanged");
    CHECK(tui::display_safe("a\x1b[2Jb") == "a?[2Jb", "ESC is neutralised");
    CHECK(tui::display_safe(std::string("x\0y", 3)) == "x?y", "NUL is neutralised");
    CHECK(tui::display_safe("\a\b\t\r\n\x7f") == "??????", "C0 controls and DEL are neutralised");
    CHECK(tui::display_safe("\xC2\x9B" "31m") == "?31m", "C1 CSI (U+009B) is neutralised");
    CHECK(tui::display_safe("\xE2\x80\xAE" "evil") == "?evil", "bidi override U+202E is neutralised");
    CHECK(tui::display_safe("\xE2\x81\xA6x\xE2\x81\xA9") == "?x?", "bidi isolates are neutralised");
    CHECK(tui::display_safe("\xE2\x80\xA8") == "?", "line separator U+2028 is neutralised");
    CHECK(tui::display_safe("\xFF\xFE") == "\xEF\xBF\xBD\xEF\xBF\xBD", "invalid UTF-8 becomes U+FFFD");
    CHECK(tui::display_safe("\xE2\x82") == "\xEF\xBF\xBD\xEF\xBF\xBD", "truncated UTF-8 becomes U+FFFD");
    CHECK(tui::display_safe("\xC0\xAF") == "\xEF\xBF\xBD\xEF\xBF\xBD", "overlong UTF-8 becomes U+FFFD");
    CHECK(tui::display_safe("caf\xC3\xA9 \xE5\xB1\xA4 \xF0\x9F\x94\xA5") == "caf\xC3\xA9 \xE5\xB1\xA4 \xF0\x9F\x94\xA5",
          "valid UTF-8 (accents, CJK, emoji) is kept");

    CHECK(tui::display_width("abc") == 3, "ASCII width");
    CHECK(tui::display_width("\xE5\xB1\xA4") == 2, "CJK glyphs are two cells wide");
    CHECK(tui::fit_width("abcdef", 4) == "abc\xE2\x80\xA6", "fit_width cuts at the end with an ellipsis");
    CHECK(tui::fit_width("abc", 3) == "abc" && tui::fit_width("abc", 9) == "abc", "fit_width keeps text that fits");
    CHECK(tui::fit_width("abc", 0).empty() && tui::fit_width("abc", -3).empty(), "fit_width to zero columns");
    CHECK(tui::fit_width("abc", 1) == "\xE2\x80\xA6", "fit_width to one column");
    const std::string tail = tui::fit_tail("model.layers.11.mlp", 10);
    CHECK(tui::display_width(tail) == 10 && tail.rfind("\xE2\x80\xA6", 0) == 0 &&
              tail.size() >= 7 && tail.compare(tail.size() - 7, 7, ".11.mlp") == 0,
          "fit_tail keeps the end of long layer names: " + tail);
    const std::string cjk = "\xE5\xB1\xA4\xE5\xB1\xA4\xE5\xB1\xA4\xE5\xB1\xA4"; // 4 wide glyphs, 8 cells
    CHECK(tui::display_width(tui::fit_width(cjk, 5)) <= 5 && tui::display_width(tui::fit_tail(cjk, 5)) <= 5,
          "wide glyphs are never split past the limit");
}

void test_empty_session() {
    std::printf("\n-- empty session --\n");
    tt::SessionState s;
    const tui::SourceStatus st = status_for("waiting", "");
    CHECK(render_matrix(s, st, "WAITING", "empty") == 0, "every size / focus / zoom / help renders an empty session");
    tui::ViewState v;
    const std::string txt = text_of(draw(tui::render_dashboard(s, v, st, 200, 60), 200, 60));
    CHECK(has(txt, "waiting for layers"), "TOPOLOGY says it waits for layers");
    CHECK(has(txt, "no packets yet"), "STREAM says no packets yet");
    CHECK(has(txt, "waiting for attention tiles"), "ATTENTION says it waits for tiles");
    CHECK(has(txt, "no layer statistics yet"), "METRICS says no statistics yet");
    CHECK(has(txt, "no anomalies"), "ANOMALIES says no anomalies");
    CHECK(has(txt, "no timed layers yet"), "FLAME says no timed layers yet");
    const tui::AttnSelection a = tui::resolve_attention(s, v);
    CHECK(a.tile == nullptr && a.layer.empty(), "no attention selection without tiles");
    CHECK(tui::resolve_metrics_layer(s, v).empty(), "no metrics layer without packets");
}

// Index of a node in visible_nodes() by full name, or -1.
int visible_index(tt::SessionState& s, const std::string& full) {
    const auto& vis = s.visible_nodes();
    for (size_t i = 0; i < vis.size(); ++i) {
        if (s.topology()[size_t(vis[i])].full == full) return int(i);
    }
    return -1;
}

// Finds the first row with an upper-half-block glyph and its first column.
bool find_glyph(const ftxui::Screen& scr, const std::string& glyph, int* x0, int* y0) {
    for (int y = 0; y < scr.dimy(); ++y) {
        for (int x = 0; x < scr.dimx(); ++x) {
            if (scr.PixelAt(x, y).character == glyph) {
                *x0 = x;
                *y0 = y;
                return true;
            }
        }
    }
    return false;
}

void test_demo_session(tt::SessionState& s, const DemoResult& r, const tt::demo::DemoOptions& o) {
    std::printf("\n-- demo session: simulator -> ring -> ShmReader -> SessionState --\n");
    const tt::demo::StepPackets per = tt::demo::packets_per_step(o);
    const uint64_t steps = 1 + o.decode_tokens;
    CHECK(r.ok, "the simulator ran one request through a real ring");
    CHECK(per.total() == 165, "16 layers x 4 traced heads publish 165 packets per step");
    CHECK(r.stats.dropped_packets == 0 && r.stats.corrupt_packets == 0 && r.stats.sanitized_packets == 0,
          "no drops, corrupt or sanitized packets");
    CHECK(s.packets_total() == 1 + steps * per.total(),
          "every packet arrived: " + std::to_string(s.packets_total()));
    CHECK(s.has_meta() && s.manifest().model_id == "tensortrace-demo/sim-16L" && s.manifest().dtype == "bf16",
          "SessionMeta: model id and dtype");
    CHECK(s.latest_token() == o.decode_tokens, "the newest token is the last decode step");
    CHECK(s.packets_of_type(TTRC_PKT_ATTN_HEAD) == steps * o.heads * o.layers, "AttnHead packets for every head");
    CHECK(s.packets_of_type(TTRC_PKT_ACTIVATION_SKETCH) == steps * (o.layers + 1), "ActivationSketch packets");

    // The scripted anomalies, and nothing else.
    const auto events = tt::demo::scripted_events(o);
    CHECK(events.size() == 5, "five scripted anomaly kinds");
    bool all_found = true;
    for (const auto& ev : events) {
        bool found = false;
        for (const auto& a : s.anomalies()) {
            if ((a.mask & ev.anomaly_bit) != 0 && a.layer == ev.layer && a.token_index == ev.decode_step) found = true;
        }
        if (!found) std::printf("    missing scripted event: %s at decode step %u\n", ev.layer.c_str(), ev.decode_step);
        all_found = all_found && found;
    }
    CHECK(all_found, "NaN, outlier, sink, latency and Inf events arrive at their scripted tokens and layers");
    // NaN 1, outlier 1, sink 2 (AttnHead + LayerStats), latency 1, Inf 2 (lm_head LayerStats and
    // its ActivationSketch, whose values carry the same +Inf logits).
    const bool seven = s.anomaly_total() == 7;
    CHECK(seven, "exactly seven anomalous packets for one request: " + std::to_string(s.anomaly_total()));
    if (!seven) {
        for (const auto& a : s.anomalies()) {
            std::printf("    anomaly: %s token %llu type %u mask 0x%x\n", a.layer.c_str(), (unsigned long long)a.token_index,
                        unsigned(a.packet_type), a.mask);
        }
    }

    const tui::SourceStatus st = status_for("attached", r.session);
    CHECK(render_matrix(s, st, "ATTACHED", "demo") == 0, "every size / focus / zoom / help renders the demo session");

    tui::ViewState v;
    const ftxui::Screen full = draw(tui::render_dashboard(s, v, st, 200, 60), 200, 60);
    const std::string txt = text_of(full);
    // TT_TUI_DUMP=<dir>: write plain-text renders for manual inspection (not a test input).
    if (const char* dir = std::getenv("TT_TUI_DUMP"); dir != nullptr && *dir != '\0') {
        for (const Size& z : {Size{200, 60}, Size{160, 48}, Size{120, 40}, Size{80, 24}}) {
            tui::ViewState dv;
            const std::string path = std::string(dir) + "/demo_" + std::to_string(z.w) + "x" + std::to_string(z.h) + ".txt";
            if (std::FILE* f = std::fopen(path.c_str(), "w")) {
                const std::string out = text_of(draw(tui::render_dashboard(s, dv, st, z.w, z.h), z.w, z.h));
                std::fwrite(out.data(), 1, out.size(), f);
                std::fclose(f);
            }
        }
        for (const Size& z : {Size{200, 60}, Size{80, 24}, Size{60, 16}}) { // the ? overlay, first page
            for (const bool replay : {false, true}) {
                tui::ViewState hv;
                hv.help = true;
                hv.replay = replay;
                const std::string path = std::string(dir) + "/help_" + (replay ? "replay_" : "live_") +
                                         std::to_string(z.w) + "x" + std::to_string(z.h) + ".txt";
                if (std::FILE* f = std::fopen(path.c_str(), "w")) {
                    const std::string out = text_of(draw(tui::render_dashboard(s, hv, st, z.w, z.h), z.w, z.h));
                    std::fwrite(out.data(), 1, out.size(), f);
                    std::fclose(f);
                }
            }
        }
    }
    CHECK(has(txt, "model") && has(txt, "layers") && has(txt, "embed_tokens"), "TOPOLOGY lists the module tree");
    CHECK(has(txt, "STAT") && has(txt, "TOKN") && has(txt, "ATTN"), "STREAM shows LayerStats, AttnHead and TokenBoundary rows");
    CHECK(has(txt, "prefill t0") && has(txt, "decode t48") && has(txt, "q1\xC3\x97k76"),
          "ATTENTION shows the prefill heatmap beside the newest 1xK decode tile");
    CHECK(has(txt, "drift W=16"), "METRICS shows the rolling drift window");
    CHECK(has(txt, "NAN") && has(txt, "OUTLIER") && has(txt, "SINK") && has(txt, "LATENCY") && has(txt, "INF"),
          "ANOMALIES lists every scripted anomaly");
    CHECK(has(txt, "exclusive time") && has(txt, "%"), "FLAME shows exclusive-time shares");
    const std::string status = line_of(full, 59);
    CHECK(has(status, "ATTACHED") && has(status, "tok 48") && has(status, "drop 0") && has(status, "corrupt 0") &&
              has(status, "tensortrace-demo/sim-16L") && has(status, "pkt/s"),
          "status bar: state, token, drops, corrupt, model, rate");
    CHECK(has(line_of(full, 58), "n/p head"), "the head-switch hint is shown when several heads are traced (L2)");

    // Prefill heatmap: pinned to token 0, the causal upper triangle must be empty.
    {
        tui::ViewState pv;
        pv.attn_layer = "model.layers.0.self_attn";
        pv.attn_token = 0;
        const tt::AttnTile* tile = s.attention("model.layers.0.self_attn", 0, 0);
        CHECK(tile != nullptr && tile->rows == 28 && tile->cols == 28 && tile->q_len == 28 && tile->k_len == 28,
              "prefill tile 28x28 cached for head 0");
        const ftxui::Screen scr = draw(tui::render_panel(tui::Panel::Attention, s, pv, st, 100, 40, true), 100, 40);
        const std::string ptxt = text_of(scr);
        CHECK(has(ptxt, "prefill t0") && has(ptxt, "q28\xC3\x97k28") && has(ptxt, "pinned"), "pinned prefill caption");
        int x0 = -1, y0 = -1;
        const bool found = find_glyph(scr, "\xE2\x96\x80", &x0, &y0);
        CHECK(found, "heatmap drawn with upper-half blocks");
        const Color zero = Color::RGB(14, 16, 30);
        bool causal = found;
        int diag_lit = 0; // head 0 of layer 0 is a recency head: the diagonal is each row's maximum
        if (found) {
            for (int line = 0; line < 14; ++line) {
                for (int c = 0; c < 28; ++c) {
                    const ftxui::Pixel& px = scr.PixelAt(x0 + 2 * c, y0 + line);
                    const int r_top = 2 * line, r_bot = 2 * line + 1;
                    if (px.character != "\xE2\x96\x80") causal = false;
                    if (c > r_top && !(px.foreground_color == zero)) causal = false;
                    if (c > r_bot && !(px.background_color == zero)) causal = false;
                    if (c == r_top && !(px.foreground_color == zero)) ++diag_lit;
                    if (c == r_bot && !(px.background_color == zero)) ++diag_lit;
                }
            }
            const ftxui::Pixel& first = scr.PixelAt(x0, y0);
            CHECK(first.foreground_color == Color::RGB(255, 238, 140),
                  "query 0 puts all of its attention on key 0 (hottest colour)");
        }
        CHECK(causal, "causal mask: keys after the query are empty in every row");
        CHECK(diag_lit == 28, "every query attends to itself on the diagonal (" + std::to_string(diag_lit) + " of 28)");
        if (!causal) std::printf("%s\n", ptxt.c_str());
    }
    // Decode: 1xK bars with the sink column 0 in amber, live view of the newest token. Head 2 of
    // layer 3 follows the "sink + local" pattern, so key 0 carries visible mass.
    {
        tui::ViewState dv;
        dv.attn_layer = "model.layers.3.self_attn";
        dv.attn_head = 2;
        const ftxui::Screen scr = draw(tui::render_panel(tui::Panel::Attention, s, dv, st, 46, 24, true), 46, 24);
        const std::string dtxt = text_of(scr);
        CHECK(has(dtxt, "decode t48") && has(dtxt, "\xE2\x86\x93" "1\xC3\x97" "32") && has(dtxt, "live"),
              "decode tile caption: 1xK downsampled to 32 columns");
        const Color amber = Color::RGB(255, 178, 0);
        const std::set<std::string> blocks = {"\xE2\x96\x81", "\xE2\x96\x82", "\xE2\x96\x83", "\xE2\x96\x84",
                                              "\xE2\x96\x85", "\xE2\x96\x86", "\xE2\x96\x87", "\xE2\x96\x88"};
        int amber_cells = 0, bar_cells = 0;
        for (int y = 0; y < scr.dimy(); ++y) {
            for (int x = 0; x < scr.dimx(); ++x) {
                const ftxui::Pixel& px = scr.PixelAt(x, y);
                if (blocks.count(px.character) == 0) continue;
                ++bar_cells;
                if (px.foreground_color == amber) ++amber_cells;
            }
        }
        const bool bars = bar_cells > 0 && amber_cells > 0 && amber_cells < bar_cells;
        CHECK(bars, "bars drawn, sink column 0 highlighted (" + std::to_string(amber_cells) + " of " +
                        std::to_string(bar_cells) + " bar cells amber)");
        const bool metrics = has(dtxt, "sink col 0") && has(dtxt, "H ") && has(dtxt, "max ") && has(dtxt, "sink ");
        CHECK(metrics, "exact entropy / max / sink metrics shown");
        if (!bars || !metrics) std::printf("%s\n", dtxt.c_str());
    }
    // Scripted sink at decode step 22 on layer 3, head 2.
    {
        tui::ViewState sv;
        sv.attn_layer = "model.layers.3.self_attn";
        sv.attn_token = 22;
        sv.attn_head = 2;
        const tui::AttnSelection a = tui::resolve_attention(s, sv);
        CHECK(a.tile != nullptr && a.head == 2 && a.heads.size() == 4 && a.tile->heads == 16,
              "head 2 of 16 selected among 4 traced heads");
        CHECK(a.tile != nullptr && a.tile->sink_mass > 0.9f && (a.tile->anomaly_mask & TTRC_ANOM_ATTN_SINK) != 0,
              "the scripted sink tile carries its mass and flag");
        const std::string atxt = text_of(draw(tui::render_panel(tui::Panel::Attention, s, sv, st, 90, 30, true), 90, 30));
        CHECK(has(atxt, "head 2/16") && has(atxt, "SINK"), "sink head rendered with its anomaly");
    }
    // Metrics for a chosen layer, with drift.
    {
        tui::ViewState mv;
        mv.selected_layer = "model.layers.7.mlp";
        const std::string mtxt = text_of(draw(tui::render_panel(tui::Panel::Metrics, s, mv, st, 90, 24, true), 90, 24));
        CHECK(has(mtxt, "model.layers.7.mlp") && has(mtxt, "mlp") && has(mtxt, "bf16") && has(mtxt, "drift W=16") &&
                  has(mtxt, "NAN"),
              "METRICS: identity, dtype, drift and the layer's NaN history");
    }
    // Zoom shows one panel only; help shows the key table.
    {
        tui::ViewState zv;
        zv.focus = tui::Panel::Flame;
        zv.zoom = true;
        const std::string ztxt = text_of(draw(tui::render_dashboard(s, zv, st, 200, 60), 200, 60));
        CHECK(has(ztxt, "FLAME") && !has(ztxt, "TOPOLOGY") && !has(ztxt, "ANOMALIES"), "zoom shows only the focused panel");
        tui::ViewState hv;
        hv.help = true;
        const std::string htxt = text_of(draw(tui::render_dashboard(s, hv, st, 200, 60), 200, 60));
        bool all_keys = true;
        for (const auto& k : tui::key_bindings()) all_keys = all_keys && has(htxt, std::string(k.keys));
        CHECK(has(htxt, "HELP") && all_keys, "the help overlay lists every key binding");
    }
    // Cursor clamping and stream eviction.
    {
        tui::ViewState cv;
        cv.topo_cursor = 1'000'000;
        cv.anomaly_cursor = 1'000'000;
        cv.flame_cursor = -7;
        cv.stream_anchor = 1; // the SessionMeta packet, long evicted from the 2048-packet window
        cv.stream_cursor = 5000;
        (void)draw(tui::render_dashboard(s, cv, st, 200, 60), 200, 60);
        CHECK(cv.topo_cursor == int(s.visible_nodes().size()) - 1, "topology cursor clamped to the last node");
        CHECK(cv.anomaly_cursor == int(s.anomalies().size()) - 1, "anomaly cursor clamped");
        CHECK(cv.flame_cursor == 0, "negative flame cursor clamped to 0");
        CHECK(!cv.stream_anchor.has_value(), "an evicted stream anchor falls back to live");
    }
}

// ---- key handling ----------------------------------------------------------------------------------
std::string snapshot(tt::SessionState& s, const tui::ViewState& v, tui::Action a) {
    std::string o;
    auto add = [&o](const std::string& k, const std::string& val) { o += k + "=" + val + ";"; };
    add("focus", std::to_string(int(v.focus)));
    add("zoom", std::to_string(v.zoom));
    add("help", std::to_string(v.help));
    add("topo", std::to_string(v.topo_cursor) + "/" + std::to_string(v.topo_scroll));
    add("anchor", v.stream_anchor ? std::to_string(*v.stream_anchor) : "live");
    add("scur", std::to_string(v.stream_cursor));
    add("sel", v.selected_layer);
    add("selp", v.selected_packet ? std::to_string(*v.selected_packet) : "-");
    add("alayer", v.attn_layer);
    add("atok", v.attn_token ? std::to_string(*v.attn_token) : "live");
    add("ahead", std::to_string(v.attn_head));
    add("anom", std::to_string(v.anomaly_cursor));
    add("scope", std::to_string(int(v.flame_scope)));
    add("fcur", std::to_string(v.flame_cursor));
    add("cmp", std::to_string(s.compare().picking()) + std::to_string(s.compare().active()) +
                   (s.compare().a() ? std::to_string(*s.compare().a()) : "-") +
                   (s.compare().b() ? std::to_string(*s.compare().b()) : "-"));
    add("visible", std::to_string(s.visible_nodes().size()));
    add("action", std::to_string(int(a)));
    return o;
}

struct KeyCase {
    std::string_view keys; // a KeyBinding::keys of key_bindings()
    tui::Panel focus;
    std::function<void(tt::SessionState&, tui::ViewState&)> setup;
    std::vector<Event> events; // applied in order after setup; each must change the snapshot
};

void test_keys(tt::SessionState& s) {
    std::printf("\n-- every key binding has an effect --\n");
    auto none = [](tt::SessionState&, tui::ViewState&) {};
    const int embed = visible_index(s, "model.embed_tokens");
    CHECK(embed >= 0, "model.embed_tokens is visible in the topology");
    const std::vector<KeyCase> cases = {
        {"q", tui::Panel::Topology, none, {Event::Character('q')}},
        {"?", tui::Panel::Topology, none, {Event::Character('?'), Event::Character('?')}},
        {"Tab / Shift+Tab", tui::Panel::Topology, none, {Event::Tab, Event::TabReverse}},
        {"1 .. 6",
         tui::Panel::Topology,
         none,
         {Event::Character('6'), Event::Character('5'), Event::Character('4'), Event::Character('3'),
          Event::Character('2'), Event::Character('1')}},
        {"f", tui::Panel::Stream, none, {Event::Character('f'), Event::Character('f')}},
        {"Esc",
         tui::Panel::Topology,
         [](tt::SessionState&, tui::ViewState& v) {
             v.help = true;
             v.zoom = true;
             v.selected_layer = "model.layers.0.mlp";
         },
         {Event::Escape, Event::Escape, Event::Escape}},
        {"c", tui::Panel::Topology, none, {Event::Character('c'), Event::Character('c')}},
        {"e", tui::Panel::Topology, none, {Event::Character('e')}},
        {"v", tui::Panel::Topology, none, {Event::Character('v')}},
        {"n / p", tui::Panel::Attention, none, {Event::Character('n'), Event::Character('p')}},
        {"[ / ]", tui::Panel::Attention, none, {Event::Character('['), Event::Character(']')}},
        {"s", tui::Panel::Flame, none, {Event::Character('s'), Event::Character('s'), Event::Character('s')}},
        {"j / k  Down / Up",
         tui::Panel::Topology,
         none,
         {Event::Character('j'), Event::Character('k'), Event::ArrowDown, Event::ArrowUp}},
        {"PgDn / PgUp",
         tui::Panel::Topology,
         [](tt::SessionState&, tui::ViewState& v) { v.page_rows = 5; },
         {Event::PageDown, Event::PageUp}},
        {"Home / End", tui::Panel::Topology, none, {Event::End, Event::Home}},
        {"Enter",
         tui::Panel::Topology,
         [embed](tt::SessionState&, tui::ViewState& v) { v.topo_cursor = embed; },
         {Event::Return}},
        {"Space", tui::Panel::Topology, none, {Event::Character(' '), Event::Character(' ')}},
        {"+ / -", tui::Panel::Topology, none, {Event::Character('-'), Event::Character('+')}},
    };
    // Every documented binding has a case, and every case documents a binding.
    bool covered = true;
    for (const auto& b : tui::key_bindings()) {
        const bool found = std::any_of(cases.begin(), cases.end(), [&](const KeyCase& c) { return c.keys == b.keys; });
        if (!found) std::printf("    binding without a test: %.*s\n", int(b.keys.size()), b.keys.data());
        covered = covered && found;
    }
    for (const auto& c : cases) {
        const bool found = std::any_of(tui::key_bindings().begin(), tui::key_bindings().end(),
                                       [&](const tui::KeyBinding& b) { return b.keys == c.keys; });
        if (!found) std::printf("    test for an undocumented binding: %.*s\n", int(c.keys.size()), c.keys.data());
        covered = covered && found;
    }
    CHECK(covered && cases.size() == tui::key_bindings().size(), "key table and tests match one to one");

    for (const auto& c : cases) {
        s.compare().exit();
        s.set_all_expanded(true);
        tui::ViewState v;
        v.focus = c.focus;
        c.setup(s, v);
        bool ok = true;
        std::string before = snapshot(s, v, tui::Action::None);
        for (size_t i = 0; i < c.events.size(); ++i) {
            tui::Action a = tui::Action::None;
            const bool consumed = tui::handle_event(c.events[i], s, v, &a);
            const std::string after = snapshot(s, v, a);
            if (!consumed || after == before) {
                std::printf("    key '%.*s' event %zu: consumed=%d changed=%d\n", int(c.keys.size()), c.keys.data(), i,
                            int(consumed), int(after != before));
                ok = false;
            }
            before = after;
        }
        CHECK(ok, "key '" + std::string(c.keys) + "' has an effect");
    }
    s.compare().exit();
    s.set_all_expanded(true);

    // Specific effects.
    {
        tui::ViewState v;
        tui::Action a = tui::Action::None;
        CHECK(tui::handle_event(Event::Character('q'), s, v, &a) && a == tui::Action::Quit, "q quits");
        tui::handle_event(Event::Character('e'), s, v, &a);
        CHECK(a == tui::Action::ToggleJsonl, "e toggles the JSONL export");
        tui::handle_event(Event::Character('v'), s, v, &a);
        CHECK(a == tui::Action::ToggleCsv, "v toggles the CSV export");
        CHECK(!tui::handle_event(Event::Character('z'), s, v, &a) && a == tui::Action::None, "unbound keys are not consumed");
        CHECK(!tui::handle_event(Event::Custom, s, v, &a), "the wake-up event is not a key");
        v.help = true;
        CHECK(tui::handle_event(Event::Tab, s, v, &a) && v.focus == tui::Panel::Topology && v.help,
              "the help overlay keeps the keyboard");
        CHECK(tui::handle_event(Event::Character('q'), s, v, &a) && a == tui::Action::Quit, "q still quits from help");
    }
    {
        tui::ViewState v;
        v.focus = tui::Panel::Attention;
        tui::handle_event(Event::Character('n'), s, v, nullptr);
        CHECK(v.attn_head == 1, "n selects the next traced head");
        tui::handle_event(Event::Character('p'), s, v, nullptr);
        tui::handle_event(Event::Character('p'), s, v, nullptr);
        CHECK(v.attn_head == 3, "p wraps around to the last traced head");
        tui::handle_event(Event::Character('['), s, v, nullptr);
        const tui::AttnSelection a = tui::resolve_attention(s, v);
        CHECK(v.attn_token.has_value() && a.token == 47, "[ pins the previous token");
        tui::handle_event(Event::Character(']'), s, v, nullptr);
        CHECK(!v.attn_token.has_value(), "] at the newest token follows live again");
    }
    {
        tui::ViewState v;
        v.focus = tui::Panel::Flame;
        CHECK(v.flame_scope == tt::FlameScope::Window, "the flame starts on the rolling window");
        tui::handle_event(Event::Character('s'), s, v, nullptr);
        CHECK(v.flame_scope == tt::FlameScope::LastToken, "s: last token");
        tui::handle_event(Event::Character('s'), s, v, nullptr);
        CHECK(v.flame_scope == tt::FlameScope::Session, "s: session");
        tui::handle_event(Event::Character('j'), s, v, nullptr);
        tui::handle_event(Event::Return, s, v, nullptr);
        const auto fl = s.flame(tt::FlameScope::Session);
        CHECK(fl.size() > 1 && v.selected_layer == s.layers()[size_t(fl[1].layer)].name,
              "Enter in FLAME selects the layer under the cursor");
    }
    {
        tui::ViewState v;
        v.focus = tui::Panel::Anomalies;
        tui::handle_event(Event::Return, s, v, nullptr);
        CHECK(v.selected_layer == "lm_head" && v.selected_packet.has_value(), "Enter in ANOMALIES jumps to the newest event");
        tui::handle_event(Event::End, s, v, nullptr);
        tui::handle_event(Event::Return, s, v, nullptr);
        CHECK(v.selected_layer == "model.layers.7.mlp", "End + Enter jumps to the oldest event (the NaN)");
    }
    {
        tui::ViewState v;
        v.focus = tui::Panel::Stream;
        v.page_rows = 10;
        tui::handle_event(Event::Character('j'), s, v, nullptr);
        CHECK(v.stream_cursor == 1 && !v.stream_anchor, "j moves down while following live");
        tui::handle_event(Event::PageDown, s, v, nullptr);
        CHECK(v.stream_anchor.has_value(), "paging into older packets pauses the stream");
        tui::handle_event(Event::Home, s, v, nullptr);
        CHECK(!v.stream_anchor && v.stream_cursor == 0, "Home follows live again");
        // Select the newest LayerStats row.
        int row = 0;
        for (auto it = s.stream().rbegin(); it != s.stream().rend(); ++it, ++row) {
            if (it->packet_type == TTRC_PKT_LAYER_STATS) break;
        }
        v.stream_cursor = row;
        tui::handle_event(Event::Return, s, v, nullptr);
        CHECK(v.selected_layer == "lm_head" && v.selected_packet.has_value(), "Enter in STREAM selects the packet's layer");
    }
    {
        // Compare: c, pick A and B with Enter, then leave.
        tui::ViewState v;
        tui::handle_event(Event::Character('c'), s, v, nullptr);
        CHECK(s.compare().picking(), "c starts picking");
        v.topo_cursor = visible_index(s, "model.layers.7.mlp");
        tui::handle_event(Event::Return, s, v, nullptr);
        CHECK(s.compare().a().has_value() && s.compare().picking(), "Enter picks A");
        v.topo_cursor = visible_index(s, "model.layers.8.mlp");
        tui::handle_event(Event::Return, s, v, nullptr);
        CHECK(s.compare().active() && s.compare().b().has_value() && v.focus == tui::Panel::Metrics,
              "Enter picks B and shows the comparison");
        const tui::SourceStatus st = status_for("attached", "/x");
        const std::string txt = text_of(draw(tui::render_panel(tui::Panel::Metrics, s, v, st, 100, 24, true), 100, 24));
        CHECK(has(txt, "COMPARE A") && has(txt, "layers.7.mlp") && has(txt, "layers.8.mlp") && has(txt, "rms"),
              "the comparison lists both layers' statistics");
        tui::handle_event(Event::Character('c'), s, v, nullptr);
        CHECK(!s.compare().active() && !s.compare().picking() && !s.compare().a(), "c leaves compare mode");
        tui::handle_event(Event::Character('c'), s, v, nullptr);
        tui::handle_event(Event::Escape, s, v, nullptr);
        CHECK(!s.compare().picking(), "Esc cancels picking");
    }
    {
        // Folding.
        tui::ViewState v;
        s.set_all_expanded(true);
        const size_t all = s.visible_nodes().size();
        tui::handle_event(Event::Character('-'), s, v, nullptr);
        CHECK(s.visible_nodes().size() == s.topology_roots().size(), "- folds everything to the roots");
        tui::handle_event(Event::Character('+'), s, v, nullptr);
        CHECK(s.visible_nodes().size() == all, "+ unfolds everything");
        v.topo_cursor = visible_index(s, "model");
        tui::handle_event(Event::Character(' '), s, v, nullptr);
        CHECK(s.visible_nodes().size() < all, "Space folds the node under the cursor");
        tui::handle_event(Event::Character(' '), s, v, nullptr);
        CHECK(s.visible_nodes().size() == all, "Space unfolds it again");
    }
}

// ---- hostile / edge packets ------------------------------------------------------------------------
tt::PacketPayload packet(uint8_t type, uint64_t id, std::string_view name) {
    tt::PacketPayload p{};
    p.packet_type = type;
    p.packet_id = id;
    p.producer_epoch = 0xBADC0FFEEull;
    p.t_mono_ns = 1'000'000ull * id;
    p.t_real_ns = 1'700'000'000'000'000'000ull + 1'000'000ull * id;
    p.layer_index = -1;
    p.phase = TTRC_PHASE_DECODE;
    std::memcpy(p.layer_name, name.data(), std::min(name.size(), sizeof p.layer_name));
    return p;
}

void feed(tt::SessionState& s, tt::PacketPayload p) {
    if (tt::sanitize_packet(p).usable) s.ingest(p, tt::monotonic_ns());
}

void build_hostile(tt::SessionState& s) {
    uint64_t id = 1;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    {
        tt::PacketPayload m = packet(TTRC_PKT_SESSION_META, id++, "evil\x1b]0;pwned\x07model\xE2\x80\xAE");
        std::memcpy(m.extra_tag, "\x1b[31mbf16\x9b", 11);
        const char junk[] = "{\"notes\":\"\x1b[2J\",\"backend\":";
        std::memcpy(m.data, junk, sizeof junk - 1);
        m.data_count = uint16_t(sizeof junk - 1);
        feed(s, m);
    }
    // Control characters, bidi overrides, C1 and invalid UTF-8 in a layer name; non-finite stats.
    const std::string evil = "model.layers.\x1b[2J\r\n\xE2\x80\xAE\xC2\x9B" "31m\xFF\xFE.mlp";
    for (int t = 0; t < 40; ++t) {
        tt::PacketPayload p = packet(TTRC_PKT_LAYER_STATS, id++, evil);
        p.layer_kind = TTRC_KIND_MLP;
        p.token_index = std::numeric_limits<uint64_t>::max() - 40 + uint64_t(t);
        p.stats_valid = TTRC_STATS_BASIC | TTRC_STATS_EXTRAS | TTRC_STATS_ATTN_METRICS | TTRC_STATS_EXCLUSIVE_VALID;
        p.mean = nan;
        p.rms = inf;
        p.stddev = -inf;
        p.min_val = -inf;
        p.max_val = nan;
        p.abs_max = inf;
        p.sparsity = nan;
        p.kurtosis = inf;
        p.attn_entropy = nan;
        p.attn_sink_mass = inf;
        p.nan_count = std::numeric_limits<uint32_t>::max();
        p.inf_count = std::numeric_limits<uint32_t>::max();
        p.anomaly_mask = TTRC_ANOM_ALL_MASK;
        p.inclusive_ns = std::numeric_limits<uint64_t>::max();
        p.exclusive_ns = std::numeric_limits<uint64_t>::max() / 2;
        p.numel = std::numeric_limits<uint64_t>::max();
        p.shape_ndim = 8;
        for (int d = 0; d < 8; ++d) p.shape[d] = d % 2 ? std::numeric_limits<int64_t>::max() : std::numeric_limits<int64_t>::min();
        p.depth = 1'000'000;
        std::memcpy(p.extra_tag, "\x1b[5m", 4);
        feed(s, p);
    }
    // A 32x32 tile of NaN, a 1x1 tile, a tile of Inf / negative values, and unknown enums.
    {
        tt::PacketPayload p = packet(TTRC_PKT_LAYER_STATS, id++, "nan.attn");
        p.layer_kind = TTRC_KIND_ATTENTION;
        p.token_index = 5;
        p.stats_valid = TTRC_STATS_BASIC | TTRC_STATS_ATTN_TILE | TTRC_STATS_ATTN_METRICS;
        p.attn_rows = 32;
        p.attn_cols = 32;
        for (float& f : p.data) f = nan;
        p.aux_u64 = (uint64_t(4096) << 32) | 4096u;
        p.attn_total_heads = 65535;
        p.flags = TTRC_FLAG_ATTN_DOWNSAMPLED;
        feed(s, p);
    }
    {
        tt::PacketPayload p = packet(TTRC_PKT_ATTN_HEAD, id++, "tiny.attn");
        p.token_index = 6;
        p.attn_rows = 1;
        p.attn_cols = 1;
        p.data[0] = 1.0f;
        p.attn_total_heads = 1;
        p.aux_u64 = (uint64_t(1) << 32) | 1u;
        p.stats_valid = TTRC_STATS_ATTN_TILE;
        feed(s, p);
    }
    {
        tt::PacketPayload p = packet(TTRC_PKT_ATTN_HEAD, id++, "inf.attn");
        p.token_index = 7;
        p.attn_rows = 3;
        p.attn_cols = 32;
        for (uint32_t r = 0; r < 3; ++r) {
            for (uint32_t c = 0; c < 32; ++c) p.data[tt::ttrc_attn_index(r, c)] = (c % 3 == 0) ? inf : -float(c);
        }
        p.attn_head_idx = 3;
        p.attn_total_heads = 4;
        p.stats_valid = TTRC_STATS_ATTN_TILE | TTRC_STATS_ATTN_METRICS;
        p.attn_entropy = -inf;
        p.anomaly_mask = 0xFFFFFFFFu; // unknown bits are cleared by the sanitizer
        feed(s, p);
    }
    {
        tt::PacketPayload p = packet(TTRC_PKT_LAYER_STATS, id++, "weird.enums");
        p.layer_kind = 250;
        p.device_kind = 200;
        p.device_index = 255;
        p.dtype = 199;
        p.phase = 77;
        p.stats_valid = 0xFFFFFFFFu;
        p.shape_ndim = 200;
        p.attn_rows = 99;
        p.attn_cols = 0;
        feed(s, p);
    }
    // Wide and multi-byte names, a name filling all 95 bytes, deep and wide topologies.
    feed(s, packet(TTRC_PKT_LAYER_STATS, id++, "\xE5\xB1\xA4.\xE5\xB1\xA4\xE5\xB1\xA4.\xF0\x9F\x94\xA5mlp"));
    feed(s, packet(TTRC_PKT_LAYER_STATS, id++, std::string(95, 'x')));
    {
        std::string deep;
        for (int d = 0; deep.size() + 3 < 95; ++d) deep += (d ? "." : "") + std::string(1, char('a' + d % 26));
        feed(s, packet(TTRC_PKT_LAYER_STATS, id++, deep));
    }
    for (int i = 0; i < 3000; ++i) {
        const std::string name = "wide.g" + std::to_string(i % 10) + ".h" + std::to_string(i % 7) + ".leaf" + std::to_string(i);
        tt::PacketPayload p = packet(TTRC_PKT_LAYER_STATS, id++, name);
        p.inclusive_ns = uint64_t(i) * 1000u;
        p.exclusive_ns = uint64_t(i) * 500u;
        p.stats_valid = TTRC_STATS_BASIC | TTRC_STATS_EXCLUSIVE_VALID;
        p.token_index = uint64_t(i % 50);
        feed(s, p);
    }
    // Token boundaries at the extremes, sketches, out-of-order ids.
    {
        tt::PacketPayload p = packet(TTRC_PKT_TOKEN_BOUNDARY, id++, "");
        p.token_index = std::numeric_limits<uint64_t>::max();
        feed(s, p);
        tt::PacketPayload k = packet(TTRC_PKT_ACTIVATION_SKETCH, id++, "sketch\x1b");
        k.data_count = 1024;
        for (float& f : k.data) f = inf;
        feed(s, k);
        feed(s, packet(TTRC_PKT_LAYER_STATS, 3, "replayed.old.id"));
        feed(s, packet(TTRC_PKT_LAYER_STATS, std::numeric_limits<uint64_t>::max(), "max.id"));
    }
}

// ---- help overlay and footer key legend (P5.1) ---------------------------------------------------
// The help overlay drawn alone: its size and its rows inside the rounded border.
struct HelpBox {
    int width = 0, height = 0;     // border included
    std::vector<std::string> rows; // inside the border
};

HelpBox help_box(tui::ViewState& v, int w, int h) {
    // Laid out as in the dashboard (`| center` in a dbox), where a container gives the box its
    // size requirement, here at the top-left corner. Drawn as the root element it would get the
    // whole screen, and FTXUI v5's size(EQUAL) then leaves its child value + 2 cells
    // (dom/size.cpp, Size::SetBox), which the dashboard never does.
    const ftxui::Screen sc =
        draw(ftxui::vbox({ftxui::hbox({tui::render_help(v, w, h), ftxui::filler()}), ftxui::filler()}), w, h);
    int bw = 1, bh = 1;
    while (bw < sc.dimx() && sc.PixelAt(bw, 0).character != "\u256e") ++bw; // top-right corner
    while (bh < sc.dimy() && sc.PixelAt(0, bh).character != "\u2570") ++bh; // bottom-left corner
    HelpBox b;
    b.width = bw + 1;
    b.height = bh + 1;
    for (int y = 1; y < bh; ++y) {
        std::string row;
        for (int x = 1; x < bw; ++x) row += sc.PixelAt(x, y).character;
        b.rows.push_back(std::move(row));
    }
    return b;
}

// The help box inside a whole dashboard frame, found by its " HELP " title: its corners and
// whether every border cell is the plain rounded-border character (FTXUI would turn a cell
// that touches another border into a junction such as \u2524 unless the overlay prevents it).
struct HelpFrame {
    bool found = false, intact = false;
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
};

HelpFrame help_in_frame(const ftxui::Screen& sc) {
    HelpFrame f;
    const auto at = [&](int x, int y) { return sc.PixelAt(x, y).character; };
    for (int y = 0; y < sc.dimy() && !f.found; ++y) {
        for (int x = 0; x + 6 < sc.dimx() && !f.found; ++x) {
            if (at(x, y) != "\u256d" || at(x + 2, y) != "H" || at(x + 5, y) != "P") continue;
            f.found = true;
            f.x0 = x;
            f.y0 = y;
            f.x1 = x + 7;
            while (f.x1 < sc.dimx() && at(f.x1, y) == "\u2500") ++f.x1;
            f.y1 = y + 1;
            while (f.y1 < sc.dimy() && at(x, f.y1) == "\u2502") ++f.y1;
        }
    }
    if (!f.found || f.x1 >= sc.dimx() || f.y1 >= sc.dimy()) return f;
    bool ok = at(f.x1, f.y0) == "\u256e" && at(f.x0, f.y1) == "\u2570" && at(f.x1, f.y1) == "\u256f";
    for (int y = f.y0 + 1; y < f.y1; ++y) ok = ok && at(f.x1, y) == "\u2502";
    for (int x = f.x0 + 1; x < f.x1; ++x) ok = ok && at(x, f.y1) == "\u2500";
    f.intact = ok;
    return f;
}

// Runs of spaces become one space, none at the ends.
std::string squeeze(std::string_view s) {
    std::string out;
    for (const char c : s) {
        if (c == ' ' && (out.empty() || out.back() == ' ')) continue;
        out += c;
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

// A key-hint line split into its " · " items, the spaces around it trimmed.
std::vector<std::string> hint_items(std::string line) {
    while (!line.empty() && line.back() == ' ') line.pop_back();
    size_t pos = line.find_first_not_of(' ');
    if (pos == std::string::npos) return {};
    const std::string sep = " \u00b7 ";
    std::vector<std::string> out;
    for (;;) {
        const size_t end = line.find(sep, pos);
        out.push_back(line.substr(pos, end == std::string::npos ? std::string::npos : end - pos));
        if (end == std::string::npos) return out;
        pos = end + sep.size();
    }
}

// The footer legend at every width from 60 to 200 columns, live and replay, each panel focused:
// only whole items of the full legend, "…" (just before "? help") standing for the ones left
// out, and the way out ("? help · q quit") always last.
void test_hint_line_items(tt::SessionState& s) {
    std::printf("\n-- footer key legend: whole items at every width --\n");
    const tui::SourceStatus st = status_for("attached", "/tt_hint");
    for (const bool replay : {false, true}) {
        for (int p = 0; p < tui::kPanelCount; ++p) {
            tui::ViewState v;
            v.replay = replay;
            v.focus = static_cast<tui::Panel>(p);
            const std::string what =
                std::string(replay ? "replay" : "live") + " legend, " + std::string(tui::panel_title(v.focus));
            const auto items_at = [&](int w) {
                return hint_items(line_of(draw(tui::render_dashboard(s, v, st, w, 16), w, 16), 14));
            };
            const std::vector<std::string> all = items_at(400);
            const auto in_all = [&](const std::string& item) {
                return std::find(all.begin(), all.end(), item) != all.end();
            };
            CHECK(all.size() >= 4 && !in_all("\u2026") && all[all.size() - 2] == "? help" && all.back() == "q quit",
                  what + ": at 400 columns every item is shown, the way out last");
            int bad = 0, shortened = 0;
            std::string first_bad;
            for (int w = 60; w <= 200; ++w) {
                const std::vector<std::string> got = items_at(w);
                bool ok = got.size() >= 3 && got[got.size() - 2] == "? help" && got.back() == "q quit";
                for (size_t i = 0; ok && i + 2 < got.size(); ++i) {
                    if (got[i] == "\u2026") {
                        ok = i + 3 == got.size();
                        ++shortened;
                    } else {
                        ok = in_all(got[i]);
                    }
                }
                if (!ok && bad++ == 0) {
                    first_bad = std::to_string(w) + " columns:";
                    for (const std::string& g : got) first_bad += " [" + g + "]";
                }
            }
            CHECK(bad == 0, what + ": whole items at every width from 60 to 200 columns" +
                                (first_bad.empty() ? std::string() : " (first bad: " + first_bad + ")"));
            CHECK(shortened > 0, what + ": at 60 columns items are left out, marked by \u2026");
        }
    }
}

// Every binding of the mode, with its whole description, must be readable at every layout size:
// the help scrolls with the list keys when it does not fit, one row per Down, and stops at both
// ends; Esc / ? reset it.
void test_help_scrolling(tt::SessionState& s) {
    std::printf("\n-- help overlay: every key readable at every layout size --\n");
    const tui::SourceStatus st = status_for("attached", "/tt_help");
    for (const bool replay : {true, false}) {
        for (const Size& z : {Size{80, 24}, Size{60, 16}, Size{200, 60}}) {
            const std::string what =
                std::string(replay ? "replay" : "live") + " help at " + std::to_string(z.w) + "x" + std::to_string(z.h);
            tui::ViewState v;
            v.replay = replay;
            v.help = true;
            tui::Action a = tui::Action::None;
            const HelpBox top = help_box(v, z.w, z.h);
            CHECK(top.rows.size() >= 3 && top.width == (z.w >= 96 ? 92 : z.w) && top.height <= z.h - 2,
                  what + ": a 92-column dialog, or the whole width below 96 columns, at most h - 2 rows (" +
                      std::to_string(top.width) + "x" + std::to_string(top.height) + ")");
            {
                const ftxui::Screen frame = draw(tui::render_dashboard(s, v, st, z.w, z.h), z.w, z.h);
                const HelpFrame hf = help_in_frame(frame);
                CHECK(hf.found && hf.intact, what + ": in the dashboard every cell of the box's border is a plain "
                                                    "rounded-border character (nothing merged into it)");
                CHECK(z.w >= 96 || (hf.x0 == 0 && hf.x1 == z.w - 1),
                      what + ": below 96 columns the box replaces the panel's side borders");
                CHECK(has(line_of(frame, z.h - 1), "ATTACHED"), what + ": the status bar stays visible");
            }
            if (top.rows.size() < 3) continue;
            const bool scrolls = has(top.rows.back(), "j/k PgUp/PgDn Home/End scroll");
            CHECK(scrolls == (z.h < 40), what + (scrolls ? ": scrolls" : ": fits without scrolling"));
            // Down one row at a time: each step brings exactly one new row in at the bottom.
            const size_t body_end = scrolls ? top.rows.size() - 1 : top.rows.size();
            std::vector<std::string> lines(top.rows.begin() + 1, top.rows.begin() + long(body_end));
            HelpBox cur = top;
            int steps = 0;
            bool one_by_one = true;
            while (scrolls && has(cur.rows.back(), "below") && steps < 200) {
                const int before = v.help_scroll;
                tui::handle_event(Event::ArrowDown, s, v, &a);
                cur = help_box(v, z.w, z.h);
                one_by_one = one_by_one && v.help_scroll == before + 1 && cur.rows.size() == top.rows.size();
                lines.push_back(cur.rows[cur.rows.size() - 2]);
                ++steps;
            }
            if (scrolls) {
                CHECK(has(top.rows.back(), "below") && !has(top.rows.back(), "above"),
                      what + ": the first page announces the rows below");
                CHECK(one_by_one && steps > 0 && has(cur.rows.back(), "above") && !has(cur.rows.back(), "below"),
                      what + ": Down scrolls one row at a time to the last row (" + std::to_string(steps) + " steps)");
            }
            std::string all;
            for (const std::string& l : lines) all += l + " ";
            all = squeeze(all);
            bool every = true;
            std::string_view group;
            for (const auto& k : tui::key_bindings(replay)) {
                every = every && has(all, squeeze(std::string(k.keys) + " " + std::string(k.action)));
                if (k.where != group) {
                    group = k.where;
                    std::string head(group);
                    for (char& ch : head) ch = char(std::toupper(static_cast<unsigned char>(ch)));
                    every = every && has(all, head);
                }
            }
            CHECK(every && !has(all, "\u2026"),
                  what + ": every binding of the mode and its whole description, wrapped, never cut");
            if (!replay) {
                bool none = true;
                for (const auto& k : tui::replay_key_bindings()) none = none && !has(all, squeeze(k.action));
                CHECK(none && !has(all, "REPLAY"), what + ": no replay key in the live help");
            }
            if (scrolls) {
                const HelpBox end = cur;
                tui::handle_event(Event::ArrowDown, s, v, &a);
                CHECK(help_box(v, z.w, z.h).rows == end.rows, what + ": Down at the last row changes nothing");
                tui::handle_event(Event::Home, s, v, &a);
                CHECK(help_box(v, z.w, z.h).rows == top.rows, what + ": Home shows the first row again");
                tui::handle_event(Event::End, s, v, &a);
                CHECK(help_box(v, z.w, z.h).rows == end.rows, what + ": End shows the last row");
                const int last = v.help_scroll;
                tui::handle_event(Event::PageUp, s, v, &a);
                (void)help_box(v, z.w, z.h);
                CHECK(v.help_scroll == std::max(last - v.help_rows, 0), what + ": PgUp moves one page up");
                tui::handle_event(Event::PageDown, s, v, &a);
                CHECK(help_box(v, z.w, z.h).rows == end.rows, what + ": PgDn moves one page down");
                tui::handle_event(Event::Character('k'), s, v, &a);
                (void)help_box(v, z.w, z.h);
                CHECK(v.help_scroll == last - 1, what + ": k moves one row up");
                tui::handle_event(Event::Character('j'), s, v, &a);
                CHECK(help_box(v, z.w, z.h).rows == end.rows, what + ": j moves one row down");
            }
            const tui::Panel focus = v.focus;
            const bool zoom = v.zoom;
            tui::handle_event(Event::Tab, s, v, &a);
            tui::handle_event(Event::Character('f'), s, v, &a);
            CHECK(v.help && v.focus == focus && v.zoom == zoom, what + ": the other keys do nothing while it is open");
            const bool consumed = tui::handle_event(Event::Escape, s, v, &a);
            CHECK(consumed && !v.help && v.help_scroll == 0, what + ": Esc closes it and resets its scroll");
            tui::handle_event(Event::Character('?'), s, v, &a);
            CHECK(v.help && help_box(v, z.w, z.h).rows == top.rows, what + ": ? opens it again at the first row");
        }
    }
}

// ---- replay keys, speed ladder and replay status (P3.2) -------------------------------------------
void test_replay_keys(tt::SessionState& s) {
    std::printf("\n-- replay keys, speed ladder and replay status (P3.2) --\n");
    auto none = [](tt::SessionState&, tui::ViewState&) {};
    const std::vector<KeyCase> cases = {
        {"P", tui::Panel::Topology, none, {Event::Character('P')}},
        {"Right", tui::Panel::Stream, none, {Event::ArrowRight}},
        {"< / >", tui::Panel::Attention, none, {Event::Character('<'), Event::Character('>')}},
        {"r", tui::Panel::Flame, none, {Event::Character('r')}},
    };
    bool covered = cases.size() == tui::replay_key_bindings().size();
    for (const auto& b : tui::replay_key_bindings()) {
        covered = covered && b.where == "replay" &&
                  std::any_of(cases.begin(), cases.end(), [&](const KeyCase& c) { return c.keys == b.keys; });
    }
    CHECK(covered, "replay key table and tests match one to one (all marked \"replay\")");
    for (const auto& c : cases) {
        tui::ViewState v;
        v.replay = true;
        v.focus = c.focus;
        c.setup(s, v);
        bool ok = true;
        std::string before = snapshot(s, v, tui::Action::None);
        for (const Event& e : c.events) {
            tui::Action a = tui::Action::None;
            const bool consumed = tui::handle_event(e, s, v, &a);
            const std::string after = snapshot(s, v, a);
            ok = ok && consumed && after != before;
            before = after;
        }
        CHECK(ok, "replay key '" + std::string(c.keys) + "' has an effect");
    }
    {
        tui::ViewState v;
        v.replay = true;
        tui::Action a = tui::Action::None;
        bool ok = tui::handle_event(Event::Character('P'), s, v, &a) && a == tui::Action::PlayPause;
        ok = ok && tui::handle_event(Event::ArrowRight, s, v, &a) && a == tui::Action::StepToken;
        ok = ok && tui::handle_event(Event::Character('<'), s, v, &a) && a == tui::Action::Slower;
        ok = ok && tui::handle_event(Event::Character('>'), s, v, &a) && a == tui::Action::Faster;
        ok = ok && tui::handle_event(Event::Character('r'), s, v, &a) && a == tui::Action::Restart;
        CHECK(ok, "P play / pause, Right step, < slower, > faster, r restart");
        tui::ViewState live;
        bool unbound = true;
        for (const Event& e : {Event::Character('P'), Event::ArrowRight, Event::Character('<'), Event::Character('>'),
                               Event::Character('r')}) {
            tui::Action la = tui::Action::None;
            unbound = unbound && !tui::handle_event(e, s, live, &la) && la == tui::Action::None;
        }
        CHECK(unbound, "live, the replay keys are not bound (no dead keys)");
        v.help = true;
        CHECK(tui::handle_event(Event::Character('P'), s, v, &a) && a == tui::Action::None && v.help,
              "the help overlay keeps the keyboard during a replay too");
    }
    {
        tui::SourceStatus st;
        st.mode = "replay";
        st.state = "paused";
        st.session = "run.ttrc";
        tui::ViewState hv;
        hv.replay = true;
        hv.help = true;
        const auto prefix = [](std::string_view action) { return std::string(action.substr(0, 20)); };
        const std::string htxt = text_of(draw(tui::render_dashboard(s, hv, st, 200, 60), 200, 60));
        bool all = true;
        for (const auto& k : tui::key_bindings(true)) all = all && has(htxt, std::string(k.keys));
        for (const auto& k : tui::replay_key_bindings()) all = all && has(htxt, prefix(k.action));
        CHECK(all && tui::key_bindings(true).size() == tui::key_bindings().size() + tui::replay_key_bindings().size(),
              "the replay help lists the replay keys and every live key");
        tui::ViewState lv;
        lv.help = true;
        const std::string ltxt = text_of(draw(tui::render_dashboard(s, lv, tui::SourceStatus{}, 200, 60), 200, 60));
        bool no_replay = true;
        for (const auto& k : tui::replay_key_bindings()) no_replay = no_replay && !has(ltxt, prefix(k.action));
        CHECK(no_replay, "the live help does not list the replay keys");
        const std::string small = text_of(draw(tui::render_dashboard(s, hv, st, 80, 24), 80, 24));
        bool first = true;
        for (const auto& k : tui::replay_key_bindings()) first = first && has(small, prefix(k.action));
        CHECK(first && has(small, "below") && has(small, "j/k PgUp/PgDn Home/End scroll"),
              "at 80x24 the replay keys come first and the rows below are announced with the scroll keys");
    }
    {
        double v = 1.0;
        std::string up;
        for (int i = 0; i < 8; ++i) {
            v = tui::replay_speed_step(v, +1);
            up += tui::replay_speed_label(v) + " ";
        }
        CHECK(up == "\u00d72 \u00d74 \u00d78 \u00d716 \u00d732 \u00d764 \u00d7max \u00d7max ",
              "> climbs x2 .. x64, then as fast as possible (got " + up + ")");
        v = 1.0;
        std::string down;
        for (int i = 0; i < 8; ++i) {
            v = tui::replay_speed_step(v, -1);
            down += tui::replay_speed_label(v) + " ";
        }
        CHECK(down == "\u00d71/2 \u00d71/4 \u00d71/8 \u00d71/16 \u00d71/32 \u00d71/64 \u00d71/64 \u00d71/64 ",
              "< halves down to x1/64 (got " + down + ")");
        CHECK(tui::replay_speed_step(0.0, -1) == 64.0 && tui::replay_speed_step(3.0, +1) == 4.0 &&
                  tui::replay_speed_step(3.0, -1) == 2.0 && tui::replay_speed_label(1.5) == "\u00d71.5" &&
                  tui::replay_speed_label(1.0) == "\u00d71",
              "from max < goes to x64; x3 steps to x4 / x2; labels x1.5 and x1");
    }
    {
        tui::SourceStatus st;
        st.mode = "replay";
        st.state = "paused";
        st.session = "run.ttrc";
        st.speed = 0.25;
        st.packets_read = 10;
        st.total = 100;
        tui::ViewState v;
        v.replay = true;
        const std::string txt = text_of(draw(tui::render_dashboard(s, v, st, 160, 40), 160, 40));
        CHECK(has(txt, "REPLAY PAUSED") && has(txt, "run.ttrc") && has(txt, "\u00d71/4") && has(txt, "10/100") &&
                  !has(txt, "drop "),
              "status bar: REPLAY PAUSED, the file, the speed and packets played / held");
        CHECK(has(txt, "P play/pause"), "the key-hint line starts with the replay controls");
        st.state = "error";
        st.detail = "record 7 at byte 31272: CRC-32 mismatch";
        const std::string bad = text_of(draw(tui::render_dashboard(s, v, st, 160, 40), 160, 40));
        CHECK(has(bad, "REPLAY ERROR") && has(bad, "CRC-32 mismatch"), "a damaged file: ERROR and the reason in the status bar");
        st.state = "ended";
        st.detail.clear();
        const std::string end = text_of(draw(tui::render_dashboard(s, v, st, 80, 24), 80, 24));
        CHECK(has(end, "REPLAY ENDED"), "ENDED fits the 80x24 status bar");
        tui::ViewState live_view;
        const std::string live = text_of(draw(tui::render_dashboard(s, live_view, tui::SourceStatus{}, 160, 40), 160, 40));
        CHECK(!has(live, "REPLAY") && !has(live, "P play/pause"), "live: no replay status, no replay hints");
    }
}

void test_hostile() {
    std::printf("\n-- hostile and edge-case packets --\n");
    tt::SessionState s(tui::view_limits());
    build_hostile(s);
    CHECK(s.layers().size() > 3000, "thousands of layers ingested");
    const tui::SourceStatus st = status_for("stale", "/tt_\x1b[2Jhostile");
    CHECK(render_matrix(s, st, "STALE", "hostile") == 0,
          "every size / focus / zoom / help renders hostile packets without control characters");
    // Panels alone, at awkward sizes.
    bool ok = true;
    for (int p = 0; p < tui::kPanelCount; ++p) {
        for (const Size& z : {Size{2, 2}, Size{3, 3}, Size{7, 4}, Size{30, 6}, Size{64, 20}, Size{250, 70}}) {
            tui::ViewState v;
            v.attn_layer = "nan.attn";
            const ftxui::Screen scr = draw(tui::render_panel(tui::Panel(p), s, v, st, z.w, z.h, true), z.w, z.h);
            ok = ok && terminal_safe(scr);
        }
    }
    CHECK(ok, "each panel alone renders at sizes from 2x2 to 250x70");
    // A NaN tile is drawn in the alarm colour.
    {
        tui::ViewState v;
        v.attn_layer = "nan.attn";
        const ftxui::Screen scr = draw(tui::render_panel(tui::Panel::Attention, s, v, st, 90, 40, true), 90, 40);
        int red = 0;
        for (int y = 0; y < scr.dimy(); ++y) {
            for (int x = 0; x < scr.dimx(); ++x) {
                const ftxui::Pixel& px = scr.PixelAt(x, y);
                if (px.character == "\xE2\x96\x80" && px.foreground_color == Color::RGB(255, 60, 90)) ++red;
            }
        }
        CHECK(red >= 32 * 16, "every NaN cell of the 32x32 tile is drawn red");
    }
    // One traced head: n / p give feedback instead of silently doing nothing, and no hint.
    {
        tui::ViewState v;
        v.attn_layer = "tiny.attn";
        v.focus = tui::Panel::Attention;
        tui::handle_event(Event::Character('n'), s, v, nullptr);
        CHECK(v.attn_head == 0 && has(v.flash, "only one attention head"), "n with one head explains why nothing changed");
        v.flash.clear();
        const std::string txt = text_of(draw(tui::render_dashboard(s, v, st, 200, 60), 200, 60));
        CHECK(!has(txt, "n/p head"), "no head-switch hint when only one head is traced (L2)");
        const std::string one = text_of(draw(tui::render_panel(tui::Panel::Attention, s, v, st, 40, 12, true), 40, 12));
        CHECK(has(one, "q1\xC3\x97k1"), "a 1x1 tile renders");
        if (!has(one, "q1\xC3\x97k1")) std::printf("%s\n", one.c_str());
    }
    // Every key on the hostile state, in every panel: nothing crashes.
    {
        const std::vector<Event> keys = {Event::Character('j'), Event::Character('k'), Event::PageDown, Event::PageUp,
                                         Event::Home,           Event::End,           Event::Return,   Event::Character(' '),
                                         Event::Character('n'), Event::Character('p'), Event::Character('['),
                                         Event::Character(']'), Event::Character('s'), Event::Character('c'),
                                         Event::Return,         Event::Character('j'), Event::Return,  Event::Escape,
                                         Event::Character('-'), Event::Character('+'), Event::Character('f')};
        for (int p = 0; p < tui::kPanelCount; ++p) {
            tui::ViewState v;
            v.focus = tui::Panel(p);
            for (const Event& e : keys) {
                tui::handle_event(e, s, v, nullptr);
                (void)draw(tui::render_dashboard(s, v, st, 120, 40), 120, 40);
            }
        }
        CHECK(true, "every key in every panel on hostile data");
    }
}

// ---- determinism of the seeded simulator ------------------------------------------------------------
bool same_values(const tt::PacketPayload& a, const tt::PacketPayload& b) {
    auto fbits = [](float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        return u;
    };
    if (a.packet_type != b.packet_type || tt::layer_name_of(a) != tt::layer_name_of(b) || a.token_index != b.token_index ||
        a.phase != b.phase || a.layer_index != b.layer_index || a.numel != b.numel || a.shape_ndim != b.shape_ndim) {
        return false;
    }
    if (a.packet_type == TTRC_PKT_TOKEN_BOUNDARY) return a.sample_count == b.sample_count;
    const float fa[] = {a.mean, a.stddev, a.rms, a.min_val, a.max_val, a.abs_max, a.sparsity, a.kurtosis,
                        a.attn_entropy, a.attn_max, a.attn_sink_mass};
    const float fb[] = {b.mean, b.stddev, b.rms, b.min_val, b.max_val, b.abs_max, b.sparsity, b.kurtosis,
                        b.attn_entropy, b.attn_max, b.attn_sink_mass};
    for (size_t i = 0; i < std::size(fa); ++i) {
        if (fbits(fa[i]) != fbits(fb[i])) return false;
    }
    if (a.nan_count != b.nan_count || a.inf_count != b.inf_count || a.sample_count != b.sample_count ||
        a.data_count != b.data_count || a.attn_rows != b.attn_rows || a.attn_cols != b.attn_cols ||
        a.attn_head_idx != b.attn_head_idx || (a.anomaly_mask & ~TTRC_ANOM_LATENCY_SPIKE) != (b.anomaly_mask & ~TTRC_ANOM_LATENCY_SPIKE)) {
        return false;
    }
    return std::memcmp(a.data, b.data, sizeof a.data) == 0;
}

void test_determinism() {
    std::printf("\n-- seeded determinism (S3-4) --\n");
    tt::demo::DemoOptions o = demo_options(8);
    const DemoResult a = run_demo(o, nullptr);
    const DemoResult b = run_demo(o, nullptr);
    o.seed = 7;
    const DemoResult c = run_demo(o, nullptr);
    CHECK(a.ok && b.ok && c.ok, "three seeded runs");
    CHECK(a.packets.size() == b.packets.size() && a.packets.size() == c.packets.size() && !a.packets.empty(),
          "same packet count for every seed: " + std::to_string(a.packets.size()));
    bool same = a.packets.size() == b.packets.size();
    for (size_t i = 0; same && i < a.packets.size(); ++i) same = same_values(a.packets[i], b.packets[i]);
    CHECK(same, "seed 42 twice: bit-identical statistics, tiles and sketches");
    size_t diff = 0;
    for (size_t i = 0; i < std::min(a.packets.size(), c.packets.size()); ++i) {
        if (!same_values(a.packets[i], c.packets[i])) ++diff;
    }
    CHECK(diff > a.packets.size() / 2, "another seed changes the values: " + std::to_string(diff) + " packets differ");
    CHECK(tt::demo::validate_options(o).empty(), "default options are valid");
    tt::demo::DemoOptions bad = o;
    bad.layers = 0;
    CHECK(!tt::demo::validate_options(bad).empty(), "0 layers rejected");
    bad = o;
    bad.heads = 17;
    CHECK(!tt::demo::validate_options(bad).empty(), "17 heads rejected");
    bad = o;
    bad.speed = std::nan("");
    CHECK(!tt::demo::validate_options(bad).empty(), "NaN speed rejected");
}

// ---- the real binary in a pseudo-terminal -------------------------------------------------------------
struct Child {
    pid_t pid = -1;
    int fd = -1;
    std::string tail;     // the most recent output (bounded)
    uint64_t total = 0;   // bytes read so far
    bool exited = false;
    int status = 0;
};

std::vector<std::string> child_env() {
    std::vector<std::string> env;
    for (char** e = environ; e && *e; ++e) {
        const std::string kv = *e;
        if (kv.rfind("TERM=", 0) == 0 || kv.rfind("COLORTERM=", 0) == 0 || kv.rfind("TENSORTRACE_SHM_NAME=", 0) == 0) {
            continue;
        }
        env.push_back(kv);
    }
    env.push_back("TERM=xterm-256color");
    env.push_back("COLORTERM=truecolor");
    return env;
}

bool spawn_pty_argv(const std::string& path, std::vector<std::string> argv_s, const std::vector<std::string>& extra_env,
                    int cols, int rows, Child* c) {
    std::vector<char*> argv;
    for (auto& a : argv_s) argv.push_back(a.data());
    argv.push_back(nullptr);
    std::vector<std::string> env_s = child_env();
    env_s.insert(env_s.end(), extra_env.begin(), extra_env.end());
    std::vector<char*> envp;
    for (auto& e : env_s) envp.push_back(e.data());
    envp.push_back(nullptr);

    struct winsize ws {};
    ws.ws_col = static_cast<unsigned short>(cols);
    ws.ws_row = static_cast<unsigned short>(rows);
    std::fflush(nullptr);
    int fd = -1;
    const pid_t pid = forkpty(&fd, nullptr, nullptr, &ws);
    if (pid < 0) return false;
    if (pid == 0) { // only async-signal-safe calls until exec
        execve(path.c_str(), argv.data(), envp.data());
        _exit(127);
    }
    fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK);
    c->pid = pid;
    c->fd = fd;
    return true;
}

bool spawn_pty(const std::string& bin, const std::vector<std::string>& args, int cols, int rows, Child* c) {
    std::vector<std::string> argv_s = {"tensortrace"};
    argv_s.insert(argv_s.end(), args.begin(), args.end());
    return spawn_pty_argv(bin, std::move(argv_s), {}, cols, rows, c);
}

void pump(Child* c, int wait_ms) {
    if (c->fd < 0) return;
    pollfd p{c->fd, POLLIN, 0};
    if (poll(&p, 1, wait_ms) <= 0) return;
    char buf[65536];
    for (;;) {
        const ssize_t n = read(c->fd, buf, sizeof buf);
        if (n <= 0) break; // EAGAIN, or EIO once the child closed the terminal
        c->tail.append(buf, size_t(n));
        c->total += uint64_t(n);
    }
    if (c->tail.size() > (8u << 20)) c->tail.erase(0, c->tail.size() - (4u << 20));
}

bool reap(Child* c) {
    if (c->exited) return true;
    const pid_t r = waitpid(c->pid, &c->status, WNOHANG);
    if (r == c->pid) c->exited = true;
    return c->exited;
}

// Reads until `pred` holds or the timeout expires.
bool wait_for(Child* c, const std::function<bool()>& pred, int timeout_ms) {
    const uint64_t deadline = tt::monotonic_ns() + uint64_t(timeout_ms) * 1'000'000ull;
    while (tt::monotonic_ns() < deadline) {
        pump(c, 20);
        if (pred()) return true;
        if (reap(c)) {
            pump(c, 0);
            return pred();
        }
    }
    return pred();
}

bool wait_exit(Child* c, int timeout_ms) {
    const uint64_t deadline = tt::monotonic_ns() + uint64_t(timeout_ms) * 1'000'000ull;
    while (tt::monotonic_ns() < deadline) {
        pump(c, 20);
        if (reap(c)) {
            for (int i = 0; i < 5; ++i) pump(c, 10);
            return true;
        }
    }
    return false;
}

void kill_child(Child* c) {
    if (c->pid > 0 && !reap(c)) {
        kill(c->pid, SIGKILL);
        waitpid(c->pid, &c->status, 0);
        c->exited = true;
    }
    if (c->fd >= 0) close(c->fd);
    c->fd = -1;
}

int exit_code(const Child& c) {
    if (!c.exited) return -1;
    if (WIFEXITED(c.status)) return WEXITSTATUS(c.status);
    if (WIFSIGNALED(c.status)) return 1000 + WTERMSIG(c.status);
    return -2;
}

// The status bar's token counter ("│ tok N ") of the newest frame received in full, or -1.
// The pty stream can end inside a frame that is still arriving: its body holds other "tok"
// text (STREAM "· 64 tok", METRICS "last 16 tok", FLAME "16 tok") and its counter may be cut
// mid-number, so only a number that ends inside the stream, after the status bar's own label,
// counts.
const std::string kTokenLabel = "\u2502 tok ";

// The counter after the label at `at`, or -1 when no digits follow or they reach the end.
long counter_at(const std::string& out, size_t at) {
    size_t i = at + kTokenLabel.size();
    long v = 0;
    bool digits = false;
    while (i < out.size() && out[i] >= '0' && out[i] <= '9') {
        v = v * 10 + (out[i] - '0');
        digits = true;
        ++i;
    }
    return digits && i < out.size() ? v : -1;
}

long last_token(const std::string& out) {
    for (size_t at = out.rfind(kTokenLabel); at != std::string::npos;
         at = at == 0 ? std::string::npos : out.rfind(kTokenLabel, at - 1)) {
        const long v = counter_at(out, at);
        if (v >= 0) return v;
    }
    return -1;
}

// When the stream ends inside a frame, the bytes around its newest "tok " (for the log);
// empty when the newest "tok " is a complete status bar counter.
std::string partial_frame_note(const std::string& out) {
    const size_t raw = out.rfind("tok ");
    const size_t bar = out.rfind(kTokenLabel);
    if (raw == std::string::npos) return "";
    if (bar != std::string::npos && raw == bar + kTokenLabel.size() - 4 && counter_at(out, bar) >= 0) return "";
    std::string ctx;
    for (size_t i = raw >= 24 ? raw - 24 : 0; i < out.size() && i < raw + 16; ++i) {
        const unsigned char ch = static_cast<unsigned char>(out[i]);
        if (ch >= 0x20 && ch < 0x7f) {
            ctx += char(ch);
        } else {
            char b[8];
            std::snprintf(b, sizeof b, "\\x%02x", ch);
            ctx += b;
        }
    }
    if (raw + 16 >= out.size()) ctx += "<end of stream>";
    return ctx;
}

// Sanitizer builds report to the child's stderr, i.e. into the terminal stream.
bool no_sanitizer_report(const std::string& out) {
    return !has(out, "Sanitizer:") && !has(out, "runtime error:");
}

bool restored_after_last_frame(const std::string& out) {
    const size_t on = out.rfind("\x1b[?1049h");
    const size_t off = out.rfind("\x1b[?1049l");
    return off != std::string::npos && (on == std::string::npos || off > on);
}

// Runs the simulator in the background (paced) while the TUI is attached.
struct Publisher {
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> steps{0};
    std::thread thread;
    void start() {
        thread = std::thread([this] {
            tt::demo::DemoOptions o;
            o.seed = 42;
            o.requests = 0; // until stopped
            o.speed = 0.0;
            o.samples = 256;
            tt::demo::Simulator sim(o);
            (void)sim.publish_session_meta();
            while (!stop.load()) {
                if (sim.step() != TTRC_OK) break;
                ++steps;
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
        });
    }
    void finish() {
        stop.store(true);
        if (thread.joinable()) thread.join();
    }
};

void test_live_binary(const std::string& bin) {
    std::printf("\n-- tensortrace in a pseudo-terminal --\n");
    if (bin.empty() || access(bin.c_str(), X_OK) != 0) {
        CHECK(false, "tensortrace binary given on the command line: '" + bin + "'");
        return;
    }
    // Argument validation and the no-terminal path need no pty.
    {
        auto run_plain = [&](const std::vector<std::string>& args) {
            std::vector<std::string> argv_s = {bin};
            argv_s.insert(argv_s.end(), args.begin(), args.end());
            std::vector<char*> argv;
            for (auto& a : argv_s) argv.push_back(a.data());
            argv.push_back(nullptr);
            std::fflush(nullptr);
            const pid_t pid = fork();
            if (pid == 0) {
                const int devnull = open("/dev/null", O_RDWR);
                dup2(devnull, 0);
                dup2(devnull, 1);
                dup2(devnull, 2);
                execv(bin.c_str(), argv.data());
                _exit(127);
            }
            int status = 0;
            waitpid(pid, &status, 0);
            return WIFEXITED(status) ? WEXITSTATUS(status) : 1000 + WTERMSIG(status);
        };
        CHECK(run_plain({"--help"}) == 0, "--help exits 0");
        CHECK(run_plain({"--version"}) == 0, "--version exits 0");
        CHECK(run_plain({"--hz", "0"}) == 2 && run_plain({"--hz", "abc"}) == 2 && run_plain({"--hz"}) == 2,
              "invalid --hz exits 2");
        CHECK(run_plain({"--session", "/bad name"}) == 2 && run_plain({"--bogus"}) == 2, "invalid arguments exit 2");
        CHECK(run_plain({"--session", "/tt_none"}) == 1, "without a terminal the TUI exits 1 instead of hanging");
    }

    const std::string name = unique_name("tuipty");
    auto cfg = make<ttrc_session_config>();
    cfg.capacity = 1u << 13;
    cfg.shm_name = name.c_str();
    if (ttrc_session_open(&cfg) != TTRC_OK) {
        CHECK(false, "open a ring for the live TUI");
        return;
    }
    Publisher pub;
    pub.start();
    const int attach_ms = 60'000; // sanitizer builds start slowly
    auto attached = [](Child& c) {
        return [&c] { return has(c.tail, "\x1b[?1049h") && has(c.tail, "ATTACHED") && has(c.tail, "TOPOLOGY"); };
    };

    // Run 1: attach at 120x40, live redraws without input, resize to 80x24, help, q.
    {
        Child c;
        CHECK(spawn_pty(bin, {"--session", name}, 120, 40, &c), "spawn tensortrace in a 120x40 pty");
        const bool up = wait_for(&c, attached(c), attach_ms);
        CHECK(up, "the TUI enters the alternate screen and attaches to the ring");
        if (up) {
            wait_for(&c, [&] { return last_token(c.tail) >= 0; }, 5000);
            const long t1 = last_token(c.tail);
            const uint64_t bytes1 = c.total;
            wait_for(&c, [] { return false; }, 1500); // no input at all
            const long t2 = last_token(c.tail);
            const std::string partial = partial_frame_note(c.tail);
            if (!partial.empty()) {
                std::printf("    note: the stream ended inside a frame, newest \"tok\" text: %s\n", partial.c_str());
            }
            CHECK(c.total > bytes1 && t1 >= 0 && t2 > t1,
                  "redraws without input while packets arrive (H1): tok " + std::to_string(t1) + " -> " + std::to_string(t2));
            const std::string frame = c.tail.substr(c.tail.size() > 200000 ? c.tail.size() - 200000 : 0);
            CHECK(has(frame, "STREAM") && has(frame, "FLAME") && has(frame, "ANOMALIES"), "all six panels at 120x40");

            struct winsize ws {};
            ws.ws_col = 80;
            ws.ws_row = 24;
            const size_t mark = c.tail.size();
            ioctl(c.fd, TIOCSWINSZ, &ws); // the kernel sends SIGWINCH to the TUI
            const bool compact = wait_for(&c, [&] {
                return c.tail.size() > mark && c.tail.find("1 TOPOLOGY", mark > c.tail.size() ? 0 : mark) != std::string::npos;
            }, 10000);
            CHECK(compact, "resized to 80x24: one panel with the tab strip");

            const size_t mark2 = c.tail.size();
            (void)!write(c.fd, "?", 1);
            const bool help = wait_for(&c, [&] { return c.tail.find("HELP", mark2) != std::string::npos; }, 10000);
            CHECK(help, "? opens the help overlay");
            (void)!write(c.fd, "q", 1);
            const bool gone = wait_exit(&c, 20000);
            CHECK(gone && exit_code(c) == 0, "q exits with status 0 (got " + std::to_string(exit_code(c)) + ")");
            CHECK(restored_after_last_frame(c.tail), "q leaves the alternate screen (terminal restored)");
            CHECK(has(c.tail, "packets read"), "exit summary printed after the restore");
            CHECK(no_sanitizer_report(c.tail), "no sanitizer report from the TUI");
        }
        kill_child(&c);
    }
    // Runs 2-4: SIGTERM, Ctrl+C through the line discipline (SIGINT), SIGHUP.
    struct SigCase {
        const char* what;
        int sig;      // sent with kill(); 0 = write Ctrl+C to the terminal
        int expected; // exit status
    };
    for (const SigCase& sc : {SigCase{"SIGTERM", SIGTERM, 128 + SIGTERM}, SigCase{"Ctrl+C", 0, 128 + SIGINT},
                              SigCase{"SIGHUP", SIGHUP, 128 + SIGHUP}}) {
        Child c;
        CHECK(spawn_pty(bin, {"--session", name, "--hz", "30"}, 100, 30, &c), std::string("spawn for ") + sc.what);
        const bool up = wait_for(&c, attached(c), attach_ms);
        CHECK(up, std::string("attached before ") + sc.what);
        if (up) {
            if (sc.sig == 0) {
                (void)!write(c.fd, "\x03", 1);
            } else {
                kill(c.pid, sc.sig);
            }
            const bool gone = wait_exit(&c, 20000);
            CHECK(gone && exit_code(c) == sc.expected, std::string(sc.what) + " exits with " + std::to_string(sc.expected) +
                                                           " (got " + std::to_string(exit_code(c)) + ")");
            CHECK(restored_after_last_frame(c.tail), std::string(sc.what) + " restores the terminal");
            CHECK(no_sanitizer_report(c.tail), std::string("no sanitizer report after ") + sc.what);
        }
        kill_child(&c);
    }
    pub.finish();
    CHECK(pub.steps.load() > 0, "the background producer published while the TUI was attached");
    CHECK(ttrc_session_close() == TTRC_OK, "close the live ring");
    shm_unlink(name.c_str());
}

// ---- tensortrace record / replay (P3.2) --------------------------------------------------------------
// Runs the binary without a terminal; stdout and stderr go to *out. Returns the exit code.
int run_captured(const std::string& bin, const std::vector<std::string>& args, std::string* out = nullptr) {
    std::vector<std::string> argv_s = {bin};
    argv_s.insert(argv_s.end(), args.begin(), args.end());
    std::vector<char*> argv;
    for (auto& a : argv_s) argv.push_back(a.data());
    argv.push_back(nullptr);
    int fds[2];
    if (pipe2(fds, O_CLOEXEC) != 0) return -1;
    std::fflush(nullptr);
    const pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) { // only async-signal-safe calls until exec
        const int devnull = open("/dev/null", O_RDONLY);
        dup2(devnull, 0);
        dup2(fds[1], 1);
        dup2(fds[1], 2);
        execv(bin.c_str(), argv.data());
        _exit(127);
    }
    close(fds[1]);
    std::string o;
    char buf[4096];
    for (;;) {
        const ssize_t n = read(fds[0], buf, sizeof buf);
        if (n > 0) o.append(buf, size_t(n));
        else if (n < 0 && errno == EINTR) continue;
        else break;
    }
    close(fds[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    if (out) *out = o;
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1000 + WTERMSIG(status);
}

std::string read_file(const std::string& path) {
    std::string out;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return out;
    char buf[65536];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
    std::fclose(f);
    return out;
}

bool write_file(const std::string& path, const std::string& bytes) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    return std::fclose(f) == 0 && ok;
}

// Every packet of a .ttrc file; *end is its final status.
std::vector<tt::PacketPayload> read_ttrc(const std::string& path, tt::TtrcStatus* end, tt::RunManifest* m = nullptr) {
    std::vector<tt::PacketPayload> out;
    tt::TtrcReader r;
    *end = tt::TtrcStatus::IoError;
    if (!r.open(path)) return out;
    if (m) *m = r.manifest();
    tt::PacketPayload p{};
    for (;;) {
        const tt::TtrcStatus s = r.next(p);
        if (s != tt::TtrcStatus::Ok) {
            *end = s;
            return out;
        }
        out.push_back(p);
    }
}

// The files of a directory with this suffix.
std::vector<std::string> files_in(const std::string& dir, const std::string& suffix) {
    std::vector<std::string> out;
    DIR* d = opendir(dir.c_str());
    if (d == nullptr) return out;
    while (const dirent* e = readdir(d)) {
        const std::string n = e->d_name;
        if (n.size() > suffix.size() && n.compare(n.size() - suffix.size(), suffix.size(), suffix) == 0) {
            out.push_back(dir + "/" + n);
        }
    }
    closedir(d);
    return out;
}

size_t count_lines(const std::string& text) { return size_t(std::count(text.begin(), text.end(), '\n')); }

// The pty output received after `mark` (a Child::total value), even when the tail was trimmed.
std::string since(const Child& c, uint64_t mark) {
    const uint64_t n = c.total - mark;
    return n >= c.tail.size() ? c.tail : c.tail.substr(c.tail.size() - size_t(n));
}

// Pumps the pty for `ms` milliseconds.
void settle(Child* c, int ms) {
    const uint64_t until = tt::monotonic_ns() + uint64_t(ms) * 1'000'000ull;
    while (tt::monotonic_ns() < until) pump(c, 10);
}

void test_record_replay(const std::string& bin) {
    std::printf("\n-- tensortrace record / replay (P3.2) --\n");
    if (bin.empty() || access(bin.c_str(), X_OK) != 0) {
        CHECK(false, "tensortrace binary for record / replay");
        return;
    }
    char dirbuf[96];
    std::snprintf(dirbuf, sizeof dirbuf, "/dev/shm/tensortrace-rr-test-%d", int(getpid()));
    const std::string dir = dirbuf;
    CHECK(mkdir(dir.c_str(), 0700) == 0, "private test directory on tmpfs");
    const std::string run = dir + "/run.ttrc";
    const int attach_ms = 60'000; // sanitizer builds start slowly
    std::string out;

    // ---- arguments ----
    CHECK(run_captured(bin, {"record"}, &out) == 2 && has(out, "-o FILE is required"), "record without -o exits 2");
    CHECK(run_captured(bin, {"record", "-o"}, &out) == 2 && has(out, "needs a value"), "record -o without a value exits 2");
    CHECK(run_captured(bin, {"record", "-o", run, "--duration", "0"}) == 2 &&
              run_captured(bin, {"record", "-o", run, "--duration", "abc"}) == 2 &&
              run_captured(bin, {"record", "-o", run, "--max-packets", "0"}) == 2 &&
              run_captured(bin, {"record", "-o", run, "--session", "/bad name"}) == 2 &&
              run_captured(bin, {"record", "-o", run, "--bogus"}) == 2,
          "invalid record arguments exit 2");
    CHECK(access(run.c_str(), F_OK) != 0, "invalid arguments create no file");
    CHECK(run_captured(bin, {"record", "--help"}, &out) == 0 && has(out, "usage: tensortrace record"), "record --help exits 0");
    CHECK(run_captured(bin, {"replay"}, &out) == 2 && has(out, "FILE is required") &&
              run_captured(bin, {"replay", "a.ttrc", "b.ttrc"}) == 2 && run_captured(bin, {"replay", "--speed", "100", "a"}) == 2 &&
              run_captured(bin, {"replay", "--speed", "0.001", "a"}) == 2 && run_captured(bin, {"replay", "a", "--speed"}) == 2 &&
              run_captured(bin, {"replay", "a", "--hz", "0"}) == 2 && run_captured(bin, {"replay", "a", "--bogus"}) == 2,
          "invalid replay arguments exit 2");
    CHECK(run_captured(bin, {"replay", "--help"}, &out) == 0 && has(out, "usage: tensortrace replay"), "replay --help exits 0");
    CHECK(run_captured(bin, {"--help"}, &out) == 0 && has(out, "tensortrace record -o FILE") && has(out, "tensortrace replay FILE"),
          "the top-level help names record and replay");
    CHECK(run_captured(bin, {"replay", dir + "/missing.ttrc"}, &out) == 1 && has(out, "cannot open"),
          "replay of a missing file exits 1 before the TUI");
    const std::string garbage = dir + "/garbage.ttrc";
    CHECK(write_file(garbage, "hello, this is not a recording\n") && run_captured(bin, {"replay", garbage}, &out) == 1 &&
              has(out, "not a .ttrc file (bad magic)"),
          "replay of a file that is not .ttrc exits 1 (bad magic)");

    // ---- no producer: a valid empty recording ----
    const std::string none = unique_name("none");
    const int rc_empty = run_captured(bin, {"record", "--session", none, "-o", run, "--duration", "0.3"}, &out);
    tt::TtrcStatus end = tt::TtrcStatus::IoError;
    tt::RunManifest m;
    const auto empty = read_ttrc(run, &end, &m);
    CHECK(rc_empty == 0 && has(out, "no session was attached") && empty.empty() && end == tt::TtrcStatus::End &&
              m.session == none && !m.hostname.empty(),
          "record --duration without a producer writes a valid empty file (session + host in the manifest)");
    struct stat st {};
    CHECK(stat(run.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600, "the recording is created 0600");
    CHECK(run_captured(bin, {"record", "--session", none, "-o", run, "--duration", "0.1"}, &out) == 1 &&
              has(out, "exists (use --force"),
          "an existing file is not replaced without --force");
    CHECK(run_captured(bin, {"record", "--session", none, "-o", run, "--duration", "0.1", "--force", "-q"}, &out) == 0 &&
              out.empty(),
          "--force replaces it; -q prints nothing");
    CHECK(run_captured(bin, {"replay", run}, &out) == 1 && has(out, "needs a terminal"),
          "replay of a valid file without a terminal exits 1");
    CHECK(run_captured(bin, {"record", "--session", none, "-o", dir + "/missing/run.ttrc", "--duration", "0.1"}, &out) == 1,
          "an output directory that does not exist: exit 1");
    std::remove(run.c_str());

    // ---- a whole demo session, compared with an independent reader ----
    const std::string name = unique_name("rec");
    auto cfg = make<ttrc_session_config>();
    cfg.capacity = 1u << 13;
    cfg.shm_name = name.c_str();
    if (ttrc_session_open(&cfg) != TTRC_OK) {
        CHECK(false, "open a ring to record");
        return;
    }
    std::vector<tt::PacketPayload> published;
    {
        tt::demo::Simulator sim(demo_options(6));
        Feed feed(name);
        bool ok = feed.attach() && sim.publish_session_meta() == TTRC_OK;
        Child rec;
        ok = ok && spawn_pty(bin, {"record", "--session", name, "-o", run, "--json"}, 120, 40, &rec);
        const bool recording = ok && wait_for(&rec, [&] { return has(rec.tail, "recording " + name); }, attach_ms);
        CHECK(recording, "record attaches to the live session");
        while (recording && !sim.finished()) {
            if (sim.step() != TTRC_OK) break;
            feed.drain(nullptr);
        }
        CHECK(ttrc_session_close() == TTRC_OK, "the producer closes its session");
        feed.drain(nullptr);
        shm_unlink(name.c_str());
        published = feed.all;
        const bool done = recording && wait_exit(&rec, attach_ms);
        const std::string n = std::to_string(published.size());
        CHECK(done && exit_code(rec) == 0, "record exits 0 once the session is closed (got " + std::to_string(exit_code(rec)) + ")");
        CHECK(has(rec.tail, "\"stopped\":\"closed\"") && has(rec.tail, "\"packets\":" + n + ",") &&
                  has(rec.tail, "\"dropped\":0") && has(rec.tail, "\"corrupt\":0") && has(rec.tail, "\"ok\":true"),
              "--json summary: stopped closed, " + n + " packets, 0 dropped, 0 corrupt");
        CHECK(no_sanitizer_report(rec.tail), "no sanitizer report from record");
        kill_child(&rec);
    }
    tt::RunManifest fm;
    const std::vector<tt::PacketPayload> recorded = read_ttrc(run, &end, &fm);
    bool identical = end == tt::TtrcStatus::End && recorded.size() == published.size() && published.size() > 500;
    for (size_t i = 0; identical && i < recorded.size(); ++i) {
        identical = std::memcmp(&recorded[i], &published[i], sizeof recorded[i]) == 0;
    }
    CHECK(identical, "the file holds every packet, byte-identical to an independent reader (" +
                         std::to_string(published.size()) + " packets)");
    tt::RunManifest want;
    for (const auto& p : published) tt::manifest_merge_session_meta(want, p);
    CHECK(fm.session == name && !fm.hostname.empty() && !fm.model_id.empty() && fm.model_id == want.model_id &&
              fm.n_layers == want.n_layers && fm.has_seed && fm.seed == want.seed && fm.backend == want.backend,
          "the manifest carries the session, the host and the producer's SessionMeta");

    // ---- SIGINT while recording a running producer ----
    {
        const std::string name2 = unique_name("recsig");
        const std::string run2 = dir + "/sigint.ttrc";
        cfg.shm_name = name2.c_str();
        if (ttrc_session_open(&cfg) == TTRC_OK) {
            Child c;
            const bool spawned = spawn_pty(bin, {"record", "--session", name2, "-o", run2, "--json"}, 120, 40, &c);
            const bool up = spawned && wait_for(&c, [&] { return has(c.tail, "recording " + name2); }, attach_ms);
            Publisher pub; // starts once record is attached: the ring cannot wrap before it is read
            if (up) pub.start();
            while (up && pub.steps.load() < 4) pump(&c, 10);
            if (up) kill(c.pid, SIGINT);
            const bool gone = up && wait_exit(&c, 30'000);
            CHECK(gone && exit_code(c) == 0 && has(c.tail, "\"stopped\":\"signal\"") && has(c.tail, "\"ok\":true"),
                  "SIGINT stops record cleanly: exit 0, \"stopped\":\"signal\"");
            pub.finish();
            const auto got = read_ttrc(run2, &end);
            CHECK(!got.empty() && end == tt::TtrcStatus::End && got.front().packet_type == TTRC_PKT_SESSION_META,
                  "the interrupted recording ends on a whole record and starts with SessionMeta (" +
                      std::to_string(got.size()) + " packets)");
            CHECK(no_sanitizer_report(c.tail), "no sanitizer report after SIGINT");
            kill_child(&c);
            ttrc_session_close();
            shm_unlink(name2.c_str());
        } else {
            CHECK(false, "open a ring for the SIGINT case");
        }
        std::remove(run2.c_str());
    }

    // ---- replay in a pseudo-terminal: paused start, token steps, speed, play to the end ----
    const std::string n = std::to_string(recorded.size());
    uint64_t last = 0; // the status bar shows the last TokenBoundary's token
    for (const auto& p : recorded) {
        if (p.packet_type == TTRC_PKT_TOKEN_BOUNDARY) last = std::max<uint64_t>(last, p.token_index);
    }
    const std::string exports = dir + "/exports";
    mkdir(exports.c_str(), 0700);
    {
        Child c;
        CHECK(spawn_pty(bin, {"replay", run, "--paused", "--export-dir", exports}, 120, 40, &c),
              "spawn tensortrace replay --paused in a 120x40 pty");
        const bool up = wait_for(
            &c, [&] { return has(c.tail, "\x1b[?1049h") && has(c.tail, "REPLAY PAUSED") && has(c.tail, "TOPOLOGY"); },
            attach_ms);
        CHECK(up, "replay opens the six panels, paused");
        if (up) {
            settle(&c, 300);
            CHECK(last_token(c.tail) == -1, "paused at the start: nothing is played");
            (void)!write(c.fd, "e", 1); // export what the replay plays
            CHECK(wait_for(&c, [&] { return has(c.tail, "\u25cf JSONL"); }, 20'000),
                  "e starts a JSONL export of the replay (\u25cf JSONL in the status bar)");
            (void)!write(c.fd, "\x1b[C", 3);
            const bool t0 = wait_for(&c, [&] { return last_token(c.tail) == 0; }, 20'000);
            settle(&c, 300);
            CHECK(t0 && last_token(c.tail) == 0, "Right plays the first token (the prefill) and pauses again");
            (void)!write(c.fd, "\x1b[C", 3);
            const bool t1 = wait_for(&c, [&] { return last_token(c.tail) == 1; }, 20'000);
            settle(&c, 300);
            CHECK(t1 && last_token(c.tail) == 1, "the next Right plays exactly token 1");
            (void)!write(c.fd, ">", 1);
            CHECK(wait_for(&c, [&] { return has(c.tail, "speed \u00d72"); }, 20'000), "> doubles the speed (x2 shown)");
            (void)!write(c.fd, "P", 1);
            const bool ended = wait_for(&c, [&] { return has(c.tail, "REPLAY ENDED"); }, 60'000);
            settle(&c, 200);
            CHECK(ended && last_token(c.tail) == long(last),
                  "P plays to the end: ENDED at the last token (" + std::to_string(last) + ")");
            (void)!write(c.fd, "?", 1);
            CHECK(wait_for(&c, [&] { return has(c.tail, "restart from the first"); }, 20'000),
                  "? lists the replay keys during a replay");
            (void)!write(c.fd, "?", 1);
            (void)!write(c.fd, "e", 1);
            settle(&c, 400);
            const uint64_t mark = c.total;
            settle(&c, 1200); // the idle redraw (every 500 ms) sends whole frames
            const std::string after = since(c, mark);
            CHECK(has(after, "REPLAY ENDED") && !has(after, "\u25cf JSONL"), "e closes the export (\u25cf JSONL is gone)");
            (void)!write(c.fd, "r", 1);
            CHECK(wait_for(&c, [&] { return has(c.tail, "restarted from the first record"); }, 20'000),
                  "r restarts from the first record");
            settle(&c, 300);
            (void)!write(c.fd, "q", 1);
            const bool gone = wait_exit(&c, 20'000);
            CHECK(gone && exit_code(c) == 0, "q exits 0 (got " + std::to_string(exit_code(c)) + ")");
            CHECK(restored_after_last_frame(c.tail), "the terminal is restored");
            CHECK(has(c.tail, "replay of " + run + ": " + n + " of " + n + " packets (complete)"),
                  "exit summary: " + n + " of " + n + " packets (complete)");
            CHECK(has(c.tail, "export JSONL: " + exports + "/tensortrace") && has(c.tail, ".jsonl (" + n + " packets)"),
                  "exit summary: the JSONL export with all " + n + " packets");
            const std::vector<std::string> jsonl = files_in(exports, ".jsonl");
            const std::string text = jsonl.size() == 1 ? read_file(jsonl[0]) : std::string();
            CHECK(jsonl.size() == 1 && count_lines(text) == recorded.size() + 1 && has(text, "\"session\":\"" + name + "\""),
                  "the JSONL export holds the recording's manifest line and all " + n + " packets");
            for (const std::string& f : jsonl) std::remove(f.c_str());
            CHECK(no_sanitizer_report(c.tail), "no sanitizer report from replay");
        }
        kill_child(&c);
    }
    rmdir(exports.c_str());

    // ---- a damaged record: the intact part plays, the status bar says where it broke ----
    {
        std::string bytes = read_file(run);
        const std::string damaged = dir + "/damaged.ttrc";
        const size_t data = bytes.size() - recorded.size() * tt::kTtrcRecordBytes;
        const bool made = recorded.size() > 60 && data < bytes.size();
        if (made) bytes[data + 49 * tt::kTtrcRecordBytes + 8 + 100] ^= 0x5a; // record 50's payload
        Child c;
        const bool spawned = made && write_file(damaged, bytes) && spawn_pty(bin, {"replay", damaged, "--speed", "0"}, 200, 50, &c);
        const bool err = spawned && wait_for(&c, [&] { return has(c.tail, "REPLAY ERROR") && has(c.tail, "CRC-32 mismatch"); },
                                             attach_ms);
        CHECK(err, "a damaged record: ERROR and the CRC mismatch in the status bar");
        if (err) {
            (void)!write(c.fd, "P", 1);
            CHECK(wait_for(&c, [&] { return has(c.tail, "the file is damaged here"); }, 20'000),
                  "P after the damage explains why nothing more plays");
            (void)!write(c.fd, "q", 1);
            const bool gone = wait_exit(&c, 20'000);
            CHECK(gone && exit_code(c) == 0 && has(c.tail, "49 of " + n + " packets") &&
                      has(c.tail, "replay stopped early: record 50 at byte"),
                  "q exits 0; the summary counts the 49 intact packets and names record 50");
            CHECK(no_sanitizer_report(c.tail), "no sanitizer report from the damaged replay");
        }
        kill_child(&c);
        std::remove(damaged.c_str());
    }
    std::remove(run.c_str());
    std::remove(garbage.c_str());
    CHECK(rmdir(dir.c_str()) == 0, "test directory removed (nothing left behind)");
}

// scripts/run_demo.sh end to end: producer + TUI from one build tree, q, then cleanup.
void test_run_demo_script(const std::string& script, const std::string& preset) {
    std::printf("\n-- scripts/run_demo.sh in a pseudo-terminal (preset %s) --\n", preset.c_str());
    Child c;
    const bool spawned = spawn_pty_argv("/bin/bash", {"bash", script, "--tokens-per-s", "25"},
                                        {"TENSORTRACE_PRESET=" + preset}, 120, 40, &c);
    CHECK(spawned, "spawn run_demo.sh in a 120x40 pty");
    if (!spawned) return;
    const std::string ring = "/dev/shm/tt_demo_" + std::to_string(c.pid);
    const bool up = wait_for(&c, [&] {
        return has(c.tail, "ATTACHED") && has(c.tail, "tensortrace-demo/sim-16L") && has(c.tail, "TOPOLOGY");
    }, 60'000);
    CHECK(up, "the demo producer starts and the TUI attaches to its ring");
    CHECK(access(ring.c_str(), F_OK) == 0, "the demo ring " + ring + " exists while running");
    if (up) {
        wait_for(&c, [&] { return last_token(c.tail) >= 3; }, 20'000);
        CHECK(last_token(c.tail) >= 3, "tokens advance (" + std::to_string(last_token(c.tail)) + ")");
        (void)!write(c.fd, "q", 1);
        const bool gone = wait_exit(&c, 30'000);
        CHECK(gone && exit_code(c) == 0, "q ends the demo with status 0 (got " + std::to_string(exit_code(c)) + ")");
        CHECK(restored_after_last_frame(c.tail), "the terminal is restored");
        CHECK(no_sanitizer_report(c.tail), "no sanitizer report from the demo or the TUI");
    }
    kill_child(&c);
    CHECK(access(ring.c_str(), F_OK) != 0, "the producer is stopped and its ring removed");
}

// ---- the unified command line (P4.1) ---------------------------------------------------------------
// Starts a program without a terminal (stdin, stdout and stderr on /dev/null).
pid_t spawn_quiet(const std::string& path, std::vector<std::string> argv_s) {
    std::vector<char*> argv;
    for (auto& a : argv_s) argv.push_back(a.data());
    argv.push_back(nullptr);
    std::fflush(nullptr);
    const pid_t pid = fork();
    if (pid == 0) { // only async-signal-safe calls until exec
        const int devnull = open("/dev/null", O_RDWR);
        dup2(devnull, 0);
        dup2(devnull, 1);
        dup2(devnull, 2);
        execv(path.c_str(), argv.data());
        _exit(127);
    }
    return pid;
}

// The whitespace-separated fields of `tensortrace list`'s row for `name` (empty: not listed).
std::vector<std::string> list_fields(const std::string& bin, const std::string& name) {
    std::string out;
    if (run_captured(bin, {"list"}, &out) != 0) return {};
    size_t at = 0;
    while (at < out.size()) {
        size_t nl = out.find('\n', at);
        if (nl == std::string::npos) nl = out.size();
        const std::string line = out.substr(at, nl - at);
        at = nl + 1;
        if (line.rfind(name + " ", 0) != 0) continue;
        std::vector<std::string> f;
        size_t i = 0;
        while (i < line.size()) {
            while (i < line.size() && line[i] == ' ') ++i;
            const size_t b = i;
            while (i < line.size() && line[i] != ' ') ++i;
            if (i > b) f.push_back(line.substr(b, i - b));
        }
        return f;
    }
    return {};
}

std::string list_state(const std::string& bin, const std::string& name) {
    const auto f = list_fields(bin, name);
    return f.size() >= 3 ? f[1] : std::string();
}

pid_t list_pid(const std::string& bin, const std::string& name) {
    const auto f = list_fields(bin, name);
    return f.size() >= 3 ? pid_t(std::atol(f[2].c_str())) : pid_t(-1);
}

bool ring_exists(const std::string& name) { return access(("/dev/shm" + name).c_str(), F_OK) == 0; }

// Polls `pred` every 20 ms for up to timeout_ms.
bool poll_until(const std::function<bool()>& pred, int timeout_ms) {
    for (int waited = 0; waited < timeout_ms; waited += 20) {
        if (pred()) return true;
        usleep(20'000);
    }
    return pred();
}

// "... N packets published" in the demo producer's output, or -1.
long published_count(const std::string& out) {
    const size_t at = out.rfind(" packets published");
    if (at == std::string::npos) return -1;
    size_t b = at;
    while (b > 0 && out[b - 1] >= '0' && out[b - 1] <= '9') --b;
    return b == at ? -1 : std::atol(out.substr(b, at - b).c_str());
}

void test_cli(const std::string& bin) {
    std::printf("\n-- the unified command line (P4.1) --\n");
    if (bin.empty() || access(bin.c_str(), X_OK) != 0) {
        CHECK(false, "tensortrace binary for the command line tests");
        return;
    }
    const std::string demo_bin = bin.substr(0, bin.rfind('/') + 1) + "tensortrace_demo";
    std::string out, out2;

    // ---- the command table, help and version ----
    CHECK(run_captured(bin, {"--help"}, &out) == 0 && has(out, "tensortrace [attach] [options]") &&
              has(out, "tensortrace list [--json]") && has(out, "tensortrace demo [...]") &&
              has(out, "tensortrace help [COMMAND]") && has(out, "attach options:") && has(out, "exit codes:"),
          "--help lists every command, the attach options and the exit codes");
    CHECK(run_captured(bin, {"help"}, &out2) == 0 && out2 == out, "help prints the same as --help");
    CHECK(run_captured(bin, {"attach", "--help"}, &out2) == 0 && out2 == out, "attach --help = --help (the default command)");
    for (const char* c : {"list", "record", "replay", "diff", "export", "demo"}) {
        const int rc = run_captured(bin, {c, "--help"}, &out);
        CHECK(rc == 0 && has(out, std::string("usage: tensortrace ") + c), std::string(c) + " --help exits 0 with its usage");
        CHECK(run_captured(bin, {"help", c}, &out2) == 0 && out2 == out, std::string("help ") + c + " = " + c + " --help");
    }
    CHECK(run_captured(bin, {"--version"}, &out) == 0 && has(out, "tensortrace " + std::string(tt::library_version())),
          "--version prints the version");

    // ---- strict validation: every missing, invalid or unknown argument exits 2 with a reason ----
    struct Bad {
        std::vector<std::string> args;
        std::string message;
    };
    const std::vector<Bad> bad = {
        {{"bogus"}, "unknown command 'bogus'"},
        {{""}, "unknown command ''"},
        {{"help", "bogus"}, "unknown command 'bogus'"},
        {{"help", "list", "demo"}, "one COMMAND at most"},
        {{"--bogus"}, "unknown argument '--bogus'"},
        {{"attach", "--bogus"}, "unknown argument '--bogus'"},
        {{"attach", "--session"}, "--session needs a value"},
        {{"attach", "--session", "/bad name"}, "invalid --session"},
        {{"attach", "--hz", "0"}, "--hz must be"},
        {{"attach", "--anomaly-z"}, "--anomaly-z needs a value"},
        {{"list", "--bogus"}, "unknown argument '--bogus'"},
        {{"list", "extra"}, "unknown argument 'extra'"},
        {{"record"}, "-o FILE is required"},
        {{"replay"}, "FILE is required"},
        {{"diff", "a.ttrc"}, "two .ttrc files are needed"},
        {{"export"}, "FILE is required"},
        {{"demo", "--seed"}, "--seed needs a value"},
        {{"demo", "--name"}, "--name needs a value"},
        {{"demo", "--name", "/bad name"}, "invalid --name"},
        {{"demo", "--bogus"}, "unknown argument '--bogus'"},
        {{"demo", "--hz", "100"}, "--hz must be"},
        {{"demo", "--headless", "--hz", "5"}, "need the TUI"},
        {{"demo", "--headless", "--seed", "x"}, "invalid value for --seed"}, // the producer's own check
    };
    for (const Bad& b : bad) {
        const int rc = run_captured(bin, b.args, &out);
        std::string shown;
        for (const std::string& a : b.args) shown += " '" + a + "'";
        CHECK(rc == 2 && has(out, b.message),
              "tensortrace" + shown + " exits 2: " + b.message + " (got " + std::to_string(rc) + ")");
    }
    CHECK(run_captured(bin, {"demo"}, &out) == 1 && has(out, "needs a terminal") && has(out, "--headless"),
          "demo without a terminal exits 1 before starting a producer and points to --headless");

    // ---- list: a live producer, the same ring after SIGKILL (stale), JSON, then gone ----
    CHECK(run_captured(bin, {"list", "--json"}, &out) == 0 && tt::json_is_valid(out), "list --json is valid JSON");
    const std::string name = unique_name("cli_list");
    const pid_t prod = spawn_quiet(demo_bin, {demo_bin, "--name", name, "--tokens-per-s", "50", "--quiet"});
    CHECK(prod > 0, "start a demo producer on " + name);
    const bool live = prod > 0 && poll_until([&] { return list_state(bin, name) == "live"; }, 60'000);
    CHECK(live && list_pid(bin, name) == prod, "list shows the ring as live with the producer's pid");
    CHECK(run_captured(bin, {"list", "--json"}, &out) == 0 && tt::json_is_valid(out) &&
              has(out, "{\"name\":\"" + name + "\",\"state\":\"live\",\"producer_pid\":" + std::to_string(prod) +
                           ",\"writer_alive\":true,"),
          "list --json: the live ring with its pid");
    if (prod > 0) {
        kill(prod, SIGKILL);
        int st = 0;
        waitpid(prod, &st, 0);
    }
    const auto stale = list_fields(bin, name);
    std::string stale_line;
    for (const std::string& f : stale) stale_line += f + " ";
    CHECK(stale.size() >= 3 && stale[1] == "stale" && has(stale_line, "the producer is gone"),
          "after SIGKILL the ring is listed as stale: " + stale_line);
    CHECK(run_captured(bin, {"list", "--json"}, &out) == 0 &&
              has(out, "{\"name\":\"" + name + "\",\"state\":\"stale\"") && has(out, "\"writer_alive\":false"),
          "list --json: stale, writer not alive");
    shm_unlink(name.c_str());
    CHECK(list_fields(bin, name).empty(), "an unlinked ring is no longer listed");
}

// tensortrace demo: the producer and the TUI in one command.
void test_demo_command(const std::string& bin) {
    std::printf("\n-- tensortrace demo (P4.1) --\n");
    if (bin.empty() || access(bin.c_str(), X_OK) != 0) {
        CHECK(false, "tensortrace binary for demo");
        return;
    }
    const std::string demo_bin = bin.substr(0, bin.rfind('/') + 1) + "tensortrace_demo";
    const int attach_ms = 60'000; // sanitizer builds start slowly

    // ---- q at 80x24 ----
    {
        Child c;
        const bool spawned = spawn_pty(bin, {"demo", "--tokens-per-s", "25"}, 80, 24, &c);
        CHECK(spawned, "spawn tensortrace demo in an 80x24 pty");
        if (spawned) {
            const std::string ring = "/tt_demo_" + std::to_string(c.pid);
            const bool up = wait_for(&c, [&] {
                return has(c.tail, "ATTACHED") && has(c.tail, "TOPOLOGY") && has(c.tail, "FLAME");
            }, attach_ms);
            CHECK(up, "the producer starts and the TUI attaches to its ring at 80x24");
            const pid_t producer = list_pid(bin, ring);
            CHECK(list_state(bin, ring) == "live" && producer > 0 && producer != c.pid,
                  "list shows " + ring + " as live, written by a separate producer process");
            if (up) {
                wait_for(&c, [&] { return last_token(c.tail) >= 3; }, 20'000);
                CHECK(last_token(c.tail) >= 3, "tokens advance (" + std::to_string(last_token(c.tail)) + ")");
                (void)!write(c.fd, "q", 1);
                const bool gone = wait_exit(&c, 30'000);
                CHECK(gone && exit_code(c) == 0, "q ends the demo with status 0 (got " + std::to_string(exit_code(c)) + ")");
                CHECK(restored_after_last_frame(c.tail), "the terminal is restored");
                CHECK(no_sanitizer_report(c.tail), "no sanitizer report from the demo or the TUI");
            }
            kill_child(&c);
            CHECK(!ring_exists(ring), "the ring is removed");
            CHECK(producer <= 0 || (kill(producer, 0) != 0 && errno == ESRCH), "the producer was stopped and reaped");
        }
    }

    // ---- SIGTERM: 128 + 15, the producer stopped, the ring removed ----
    {
        Child c;
        if (spawn_pty(bin, {"demo", "--tokens-per-s", "25"}, 120, 40, &c)) {
            const std::string ring = "/tt_demo_" + std::to_string(c.pid);
            const bool up = wait_for(&c, [&] { return has(c.tail, "ATTACHED"); }, attach_ms);
            const pid_t producer = list_pid(bin, ring);
            kill(c.pid, SIGTERM);
            const bool gone = wait_exit(&c, 30'000);
            CHECK(up && gone && exit_code(c) == 128 + SIGTERM,
                  "SIGTERM ends the demo with status 143 (got " + std::to_string(exit_code(c)) + ")");
            CHECK(restored_after_last_frame(c.tail), "the terminal is restored after SIGTERM");
            kill_child(&c);
            CHECK(!ring_exists(ring) && (producer <= 0 || kill(producer, 0) != 0),
                  "after SIGTERM the producer is stopped and its ring removed");
        }
    }

    // ---- SIGKILL of tensortrace demo: the kernel sends the producer SIGTERM (PDEATHSIG) ----
    {
        Child c;
        if (spawn_pty(bin, {"demo", "--tokens-per-s", "25"}, 120, 40, &c)) {
            const std::string ring = "/tt_demo_" + std::to_string(c.pid);
            const bool up = wait_for(&c, [&] { return has(c.tail, "ATTACHED"); }, attach_ms) && ring_exists(ring);
            kill_child(&c); // SIGKILL: no cleanup code of tensortrace runs
            CHECK(up && poll_until([&] { return !ring_exists(ring); }, 20'000),
                  "SIGKILL of tensortrace demo: the orphaned producer gets SIGTERM, closes and removes its ring");
        }
    }

    // ---- a ring name held by a live producer is refused before anything starts ----
    {
        const std::string name = unique_name("busy");
        const pid_t prod = spawn_quiet(demo_bin, {demo_bin, "--name", name, "--tokens-per-s", "50", "--quiet"});
        const bool live = prod > 0 && poll_until([&] { return list_state(bin, name) == "live"; }, attach_ms);
        Child c;
        const bool spawned = live && spawn_pty(bin, {"demo", "--name", name}, 120, 40, &c);
        const bool done = spawned && wait_exit(&c, 30'000);
        CHECK(done && exit_code(c) == 1 && has(c.tail, "is in use by a live producer (pid " + std::to_string(prod) + ")"),
              "demo --name of a live session exits 1 and names its producer");
        kill_child(&c);
        if (prod > 0) {
            kill(prod, SIGTERM);
            int st = 0;
            waitpid(prod, &st, 0);
        }
        CHECK(!ring_exists(name), "the other producer still owned its ring (removed on its own SIGTERM)");
    }

    // ---- a value the producer rejects: its message and exit 2, before the TUI starts ----
    {
        Child c;
        const bool done = spawn_pty(bin, {"demo", "--layers", "0"}, 120, 40, &c) && wait_exit(&c, attach_ms);
        CHECK(done && exit_code(c) == 2 && has(c.tail, "tensortrace_demo:") && has(c.tail, "before it created") &&
                  !has(c.tail, "TOPOLOGY") && !ring_exists("/tt_demo_" + std::to_string(c.pid)),
              "demo --layers 0: the producer's message, exit 2, no TUI and no ring");
        kill_child(&c);
    }

    // ---- --headless: only the producer, recorded by tensortrace record ----
    {
        char dirbuf[96];
        std::snprintf(dirbuf, sizeof dirbuf, "/dev/shm/tensortrace-demo-test-%d", int(getpid()));
        const std::string dir = dirbuf;
        CHECK(mkdir(dir.c_str(), 0700) == 0, "private test directory on tmpfs");
        const std::string run = dir + "/headless.ttrc";
        const std::string name = unique_name("headless");
        Child d;
        const bool spawned = spawn_pty(bin,
                                       {"demo", "--headless", "--name", name, "--requests", "1", "--decode-tokens", "30",
                                        "--tokens-per-s", "10", "--capacity", "8192"},
                                       120, 40, &d);
        const bool ring = spawned && wait_for(&d, [&] { return ring_exists(name); }, attach_ms);
        CHECK(ring, "demo --headless creates its ring " + name);
        Child r;
        const bool recording = ring && spawn_pty(bin, {"record", "--session", name, "-o", run, "--json"}, 120, 40, &r) &&
                               wait_for(&r, [&] { return has(r.tail, "recording " + name); }, attach_ms);
        CHECK(recording, "record attaches to the headless producer");
        const bool demo_done = spawned && wait_exit(&d, 60'000);
        const long published = published_count(d.tail);
        CHECK(demo_done && exit_code(d) == 0 && has(d.tail, "publishing to " + name) && published > 0,
              "demo --headless runs its request in the foreground and exits 0 (" + std::to_string(published) +
                  " packets published)");
        const bool rec_done = recording && wait_exit(&r, attach_ms);
        tt::TtrcStatus end = tt::TtrcStatus::IoError;
        tt::RunManifest m;
        const auto packets = read_ttrc(run, &end, &m);
        CHECK(rec_done && exit_code(r) == 0 && has(r.tail, "\"stopped\":\"closed\"") && has(r.tail, "\"dropped\":0"),
              "record stops when the producer closes its session, 0 dropped");
        CHECK(end == tt::TtrcStatus::End && long(packets.size()) == published && m.model_id == "tensortrace-demo/sim-16L",
              "the recording holds every published packet (" + std::to_string(packets.size()) + ")");
        CHECK(no_sanitizer_report(d.tail) && no_sanitizer_report(r.tail), "no sanitizer report from demo or record");
        kill_child(&d);
        kill_child(&r);
        std::remove(run.c_str());
        CHECK(rmdir(dir.c_str()) == 0 && !ring_exists(name), "nothing left behind");
    }
}

} // namespace

int main(int argc, char** argv) {
    std::printf("\n=== headless TUI tests ===\n");
    signal(SIGPIPE, SIG_IGN);
    test_layout_and_text();
    test_empty_session();

    const tt::demo::DemoOptions o = demo_options();
    // At speed 0 the layer times are the hook's own overhead plus scheduler noise, not simulated
    // time, so the adaptive latency check stays off here (test_anomaly covers it with fixed
    // times). Every adaptive value check runs with the TUI's thresholds, so the exact anomaly
    // count in test_demo_session also proves zero adaptive false positives on the demo's normal
    // variance and drift.
    tt::SessionLimits demo_limits = tui::view_limits();
    demo_limits.anomaly.checks &= ~uint32_t(TTRC_ANOM_LATENCY_SPIKE);
    tt::SessionState demo_state(demo_limits);
    const DemoResult r = run_demo(o, &demo_state);
    test_demo_session(demo_state, r, o);
    test_keys(demo_state);
    test_replay_keys(demo_state);
    test_help_scrolling(demo_state);
    test_hint_line_items(demo_state);
    test_hostile();
    test_determinism();
    test_live_binary(argc > 1 ? argv[1] : "");
    test_record_replay(argc > 1 ? argv[1] : "");
    test_cli(argc > 1 ? argv[1] : "");
    test_demo_command(argc > 1 ? argv[1] : "");
    if (argc > 3) test_run_demo_script(argv[2], argv[3]);

    std::printf("\n=== %d passed  %d failed ===\n\n", pass, fail);
    return fail == 0 ? 0 : 1;
}
