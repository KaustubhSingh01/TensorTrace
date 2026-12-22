// Pure renderers for the six TUI panels (see include/tensortrace/tui.hpp).
#include "tensortrace/exporters.hpp"
#include "tensortrace/protocol.hpp"
#include "tensortrace/tui.hpp"

#include <ftxui/dom/elements.hpp>
#include <ftxui/dom/node.hpp>
#include <ftxui/screen/color.hpp>
#include <ftxui/screen/string.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tt::tui {
using namespace ftxui;

namespace {

// ---- theme: dark high-contrast HUD ---------------------------------------------------------
namespace th {
const Color bg = Color::RGB(7, 9, 15);
const Color border = Color::RGB(34, 66, 84);
const Color border_focus = Color::RGB(0, 229, 255);
const Color title = Color::RGB(120, 200, 220);
const Color title_focus = Color::RGB(0, 240, 255);
const Color text = Color::RGB(206, 214, 228);
const Color muted = Color::RGB(118, 130, 150);
const Color faint = Color::RGB(64, 72, 88);
const Color accent = Color::RGB(255, 46, 170);  // magenta
const Color violet = Color::RGB(170, 110, 255); // purple
const Color cyan = Color::RGB(0, 229, 255);
const Color good = Color::RGB(60, 245, 140);
const Color warn = Color::RGB(255, 178, 0);  // amber
const Color bad = Color::RGB(255, 60, 90);   // red
const Color sel_bg = Color::RGB(0, 62, 82);  // cursor row
const Color pick_bg = Color::RGB(84, 52, 0); // cursor row while picking A/B
const Color bar_bg = Color::RGB(18, 22, 34);
} // namespace th

// Lookup tables (immutable).
constexpr const char* kEighths[] = {" ", "\u2581", "\u2582", "\u2583", "\u2584",
                                    "\u2585", "\u2586", "\u2587", "\u2588"}; // 0..8 eighths of a cell
constexpr const char* kSpark[] = {"\u2581", "\u2582", "\u2583", "\u2584",
                                  "\u2585", "\u2586", "\u2587", "\u2588"};
constexpr const char* kLeftEighths[] = {"", "\u258f", "\u258e", "\u258d", "\u258c", "\u258b", "\u258a", "\u2589"};
// Heat map stops: position, r, g, b (dark navy -> violet -> magenta -> orange -> pale yellow).
constexpr float kHeatStops[][4] = {
    {0.00f, 14, 16, 30},   {0.18f, 52, 20, 104}, {0.42f, 150, 32, 170},
    {0.66f, 245, 60, 130}, {0.86f, 255, 150, 60}, {1.00f, 255, 238, 140},
};

Color kind_color(uint8_t k) {
    switch (k) {
    case TTRC_KIND_ATTENTION: return Color::RGB(0, 229, 255);
    case TTRC_KIND_MLP: return Color::RGB(176, 120, 255);
    case TTRC_KIND_NORM: return Color::RGB(96, 156, 255);
    case TTRC_KIND_EMBEDDING: return Color::RGB(255, 96, 206);
    case TTRC_KIND_LINEAR: return Color::RGB(255, 196, 0);
    case TTRC_KIND_ACTIVATION: return Color::RGB(80, 250, 160);
    case TTRC_KIND_BLOCK: return Color::RGB(150, 162, 188);
    case TTRC_KIND_LM_HEAD: return Color::RGB(255, 118, 118);
    case TTRC_KIND_MODEL: return Color::RGB(232, 236, 246);
    default: return Color::RGB(160, 170, 186);
    }
}

constexpr uint32_t kCritical = TTRC_ANOM_NAN | TTRC_ANOM_INF;
constexpr uint32_t kWarning = TTRC_ANOM_ABSMAX_Z | TTRC_ANOM_LATENCY_SPIKE | TTRC_ANOM_OOM_FALLBACK |
                              TTRC_ANOM_ATTN_SINK | TTRC_ANOM_ATTN_ENTROPY_COLLAPSE;

Color severity_color(uint32_t mask) {
    if ((mask & kCritical) != 0) return th::bad;
    if ((mask & kWarning) != 0) return th::warn;
    return th::violet;
}

std::string_view severity_glyph(uint32_t mask) {
    if ((mask & kCritical) != 0) return "\u2716"; // ✖
    if ((mask & kWarning) != 0) return "\u25b2";  // ▲
    return "\u25cf";                              // ●
}

std::string_view anomaly_short(uint32_t bit) {
    switch (bit) {
    case TTRC_ANOM_NAN: return "NAN";
    case TTRC_ANOM_INF: return "INF";
    case TTRC_ANOM_ABSMAX_Z: return "OUTLIER";
    case TTRC_ANOM_RMS_DRIFT: return "RMS-DRIFT";
    case TTRC_ANOM_SPARSITY_SHIFT: return "SPARSITY";
    case TTRC_ANOM_ATTN_ENTROPY_COLLAPSE: return "ENTROPY";
    case TTRC_ANOM_ATTN_SINK: return "SINK";
    case TTRC_ANOM_LATENCY_SPIKE: return "LATENCY";
    case TTRC_ANOM_OOM_FALLBACK: return "OOM";
    case TTRC_ANOM_QUANT_ERROR: return "QUANT";
    default: return "";
    }
}

std::string anomaly_codes(uint32_t mask) {
    std::string out;
    for (uint32_t b = 0; b < 32; ++b) {
        const uint32_t bit = 1u << b;
        if ((mask & bit) == 0) continue;
        if (!out.empty()) out += ',';
        const std::string_view s = anomaly_short(bit);
        out += s.empty() ? "bit" + std::to_string(b) : std::string(s);
    }
    return out;
}

std::string_view type_short(uint8_t t) {
    switch (t) {
    case TTRC_PKT_LAYER_STATS: return "STAT";
    case TTRC_PKT_ATTN_HEAD: return "ATTN";
    case TTRC_PKT_TOKEN_BOUNDARY: return "TOKN";
    case TTRC_PKT_SESSION_META: return "META";
    case TTRC_PKT_ACTIVATION_SKETCH: return "SKCH";
    default: return "????";
    }
}

std::string_view phase_short(uint8_t p) {
    switch (p) {
    case TTRC_PHASE_PREFILL: return "P";
    case TTRC_PHASE_DECODE: return "D";
    default: return "-";
    }
}

// ---- text helpers ----------------------------------------------------------------------------
std::string num(double v, int prec = 4) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v > 0 ? "+inf" : "-inf";
    const double a = std::fabs(v);
    char b[64];
    if (a != 0.0 && (a >= 1e6 || a < 1e-4)) {
        std::snprintf(b, sizeof b, "%.*e", std::max(prec - 2, 1), v);
    } else {
        std::snprintf(b, sizeof b, "%.*f", prec, v);
    }
    return b;
}

std::string signed_num(double v, int prec = 4) {
    if (std::isnan(v) || std::isinf(v)) return num(v, prec);
    std::string s = num(v, prec);
    return (v >= 0 ? "+" : "") + s;
}

std::string grouped(uint64_t v) {
    std::string s = std::to_string(v);
    for (int i = int(s.size()) - 3; i > 0; i -= 3) s.insert(size_t(i), ",");
    return s;
}

std::string compact_count(double v) {
    char b[32];
    if (!(v >= 0) || std::isinf(v)) return "?";
    if (v < 1000) std::snprintf(b, sizeof b, "%.0f", v);
    else if (v < 1e6) std::snprintf(b, sizeof b, "%.1fk", v / 1e3);
    else if (v < 1e9) std::snprintf(b, sizeof b, "%.1fM", v / 1e6);
    else std::snprintf(b, sizeof b, "%.1fG", v / 1e9);
    return b;
}

std::string pct(double v) {
    char b[32];
    if (!std::isfinite(v)) return "  ?  ";
    std::snprintf(b, sizeof b, "%5.1f%%", v * 100.0);
    return b;
}

// A probability as a percentage: "75.8%".
std::string prob(double v) {
    if (!std::isfinite(v)) return num(v);
    char b[32];
    std::snprintf(b, sizeof b, "%.1f%%", v * 100.0);
    return b;
}

std::string hex_short(uint64_t v) {
    char b[24];
    std::snprintf(b, sizeof b, "%08llx", (unsigned long long)(v & 0xffffffffull));
    return b;
}

std::string pad_right(std::string s, int cols) {
    const int w = display_width(s);
    if (w < cols) s.append(size_t(cols - w), ' ');
    return s;
}

std::string pad_left(std::string s, int cols) {
    const int w = display_width(s);
    if (w < cols) s.insert(0, size_t(cols - w), ' ');
    return s;
}

// Exactly `cols` cells: cut (with "…") or padded.
std::string cell(std::string_view s, int cols) { return pad_right(fit_width(s, cols), cols); }
std::string cell_right(std::string_view s, int cols) { return pad_left(fit_width(s, cols), cols); }
std::string cell_tail(std::string_view s, int cols) { return pad_right(fit_tail(s, cols), cols); }

Element t(std::string s, Color c) { return text(std::move(s)) | color(c); }

std::string shape_text(const int64_t* shape, uint8_t ndim) {
    std::string out;
    for (uint8_t d = 0; d < std::min<uint8_t>(ndim, uint8_t(kMaxShapeDims)); ++d) {
        if (d) out += "\u00d7"; // ×
        out += std::to_string(shape[d]);
    }
    return out.empty() ? "-" : out;
}

std::string duration_or_dash(uint64_t ns) { return ns == 0 ? "-" : format_duration_ns(ns); }

// A list window: the cursor stays visible, the offset stays in range.
void clamp_list(int count, int rows, int& cursor, int& scroll) {
    rows = std::max(rows, 1);
    cursor = std::clamp(cursor, 0, std::max(0, count - 1));
    if (cursor < scroll) scroll = cursor;
    if (cursor >= scroll + rows) scroll = cursor - rows + 1;
    scroll = std::clamp(scroll, 0, std::max(0, count - rows));
}

// The frame every panel uses: title in the top border, exactly w x h cells.
Element framed(Panel p, const std::string& info, Elements rows, int w, int h, bool focused) {
    w = std::max(w, 2);
    h = std::max(h, 2);
    const int inner_w = w - 2;
    const int inner_h = h - 2;
    const std::string title(panel_title(p));
    Elements head;
    head.push_back(text(" "));
    head.push_back(text(fit_width(title, std::max(0, inner_w - 2))) | bold |
                   color(focused ? th::title_focus : th::title));
    const int room = inner_w - display_width(title) - 4;
    if (!info.empty() && room > 3) head.push_back(text("  " + fit_width(info, room - 2)) | color(th::muted));
    head.push_back(text(" "));
    while (int(rows.size()) < inner_h) rows.push_back(text(""));
    if (int(rows.size()) > inner_h) rows.resize(size_t(inner_h));
    return window(hbox(std::move(head)), vbox(std::move(rows)) | color(th::text)) |
           color(focused ? th::border_focus : th::border) | size(WIDTH, EQUAL, w) | size(HEIGHT, EQUAL, h);
}

Element highlight(Element row, bool cursor, bool focused, bool picking) {
    if (cursor && focused) return row | bgcolor(picking ? th::pick_bg : th::sel_bg);
    return row;
}

// Index in the stream deque of the packet with this id, or -1.
long stream_index(const std::deque<PacketPayload>& st, uint64_t id) {
    if (st.empty()) return -1;
    auto it = std::lower_bound(st.begin(), st.end(), id,
                               [](const PacketPayload& p, uint64_t v) { return p.packet_id < v; });
    if (it != st.end() && it->packet_id == id) return long(it - st.begin());
    for (size_t i = st.size(); i-- > 0;) { // ids out of order (replayed or hostile stream)
        if (st[i].packet_id == id) return long(i);
    }
    return -1;
}

std::string packet_layer(const SessionState& s, std::optional<uint64_t> id) {
    if (!id) return "";
    const PacketPayload* p = s.find_packet(*id);
    return p ? std::string(layer_name_of(*p)) : "";
}

// ---- TOPOLOGY ------------------------------------------------------------------------------
Element panel_topology(SessionState& s, ViewState& v, int w, int h, bool focused) {
    const std::vector<int32_t>& vis = s.visible_nodes();
    const auto& nodes = s.topology();
    const int rows = std::max(0, h - 2);
    const int inner = std::max(0, w - 2);
    const int n = int(vis.size());
    clamp_list(n, rows, v.topo_cursor, v.topo_scroll);
    if (focused) v.page_rows = std::max(1, rows);
    const bool picking = s.compare().picking();
    const std::string layer_a = packet_layer(s, s.compare().a());
    const std::string layer_b = packet_layer(s, s.compare().b());

    Elements out;
    if (n == 0) out.push_back(t(" waiting for layers\u2026", th::muted));
    const bool show_lat = inner >= 30;
    const int right_w = show_lat ? 10 : 2;
    for (int r = 0; r < rows && v.topo_scroll + r < n; ++r) {
        const int vi = v.topo_scroll + r;
        const TopologyNode& nd = nodes[size_t(vis[size_t(vi)])];
        const bool kids = !nd.children.empty();
        std::string left(size_t(std::min<uint32_t>(nd.depth, 12)) * 2, ' ');
        left += kids ? (nd.expanded ? "\u25be " : "\u25b8 ") : "\u2022 "; // ▾ ▸ •
        left += display_safe(nd.label);
        Color c = nd.depth == 0 ? th::text : th::muted;
        std::string lat;
        std::string dot = " ";
        Color dot_c = th::muted;
        if (nd.layer >= 0 && size_t(nd.layer) < s.layers().size()) {
            const LayerSummary& l = s.layers()[size_t(nd.layer)];
            c = kind_color(l.kind);
            if (const MetricSample* ms = s.last_sample(l)) lat = duration_or_dash(ms->inclusive_ns);
            if (l.anomaly_mask_any != 0) {
                dot = "\u25cf"; // ●
                dot_c = severity_color(l.anomaly_mask_any);
            }
            if (!layer_a.empty() && l.name == layer_a) left += " [A]";
            if (!layer_b.empty() && l.name == layer_b) left += " [B]";
        }
        const bool selected = nd.layer >= 0 && size_t(nd.layer) < s.layers().size() &&
                              s.layers()[size_t(nd.layer)].name == v.selected_layer;
        Elements row;
        row.push_back(text(" "));
        Element name = text(cell(left, std::max(0, inner - 1 - right_w))) | color(c);
        if (selected) name = name | bold;
        row.push_back(name);
        if (show_lat) row.push_back(t(cell_right(lat, right_w - 2), th::muted));
        row.push_back(text(" "));
        row.push_back(text(dot) | color(dot_c));
        out.push_back(highlight(hbox(std::move(row)), vi == v.topo_cursor, focused, picking));
    }
    std::string info = std::to_string(s.layers().size()) + " layers \u00b7 " + std::to_string(nodes.size()) + " nodes";
    if (n > rows) info += " \u00b7 " + std::to_string(v.topo_cursor + 1) + "/" + std::to_string(n);
    if (s.dropped_layer_names() != 0) info += " \u00b7 " + grouped(s.dropped_layer_names()) + " names dropped";
    return framed(Panel::Topology, info, std::move(out), w, h, focused);
}

// ---- STREAM --------------------------------------------------------------------------------
Element panel_stream(SessionState& s, ViewState& v, int w, int h, bool focused) {
    const auto& st = s.stream();
    const int inner = std::max(0, w - 2);
    const int rows = std::max(0, h - 3); // header row
    if (focused) v.page_rows = std::max(1, rows);
    long top = long(st.size()) - 1;
    if (v.stream_anchor) {
        const long i = stream_index(st, *v.stream_anchor);
        if (i < 0) {
            v.stream_anchor.reset(); // evicted: follow live again
        } else {
            top = i;
        }
    }
    const int avail = int(std::min<long>(rows, top + 1));
    v.stream_cursor = std::clamp(v.stream_cursor, 0, std::max(0, avail - 1));
    const bool picking = s.compare().picking();

    const bool show_time = inner >= 72;
    const bool show_flags = inner >= 52;
    const int w_id = 7, w_time = 12, w_type = 4, w_ph = 1, w_tok = 6, w_lat = 8, w_flags = 9;
    int fixed = 1 + w_id + 1 + w_type + 1 + w_ph + 1 + w_tok + 1 + 1 + w_lat;
    if (show_time) fixed += w_time + 1;
    if (show_flags) fixed += 1 + w_flags;
    const int w_layer = std::max(4, inner - fixed);

    Elements out;
    {
        std::string hdr = " " + cell_right("ID", w_id) + " ";
        if (show_time) hdr += cell("TIME", w_time) + " ";
        hdr += cell("TYPE", w_type) + " " + cell("P", w_ph) + " " + cell_right("TOKEN", w_tok) + " " +
               cell("LAYER / DETAIL", w_layer) + " " + cell_right("LATENCY", w_lat);
        if (show_flags) hdr += " " + cell("FLAGS", w_flags);
        out.push_back(t(hdr, th::muted) | bold);
    }
    if (st.empty()) out.push_back(t(" no packets yet", th::muted));
    for (int r = 0; r < avail; ++r) {
        const PacketPayload& p = st[size_t(top - r)];
        std::string id = std::to_string(p.packet_id % 10'000'000u);
        std::string detail;
        std::string lat = "-";
        Color dc = th::text;
        switch (p.packet_type) {
        case TTRC_PKT_LAYER_STATS:
            detail = display_safe(layer_name_of(p));
            lat = duration_or_dash(p.inclusive_ns);
            dc = kind_color(p.layer_kind);
            break;
        case TTRC_PKT_ATTN_HEAD:
            detail = display_safe(layer_name_of(p)) + " h" + std::to_string(p.attn_head_idx);
            dc = kind_color(TTRC_KIND_ATTENTION);
            break;
        case TTRC_PKT_TOKEN_BOUNDARY:
            detail = "token " + std::to_string(p.token_index) + " \u00b7 " + std::to_string(p.sample_count) + " tok";
            lat = duration_or_dash(p.inclusive_ns);
            dc = th::accent;
            break;
        case TTRC_PKT_SESSION_META:
            detail = "session " + display_safe(layer_name_of(p));
            dc = th::violet;
            break;
        case TTRC_PKT_ACTIVATION_SKETCH:
            detail = display_safe(layer_name_of(p)) + " \u00d7" + std::to_string(p.data_count);
            dc = th::muted;
            break;
        default: detail = "?"; break;
        }
        const uint32_t mask = p.anomaly_mask & TTRC_ANOM_ALL_MASK;
        Elements row;
        row.push_back(text(" "));
        row.push_back(t(cell_right(id, w_id), th::faint));
        row.push_back(text(" "));
        if (show_time) row.push_back(t(cell(format_wall_clock(p.t_real_ns), w_time) + " ", th::muted));
        row.push_back(t(cell(type_short(p.packet_type), w_type), dc));
        row.push_back(text(" "));
        row.push_back(t(cell(phase_short(p.phase), w_ph), p.phase == TTRC_PHASE_PREFILL ? th::violet : th::muted));
        row.push_back(text(" "));
        row.push_back(t(cell_right(p.packet_type == TTRC_PKT_SESSION_META ? "-" : std::to_string(p.token_index), w_tok),
                        th::muted));
        row.push_back(text(" "));
        row.push_back(t(cell_tail(detail, w_layer), dc));
        row.push_back(text(" "));
        row.push_back(t(cell_right(lat, w_lat), th::text));
        if (show_flags) {
            row.push_back(text(" "));
            row.push_back(t(cell(anomaly_codes(mask), w_flags), mask ? severity_color(mask) : th::faint));
        }
        Element e = hbox(std::move(row));
        if (v.selected_packet && *v.selected_packet == p.packet_id) e = e | bold;
        out.push_back(highlight(std::move(e), r == v.stream_cursor, focused, picking));
    }
    std::string info = compact_count(double(s.packets_total())) + " packets";
    if (v.stream_anchor) {
        const long newer = long(st.size()) - 1 - top;
        info += " \u00b7 paused \u00b7 " + grouped(uint64_t(std::max<long>(newer, 0))) + " newer (Home: live)";
    } else {
        info += " \u00b7 live";
    }
    return framed(Panel::Stream, info, std::move(out), w, h, focused);
}

// ---- ATTENTION -----------------------------------------------------------------------------
Color heat(float v01) {
    if (!(v01 >= 0.0f)) v01 = 0.0f;
    if (v01 > 1.0f) v01 = 1.0f;
    size_t i = 0;
    while (i + 2 < std::size(kHeatStops) && v01 > kHeatStops[i + 1][0]) ++i;
    const float* a = kHeatStops[i];
    const float* b = kHeatStops[i + 1];
    const float f = (b[0] > a[0]) ? (v01 - a[0]) / (b[0] - a[0]) : 0.0f;
    auto mix = [f](float x, float y) { return uint8_t(std::lround(x + (y - x) * std::clamp(f, 0.0f, 1.0f))); };
    return Color::RGB(mix(a[1], b[1]), mix(a[2], b[2]), mix(a[3], b[3]));
}

float tile_max(const AttnTile& tl) {
    float m = 0.0f;
    for (const float x : tl.data) {
        if (std::isfinite(x) && x > m) m = x;
    }
    return m;
}

// Display cell value for tile rows [r0, r1) x cols [c0, c1): the maximum (NaN wins).
float pooled(const AttnTile& tl, uint32_t r0, uint32_t r1, uint32_t c0, uint32_t c1, bool* nan) {
    float m = 0.0f;
    for (uint32_t r = r0; r < r1; ++r) {
        for (uint32_t c = c0; c < c1; ++c) {
            const float x = tl.at(r, c);
            if (std::isnan(x)) *nan = true;
            else if (std::isinf(x)) m = x > 0 ? INFINITY : m;
            else if (x > m) m = x;
        }
    }
    return m;
}

Color value_color(float x, float vmax, bool nan) {
    if (nan) return th::bad;
    if (std::isinf(x)) return heat(1.0f);
    return heat(vmax > 0.0f ? x / vmax : 0.0f);
}

// Causal / prefill tiles: two tile rows per text line with the upper-half block.
Elements heatmap_rows(const AttnTile& tl, int cols, int lines) {
    Elements out;
    if (tl.rows == 0 || tl.cols == 0 || cols <= 4 || lines <= 0) return out;
    const float vmax = tile_max(tl);
    const int label_w = 4;
    const int grid_cols = cols - label_w;
    const int cw = (int(tl.cols) * 2 <= grid_cols) ? 2 : 1;               // cell width
    const uint32_t dcols = uint32_t(std::min<int>(int(tl.cols), grid_cols / cw)); // display columns
    const uint32_t drows = uint32_t(std::min<int>(int(tl.rows), lines * 2));      // display rows
    if (dcols == 0 || drows == 0) return out;
    auto span = [](uint32_t i, uint32_t n, uint32_t total, uint32_t* a, uint32_t* b) {
        *a = uint32_t(uint64_t(i) * total / n);
        *b = std::max(*a + 1, uint32_t(uint64_t(i + 1) * total / n));
    };
    for (uint32_t y = 0; y < drows; y += 2) {
        Elements row;
        uint32_t ra0 = 0, ra1 = 0;
        span(y, drows, tl.rows, &ra0, &ra1);
        row.push_back(t(cell_right("q" + std::to_string(ra0), label_w - 1) + " ", th::faint));
        for (uint32_t x = 0; x < dcols; ++x) {
            uint32_t c0 = 0, c1 = 0;
            span(x, dcols, tl.cols, &c0, &c1);
            bool nan_top = false, nan_bot = false;
            const float top = pooled(tl, ra0, ra1, c0, c1, &nan_top);
            Color bot_c = th::bg;
            if (y + 1 < drows) {
                uint32_t rb0 = 0, rb1 = 0;
                span(y + 1, drows, tl.rows, &rb0, &rb1);
                const float bot = pooled(tl, rb0, rb1, c0, c1, &nan_bot);
                bot_c = value_color(bot, vmax, nan_bot);
            }
            row.push_back(text(cw == 2 ? "\u2580\u2580" : "\u2580") | color(value_color(top, vmax, nan_top)) |
                          bgcolor(bot_c));
        }
        out.push_back(hbox(std::move(row)));
    }
    return out;
}

// Decode tiles (1 x K): one bar per key column, column 0 (the sink) in amber.
Elements bar_rows(const AttnTile& tl, int cols, int lines) {
    Elements out;
    if (tl.cols == 0 || cols <= 4 || lines <= 0) return out;
    const float vmax = tile_max(tl);
    const int label_w = 5; // "0.76 "
    const int grid_cols = cols - label_w;
    if (grid_cols <= 0) return out;
    const int cw = (int(tl.cols) * 2 <= grid_cols) ? 2 : 1;
    const uint32_t dcols = uint32_t(std::min<int>(int(tl.cols), grid_cols / cw));
    if (dcols == 0) return out;
    std::vector<float> val(dcols, 0.0f);
    std::vector<char> nan(dcols, 0);
    for (uint32_t x = 0; x < dcols; ++x) {
        const uint32_t c0 = uint32_t(uint64_t(x) * tl.cols / dcols);
        const uint32_t c1 = std::max(c0 + 1, uint32_t(uint64_t(x + 1) * tl.cols / dcols));
        bool n = false;
        val[x] = pooled(tl, 0, 1, c0, c1, &n);
        nan[x] = n ? 1 : 0;
    }
    for (int line = 0; line < lines; ++line) {
        Elements row;
        const int level_hi = (lines - line) * 8; // eighths at the top of this line
        row.push_back(t(cell_right(line == 0 ? num(vmax, 2) : "", label_w - 1) + " ", th::faint));
        for (uint32_t x = 0; x < dcols; ++x) {
            const float frac = nan[x] ? 1.0f
                                      : (std::isinf(val[x]) ? 1.0f : (vmax > 0.0f ? std::clamp(val[x] / vmax, 0.0f, 1.0f) : 0.0f));
            const int eighths = int(std::lround(frac * float(lines * 8)));
            const int in_line = std::clamp(eighths - (level_hi - 8), 0, 8);
            const char* g = kEighths[in_line];
            std::string glyph = cw == 2 ? std::string(g) + g : std::string(g);
            Color c = nan[x] ? th::bad : (x == 0 ? th::warn : heat(0.35f + 0.65f * frac));
            row.push_back(text(glyph) | color(c));
        }
        out.push_back(hbox(std::move(row)));
    }
    return out;
}

std::string tile_caption(const AttnTile& tl) {
    std::string s = std::string(tl.phase == TTRC_PHASE_PREFILL ? "prefill" : tl.phase == TTRC_PHASE_DECODE ? "decode" : "?") +
                    " t" + std::to_string(tl.token_index) + " \u00b7 q" + std::to_string(tl.q_len ? tl.q_len : tl.rows) +
                    "\u00d7k" + std::to_string(tl.k_len ? tl.k_len : tl.cols);
    if (tl.downsampled) s += " \u2193" + std::to_string(tl.rows) + "\u00d7" + std::to_string(tl.cols);
    return s;
}

Elements tile_view(const AttnTile& tl, int cols, int lines) {
    return tl.rows <= 1 ? bar_rows(tl, cols, lines) : heatmap_rows(tl, cols, lines);
}

Element panel_attention(SessionState& s, ViewState& v, int w, int h, bool focused) {
    const int inner = std::max(0, w - 2);
    const int rows = std::max(0, h - 2);
    const AttnSelection sel = resolve_attention(s, v);
    Elements out;
    if (sel.tile == nullptr) {
        out.push_back(t(" waiting for attention tiles\u2026", th::muted));
        out.push_back(t(" (AttnHead packets, or LayerStats carrying a tile)", th::faint));
        return framed(Panel::Attention, "", std::move(out), w, h, focused);
    }
    const AttnTile& tl = *sel.tile;
    // Header line: which tile.
    {
        std::string head = " head " + std::to_string(sel.head);
        if (tl.heads) head += "/" + std::to_string(tl.heads);
        if (sel.heads.size() > 1) head += " (" + std::to_string(sel.heads.size()) + " traced)";
        std::string pin = v.attn_token ? " \u00b7 pinned" : " \u00b7 live";
        out.push_back(hbox({t(cell(head + pin, std::max(0, inner)), th::text)}));
    }
    // Side-by-side prefill heatmap and newest decode bars while following live.
    const AttnTile* prefill = nullptr;
    if (!v.attn_token && tl.rows <= 1) {
        const auto tokens = s.attention_tokens(sel.layer);
        for (auto it = tokens.rbegin(); it != tokens.rend(); ++it) {
            const AttnTile* c = s.attention(sel.layer, *it, sel.head);
            if (c && c->rows > 1) {
                prefill = c;
                break;
            }
        }
    }
    const int body_lines = std::max(0, rows - 3); // header, caption, metrics
    if (prefill && inner >= 50) {
        const int left_w = inner / 2;
        const int right_w = inner - left_w - 1;
        Elements l = heatmap_rows(*prefill, left_w, body_lines);
        Elements r = bar_rows(tl, right_w, body_lines);
        out.push_back(hbox({t(cell(" " + tile_caption(*prefill), left_w), th::violet), text(" "),
                            t(cell(tile_caption(tl), right_w), th::cyan)}));
        for (int i = 0; i < body_lines; ++i) {
            Element le = i < int(l.size()) ? l[size_t(i)] : text("");
            Element re = i < int(r.size()) ? r[size_t(i)] : text("");
            out.push_back(hbox({le | size(WIDTH, EQUAL, left_w), text(" "), re | size(WIDTH, EQUAL, right_w)}));
        }
    } else {
        out.push_back(t(cell(" " + tile_caption(tl), inner), tl.rows > 1 ? th::violet : th::cyan));
        Elements body = tile_view(tl, inner, body_lines);
        for (auto& e : body) out.push_back(std::move(e));
        for (int i = int(body.size()); i < body_lines; ++i) out.push_back(text(""));
    }
    // Metrics line: exact values computed by the producer before any downsampling (entropy in
    // nats, max weight and sink mass as probabilities). Items that do not fit are left out.
    {
        Elements m;
        int used = 1;
        m.push_back(text(" "));
        auto add = [&](const std::string& s, Color c, bool strong) {
            const int w = display_width(s);
            if (used + w > inner) return;
            Element e = text(s) | color(c);
            if (strong) e = e | bold;
            m.push_back(std::move(e));
            used += w;
        };
        if (tl.metrics_valid) {
            add("H " + num(tl.entropy, 2), th::text, false);
            add("  max " + prob(tl.max_weight), th::text, false);
            add("  sink " + prob(tl.sink_mass), tl.sink_mass > 0.5f ? th::warn : th::text, false);
        } else {
            add("metrics not sent by the producer", th::faint, false);
        }
        if (tl.anomaly_mask) {
            add("  " + std::string(severity_glyph(tl.anomaly_mask)) + " " + anomaly_codes(tl.anomaly_mask),
                severity_color(tl.anomaly_mask), true);
        }
        if (tl.rows <= 1) add("  \u25a0 sink col 0", th::warn, false);
        out.push_back(hbox(std::move(m)));
    }
    return framed(Panel::Attention, display_safe(sel.layer), std::move(out), w, h, focused);
}

// ---- METRICS -------------------------------------------------------------------------------
struct Line {
    int priority; // lower = more important
    Element e;
};

Elements keep_lines(std::vector<Line> lines, int rows) {
    while (int(lines.size()) > std::max(rows, 0) && !lines.empty()) {
        size_t worst = 0;
        for (size_t i = 1; i < lines.size(); ++i) {
            if (lines[i].priority >= lines[worst].priority) worst = i; // the last least important line
        }
        lines.erase(lines.begin() + long(worst));
    }
    Elements out;
    for (auto& l : lines) out.push_back(std::move(l.e));
    return out;
}

std::string sparkline(const std::vector<float>& xs, int width) {
    std::string out;
    if (xs.empty() || width <= 0) return out;
    const size_t n = std::min<size_t>(xs.size(), size_t(width));
    const size_t first = xs.size() - n;
    float lo = INFINITY, hi = -INFINITY;
    for (size_t i = first; i < xs.size(); ++i) {
        if (std::isfinite(xs[i])) {
            lo = std::min(lo, xs[i]);
            hi = std::max(hi, xs[i]);
        }
    }
    for (size_t i = first; i < xs.size(); ++i) {
        if (!std::isfinite(xs[i])) {
            out += "!";
            continue;
        }
        const float f = hi > lo ? (xs[i] - lo) / (hi - lo) : 0.5f;
        out += kSpark[std::clamp(int(f * 7.0f + 0.5f), 0, 7)];
    }
    return out;
}

Element delta(const std::string& label, double d, int prec, bool ratio = false) {
    std::string val;
    Color c = th::text;
    if (ratio) {
        val = (d > 0.0 && std::isfinite(d)) ? "\u00d7" + num(d, 2) : "-";
        if (d > 1.25) c = th::warn;
    } else {
        val = signed_num(d, prec);
        if (std::isfinite(d) && d != 0.0) val += d > 0 ? " \u25b2" : " \u25bc";
    }
    return hbox({t(cell(label, 9), th::muted), t(cell(val, 13), c)});
}

Element compare_view(SessionState& s, int inner, int rows) {
    const CompareState& cmp = s.compare();
    std::vector<Line> lines;
    if (cmp.picking()) {
        lines.push_back({0, t(" COMPARE \u00b7 picking " + std::string(cmp.a() ? "B" : "A"), th::warn) | bold});
        lines.push_back({1, t(" Enter on a layer (TOPOLOGY, FLAME), a packet (STREAM)", th::text)});
        lines.push_back({1, t(" or an anomaly (ANOMALIES) \u00b7 Esc or c cancels", th::text)});
        if (cmp.a()) lines.push_back({2, t(" A = #" + std::to_string(*cmp.a()) + "  " + display_safe(packet_layer(s, cmp.a())), th::cyan)});
        return vbox(keep_lines(std::move(lines), rows));
    }
    const PacketPayload* a = cmp.a() ? s.find_packet(*cmp.a()) : nullptr;
    const PacketPayload* b = cmp.b() ? s.find_packet(*cmp.b()) : nullptr;
    lines.push_back({0, t(" COMPARE A \u2194 B \u00b7 c to leave", th::warn) | bold});
    if (!a || !b) {
        lines.push_back({0, t(" a picked packet left the stream window (" + grouped(s.limits().stream_capacity) + " packets)", th::bad)});
        return vbox(keep_lines(std::move(lines), rows));
    }
    const int cw = std::max(8, (inner - 10) / 3);
    auto row3 = [&](const std::string& k, const std::string& va, const std::string& vb, const std::string& d, Color dc,
                    int prio) {
        lines.push_back({prio, hbox({t(" " + cell(k, 9), th::muted), t(cell(va, cw), th::cyan), t(cell(vb, cw), th::accent),
                                     t(cell(d, cw), dc)})});
    };
    row3("", "A #" + std::to_string(a->packet_id), "B #" + std::to_string(b->packet_id), "B \u2212 A", th::muted, 0);
    row3("layer", fit_tail(display_safe(layer_name_of(*a)), cw - 1), fit_tail(display_safe(layer_name_of(*b)), cw - 1), "",
         th::muted, 0);
    row3("token", std::to_string(a->token_index) + " " + std::string(phase_str(a->phase)),
         std::to_string(b->token_index) + " " + std::string(phase_str(b->phase)), "", th::muted, 2);
    const double la = double(a->inclusive_ns), lb = double(b->inclusive_ns);
    std::string ld = la > 0 ? signed_num((lb / la - 1.0) * 100.0, 1) + "%" : "-";
    row3("latency", duration_or_dash(a->inclusive_ns), duration_or_dash(b->inclusive_ns), ld,
         lb > la * 1.25 ? th::warn : th::text, 1);
    const bool sa = (a->stats_valid & TTRC_STATS_BASIC) != 0, sb = (b->stats_valid & TTRC_STATS_BASIC) != 0;
    auto stat = [&](const char* k, float x, float y, int prio) {
        row3(k, sa ? num(x) : "-", sb ? num(y) : "-", sa && sb ? signed_num(double(y) - double(x)) : "-", th::text, prio);
    };
    stat("mean", a->mean, b->mean, 3);
    stat("rms", a->rms, b->rms, 1);
    stat("|x|max", a->abs_max, b->abs_max, 1);
    stat("sparsity", a->sparsity, b->sparsity, 2);
    row3("nan/inf", std::to_string(a->nan_count) + "/" + std::to_string(a->inf_count),
         std::to_string(b->nan_count) + "/" + std::to_string(b->inf_count), "",
         (a->nan_count | a->inf_count | b->nan_count | b->inf_count) ? th::bad : th::text, 2);
    if (((a->stats_valid | b->stats_valid) & TTRC_STATS_ATTN_METRICS) != 0) {
        stat("entropy", a->attn_entropy, b->attn_entropy, 3);
    }
    return vbox(keep_lines(std::move(lines), rows));
}

Element panel_metrics(SessionState& s, ViewState& v, int w, int h, bool focused) {
    const int inner = std::max(0, w - 2);
    const int rows = std::max(0, h - 2);
    if (s.compare().picking() || s.compare().active()) {
        return framed(Panel::Metrics, "compare", {compare_view(s, inner, rows)}, w, h, focused);
    }
    const std::string name = resolve_metrics_layer(s, v);
    const LayerSummary* l = name.empty() ? nullptr : s.find_layer(name);
    if (l == nullptr) {
        return framed(Panel::Metrics, "", {t(" no layer statistics yet", th::muted)}, w, h, focused);
    }
    std::vector<Line> lines;
    lines.push_back({0, t(" " + fit_tail(display_safe(l->name), std::max(0, inner - 1)), kind_color(l->kind)) | bold});
    {
        std::string d = std::string(layer_kind_str(l->kind)) + " \u00b7 " + device_label(l->device_kind, l->device_index) +
                        " \u00b7 " + std::string(dtype_str(l->dtype)) + " \u00b7 " + shape_text(l->shape, l->shape_ndim);
        if (l->layer_index >= 0) d += " \u00b7 #" + std::to_string(l->layer_index);
        if (l->attn_heads) d += " \u00b7 " + std::to_string(l->attn_heads) + " heads";
        lines.push_back({2, t(" " + fit_width(d, std::max(0, inner - 1)), th::muted)});
    }
    const MetricSample* ms = s.last_sample(*l);
    if (ms != nullptr) {
        lines.push_back({1, t(" token " + std::to_string(ms->token_index) + " " + std::string(phase_str(ms->phase)) +
                                  " \u00b7 " + std::to_string(ms->calls) + (ms->calls == 1 ? " call" : " calls"),
                              th::text)});
        if ((ms->stats_valid & TTRC_STATS_BASIC) != 0) {
            const int vw = std::max(8, (inner - 4) / 3 - 7);
            auto trio = [&](const char* a, double x, const char* b, double y, const char* c, double z) {
                return hbox({t(" " + cell(a, 6), th::muted), t(cell(num(x), vw), th::text), t(cell(b, 7), th::muted),
                             t(cell(num(y), vw), th::text), t(cell(c, 7), th::muted), t(cell(num(z), vw), th::text)});
            };
            lines.push_back({1, trio("mean", ms->mean, " std", ms->stddev, " rms", ms->rms)});
            lines.push_back({1, trio("min", ms->min_val, " max", ms->max_val, " |x|mx", ms->abs_max)});
            const int bar_w = std::clamp(inner - 40, 6, 20);
            const int filled = std::isfinite(ms->sparsity) ? std::clamp(int(std::lround(ms->sparsity * bar_w)), 0, bar_w) : 0;
            std::string bar;
            for (int i = 0; i < bar_w; ++i) bar += i < filled ? "\u25b0" : "\u25b1"; // ▰ ▱
            const bool bad = ms->nan_count || ms->inf_count;
            lines.push_back({2, hbox({t(" sparsity ", th::muted), t(bar, th::violet),
                                      t(" " + pct(ms->sparsity), th::text),
                                      t("   nan " + std::to_string(ms->nan_count) + "  inf " + std::to_string(ms->inf_count),
                                        bad ? th::bad : th::muted)})});
        }
        if (ms->kurt_calls > 0) {
            lines.push_back({4, hbox({t(" kurtosis ", th::muted), t(num(ms->kurtosis, 3), th::text),
                                      t(" excess", th::faint)})});
        }
        if ((ms->stats_valid & TTRC_STATS_ATTN_METRICS) != 0) {
            lines.push_back({3, hbox({t(" attention H ", th::muted), t(num(ms->attn_entropy, 3), th::text),
                                      t("  max ", th::muted), t(num(ms->attn_max, 3), th::text), t("  sink ", th::muted),
                                      t(num(ms->attn_sink_mass, 3), ms->attn_sink_mass > 0.5f ? th::warn : th::text)})});
        }
        lines.push_back({2, hbox({t(" latency  incl ", th::muted), t(duration_or_dash(ms->inclusive_ns), th::text),
                                  t("  flame ", th::muted), t(duration_or_dash(ms->flame_ns), th::text)})});
    }
    // The adaptive detector's view of this layer (newest phase): robust z of the newest sample
    // against the baseline it expects.
    const SeriesState* ss = ms != nullptr ? s.detector().series(l->name, ms->phase, -1) : nullptr;
    if (ss != nullptr) {
        const AnomalyConfig& cfg = s.limits().anomaly;
        auto zcell = [&](const char* label, const RobustBaseline::Score& sc, const std::string& expected) {
            const bool hot = std::fabs(sc.z) >= cfg.z;
            return hbox({t(label, th::muted), t(signed_num(sc.z, 1), hot ? th::warn : th::text),
                         t(" ~" + expected + "  ", th::faint)});
        };
        Elements row{t(" adaptive ", th::muted)};
        if (ss->last_absmax.ready) {
            row.push_back(zcell("|x|mx z", ss->last_absmax, num(std::exp(ss->last_absmax.center), 3)));
        }
        if (ss->last_latency.ready) {
            row.push_back(zcell("time z", ss->last_latency,
                                format_duration_ns(uint64_t(std::max(0.0, std::exp(ss->last_latency.center))))));
        }
        if (row.size() == 1) {
            const uint64_t n = std::max(ss->absmax.samples(), ss->latency.samples());
            row.push_back(t("learning " + std::to_string(std::min<uint64_t>(n, cfg.warmup)) + "/" +
                                std::to_string(cfg.warmup) + " samples",
                            th::faint));
        }
        lines.push_back({5, hbox(std::move(row))});
        if (ss->last_entropy.ready || ss->last_sink.ready) {
            Elements arow{t(" adaptive ", th::muted)};
            if (ss->last_entropy.ready) arow.push_back(zcell("H z", ss->last_entropy, num(ss->last_entropy.center, 3)));
            if (ss->last_sink.ready) arow.push_back(zcell("sink z", ss->last_sink, num(ss->last_sink.center, 3)));
            lines.push_back({6, hbox(std::move(arow))});
        }
    }
    // Rolling drift: [t-W+1, t] against [t-2W+1, t-W] of the newest phase.
    const LayerDrift d = s.layer_drift(*l);
    const size_t W = s.limits().window_tokens;
    if (d.valid) {
        std::string latched; // drift alarms that have not re-armed yet
        if (ss != nullptr && !ss->rms_armed) latched += " \u25b2 RMS-DRIFT";
        if (ss != nullptr && !ss->sparsity_armed) latched += " \u25b2 SPARSITY";
        lines.push_back({4, hbox({t(" drift W=" + std::to_string(W) + "  t" + std::to_string(d.current.first_token) + "-" +
                                        std::to_string(d.current.last_token) + " vs t" +
                                        std::to_string(d.previous.first_token) + "-" +
                                        std::to_string(d.previous.last_token),
                                    th::cyan),
                                  t(latched, th::warn) | bold})});
        lines.push_back({4, hbox({text(" "), delta("rms", d.rms_delta, 4), delta("|x|max", d.abs_max_delta, 3)})});
        lines.push_back({5, hbox({text(" "), delta("sparsity", d.sparsity_delta, 4), delta("latency", d.latency_ratio, 2, true)})});
    } else {
        lines.push_back({5, t(" drift: needs " + std::to_string(2 * W) + " tokens of one phase", th::faint)});
    }
    {
        std::vector<float> rms;
        for (const MetricSample& m : l->recent) {
            if ((m.stats_valid & TTRC_STATS_BASIC) != 0) rms.push_back(m.rms);
        }
        if (rms.size() >= 2) {
            lines.push_back({6, hbox({t(" rms ", th::muted), t(sparkline(rms, std::max(0, inner - 24)), th::cyan),
                                      t(" last " + std::to_string(rms.size()) + " tok", th::faint)})});
        }
    }
    lines.push_back({7, t(" session " + grouped(l->packets) + " pkts \u00b7 latency \u03bc " +
                              duration_or_dash(uint64_t(std::max(0.0, l->cum_latency_ns.mean))) + " \u00b7 rms \u03bc " +
                              num(l->cum_rms.mean, 3),
                          th::faint)});
    if (l->anomaly_mask_any) {
        lines.push_back({3, hbox({t(" anomalies ", th::muted),
                                  t(anomaly_codes(l->anomaly_mask_any) + " (" + grouped(l->anomaly_packets) + ")",
                                    severity_color(l->anomaly_mask_any)) | bold})});
    }
    const std::string info = v.selected_layer.empty() ? "follows cursor / bottleneck" : "selected";
    return framed(Panel::Metrics, info, keep_lines(std::move(lines), rows), w, h, focused);
}

// ---- ANOMALIES -----------------------------------------------------------------------------
// The anomaly's most telling number: counts for NaN / Inf, else the adaptive finding (value and
// its ratio to the baseline, or the change of a drift window), else the producer's figures.
std::string anomaly_detail(const AnomalyEvent& e) {
    auto ratio = [](double value, double base) {
        if (!(base > 0.0) || !std::isfinite(value / base)) return std::string();
        const double r = value / base;
        return " \u00d7" + num(r, r >= 100.0 ? 0 : 1);
    };
    if ((e.mask & TTRC_ANOM_NAN) != 0) return "nan " + std::to_string(e.nan_count);
    if ((e.mask & TTRC_ANOM_INF) != 0) return "inf " + std::to_string(e.inf_count);
    switch (e.finding) {
    case TTRC_ANOM_ABSMAX_Z: return "|x| " + num(e.value, 2) + ratio(e.value, e.expected);
    case TTRC_ANOM_LATENCY_SPIKE:
        return format_duration_ns(uint64_t(std::max(0.0, e.value))) + ratio(e.value, e.expected);
    case TTRC_ANOM_ATTN_ENTROPY_COLLAPSE: return "H " + num(e.value, 2) + " (" + num(e.expected, 2) + ")";
    case TTRC_ANOM_ATTN_SINK: return "sink " + num(e.value, 2) + " (" + num(e.expected, 2) + ")";
    case TTRC_ANOM_RMS_DRIFT: {
        if (!(std::fabs(e.expected) > 0.0)) return "rms " + num(e.value, 3);
        char b[32];
        std::snprintf(b, sizeof b, "rms %+.0f%%", 100.0 * (e.value - e.expected) / std::fabs(e.expected));
        return b;
    }
    case TTRC_ANOM_SPARSITY_SHIFT: return "sparsity " + signed_num(e.value - e.expected, 2);
    default: break;
    }
    if ((e.mask & TTRC_ANOM_LATENCY_SPIKE) != 0) return duration_or_dash(e.inclusive_ns);
    if ((e.mask & (TTRC_ANOM_ATTN_SINK | TTRC_ANOM_ATTN_ENTROPY_COLLAPSE)) != 0) return "H " + num(e.attn_entropy, 3);
    return "|x| " + num(e.abs_max, 3);
}

Element panel_anomalies(SessionState& s, ViewState& v, int w, int h, bool focused) {
    const auto& an = s.anomalies();
    const int inner = std::max(0, w - 2);
    const int rows = std::max(0, h - 2);
    const int n = int(an.size());
    clamp_list(n, rows, v.anomaly_cursor, v.anomaly_scroll);
    if (focused) v.page_rows = std::max(1, rows);
    const bool picking = s.compare().picking();
    Elements out;
    if (n == 0) out.push_back(t(" \u2713 no anomalies", th::good));
    const bool show_time = inner >= 64;
    const int w_codes = 12, w_tok = 6, w_detail = 16;
    int fixed = 1 + 2 + w_tok + 1 + w_codes + 1 + 1 + w_detail;
    if (show_time) fixed += 13;
    const int w_layer = std::max(4, inner - fixed);
    for (int r = 0; r < rows && v.anomaly_scroll + r < n; ++r) {
        const int i = v.anomaly_scroll + r;
        const AnomalyEvent& e = an[size_t(n - 1 - i)];
        const std::string detail = anomaly_detail(e);
        Elements row;
        row.push_back(text(" "));
        row.push_back(text(std::string(severity_glyph(e.mask)) + " ") | color(severity_color(e.mask)));
        if (show_time) row.push_back(t(format_wall_clock(e.t_real_ns) + " ", th::muted));
        row.push_back(t(cell_right("t" + std::to_string(e.token_index), w_tok) + " ", th::muted));
        row.push_back(t(cell(anomaly_codes(e.mask), w_codes), severity_color(e.mask)) | bold);
        row.push_back(text(" "));
        row.push_back(t(cell_tail(display_safe(e.layer), w_layer), th::text));
        row.push_back(text(" "));
        row.push_back(t(cell_right(detail, w_detail), th::muted));
        out.push_back(highlight(hbox(std::move(row)), i == v.anomaly_cursor, focused, picking));
    }
    std::string info = grouped(s.anomaly_total()) + " total";
    if (s.anomaly_total() > uint64_t(n)) info += " \u00b7 newest " + std::to_string(n);
    return framed(Panel::Anomalies, info, std::move(out), w, h, focused);
}

// ---- FLAME ---------------------------------------------------------------------------------
std::string_view scope_name(FlameScope sc) {
    switch (sc) {
    case FlameScope::Session: return "session";
    case FlameScope::Window: return "window";
    case FlameScope::LastToken: return "last token";
    }
    return "?";
}

Element panel_flame(SessionState& s, ViewState& v, int w, int h, bool focused) {
    const int inner = std::max(0, w - 2);
    const int rows = std::max(0, h - 3); // total line at the bottom
    const std::vector<FlameEntry> fl = s.flame(v.flame_scope);
    const uint64_t total = s.flame_total_ns(v.flame_scope);
    const int n = int(fl.size());
    clamp_list(n, rows, v.flame_cursor, v.flame_scroll);
    if (focused) v.page_rows = std::max(1, rows);
    const bool picking = s.compare().picking();
    Elements out;
    if (n == 0) out.push_back(t(" no timed layers yet", th::muted));
    const int w_name = std::clamp(inner / 3, 12, 40);
    const int w_time = 9, w_pct = 7;
    const int w_bar = std::max(4, inner - 1 - w_name - 1 - w_pct - 1 - w_time - 1);
    const double top_share = n > 0 ? fl[0].share : 0.0;
    for (int r = 0; r < rows && v.flame_scroll + r < n; ++r) {
        const int i = v.flame_scroll + r;
        const FlameEntry& e = fl[size_t(i)];
        const LayerSummary* l = (e.layer >= 0 && size_t(e.layer) < s.layers().size()) ? &s.layers()[size_t(e.layer)] : nullptr;
        const std::string name = l ? display_safe(l->name) : "?";
        // Bars are scaled to the largest entry so the ranking is readable; the % is of the total.
        const double frac = top_share > 0.0 ? std::clamp(e.share / top_share, 0.0, 1.0) : 0.0;
        const int eighths = int(std::lround(frac * w_bar * 8));
        std::string bar;
        for (int k = 0; k < eighths / 8; ++k) bar += "\u2588";
        bar += kLeftEighths[eighths % 8];
        Color bc = e.share >= 0.20 ? th::bad : e.share >= 0.08 ? th::warn : (l ? kind_color(l->kind) : th::cyan);
        Elements row;
        row.push_back(text(" "));
        row.push_back(t(cell_tail(name, w_name), l ? kind_color(l->kind) : th::text));
        row.push_back(text(" "));
        row.push_back(text(cell(bar, w_bar)) | color(bc) | bgcolor(th::bar_bg));
        row.push_back(text(" "));
        row.push_back(t(cell_right(pct(e.share), w_pct), e.share >= 0.20 ? th::bad : th::text));
        row.push_back(text(" "));
        row.push_back(t(cell_right(format_duration_ns(e.flame_ns), w_time), th::muted));
        out.push_back(highlight(hbox(std::move(row)), i == v.flame_cursor, focused, picking));
    }
    while (int(out.size()) < rows) out.push_back(text(""));
    std::string foot = " total " + duration_or_dash(total) + " \u00b7 " + std::to_string(n) + " layers \u00b7 exclusive time, nothing counted twice";
    out.push_back(t(fit_width(foot, inner), th::faint));
    std::string info = std::string(scope_name(v.flame_scope));
    if (v.flame_scope == FlameScope::Window) info += " " + std::to_string(s.limits().window_tokens) + " tok";
    info += " \u00b7 s: scope";
    return framed(Panel::Flame, info, std::move(out), w, h, focused);
}

// ---- chrome: tabs, key hints, status bar, help ----------------------------------------------
Element tab_strip(SessionState& s, const ViewState& v, int w) {
    Elements tabs;
    for (int i = 0; i < kPanelCount; ++i) {
        const Panel p = Panel(i);
        std::string label = " " + std::to_string(i + 1) + " " + std::string(panel_title(p));
        if (p == Panel::Anomalies && s.anomaly_total() != 0) label += " " + compact_count(double(s.anomaly_total()));
        label += " ";
        Element e = text(label);
        if (p == v.focus) e = e | bold | color(th::bg) | bgcolor(th::cyan);
        else if (p == Panel::Anomalies && s.anomaly_total() != 0) e = e | color(th::warn);
        else e = e | color(th::muted);
        tabs.push_back(e);
    }
    return hbox(std::move(tabs)) | size(WIDTH, EQUAL, w) | size(HEIGHT, EQUAL, 1);
}

std::string hint_text(const SessionState& s, const ViewState& v) {
    std::string h = v.replay ? "P play/pause \u00b7 \u2192 step \u00b7 </> speed \u00b7 r restart \u00b7 " : "";
    switch (v.focus) {
    case Panel::Topology: h += "j/k move \u00b7 Space fold \u00b7 Enter select \u00b7 +/- all"; break;
    case Panel::Stream: h += "j/k move \u00b7 PgUp/PgDn \u00b7 Home live \u00b7 Enter select"; break;
    case Panel::Attention: h += "[/] token"; break;
    case Panel::Metrics: h += "Enter in other panels picks the layer"; break;
    case Panel::Anomalies: h += "j/k move \u00b7 Enter jump to layer"; break;
    case Panel::Flame: h += "j/k move \u00b7 s scope \u00b7 Enter select"; break;
    }
    const AttnSelection a = resolve_attention(s, v);
    if (a.heads.size() > 1) h += " \u00b7 n/p head";
    h += " \u00b7 Tab panel \u00b7 f zoom \u00b7 c compare \u00b7 e/v export";
    return h;
}

// Fits " a · b · c" into cols columns by leaving out whole items from the end; " · …" (" …"
// when not even the first item fits) stands for the ones left out, so no key is ever shown cut.
std::string fit_items(const std::string& body, int cols) {
    if (display_width(body) <= cols) return body;
    const std::string sep = " \u00b7 ";
    const std::string more = sep + "\u2026";
    std::string kept;
    size_t pos = 0;
    while (pos <= body.size()) {
        const size_t end = std::min(body.find(sep, pos), body.size());
        std::string next = kept.empty() ? body.substr(pos, end - pos) : kept + sep + body.substr(pos, end - pos);
        if (display_width(next) + display_width(more) > cols) break;
        kept = std::move(next);
        pos = end + sep.size();
    }
    return kept.empty() ? fit_width(" \u2026", cols) : kept + more;
}

Element hint_line(const SessionState& s, const ViewState& v, const SourceStatus& st, int w) {
    const bool flash = !v.flash.empty() && st.now_ns >= v.flash_ns && st.now_ns - v.flash_ns < 3'000'000'000ull;
    if (flash) return t(cell(" \u25b6 " + v.flash, w), th::warn) | bold | size(WIDTH, EQUAL, w) | size(HEIGHT, EQUAL, 1);
    // "? help · q quit" always stays visible; the panel hints give way first, whole items at a time.
    const std::string tail = " \u00b7 ? help \u00b7 q quit";
    const std::string body = " " + hint_text(s, v);
    const int room = w - display_width(tail);
    const std::string line = room >= 8 ? fit_items(body, room) + tail : fit_width(" ? help \u00b7 q quit", w);
    return t(cell(line, w), th::muted) | size(WIDTH, EQUAL, w) | size(HEIGHT, EQUAL, 1);
}

Element status_bar(const SessionState& s, const SourceStatus& st, int w) {
    struct Seg {
        std::string text;
        Color c;
        bool bold;
        int priority; // lower = kept longer
    };
    std::vector<Seg> segs;
    const bool replay = st.mode == "replay";
    Color sc = st.state == "attached" || st.state == "playing" ? th::good
               : st.state == "stale" || st.state == "error"     ? th::bad
               : st.state == "ended"                            ? th::accent
                                                                : th::warn;
    std::string state = st.state;
    for (char& ch : state) ch = char(std::toupper(static_cast<unsigned char>(ch)));
    segs.push_back({std::string(" \u25cf ") + (replay ? "REPLAY " : "") + state + " ", sc, true, 0});
    if (!st.session.empty()) segs.push_back({display_safe(st.session) + " ", th::text, false, 1});
    if (st.producer_pid > 0) segs.push_back({"pid " + std::to_string(st.producer_pid) + " ", th::muted, false, 5});
    if (st.epoch != 0) segs.push_back({"epoch " + hex_short(st.epoch) + " ", th::faint, false, 8});
    if (replay) {
        segs.push_back({"\u2502 " + replay_speed_label(st.speed) + " ", th::cyan, true, 2});
        segs.push_back({"\u2502 " + compact_count(double(st.packets_read)) + "/" + compact_count(double(st.total)) + " ",
                        th::muted, false, 3});
        if (st.state == "error" && !st.detail.empty()) {
            segs.push_back({"\u2502 " + display_safe(st.detail) + " ", th::bad, true, 1});
        }
    }
    if (s.has_meta() && !s.manifest().model_id.empty()) {
        std::string m = "\u2502 " + display_safe(s.manifest().model_id);
        if (!s.manifest().dtype.empty()) m += " " + display_safe(s.manifest().dtype);
        segs.push_back({m + " ", th::violet, false, 3});
    }
    if (s.has_tokens() || s.max_token() != 0) {
        segs.push_back({"\u2502 tok " + std::to_string(s.latest_token()) + " ", th::text, false, 2});
    }
    segs.push_back({"\u2502 " + compact_count(st.rate_hz) + " pkt/s ", th::cyan, false, 2});
    if (!replay) {
        segs.push_back({"\u2502 read " + compact_count(double(st.packets_read)) + " ", th::muted, false, 4});
        segs.push_back({"drop " + grouped(st.dropped) + " ", st.dropped ? th::warn : th::muted, st.dropped != 0, 1});
        segs.push_back({"corrupt " + grouped(st.corrupt) + " ", st.corrupt ? th::bad : th::muted, st.corrupt != 0, 1});
    }
    if (st.sanitized) segs.push_back({"fixed " + grouped(st.sanitized) + " ", th::warn, false, 6});
    if (st.jsonl) segs.push_back({"\u2502 \u25cf JSONL ", th::accent, true, 1});
    if (st.csv) segs.push_back({"\u2502 \u25cf CSV ", th::accent, true, 1});
    if (!st.export_note.empty()) {
        segs.push_back({"\u2502 " + display_safe(st.export_note) + " ", st.export_error ? th::bad : th::muted, false, 7});
    }
    segs.push_back({"\u2502 ? help ", th::muted, false, 9});
    auto width_of = [&] {
        int sum = 0;
        for (const Seg& g : segs) sum += display_width(g.text);
        return sum;
    };
    while (width_of() > w && segs.size() > 1) {
        auto worst = std::max_element(segs.begin(), segs.end(), [](const Seg& a, const Seg& b) { return a.priority < b.priority; });
        if (worst->priority == 0) break;
        segs.erase(worst);
    }
    Elements out;
    int used = 0;
    for (const Seg& g : segs) {
        const std::string txt = fit_width(g.text, std::max(0, w - used));
        used += display_width(txt);
        Element e = text(txt) | color(g.c);
        if (g.bold) e = e | bold;
        out.push_back(e);
    }
    out.push_back(filler());
    return hbox(std::move(out)) | bgcolor(Color::RGB(12, 16, 26)) | size(WIDTH, EQUAL, w) | size(HEIGHT, EQUAL, 1);
}

// Draws its child, then clears the automerge flag of every cell it covers. FTXUI joins two
// adjacent box-drawing cells only when both carry that flag (Screen::ApplyShader, after the
// whole frame is drawn), so the help box's border never fuses with the panel borders under
// and around it.
class NoMerge : public Node {
public:
    explicit NoMerge(Element child) : Node(Elements{std::move(child)}) {}
    void ComputeRequirement() override {
        Node::ComputeRequirement();
        requirement_ = children_[0]->requirement();
    }
    void SetBox(Box box) override {
        Node::SetBox(box);
        children_[0]->SetBox(box);
    }
    void Render(Screen& screen) override {
        Node::Render(screen);
        for (int y = box_.y_min; y <= box_.y_max; ++y) {
            for (int x = box_.x_min; x <= box_.x_max; ++x) screen.PixelAt(x, y).automerge = false;
        }
    }
};

// Word-wraps s at its spaces into lines of at most cols cells; a word wider than a line is cut.
std::vector<std::string> wrap_words(std::string_view s, int cols) {
    cols = std::max(cols, 1);
    std::vector<std::string> lines;
    std::string line;
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == ' ') {
            ++i;
            continue;
        }
        size_t j = s.find(' ', i);
        if (j == std::string_view::npos) j = s.size();
        std::string word = fit_width(s.substr(i, j - i), cols);
        i = j;
        if (line.empty()) {
            line = std::move(word);
        } else if (display_width(line) + 1 + display_width(word) <= cols) {
            line += ' ';
            line += word;
        } else {
            lines.push_back(std::move(line));
            line = std::move(word);
        }
    }
    lines.push_back(std::move(line));
    return lines;
}

} // namespace

Element render_help(ViewState& v, int width, int height) {
    const std::vector<KeyBinding> keys = key_bindings(v.replay);
    // The box, border included: a 92-column dialog from 96 columns on; on a narrower terminal
    // the whole width, so it covers the panel's side borders instead of drawing a second
    // border just inside them.
    const int bw = width >= 96 ? 92 : std::max(width, 12);
    const int inner = bw - 2;
    int kw = 0;
    for (const KeyBinding& k : keys) kw = std::max(kw, display_width(k.keys));
    kw = std::min(kw + 2, inner / 2);          // the key column and its gap
    const int aw = std::max(inner - 2 - kw, 4); // the description column
    Elements lines;                            // the scrollable rows
    std::string_view group;
    for (const KeyBinding& k : keys) {
        if (lines.empty() || k.where != group) {
            group = k.where;
            std::string head(group);
            for (char& ch : head) ch = char(std::toupper(static_cast<unsigned char>(ch)));
            lines.push_back(t(" " + cell(head, inner - 1), th::violet) | bold);
        }
        const std::vector<std::string> wrapped = wrap_words(k.action, aw);
        for (size_t i = 0; i < wrapped.size(); ++i) {
            lines.push_back(hbox({t("  " + cell(i == 0 ? k.keys : std::string_view(), kw), th::cyan) | bold,
                                  t(cell(wrapped[i], aw), th::text)}));
        }
    }
    const int total = int(lines.size());
    const int room = std::max(height - 5, 2); // rows inside a box of height - 2, under the header
    const bool scrolls = total > room;
    const int body = scrolls ? room - 1 : total; // when scrolling, the last row counts what is hidden
    v.help_scroll = std::clamp(v.help_scroll, 0, total - body);
    v.help_rows = body;
    Elements rows;
    rows.push_back(t(" " + cell("Every key TensorTrace reacts to \u00b7 Esc or ? closes", inner - 1), th::muted));
    for (int i = 0; i < body; ++i) rows.push_back(lines[size_t(v.help_scroll + i)]);
    if (scrolls) {
        const int above = v.help_scroll;
        const int below = total - v.help_scroll - body;
        std::string more = " ";
        if (above > 0) more += "\u25b2 " + std::to_string(above) + " above";
        if (above > 0 && below > 0) more += " \u00b7 ";
        if (below > 0) more += "\u25bc " + std::to_string(below) + " below";
        more += " \u00b7 j/k PgUp/PgDn Home/End scroll";
        rows.push_back(t(cell(more, inner), th::faint));
    }
    const int bh = int(rows.size()) + 2;
    return std::make_shared<NoMerge>(
        window(hbox({text(" "), text("HELP") | bold | color(th::title_focus), text(" ")}), vbox(std::move(rows))) |
        color(th::border_focus) | bgcolor(Color::RGB(10, 14, 24)) | size(WIDTH, EQUAL, bw) |
        size(HEIGHT, EQUAL, bh) | clear_under);
}

// "x1", "x4", "x1/8", "x1.5"; "max" for 0 (as fast as possible).
std::string replay_speed_label(double speed) {
    if (!(speed > 0)) return "\u00d7max";
    char buf[32];
    const double inv = 1.0 / speed;
    if (speed < 1.0 && std::fabs(inv - std::round(inv)) < 1e-9) {
        std::snprintf(buf, sizeof buf, "\u00d71/%.0f", inv);
    } else {
        std::snprintf(buf, sizeof buf, "\u00d7%g", speed);
    }
    return buf;
}

// ---- public API ------------------------------------------------------------------------------
std::string_view panel_title(Panel p) noexcept {
    switch (p) {
    case Panel::Topology: return "TOPOLOGY";
    case Panel::Stream: return "STREAM";
    case Panel::Attention: return "ATTENTION";
    case Panel::Metrics: return "METRICS";
    case Panel::Anomalies: return "ANOMALIES";
    case Panel::Flame: return "FLAME";
    }
    return "?";
}

SessionLimits view_limits() noexcept {
    SessionLimits l;
    l.prefill_keep_tiles = 512; // e.g. 32 layers x 16 heads, or 128 layers x 4
    return l;
}

SessionLimits view_limits(const AnomalyConfig& anomaly, size_t drift_window) noexcept {
    SessionLimits l = view_limits();
    l.anomaly = anomaly;
    l.window_tokens = drift_window;
    return l;
}

SessionLimits live_limits(const TuiOptions& o) noexcept { return view_limits(o.anomaly, o.drift_window); }

LayoutMode layout_mode(int width, int height) noexcept {
    if (width < kMinWidth || height < kMinHeight) return LayoutMode::TooSmall;
    if (width >= kFullWidth && height >= kFullHeight) return LayoutMode::Full;
    return LayoutMode::Compact;
}

std::string display_safe(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            out += (c < 0x20 || c == 0x7f) ? '?' : char(c);
            ++i;
            continue;
        }
        const size_t n = utf8_sequence_length(s, i);
        if (n == 0) {
            out += "\xEF\xBF\xBD"; // U+FFFD
            ++i;
            continue;
        }
        uint32_t cp = 0;
        const auto b = [&](size_t k) { return uint32_t(static_cast<unsigned char>(s[i + k])); };
        if (n == 2) cp = ((b(0) & 0x1Fu) << 6) | (b(1) & 0x3Fu);
        else if (n == 3) cp = ((b(0) & 0x0Fu) << 12) | ((b(1) & 0x3Fu) << 6) | (b(2) & 0x3Fu);
        else cp = ((b(0) & 0x07u) << 18) | ((b(1) & 0x3Fu) << 12) | ((b(2) & 0x3Fu) << 6) | (b(3) & 0x3Fu);
        const bool bad = (cp >= 0x80 && cp <= 0x9F) || cp == 0x200E || cp == 0x200F || (cp >= 0x202A && cp <= 0x202E) ||
                         (cp >= 0x2066 && cp <= 0x2069) || cp == 0x2028 || cp == 0x2029 || cp == 0xFEFF;
        if (bad) out += '?';
        else out.append(s.substr(i, n));
        i += n;
    }
    return out;
}

int display_width(std::string_view s) { return std::max(0, ftxui::string_width(std::string(s))); }

std::string fit_width(std::string_view s, int cols) {
    if (cols <= 0) return "";
    std::string str(s);
    if (display_width(str) <= cols) return str;
    std::string out;
    int w = 0;
    for (const std::string& g : Utf8ToGlyphs(str)) {
        const int gw = std::max(0, string_width(g));
        if (w + gw > cols - 1) break;
        out += g;
        w += gw;
    }
    return out + "\u2026";
}

std::string fit_tail(std::string_view s, int cols) {
    if (cols <= 0) return "";
    std::string str(s);
    if (display_width(str) <= cols) return str;
    const std::vector<std::string> glyphs = Utf8ToGlyphs(str);
    std::vector<const std::string*> kept;
    int w = 0;
    for (auto it = glyphs.rbegin(); it != glyphs.rend(); ++it) {
        const int gw = std::max(0, string_width(*it));
        if (w + gw > cols - 1) break;
        kept.push_back(&*it);
        w += gw;
    }
    std::string out = "\u2026";
    for (auto it = kept.rbegin(); it != kept.rend(); ++it) out += **it;
    return out;
}

AttnSelection resolve_attention(const SessionState& s, const ViewState& v) {
    AttnSelection a;
    auto has_tiles = [&](const std::string& layer) { return !layer.empty() && !s.attention_tokens(layer).empty(); };
    std::string layer;
    if (has_tiles(v.attn_layer)) {
        layer = v.attn_layer;
    } else {
        const std::string m = resolve_metrics_layer(s, v);
        if (has_tiles(m)) {
            layer = m;
        } else if (const LayerSummary* ml = m.empty() ? nullptr : s.find_layer(m); ml && ml->layer_index >= 0) {
            // Another module of the same block: show that block's attention.
            for (const std::string& cand : s.attention_layers()) {
                const LayerSummary* cl = s.find_layer(cand);
                if (cl && cl->layer_index == ml->layer_index) {
                    layer = cand;
                    break;
                }
            }
        }
        if (layer.empty()) { // stable default: the lowest-index attention layer
            int32_t best = INT32_MAX;
            for (const std::string& cand : s.attention_layers()) {
                const LayerSummary* cl = s.find_layer(cand);
                const int32_t idx = cl && cl->layer_index >= 0 ? cl->layer_index : INT32_MAX - 1;
                if (layer.empty() || idx < best) {
                    best = idx;
                    layer = cand;
                }
            }
        }
    }
    if (layer.empty()) return a;
    const std::vector<uint64_t> tokens = s.attention_tokens(layer);
    if (tokens.empty()) return a;
    uint64_t token = tokens.back();
    if (v.attn_token && std::binary_search(tokens.begin(), tokens.end(), *v.attn_token)) token = *v.attn_token;
    a.layer = layer;
    a.token = token;
    a.heads = s.attention_heads(layer, token);
    if (a.heads.empty()) return a;
    a.head = std::binary_search(a.heads.begin(), a.heads.end(), v.attn_head) ? v.attn_head : a.heads.front();
    a.tile = s.attention(layer, token, a.head);
    return a;
}

std::string resolve_metrics_layer(const SessionState& s, const ViewState& v) {
    if (!v.selected_layer.empty() && s.find_layer(v.selected_layer)) return v.selected_layer;
    // The layer under the topology cursor.
    const auto& nodes = s.topology();
    // visible_nodes() is not const; the cursor is resolved against the last computed list via
    // the node order, so walk the visible tree the same way the topology panel does.
    std::vector<int32_t> stack(s.topology_roots().rbegin(), s.topology_roots().rend());
    int index = 0;
    while (!stack.empty()) {
        const int32_t id = stack.back();
        stack.pop_back();
        if (index == v.topo_cursor) {
            const TopologyNode& nd = nodes[size_t(id)];
            if (nd.layer >= 0 && size_t(nd.layer) < s.layers().size() && s.layers()[size_t(nd.layer)].packets > 0) {
                return s.layers()[size_t(nd.layer)].name;
            }
            break;
        }
        ++index;
        const TopologyNode& nd = nodes[size_t(id)];
        if (nd.expanded) {
            for (auto it = nd.children.rbegin(); it != nd.children.rend(); ++it) stack.push_back(*it);
        }
    }
    // Stable default: the session's biggest exclusive-time consumer.
    const std::vector<FlameEntry> fl = s.flame(FlameScope::Session);
    if (!fl.empty() && fl[0].layer >= 0 && size_t(fl[0].layer) < s.layers().size()) return s.layers()[size_t(fl[0].layer)].name;
    for (auto it = s.layers().rbegin(); it != s.layers().rend(); ++it) {
        if (it->packets > 0) return it->name;
    }
    return "";
}

Element render_panel(Panel p, SessionState& s, ViewState& v, const SourceStatus& st, int width, int height, bool focused) {
    (void)st;
    switch (p) {
    case Panel::Topology: return panel_topology(s, v, width, height, focused);
    case Panel::Stream: return panel_stream(s, v, width, height, focused);
    case Panel::Attention: return panel_attention(s, v, width, height, focused);
    case Panel::Metrics: return panel_metrics(s, v, width, height, focused);
    case Panel::Anomalies: return panel_anomalies(s, v, width, height, focused);
    case Panel::Flame: return panel_flame(s, v, width, height, focused);
    }
    return text("");
}

Element render_dashboard(SessionState& s, ViewState& v, const SourceStatus& st, int width, int height) {
    const int w = std::max(width, 1);
    const int h = std::max(height, 1);
    const LayoutMode mode = layout_mode(w, h);
    if (mode == LayoutMode::TooSmall) {
        Elements rows;
        const std::string dims = std::to_string(w) + "\u00d7" + std::to_string(h) + " < " + std::to_string(kMinWidth) +
                                 "\u00d7" + std::to_string(kMinHeight);
        rows.push_back(filler());
        rows.push_back(t(fit_width("terminal too small", w), th::warn) | bold | hcenter);
        rows.push_back(t(fit_width(dims, w), th::muted) | hcenter);
        rows.push_back(t(fit_width("q quits", w), th::muted) | hcenter);
        rows.push_back(filler());
        return vbox(std::move(rows)) | bgcolor(th::bg) | size(WIDTH, EQUAL, w) | size(HEIGHT, EQUAL, h);
    }
    Element body;
    if (v.zoom) {
        body = render_panel(v.focus, s, v, st, w, h - 2, true);
    } else if (mode == LayoutMode::Full) {
        const int H = h - 2;
        const int r1 = H * 34 / 100;
        const int r2 = H * 36 / 100;
        const int r3 = H - r1 - r2;
        const int tw = std::clamp(w * 30 / 100, 32, 52);
        const int mw = std::clamp(w * 42 / 100, 46, 72);
        const int lw = w / 2;
        auto P = [&](Panel p, int pw, int ph) { return render_panel(p, s, v, st, pw, ph, v.focus == p); };
        body = vbox({
            hbox({P(Panel::Topology, tw, r1), P(Panel::Stream, w - tw, r1)}),
            hbox({P(Panel::Attention, w - mw, r2), P(Panel::Metrics, mw, r2)}),
            hbox({P(Panel::Anomalies, lw, r3), P(Panel::Flame, w - lw, r3)}),
        });
    } else {
        body = vbox({tab_strip(s, v, w), render_panel(v.focus, s, v, st, w, h - 3, true)});
    }
    Element page = vbox({body, hint_line(s, v, st, w), status_bar(s, st, w)}) | bgcolor(th::bg) |
                   size(WIDTH, EQUAL, w) | size(HEIGHT, EQUAL, h);
    if (v.help) page = dbox({page, render_help(v, w, h) | center});
    return page;
}

} // namespace tt::tui
