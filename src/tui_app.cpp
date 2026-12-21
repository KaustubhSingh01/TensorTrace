#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <map>
#include <sstream>
#include <algorithm>
#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>
#include <deque>

#include "shm_protocol.hpp"
#include "tensortrace/exporters.hpp"

#include <ftxui/component/component.hpp>
#include <ftxui/component/screen_interactive.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/color.hpp>

using namespace ftxui;

static constexpr int MAX_STREAM    = 512;
static constexpr int MAX_ANOMALIES = 256;
static constexpr int TOPO_ROWS     = 16;
static constexpr int STREAM_ROWS   = 12;
static constexpr int ATTN_VR       = 8;
static constexpr int ATTN_VC       = 16;
static constexpr int FLAME_ROWS    = 16;
static constexpr int TOKEN_HISTORY = 64;

struct TreeNode {
    std::string full;
    std::string label;
    int  depth    = 0;
    bool expanded = true;
    bool is_leaf  = false;
    int  parent   = -1;
    std::vector<int> children;
};

struct LayerStat {
    uint64_t latency_ns = 0;
    float    mean       = 0;
    float    max_val    = 0;
    float    sparsity   = 0;
    uint64_t count      = 0;
};

struct TokenSnapshot {
    uint64_t token_id = 0;
    std::map<std::string, LayerStat> layers;
};

struct CompareEntry {
    std::string name;
    int         pkt_id = -1;
};

struct State {
    std::mutex mu;

    std::vector<LayerPacket>  stream;
    std::vector<LayerPacket>  anomalies;
    std::vector<TreeNode>     tree;
    std::map<std::string,int> tree_idx;
    std::vector<int>          vis;

    std::map<std::string, LayerStat>  flame_data;
    std::deque<TokenSnapshot>         token_history;
    uint64_t                          token_counter = 0;
    std::string                       last_first_layer;

    CompareEntry cmp_a;
    CompareEntry cmp_b;
    bool         compare_mode = false;
    bool         picking_cmp  = false;

    int  panel       = 0;
    int  topo_cur    = 0;
    int  topo_scroll = 0;
    int  str_scroll  = 0;
    int  attn_head   = 0;
    int  attn_pr     = 0;
    int  attn_pc     = 0;
    bool attn_full   = false;
    int  flame_scroll= 0;
    int  sel_id      = -1;

    uint64_t rhead      = 0;
    uint64_t total_seen = 0;
    bool     shm_ok     = false;
    bool     exp_jsonl  = false;
    bool     exp_csv    = false;
};

static RingBuffer*       g_ring = nullptr;
static int               g_fd   = -1;
static State             g_st;
static std::atomic<bool> g_run {true};
// Exports go to private files (audit L5): $XDG_RUNTIME_DIR/tensortrace or a fresh 0700
// mkdtemp directory, created 0600 with O_EXCL | O_NOFOLLOW (no fixed, guessable /tmp paths).
static tt::FileWriter    g_jsonl;
static tt::FileWriter    g_csv;
static std::string       g_export_note;

static bool shm_attach() {
    int fd = shm_open(SHM_NAME, O_RDWR, 0666);
    if (fd < 0) return false;
    void* p = mmap(nullptr, shm_total_size(), PROT_READ|PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { close(fd); return false; }
    g_ring = (RingBuffer*)p;
    g_fd   = fd;
    return true;
}

static void shm_detach() {
    if (g_ring)    { munmap(g_ring, shm_total_size()); g_ring = nullptr; }
    if (g_fd >= 0) { close(g_fd); g_fd = -1; }
}

static std::string fmt_clock(uint64_t ns) {
    uint64_t s  = ns / 1000000000ULL;
    uint64_t ms = (ns % 1000000000ULL) / 1000000ULL;
    char b[24];
    snprintf(b, sizeof(b), "%02llu:%02llu:%02llu.%03llu",
             (unsigned long long)(s/3600),
             (unsigned long long)((s%3600)/60),
             (unsigned long long)(s%60),
             (unsigned long long)ms);
    return b;
}

static std::string fmt_lat(uint64_t ns) {
    char b[24];
    if      (ns < 1000ULL)    snprintf(b, sizeof(b), "%llu ns",  (unsigned long long)ns);
    else if (ns < 1000000ULL) snprintf(b, sizeof(b), "%.2f us",  ns/1000.0);
    else                      snprintf(b, sizeof(b), "%.3f ms",  ns/1000000.0);
    return b;
}

static std::string fmt_float(float v, int prec=4) {
    char b[24]; snprintf(b, sizeof(b), "%.*f", prec, (double)v); return b;
}

static std::string shape_str(const LayerPacket& p) {
    std::string s = "[";
    for (int i=0; i<p.ndim; i++) { if (i) s+=","; s+=std::to_string(p.shape[i]); }
    return s + "]";
}

static std::string sparsity_bar(float s, int w=14) {
    int filled = std::min(w, (int)(s*w));
    std::string b;
    for (int i=0; i<filled; i++) b += "\xe2\x96\x88";
    for (int i=filled; i<w;  i++) b += "\xe2\x96\x91";
    return b;
}

static void rebuild_vis() {
    g_st.vis.clear();
    std::function<void(int)> walk = [&](int i){
        g_st.vis.push_back(i);
        if (g_st.tree[i].expanded)
            for (int c : g_st.tree[i].children) walk(c);
    };
    for (int i=0; i<(int)g_st.tree.size(); i++)
        if (g_st.tree[i].parent == -1) walk(i);
}

static void topo_insert(const char* full_name) {
    std::string full(full_name);
    if (g_st.tree_idx.count(full)) return;
    if (g_st.tree.size() >= 512)   return;
    std::vector<std::string> parts;
    std::stringstream ss(full);
    std::string tok;
    while (std::getline(ss, tok, '.')) parts.push_back(tok);
    std::string path;
    int parent = -1;
    for (size_t i=0; i<parts.size(); i++) {
        if (i) path += ".";
        path += parts[i];
        if (!g_st.tree_idx.count(path)) {
            TreeNode n;
            n.full    = path;
            n.label   = parts[i];
            n.depth   = (int)i;
            n.is_leaf = (i == parts.size()-1);
            n.parent  = parent;
            int idx   = (int)g_st.tree.size();
            g_st.tree_idx[path] = idx;
            g_st.tree.push_back(n);
            if (parent >= 0) g_st.tree[parent].children.push_back(idx);
        }
        parent = g_st.tree_idx[path];
    }
    rebuild_vis();
}

static void update_flame(const LayerPacket& p) {
    auto& s = g_st.flame_data[p.layer_name];
    s.latency_ns = (s.count == 0)
        ? p.latency_ns
        : (uint64_t)((s.latency_ns * s.count + p.latency_ns) / (s.count + 1));
    s.mean     = (s.count == 0) ? p.mean     : (s.mean     * s.count + p.mean)     / (s.count+1);
    s.max_val  = (s.count == 0) ? p.max_val  : std::max(s.max_val,  p.max_val);
    s.sparsity = (s.count == 0) ? p.sparsity : (s.sparsity * s.count + p.sparsity) / (s.count+1);
    s.count++;
}

static void update_token_tracking(const LayerPacket& p) {
    std::string name(p.layer_name);
    if (g_st.last_first_layer.empty() && !g_st.flame_data.empty())
        g_st.last_first_layer = g_st.flame_data.begin()->first;

    if (name == g_st.last_first_layer && g_st.token_counter > 0) {
        if ((int)g_st.token_history.size() >= TOKEN_HISTORY)
            g_st.token_history.pop_front();
        TokenSnapshot snap;
        snap.token_id = g_st.token_counter;
        for (auto& [k,v] : g_st.flame_data) snap.layers[k] = v;
        g_st.token_history.push_back(snap);
    }

    if (name == g_st.last_first_layer || g_st.last_first_layer.empty())
        g_st.token_counter++;
}

// RFC 8259 records (audit M7): names escaped, NaN/Inf written as null.
static void export_jsonl(const LayerPacket& p) {
    if (!g_jsonl.is_open()) return;
    std::string o = "{\"id\":";
    tt::json_append_uint(o, p.packet_id);
    o += ",\"ts\":";
    tt::json_append_uint(o, p.timestamp_ns);
    o += ",\"lat\":";
    tt::json_append_uint(o, p.latency_ns);
    o += ",\"name\":";
    tt::json_append_string(o, std::string_view(p.layer_name, strnlen(p.layer_name, sizeof p.layer_name)));
    o += ",\"kind\":";
    tt::json_append_int(o, (int)p.kind);
    o += ",\"dev\":";
    tt::json_append_int(o, (int)p.device);
    o += ",\"dtype\":";
    tt::json_append_int(o, (int)p.dtype);
    o += ",\"shape\":[";
    for (int i = 0; i < p.ndim && i < 8; i++) { if (i) o += ","; tt::json_append_int(o, p.shape[i]); }
    o += "],\"mean\":";
    tt::json_append_number(o, p.mean);
    o += ",\"max\":";
    tt::json_append_number(o, p.max_val);
    o += ",\"min\":";
    tt::json_append_number(o, p.min_val);
    o += ",\"sparsity\":";
    tt::json_append_number(o, p.sparsity);
    o += ",\"anomaly\":";
    tt::json_append_int(o, (int)p.anomaly);
    o += "}";
    g_jsonl.write_line(o);
}

static void export_csv(const LayerPacket& p) {
    if (!g_csv.is_open()) return;
    std::string o = std::to_string(p.packet_id) + "," + std::to_string(p.timestamp_ns) + "," +
                    std::to_string(p.latency_ns) + ",";
    tt::csv_append_field(o, std::string_view(p.layer_name, strnlen(p.layer_name, sizeof p.layer_name)));
    o += ",";
    o += layer_kind_str(p.kind);
    o += ",";
    o += device_kind_str(p.device, p.device_index);
    o += ",";
    o += dtype_str(p.dtype);
    for (float v : {p.mean, p.max_val, p.min_val, p.sparsity}) {
        o += ",";
        if (std::isnan(v)) o += "nan";
        else if (std::isinf(v)) o += v > 0 ? "inf" : "-inf";
        else o += std::to_string(v);
    }
    o += "," + std::to_string((int)p.anomaly) + "\r\n";
    g_csv.write(o);
}

// Opens a new private export file; on failure the reason is shown in the status bar.
static bool open_export(tt::FileWriter& w, const char* ext) {
    std::string err, path;
    const std::string dir = tt::private_export_dir(&err);
    const int fd = dir.empty() ? -1 : tt::create_unique_export_file(dir, "tensortrace", ext, &path, &err);
    if (fd < 0) {
        g_export_note = "export failed: " + err;
        return false;
    }
    w = tt::FileWriter(fd);
    g_export_note = path;
    return true;
}

static void poll_thread() {
    while (g_run.load()) {
        if (!g_ring) { shm_attach(); std::this_thread::sleep_for(std::chrono::milliseconds(300)); continue; }
        uint64_t whead = g_ring->write_head.load(std::memory_order_acquire);
        {
            std::lock_guard<std::mutex> lk(g_st.mu);
            while (g_st.rhead < whead) {
                LayerPacket pkt = g_ring->slots[g_st.rhead % RING_CAPACITY];
                g_st.rhead++;
                g_st.total_seen++;

                g_st.stream.push_back(pkt);
                if ((int)g_st.stream.size() > MAX_STREAM)
                    g_st.stream.erase(g_st.stream.begin());

                if (pkt.anomaly != AnomalyFlag::None) {
                    g_st.anomalies.push_back(pkt);
                    if ((int)g_st.anomalies.size() > MAX_ANOMALIES)
                        g_st.anomalies.erase(g_st.anomalies.begin());
                }

                topo_insert(pkt.layer_name);
                update_flame(pkt);
                update_token_tracking(pkt);

                if (g_st.exp_jsonl) export_jsonl(pkt);
                if (g_st.exp_csv)   export_csv(pkt);
            }
            g_st.shm_ok = true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

static Color kind_col(LayerKind k) {
    switch(k) {
        case LayerKind::Attention:  return Color::Cyan;
        case LayerKind::MLP:        return Color::Green;
        case LayerKind::LayerNorm:  return Color::Blue;
        case LayerKind::Embedding:  return Color::Magenta;
        case LayerKind::Linear:     return Color::Yellow;
        case LayerKind::Activation: return Color::GreenLight;
        default:                    return Color::GrayLight;
    }
}

static Color anom_col(AnomalyFlag f) {
    switch(f) {
        case AnomalyFlag::NaNDetected:
        case AnomalyFlag::InfDetected: return Color::Red;
        case AnomalyFlag::OutlierMax:
        case AnomalyFlag::OutlierMin:  return Color::Yellow;
        case AnomalyFlag::OOMFallback: return Color::Magenta;
        default:                       return Color::White;
    }
}

static Color lat_color(uint64_t ns, uint64_t max_ns) {
    if (max_ns == 0) return Color::GrayDark;
    float ratio = (float)ns / (float)max_ns;
    if (ratio > 0.75f) return Color::Red;
    if (ratio > 0.40f) return Color::Yellow;
    return Color::Green;
}

static std::string attn_glyph(float v, float lo, float hi) {
    if (hi <= lo) return " ";
    float n = (v-lo)/(hi-lo);
    if (n < 0.15f) return " ";
    if (n < 0.35f) return "\xe2\x96\x91";
    if (n < 0.55f) return "\xe2\x96\x92";
    if (n < 0.75f) return "\xe2\x96\x93";
    return "\xe2\x96\x88";
}

static Element panel_topology() {
    std::lock_guard<std::mutex> lk(g_st.mu);
    Elements rows;
    rows.push_back(hbox({
        text("\xe2\x96\x8c") | color(Color::Cyan),
        text(" MODEL TOPOLOGY") | bold | color(Color::Cyan),
        filler(),
        text(std::to_string(g_st.tree.size()) + " nodes ") | dim | color(Color::GrayDark),
    }));
    rows.push_back(separator());

    if (g_st.vis.empty()) {
        rows.push_back(text("  waiting for model data...") | dim | color(Color::GrayDark));
        rows.push_back(filler());
        rows.push_back(text(" [j/k] nav  [Spc] expand  [C] compare") | dim | color(Color::GrayDark));
        return vbox(std::move(rows)) | border;
    }

    int n   = (int)g_st.vis.size();
    int cur = std::min(g_st.topo_cur, n-1);
    int s   = g_st.topo_scroll;
    int end = std::min(n, s + TOPO_ROWS);

    for (int vi=s; vi<end; vi++) {
        const TreeNode& nd = g_st.tree[g_st.vis[vi]];
        std::string indent(nd.depth*2, ' ');
        std::string arrow = nd.is_leaf ? " \xe2\x97\x8f" : (nd.expanded ? " \xe2\x96\xbc" : " \xe2\x96\xba");

        bool is_cmp_a = (nd.full == g_st.cmp_a.name);
        bool is_cmp_b = (nd.full == g_st.cmp_b.name);
        std::string tag = is_cmp_a ? " [A]" : (is_cmp_b ? " [B]" : "");
        std::string line = indent + arrow + " " + nd.label + tag;

        bool is_cur = (vi == cur);
        Element e   = text(line);
        if      (is_cur && g_st.picking_cmp) e = e | bold | color(Color::Black) | bgcolor(Color::Yellow);
        else if (is_cur)     e = e | bold | color(Color::Black) | bgcolor(Color::Cyan);
        else if (is_cmp_a)   e = e | bold | color(Color::Yellow);
        else if (is_cmp_b)   e = e | bold | color(Color::Magenta);
        else if (nd.is_leaf) e = e | color(Color::GreenLight);
        else if (nd.depth==0)e = e | bold | color(Color::White);
        else                 e = e | color(Color::GrayLight);
        rows.push_back(e);
    }

    if (n > end)
        rows.push_back(text("  +" + std::to_string(n-end) + " more...") | dim | color(Color::GrayDark));

    rows.push_back(filler());
    std::string hint = g_st.picking_cmp
        ? " picking compare target — [Spc] select  [Esc] cancel"
        : " [j/k] nav  [Spc] pin  [C] compare [A/B]";
    rows.push_back(text(hint) | dim | color(g_st.picking_cmp ? Color::Yellow : Color::GrayDark));
    return vbox(std::move(rows)) | border;
}

static Element panel_stream() {
    std::lock_guard<std::mutex> lk(g_st.mu);
    Elements rows;
    rows.push_back(hbox({
        text("\xe2\x96\x8c") | color(Color::Cyan),
        text(" LIVE PACKET STREAM") | bold | color(Color::Cyan),
        filler(),
        text("total: " + std::to_string(g_st.total_seen) + " ") | dim | color(Color::GrayDark),
    }));
    rows.push_back(hbox({
        text("  ID  ") | bold | color(Color::GrayDark),
        text("\xe2\x94\x82") | color(Color::GrayDark),
        text(" TIMESTAMP    ") | bold | color(Color::GrayDark),
        text("\xe2\x94\x82") | color(Color::GrayDark),
        text(" TYPE        ") | bold | color(Color::GrayDark),
        text("\xe2\x94\x82") | color(Color::GrayDark),
        text(" DEVICE          ") | bold | color(Color::GrayDark),
        text("\xe2\x94\x82") | color(Color::GrayDark),
        text(" LATENCY") | bold | color(Color::GrayDark),
    }));
    rows.push_back(separator());

    int n   = (int)g_st.stream.size();
    int end = n - g_st.str_scroll;
    if (end < 0) end = 0;
    int start = end - STREAM_ROWS;
    if (start < 0) start = 0;

    for (int i=end-1; i>=start; i--) {
        const LayerPacket& p = g_st.stream[i];
        char id_s[8]; snprintf(id_s, sizeof(id_s), " %4llu ", (unsigned long long)(p.packet_id%10000));
        bool hi_lat  = p.latency_ns > 5000000ULL;
        bool selected= ((int)p.packet_id == g_st.sel_id);

        auto row = hbox({
            text(id_s) | color(Color::GrayDark),
            text("\xe2\x94\x82") | color(Color::GrayDark),
            text(" " + fmt_clock(p.timestamp_ns) + " ") | color(Color::GrayLight),
            text("\xe2\x94\x82") | color(Color::GrayDark),
            text(" "),
            text(layer_kind_str(p.kind)) | color(kind_col(p.kind)) | size(WIDTH, EQUAL, 11),
            text(" \xe2\x94\x82") | color(Color::GrayDark),
            text(" "),
            text(device_kind_str(p.device, p.device_index))
                | color(p.device==DeviceKind::CUDA ? Color::Green : Color::Yellow)
                | size(WIDTH, EQUAL, 15),
            text(" \xe2\x94\x82") | color(Color::GrayDark),
            text(" " + fmt_lat(p.latency_ns)) | color(hi_lat ? Color::Red : Color::GrayLight),
        });

        if      (selected)                        rows.push_back(row | bgcolor(Color::RGB(0,40,70)));
        else if (p.anomaly != AnomalyFlag::None)  rows.push_back(row | bgcolor(Color::RGB(50,10,10)));
        else                                      rows.push_back(row);
    }

    rows.push_back(filler());
    rows.push_back(text(" [\xe2\x86\x91/\xe2\x86\x93] scroll") | dim | color(Color::GrayDark));
    return vbox(std::move(rows)) | border;
}

static Element panel_attention() {
    std::lock_guard<std::mutex> lk(g_st.mu);
    Elements rows;

    const LayerPacket* pkt = nullptr;
    if (g_st.sel_id >= 0)
        for (auto& p : g_st.stream)
            if ((int)p.packet_id == g_st.sel_id && p.has_attn) { pkt=&p; break; }
    if (!pkt)
        for (int i=(int)g_st.stream.size()-1; i>=0; i--)
            if (g_st.stream[i].has_attn) { pkt=&g_st.stream[i]; break; }

    rows.push_back(hbox({
        text("\xe2\x96\x8c") | color(Color::Cyan),
        text(" ATTENTION MATRIX") | bold | color(Color::Cyan),
        text("  head:[") | color(Color::GrayDark),
        text(std::to_string(g_st.attn_head)) | bold | color(Color::Yellow),
        text("]") | color(Color::GrayDark),
        filler(),
        text(g_st.attn_full ? " [F] exit full " : " [F] fullscreen ") | dim | color(Color::GrayDark),
    }));
    rows.push_back(separator());

    if (!pkt) {
        rows.push_back(text("  no attention data — select an attn layer with [Space]") | dim | color(Color::GrayDark));
        rows.push_back(filler());
        rows.push_back(text(" [n/p] cycle head  [hjkl] pan  [F] fullscreen") | dim | color(Color::GrayDark));
        return vbox(std::move(rows)) | border;
    }

    int R = pkt->attn_rows, C = pkt->attn_cols;
    int pr = std::min(g_st.attn_pr, std::max(0,R-1));
    int pc = std::min(g_st.attn_pc, std::max(0,C-1));
    int vr = std::min(ATTN_VR, R-pr);
    int vc = std::min(ATTN_VC, C-pc);

    float lo = pkt->attn[pr*C+pc], hi = lo;
    for (int r=pr; r<pr+vr; r++) {
        for (int c=pc; c<pc+vc; c++) {
            float v = pkt->attn[r*C+c];
            if (v<lo) lo=v;
            if (v>hi) hi=v;
        }
    }

    Elements col_hdr;
    col_hdr.push_back(text("      ") | color(Color::GrayDark));
    for (int c=pc; c<pc+vc; c++) {
        char b[8]; snprintf(b, sizeof(b), "%2d ", c & 0xFF);
        col_hdr.push_back(text(b) | color(Color::GrayDark));
    }
    rows.push_back(hbox(std::move(col_hdr)));

    for (int r=pr; r<pr+vr; r++) {
        Elements rel;
        char rb[8]; snprintf(rb, sizeof(rb), "  %2d  ", r & 0xFF);
        rel.push_back(text(rb) | color(Color::GrayDark));
        for (int c=pc; c<pc+vc; c++) {
            float v    = pkt->attn[r*C+c];
            float norm = (hi>lo) ? (v-lo)/(hi-lo) : 0.f;
            Color col  = norm>0.75f ? Color::White :
                         norm>0.5f  ? Color::Cyan  :
                         norm>0.25f ? Color::Blue  : Color::GrayDark;
            rel.push_back(text(attn_glyph(v,lo,hi)+"  ") | color(col));
        }
        rows.push_back(hbox(std::move(rel)));
    }

    rows.push_back(separator());
    rows.push_back(hbox({
        text("  range:[") | dim | color(Color::GrayDark),
        text(fmt_float(lo,3)) | color(Color::Blue),
        text("\xe2\x86\x92") | color(Color::GrayDark),
        text(fmt_float(hi,3)) | color(Color::White),
        text("]") | color(Color::GrayDark),
        filler(),
        text(" [n/p] head  [hjkl] pan ") | dim | color(Color::GrayDark),
    }));
    return vbox(std::move(rows)) | border;
}

static Element panel_metrics() {
    std::lock_guard<std::mutex> lk(g_st.mu);

    if (g_st.compare_mode && g_st.cmp_a.pkt_id >= 0 && g_st.cmp_b.pkt_id >= 0) {
        const LayerPacket* pa = nullptr;
        const LayerPacket* pb = nullptr;
        for (auto& p : g_st.stream) {
            if ((int)p.packet_id == g_st.cmp_a.pkt_id) pa = &p;
            if ((int)p.packet_id == g_st.cmp_b.pkt_id) pb = &p;
        }

        Elements rows;
        rows.push_back(hbox({
            text("\xe2\x96\x8c") | color(Color::Cyan),
            text(" LAYER COMPARE MODE") | bold | color(Color::Cyan),
            filler(),
            text(" [C] exit compare ") | dim | color(Color::GrayDark),
        }));
        rows.push_back(separator());

        if (!pa || !pb) {
            rows.push_back(text("  pin both [A] and [B] layers first") | dim | color(Color::GrayDark));
            rows.push_back(filler());
            return vbox(std::move(rows)) | border;
        }

        auto row2 = [&](const std::string& label, const std::string& va, const std::string& vb,
                        Color ca=Color::White, Color cb=Color::White) {
            return hbox({
                text(" " + label) | color(Color::GrayDark) | size(WIDTH, EQUAL, 12),
                text(va) | color(ca) | size(WIDTH, EQUAL, 16),
                text("\xe2\x94\x82") | color(Color::GrayDark),
                text(vb) | color(cb),
            });
        };

        rows.push_back(hbox({
            text(" ") | size(WIDTH, EQUAL, 12),
            text("[A] " + std::string(pa->layer_name)) | bold | color(Color::Yellow) | size(WIDTH, EQUAL, 16),
            text("\xe2\x94\x82") | color(Color::GrayDark),
            text("[B] " + std::string(pb->layer_name)) | bold | color(Color::Magenta),
        }));
        rows.push_back(separator());

        rows.push_back(row2("Kind    :", layer_kind_str(pa->kind), layer_kind_str(pb->kind),
                            kind_col(pa->kind), kind_col(pb->kind)));
        rows.push_back(row2("Shape   :", shape_str(*pa), shape_str(*pb)));
        rows.push_back(row2("Dtype   :", dtype_str(pa->dtype), dtype_str(pb->dtype)));
        rows.push_back(separator());

        bool lat_a_hi = pa->latency_ns > pb->latency_ns;
        rows.push_back(row2("Latency :", fmt_lat(pa->latency_ns), fmt_lat(pb->latency_ns),
                            lat_a_hi ? Color::Red : Color::GreenLight,
                            lat_a_hi ? Color::GreenLight : Color::Red));
        rows.push_back(row2("Mean    :", fmt_float(pa->mean), fmt_float(pb->mean)));
        rows.push_back(row2("Max     :", fmt_float(pa->max_val), fmt_float(pb->max_val),
                            pa->max_val > 6.f ? Color::Red : Color::White,
                            pb->max_val > 6.f ? Color::Red : Color::White));
        rows.push_back(row2("Sparsity:", fmt_float(pa->sparsity,2), fmt_float(pb->sparsity,2)));

        float lat_diff = (pb->latency_ns > 0)
            ? ((float)pa->latency_ns / (float)pb->latency_ns - 1.f) * 100.f
            : 0.f;
        char diff_s[32]; snprintf(diff_s, sizeof(diff_s), "%+.1f%%", lat_diff);
        rows.push_back(separator());
        rows.push_back(hbox({
            text(" \xe2\x96\xb3 Latency:") | color(Color::GrayDark) | size(WIDTH, EQUAL, 12),
            text(diff_s) | bold | color(lat_diff > 0 ? Color::Red : Color::Green),
            text("  (A vs B)") | color(Color::GrayDark),
        }));
        rows.push_back(filler());
        return vbox(std::move(rows)) | border;
    }

    Elements rows;
    rows.push_back(hbox({
        text("\xe2\x96\x8c") | color(Color::Cyan),
        text(" RUNTIME METRICS") | bold | color(Color::Cyan),
        filler(),
        text(g_st.token_counter > 0
            ? " tok:" + std::to_string(g_st.token_counter) + " "
            : " ") | dim | color(Color::GrayDark),
    }));
    rows.push_back(separator());

    const LayerPacket* pkt = nullptr;
    if (g_st.sel_id >= 0)
        for (auto& p : g_st.stream)
            if ((int)p.packet_id == g_st.sel_id) { pkt=&p; break; }
    if (!pkt && !g_st.stream.empty()) pkt = &g_st.stream.back();

    if (!pkt) {
        rows.push_back(text("  no data yet") | dim | color(Color::GrayDark));
        rows.push_back(filler());
        return vbox(std::move(rows)) | border;
    }

    bool hi_lat = pkt->latency_ns > 5000000ULL;
    bool hi_max = pkt->max_val > 6.0f;
    bool lo_min = pkt->min_val < -6.0f;

    auto kv = [&](const std::string& k, Element v) {
        return hbox({ text(" " + k) | color(Color::GrayDark) | size(WIDTH, EQUAL, 12), v });
    };

    rows.push_back(kv("Layer   :", text(pkt->layer_name) | bold | color(Color::White)));
    rows.push_back(kv("Kind    :", text(layer_kind_str(pkt->kind)) | color(kind_col(pkt->kind))));
    rows.push_back(kv("Shape   :", text(shape_str(*pkt)) | color(Color::GreenLight)));
    rows.push_back(kv("Dtype   :", text(dtype_str(pkt->dtype)) | color(Color::Yellow)));
    rows.push_back(kv("Device  :", text(device_kind_str(pkt->device, pkt->device_index))
        | color(pkt->device==DeviceKind::CUDA ? Color::Green : Color::Yellow)));
    rows.push_back(separator());
    rows.push_back(kv("Mean    :", text(fmt_float(pkt->mean)) | color(Color::White)));
    rows.push_back(kv("Max     :", hbox({
        text(fmt_float(pkt->max_val)) | color(hi_max ? Color::Red : Color::White),
        text(hi_max ? "  \xe2\x9a\xa0" : "") | color(Color::Yellow),
    })));
    rows.push_back(kv("Min     :", hbox({
        text(fmt_float(pkt->min_val)) | color(lo_min ? Color::Red : Color::White),
        text(lo_min ? "  \xe2\x9a\xa0" : "") | color(Color::Yellow),
    })));
    rows.push_back(separator());
    rows.push_back(kv("Sparsity:", hbox({
        text(sparsity_bar(pkt->sparsity)) | color(Color::Cyan),
        text(" " + std::to_string((int)(pkt->sparsity*100)) + "%") | color(Color::White),
    })));
    rows.push_back(kv("Latency :", hbox({
        text(fmt_lat(pkt->latency_ns)) | color(hi_lat ? Color::Red : Color::GreenLight),
        text(hi_lat ? "  \xe2\x9a\xa0 HIGH" : "  \xe2\x9c\x93") | color(hi_lat ? Color::Yellow : Color::GrayDark),
    })));

    if (!g_st.token_history.empty()) {
        rows.push_back(separator());
        rows.push_back(text(" TOKEN DRIFT") | bold | color(Color::Cyan));
        std::string layer_name(pkt->layer_name);
        int history_count = (int)g_st.token_history.size();
        if (history_count >= 2) {
            auto& first = g_st.token_history.front();
            auto& last  = g_st.token_history.back();
            auto it_f   = first.layers.find(layer_name);
            auto it_l   = last.layers.find(layer_name);
            if (it_f != first.layers.end() && it_l != last.layers.end()) {
                float sp_drift = it_l->second.sparsity - it_f->second.sparsity;
                float mx_drift = it_l->second.max_val  - it_f->second.max_val;
                char sp_s[24], mx_s[24];
                snprintf(sp_s, sizeof(sp_s), "%+.3f", sp_drift);
                snprintf(mx_s, sizeof(mx_s), "%+.3f", mx_drift);
                bool sp_warn = fabsf(sp_drift) > 0.15f;
                bool mx_warn = fabsf(mx_drift) > 1.0f;
                rows.push_back(hbox({
                    text(" Sparsity\xe2\x96\xb3:") | color(Color::GrayDark) | size(WIDTH, EQUAL, 12),
                    text(sp_s) | color(sp_warn ? Color::Yellow : Color::GrayLight),
                    text(sp_warn ? "  \xe2\x9a\xa0 drift" : "") | color(Color::Yellow),
                }));
                rows.push_back(hbox({
                    text(" MaxAct\xe2\x96\xb3:") | color(Color::GrayDark) | size(WIDTH, EQUAL, 12),
                    text(mx_s) | color(mx_warn ? Color::Red : Color::GrayLight),
                    text(mx_warn ? "  \xe2\x9a\xa0 drift" : "") | color(Color::Red),
                }));
                rows.push_back(hbox({
                    text(" Samples:") | color(Color::GrayDark) | size(WIDTH, EQUAL, 12),
                    text(std::to_string(history_count) + " tokens") | color(Color::GrayDark),
                }));
            }
        }
    }

    rows.push_back(filler());
    return vbox(std::move(rows)) | border;
}

static Element panel_anomalies() {
    std::lock_guard<std::mutex> lk(g_st.mu);
    Elements rows;
    rows.push_back(hbox({
        text("\xe2\x96\x8c") | color(Color::Red),
        text(" ANOMALY LEDGER") | bold | color(Color::Red),
        filler(),
        text(std::to_string(g_st.anomalies.size()) + " events ") | dim | color(Color::GrayDark),
    }));
    rows.push_back(separator());

    if (g_st.anomalies.empty()) {
        rows.push_back(text("  \xe2\x9c\x93 no anomalies detected") | color(Color::GreenLight));
        rows.push_back(filler());
        return vbox(std::move(rows)) | border;
    }

    int n = (int)g_st.anomalies.size();
    int s = std::max(0, n-10);
    for (int i=n-1; i>=s; i--) {
        const LayerPacket& p = g_st.anomalies[i];
        bool fatal = (p.anomaly==AnomalyFlag::NaNDetected || p.anomaly==AnomalyFlag::InfDetected);
        rows.push_back(hbox({
            text(fatal ? " \xe2\x9c\x96 " : " \xe2\x9a\xa0 ") | bold | color(anom_col(p.anomaly)),
            text(fmt_clock(p.timestamp_ns) + " ") | color(Color::GrayLight),
            text(std::string(anomaly_str(p.anomaly)) + " ") | bold | color(anom_col(p.anomaly)),
            text(p.layer_name) | color(Color::GrayDark),
        }));
    }
    rows.push_back(filler());
    return vbox(std::move(rows)) | border;
}

static Element panel_flame() {
    std::lock_guard<std::mutex> lk(g_st.mu);
    Elements rows;
    rows.push_back(hbox({
        text("\xe2\x96\x8c") | color(Color::Yellow),
        text(" LATENCY FLAME GRAPH") | bold | color(Color::Yellow),
        filler(),
        text(std::to_string(g_st.flame_data.size()) + " layers ") | dim | color(Color::GrayDark),
    }));
    rows.push_back(separator());

    if (g_st.flame_data.empty()) {
        rows.push_back(text("  collecting data...") | dim | color(Color::GrayDark));
        rows.push_back(filler());
        rows.push_back(text(" [j/k] scroll") | dim | color(Color::GrayDark));
        return vbox(std::move(rows)) | border;
    }

    uint64_t max_lat = 0;
    uint64_t total_lat = 0;
    for (auto& [name, stat] : g_st.flame_data) {
        if (stat.latency_ns > max_lat) max_lat = stat.latency_ns;
        total_lat += stat.latency_ns;
    }

    std::vector<std::pair<uint64_t,std::string>> sorted;
    for (auto& [name, stat] : g_st.flame_data)
        sorted.push_back({stat.latency_ns, name});
    std::sort(sorted.rbegin(), sorted.rend());

    int n   = (int)sorted.size();
    int s   = g_st.flame_scroll;
    int end = std::min(n, s + FLAME_ROWS);
    constexpr int BAR_W = 28;

    for (int i=s; i<end; i++) {
        auto& [lat, name] = sorted[i];
        int bar_fill = (max_lat > 0) ? (int)((float)lat / max_lat * BAR_W) : 0;
        if (bar_fill > BAR_W) bar_fill = BAR_W;
        float pct = (total_lat > 0) ? (float)lat / total_lat * 100.f : 0.f;

        std::string bar;
        for (int b=0; b<bar_fill; b++)      bar += "\xe2\x96\x88";
        for (int b=bar_fill; b<BAR_W; b++)  bar += "\xe2\x96\x91";

        std::string short_name = name.size() > 22 ? "..." + name.substr(name.size()-19) : name;
        char pct_s[12]; snprintf(pct_s, sizeof(pct_s), "%5.1f%%", pct);

        Color bc = lat_color(lat, max_lat);
        rows.push_back(hbox({
            text(" ") ,
            text(short_name) | color(Color::GrayLight) | size(WIDTH, EQUAL, 22),
            text(" \xe2\x94\x82 ") | color(Color::GrayDark),
            text(bar) | color(bc),
            text(" \xe2\x94\x82 ") | color(Color::GrayDark),
            text(pct_s) | bold | color(bc),
            text("  ") ,
            text(fmt_lat(lat)) | color(Color::GrayDark),
        }));
    }

    if (n > end)
        rows.push_back(text("  +" + std::to_string(n-end) + " more  [j] scroll") | dim | color(Color::GrayDark));

    rows.push_back(separator());
    rows.push_back(hbox({
        text("  total inference: ") | color(Color::GrayDark),
        text(fmt_lat(total_lat)) | bold | color(Color::White),
        text("   top bottleneck: ") | color(Color::GrayDark),
        text(sorted.empty() ? "" : sorted[0].second) | bold | color(Color::Red),
    }));
    rows.push_back(text(" [j/k] scroll  avg over all captured tokens") | dim | color(Color::GrayDark));
    return vbox(std::move(rows)) | border;
}

static Element statusbar() {
    static const char* names[] = {"TOPOLOGY","STREAM","ATTN","METRICS","ANOMALIES","FLAME"};
    Elements items;
    items.push_back(text("  ") | color(Color::GrayDark));
    for (int i=0; i<6; i++) {
        std::string lbl = std::string(" ") + names[i] + " ";
        if (i == g_st.panel)
            items.push_back(text(lbl) | bold | color(Color::Black) | bgcolor(Color::Cyan));
        else
            items.push_back(text(lbl) | color(Color::GrayDark));
        items.push_back(text("  ") | color(Color::GrayDark));
    }
    items.push_back(filler());
    if (g_st.exp_jsonl) items.push_back(text(" JSONL ") | bold | color(Color::Red));
    if (g_st.exp_csv)   items.push_back(text(" CSV ")  | bold | color(Color::Magenta));
    if (!g_export_note.empty()) items.push_back(text(" " + g_export_note + " ") | color(Color::GrayDark));
    items.push_back(text(g_st.shm_ok ? " \xe2\x97\x8f live " : " \xe2\x97\x8b wait ")
        | color(g_st.shm_ok ? Color::Green : Color::Yellow));
    items.push_back(text("  [Tab] panel  [E] JSONL  [V] CSV  [C] compare  [Q] quit  ")
        | color(Color::GrayDark));
    return hbox(std::move(items)) | bgcolor(Color::RGB(15,15,15));
}

int main() {
    std::thread poller(poll_thread);
    auto screen = ScreenInteractive::Fullscreen();

    auto body = Renderer([&]{
        if (g_st.attn_full)
            return vbox({ panel_attention() | flex, statusbar() });
        return vbox({
            hbox({
                panel_topology() | size(WIDTH, EQUAL, 36),
                panel_stream()   | flex,
            }) | size(HEIGHT, EQUAL, 18),
            panel_attention() | size(HEIGHT, EQUAL, 12),
            hbox({
                panel_metrics()   | flex,
                panel_anomalies() | flex,
            }) | size(HEIGHT, EQUAL, 13),
            panel_flame() | size(HEIGHT, EQUAL, 10),
            statusbar(),
        });
    });

    auto ui = CatchEvent(body, [&](Event e) {
        if (e == Event::Character('q') || e == Event::Character('Q')) {
            g_run = false; screen.ExitLoopClosure()(); return true;
        }
        if (e == Event::Tab) {
            g_st.panel = (g_st.panel + 1) % 6; return true;
        }
        if (e == Event::Character('e') || e == Event::Character('E')) {
            std::lock_guard<std::mutex> lk(g_st.mu);
            if (!g_st.exp_jsonl) {
                if (open_export(g_jsonl, ".jsonl")) {
                    tt::RunManifest m;
                    m.backend = "v1-shm";
                    m.session = SHM_NAME;
                    g_jsonl.write_line(tt::jsonl_header_line(m, (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::system_clock::now().time_since_epoch()).count()));
                }
                g_st.exp_jsonl = g_jsonl.is_open();
            } else {
                g_jsonl.close(); g_st.exp_jsonl = false;
            }
            return true;
        }
        if (e == Event::Character('v') || e == Event::Character('V')) {
            std::lock_guard<std::mutex> lk(g_st.mu);
            if (!g_st.exp_csv) {
                if (open_export(g_csv, ".csv"))
                    g_csv.write("id,timestamp_ns,latency_ns,layer,kind,device,dtype,"
                                "mean,max,min,sparsity,anomaly\r\n");
                g_st.exp_csv = g_csv.is_open();
            } else {
                g_csv.close(); g_st.exp_csv = false;
            }
            return true;
        }
        if (e == Event::Character('c') || e == Event::Character('C')) {
            if (g_st.compare_mode) {
                g_st.compare_mode = false;
                g_st.picking_cmp  = false;
            } else {
                g_st.picking_cmp = true;
                g_st.panel = 0;
            }
            return true;
        }
        if (e == Event::Escape && g_st.picking_cmp) {
            g_st.picking_cmp = false; return true;
        }

        int p = g_st.panel;

        if (p == 0) {
            std::lock_guard<std::mutex> lk(g_st.mu);
            int n = (int)g_st.vis.size();
            if (!n) return false;

            if (e == Event::Character('j') || e == Event::ArrowDown) {
                if (g_st.topo_cur < n-1) {
                    g_st.topo_cur++;
                    if (g_st.topo_cur >= g_st.topo_scroll + TOPO_ROWS) g_st.topo_scroll++;
                }
                return true;
            }
            if (e == Event::Character('k') || e == Event::ArrowUp) {
                if (g_st.topo_cur > 0) {
                    g_st.topo_cur--;
                    if (g_st.topo_cur < g_st.topo_scroll) g_st.topo_scroll--;
                }
                return true;
            }
            if (e == Event::Character(' ')) {
                int idx = g_st.vis[g_st.topo_cur];
                TreeNode& nd = g_st.tree[idx];
                if (g_st.picking_cmp && nd.is_leaf) {
                    for (int i=(int)g_st.stream.size()-1; i>=0; i--) {
                        if (std::string(g_st.stream[i].layer_name) == nd.full) {
                            if (g_st.cmp_a.pkt_id < 0) {
                                g_st.cmp_a = {nd.full, (int)g_st.stream[i].packet_id};
                            } else {
                                g_st.cmp_b   = {nd.full, (int)g_st.stream[i].packet_id};
                                g_st.picking_cmp  = false;
                                g_st.compare_mode = true;
                                g_st.panel        = 3;
                            }
                            break;
                        }
                    }
                } else if (!nd.is_leaf) {
                    nd.expanded = !nd.expanded;
                    rebuild_vis();
                    g_st.topo_cur = std::min(g_st.topo_cur, (int)g_st.vis.size()-1);
                } else {
                    for (int i=(int)g_st.stream.size()-1; i>=0; i--) {
                        if (std::string(g_st.stream[i].layer_name) == nd.full) {
                            g_st.sel_id  = (int)g_st.stream[i].packet_id;
                            g_st.attn_pr = 0;
                            g_st.attn_pc = 0;
                            break;
                        }
                    }
                }
                return true;
            }
        }

        if (p == 1) {
            if (e == Event::ArrowDown) { g_st.str_scroll = std::max(0, g_st.str_scroll-1); return true; }
            if (e == Event::ArrowUp) {
                std::lock_guard<std::mutex> lk(g_st.mu);
                int mx = std::max(0, (int)g_st.stream.size() - STREAM_ROWS);
                g_st.str_scroll = std::min(g_st.str_scroll+1, mx);
                return true;
            }
        }

        if (p == 2) {
            if (e == Event::Character('f') || e == Event::Character('F')) { g_st.attn_full=!g_st.attn_full; return true; }
            if (e == Event::Character('n')) { g_st.attn_head=(g_st.attn_head+1)%32; g_st.attn_pr=0; g_st.attn_pc=0; return true; }
            if (e == Event::Character('p')) { g_st.attn_head=(g_st.attn_head+31)%32; g_st.attn_pr=0; g_st.attn_pc=0; return true; }
            if (e == Event::Character('h') || e == Event::ArrowLeft)  { if (g_st.attn_pc>0) g_st.attn_pc--; return true; }
            if (e == Event::Character('l') || e == Event::ArrowRight) { g_st.attn_pc++; return true; }
            if (e == Event::Character('k') || e == Event::ArrowUp)    { if (g_st.attn_pr>0) g_st.attn_pr--; return true; }
            if (e == Event::Character('j') || e == Event::ArrowDown)  { g_st.attn_pr++; return true; }
        }

        if (p == 5) {
            if (e == Event::Character('j') || e == Event::ArrowDown) {
                std::lock_guard<std::mutex> lk(g_st.mu);
                int mx = std::max(0, (int)g_st.flame_data.size() - FLAME_ROWS);
                g_st.flame_scroll = std::min(g_st.flame_scroll+1, mx);
                return true;
            }
            if (e == Event::Character('k') || e == Event::ArrowUp) {
                g_st.flame_scroll = std::max(0, g_st.flame_scroll-1); return true;
            }
        }

        return false;
    });

    screen.Loop(ui);
    g_run = false;
    poller.join();
    shm_detach();
    if (g_jsonl.is_open()) g_jsonl.close();
    if (g_csv.is_open())   g_csv.close();
    return 0;
}