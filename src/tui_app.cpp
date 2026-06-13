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
#include <fstream>

#include "shm_protocol.hpp"

#include <ftxui/component/component.hpp>
#include <ftxui/component/screen_interactive.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/color.hpp>

using namespace ftxui;

static constexpr int MAX_STREAM   = 512;
static constexpr int MAX_ANOMALIES= 256;
static constexpr int TOPO_ROWS    = 16;
static constexpr int STREAM_ROWS  = 12;
static constexpr int ATTN_VR      = 8;
static constexpr int ATTN_VC      = 16;

struct TreeNode {
    std::string full;
    std::string label;
    int  depth   = 0;
    bool expanded= true;
    bool is_leaf = false;
    int  parent  = -1;
    std::vector<int> children;
};

struct State {
    std::mutex mu;

    std::vector<LayerPacket> stream;
    std::vector<LayerPacket> anomalies;
    std::vector<TreeNode>    tree;
    std::map<std::string,int> tree_idx;
    std::vector<int>         vis;

    int  panel      = 0;
    int  topo_cur   = 0;
    int  topo_scroll= 0;
    int  str_scroll = 0;
    int  attn_head  = 0;
    int  attn_pr    = 0;
    int  attn_pc    = 0;
    bool attn_full  = false;
    int  sel_id     = -1;

    uint64_t rhead      = 0;
    uint64_t total_seen = 0;
    bool     shm_ok     = false;
    bool     exporting  = false;
};

static RingBuffer*       g_ring = nullptr;
static int               g_fd   = -1;
static State             g_st;
static std::atomic<bool> g_run {true};
static std::ofstream     g_exp;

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
    if      (ns < 1000ULL)    snprintf(b, sizeof(b), "%llu ns",   (unsigned long long)ns);
    else if (ns < 1000000ULL) snprintf(b, sizeof(b), "%.2f us",   ns/1000.0);
    else                      snprintf(b, sizeof(b), "%.3f ms",   ns/1000000.0);
    return b;
}

static std::string fmt_float(float v, int prec=4) {
    char b[24]; snprintf(b, sizeof(b), "%.*f", prec, (double)v); return b;
}

static std::string shape_str(const LayerPacket& p) {
    std::string s = "[";
    for (int i = 0; i < p.ndim; i++) { if (i) s+=","; s+=std::to_string(p.shape[i]); }
    return s + "]";
}

static std::string sparsity_bar(float s, int w=14) {
    int filled = std::min(w, (int)(s*w));
    std::string b;
    for (int i=0; i<filled; i++) b += "\xe2\x96\x88";
    for (int i=filled; i<w; i++) b += "\xe2\x96\x91";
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

static void export_pkt(const LayerPacket& p) {
    if (!g_exp.is_open()) return;
    g_exp << "{\"id\":" << p.packet_id
          << ",\"ts\":"  << p.timestamp_ns
          << ",\"lat\":" << p.latency_ns
          << ",\"name\":\"" << p.layer_name << "\""
          << ",\"kind\":" << (int)p.kind
          << ",\"dev\":"  << (int)p.device
          << ",\"dtype\":"<< (int)p.dtype
          << ",\"shape\":[";
    for (int i=0; i<p.ndim; i++) { if (i) g_exp<<","; g_exp<<p.shape[i]; }
    g_exp << "],\"mean\":"     << p.mean
          << ",\"max\":"       << p.max_val
          << ",\"min\":"       << p.min_val
          << ",\"sparsity\":"  << p.sparsity
          << ",\"anomaly\":"   << (int)p.anomaly
          << "}\n";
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
                if (g_st.exporting) export_pkt(pkt);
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
        rows.push_back(text(" [j/k] nav  [Space] expand/pin") | dim | color(Color::GrayDark));
        return vbox(std::move(rows)) | border;
    }

    int n   = (int)g_st.vis.size();
    int cur = std::min(g_st.topo_cur, n-1);
    int s   = g_st.topo_scroll;
    int end = std::min(n, s + TOPO_ROWS);

    for (int vi = s; vi < end; vi++) {
        const TreeNode& nd = g_st.tree[g_st.vis[vi]];
        std::string indent(nd.depth * 2, ' ');
        std::string arrow = nd.is_leaf ? " \xe2\x97\x8f" : (nd.expanded ? " \xe2\x96\xbc" : " \xe2\x96\xba");
        std::string line  = indent + arrow + " " + nd.label;
        bool is_cur = (vi == cur);
        Element e = text(line);
        if      (is_cur)    e = e | bold | color(Color::Black) | bgcolor(Color::Cyan);
        else if (nd.is_leaf)e = e | color(Color::GreenLight);
        else if (nd.depth==0)e= e | bold | color(Color::White);
        else                 e = e | color(Color::GrayLight);
        rows.push_back(e);
    }
    if (n > end)
        rows.push_back(text("  +" + std::to_string(n-end) + " more...") | dim | color(Color::GrayDark));

    rows.push_back(filler());
    rows.push_back(text(" [j/k] nav  [Spc] expand  [Spc on leaf] pin") | dim | color(Color::GrayDark));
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

    for (int i = end-1; i >= start; i--) {
        const LayerPacket& p = g_st.stream[i];
        char id_s[8]; snprintf(id_s, sizeof(id_s), " %4llu ", (unsigned long long)(p.packet_id % 10000));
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
            text(" " + fmt_lat(p.latency_ns))
                | color(hi_lat ? Color::Red : Color::GrayLight),
        });

        if      (selected)                    rows.push_back(row | bgcolor(Color::RGB(0,40,70)));
        else if (p.anomaly != AnomalyFlag::None) rows.push_back(row | bgcolor(Color::RGB(50,10,10)));
        else                                  rows.push_back(row);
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
    int pr = std::min(g_st.attn_pr, std::max(0, R-1));
    int pc = std::min(g_st.attn_pc, std::max(0, C-1));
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
        text("]  view:[") | dim | color(Color::GrayDark),
        text(std::to_string(pr)+":"+std::to_string(pr+vr-1)+"  "+std::to_string(pc)+":"+std::to_string(pc+vc-1)) | color(Color::GrayDark),
        text("]") | color(Color::GrayDark),
        filler(),
        text(" [n/p] head  [hjkl] pan ") | dim | color(Color::GrayDark),
    }));
    return vbox(std::move(rows)) | border;
}

static Element panel_metrics() {
    std::lock_guard<std::mutex> lk(g_st.mu);
    Elements rows;
    rows.push_back(hbox({
        text("\xe2\x96\x8c") | color(Color::Cyan),
        text(" RUNTIME METRICS") | bold | color(Color::Cyan),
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

static Element statusbar() {
    static const char* names[] = {"TOPOLOGY","STREAM","ATTN","METRICS","ANOMALIES"};
    Elements items;
    items.push_back(text("  ") | color(Color::GrayDark));
    for (int i=0; i<5; i++) {
        std::string lbl = std::string(" ") + names[i] + " ";
        if (i == g_st.panel)
            items.push_back(text(lbl) | bold | color(Color::Black) | bgcolor(Color::Cyan));
        else
            items.push_back(text(lbl) | color(Color::GrayDark));
        items.push_back(text("  ") | color(Color::GrayDark));
    }
    items.push_back(filler());
    if (g_st.exporting)
        items.push_back(text(" \xe2\x97\x8f REC ") | bold | color(Color::Red));
    items.push_back(text(g_st.shm_ok ? " \xe2\x97\x8f live " : " \xe2\x97\x8b wait ")
        | color(g_st.shm_ok ? Color::Green : Color::Yellow));
    items.push_back(text("  [Tab] panel  [E] export  [Q] quit  ") | color(Color::GrayDark));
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
            panel_attention() | size(HEIGHT, EQUAL, 14),
            hbox({
                panel_metrics()   | flex,
                panel_anomalies() | flex,
            }) | size(HEIGHT, EQUAL, 14),
            statusbar(),
        });
    });

    auto ui = CatchEvent(body, [&](Event e) {
        if (e == Event::Character('q') || e == Event::Character('Q')) {
            g_run = false; screen.ExitLoopClosure()(); return true;
        }
        if (e == Event::Tab) {
            g_st.panel = (g_st.panel + 1) % 5; return true;
        }
        if (e == Event::Character('e') || e == Event::Character('E')) {
            std::lock_guard<std::mutex> lk(g_st.mu);
            if (!g_st.exporting) {
                g_exp.open("/tmp/tensortrace.jsonl", std::ios::app);
                g_st.exporting = g_exp.is_open();
            } else {
                g_exp.close(); g_st.exporting = false;
            }
            return true;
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
                if (!nd.is_leaf) {
                    nd.expanded = !nd.expanded;
                    rebuild_vis();
                    g_st.topo_cur = std::min(g_st.topo_cur, (int)g_st.vis.size()-1);
                } else {
                    for (int i=(int)g_st.stream.size()-1; i>=0; i--) {
                        if (std::string(g_st.stream[i].layer_name) == nd.full) {
                            g_st.sel_id    = (int)g_st.stream[i].packet_id;
                            g_st.attn_pr   = 0;
                            g_st.attn_pc   = 0;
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
            if (e == Event::Character('f') || e == Event::Character('F')) { g_st.attn_full = !g_st.attn_full; return true; }
            if (e == Event::Character('n')) { g_st.attn_head=(g_st.attn_head+1)%32; g_st.attn_pr=0; g_st.attn_pc=0; return true; }
            if (e == Event::Character('p')) { g_st.attn_head=(g_st.attn_head+31)%32; g_st.attn_pr=0; g_st.attn_pc=0; return true; }
            if (e == Event::Character('h') || e == Event::ArrowLeft)  { if (g_st.attn_pc>0) g_st.attn_pc--; return true; }
            if (e == Event::Character('l') || e == Event::ArrowRight) { g_st.attn_pc++; return true; }
            if (e == Event::Character('k') || e == Event::ArrowUp)    { if (g_st.attn_pr>0) g_st.attn_pr--; return true; }
            if (e == Event::Character('j') || e == Event::ArrowDown)  { g_st.attn_pr++; return true; }
        }

        return false;
    });

    screen.Loop(ui);
    g_run = false;
    poller.join();
    shm_detach();
    if (g_exp.is_open()) g_exp.close();
    return 0;
}
