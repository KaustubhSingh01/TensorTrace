// Tests of the llama.cpp / ggml producer bridge (src/ggml_bridge.cpp, tensortrace/ggml_bridge.h).
//
// Built in every configuration. Without llama.cpp (TENSORTRACE_WITH_LLAMA=OFF) it checks the
// stub's contract. Against ggml it builds real tensors (F32 / F16 / BF16 / Q4_0 / Q8_0 / Q4_K,
// permuted and strided views, tensors in a CPU backend buffer read through
// ggml_backend_tensor_get), drives ttrc_ggml_eval_callback the way ggml's scheduler does
// (ask = true, then ask = false after the node was computed) and reads what the bridge published
// back through the production ShmReader. Reference values come from ggml itself (the type
// traits' to_float) and from the hook's own ttrc_compute_stats_f32 / ttrc_publish_attn_tile.

#include "tensortrace/c_api.h"
#include "tensortrace/ggml_bridge.h"

#if defined(TTRC_WITH_GGML)
#include "tensortrace/protocol.hpp"
#include "tensortrace/reader.hpp"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <unistd.h>

#include <chrono>
#include <cmath>
#include <string>
#include <thread>
#include <vector>
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

int pass = 0;
int fail = 0;

#define CHECK(cond, msg)                                                                     \
    do {                                                                                     \
        if (cond) {                                                                          \
            std::printf("  PASS  %s\n", msg);                                                \
            pass++;                                                                          \
        } else {                                                                             \
            std::printf("  FAIL  %s\n", msg);                                                \
            fail++;                                                                          \
        }                                                                                    \
    } while (0)

bool ends_with(const char* s, const char* suffix) {
    const size_t n = std::strlen(s), m = std::strlen(suffix);
    return n >= m && std::strcmp(s + n - m, suffix) == 0;
}

void test_presets() {
    std::printf("\n[allowlist presets]\n");
    CHECK(std::strncmp(TTRC_GGML_ALLOW_DEEP, TTRC_GGML_ALLOW_FAST, std::strlen(TTRC_GGML_ALLOW_FAST)) == 0 &&
              ends_with(TTRC_GGML_ALLOW_DEEP, ",kq_soft_max"),
          "deep = fast + kq_soft_max");
}

#if !defined(TTRC_WITH_GGML)

void test_stub() {
    std::printf("\n[stub: built without llama.cpp]\n");
    CHECK(ttrc_ggml_available() == 0, "ttrc_ggml_available() == 0");
    auto* tr = reinterpret_cast<ttrc_ggml_tracer*>(&pass); // non-NULL sentinel
    CHECK(ttrc_ggml_tracer_create(nullptr, &tr) == TTRC_GGML_E_UNAVAILABLE && tr == nullptr,
          "create -> TTRC_GGML_E_UNAVAILABLE and *out = NULL");
    CHECK(ttrc_ggml_tracer_create(nullptr, nullptr) == TTRC_GGML_E_UNAVAILABLE, "create(NULL out) is safe");
    CHECK(!ttrc_ggml_eval_callback(nullptr, true, nullptr), "the stub callback asks for nothing");
    CHECK(ttrc_ggml_eval_callback(nullptr, false, nullptr), "... and never stops a graph");
    CHECK(ttrc_ggml_step_begin(nullptr, 0, TTRC_PHASE_PREFILL, 0, 1) == TTRC_GGML_E_UNAVAILABLE &&
              ttrc_ggml_step_end(nullptr) == TTRC_GGML_E_UNAVAILABLE,
          "steps -> TTRC_GGML_E_UNAVAILABLE");
    ttrc_ggml_stats st{};
    st.struct_size = sizeof st;
    st.abi_version = TTRC_ABI_VERSION;
    CHECK(ttrc_ggml_publish_session_meta(nullptr, "m", "f32", 1, TTRC_DEV_CPU, 0, nullptr) ==
                  TTRC_GGML_E_UNAVAILABLE &&
              ttrc_ggml_get_stats(nullptr, &st) == TTRC_GGML_E_UNAVAILABLE,
          "session meta / stats -> TTRC_GGML_E_UNAVAILABLE");
    ttrc_ggml_tracer_destroy(nullptr);
    CHECK(true, "destroy(NULL) is a no-op");
}

#else

using tt::PacketPayload;

class Ring {
public:
    explicit Ring(const std::string& name) : reader_(options(name)) {}
    std::vector<PacketPayload> drain() {
        std::vector<PacketPayload> out;
        while (reader_.poll(out) > 0) {
        }
        return out;
    }

private:
    static tt::ReaderOptions options(const std::string& name) {
        tt::ReaderOptions o;
        o.name = name;
        return o;
    }
    tt::ShmReader reader_;
};

Ring* g_ring = nullptr;

ttrc_ggml_options options(const char* allow) {
    ttrc_ggml_options o{};
    o.struct_size = sizeof o;
    o.abi_version = TTRC_ABI_VERSION;
    o.allow = allow;
    return o;
}

ttrc_ggml_tracer* make(const ttrc_ggml_options& o) {
    ttrc_ggml_tracer* tr = nullptr;
    return ttrc_ggml_tracer_create(&o, &tr) == TTRC_OK ? tr : nullptr;
}

int create_code(ttrc_ggml_options o) {
    ttrc_ggml_tracer* tr = nullptr;
    const int rc = ttrc_ggml_tracer_create(&o, &tr);
    ttrc_ggml_tracer_destroy(tr);
    return rc;
}

ttrc_ggml_stats stats_of(ttrc_ggml_tracer* tr) {
    ttrc_ggml_stats s{};
    s.struct_size = sizeof s;
    s.abi_version = TTRC_ABI_VERSION;
    ttrc_ggml_get_stats(tr, &s);
    return s;
}

// What ggml's scheduler does for a node: ask; if wanted, compute it and call back.
void eval(ttrc_ggml_tracer* tr, ggml_tensor* t) {
    if (ttrc_ggml_eval_callback(t, true, tr)) ttrc_ggml_eval_callback(t, false, tr);
}

// One traced step that evaluates `nodes` in order.
void step(ttrc_ggml_tracer* tr, std::vector<ggml_tensor*> nodes, uint64_t token = 0,
          uint32_t phase = TTRC_PHASE_DECODE, uint32_t n_past = 0, uint32_t n_tokens = 1) {
    ttrc_ggml_step_begin(tr, token, phase, n_past, n_tokens);
    for (ggml_tensor* t : nodes) eval(tr, t);
    ttrc_ggml_step_end(tr);
}

std::string name_of(const PacketPayload& p) {
    return std::string(p.layer_name, ::strnlen(p.layer_name, sizeof p.layer_name));
}

std::string tag_of(const PacketPayload& p) {
    return std::string(p.extra_tag, ::strnlen(p.extra_tag, sizeof p.extra_tag));
}

std::vector<PacketPayload> of_type(const std::vector<PacketPayload>& pkts, uint32_t type) {
    std::vector<PacketPayload> out;
    for (const PacketPayload& p : pkts) {
        if (p.packet_type == type) out.push_back(p);
    }
    return out;
}

bool same(float a, float b) { return (std::isnan(a) && std::isnan(b)) || a == b; }

bool close_to(double a, double b) {
    return (std::isnan(a) && std::isnan(b)) || std::fabs(a - b) <= 1e-5 * std::max(1.0, std::fabs(b));
}

ttrc_layer_stats reference(const float* v, uint64_t n, uint32_t cap) {
    ttrc_layer_stats r{};
    r.struct_size = sizeof r;
    r.abi_version = TTRC_ABI_VERSION;
    ttrc_compute_stats_f32(v, n, cap, &r);
    return r;
}

bool same_stats(const PacketPayload& p, const ttrc_layer_stats& r) {
    constexpr uint32_t kStats = TTRC_STATS_BASIC | TTRC_STATS_EXTRAS;
    return p.sample_count == r.sample_count && p.nan_count == r.nan_count &&
           p.inf_count == r.inf_count && same(p.mean, r.mean) && same(p.stddev, r.stddev) &&
           same(p.rms, r.rms) && same(p.min_val, r.min_val) && same(p.max_val, r.max_val) &&
           same(p.abs_max, r.abs_max) && same(p.sparsity, r.sparsity) &&
           same(p.kurtosis, r.kurtosis) && (p.stats_valid & kStats) == (r.stats_valid & kStats);
}

bool sketch_is(const PacketPayload& p, const std::vector<float>& want) {
    if (p.data_count != want.size()) return false;
    for (size_t i = 0; i < want.size(); ++i) {
        if (!same(p.data[i], want[i])) return false;
    }
    return true;
}

class Ctx {
public:
    explicit Ctx(size_t bytes, bool no_alloc = false) {
        ggml_init_params p = {bytes, nullptr, no_alloc};
        ctx = ggml_init(p);
    }
    ~Ctx() { ggml_free(ctx); }
    Ctx(const Ctx&) = delete;
    Ctx& operator=(const Ctx&) = delete;
    ggml_context* ctx = nullptr;
};

ggml_tensor* named(ggml_tensor* t, const char* name) {
    ggml_set_name(t, name);
    return t;
}

float* f32(ggml_tensor* t) { return static_cast<float*>(t->data); }

void test_options() {
    std::printf("\n[options]\n");
    CHECK(ttrc_ggml_available() == 1, "built against ggml: ttrc_ggml_available() == 1");
    ttrc_ggml_tracer* tr = nullptr;
    CHECK(ttrc_ggml_tracer_create(nullptr, nullptr) == TTRC_E_INVAL, "NULL out -> TTRC_E_INVAL");
    CHECK(ttrc_ggml_tracer_create(nullptr, &tr) == TTRC_OK && tr != nullptr, "NULL options -> defaults");
    ttrc_ggml_tracer_destroy(tr);
    ttrc_ggml_tracer_destroy(nullptr);

    ttrc_ggml_options o = options(nullptr);
    o.struct_size -= 8;
    CHECK(create_code(o) == TTRC_E_ABI, "struct_size mismatch -> TTRC_E_ABI");
    o = options(nullptr);
    o.abi_version = 1;
    CHECK(create_code(o) == TTRC_E_ABI, "abi_version mismatch -> TTRC_E_ABI");
    o = options(nullptr);
    o.flags = 1u << 7;
    CHECK(create_code(o) == TTRC_E_INVAL, "unknown flag bits -> TTRC_E_INVAL");
    o = options(nullptr);
    o.max_samples = (1u << 24) + 1;
    CHECK(create_code(o) == TTRC_E_INVAL, "max_samples > 1 << 24 -> TTRC_E_INVAL");
    o = options(nullptr);
    o.sketch_values = TTRC_DATA_ELEMS + 1;
    CHECK(create_code(o) == TTRC_E_INVAL, "sketch_values > 1024 -> TTRC_E_INVAL");
    o = options(nullptr);
    o.max_heads = 0x10000;
    CHECK(create_code(o) == TTRC_E_INVAL, "max_heads > 65535 -> TTRC_E_INVAL");
    o = options(nullptr);
    o.staging_bytes = 4095;
    CHECK(create_code(o) == TTRC_E_INVAL, "staging_bytes < 4096 -> TTRC_E_INVAL");
    o = options(nullptr);
    o.root_name = "";
    CHECK(create_code(o) == TTRC_E_INVAL, "empty root_name -> TTRC_E_INVAL");

    for (const char* bad : {"", "a,,b", "a*b", " , ", "*a"}) {
        char msg[96];
        std::snprintf(msg, sizeof msg, "allow \"%s\" -> TTRC_E_INVAL", bad);
        CHECK(create_code(options(bad)) == TTRC_E_INVAL, msg);
    }
    CHECK(create_code(options(std::string(64, 'x').c_str())) == TTRC_E_INVAL,
          "an entry as long as a ggml name (64) -> TTRC_E_INVAL");
    std::string many;
    for (int i = 0; i < 64; ++i) many += (i ? ",n" : "n") + std::to_string(i);
    CHECK(create_code(options(many.c_str())) == TTRC_OK, "64 entries accepted");
    many += ",n64";
    CHECK(create_code(options(many.c_str())) == TTRC_E_INVAL, "65 entries -> TTRC_E_INVAL");
    CHECK(create_code(options("  l_out , ffn* ,*")) == TTRC_OK, "spaces around entries are trimmed");
}

void test_allowlist() {
    std::printf("\n[allowlist: what the callback asks for]\n");
    Ctx c(1 << 20);
    const char* names[] = {"attn_norm-3", "attn_norm", "attn_norm_x-3", "ffn_up-7", "ffn",
                           "l_out-3",     "l_out-4",   "l_out",         "kq-3",     "inp_embd", ""};
    const bool want[] = {true, true, false, true, true, true, false, false, false, true, false};
    std::vector<ggml_tensor*> ts;
    for (const char* n : names) ts.push_back(named(ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, 4), n));

    ttrc_ggml_tracer* tr = make(options("attn_norm, ffn*, l_out-3,inp_embd"));
    bool none = true;
    for (ggml_tensor* t : ts) none = none && !ttrc_ggml_eval_callback(t, true, tr) && ttrc_ggml_eval_callback(t, false, tr);
    CHECK(none, "outside a step nothing is asked for and nothing stops the graph");
    ttrc_ggml_step_begin(tr, 0, TTRC_PHASE_PREFILL, 0, 1);
    bool match = true;
    for (size_t i = 0; i < ts.size(); ++i) match = match && ttrc_ggml_eval_callback(ts[i], true, tr) == want[i];
    ttrc_ggml_step_end(tr);
    CHECK(match, "exact / base-name / full-name / prefix matches (11 names)");
    ttrc_ggml_tracer_destroy(tr);

    tr = make(options("*"));
    ttrc_ggml_step_begin(tr, 1, TTRC_PHASE_DECODE, 1, 1);
    bool all = true;
    for (ggml_tensor* t : ts) all = all && ttrc_ggml_eval_callback(t, true, tr);
    ttrc_ggml_step_end(tr);
    CHECK(all, "\"*\" asks for every tensor, unnamed ones included");
    ttrc_ggml_tracer_destroy(tr);

    setenv("TENSORTRACE_GGML_ALLOW", "kq*", 1);
    tr = make(options(nullptr));
    ttrc_ggml_step_begin(tr, 2, TTRC_PHASE_DECODE, 2, 1);
    const bool env_kq = ttrc_ggml_eval_callback(ts[8], true, tr);
    const bool env_norm = ttrc_ggml_eval_callback(ts[0], true, tr);
    ttrc_ggml_step_end(tr);
    ttrc_ggml_tracer_destroy(tr);
    CHECK(env_kq && !env_norm, "allow = NULL reads $TENSORTRACE_GGML_ALLOW");
    unsetenv("TENSORTRACE_GGML_ALLOW");
    ggml_tensor* embd = named(ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, 4), "embd");
    ggml_tensor* soft = named(ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, 4), "kq_soft_max-0");
    tr = make(options(nullptr));
    ttrc_ggml_step_begin(tr, 3, TTRC_PHASE_DECODE, 3, 1);
    const bool def_norm = ttrc_ggml_eval_callback(ts[0], true, tr);
    const bool def_lout = ttrc_ggml_eval_callback(ts[6], true, tr);
    const bool def_embd = ttrc_ggml_eval_callback(embd, true, tr);
    const bool def_kq = ttrc_ggml_eval_callback(ts[8], true, tr);
    const bool def_soft = ttrc_ggml_eval_callback(soft, true, tr);
    ttrc_ggml_step_end(tr);
    ttrc_ggml_tracer_destroy(tr);
    CHECK(def_norm && def_lout && def_embd && !def_kq && !def_soft,
          "without it: TTRC_GGML_ALLOW_FAST (embd, attn_norm, l_out; not kq / kq_soft_max)");
    tr = make(options(TTRC_GGML_ALLOW_DEEP));
    ttrc_ggml_step_begin(tr, 4, TTRC_PHASE_DECODE, 4, 1);
    const bool deep_soft = ttrc_ggml_eval_callback(soft, true, tr);
    ttrc_ggml_step_end(tr);
    ttrc_ggml_tracer_destroy(tr);
    CHECK(deep_soft, "TTRC_GGML_ALLOW_DEEP asks for kq_soft_max-N");
    g_ring->drain();
}

void test_f32_packets() {
    std::printf("\n[F32 tensor: LayerStats, sketch, root frame, TokenBoundary]\n");
    Ctx c(1 << 20);
    ggml_tensor* t = named(ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 7, 5), "l_out-2");
    float* d = f32(t);
    for (int i = 0; i < 35; ++i) d[i] = float(i % 11) - 5.0f + 0.25f * float(i);
    d[4] = NAN;
    d[9] = INFINITY;
    ttrc_ggml_options o = options("*");
    o.sketch_values = TTRC_DATA_ELEMS;
    ttrc_ggml_tracer* tr = make(o);
    g_ring->drain();
    ttrc_ggml_step_begin(tr, 7, TTRC_PHASE_DECODE, 3, 1);
    CHECK(ttrc_ggml_eval_callback(t, true, tr), "the allowlisted tensor is asked for");
    std::this_thread::sleep_for(std::chrono::milliseconds(2)); // "computing"
    CHECK(ttrc_ggml_eval_callback(t, false, tr), "observing returns true (the graph goes on)");
    CHECK(ttrc_ggml_step_end(tr) == TTRC_OK, "step_end publishes");
    const std::vector<PacketPayload> p = g_ring->drain();
    CHECK(p.size() == 4 && p[0].packet_type == TTRC_PKT_LAYER_STATS &&
              p[1].packet_type == TTRC_PKT_ACTIVATION_SKETCH && p[2].packet_type == TTRC_PKT_LAYER_STATS &&
              p[3].packet_type == TTRC_PKT_TOKEN_BOUNDARY,
          "order: LayerStats, ActivationSketch, root LayerStats, TokenBoundary");
    if (p.size() != 4) return;
    const PacketPayload& ls = p[0];
    CHECK(name_of(ls) == "l_out-2" && ls.layer_index == 2 && ls.layer_kind == TTRC_KIND_BLOCK,
          "name l_out-2, layer 2, kind BLOCK (shared classifier)");
    CHECK(ls.dtype == TTRC_DTYPE_F32 && tag_of(ls) == "f32" && ls.device_kind == TTRC_DEV_CPU,
          "dtype F32, extra_tag f32, device CPU");
    CHECK(ls.shape_ndim == 2 && ls.shape[0] == 5 && ls.shape[1] == 7 && ls.numel == 35,
          "shape [5, 7] (outermost first), numel 35");
    CHECK(ls.token_index == 7 && ls.phase == TTRC_PHASE_DECODE && ls.depth == 1,
          "token 7, phase decode, depth 1");
    CHECK(same_stats(ls, reference(d, 35, 35)), "statistics == ttrc_compute_stats_f32 on the data");
    CHECK(ls.nan_count == 1 && ls.inf_count == 1 && ls.sample_count == 35, "1 NaN, 1 Inf, 35 sampled");
    CHECK((ls.stats_valid & TTRC_STATS_EXCLUSIVE_VALID) != 0 && ls.inclusive_ns == ls.exclusive_ns &&
              ls.inclusive_ns >= 2'000'000,
          "segment time: inclusive == exclusive >= the 2 ms of 'compute'");
    std::vector<float> all(d, d + 35);
    CHECK(sketch_is(p[1], all) && p[1].aux_u64 == 1 && p[1].numel == 35 && name_of(p[1]) == "l_out-2",
          "sketch = every value (stride 1), NaN / Inf kept");
    const PacketPayload& root = p[2];
    CHECK(name_of(root) == "llama_process" && root.layer_kind == TTRC_KIND_MODEL && root.depth == 0 &&
              root.layer_index == -1 && root.stats_valid == TTRC_STATS_EXCLUSIVE_VALID,
          "root frame llama_process: kind MODEL, depth 0, timing only");
    CHECK(root.inclusive_ns >= ls.inclusive_ns && root.exclusive_ns == root.inclusive_ns - ls.inclusive_ns,
          "root exclusive = root - segments");
    CHECK(p[3].token_index == 7 && p[3].phase == TTRC_PHASE_DECODE && p[3].inclusive_ns == root.inclusive_ns &&
              p[3].sample_count == 1 && p[3].stats_valid == 0,
          "TokenBoundary: latency = root, 1 token, CPU-timed");
    const ttrc_ggml_stats s = stats_of(tr);
    CHECK(s.steps == 1 && s.observed == 1 && s.published == 4 && s.no_values == 0 && s.errors == 0 &&
              s.device_reads == 0,
          "tracer stats: 1 step, 1 observed, 4 published, host reads only");
    ttrc_ggml_tracer_destroy(tr);
}

void test_segments() {
    std::printf("\n[segments: unobserved nodes and host work]\n");
    Ctx c(1 << 20);
    ggml_tensor* a = named(ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, 8), "node_a");
    ggml_tensor* b = named(ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, 8), "l_out-1");
    ggml_tensor* x = named(ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, 8), "l_out-2");
    for (ggml_tensor* t : {a, b, x}) std::fill(f32(t), f32(t) + 8, 1.0f);
    ttrc_ggml_tracer* tr = make(options("l_out"));
    g_ring->drain();
    const auto sleep_ms = [](int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); };
    ttrc_ggml_step_begin(tr, 1, TTRC_PHASE_DECODE, 4, 1);
    sleep_ms(1); // host work before the first node: the root's own time
    const bool asked_a = ttrc_ggml_eval_callback(a, true, tr);
    const bool asked_b = ttrc_ggml_eval_callback(b, true, tr);
    sleep_ms(3);
    ttrc_ggml_eval_callback(b, false, tr);
    ttrc_ggml_eval_callback(x, true, tr);
    sleep_ms(2);
    ttrc_ggml_eval_callback(x, false, tr);
    sleep_ms(1);
    ttrc_ggml_step_end(tr);
    const std::vector<PacketPayload> p = of_type(g_ring->drain(), TTRC_PKT_LAYER_STATS);
    CHECK(!asked_a && asked_b && p.size() == 3, "node_a not asked for; two segments and the root");
    if (p.size() != 3) return;
    CHECK(p[0].inclusive_ns >= 3'000'000 && p[1].inclusive_ns >= 2'000'000,
          "a segment spans its unobserved predecessors and the compute");
    CHECK(p[2].exclusive_ns == p[2].inclusive_ns - p[0].inclusive_ns - p[1].inclusive_ns &&
              p[2].exclusive_ns >= 2'000'000,
          "root exclusive = host work before / after the nodes (>= 2 ms)");
    CHECK(p[0].exclusive_ns + p[1].exclusive_ns + p[2].exclusive_ns == p[2].inclusive_ns,
          "sum of exclusive times == root inclusive (no double counting)");
    ttrc_ggml_tracer_destroy(tr);
}

void test_strided_sampling() {
    std::printf("\n[uniform strided sampling of a large tensor]\n");
    Ctx c(4 << 20);
    constexpr uint64_t n = 100003;
    ggml_tensor* t = named(ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, int64_t(n)), "ffn_out-0");
    float* d = f32(t);
    for (uint64_t i = 0; i < n; ++i) d[i] = float(std::sin(0.001 * double(i)) * (1.0 + double(i % 5)));
    ttrc_ggml_options o = options("*");
    o.max_samples = 1000;
    o.sketch_values = 100;
    ttrc_ggml_tracer* tr = make(o);
    g_ring->drain();
    step(tr, {t});
    const std::vector<PacketPayload> pk = g_ring->drain();
    const auto ls = of_type(pk, TTRC_PKT_LAYER_STATS);
    const auto sk = of_type(pk, TTRC_PKT_ACTIVATION_SKETCH);
    CHECK(ls.size() == 2 && ls[0].sample_count == 991 && ls[0].numel == n,
          "stride ceil(100003 / 1000) = 101: 991 samples, numel 100003");
    CHECK(ls.size() == 2 && ls[0].shape_ndim == 2 && ls[0].shape[0] == 1 && ls[0].shape[1] == int64_t(n),
          "a 1-D tensor is published as [1, 100003] (at least two dimensions)");
    if (ls.size() != 2 || sk.size() != 1) return;
    CHECK(same_stats(ls[0], reference(d, n, 1000)), "== ttrc_compute_stats_f32(data, n, 1000)");
    std::vector<float> want;
    for (uint64_t k = 0; k < 991; k += 10) want.push_back(d[k * 101]);
    CHECK(sketch_is(sk[0], want) && sk[0].aux_u64 == 1010 && sk[0].numel == n,
          "sketch: every 10th sample (100 values), stride 101 * 10");
    ttrc_ggml_tracer_destroy(tr);
}

void test_views() {
    std::printf("\n[non-contiguous views: nb[] strides]\n");
    Ctx c(1 << 20);
    ggml_tensor* a = named(ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 6, 4), "base");
    for (int i1 = 0; i1 < 4; ++i1) {
        for (int i0 = 0; i0 < 6; ++i0) f32(a)[i1 * 6 + i0] = float(10 * i1 + i0);
    }
    ggml_tensor* tv = named(ggml_transpose(c.ctx, a), "transposed");
    ggml_tensor* sv = named(ggml_view_2d(c.ctx, a, 3, 4, a->nb[1], 2 * sizeof(float)), "strided");
    ttrc_ggml_options o = options("transposed,strided");
    o.sketch_values = TTRC_DATA_ELEMS;
    ttrc_ggml_tracer* tr = make(o);
    g_ring->drain();
    step(tr, {tv, sv});
    const auto pk = g_ring->drain();
    const auto ls = of_type(pk, TTRC_PKT_LAYER_STATS);
    const auto sk = of_type(pk, TTRC_PKT_ACTIVATION_SKETCH);
    CHECK(ls.size() == 3 && sk.size() == 2, "two views traced");
    if (ls.size() != 3 || sk.size() != 2) return;
    std::vector<float> want_t, want_s;
    for (int j1 = 0; j1 < 6; ++j1) {
        for (int j0 = 0; j0 < 4; ++j0) want_t.push_back(float(10 * j0 + j1));
    }
    for (int j1 = 0; j1 < 4; ++j1) {
        for (int j0 = 0; j0 < 3; ++j0) want_s.push_back(float(10 * j1 + 2 + j0));
    }
    CHECK(sketch_is(sk[0], want_t) && ls[0].shape[0] == 6 && ls[0].shape[1] == 4,
          "transpose: logical order (ne0 fastest) through swapped strides, shape [6, 4]");
    CHECK(sketch_is(sk[1], want_s) && ls[1].shape[0] == 4 && ls[1].shape[1] == 3,
          "view_2d with an offset and a row stride, shape [4, 3]");
    CHECK(same_stats(ls[0], reference(want_t.data(), want_t.size(), 0)) &&
              same_stats(ls[1], reference(want_s.data(), want_s.size(), 0)),
          "statistics over exactly the view's elements");
    ttrc_ggml_tracer_destroy(tr);
}

void test_half_types() {
    std::printf("\n[F16 / BF16]\n");
    Ctx c(1 << 20);
    ggml_tensor* h = named(ggml_new_tensor_1d(c.ctx, GGML_TYPE_F16, 50), "ffn_inp-1");
    ggml_tensor* b = named(ggml_new_tensor_1d(c.ctx, GGML_TYPE_BF16, 50), "ffn_inp-2");
    std::vector<float> want_h, want_b;
    for (int i = 0; i < 50; ++i) {
        const float x = 0.1f * float(i) - 2.3f;
        static_cast<ggml_fp16_t*>(h->data)[i] = ggml_fp32_to_fp16(x);
        static_cast<ggml_bf16_t*>(b->data)[i] = ggml_fp32_to_bf16(x);
        want_h.push_back(ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)));
        want_b.push_back(ggml_bf16_to_fp32(ggml_fp32_to_bf16(x)));
    }
    ttrc_ggml_options o = options("ffn_inp");
    o.sketch_values = TTRC_DATA_ELEMS;
    ttrc_ggml_tracer* tr = make(o);
    g_ring->drain();
    step(tr, {h, b});
    const auto pk = g_ring->drain();
    const auto ls = of_type(pk, TTRC_PKT_LAYER_STATS);
    const auto sk = of_type(pk, TTRC_PKT_ACTIVATION_SKETCH);
    if (ls.size() != 3 || sk.size() != 2) {
        CHECK(false, "two half-precision tensors traced");
        return;
    }
    CHECK(ls[0].dtype == TTRC_DTYPE_F16 && tag_of(ls[0]) == "f16" && sketch_is(sk[0], want_h) &&
              same_stats(ls[0], reference(want_h.data(), 50, 0)),
          "F16 values == ggml_fp16_to_fp32, dtype F16");
    CHECK(ls[1].dtype == TTRC_DTYPE_BF16 && tag_of(ls[1]) == "bf16" && sketch_is(sk[1], want_b) &&
              same_stats(ls[1], reference(want_b.data(), 50, 0)),
          "BF16 values == ggml_bf16_to_fp32, dtype BF16");
    ttrc_ggml_tracer_destroy(tr);
}

void test_quantized() {
    std::printf("\n[quantized: Q4_0 / Q8_0 / Q4_K dequantized block by block]\n");
    struct Case {
        ggml_type type;
        uint32_t dtype;
        const char* tag;
    };
    const Case cases[] = {{GGML_TYPE_Q4_0, TTRC_DTYPE_Q4_0, "q4_0"},
                          {GGML_TYPE_Q8_0, TTRC_DTYPE_Q8_0, "q8_0"},
                          {GGML_TYPE_Q4_K, TTRC_DTYPE_Q4_K, "q4_K"}};
    constexpr int64_t kRow = 256, kRows = 3, kN = kRow * kRows;
    std::vector<float> src(kN);
    for (int64_t i = 0; i < kN; ++i) src[size_t(i)] = float(std::sin(0.37 * double(i)) * (1.0 + double(i % 7)));
    for (const Case& cs : cases) {
        Ctx c(1 << 20);
        ggml_tensor* q = named(ggml_new_tensor_2d(c.ctx, cs.type, kRow, kRows), "w-0");
        const size_t bytes = ggml_quantize_chunk(cs.type, src.data(), q->data, 0, kRows, kRow, nullptr);
        std::vector<float> ref(kN);
        ggml_get_type_traits(cs.type)->to_float(q->data, ref.data(), kN);
        char msg[128];
        std::snprintf(msg, sizeof msg, "%s: quantized %zu bytes == ggml_nbytes", cs.tag, bytes);
        CHECK(bytes == ggml_nbytes(q), msg);

        ttrc_ggml_options o = options("*");
        o.sketch_values = TTRC_DATA_ELEMS;
        ttrc_ggml_tracer* tr = make(o);
        g_ring->drain();
        step(tr, {q});
        auto pk = g_ring->drain();
        auto ls = of_type(pk, TTRC_PKT_LAYER_STATS);
        auto sk = of_type(pk, TTRC_PKT_ACTIVATION_SKETCH);
        std::snprintf(msg, sizeof msg, "%s: all 768 values == the type's to_float, dtype %s", cs.tag, cs.tag);
        CHECK(ls.size() == 2 && sk.size() == 1 && sketch_is(sk[0], ref) && ls[0].dtype == cs.dtype &&
                  tag_of(ls[0]) == cs.tag && same_stats(ls[0], reference(ref.data(), kN, kN)),
              msg);
        ttrc_ggml_tracer_destroy(tr);

        o.max_samples = 100; // stride 8: several samples per block
        tr = make(o);
        step(tr, {q});
        pk = g_ring->drain();
        ls = of_type(pk, TTRC_PKT_LAYER_STATS);
        sk = of_type(pk, TTRC_PKT_ACTIVATION_SKETCH);
        std::vector<float> want;
        for (int64_t i = 0; i < kN; i += 8) want.push_back(ref[size_t(i)]);
        std::snprintf(msg, sizeof msg, "%s: strided (stride 8, 96 samples) == ref[8k]", cs.tag);
        CHECK(ls.size() == 2 && sk.size() == 1 && sketch_is(sk[0], want) && sk[0].aux_u64 == 8 &&
                  same_stats(ls[0], reference(ref.data(), kN, 100)),
              msg);
        ttrc_ggml_tracer_destroy(tr);
    }
}

void test_backend_buffer() {
    std::printf("\n[tensors in a backend buffer read with ggml_backend_tensor_get]\n");
    Ctx c(ggml_tensor_overhead() * 8, true);
    ggml_tensor* t = named(ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 1000, 50), "big-0");
    ggml_tensor* q = named(ggml_new_tensor_2d(c.ctx, GGML_TYPE_Q8_0, 256, 4), "bigq-0");
    ggml_tensor* v = named(ggml_transpose(c.ctx, t), "bigt-0");
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(c.ctx, ggml_backend_cpu_buffer_type());
    CHECK(buf != nullptr && ggml_backend_buffer_is_host(buf) && t->buffer == buf && v->buffer == buf,
          "CPU backend buffer holds the tensors and the view");
    if (buf == nullptr) return;
    std::vector<float> data(50000);
    for (size_t i = 0; i < data.size(); ++i) data[i] = float(std::cos(0.01 * double(i))) * float(1 + i % 3);
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    std::vector<uint8_t> qd(ggml_nbytes(q));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, data.data(), qd.data(), 0, 4, 256, nullptr);
    ggml_backend_tensor_set(q, qd.data(), 0, qd.size());

    ttrc_ggml_options o = options("*");
    o.max_samples = 4000;
    o.sketch_values = TTRC_DATA_ELEMS;
    ttrc_ggml_tracer* direct = make(o);
    o.flags = TTRC_GGML_FORCE_TENSOR_GET;
    o.staging_bytes = 4096;
    ttrc_ggml_tracer* forced = make(o);
    g_ring->drain();
    for (ggml_tensor* x : {t, q, v}) {
        step(direct, {x});
        const auto a = g_ring->drain();
        step(forced, {x});
        const auto b = g_ring->drain();
        const auto la = of_type(a, TTRC_PKT_LAYER_STATS), lb = of_type(b, TTRC_PKT_LAYER_STATS);
        const auto sa = of_type(a, TTRC_PKT_ACTIVATION_SKETCH), sb = of_type(b, TTRC_PKT_ACTIVATION_SKETCH);
        bool equal = la.size() == 2 && lb.size() == 2 && sa.size() == 1 && sb.size() == 1;
        if (equal) {
            ttrc_layer_stats r{};
            r.sample_count = la[0].sample_count;
            r.nan_count = la[0].nan_count;
            r.inf_count = la[0].inf_count;
            r.mean = la[0].mean;
            r.stddev = la[0].stddev;
            r.rms = la[0].rms;
            r.min_val = la[0].min_val;
            r.max_val = la[0].max_val;
            r.abs_max = la[0].abs_max;
            r.sparsity = la[0].sparsity;
            r.kurtosis = la[0].kurtosis;
            r.stats_valid = la[0].stats_valid;
            std::vector<float> want(sa[0].data, sa[0].data + sa[0].data_count);
            equal = same_stats(lb[0], r) && sketch_is(sb[0], want) && la[0].numel == lb[0].numel;
        }
        char msg[128];
        std::snprintf(msg, sizeof msg, "%s: tensor_get path (4 KiB staging) == direct path", ggml_get_name(x));
        CHECK(equal, msg);
    }
    const ttrc_ggml_stats sd = stats_of(direct), sf = stats_of(forced);
    CHECK(sd.device_reads == 0 && sf.device_reads >= 3 * 2 && sf.device_bytes > 0,
          "only the forced tracer used ggml_backend_tensor_get, in bounded windows");
    ttrc_ggml_tracer_destroy(direct);
    ttrc_ggml_tracer_destroy(forced);
    ggml_backend_buffer_free(buf);
}

struct HeadRef {
    double entropy = 0.0, peak = 0.0, sink = 0.0;
};

HeadRef head_ref(const float* w, uint64_t q_len, uint64_t k_len, uint64_t row_stride) {
    HeadRef r;
    float peak = -INFINITY;
    for (uint64_t i = 0; i < q_len; ++i) {
        const float* row = w + i * row_stride;
        for (uint64_t j = 0; j < k_len; ++j) {
            if (row[j] > 0.0f) r.entropy -= double(row[j]) * std::log(double(row[j]));
            peak = std::max(peak, row[j]);
        }
        r.sink += double(row[0]);
    }
    r.entropy /= double(q_len);
    r.sink /= double(q_len);
    r.peak = peak;
    return r;
}

// Fills head-major [H][Q][KV] causal softmax rows: row r sees n_past + r + 1 keys (or `valid`).
void fill_attention(float* d, uint64_t kv, uint64_t q, uint64_t heads, uint64_t n_past) {
    for (uint64_t h = 0; h < heads; ++h) {
        for (uint64_t r = 0; r < q; ++r) {
            float* row = d + (h * q + r) * kv;
            const uint64_t valid = std::min(kv, n_past + r + 1);
            double sum = 0.0;
            for (uint64_t c = 0; c < kv; ++c) {
                const double w = c < valid ? std::exp(-0.05 * double(c) * double(h + 1)) * (c == 0 ? 3.0 : 1.0) : 0.0;
                row[c] = float(w);
                sum += w;
            }
            for (uint64_t c = 0; c < kv; ++c) row[c] = float(double(row[c]) / sum);
        }
    }
}

// The tile the hook itself makes from the full q x k matrix of one head.
PacketPayload direct_tile(const float* head, uint32_t q, uint32_t k, uint32_t stride) {
    ttrc_attn_tile at{};
    at.struct_size = sizeof at;
    at.abi_version = TTRC_ABI_VERSION;
    at.name = "reference";
    at.layer_index = 0;
    at.data = head;
    at.rows = q;
    at.cols = k;
    at.row_stride = stride;
    ttrc_publish_attn_tile(&at);
    const auto pk = g_ring->drain();
    return pk.empty() ? PacketPayload{} : pk.back();
}

bool same_tile(const PacketPayload& a, const PacketPayload& b) {
    if (a.attn_rows != b.attn_rows || a.attn_cols != b.attn_cols || a.attn_rows == 0) return false;
    for (uint32_t r = 0; r < a.attn_rows; ++r) {
        for (uint32_t c = 0; c < a.attn_cols; ++c) {
            if (!same(tt::ttrc_attn_at(a, r, c), tt::ttrc_attn_at(b, r, c))) return false;
        }
    }
    return true;
}

void test_attention() {
    std::printf("\n[attention weights kq_soft_max-N: metrics and AttnHead tiles]\n");
    Ctx c(4 << 20);
    // A 3-token step after 37 cached tokens: q_len 3, k_len 40 (> 32: pooled columns), padded
    // KV dimension 48, 5 heads of which the first 4 get tiles.
    constexpr uint64_t kv = 48, q = 3, heads = 5, n_past = 37, k_len = 40;
    ggml_tensor* t = named(ggml_new_tensor_4d(c.ctx, GGML_TYPE_F32, kv, q, heads, 1), "kq_soft_max-1");
    fill_attention(f32(t), kv, q, heads, n_past);
    ttrc_ggml_tracer* tr = make(options("kq_soft_max"));
    g_ring->drain();
    step(tr, {t}, 5, TTRC_PHASE_PREFILL, uint32_t(n_past), uint32_t(q));
    const auto pk = g_ring->drain();
    const auto tiles = of_type(pk, TTRC_PKT_ATTN_HEAD);
    const auto ls = of_type(pk, TTRC_PKT_LAYER_STATS);
    CHECK(tiles.size() == 4 && ls.size() == 2 && pk.size() == 7 && pk[0].packet_type == TTRC_PKT_ATTN_HEAD &&
              pk[4].packet_type == TTRC_PKT_LAYER_STATS,
          "4 AttnHead tiles (max_heads default 4 of 5) before the layer's LayerStats");
    if (tiles.size() != 4 || ls.size() != 2) return;
    double mean_entropy = 0.0, mean_sink = 0.0, peak = 0.0;
    bool heads_ok = true, tiles_ok = true;
    for (uint64_t h = 0; h < heads; ++h) {
        const float* head = f32(t) + h * q * kv;
        const HeadRef r = head_ref(head, q, k_len, kv);
        mean_entropy += r.entropy / double(heads);
        mean_sink += r.sink / double(heads);
        peak = std::max(peak, r.peak);
        if (h >= 4) continue;
        const PacketPayload& tp = tiles[h];
        heads_ok = heads_ok && tp.attn_head_idx == h && tp.attn_total_heads == heads &&
                   tp.aux_u64 == ((q << 32) | k_len) && (tp.flags & TTRC_FLAG_ATTN_DOWNSAMPLED) != 0 &&
                   close_to(tp.attn_entropy, r.entropy) && tp.attn_max == float(r.peak) &&
                   close_to(tp.attn_sink_mass, r.sink) && tp.token_index == 5 && tp.layer_index == 1;
        tiles_ok = tiles_ok && same_tile(tp, direct_tile(head, uint32_t(q), uint32_t(k_len), uint32_t(kv)));
    }
    CHECK(heads_ok, "per head: index, 5 heads, q/k lengths 3/40, flagged downsampled, exact metrics");
    CHECK(tiles_ok, "tile data == the hook's own downsampling of the full 3 x 40 head");
    CHECK((ls[0].stats_valid & TTRC_STATS_ATTN_METRICS) != 0 && ls[0].attn_total_heads == heads &&
              close_to(ls[0].attn_entropy, mean_entropy) && ls[0].attn_max == float(peak) &&
              close_to(ls[0].attn_sink_mass, mean_sink) && ls[0].layer_kind == TTRC_KIND_ATTENTION,
          "layer: mean entropy, max weight, mean sink over all 5 heads");
    CHECK(ls[0].shape_ndim == 3 && ls[0].shape[0] == int64_t(heads) && ls[0].shape[1] == int64_t(q) &&
              ls[0].shape[2] == int64_t(kv) && ls[0].numel == kv * q * heads,
          "shape [heads, q, kv] = [5, 3, 48] (ggml ne[] reversed, the trailing stream dimension dropped)");

    // A 40-token prefill: 40 query rows, 32 kept with the hook's row choice.
    ggml_tensor* p40 = named(ggml_new_tensor_4d(c.ctx, GGML_TYPE_F32, 64, 40, 1, 1), "kq_soft_max-2");
    fill_attention(f32(p40), 64, 40, 1, 0);
    step(tr, {p40}, 0, TTRC_PHASE_PREFILL, 0, 40);
    const auto t40 = of_type(g_ring->drain(), TTRC_PKT_ATTN_HEAD);
    CHECK(t40.size() == 1 && t40[0].attn_rows == 32 && t40[0].attn_cols == 32 &&
              t40[0].aux_u64 == ((uint64_t(40) << 32) | 40) &&
              same_tile(t40[0], direct_tile(f32(p40), 40, 40, 64)),
          "q_len 40 > 32: the rows kept are the hook's (first and last included)");

    // Two query rows of a 5-token step (several ubatches): k_len from the last non-zero weight.
    ggml_tensor* u = named(ggml_new_tensor_4d(c.ctx, GGML_TYPE_F32, 16, 2, 1, 1), "kq_soft_max-3");
    fill_attention(f32(u), 16, 2, 1, 3);
    step(tr, {u}, 1, TTRC_PHASE_PREFILL, 0, 5);
    const auto tu = of_type(g_ring->drain(), TTRC_PKT_ATTN_HEAD);
    CHECK(tu.size() == 1 && tu[0].aux_u64 == ((uint64_t(2) << 32) | 5),
          "q_len != n_tokens: k_len = last non-zero key + 1 (5)");

    // NaN in one head poisons that head's metrics and the layer's, not the other head's.
    ggml_tensor* nn = named(ggml_new_tensor_4d(c.ctx, GGML_TYPE_F32, 4, 1, 2, 1), "kq_soft_max-4");
    const float vals[8] = {0.5f, 0.5f, 0.0f, 0.0f, 0.5f, NAN, 0.0f, 0.0f};
    std::memcpy(nn->data, vals, sizeof vals);
    step(tr, {nn}, 2, TTRC_PHASE_DECODE, 1, 1);
    const auto pn = g_ring->drain();
    const auto tn = of_type(pn, TTRC_PKT_ATTN_HEAD);
    const auto ln = of_type(pn, TTRC_PKT_LAYER_STATS);
    CHECK(tn.size() == 2 && close_to(tn[0].attn_entropy, std::log(2.0)) && tn[0].attn_max == 0.5f &&
              std::isnan(tn[1].attn_entropy) && std::isnan(tn[1].attn_max) && tn[1].attn_sink_mass == 0.5f &&
              ln.size() == 2 && std::isnan(ln[0].attn_entropy) && std::isnan(ln[0].attn_max) &&
              ln[0].nan_count == 1,
          "NaN weights: that head's entropy / max are NaN, the layer's too; nan_count 1");
    ttrc_ggml_tracer_destroy(tr);

    ttrc_ggml_options o = options("kq_soft_max");
    o.flags = TTRC_GGML_METRICS_ONLY;
    tr = make(o);
    step(tr, {t}, 6, TTRC_PHASE_DECODE, uint32_t(n_past), uint32_t(q));
    const auto pm = g_ring->drain();
    CHECK(of_type(pm, TTRC_PKT_ATTN_HEAD).empty() &&
              (of_type(pm, TTRC_PKT_LAYER_STATS)[0].stats_valid & TTRC_STATS_ATTN_METRICS) != 0,
          "TTRC_GGML_METRICS_ONLY: metrics without tiles");
    ttrc_ggml_tracer_destroy(tr);
}

void test_steps_and_meta() {
    std::printf("\n[step state machine, statistics, session metadata]\n");
    ttrc_ggml_tracer* tr = make(options("*"));
    CHECK(ttrc_ggml_step_end(tr) == TTRC_E_INVAL, "step_end without step_begin -> TTRC_E_INVAL");
    CHECK(ttrc_ggml_step_begin(tr, 0, TTRC_PHASE_PREFILL, 0, 4) == TTRC_OK &&
              ttrc_ggml_step_begin(tr, 1, TTRC_PHASE_DECODE, 4, 1) == TTRC_E_INVAL,
          "nested step_begin -> TTRC_E_INVAL");
    CHECK(ttrc_ggml_step_end(tr) == TTRC_OK, "the open step still ends");
    CHECK(ttrc_ggml_step_begin(tr, 1, TTRC_PHASE_CURRENT, 0, 1) == TTRC_E_INVAL &&
              ttrc_ggml_step_begin(tr, 1, TTRC_PHASE_DECODE, 0, 0) == TTRC_E_INVAL &&
              ttrc_ggml_step_begin(tr, TTRC_TOKEN_CURRENT, TTRC_PHASE_DECODE, 0, 1) == TTRC_E_INVAL &&
              ttrc_ggml_step_begin(nullptr, 1, TTRC_PHASE_DECODE, 0, 1) == TTRC_E_INVAL,
          "bad phase / n_tokens 0 / TTRC_TOKEN_CURRENT / NULL tracer -> TTRC_E_INVAL");
    ttrc_ggml_stats bad{};
    bad.struct_size = 8;
    bad.abi_version = TTRC_ABI_VERSION;
    CHECK(ttrc_ggml_get_stats(tr, &bad) == TTRC_E_ABI, "get_stats with a wrong struct_size -> TTRC_E_ABI");
    CHECK(stats_of(tr).steps == 1, "stats count completed steps");
    g_ring->drain();

    CHECK(ttrc_ggml_publish_session_meta(tr, "Tiny GGUF", "q4_k_m", 24, TTRC_DEV_CPU, 42,
                                         "\"quant\":\"q4_k_m\",\"prompt_tokens\":7") == TTRC_OK,
          "publish_session_meta");
    const auto pk = g_ring->drain();
    CHECK(pk.size() == 1 && pk[0].packet_type == TTRC_PKT_SESSION_META, "one SessionMeta packet");
    if (pk.size() == 1) {
        const PacketPayload& m = pk[0];
        const std::string json(reinterpret_cast<const char*>(m.data), m.data_count);
        CHECK(name_of(m) == "Tiny GGUF" && tag_of(m) == "q4_k_m" && m.layer_index == 24 && m.aux_u64 == 42,
              "model id, dtype tag, n_layers 24, seed 42");
        CHECK(json.front() == '{' && json.back() == '}' &&
                  json.find("\"backend\":\"llama.cpp\"") != std::string::npos &&
                  json.find("\"timing_source\":\"ggml_cb_eval\"") != std::string::npos &&
                  json.find("\"notes\":\"ggml_cb_eval: host wall clock.") != std::string::npos &&
                  json.find("\"allow\":\"*\"") != std::string::npos &&
                  json.find("\"quant\":\"q4_k_m\",\"prompt_tokens\":7}") != std::string::npos,
              "manifest: backend, timing_source + caveat, tracer settings, caller's members");
    }
    const std::string huge = "\"pad\":\"" + std::string(5000, 'x') + "\"";
    CHECK(ttrc_ggml_publish_session_meta(tr, "m", "f32", 1, TTRC_DEV_CPU, 0, huge.c_str()) == TTRC_E_NOSPC,
          "a manifest over 4096 bytes -> TTRC_E_NOSPC");
    CHECK(ttrc_ggml_publish_session_meta(tr, nullptr, "f32", 1, TTRC_DEV_CPU, 0, nullptr) == TTRC_E_INVAL,
          "model_id NULL -> TTRC_E_INVAL");
    ttrc_ggml_tracer_destroy(tr);
}

#endif

} // namespace

int main() {
    std::printf("\n=== ggml bridge tests ===\n");
    test_presets();
#if defined(TTRC_WITH_GGML)
    char name[64];
    std::snprintf(name, sizeof name, "/tt_test_%d_ggml", int(getpid()));
    ttrc_session_config cfg{};
    cfg.struct_size = sizeof cfg;
    cfg.abi_version = TTRC_ABI_VERSION;
    cfg.capacity = 4096;
    cfg.shm_name = name;
    if (ttrc_session_open(&cfg) != TTRC_OK) {
        std::printf("  FAIL  could not open ring %s\n", name);
        return 1;
    }
    Ring ring(name);
    g_ring = &ring;
    test_options();
    test_allowlist();
    test_f32_packets();
    test_segments();
    test_strided_sampling();
    test_views();
    test_half_types();
    test_quantized();
    test_backend_buffer();
    test_attention();
    test_steps_and_meta();
    g_ring = nullptr;
    ttrc_session_close();
#else
    test_stub();
#endif
    std::printf("\n=== %d passed  %d failed ===\n\n", pass, fail);
    return fail == 0 ? 0 : 1;
}
