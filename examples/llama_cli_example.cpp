// llama_cli_example: trace a real GGUF model through llama.cpp with TensorTrace.
//
// usage: llama_cli_example -m MODEL.gguf [options]
//   -p, --prompt TEXT     prompt (default: the tensortrace-py default prompt)
//   -n, --n-predict N     tokens to generate, 1..4096 (default 32)
//   -t, --threads N       CPU threads (default: half the hardware threads)
//   --ngl N               layers to offload with a GPU build of llama.cpp (default 0)
//   --mode fast|deep      allowlist preset (default fast); deep adds the attention weights
//                         (kq_soft_max), disables flash attention and turns on 256-value sketches
//   --allow LIST          explicit allowlist (else $TENSORTRACE_GGML_ALLOW, else the preset)
//   --trace on|off        off: the identical run without the eval callback (default on)
//   --session NAME        ring name (default /tt_<pid>_<epoch>)
//   --capacity N          ring slots, a power of two in [16, 1048576] (default 4096)
//   --max-samples N       values sampled per tensor (default 65536)
//   --sketch N            ActivationSketch values per tensor, 0..1024 (0 = none)
//   --heads N             attention heads with AttnHead tiles, 0 = metrics only (default 4)
//   --warmup N            untraced warm-up passes before the timed run (default 1)
//   --no-chat             tokenize the prompt as is, without the model's chat template
//   --hold SECONDS        keep the ring open after the run, e.g. for the TUI (default 0)
//   --json                print a JSON summary on stdout instead of the generated text
//   --verbose             show llama.cpp's own log
//
// One llama_process() call per step: the prompt (prefill, token 0), then one call per generated
// token (greedy). With tracing on, each call is bracketed by ttrc_ggml_step_begin / _end and the
// bridge publishes the allowlisted tensors (include/tensortrace/ggml_bridge.h). Every llama.cpp
// call below was checked against include/llama.h of llama.cpp v1.2.0; the deprecated
// llama_decode / llama_batch_get_one / llama_batch_init are not used.
//
// Exit status: 0 done, 1 runtime error, 2 usage error, 130 / 143 interrupted (SIGINT / SIGTERM).

#include "tensortrace/c_api.h"
#include "tensortrace/ggml_bridge.h"

#include <llama.h>

#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr const char* kDefaultPrompt =
    "Explain in two sentences what the attention layers of a transformer do.";
constexpr uint32_t kDeepSketchValues = 256; // the PyTorch tracer's deep-mode default

volatile std::sig_atomic_t g_signal = 0;
bool g_verbose = false;

void on_signal(int sig) { g_signal = sig; }

void install_signal_handlers() {
    struct sigaction sa {};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
}

void log_callback(ggml_log_level level, const char* text, void*) {
    if (g_verbose || level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
}

struct Args {
    std::string model;
    std::string prompt = kDefaultPrompt;
    std::string session;
    std::string allow;
    bool allow_set = false;
    bool deep = false;
    bool trace = true;
    bool chat = true;
    bool json = false;
    uint64_t n_predict = 32;
    uint64_t threads = 0;
    uint64_t ngl = 0;
    uint64_t capacity = 4096;
    uint64_t max_samples = 0;
    int64_t sketch = -1; // -1: the mode's default
    uint64_t heads = TTRC_GGML_DEFAULT_MAX_HEADS;
    uint64_t warmup = 1;
    double hold = 0.0;
};

void usage(std::FILE* out) {
    std::fputs(
        "usage: llama_cli_example -m MODEL.gguf [-p PROMPT] [-n N] [-t THREADS] [--ngl N]\n"
        "                         [--mode fast|deep] [--allow LIST] [--trace on|off]\n"
        "                         [--session NAME] [--capacity N] [--max-samples N] [--sketch N]\n"
        "                         [--heads N] [--warmup N] [--no-chat] [--hold SECONDS] [--json]\n"
        "                         [--verbose]\n",
        out);
}

int usage_error(const std::string& msg) {
    std::fprintf(stderr, "llama_cli_example: %s\n", msg.c_str());
    usage(stderr);
    return 2;
}

bool parse_uint(const char* s, uint64_t lo, uint64_t hi, uint64_t& out) {
    if (s == nullptr || *s < '0' || *s > '9') return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (errno != 0 || *end != '\0' || v < lo || v > hi) return false;
    out = v;
    return true;
}

bool parse_seconds(const char* s, double& out) {
    if (s == nullptr || *s == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (errno != 0 || *end != '\0' || !(v >= 0.0 && v <= 86400.0)) return false;
    out = v;
    return true;
}

// 0: parsed; 1: --help printed (exit 0); 2: usage error (already reported).
int parse_args(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const char* v = i + 1 < argc ? argv[i + 1] : nullptr;
        const auto take = [&]() { ++i; };
        uint64_t u = 0;
        if (arg == "-h" || arg == "--help") {
            usage(stdout);
            return 1;
        } else if (arg == "--no-chat") {
            a.chat = false;
        } else if (arg == "--json") {
            a.json = true;
        } else if (arg == "--verbose") {
            g_verbose = true;
        } else if (v == nullptr) {
            return usage_error(arg + (arg.rfind("-", 0) == 0 ? " needs a value" : ": unexpected argument"));
        } else if (arg == "-m" || arg == "--model") {
            a.model = v;
            take();
        } else if (arg == "-p" || arg == "--prompt") {
            a.prompt = v;
            take();
        } else if (arg == "-n" || arg == "--n-predict") {
            if (!parse_uint(v, 1, 4096, a.n_predict)) return usage_error("-n must be in [1, 4096]");
            take();
        } else if (arg == "-t" || arg == "--threads") {
            if (!parse_uint(v, 1, 1024, a.threads)) return usage_error("-t must be in [1, 1024]");
            take();
        } else if (arg == "--ngl") {
            if (!parse_uint(v, 0, 1024, a.ngl)) return usage_error("--ngl must be in [0, 1024]");
            take();
        } else if (arg == "--mode") {
            if (std::strcmp(v, "fast") != 0 && std::strcmp(v, "deep") != 0) {
                return usage_error("--mode must be fast or deep");
            }
            a.deep = std::strcmp(v, "deep") == 0;
            take();
        } else if (arg == "--allow") {
            a.allow = v;
            a.allow_set = true;
            take();
        } else if (arg == "--trace") {
            if (std::strcmp(v, "on") != 0 && std::strcmp(v, "off") != 0) {
                return usage_error("--trace must be on or off");
            }
            a.trace = std::strcmp(v, "on") == 0;
            take();
        } else if (arg == "--session") {
            a.session = v[0] == '/' ? std::string(v) : "/" + std::string(v);
            take();
        } else if (arg == "--capacity") {
            if (!parse_uint(v, TTRC_MIN_CAPACITY, TTRC_MAX_CAPACITY, a.capacity) ||
                (a.capacity & (a.capacity - 1)) != 0) {
                return usage_error("--capacity must be a power of two in [16, 1048576]");
            }
            take();
        } else if (arg == "--max-samples") {
            if (!parse_uint(v, 1, 1u << 24, a.max_samples)) {
                return usage_error("--max-samples must be in [1, 16777216]");
            }
            take();
        } else if (arg == "--sketch") {
            if (!parse_uint(v, 0, TTRC_DATA_ELEMS, u)) return usage_error("--sketch must be in [0, 1024]");
            a.sketch = int64_t(u);
            take();
        } else if (arg == "--heads") {
            if (!parse_uint(v, 0, 0xFFFF, a.heads)) return usage_error("--heads must be in [0, 65535]");
            take();
        } else if (arg == "--warmup") {
            if (!parse_uint(v, 0, 16, a.warmup)) return usage_error("--warmup must be in [0, 16]");
            take();
        } else if (arg == "--hold") {
            if (!parse_seconds(v, a.hold)) return usage_error("--hold must be in [0, 86400] seconds");
            take();
        } else {
            return usage_error("unknown option " + arg);
        }
    }
    if (a.model.empty()) return usage_error("-m MODEL.gguf is required");
    if (!a.trace && (a.allow_set || !a.session.empty())) {
        return usage_error("--allow and --session need --trace on");
    }
    return 0;
}

std::string json_string(const std::string& s) {
    std::string out = "\"";
    for (const char ch : s) {
        const auto c = static_cast<unsigned char>(ch);
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char b[8];
                std::snprintf(b, sizeof b, "\\u%04x", unsigned(c));
                out += b;
            } else {
                out += ch;
            }
        }
    }
    out += '"';
    return out;
}

// SHA-256 (FIPS 180-4), for the run manifest's prompt_hash.
class Sha256 {
public:
    void update(const uint8_t* p, size_t n) {
        bits_ += uint64_t(n) * 8;
        while (n > 0) {
            const size_t take = std::min(n, sizeof buf_ - used_);
            std::memcpy(buf_ + used_, p, take);
            used_ += take;
            p += take;
            n -= take;
            if (used_ == sizeof buf_) {
                block();
                used_ = 0;
            }
        }
    }

    std::string hex() {
        const uint64_t bits = bits_;
        const uint8_t one = 0x80, zero = 0;
        update(&one, 1);
        while (used_ != 56) update(&zero, 1);
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) len[i] = uint8_t(bits >> (56 - 8 * i));
        update(len, sizeof len);
        std::string out;
        char b[9];
        for (const uint32_t v : h_) {
            std::snprintf(b, sizeof b, "%08x", unsigned(v));
            out += b;
        }
        return out;
    }

private:
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    void block() {
        static constexpr uint32_t k[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = uint32_t(buf_[4 * i]) << 24 | uint32_t(buf_[4 * i + 1]) << 16 |
                   uint32_t(buf_[4 * i + 2]) << 8 | uint32_t(buf_[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
    }

    uint32_t h_[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t buf_[64] = {};
    size_t used_ = 0;
    uint64_t bits_ = 0;
};

// "sha256:" + 16 hex digits over the token ids as little-endian int32: tensortrace-py's rule.
std::string prompt_hash(const std::vector<llama_token>& ids) {
    Sha256 sha;
    for (const llama_token id : ids) {
        const auto v = uint32_t(id);
        const uint8_t le[4] = {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)};
        sha.update(le, sizeof le);
    }
    return "sha256:" + sha.hex().substr(0, 16);
}

const char* quant_tag(llama_ftype f) {
    switch (f) {
    case LLAMA_FTYPE_ALL_F32: return "f32";
    case LLAMA_FTYPE_MOSTLY_F16: return "f16";
    case LLAMA_FTYPE_MOSTLY_BF16: return "bf16";
    case LLAMA_FTYPE_MOSTLY_Q4_0: return "q4_0";
    case LLAMA_FTYPE_MOSTLY_Q5_0: return "q5_0";
    case LLAMA_FTYPE_MOSTLY_Q8_0: return "q8_0";
    case LLAMA_FTYPE_MOSTLY_Q4_K_S: return "q4_k_s";
    case LLAMA_FTYPE_MOSTLY_Q4_K_M: return "q4_k_m";
    case LLAMA_FTYPE_MOSTLY_Q5_K_M: return "q5_k_m";
    case LLAMA_FTYPE_MOSTLY_Q6_K: return "q6_k";
    default: return "gguf";
    }
}

std::string chat_prompt(const llama_model* model, const std::string& user) {
    const char* tmpl = llama_model_chat_template(model, nullptr);
    if (tmpl == nullptr) return user;
    const llama_chat_message msg = {"user", user.c_str()};
    std::vector<char> buf(user.size() * 2 + 256);
    int32_t n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), int32_t(buf.size()));
    if (n > int32_t(buf.size())) {
        buf.resize(size_t(n));
        n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), int32_t(buf.size()));
    }
    if (n < 0) return {}; // a template llama.cpp cannot apply: the caller reports it
    return std::string(buf.data(), size_t(n));
}

std::vector<llama_token> tokenize(const llama_vocab* vocab, const std::string& text) {
    const int32_t n = -llama_tokenize(vocab, text.c_str(), int32_t(text.size()), nullptr, 0, true, true);
    if (n <= 0) return {};
    std::vector<llama_token> ids(static_cast<size_t>(n));
    if (llama_tokenize(vocab, text.c_str(), int32_t(text.size()), ids.data(), n, true, true) < 0) return {};
    return ids;
}

std::string piece(const llama_vocab* vocab, llama_token id) {
    char buf[256];
    const int32_t n = llama_token_to_piece(vocab, id, buf, int32_t(sizeof buf), 0, false);
    return n > 0 ? std::string(buf, size_t(n)) : std::string();
}

// The batch holds `n` tokens at positions pos0.. of sequence 0, logits for the last one only.
bool set_tokens(llama_batch_ext* batch, const llama_token* tokens, uint32_t n, llama_pos pos0) {
    llama_batch_ext_clear(batch);
    for (uint32_t i = 0; i < n; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos0 + llama_pos(i);
        if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos)) return false;
    }
    return llama_batch_ext_set_output_logits(batch, int32_t(n) - 1, true);
}

// Releases everything in reverse order of creation, on every exit path.
struct Runtime {
    bool backend = false;
    bool session = false;
    ttrc_ggml_tracer* tracer = nullptr;
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    llama_sampler* sampler = nullptr;
    llama_batch_ext* batch = nullptr;

    Runtime() = default;
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;
    ~Runtime() {
        if (batch != nullptr) llama_batch_ext_free(batch);
        if (sampler != nullptr) llama_sampler_free(sampler);
        if (ctx != nullptr) llama_free(ctx);
        if (model != nullptr) llama_model_free(model);
        if (backend) llama_backend_free();
        ttrc_ggml_tracer_destroy(tracer); // after llama_free: the context held the callback
        if (session) ttrc_session_close();
    }
};

double ms_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

std::string fmt(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.3f", v);
    return b;
}

int run(const Args& a) {
    install_signal_handlers();
    llama_log_set(log_callback, nullptr);
    Runtime rt;
    llama_backend_init();
    rt.backend = true;

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = int32_t(a.ngl);
    rt.model = llama_model_load_from_file(a.model.c_str(), mp);
    if (rt.model == nullptr) {
        std::fprintf(stderr, "llama_cli_example: could not load the model %s\n", a.model.c_str());
        return 1;
    }
    const llama_vocab* vocab = llama_model_get_vocab(rt.model);
    const std::string text = a.chat ? chat_prompt(rt.model, a.prompt) : a.prompt;
    if (text.empty()) {
        std::fprintf(stderr, "llama_cli_example: the model's chat template could not be applied; "
                             "use --no-chat\n");
        return 1;
    }
    const std::vector<llama_token> prompt = tokenize(vocab, text);
    if (prompt.empty()) {
        std::fprintf(stderr, "llama_cli_example: the prompt tokenized to nothing\n");
        return 1;
    }
    const auto n_prompt = uint32_t(prompt.size());
    const uint32_t threads =
        a.threads != 0 ? uint32_t(a.threads) : std::max(1u, std::thread::hardware_concurrency() / 2);
    char name_buf[256];
    std::string model_id = llama_model_meta_val_str(rt.model, "general.name", name_buf, sizeof name_buf) > 0
                               ? std::string(name_buf)
                               : a.model.substr(a.model.find_last_of('/') + 1);
    const char* quant = quant_tag(llama_model_ftype(rt.model));
    const std::string hash = prompt_hash(prompt);
    const char* mode = a.deep ? "deep" : "fast";

    std::string allow;
    if (a.trace) {
        ttrc_session_config cfg{};
        cfg.struct_size = sizeof cfg;
        cfg.abi_version = TTRC_ABI_VERSION;
        cfg.capacity = uint32_t(a.capacity);
        cfg.shm_name = a.session.empty() ? nullptr : a.session.c_str();
        int rc = ttrc_session_open(&cfg);
        if (rc != TTRC_OK) {
            std::fprintf(stderr, "llama_cli_example: could not open the ring %s: %s\n",
                         a.session.empty() ? "(default)" : a.session.c_str(), ttrc_strerror(rc));
            return rc == TTRC_E_INVAL ? 2 : 1;
        }
        rt.session = true;
        ttrc_ggml_options o{};
        o.struct_size = sizeof o;
        o.abi_version = TTRC_ABI_VERSION;
        const char* env = std::getenv("TENSORTRACE_GGML_ALLOW");
        if (a.allow_set) {
            o.allow = a.allow.c_str();
        } else if (env == nullptr || env[0] == '\0') {
            o.allow = a.deep ? TTRC_GGML_ALLOW_DEEP : TTRC_GGML_ALLOW_FAST;
        }
        o.max_samples = uint32_t(a.max_samples);
        o.sketch_values = a.sketch >= 0 ? uint32_t(a.sketch) : (a.deep ? kDeepSketchValues : 0u);
        o.max_heads = a.heads != 0 ? uint32_t(a.heads) : TTRC_GGML_DEFAULT_MAX_HEADS;
        o.flags = a.heads == 0 ? TTRC_GGML_METRICS_ONLY : 0u;
        rc = ttrc_ggml_tracer_create(&o, &rt.tracer);
        if (rc != TTRC_OK) {
            std::fprintf(stderr, "llama_cli_example: could not create the tracer: %s\n",
                         rc == TTRC_GGML_E_UNAVAILABLE ? "built without llama.cpp" : ttrc_strerror(rc));
            return rc == TTRC_E_INVAL ? 2 : 1;
        }
        allow = o.allow != nullptr ? o.allow : env;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_prompt + uint32_t(a.n_predict) + 1;
    cp.n_batch = n_prompt;  // the whole prompt in one llama_process() call ...
    cp.n_ubatch = n_prompt; // ... and in one ubatch, so each traced tensor appears once per step
    cp.n_threads = int32_t(threads);
    cp.n_threads_batch = int32_t(threads);
    cp.no_perf = true;
    // Deep mode reads the attention probabilities, which flash attention never materializes.
    cp.flash_attn_type = a.deep ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    if (a.trace) { // there is no setter: cb_eval must be set before the context is created
        cp.cb_eval = ttrc_ggml_eval_callback;
        cp.cb_eval_user_data = rt.tracer;
    }
    rt.ctx = llama_init_from_model(rt.model, cp);
    if (rt.ctx == nullptr) {
        std::fprintf(stderr, "llama_cli_example: could not create the llama context\n");
        return 1;
    }
    rt.batch = llama_batch_ext_init(rt.ctx);
    rt.sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (rt.batch == nullptr || rt.sampler == nullptr) {
        std::fprintf(stderr, "llama_cli_example: could not create the batch or the sampler\n");
        return 1;
    }
    llama_sampler_chain_add(rt.sampler, llama_sampler_init_greedy());

    char ring[TTRC_MAX_SHM_NAME + 1] = "";
    if (a.trace) {
        char host[256] = "";
        if (gethostname(host, sizeof host - 1) != 0) host[0] = '\0';
        std::string extra = "\"model_path\":" + json_string(a.model);
        extra += ",\"quant\":" + json_string(quant);
        extra += ",\"mode\":" + json_string(mode);
        extra += std::string(",\"flash_attn\":") + (a.deep ? "\"disabled\"" : "\"auto\"");
        extra += ",\"n_ctx\":" + std::to_string(llama_n_ctx(rt.ctx));
        extra += ",\"n_threads\":" + std::to_string(threads);
        extra += ",\"n_gpu_layers\":" + std::to_string(a.ngl);
        extra += ",\"prompt_hash\":" + json_string(hash);
        extra += ",\"prompt_tokens\":" + std::to_string(n_prompt);
        extra += ",\"max_new_tokens\":" + std::to_string(a.n_predict);
        extra += std::string(",\"chat_template\":") + (a.chat ? "true" : "false");
        extra += ",\"do_sample\":false,\"hostname\":" + json_string(host);
        const int rc = ttrc_ggml_publish_session_meta(rt.tracer, model_id.c_str(), quant,
                                                      uint32_t(llama_model_n_layer(rt.model)),
                                                      a.ngl > 0 ? TTRC_DEV_OTHER : TTRC_DEV_CPU, 0,
                                                      extra.c_str());
        if (rc != TTRC_OK) {
            std::fprintf(stderr, "llama_cli_example: could not publish the session metadata: %s\n",
                         ttrc_strerror(rc));
            return 1;
        }
        ttrc_session_name(ring, sizeof ring);
        std::fprintf(stderr, "llama_cli_example: tracing %s (%s, %s mode) into ring %s\n",
                     model_id.c_str(), quant, mode, ring);
    }

    // Warm-up: no step is open, so the eval callback asks for nothing and nothing is published.
    for (uint64_t w = 0; w < a.warmup && g_signal == 0; ++w) {
        const uint32_t n = std::min<uint32_t>(n_prompt, 8);
        if (!set_tokens(rt.batch, prompt.data(), n, 0) ||
            llama_process(rt.ctx, LLAMA_PROCESS_TYPE_DECODE, rt.batch) != 0) {
            std::fprintf(stderr, "llama_cli_example: the warm-up pass failed\n");
            return 1;
        }
        llama_memory_clear(llama_get_memory(rt.ctx), true);
    }

    using clock = std::chrono::steady_clock;
    std::vector<double> step_ms;
    std::string generated_text;
    uint32_t n_past = 0, n_step = n_prompt, generated = 0;
    uint64_t token = 0;
    bool failed = false, warned = false;
    if (!set_tokens(rt.batch, prompt.data(), n_prompt, 0)) {
        std::fprintf(stderr, "llama_cli_example: the prompt does not fit the batch\n");
        return 1;
    }
    const auto run_start = clock::now();
    while (g_signal == 0) {
        const uint32_t phase = token == 0 ? TTRC_PHASE_PREFILL : TTRC_PHASE_DECODE;
        bool traced = false;
        if (a.trace) {
            const int rc = ttrc_ggml_step_begin(rt.tracer, token, phase, n_past, n_step);
            traced = rc == TTRC_OK;
            if (!traced && !warned) {
                std::fprintf(stderr, "llama_cli_example: step %llu not traced: %s\n",
                             static_cast<unsigned long long>(token), ttrc_strerror(rc));
                warned = true;
            }
        }
        const auto t0 = clock::now();
        const int32_t rc = llama_process(rt.ctx, LLAMA_PROCESS_TYPE_DECODE, rt.batch);
        const auto t1 = clock::now();
        if (traced) ttrc_ggml_step_end(rt.tracer);
        if (rc != 0) {
            std::fprintf(stderr, "llama_cli_example: llama_process failed (%d)\n", int(rc));
            failed = true;
            break;
        }
        step_ms.push_back(ms_between(t0, t1));
        n_past += n_step;
        ++token;
        const llama_token id = llama_sampler_sample(rt.sampler, rt.ctx, -1);
        if (llama_vocab_is_eog(vocab, id)) break;
        const std::string p = piece(vocab, id);
        generated_text += p;
        ++generated;
        if (!a.json) {
            std::fputs(p.c_str(), stdout);
            std::fflush(stdout);
        }
        if (generated >= a.n_predict) break;
        n_step = 1;
        if (!set_tokens(rt.batch, &id, 1, llama_pos(n_past))) {
            std::fprintf(stderr, "llama_cli_example: could not queue the next token\n");
            failed = true;
            break;
        }
    }
    const double total_ms = ms_between(run_start, clock::now());
    if (!a.json) std::fputs("\n", stdout);

    for (double left = a.hold; left > 0.0 && g_signal == 0; left -= 0.05) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    std::vector<double> decode(step_ms.begin() + (step_ms.empty() ? 0 : 1), step_ms.end());
    std::sort(decode.begin(), decode.end());
    const double prefill_ms = step_ms.empty() ? 0.0 : step_ms.front();
    const double median = decode.empty() ? 0.0
                          : decode.size() % 2 == 1
                              ? decode[decode.size() / 2]
                              : 0.5 * (decode[decode.size() / 2 - 1] + decode[decode.size() / 2]);
    ttrc_ggml_stats ts{};
    ts.struct_size = sizeof ts;
    ts.abi_version = TTRC_ABI_VERSION;
    ttrc_producer_stats ps{};
    ps.struct_size = sizeof ps;
    ps.abi_version = TTRC_ABI_VERSION;
    if (a.trace) {
        ttrc_ggml_get_stats(rt.tracer, &ts);
        ttrc_producer_get_stats(&ps);
    }

    if (a.json) {
        std::string j = "{\"model\":" + json_string(a.model);
        j += ",\"model_id\":" + json_string(model_id);
        j += ",\"quant\":" + json_string(quant);
        j += ",\"n_layers\":" + std::to_string(llama_model_n_layer(rt.model));
        j += ",\"n_head\":" + std::to_string(llama_model_n_head(rt.model));
        j += ",\"mode\":" + json_string(mode);
        j += std::string(",\"trace\":") + (a.trace ? "true" : "false");
        j += ",\"allow\":" + json_string(allow);
        j += std::string(",\"flash_attn\":") + (a.deep ? "\"disabled\"" : "\"auto\"");
        j += ",\"threads\":" + std::to_string(threads);
        j += ",\"session\":" + json_string(ring);
        j += ",\"prompt_tokens\":" + std::to_string(n_prompt);
        j += ",\"prompt_hash\":" + json_string(hash);
        j += ",\"prompt_ids\":[";
        for (size_t i = 0; i < prompt.size(); ++i) j += (i ? "," : "") + std::to_string(prompt[i]);
        j += "],\"generated\":" + std::to_string(generated);
        j += ",\"steps\":" + std::to_string(step_ms.size());
        j += ",\"prefill_ms\":" + fmt(prefill_ms);
        j += ",\"decode_ms_median\":" + fmt(median);
        j += ",\"decode_ms_min\":" + fmt(decode.empty() ? 0.0 : decode.front());
        j += ",\"decode_ms_max\":" + fmt(decode.empty() ? 0.0 : decode.back());
        j += ",\"decode_tok_s\":" + fmt(median > 0.0 ? 1000.0 / median : 0.0);
        j += ",\"total_ms\":" + fmt(total_ms);
        j += ",\"step_ms\":[";
        for (size_t i = 0; i < step_ms.size(); ++i) j += (i ? "," : "") + fmt(step_ms[i]);
        j += "],\"tracer\":{\"steps\":" + std::to_string(ts.steps);
        j += ",\"observed\":" + std::to_string(ts.observed);
        j += ",\"published\":" + std::to_string(ts.published);
        j += ",\"no_values\":" + std::to_string(ts.no_values);
        j += ",\"device_reads\":" + std::to_string(ts.device_reads);
        j += ",\"errors\":" + std::to_string(ts.errors);
        j += "},\"producer\":{\"packets_published\":" + std::to_string(ps.packets_published);
        j += ",\"publish_errors\":" + std::to_string(ps.publish_errors);
        j += "},\"interrupted\":" + std::string(g_signal != 0 ? "true" : "false");
        j += ",\"text\":" + json_string(generated_text) + "}\n";
        std::fputs(j.c_str(), stdout);
    } else {
        std::fprintf(stderr,
                     "llama_cli_example: prompt %u tokens, prefill %.1f ms; %u generated, decode "
                     "median %.1f ms/token (%.2f tokens/s)%s\n",
                     n_prompt, prefill_ms, generated, median, median > 0.0 ? 1000.0 / median : 0.0,
                     a.trace ? "" : " [untraced]");
        if (a.trace) {
            std::fprintf(stderr,
                         "llama_cli_example: %llu tensors observed, %llu packets published, %llu "
                         "errors\n",
                         static_cast<unsigned long long>(ts.observed),
                         static_cast<unsigned long long>(ts.published),
                         static_cast<unsigned long long>(ts.errors + ps.publish_errors));
        }
    }
    std::fflush(stdout);
    if (g_signal != 0) return 128 + int(g_signal);
    return failed ? 1 : 0;
}

} // namespace

int main(int argc, char** argv) {
    Args a;
    const int parsed = parse_args(argc, argv, a);
    if (parsed == 1) return 0;
    if (parsed != 0) return parsed;
    return run(a);
}
