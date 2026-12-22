// tensortrace_demo: deterministic, seeded demo producer (no GPU, no model weights).
//
// Simulates a decoder-only transformer (16 layers by default) through the C ABI: prefill with a
// causal attention tile, decode steps with 1 x K attention rows, per-head AttnHead packets,
// activation sketches, nested CPU timing and a scripted anomaly schedule (NaN, outlier,
// attention sink, latency spike, Inf). The same --seed always publishes the same statistics.
#include "tensortrace/c_api.h"
#include "tensortrace/demo_sim.hpp"

#include <signal.h>
#include <time.h>
#include <unistd.h>

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

volatile sig_atomic_t g_stop = 0;

extern "C" void on_stop_signal(int) { g_stop = 1; } // async-signal-safe: sets a flag, nothing else

void usage(FILE* out) {
    std::fprintf(out,
                 "usage: tensortrace_demo [options]\n"
                 "\n"
                 "Deterministic demo producer: a seeded transformer simulation published through\n"
                 "libtensortrace_hook.so. Watch it with:  tensortrace attach --session NAME\n"
                 "\n"
                 "  --seed N            random seed (default 42); same seed = same statistics\n"
                 "  --layers N          transformer blocks, 1..64 (default 16)\n"
                 "  --heads N           attention heads published per layer, 0..16 (default 4)\n"
                 "  --prompt-len N      prefill tokens per request, 1..512 (default 28)\n"
                 "  --decode-tokens N   decode steps per request, 0..100000 (default 48)\n"
                 "  --requests N        requests to run, 0 = until SIGINT/SIGTERM (default 0)\n"
                 "  --tokens-per-s X    pacing of steps, 0 = no pacing (default 10)\n"
                 "  --speed X           scale of the simulated layer times, 0 = none (default 1)\n"
                 "  --samples N         activation samples per layer packet, 16..65536 (default 2048)\n"
                 "  --sketch-values N   values per activation sketch, 0..1024 (default 256)\n"
                 "  --no-anomalies      disable the scripted anomaly schedule\n"
                 "  --name NAME         shared-memory ring name, e.g. /tt_demo (default: /tt_<pid>_<epoch>)\n"
                 "  --capacity N        ring slots, power of 2 in [16, 1048576] (default 4096)\n"
                 "  --quiet             print only errors\n"
                 "  -h, --help          show this help\n");
}

bool parse_u64(const char* s, uint64_t max, uint64_t* out) {
    if (s == nullptr || *s == '\0' || *s == '-' || *s == '+') return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v > max) return false;
    *out = v;
    return true;
}

bool parse_double(const char* s, double max, double* out) {
    if (s == nullptr || *s == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !std::isfinite(v) || v < 0.0 || v > max) return false;
    *out = v;
    return true;
}

void sleep_until(const timespec& t) {
    while (!g_stop && clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &t, nullptr) == EINTR) {
    }
}

} // namespace

int main(int argc, char** argv) {
    tt::demo::DemoOptions o;
    double tokens_per_s = 10.0;
    uint64_t capacity = 4096;
    std::string name;
    bool quiet = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const char* v = i + 1 < argc ? argv[i + 1] : nullptr;
        uint64_t n = 0;
        auto need = [&](bool ok) {
            if (!ok) {
                std::fprintf(stderr, "tensortrace_demo: invalid value for %s: %s\n", a.c_str(), v ? v : "(missing)");
                std::exit(2);
            }
            ++i;
        };
        if (a == "-h" || a == "--help") {
            usage(stdout);
            return 0;
        } else if (a == "--seed") {
            need(parse_u64(v, UINT64_MAX, &n));
            o.seed = n;
        } else if (a == "--layers") {
            need(parse_u64(v, 64, &n));
            o.layers = uint32_t(n);
        } else if (a == "--heads") {
            need(parse_u64(v, 16, &n));
            o.heads = uint32_t(n);
        } else if (a == "--prompt-len") {
            need(parse_u64(v, 512, &n));
            o.prompt_len = uint32_t(n);
        } else if (a == "--decode-tokens") {
            need(parse_u64(v, 100000, &n));
            o.decode_tokens = uint32_t(n);
        } else if (a == "--requests") {
            need(parse_u64(v, UINT32_MAX, &n));
            o.requests = uint32_t(n);
        } else if (a == "--tokens-per-s") {
            need(parse_double(v, 1e6, &tokens_per_s));
        } else if (a == "--speed") {
            need(parse_double(v, 1000.0, &o.speed));
        } else if (a == "--samples") {
            need(parse_u64(v, 65536, &n));
            o.samples = uint32_t(n);
        } else if (a == "--sketch-values") {
            need(parse_u64(v, 1024, &n));
            o.sketch_values = uint32_t(n);
        } else if (a == "--no-anomalies") {
            o.anomalies = false;
        } else if (a == "--name") {
            need(v != nullptr && *v != '\0');
            name = v;
        } else if (a == "--capacity") {
            need(parse_u64(v, TTRC_MAX_CAPACITY, &capacity));
        } else if (a == "--quiet") {
            quiet = true;
        } else {
            std::fprintf(stderr, "tensortrace_demo: unknown option %s (see --help)\n", a.c_str());
            return 2;
        }
    }
    const std::string bad = tt::demo::validate_options(o);
    if (!bad.empty()) {
        std::fprintf(stderr, "tensortrace_demo: %s\n", bad.c_str());
        return 2;
    }

    struct sigaction sa {};
    sa.sa_handler = on_stop_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGHUP, &sa, nullptr);

    ttrc_session_config cfg{};
    cfg.struct_size = sizeof cfg;
    cfg.abi_version = TTRC_ABI_VERSION;
    cfg.capacity = uint32_t(capacity);
    cfg.shm_name = name.empty() ? nullptr : name.c_str();
    int rc = ttrc_session_open(&cfg);
    if (rc != TTRC_OK) {
        std::fprintf(stderr, "tensortrace_demo: cannot open the ring: %s\n", ttrc_strerror(rc));
        return 1;
    }
    char ring[128] = {};
    if (ttrc_session_name(ring, sizeof ring) < 0) std::snprintf(ring, sizeof ring, "?");

    tt::demo::Simulator sim(o);
    const tt::demo::StepPackets per = tt::demo::packets_per_step(o);
    if (!quiet) {
        std::printf("tensortrace-demo: %s, seed %llu, %u layers, %u heads, prompt %u + %u decode tokens per request\n",
                    sim.model_id().c_str(), (unsigned long long)o.seed, o.layers, o.heads, o.prompt_len,
                    o.decode_tokens);
        std::printf("tensortrace-demo: publishing to %s (capacity %u, %u packets per step)\n", ring,
                    ttrc_session_capacity(), per.total());
        std::printf("tensortrace-demo: watch with:  tensortrace attach --session %s\n", ring);
        std::fflush(stdout);
    }

    rc = sim.publish_session_meta();
    timespec next{};
    clock_gettime(CLOCK_MONOTONIC, &next);
    const uint64_t period_ns = tokens_per_s > 0.0 ? uint64_t(1e9 / tokens_per_s) : 0;
    uint32_t announced = UINT32_MAX;
    while (rc == TTRC_OK && !g_stop && !sim.finished()) {
        if (!quiet && sim.next_is_prefill() && sim.request() != announced) {
            announced = sim.request();
            std::printf("tensortrace-demo: request %u (tokens from %llu)\n", announced + 1,
                        (unsigned long long)sim.next_token());
            std::fflush(stdout);
        }
        rc = sim.step();
        if (period_ns != 0) {
            const uint64_t ns = uint64_t(next.tv_nsec) + period_ns;
            next.tv_sec += time_t(ns / 1'000'000'000u);
            next.tv_nsec = long(ns % 1'000'000'000u);
            timespec now{};
            clock_gettime(CLOCK_MONOTONIC, &now);
            if (now.tv_sec > next.tv_sec || (now.tv_sec == next.tv_sec && now.tv_nsec > next.tv_nsec)) {
                next = now; // running behind: do not try to catch up
            } else {
                sleep_until(next);
            }
        }
    }

    ttrc_producer_stats ps{};
    ps.struct_size = sizeof ps;
    ps.abi_version = TTRC_ABI_VERSION;
    const int stats_rc = ttrc_producer_get_stats(&ps);
    const int close_rc = ttrc_session_close(); // marks the ring CLOSING and unlinks it
    if (rc != TTRC_OK) {
        std::fprintf(stderr, "tensortrace_demo: publishing failed: %s\n", ttrc_strerror(rc));
        return 1;
    }
    if (!quiet && stats_rc == TTRC_OK) {
        std::printf("tensortrace-demo: stopped after %llu steps, %llu packets published (%llu errors)\n",
                    (unsigned long long)sim.steps_done(), (unsigned long long)ps.packets_published,
                    (unsigned long long)ps.publish_errors);
    }
    return close_rc == TTRC_OK ? 0 : 1;
}
