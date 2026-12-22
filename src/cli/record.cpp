// tensortrace record: copies every packet of one live session into a .ttrc file (P3.2).
//
// The recording ends when the producer closes its session (after the ring is drained), when it
// dies (the rest is drained), when it restarts (the new session is not mixed in), after
// --duration or --max-packets, or on SIGINT / SIGTERM / SIGHUP: the handler only stores the
// signal number; the loop then drains what is already in the ring and closes the file.
#include "cli_common.hpp"

#include "tensortrace/exporters.hpp"
#include "tensortrace/reader.hpp"

#include <signal.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <string>
#include <vector>

namespace {

std::atomic<std::sig_atomic_t> g_stop{0};
static_assert(std::atomic<std::sig_atomic_t>::is_always_lock_free,
              "the signal flag must be lock-free to be async-signal-safe");

} // namespace

extern "C" {
// Async-signal-safe: one lock-free atomic store, nothing else.
static void tt_record_on_signal(int sig) { g_stop.store(sig, std::memory_order_relaxed); }
}

namespace tt::cli {
namespace {

void record_usage(std::FILE* f) {
    std::fprintf(f,
                 "usage: tensortrace record -o FILE [options]\n"
                 "\n"
                 "Copies every packet of a live session into a .ttrc file (replay it with\n"
                 "tensortrace replay FILE). The file is created 0600 and never follows a symlink.\n"
                 "\n"
                 "options:\n"
                 "  -o, --output FILE   the .ttrc file to write (required)\n"
                 "  --force             replace FILE if it exists (a regular file of yours)\n"
                 "  --session NAME      ring to record (default: $TENSORTRACE_SHM_NAME, else the\n"
                 "                      newest live session; waits until one appears)\n"
                 "  --from-tail         start at the newest packet instead of the oldest one\n"
                 "  --duration S        stop after S seconds\n"
                 "  --max-packets N     stop after N packets\n"
                 "  --json              print a JSON summary on stdout at the end\n"
                 "  -q, --quiet         no progress messages on stderr\n"
                 "  -h, --help          show this help\n"
                 "\n"
                 "The recording also stops when the producer closes its session, dies or restarts.\n"
                 "Ctrl+C, SIGTERM and SIGHUP stop it cleanly. Exit codes: 0 recorded, 1 the file\n"
                 "could not be written, 2 invalid arguments.\n");
}

void install_stop_handlers() {
    struct sigaction sa {};
    sa.sa_handler = tt_record_on_signal;
    sigemptyset(&sa.sa_mask);
    for (const int sig : {SIGINT, SIGTERM, SIGHUP}) sigaction(sig, &sa, nullptr);
}

std::string json_summary(const std::string& path, const ShmReader& r, const TtrcWriter& w, const std::string& stopped) {
    std::string s = "{\"event\":\"done\",\"path\":";
    json_append_string(s, path);
    s += ",\"session\":";
    json_append_string(s, r.session_name());
    s += ",\"packets\":";
    json_append_uint(s, w.records());
    s += ",\"bytes\":";
    json_append_uint(s, w.bytes());
    s += ",\"dropped\":";
    json_append_uint(s, r.stats().dropped_packets);
    s += ",\"corrupt\":";
    json_append_uint(s, r.stats().corrupt_packets);
    s += ",\"sanitized\":";
    json_append_uint(s, r.stats().sanitized_packets);
    s += ",\"stopped\":";
    json_append_string(s, stopped);
    s += ",\"ok\":";
    s += w.ok() ? "true" : "false";
    s += '}';
    return s;
}

} // namespace

int record_main(int argc, char** argv) {
    std::string out, session;
    bool force = false, from_tail = false, json = false, quiet = false;
    double duration_s = 0;
    uint64_t max_packets = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        auto value = [&](const char* opt) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "tensortrace record: %s needs a value\n", opt);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            record_usage(stdout);
            return 0;
        }
        if (a == "-o" || a == "--output") {
            out = value("--output");
            if (out.empty()) {
                std::fprintf(stderr, "tensortrace record: --output must not be empty\n");
                return 2;
            }
        } else if (a == "--force") {
            force = true;
        } else if (a == "--session") {
            const char* v = value("--session");
            session = session_arg(v);
            if (session.empty()) {
                std::fprintf(stderr, "tensortrace record: invalid --session '%s' (expected /NAME of [A-Za-z0-9_.-])\n", v);
                return 2;
            }
        } else if (a == "--from-tail") {
            from_tail = true;
        } else if (a == "--duration") {
            const char* v = value("--duration");
            if (!parse_real(v, 0.001, 1e7, &duration_s)) {
                std::fprintf(stderr, "tensortrace record: --duration must be a number of seconds from 0.001 to 1e7 (got '%s')\n", v);
                return 2;
            }
        } else if (a == "--max-packets") {
            const char* v = value("--max-packets");
            if (!parse_count(v, 1, UINT64_MAX, &max_packets)) {
                std::fprintf(stderr, "tensortrace record: --max-packets must be a whole number >= 1 (got '%s')\n", v);
                return 2;
            }
        } else if (a == "--json") {
            json = true;
        } else if (a == "-q" || a == "--quiet") {
            quiet = true;
        } else {
            std::fprintf(stderr, "tensortrace record: unknown argument '%s' (see tensortrace record --help)\n", argv[i]);
            return 2;
        }
    }
    if (out.empty()) {
        std::fprintf(stderr, "tensortrace record: -o FILE is required (see tensortrace record --help)\n");
        return 2;
    }
    if (!force && access(out.c_str(), F_OK) == 0) {
        std::fprintf(stderr, "tensortrace record: %s exists (use --force to replace it)\n", out.c_str());
        return 1;
    }
    std::string err;
    const int fd = open_export_file(out, force, &err);
    if (fd < 0) {
        std::fprintf(stderr, "tensortrace record: %s: %s\n", out.c_str(), err.c_str());
        return 1;
    }

    g_stop.store(0);
    install_stop_handlers();
    ReaderOptions ro;
    ro.name = session;
    ro.from_tail = from_tail;
    ro.attach_retry_ns = 20'000'000;
    ro.check_interval_ns = 50'000'000;
    ShmReader reader(ro);

    TtrcWriter writer;
    bool header = false;
    RunManifest manifest;
    // The header is written with the first packets, so it carries the SessionMeta that a
    // producer publishes first; a file that receives no packet still gets a valid header.
    const auto write_header = [&] {
        if (header) return;
        header = true;
        if (manifest.session.empty()) manifest.session = reader.session_name().empty() ? session : reader.session_name();
        if (manifest.hostname.empty()) {
            char host[256] = {};
            // A shared-memory ring lives on this host, so this is the producer's host too.
            if (gethostname(host, sizeof host - 1) == 0) manifest.hostname = host;
        }
        writer.open(fd, manifest);
    };

    const uint64_t start = monotonic_ns();
    const uint64_t deadline = duration_s > 0 ? start + uint64_t(duration_s * 1e9) : UINT64_MAX;
    uint64_t epoch = 0, generation = 0;
    bool have_epoch = false;
    std::string stopped; // machine-readable reason ("closed", "signal", ...); "" while recording
    std::string why;
    std::vector<PacketPayload> batch;
    batch.reserve(4096);
    // Writes the packets of the recorded session; false once the recording must end.
    const auto take = [&](size_t n) {
        size_t keep = n;
        for (size_t i = 0; i < n; ++i) {
            if (!have_epoch) {
                have_epoch = true;
                epoch = batch[i].producer_epoch;
            }
            if (batch[i].producer_epoch != epoch) { // a restarted producer: a new session
                keep = i;
                stopped = "restart";
                why = "the producer restarted (a new session is not mixed in)";
                break;
            }
        }
        if (max_packets > 0) keep = size_t(std::min<uint64_t>(keep, max_packets - writer.records()));
        if (!header) {
            for (size_t i = 0; i < keep; ++i) manifest_merge_session_meta(manifest, batch[i]);
            write_header();
        }
        for (size_t i = 0; i < keep && writer.ok(); ++i) writer.write(batch[i]);
        if (!writer.ok()) {
            stopped = "write-error";
            why = "the file could not be written";
            return false;
        }
        if (max_packets > 0 && writer.records() >= max_packets) {
            stopped = "max-packets";
            why = "--max-packets reached";
            return false;
        }
        return stopped.empty();
    };

    bool announced = false;
    for (;;) {
        batch.clear();
        const size_t n = reader.poll(batch, 4096);
        if (n > 0 && !take(n)) break;
        if (!announced && reader.generation() >= 1) {
            announced = true;
            generation = reader.generation();
            if (!quiet) {
                std::fprintf(stderr, "tensortrace record: recording %s to %s (Ctrl+C stops)\n",
                             reader.session_name().c_str(), out.c_str());
            }
        }
        if (announced) {
            if (reader.generation() != generation) {
                stopped = "restart";
                why = "the producer restarted (a new session is not mixed in)";
                break;
            }
            if (reader.state() == ReaderState::Waiting) {
                stopped = "closed";
                why = "the producer closed the session";
                break;
            }
            if (reader.state() == ReaderState::Stale && n == 0 && reader.read_head() >= reader.write_head()) {
                stopped = "stale";
                why = "the producer died; everything it published was recorded";
                break;
            }
        }
        if (g_stop.load(std::memory_order_relaxed) != 0) {
            stopped = "signal";
            why = "stopped by a signal";
            break;
        }
        if (monotonic_ns() >= deadline) {
            stopped = "duration";
            why = "--duration elapsed";
            break;
        }
        if (n == 0) {
            const timespec pause{0, 2'000'000};
            nanosleep(&pause, nullptr);
        }
    }
    // A signal or the deadline: keep what was already published (at most a second more).
    if (stopped == "signal" || stopped == "duration") {
        const uint64_t drain_end = monotonic_ns() + 1'000'000'000ull;
        while (monotonic_ns() < drain_end) {
            batch.clear();
            const size_t n = reader.poll(batch, 4096);
            if (n == 0 || !take(n)) break;
        }
    }
    write_header();
    const bool ok = writer.close();
    const ReaderStats& rs = reader.stats();
    if (!quiet || !ok) {
        std::fprintf(stderr,
                     "tensortrace record: %llu packets -> %s (%.1f MB): %llu dropped, %llu corrupt, %llu sanitized; %s\n",
                     (unsigned long long)writer.records(), out.c_str(), double(writer.bytes()) / 1e6,
                     (unsigned long long)rs.dropped_packets, (unsigned long long)rs.corrupt_packets,
                     (unsigned long long)rs.sanitized_packets, why.c_str());
        if (!announced) std::fprintf(stderr, "tensortrace record: no session was attached\n");
        if (rs.dropped_packets > 0) {
            std::fprintf(stderr,
                         "tensortrace record: warning: %llu packets were overwritten before they could be recorded "
                         "(a larger ring or a faster disk avoids this)\n",
                         (unsigned long long)rs.dropped_packets);
        }
        if (!ok) std::fprintf(stderr, "tensortrace record: %s: %s\n", out.c_str(), writer.error().c_str());
    }
    if (json) {
        std::printf("%s\n", json_summary(out, reader, writer, stopped).c_str());
        std::fflush(stdout);
    }
    reader.detach();
    return ok ? 0 : 1;
}

} // namespace tt::cli
