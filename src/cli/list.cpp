// tensortrace list: the TensorTrace sessions in shared memory (P4.1).
//
// Every /dev/shm/tt_* ring this user can open, newest first, with its state: live (a producer
// holds the ring's lock), stale (the producer died without closing it: still readable),
// closing, starting, or invalid (the header does not validate). --json prints one JSON array.
#include "cli_common.hpp"

#include "tensortrace/c_api.h"
#include "tensortrace/exporters.hpp"
#include "tensortrace/reader.hpp"

#include <time.h>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace tt::cli {
namespace {

void list_usage(std::FILE* f) {
    std::fprintf(f,
                 "usage: tensortrace list [--json]\n"
                 "\n"
                 "Lists the TensorTrace sessions (shared-memory rings /dev/shm/tt_*) that this\n"
                 "user can open, newest first. STATE is live (a producer is writing), stale\n"
                 "(the producer died without closing it; the data can still be read), closing,\n"
                 "starting, or invalid (the header does not validate; NOTE says why). PACKETS\n"
                 "counts every packet published since the ring was created.\n"
                 "\n"
                 "options:\n"
                 "  --json      print one JSON array instead of the table\n"
                 "  -h, --help  show this help\n"
                 "\n"
                 "Attach to one with:  tensortrace attach --session NAME\n");
}

const char* state_of(const SessionInfo& s) {
    if (s.state == TTRC_STATE_INIT) return "starting";
    if (!s.error.empty()) return "invalid";
    if (s.state == TTRC_STATE_READY) return s.writer_alive ? "live" : "stale";
    if (s.state == TTRC_STATE_CLOSING) return "closing";
    return "invalid";
}

uint64_t realtime_now_ns() {
    timespec t{};
    clock_gettime(CLOCK_REALTIME, &t);
    return uint64_t(t.tv_sec) * 1'000'000'000ull + uint64_t(t.tv_nsec);
}

std::string age_text(uint64_t created_ns, uint64_t now_ns) {
    if (created_ns == 0 || created_ns > now_ns) return "-";
    const uint64_t s = (now_ns - created_ns) / 1'000'000'000ull;
    char buf[32];
    if (s < 1) return "<1s";
    if (s < 120) std::snprintf(buf, sizeof buf, "%" PRIu64 "s", s);
    else if (s < 7200) std::snprintf(buf, sizeof buf, "%" PRIu64 "m", s / 60);
    else if (s < 172800) std::snprintf(buf, sizeof buf, "%" PRIu64 "h", s / 3600);
    else std::snprintf(buf, sizeof buf, "%" PRIu64 "d", s / 86400);
    return buf;
}

std::string size_text(uint64_t bytes) {
    char buf[32];
    if (bytes < 1024) std::snprintf(buf, sizeof buf, "%" PRIu64 " B", bytes);
    else if (bytes < (1ull << 20)) std::snprintf(buf, sizeof buf, "%.1f KiB", double(bytes) / 1024.0);
    else if (bytes < (1ull << 30)) std::snprintf(buf, sizeof buf, "%.1f MiB", double(bytes) / double(1ull << 20));
    else std::snprintf(buf, sizeof buf, "%.1f GiB", double(bytes) / double(1ull << 30));
    return buf;
}

std::string json_of(const std::vector<SessionInfo>& sessions) {
    std::string o = "[";
    for (size_t i = 0; i < sessions.size(); ++i) {
        const SessionInfo& s = sessions[i];
        if (i != 0) o += ",";
        o += "\n{\"name\":";
        json_append_string(o, s.name);
        o += ",\"state\":";
        json_append_string(o, state_of(s));
        o += ",\"producer_pid\":";
        json_append_int(o, s.producer_pid);
        o += ",\"writer_alive\":";
        o += s.writer_alive ? "true" : "false";
        o += ",\"epoch\":";
        json_append_uint(o, s.epoch);
        o += ",\"capacity\":";
        json_append_uint(o, s.capacity);
        o += ",\"packets\":";
        json_append_uint(o, s.write_head);
        o += ",\"size_bytes\":";
        json_append_uint(o, s.size_bytes);
        o += ",\"created_realtime_ns\":";
        json_append_uint(o, s.created_real_ns);
        o += ",\"error\":";
        if (s.error.empty()) o += "null";
        else json_append_string(o, s.error);
        o += "}";
    }
    o += sessions.empty() ? "]\n" : "\n]\n";
    return o;
}

} // namespace

int list_main(int argc, char** argv) {
    bool json = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "-h" || a == "--help") {
            list_usage(stdout);
            return 0;
        }
        if (a == "--json") {
            json = true;
            continue;
        }
        std::fprintf(stderr, "tensortrace list: unknown argument '%s' (see tensortrace list --help)\n", argv[i]);
        return 2;
    }

    const std::vector<SessionInfo> sessions = list_sessions();
    if (json) {
        const std::string o = json_of(sessions);
        std::fwrite(o.data(), 1, o.size(), stdout);
        return std::fflush(stdout) == 0 ? 0 : 1;
    }
    if (sessions.empty()) {
        std::printf("no TensorTrace sessions (no %s/tt_* ring this user can open)\n", kShmDir);
        return std::fflush(stdout) == 0 ? 0 : 1;
    }
    size_t name_w = 7;
    for (const SessionInfo& s : sessions) name_w = std::max(name_w, s.name.size());
    const uint64_t now = realtime_now_ns();
    std::printf("%-*s  %-8s  %8s  %12s  %8s  %10s  %5s  %s\n", int(name_w), "SESSION", "STATE", "PID", "PACKETS",
                "CAPACITY", "SIZE", "AGE", "NOTE");
    for (const SessionInfo& s : sessions) {
        std::string note = s.error;
        if (note.empty() && s.state == TTRC_STATE_READY && !s.writer_alive) note = "the producer is gone";
        char row[512];
        std::snprintf(row, sizeof row, "  %-8s  %8d  %12" PRIu64 "  %8u  %10s  %5s  ", state_of(s), int(s.producer_pid),
                      s.write_head, s.capacity, size_text(s.size_bytes).c_str(),
                      age_text(s.created_real_ns, now).c_str());
        std::string line = s.name;
        line.append(name_w - s.name.size(), ' ');
        line += row;
        line += note;
        while (!line.empty() && line.back() == ' ') line.pop_back();
        std::printf("%s\n", line.c_str());
    }
    return std::fflush(stdout) == 0 ? 0 : 1;
}

} // namespace tt::cli
