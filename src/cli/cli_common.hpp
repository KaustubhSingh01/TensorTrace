// Helpers and entry points shared by the tensortrace subcommands (src/cli/*.cpp).
#pragma once

#include "tensortrace/anomaly.hpp"

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

namespace tt::cli {

// A ring name the reader can open: "/" followed by 1..250 of [A-Za-z0-9_.-].
inline bool valid_session_name(std::string_view n) {
    if (n.size() < 2 || n.size() > 251 || n[0] != '/') return false;
    for (size_t i = 1; i < n.size(); ++i) {
        const char c = n[i];
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
                        c == '-' || c == '.';
        if (!ok) return false;
    }
    return true;
}

// The --session argument as a ring name ("name" -> "/name"); "" when it is not a valid name.
inline std::string session_arg(std::string_view v) {
    std::string name(v);
    if (!name.empty() && name[0] != '/') name.insert(0, "/");
    return valid_session_name(name) ? name : std::string();
}

// The whole string is one finite number in [lo, hi].
inline bool parse_real(const char* s, double lo, double hi, double* out) {
    if (s == nullptr || *s == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !std::isfinite(v) || v < lo || v > hi) return false;
    *out = v;
    return true;
}

// The whole string is one decimal integer in [lo, hi].
inline bool parse_count(const char* s, uint64_t lo, uint64_t hi, uint64_t* out) {
    if (s == nullptr || *s < '0' || *s > '9') return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (errno != 0 || *end != '\0' || v < lo || v > hi) return false;
    *out = v;
    return true;
}

// Options shared by the live TUI, replay and demo (src/cli/main.cpp): --hz, --export-dir and the
// anomaly detector's options. Returns true when argv[i] was one of them (and advances i past its
// value); exits 2 on a missing or invalid value; false for anything else.
bool view_option(const char* prog, int argc, char** argv, int& i, double& hz, std::string& export_dir,
                 AnomalyConfig& anomaly, size_t& drift_window);

// Subcommands; argv[0] is the subcommand's name. Return the process exit code.
int list_main(int argc, char** argv);
int record_main(int argc, char** argv);
int replay_main(int argc, char** argv);
int diff_main(int argc, char** argv);
int export_main(int argc, char** argv);
int demo_main(int argc, char** argv);

} // namespace tt::cli
