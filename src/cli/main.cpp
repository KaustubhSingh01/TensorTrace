// tensortrace: attach the live TUI to a traced session.
//
//   tensortrace [--session NAME] [--from-tail] [--hz N] [--export-dir DIR] [anomaly options]
//
// Exit codes: 0 after q, 128 + signal after SIGINT / SIGTERM / SIGHUP, 1 when the terminal
// cannot be used, 2 for invalid arguments.
#include "tensortrace/exporters.hpp"
#include "tensortrace/tui.hpp"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

namespace {

void usage(std::FILE* f) {
    std::fprintf(f,
                 "usage: tensortrace [options]\n"
                 "\n"
                 "Attach the six-panel TUI to a live TensorTrace session (shared-memory ring).\n"
                 "\n"
                 "options:\n"
                 "  --session NAME    ring to attach to, e.g. /tt_1234_0badf00d (default:\n"
                 "                    $TENSORTRACE_SHM_NAME, else the newest live session;\n"
                 "                    the TUI waits until one appears)\n"
                 "  --from-tail       start at the newest packet instead of the oldest one\n"
                 "  --hz N            redraw rate while packets arrive, 1..60 (default 25)\n"
                 "  --export-dir DIR  directory for the e / v exports (default: a private\n"
                 "                    0700 directory: $XDG_RUNTIME_DIR/tensortrace or mkdtemp)\n"
                 "  -h, --help        show this help\n"
                 "  --version         print the version\n"
                 "\n"
                 "%.*s"
                 "\n"
                 "In the TUI press ? for every key. q quits; Ctrl+C, SIGTERM and SIGHUP also\n"
                 "restore the terminal and exit.\n",
                 int(tt::anomaly_options_help().size()), tt::anomaly_options_help().data());
}

bool parse_hz(const char* s, double* out) {
    if (s == nullptr || *s == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !std::isfinite(v) || v < 1.0 || v > 60.0) return false;
    *out = v;
    return true;
}

// A ring name the reader can open: "/" followed by 1..250 safe characters.
bool valid_session_name(std::string_view n) {
    if (n.size() < 2 || n.size() > 251 || n[0] != '/') return false;
    for (size_t i = 1; i < n.size(); ++i) {
        const char c = n[i];
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
                        c == '-' || c == '.';
        if (!ok) return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    tt::tui::TuiOptions o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        auto value = [&](const char* opt) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "tensortrace: %s needs a value\n", opt);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            usage(stdout);
            return 0;
        }
        if (a == "--version") {
            std::printf("tensortrace %.*s\n", int(tt::library_version().size()), tt::library_version().data());
            return 0;
        }
        if (a == "--session") {
            const char* v = value("--session");
            std::string name = v;
            if (!name.empty() && name[0] != '/') name.insert(0, "/");
            if (!valid_session_name(name)) {
                std::fprintf(stderr, "tensortrace: invalid --session '%s' (expected /NAME of [A-Za-z0-9_.-])\n", v);
                return 2;
            }
            o.session = name;
        } else if (a == "--from-tail") {
            o.from_tail = true;
        } else if (a == "--hz") {
            const char* v = value("--hz");
            if (!parse_hz(v, &o.refresh_hz)) {
                std::fprintf(stderr, "tensortrace: --hz must be a number from 1 to 60 (got '%s')\n", v);
                return 2;
            }
        } else if (a == "--export-dir") {
            const char* v = value("--export-dir");
            if (*v == '\0') {
                std::fprintf(stderr, "tensortrace: --export-dir must not be empty\n");
                return 2;
            }
            o.export_dir = v;
        } else {
            // The detector's options (all of them take a value).
            std::string err;
            const char* v = i + 1 < argc ? argv[i + 1] : "";
            const int rc = tt::parse_anomaly_option(a, v, o.anomaly, o.drift_window, &err);
            if (rc == 0) {
                std::fprintf(stderr, "tensortrace: unknown argument '%s' (see --help)\n", argv[i]);
                return 2;
            }
            if (i + 1 >= argc) {
                std::fprintf(stderr, "tensortrace: %s needs a value\n", argv[i]);
                return 2;
            }
            if (rc < 0) {
                std::fprintf(stderr, "tensortrace: %s\n", err.c_str());
                return 2;
            }
            ++i;
        }
    }
    return tt::tui::run_live(o);
}
