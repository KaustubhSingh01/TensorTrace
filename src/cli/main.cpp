// tensortrace: the TUI and its subcommands.
//
//   tensortrace [--session NAME] [--from-tail] [--hz N] [--export-dir DIR] [anomaly options]
//   tensortrace record -o FILE [options]          (src/cli/record.cpp)
//   tensortrace replay FILE [--speed X] [--paused] [--hz N] [--export-dir DIR] [anomaly options]
//   tensortrace diff A.ttrc B.ttrc [--format table|json] [gates]  (src/cli/diff.cpp)
//   tensortrace export FILE [--format perfetto|jsonl|csv] [-o PATH]  (src/cli/export.cpp)
//
// Exit codes: 0 after q, 128 + signal after SIGINT / SIGTERM / SIGHUP, 1 when the terminal
// cannot be used (or, for replay, the file cannot be read), 2 for invalid arguments.
#include "cli_common.hpp"

#include "tensortrace/exporters.hpp"
#include "tensortrace/tui.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

namespace {

void usage(std::FILE* f) {
    std::fprintf(f,
                 "usage: tensortrace [options]              attach the TUI to a live session\n"
                 "       tensortrace record -o FILE [...]   record a live session to a .ttrc file\n"
                 "       tensortrace replay FILE [...]      replay a .ttrc file in the TUI\n"
                 "       tensortrace diff A B [...]         compare two .ttrc files (CI gates)\n"
                 "       tensortrace export FILE [...]      convert a .ttrc file (perfetto, jsonl, csv)\n"
                 "\n"
                 "Attach the six-panel TUI to a live TensorTrace session (shared-memory ring).\n"
                 "tensortrace record --help, replay --help, diff --help and export --help\n"
                 "describe the others.\n"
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

void replay_usage(std::FILE* f) {
    std::fprintf(f,
                 "usage: tensortrace replay FILE [options]\n"
                 "\n"
                 "Plays a .ttrc recording (tensortrace record) into the six-panel TUI at its\n"
                 "recorded pace. The anomaly detector judges it again with the options below.\n"
                 "\n"
                 "options:\n"
                 "  --speed X         playback speed: 1 = as recorded (default), 0 = as fast as\n"
                 "                    possible, else 1/64..64 (e.g. 0.25 or 8)\n"
                 "  --paused          start paused (P plays, Right plays one token)\n"
                 "  --hz N            redraw rate, 1..60 (default 25)\n"
                 "  --export-dir DIR  directory for the e / v exports of the replayed packets\n"
                 "  -h, --help        show this help\n"
                 "\n"
                 "%.*s"
                 "\n"
                 "Keys: P play / pause, Right next token, < / > speed, r restart, ? help, q quit.\n"
                 "A damaged file plays up to its last intact record and shows the error.\n",
                 int(tt::anomaly_options_help().size()), tt::anomaly_options_help().data());
}

// Options shared by the live TUI and replay. Returns true when argv[i] was one of them (and
// advances i past its value); exits 2 on a missing or invalid value; false for anything else.
bool view_option(const char* prog, int argc, char** argv, int& i, double& hz, std::string& export_dir,
                 tt::AnomalyConfig& anomaly, size_t& drift_window) {
    const std::string_view a = argv[i];
    const auto value = [&]() -> const char* {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "%s: %s needs a value\n", prog, argv[i]);
            std::exit(2);
        }
        return argv[++i];
    };
    if (a == "--hz") {
        const char* v = value();
        if (!tt::cli::parse_real(v, 1.0, 60.0, &hz)) {
            std::fprintf(stderr, "%s: --hz must be a number from 1 to 60 (got '%s')\n", prog, v);
            std::exit(2);
        }
        return true;
    }
    if (a == "--export-dir") {
        const char* v = value();
        if (*v == '\0') {
            std::fprintf(stderr, "%s: --export-dir must not be empty\n", prog);
            std::exit(2);
        }
        export_dir = v;
        return true;
    }
    // The detector's options (all of them take a value).
    std::string err;
    const char* v = i + 1 < argc ? argv[i + 1] : "";
    const int rc = tt::parse_anomaly_option(a, v, anomaly, drift_window, &err);
    if (rc == 0) return false;
    if (i + 1 >= argc) {
        std::fprintf(stderr, "%s: %s needs a value\n", prog, argv[i]);
        std::exit(2);
    }
    if (rc < 0) {
        std::fprintf(stderr, "%s: %s\n", prog, err.c_str());
        std::exit(2);
    }
    ++i;
    return true;
}

int attach_main(int argc, char** argv) {
    tt::tui::TuiOptions o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "-h" || a == "--help") {
            usage(stdout);
            return 0;
        }
        if (a == "--version") {
            std::printf("tensortrace %.*s\n", int(tt::library_version().size()), tt::library_version().data());
            return 0;
        }
        if (a == "--session") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "tensortrace: --session needs a value\n");
                return 2;
            }
            const char* v = argv[++i];
            o.session = tt::cli::session_arg(v);
            if (o.session.empty()) {
                std::fprintf(stderr, "tensortrace: invalid --session '%s' (expected /NAME of [A-Za-z0-9_.-])\n", v);
                return 2;
            }
        } else if (a == "--from-tail") {
            o.from_tail = true;
        } else if (!view_option("tensortrace", argc, argv, i, o.refresh_hz, o.export_dir, o.anomaly, o.drift_window)) {
            std::fprintf(stderr, "tensortrace: unknown argument '%s' (see --help)\n", argv[i]);
            return 2;
        }
    }
    return tt::tui::run_live(o);
}

} // namespace

namespace tt::cli {

int replay_main(int argc, char** argv) {
    tui::ReplayOptions o;
    bool have_path = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "-h" || a == "--help") {
            replay_usage(stdout);
            return 0;
        }
        if (a == "--speed") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "tensortrace replay: --speed needs a value\n");
                return 2;
            }
            const char* v = argv[++i];
            double s = 0;
            if (!parse_real(v, 0.0, 64.0, &s) || (s > 0 && s < 1.0 / 64)) {
                std::fprintf(stderr, "tensortrace replay: --speed must be 0 (as fast as possible) or 1/64..64 (got '%s')\n", v);
                return 2;
            }
            o.speed = s;
        } else if (a == "--paused") {
            o.paused = true;
        } else if (view_option("tensortrace replay", argc, argv, i, o.refresh_hz, o.export_dir, o.anomaly, o.drift_window)) {
            continue;
        } else if (!a.empty() && a[0] == '-' && a != "-") {
            std::fprintf(stderr, "tensortrace replay: unknown argument '%s' (see tensortrace replay --help)\n", argv[i]);
            return 2;
        } else if (have_path) {
            std::fprintf(stderr, "tensortrace replay: one FILE only (got '%s' and '%s')\n", o.path.c_str(), argv[i]);
            return 2;
        } else {
            o.path = argv[i];
            have_path = true;
        }
    }
    if (!have_path || o.path.empty()) {
        std::fprintf(stderr, "tensortrace replay: FILE is required (see tensortrace replay --help)\n");
        return 2;
    }
    return tui::run_replay(o);
}

} // namespace tt::cli

int main(int argc, char** argv) {
    if (argc >= 2) {
        const std::string_view cmd = argv[1];
        if (cmd == "record") return tt::cli::record_main(argc - 1, argv + 1);
        if (cmd == "replay") return tt::cli::replay_main(argc - 1, argv + 1);
        if (cmd == "diff") return tt::cli::diff_main(argc - 1, argv + 1);
        if (cmd == "export") return tt::cli::export_main(argc - 1, argv + 1);
    }
    return attach_main(argc, argv);
}
