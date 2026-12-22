// tensortrace: the TUI and its subcommands (P4.1).
//
//   tensortrace [attach] [--session NAME] [--from-tail] [--hz N] [--export-dir DIR] [anomaly options]
//   tensortrace list [--json]                                        (src/cli/list.cpp)
//   tensortrace record -o FILE [options]                             (src/cli/record.cpp)
//   tensortrace replay FILE [--speed X] [--paused] [--hz N] [--export-dir DIR] [anomaly options]
//   tensortrace diff A.ttrc B.ttrc [--format table|json] [gates]     (src/cli/diff.cpp)
//   tensortrace export FILE [--format perfetto|jsonl|csv] [-o PATH]  (src/cli/export.cpp)
//   tensortrace demo [--headless] [options] [producer options]       (src/cli/demo.cpp)
//   tensortrace help [COMMAND], tensortrace --help, tensortrace --version
//
// Exit codes: 0 success (q in the TUI), 128 + N after signal N (SIGINT / SIGTERM / SIGHUP) in the
// TUI, 1 a runtime failure (no terminal, a file that cannot be read or written, a damaged
// recording, a failed diff gate, a demo producer that failed), 2 invalid arguments.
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
                 "usage: tensortrace [attach] [options]     attach the TUI to a live session\n"
                 "       tensortrace list [--json]          list the sessions in shared memory\n"
                 "       tensortrace record -o FILE [...]   record a live session to a .ttrc file\n"
                 "       tensortrace replay FILE [...]      replay a .ttrc file in the TUI\n"
                 "       tensortrace diff A B [...]         compare two .ttrc files (CI gates)\n"
                 "       tensortrace export FILE [...]      convert a .ttrc file (perfetto, jsonl, csv)\n"
                 "       tensortrace demo [...]             run the seeded demo producer with the TUI\n"
                 "       tensortrace help [COMMAND]         this help, or a command's help\n"
                 "\n"
                 "Without a command (or with attach) the six-panel TUI attaches to a live\n"
                 "TensorTrace session (shared-memory ring). tensortrace COMMAND --help describes\n"
                 "the other commands.\n"
                 "\n"
                 "attach options:\n"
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
                 "restore the terminal and exit.\n"
                 "\n"
                 "exit codes: 0 success (q), 1 runtime failure (no terminal, an unreadable or\n"
                 "damaged file, a failed gate), 2 invalid arguments, 128 + N after signal N.\n",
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
        } else if (!tt::cli::view_option("tensortrace", argc, argv, i, o.refresh_hz, o.export_dir, o.anomaly,
                                          o.drift_window)) {
            std::fprintf(stderr, "tensortrace: unknown argument '%s' (see --help)\n", argv[i]);
            return 2;
        }
    }
    return tt::tui::run_live(o);
}

} // namespace

namespace tt::cli {

// Options shared by the live TUI, replay and demo. Returns true when argv[i] was one of them (and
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
        if (!parse_real(v, 1.0, 60.0, &hz)) {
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
    const int rc = parse_anomaly_option(a, v, anomaly, drift_window, &err);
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

namespace {

using CommandMain = int (*)(int, char**);

struct Command {
    std::string_view name;
    CommandMain run;
};

constexpr Command kCommands[] = {
    {"attach", attach_main},           {"list", tt::cli::list_main},     {"record", tt::cli::record_main},
    {"replay", tt::cli::replay_main},  {"diff", tt::cli::diff_main},     {"export", tt::cli::export_main},
    {"demo", tt::cli::demo_main},
};

CommandMain find_command(std::string_view name) {
    for (const Command& c : kCommands) {
        if (c.name == name) return c.run;
    }
    return nullptr;
}

int unknown_command(const char* name) {
    std::fprintf(stderr,
                 "tensortrace: unknown command '%s' (commands: attach, list, record, replay, diff, export, demo, "
                 "help; see tensortrace --help)\n",
                 name);
    return 2;
}

// tensortrace help [COMMAND]: the top-level help, or COMMAND --help.
int help_main(int argc, char** argv) {
    if (argc == 1) {
        usage(stdout);
        return 0;
    }
    if (argc > 2) {
        std::fprintf(stderr, "tensortrace help: one COMMAND at most (see tensortrace --help)\n");
        return 2;
    }
    const CommandMain run = find_command(argv[1]);
    if (run == nullptr) return unknown_command(argv[1]);
    char help_flag[] = "--help";
    char* args[] = {argv[1], help_flag, nullptr};
    return run(2, args);
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && argv[1][0] != '-') {
        const std::string_view cmd = argv[1];
        if (cmd == "help") return help_main(argc - 1, argv + 1);
        const CommandMain run = find_command(cmd);
        if (run == nullptr) return unknown_command(argv[1]);
        return run(argc - 1, argv + 1);
    }
    return attach_main(argc, argv); // no command: attach
}
