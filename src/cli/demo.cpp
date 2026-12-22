// tensortrace demo: the seeded demo producer and the live TUI in one command (P4.1).
//
// Interactive (the default): runs tensortrace_demo (installed next to this binary) on a private
// ring (/tt_demo_<pid>, or --name), waits until that producer has created it, attaches the
// six-panel TUI, and when the TUI exits (q, Ctrl+C, SIGTERM, SIGHUP) stops the producer
// (SIGTERM, SIGKILL after 5 s) and removes its ring if the producer could not. The producer
// runs in its own process group with stdin / stdout on /dev/null and stderr in an anonymous
// memory file that is printed once the terminal is restored; if this process dies, the kernel
// sends the producer SIGTERM (PR_SET_PDEATHSIG).
// --headless: only the producer, in the foreground (exec), e.g. for tensortrace record.
#include "cli_common.hpp"

#include "tensortrace/anomaly.hpp"
#include "tensortrace/c_api.h"
#include "tensortrace/reader.hpp"
#include "tensortrace/tui.hpp"

#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

namespace tt::cli {
namespace {

// The producer's options (tensortrace_demo --help) other than --name.
constexpr std::string_view kProducerValueOptions[] = {"--seed",       "--layers",        "--heads",
                                                      "--prompt-len", "--decode-tokens", "--requests",
                                                      "--tokens-per-s", "--speed",       "--samples",
                                                      "--sketch-values", "--capacity"};
constexpr std::string_view kProducerFlags[] = {"--no-anomalies", "--quiet"};

constexpr uint64_t kStartTimeoutNs = 20'000'000'000ull; // sanitizer builds start slowly
constexpr uint64_t kStopTimeoutNs = 5'000'000'000ull;

void demo_usage(std::FILE* f) {
    std::fprintf(f,
                 "usage: tensortrace demo [options] [producer options]\n"
                 "\n"
                 "Runs the seeded demo producer (tensortrace_demo: a 16-layer transformer\n"
                 "simulation with scripted NaN / outlier / sink / latency / Inf anomalies; no GPU\n"
                 "and no model needed) on a private shared-memory ring and attaches the six-panel\n"
                 "TUI to it. q quits; the producer is stopped and its ring removed on every exit.\n"
                 "\n"
                 "options:\n"
                 "  --headless        run only the producer, in the foreground (no TUI), e.g. for\n"
                 "                    tensortrace record --session NAME in another terminal\n"
                 "  --name NAME       ring name (default /tt_demo_<pid>; with --headless the\n"
                 "                    producer picks /tt_<pid>_<epoch> and prints it)\n"
                 "  --hz N            redraw rate, 1..60 (default 25)\n"
                 "  --export-dir DIR  directory for the e / v exports\n"
                 "  -h, --help        show this help\n"
                 "\n"
                 "producer options (passed to tensortrace_demo; see tensortrace_demo --help):\n"
                 "  --seed N (default 42)  --layers N  --heads N  --prompt-len N\n"
                 "  --decode-tokens N  --requests N (0 = until stopped)  --tokens-per-s X\n"
                 "  --speed X  --samples N  --sketch-values N  --capacity N  --no-anomalies\n"
                 "\n"
                 "%.*s"
                 "\n"
                 "exit codes: 0 after q, 128 + N after signal N, 1 no terminal or the producer\n"
                 "failed, 2 invalid arguments (also those the producer rejects).\n",
                 int(anomaly_options_help().size()), anomaly_options_help().data());
}

bool one_of(std::string_view a, const std::string_view* list, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (a == list[i]) return true;
    }
    return false;
}

// tensortrace_demo next to this executable.
std::string producer_path(std::string* err) {
    char buf[PATH_MAX];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n <= 0) {
        *err = std::string("cannot locate this executable (/proc/self/exe): ") + std::strerror(errno);
        return {};
    }
    buf[n] = '\0';
    std::string p(buf);
    p.erase(p.rfind('/') + 1);
    p += "tensortrace_demo";
    if (access(p.c_str(), X_OK) != 0) {
        *err = p + ": " + std::strerror(errno) + " (tensortrace_demo is built and installed next to tensortrace)";
        return {};
    }
    return p;
}

std::vector<char*> c_argv(std::vector<std::string>& args) {
    std::vector<char*> v;
    for (std::string& a : args) v.push_back(a.data());
    v.push_back(nullptr);
    return v;
}

void sleep_ms(long ms) {
    timespec t{ms / 1000, (ms % 1000) * 1'000'000L};
    while (nanosleep(&t, &t) != 0 && errno == EINTR) {
    }
}

// Waits up to timeout_ns for the child to exit.
bool wait_child(pid_t pid, int* status, uint64_t timeout_ns) {
    const uint64_t deadline = monotonic_ns() + timeout_ns;
    for (;;) {
        const pid_t r = waitpid(pid, status, WNOHANG);
        if (r == pid) return true;
        if (r < 0 && errno != EINTR) return true; // not our child any more
        if (monotonic_ns() >= deadline) return false;
        sleep_ms(10);
    }
}

std::string read_all(int fd) {
    std::string out;
    if (lseek(fd, 0, SEEK_SET) != 0) return out;
    char buf[4096];
    for (;;) {
        const ssize_t n = read(fd, buf, sizeof buf);
        if (n > 0) out.append(buf, size_t(n));
        else if (n < 0 && errno == EINTR) continue;
        else break;
    }
    return out;
}

int exit_status(int status) { return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status); }

} // namespace

int demo_main(int argc, char** argv) {
    bool headless = false;
    bool view_options = false;
    std::string name;
    tui::TuiOptions o;
    std::vector<std::string> producer;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "-h" || a == "--help") {
            demo_usage(stdout);
            return 0;
        }
        if (a == "--headless") {
            headless = true;
        } else if (a == "--name") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "tensortrace demo: --name needs a value\n");
                return 2;
            }
            const char* v = argv[++i];
            name = session_arg(v);
            if (name.empty()) {
                std::fprintf(stderr, "tensortrace demo: invalid --name '%s' (expected /NAME of [A-Za-z0-9_.-])\n", v);
                return 2;
            }
        } else if (one_of(a, kProducerValueOptions, std::size(kProducerValueOptions))) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "tensortrace demo: %s needs a value\n", argv[i]);
                return 2;
            }
            producer.emplace_back(argv[i]);
            producer.emplace_back(argv[++i]);
        } else if (one_of(a, kProducerFlags, std::size(kProducerFlags))) {
            producer.emplace_back(argv[i]);
        } else if (view_option("tensortrace demo", argc, argv, i, o.refresh_hz, o.export_dir, o.anomaly,
                               o.drift_window)) {
            view_options = true;
        } else {
            std::fprintf(stderr, "tensortrace demo: unknown argument '%s' (see tensortrace demo --help)\n", argv[i]);
            return 2;
        }
    }

    std::string err;
    const std::string path = producer_path(&err);
    if (path.empty()) {
        std::fprintf(stderr, "tensortrace demo: %s\n", err.c_str());
        return 1;
    }

    if (headless) {
        if (view_options) {
            std::fprintf(stderr, "tensortrace demo: --hz, --export-dir and the anomaly options need the TUI "
                                 "(not --headless)\n");
            return 2;
        }
        std::vector<std::string> args = {path};
        if (!name.empty()) {
            args.emplace_back("--name");
            args.push_back(name);
        }
        args.insert(args.end(), producer.begin(), producer.end());
        std::vector<char*> av = c_argv(args);
        std::fflush(nullptr);
        execv(path.c_str(), av.data());
        std::fprintf(stderr, "tensortrace demo: cannot run %s: %s\n", path.c_str(), std::strerror(errno));
        return 1;
    }

    if (!isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO)) {
        std::fprintf(stderr, "tensortrace demo: the TUI needs a terminal (stdin and stdout must be a TTY); "
                             "--headless runs only the producer\n");
        return 1;
    }
    if (name.empty()) name = "/tt_demo_" + std::to_string(getpid());
    SessionInfo before;
    if (session_info(name, &before) && before.state == TTRC_STATE_READY && before.writer_alive) {
        std::fprintf(stderr, "tensortrace demo: %s is in use by a live producer (pid %d)\n", name.c_str(),
                     int(before.producer_pid));
        return 1;
    }

    std::vector<std::string> args = {path, "--name", name, "--quiet"};
    args.insert(args.end(), producer.begin(), producer.end());
    std::vector<char*> av = c_argv(args);
    const int log_fd = memfd_create("tensortrace-demo-stderr", MFD_CLOEXEC);
    const int null_fd = open("/dev/null", O_RDWR | O_CLOEXEC);
    if (log_fd < 0 || null_fd < 0) {
        std::fprintf(stderr, "tensortrace demo: %s\n", std::strerror(errno));
        if (log_fd >= 0) close(log_fd);
        if (null_fd >= 0) close(null_fd);
        return 1;
    }
    const pid_t parent = getpid();
    std::fflush(nullptr);
    const pid_t child = fork();
    if (child < 0) {
        std::fprintf(stderr, "tensortrace demo: fork: %s\n", std::strerror(errno));
        close(log_fd);
        close(null_fd);
        return 1;
    }
    if (child == 0) { // only async-signal-safe calls until exec
        setpgid(0, 0); // the terminal's signals reach the TUI, which stops the producer
        prctl(PR_SET_PDEATHSIG, SIGTERM);
        if (getppid() != parent) _exit(1); // the parent died before prctl
        dup2(null_fd, STDIN_FILENO);
        dup2(null_fd, STDOUT_FILENO);
        dup2(log_fd, STDERR_FILENO);
        execv(path.c_str(), av.data());
        _exit(127);
    }
    close(null_fd);

    // Wait until the producer has created its ring (or failed).
    int status = 0;
    bool exited = false;
    bool ready = false;
    const uint64_t deadline = monotonic_ns() + kStartTimeoutNs;
    while (!exited && !ready && monotonic_ns() < deadline) {
        exited = waitpid(child, &status, WNOHANG) == child;
        SessionInfo s;
        ready = !exited && session_info(name, &s) && s.producer_pid == child && s.state == TTRC_STATE_READY;
        if (!exited && !ready) sleep_ms(20);
    }
    if (!ready) {
        if (!exited) {
            kill(child, SIGKILL);
            waitpid(child, &status, 0);
        }
        const std::string log = read_all(log_fd);
        close(log_fd);
        std::fputs(log.c_str(), stderr);
        if (exited) {
            const int rc = exit_status(status);
            std::fprintf(stderr, "tensortrace demo: the producer exited with status %d before it created %s\n", rc,
                         name.c_str());
            return rc == 2 ? 2 : 1;
        }
        std::fprintf(stderr, "tensortrace demo: the producer did not create %s within %llu s\n", name.c_str(),
                     (unsigned long long)(kStartTimeoutNs / 1'000'000'000ull));
        return 1;
    }

    o.session = name;
    const int tui_rc = tui::run_live(o);

    // Stop the producer, then remove its ring if it could not.
    bool forced = false;
    if (waitpid(child, &status, WNOHANG) != child) {
        kill(child, SIGTERM);
        if (!wait_child(child, &status, kStopTimeoutNs)) {
            forced = true;
            kill(child, SIGKILL);
            waitpid(child, &status, 0);
        }
    }
    SessionInfo after;
    if (session_info(name, &after) && after.producer_pid == child && !after.writer_alive) shm_unlink(name.c_str());

    const std::string log = read_all(log_fd);
    close(log_fd);
    std::fputs(log.c_str(), stderr);
    const int producer_rc = exit_status(status);
    if (forced) {
        std::fprintf(stderr, "tensortrace demo: the producer did not stop within 5 s and was killed\n");
    } else if (producer_rc != 0) {
        std::fprintf(stderr, "tensortrace demo: the producer exited with status %d\n", producer_rc);
    }
    if (tui_rc != 0) return tui_rc;
    return forced || producer_rc != 0 ? 1 : 0;
}

} // namespace tt::cli
