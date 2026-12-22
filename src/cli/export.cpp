// tensortrace export: converts a .ttrc recording to Perfetto / Chrome Trace Event JSON, JSONL
// or CSV.
//
//   tensortrace export FILE [--format perfetto|jsonl|csv] [-o PATH|-] [--force] [--no-detect]
//                           [-q] [anomaly options]
//
// Exit codes: 0 the whole recording was exported, 1 the recording is damaged (the output holds
// every record before the damage), 2 invalid arguments, a recording that cannot be opened or
// an output that cannot be written (a partial output file is removed).
#include "cli_common.hpp"

#include "tensortrace/anomaly.hpp"
#include "tensortrace/exporters.hpp"
#include "tensortrace/perfetto.hpp"
#include "tensortrace/tui.hpp"

#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <string>
#include <string_view>

namespace tt::cli {
namespace {

void export_usage(std::FILE* f) {
    std::fprintf(f,
                 "usage: tensortrace export FILE [options]\n"
                 "\n"
                 "Converts a .ttrc recording (tensortrace record) to another format.\n"
                 "\n"
                 "options:\n"
                 "  --format F         perfetto (default): Chrome / Perfetto Trace Event JSON, open\n"
                 "                     it at https://ui.perfetto.dev (nothing is uploaded);\n"
                 "                     jsonl: a header line with the run manifest, then one JSON\n"
                 "                     object per packet; csv: one RFC 4180 row per packet\n"
                 "  -o, --output PATH  output file, - for stdout (default: FILE with .ttrc replaced\n"
                 "                     by .perfetto.json, .jsonl or .csv); created 0600, never\n"
                 "                     through a symlink\n"
                 "  --force            replace an existing output file\n"
                 "  --no-detect        perfetto: only the producer's anomaly bits (default: the\n"
                 "                     adaptive detector judges the recording again, as\n"
                 "                     tensortrace replay does, with the options below)\n"
                 "  -q, --quiet        no summary line on stderr\n"
                 "  -h, --help         show this help\n"
                 "\n"
                 "%.*s"
                 "\n"
                 "JSONL and CSV hold the recorded packets as the producer wrote them; the\n"
                 "detector options apply to --format perfetto.\n"
                 "\n"
                 "exit codes: 0 the whole recording was exported, 1 the recording is damaged\n"
                 "(the output holds every record before the damage), 2 invalid arguments, a\n"
                 "recording that cannot be opened or an output that cannot be written.\n",
                 int(anomaly_options_help().size()), anomaly_options_help().data());
}

enum class Format { Perfetto, Jsonl, Csv };

const char* format_name(Format f) noexcept {
    switch (f) {
    case Format::Perfetto: return "perfetto";
    case Format::Jsonl: return "jsonl";
    case Format::Csv: return "csv";
    }
    return "perfetto";
}

std::string default_output(const std::string& in, Format f) {
    std::string stem = in;
    constexpr std::string_view ext = ".ttrc";
    if (stem.size() > ext.size() && std::string_view(stem).substr(stem.size() - ext.size()) == ext) {
        stem.resize(stem.size() - ext.size());
    }
    switch (f) {
    case Format::Perfetto: return stem + ".perfetto.json";
    case Format::Jsonl: return stem + ".jsonl";
    case Format::Csv: return stem + ".csv";
    }
    return stem + ".perfetto.json";
}

std::string base_name(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

uint64_t realtime_ns() {
    struct timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}

} // namespace

int export_main(int argc, char** argv) {
    std::string in, out;
    bool have_in = false, have_out = false, force = false, quiet = false, no_detect = false;
    bool detector_options = false;
    Format format = Format::Perfetto;
    AnomalyConfig anomaly;
    size_t drift_window = SessionLimits{}.window_tokens;
    const auto bad = [](const std::string& what) {
        std::fprintf(stderr, "tensortrace export: %s (see tensortrace export --help)\n", what.c_str());
        return 2;
    };
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        const char* value = i + 1 < argc ? argv[i + 1] : nullptr;
        if (a == "-h" || a == "--help") {
            export_usage(stdout);
            return 0;
        }
        if (a == "--format") {
            if (value == nullptr) return bad("--format needs a value");
            const std::string_view v = value;
            if (v == "perfetto") {
                format = Format::Perfetto;
            } else if (v == "jsonl") {
                format = Format::Jsonl;
            } else if (v == "csv") {
                format = Format::Csv;
            } else {
                return bad("--format must be perfetto, jsonl or csv (got '" + std::string(v) + "')");
            }
            ++i;
        } else if (a == "-o" || a == "--output") {
            if (value == nullptr) return bad(std::string(a) + " needs a value");
            if (*value == '\0') return bad(std::string(a) + " must not be empty");
            out = value;
            have_out = true;
            ++i;
        } else if (a == "--force") {
            force = true;
        } else if (a == "--no-detect") {
            no_detect = true;
        } else if (a == "-q" || a == "--quiet") {
            quiet = true;
        } else if (!a.empty() && a[0] == '-' && a != "-") {
            std::string err;
            const int rc = parse_anomaly_option(a, value != nullptr ? value : "", anomaly, drift_window, &err);
            if (rc == 0) return bad("unknown argument '" + std::string(a) + "'");
            if (value == nullptr) return bad(std::string(a) + " needs a value");
            if (rc < 0) return bad(err);
            detector_options = true;
            ++i;
        } else if (have_in) {
            return bad("one FILE only (got '" + in + "' and '" + std::string(a) + "')");
        } else {
            in = argv[i];
            have_in = true;
        }
    }
    if (!have_in || in.empty()) return bad("FILE is required");
    if (format != Format::Perfetto && (no_detect || detector_options)) {
        return bad("--no-detect and the anomaly options apply to --format perfetto");
    }

    TtrcReader reader;
    if (!reader.open(in)) {
        std::fprintf(stderr, "tensortrace export: %s\n", reader.error().c_str());
        return 2;
    }
    const bool to_stdout = have_out && out == "-";
    if (!have_out) out = default_output(in, format);
    int fd = -1;
    if (to_stdout) {
        fd = ::dup(STDOUT_FILENO);
        if (fd < 0) {
            std::fprintf(stderr, "tensortrace export: stdout: %s\n", std::strerror(errno));
            return 2;
        }
    } else {
        struct stat in_st{}, out_st{};
        if (::stat(out.c_str(), &out_st) == 0) {
            if (::stat(in.c_str(), &in_st) == 0 && in_st.st_dev == out_st.st_dev && in_st.st_ino == out_st.st_ino) {
                std::fprintf(stderr, "tensortrace export: %s is the recording itself\n", out.c_str());
                return 2;
            }
            if (!force) {
                std::fprintf(stderr, "tensortrace export: %s exists (use --force to replace it)\n", out.c_str());
                return 2;
            }
        }
        std::string err;
        fd = open_export_file(out, force, &err);
        if (fd < 0) {
            std::fprintf(stderr, "tensortrace export: %s: %s\n", out.c_str(), err.c_str());
            return 2;
        }
    }

    FileWriter w(fd);
    PacketPayload p{};
    TtrcStatus st = TtrcStatus::End;
    uint64_t packets = 0;
    PerfettoStats ps;
    switch (format) {
    case Format::Jsonl:
        w.write_line(jsonl_header_line(reader.manifest(), realtime_ns()));
        while (w.ok() && (st = reader.next(p)) == TtrcStatus::Ok) {
            w.write_line(packet_to_json(p));
            ++packets;
        }
        break;
    case Format::Csv:
        w.write(csv_header_line());
        while (w.ok() && (st = reader.next(p)) == TtrcStatus::Ok) {
            w.write(packet_to_csv(p));
            ++packets;
        }
        break;
    case Format::Perfetto: {
        PerfettoOptions po;
        po.source = base_name(in);
        po.detect = !no_detect;
        po.limits = tui::view_limits(anomaly, drift_window);
        PerfettoWriter pw([&w](std::string_view s) { return w.write(s); }, reader.manifest(), po);
        while (w.ok() && (st = reader.next(p)) == TtrcStatus::Ok) {
            pw.add(p);
            ++packets;
        }
        pw.finish();
        ps = pw.stats();
        break;
    }
    }
    const bool write_failed = !w.ok();
    const std::string write_error = w.error();
    if (!w.close() || write_failed) {
        std::fprintf(stderr, "tensortrace export: %s: %s\n", to_stdout ? "stdout" : out.c_str(),
                     write_error.empty() ? w.error().c_str() : write_error.c_str());
        if (!to_stdout) ::unlink(out.c_str());
        return 2;
    }
    const char* where = to_stdout ? "stdout" : out.c_str();
    if (st != TtrcStatus::End) {
        std::fprintf(stderr, "tensortrace export: %s; %s holds the %llu packets before it\n", reader.error().c_str(),
                     where, static_cast<unsigned long long>(packets));
        return 1;
    }
    if (!quiet) {
        if (format == Format::Perfetto) {
            std::fprintf(stderr,
                         "tensortrace export: %llu packets -> %s (perfetto: %llu steps, %llu layer slices, %llu "
                         "anomalies)\n",
                         static_cast<unsigned long long>(packets), where, static_cast<unsigned long long>(ps.steps),
                         static_cast<unsigned long long>(ps.layer_calls),
                         static_cast<unsigned long long>(ps.anomalies));
        } else {
            std::fprintf(stderr, "tensortrace export: %llu packets -> %s (%s)\n",
                         static_cast<unsigned long long>(packets), where, format_name(format));
        }
    }
    return 0;
}

} // namespace tt::cli
