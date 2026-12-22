// tensortrace diff: compares two .ttrc recordings and gates regressions for CI.
//
//   tensortrace diff A.ttrc B.ttrc [--format table|json] [--fail-on-nan] [--max-l2 X]
//                                  [--min-cosine X]
//
// Exit codes: 0 every gate passed (or none was given), 1 a gate failed, 2 invalid arguments
// or a file that cannot be read completely.
#include "cli_common.hpp"

#include "tensortrace/diff.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace tt::cli {
namespace {

void diff_usage(std::FILE* f) {
    std::fprintf(f,
                 "usage: tensortrace diff A.ttrc B.ttrc [options]\n"
                 "\n"
                 "Compares two recordings of the same prompt and seed: a reference (A) and a\n"
                 "candidate (B), e.g. a quantized or lower-precision run. Packets are aligned by\n"
                 "phase, token index and layer name. Per layer it reports the latency and\n"
                 "statistics deltas (B - A) and, where both runs carry activation sketches, the\n"
                 "exact SNR (dB), cosine similarity, relative L2 error, max abs difference and\n"
                 "outlier amplification over the sampled values.\n"
                 "\n"
                 "options:\n"
                 "  --format table|json  output format (default table)\n"
                 "  --fail-on-nan        fail when B has a NaN or Inf value\n"
                 "  --max-l2 X           fail when a layer's relative L2 error exceeds X (X >= 0)\n"
                 "  --min-cosine X       fail when a layer's cosine similarity is below X (-1..1)\n"
                 "  -h, --help           show this help\n"
                 "\n"
                 "--max-l2 and --min-cosine also fail when no activation sketch was compared.\n"
                 "\n"
                 "exit codes: 0 every gate passed (or none was given), 1 a gate failed,\n"
                 "2 invalid arguments or a file that cannot be read completely.\n");
}

} // namespace

int diff_main(int argc, char** argv) {
    std::vector<std::string> files;
    bool json = false;
    DiffOptions o;
    const auto bad = [](const char* what) {
        std::fprintf(stderr, "tensortrace diff: %s (see tensortrace diff --help)\n", what);
        return 2;
    };
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        const char* value = i + 1 < argc ? argv[i + 1] : nullptr;
        if (a == "-h" || a == "--help") {
            diff_usage(stdout);
            return 0;
        }
        if (a == "--format") {
            if (value == nullptr) return bad("--format needs table or json");
            const std::string_view v = value;
            if (v != "table" && v != "json") return bad("--format must be table or json");
            json = v == "json";
            ++i;
        } else if (a == "--fail-on-nan") {
            o.fail_on_nan = true;
        } else if (a == "--max-l2") {
            double x = 0.0;
            if (!parse_real(value, 0.0, 1e300, &x)) return bad("--max-l2 needs a number >= 0");
            o.max_l2 = x;
            ++i;
        } else if (a == "--min-cosine") {
            double x = 0.0;
            if (!parse_real(value, -1.0, 1.0, &x)) return bad("--min-cosine needs a number in [-1, 1]");
            o.min_cosine = x;
            ++i;
        } else if (a.size() > 1 && a[0] == '-') {
            std::fprintf(stderr, "tensortrace diff: unknown option %s (see tensortrace diff --help)\n", argv[i]);
            return 2;
        } else {
            files.emplace_back(a);
        }
    }
    if (files.size() != 2) return bad("two .ttrc files are needed: A (reference) and B (candidate)");

    DiffResult r;
    std::string error;
    if (!diff_files(files[0], files[1], o, r, error)) {
        std::fprintf(stderr, "tensortrace diff: %s\n", error.c_str());
        return 2;
    }
    const std::string out = json ? diff_to_json(r) + "\n" : diff_to_table(r);
    std::fwrite(out.data(), 1, out.size(), stdout);
    if (std::fflush(stdout) != 0 || std::ferror(stdout)) {
        std::fprintf(stderr, "tensortrace diff: cannot write the report: %s\n", std::strerror(errno));
        return 2;
    }
    return r.ok ? 0 : 1;
}

} // namespace tt::cli
