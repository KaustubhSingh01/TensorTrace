// .ttrc record / replay files (P3.2, S3-7): CRC-32 vectors, writer -> reader round trips that are
// byte-identical, every header rejection, CRC / length / truncation errors at the right record,
// truncation at every byte, seeded mutation fuzzing (run under ASan + UBSan and TSan by ctest),
// sanitizing on read, unknown packet types, writer I/O errors and manifest_from_json().
//
// Mutated files live in memfds opened through /proc/self/fd (no disk I/O, nothing left behind);
// the files that need a real path live in a per-process directory on /dev/shm that is removed.
#include "tensortrace/exporters.hpp"
#include "tensortrace/reader.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_pass = 0, g_fail = 0;

void check(bool cond, const std::string& msg) {
    std::printf("  %s  %s\n", cond ? "PASS" : "FAIL", msg.c_str());
    ++(cond ? g_pass : g_fail);
}
#define CHECK(cond, msg) check((cond), (msg))

using tt::PacketPayload;
using tt::TtrcStatus;

constexpr size_t kRec = tt::kTtrcRecordBytes;
constexpr size_t kHdr = tt::kTtrcHeaderBytes;

bool has(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

uint32_t le32(const std::string& b, size_t at) {
    return uint32_t(uint8_t(b[at])) | uint32_t(uint8_t(b[at + 1])) << 8 | uint32_t(uint8_t(b[at + 2])) << 16 |
           uint32_t(uint8_t(b[at + 3])) << 24;
}

void put32(std::string& b, size_t at, uint32_t v) {
    for (size_t i = 0; i < 4; ++i) b[at + i] = char(uint8_t(v >> (8 * i)));
}

// Bit-at-a-time CRC-32/IEEE: the reference for the slicing-by-8 implementation.
uint32_t crc_reference(const unsigned char* p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int k = 0; k < 8; ++k) c = (c & 1u) != 0 ? (c >> 1) ^ 0xEDB88320u : c >> 1;
    }
    return ~c;
}

// An anonymous in-memory file the reader opens through /proc/self/fd/N.
class MemFile {
public:
    MemFile() : fd_(memfd_create("ttrc-test", MFD_CLOEXEC)) {}
    ~MemFile() {
        if (fd_ >= 0) close(fd_);
    }
    MemFile(const MemFile&) = delete;
    MemFile& operator=(const MemFile&) = delete;
    bool ok() const { return fd_ >= 0; }
    int fd() const { return fd_; }
    std::string path() const { return "/proc/self/fd/" + std::to_string(fd_); }
    bool set(const std::string& bytes) const {
        if (ftruncate(fd_, 0) != 0) return false;
        size_t off = 0;
        while (off < bytes.size()) {
            const ssize_t w = pwrite(fd_, bytes.data() + off, bytes.size() - off, off_t(off));
            if (w <= 0) return false;
            off += size_t(w);
        }
        return true;
    }
    std::string get() const {
        std::string out;
        char buf[65536];
        for (off_t off = 0;;) {
            const ssize_t r = pread(fd_, buf, sizeof buf, off);
            if (r <= 0) break;
            out.append(buf, size_t(r));
            off += r;
        }
        return out;
    }

private:
    int fd_;
};

PacketPayload make_packet(uint64_t id, uint8_t type, uint64_t token, std::mt19937& rng) {
    std::uniform_real_distribution<float> u(-4.0f, 4.0f);
    PacketPayload p{};
    p.packet_id = id;
    p.producer_epoch = 0x5EED0BADF00DCAFEull;
    p.t_mono_ns = 1'000'000'000ull + id * 250'000;
    p.t_real_ns = 1'766'361'600'000'000'000ull + id * 250'000;
    p.token_index = token;
    p.packet_type = type;
    p.phase = uint8_t(token == 0 ? TTRC_PHASE_PREFILL : TTRC_PHASE_DECODE);
    p.layer_index = int32_t(id % 24);
    std::snprintf(p.layer_name, sizeof p.layer_name, "model.layers.%u.mlp", unsigned(id % 24));
    std::snprintf(p.extra_tag, sizeof p.extra_tag, "bf16");
    p.inclusive_ns = 100'000 + id;
    p.exclusive_ns = 50'000 + id;
    p.mean = u(rng);
    p.stddev = std::fabs(u(rng));
    p.rms = std::fabs(u(rng));
    p.min_val = -std::fabs(u(rng));
    p.max_val = std::fabs(u(rng));
    p.abs_max = 4.0f;
    p.kurtosis = std::nanf(""); // NaN bits must survive the round trip
    p.stats_valid = TTRC_STATS_BASIC;
    switch (type) {
    case TTRC_PKT_SESSION_META: {
        const char* js = "{\"model_id\":\"tiny\",\"backend\":\"demo\"}";
        std::memcpy(p.data, js, std::strlen(js));
        p.data_count = uint16_t(std::strlen(js));
        p.stats_valid = 0;
        break;
    }
    case TTRC_PKT_ATTN_HEAD:
        p.attn_rows = 4;
        p.attn_cols = 8;
        p.data_count = 32;
        for (size_t i = 0; i < 32; ++i) p.data[i] = std::fabs(u(rng));
        p.attn_total_heads = 4;
        p.attn_head_idx = uint16_t(id % 4);
        p.attn_entropy = 1.5f;
        p.stats_valid |= TTRC_STATS_ATTN_TILE | TTRC_STATS_ATTN_METRICS;
        break;
    case TTRC_PKT_ACTIVATION_SKETCH:
        p.data_count = uint16_t(tt::kDataElems);
        for (size_t i = 0; i < tt::kDataElems; ++i) p.data[i] = u(rng);
        p.aux_u64 = 7;
        p.numel = 7 * tt::kDataElems;
        break;
    case TTRC_PKT_TOKEN_BOUNDARY:
        p.inclusive_ns = 12'000'000;
        p.sample_count = 1;
        break;
    default:
        p.sample_count = 4096;
        p.numel = 4096;
        p.shape_ndim = 2;
        p.shape[0] = 1;
        p.shape[1] = 4096;
        break;
    }
    return p;
}

// A session: SessionMeta, then per token 3 LayerStats, 2 AttnHead, 1 sketch and a boundary.
std::vector<PacketPayload> sample_run(int tokens, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<PacketPayload> v;
    uint64_t id = 0;
    v.push_back(make_packet(++id, TTRC_PKT_SESSION_META, 0, rng));
    for (int t = 0; t < tokens; ++t) {
        for (int i = 0; i < 3; ++i) v.push_back(make_packet(++id, TTRC_PKT_LAYER_STATS, uint64_t(t), rng));
        for (int i = 0; i < 2; ++i) v.push_back(make_packet(++id, TTRC_PKT_ATTN_HEAD, uint64_t(t), rng));
        v.push_back(make_packet(++id, TTRC_PKT_ACTIVATION_SKETCH, uint64_t(t), rng));
        v.push_back(make_packet(++id, TTRC_PKT_TOKEN_BOUNDARY, uint64_t(t), rng));
    }
    return v;
}

tt::RunManifest full_manifest() {
    tt::RunManifest m;
    m.model_id = "Qwen/Qwen2.5-0.5B-Instruct \"q\" \\ \xc3\xa9 \x01";
    m.backend = "pytorch";
    m.dtype = "bf16";
    m.quant = "q4_k_m";
    m.device = "cuda:0";
    m.timing_source = "cuda_event";
    m.git_sha = "0123abc";
    m.hostname = "host-1";
    m.prompt_hash = "sha256:00ff";
    m.notes = "line1\nline2\ttab";
    m.session = "/tt_123_abc";
    m.n_layers = 24;
    m.seed = 18446744073709551615ull;
    m.has_seed = true;
    m.started_realtime_ns = 1766361600123456789ull;
    m.producer_manifest = "{\"model_id\":\"x\",\"layers\":[1,2,3],\"nested\":{\"a\":null}}";
    return m;
}

bool manifest_equal(const tt::RunManifest& a, const tt::RunManifest& b) {
    return a.model_id == b.model_id && a.backend == b.backend && a.dtype == b.dtype && a.quant == b.quant &&
           a.device == b.device && a.timing_source == b.timing_source && a.git_sha == b.git_sha &&
           a.hostname == b.hostname && a.prompt_hash == b.prompt_hash && a.notes == b.notes &&
           a.session == b.session && a.n_layers == b.n_layers && a.seed == b.seed && a.has_seed == b.has_seed &&
           a.started_realtime_ns == b.started_realtime_ns && a.producer_manifest == b.producer_manifest;
}

// The file TtrcWriter produces for these packets ("" if writing failed).
std::string encode(const tt::RunManifest& m, const std::vector<PacketPayload>& packets) {
    MemFile f;
    if (!f.ok()) return {};
    tt::TtrcWriter w;
    bool ok = w.open(dup(f.fd()), m);
    for (const PacketPayload& p : packets) ok = w.write(p) && ok;
    ok = w.close() && ok;
    return ok ? f.get() : std::string();
}

struct Decoded {
    bool opened = false;
    std::string open_error;
    std::vector<PacketPayload> packets;
    TtrcStatus end = TtrcStatus::IoError;
    std::string error;
    bool sticky = false;  // later next() calls repeat the final status
    bool bounded = true;  // next() stopped on its own
    uint64_t skipped = 0, sanitized = 0, expected = 0, records = 0;
    tt::RunManifest manifest;
    std::string manifest_json;
};

Decoded decode(const std::string& path) {
    Decoded d;
    tt::TtrcReader r;
    d.opened = r.open(path);
    if (!d.opened) {
        d.open_error = r.error();
        return d;
    }
    d.expected = r.expected_records();
    d.manifest = r.manifest();
    d.manifest_json = r.manifest_json();
    PacketPayload p{};
    for (size_t i = 0;; ++i) {
        if (i > 100'000) {
            d.bounded = false;
            break;
        }
        const TtrcStatus s = r.next(p);
        if (s != TtrcStatus::Ok) {
            d.end = s;
            break;
        }
        d.packets.push_back(p);
    }
    d.error = r.error();
    PacketPayload q{};
    d.sticky = r.next(q) == d.end && r.next(q) == d.end;
    d.skipped = r.skipped();
    d.sanitized = r.sanitized();
    d.records = r.records();
    return d;
}

Decoded decode_bytes(const MemFile& f, const std::string& bytes) {
    if (!f.set(bytes)) return Decoded{};
    return decode(f.path());
}

bool same(const PacketPayload& a, const PacketPayload& b) { return std::memcmp(&a, &b, sizeof a) == 0; }

bool is_prefix(const std::vector<PacketPayload>& got, const std::vector<PacketPayload>& all) {
    if (got.size() > all.size()) return false;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!same(got[i], all[i])) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------
void test_crc() {
    std::printf("\n[CRC-32/IEEE]\n");
    const auto crc_of = [](const char* s) { return tt::crc32_ieee(s, std::strlen(s)); };
    CHECK(crc_of("123456789") == 0xCBF43926u, "check value: crc32(\"123456789\") == 0xCBF43926");
    CHECK(crc_of("") == 0u && crc_of("a") == 0xE8B7BE43u && crc_of("abc") == 0x352441C2u,
          "known vectors: \"\" 0, \"a\" 0xE8B7BE43, \"abc\" 0x352441C2");
    CHECK(crc_of("The quick brown fox jumps over the lazy dog") == 0x414FA339u, "known vector: quick brown fox 0x414FA339");

    std::mt19937 rng(7);
    std::vector<unsigned char> buf(1100);
    for (auto& b : buf) b = static_cast<unsigned char>(rng());
    bool all = true;
    for (size_t off = 0; off < 8; ++off) { // unaligned starts
        for (size_t n = 0; n <= 1000; n += (n < 64 ? 1 : 37)) {
            all = all && tt::crc32_ieee(buf.data() + off, n) == crc_reference(buf.data() + off, n);
        }
    }
    CHECK(all, "slicing-by-8 equals the bit-at-a-time reference (lengths 0..1000, offsets 0..7)");
    const uint32_t whole = tt::crc32_ieee(buf.data(), 777);
    bool incremental = true;
    for (size_t k = 0; k <= 777; ++k) {
        incremental = incremental && tt::crc32_ieee(buf.data() + k, 777 - k, tt::crc32_ieee(buf.data(), k)) == whole;
    }
    CHECK(incremental, "incremental CRC over any split point equals the one-shot CRC");
}

// ---------------------------------------------------------------------------------------
void test_roundtrip(const std::string& dir) {
    std::printf("\n[writer -> reader round trip]\n");
    const tt::RunManifest m = full_manifest();
    const std::vector<PacketPayload> packets = sample_run(3, 11);
    bool clean = true;
    for (PacketPayload p : packets) {
        const tt::SanitizeResult r = tt::sanitize_packet(p);
        clean = clean && r.usable && r.fixes == 0;
    }
    CHECK(clean && packets.size() == 22, "22 well-formed packets of all five types (none needs sanitizing)");

    const std::string path = dir + "/run.ttrc";
    std::string err;
    const int fd = tt::open_export_file(path, false, &err);
    tt::TtrcWriter w;
    bool ok = fd >= 0 && w.open(fd, m);
    for (const PacketPayload& p : packets) ok = w.write(p) && ok;
    const uint64_t bytes_before_close = w.bytes();
    ok = w.close() && ok;
    const std::string json = tt::manifest_to_json(m);
    struct stat st {};
    const bool stated = ::stat(path.c_str(), &st) == 0;
    CHECK(ok && w.records() == 22, "TtrcWriter wrote 22 records and closed cleanly");
    CHECK(stated && (st.st_mode & 0777) == 0600, "the recording is created 0600 (open_export_file, tmpfs)");
    const uint64_t want_size = kHdr + json.size() + 22 * kRec;
    CHECK(stated && uint64_t(st.st_size) == want_size && w.bytes() == want_size && bytes_before_close <= want_size,
          "file size = 24-byte header + manifest + 22 x (8 + 4456) bytes");

    std::string raw;
    {
        FILE* f = std::fopen(path.c_str(), "rb");
        char buf[65536];
        size_t n = 0;
        while (f != nullptr && (n = std::fread(buf, 1, sizeof buf, f)) > 0) raw.append(buf, n);
        if (f != nullptr) std::fclose(f);
    }
    CHECK(raw.size() == want_size && raw.compare(0, 8, "TTRCFIL1") == 0 && le32(raw, 8) == 1 &&
              le32(raw, 12) == sizeof(PacketPayload) && le32(raw, 16) == json.size() && le32(raw, 20) == 0 &&
              raw.compare(kHdr, json.size(), json) == 0,
          "header: \"TTRCFIL1\", version 1, payload 4456, manifest length, flags 0, then the manifest JSON");
    const size_t r0 = kHdr + json.size();
    CHECK(raw.size() == want_size && le32(raw, r0) == sizeof(PacketPayload) &&
              le32(raw, r0 + 4) == tt::crc32_ieee(&packets[0], sizeof(PacketPayload)) &&
              std::memcmp(raw.data() + r0 + 8, &packets[0], sizeof(PacketPayload)) == 0,
          "record: le32 length 4456, le32 CRC-32 of the payload, the payload bytes");

    const Decoded d = decode(path);
    CHECK(d.opened && d.expected == 22, "reader opens it: 22 records expected from the size");
    CHECK(d.opened && manifest_equal(d.manifest, m) && d.manifest_json == json,
          "manifest read back field for field (escapes, UTF-8, u64 max seed, producer object)");
    bool identical = d.packets.size() == packets.size();
    for (size_t i = 0; identical && i < packets.size(); ++i) identical = same(d.packets[i], packets[i]);
    CHECK(identical, "all 22 packets byte-identical and in order (NaN bits included)");
    CHECK(d.end == TtrcStatus::End && d.error.empty() && d.sticky && d.records == 22 && d.skipped == 0 &&
              d.sanitized == 0,
          "then End, no error, End again on every later call");

    // A recording without packets is a valid file.
    MemFile mf;
    const Decoded e = decode_bytes(mf, encode(tt::RunManifest{}, {}));
    CHECK(e.opened && e.expected == 0 && e.packets.empty() && e.end == TtrcStatus::End,
          "an empty recording (header + manifest only) opens and ends at once");
    CHECK(e.opened && manifest_equal(e.manifest, tt::RunManifest{}), "an empty manifest (all null) reads back empty");

    tt::TtrcReader again;
    CHECK(again.open(path) && again.open(path) && again.expected_records() == 22,
          "a reader can be reopened (restart of a replay)");
    PacketPayload p{};
    again.close();
    CHECK(again.next(p) == TtrcStatus::IoError && has(again.error(), "no file is open"), "next() after close() fails cleanly");
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------------------
// A file with these header fields and manifest bytes, followed by `records` records.
std::string custom_file(const std::string& manifest, uint32_t version, uint32_t payload, uint32_t flags,
                        const std::vector<PacketPayload>& records, uint32_t meta_len) {
    std::string b(kHdr, '\0');
    std::memcpy(b.data(), "TTRCFIL1", 8);
    put32(b, 8, version);
    put32(b, 12, payload);
    put32(b, 16, meta_len);
    put32(b, 20, flags);
    b += manifest;
    for (const PacketPayload& p : records) {
        std::string head(8, '\0');
        put32(head, 0, uint32_t(sizeof p));
        put32(head, 4, tt::crc32_ieee(&p, sizeof p));
        b += head;
        b.append(reinterpret_cast<const char*>(&p), sizeof p);
    }
    return b;
}

std::string custom_file(const std::string& manifest, const std::vector<PacketPayload>& records = {}) {
    return custom_file(manifest, 1, uint32_t(sizeof(PacketPayload)), 0, records, uint32_t(manifest.size()));
}

void test_header_rejections(const std::string& dir) {
    std::printf("\n[header validation]\n");
    MemFile f;
    CHECK(f.ok(), "memfd for mutated files");
    const std::vector<PacketPayload> packets = sample_run(1, 3);
    const std::string good = encode(full_manifest(), packets);
    CHECK(!good.empty() && decode_bytes(f, good).opened, "the unmutated file opens");

    const auto refused = [&](const std::string& bytes, const std::string& why) {
        const Decoded d = decode_bytes(f, bytes);
        if (d.opened || !has(d.open_error, why) || !has(d.open_error, f.path())) {
            std::printf("    opened=%d error: %s\n", int(d.opened), d.open_error.c_str());
            return false;
        }
        return true;
    };
    CHECK(refused("", "shorter than the 24-byte header") && refused(good.substr(0, 23), "shorter than the 24-byte header"),
          "empty and 23-byte files: shorter than the header");
    std::string b = good;
    b[0] ^= 1;
    CHECK(refused(b, "bad magic"), "a flipped magic byte: bad magic");
    b = good;
    b[7] = '2';
    CHECK(refused(b, "bad magic"), "\"TTRCFIL2\" (another format): bad magic");
    b = good;
    put32(b, 8, 2);
    CHECK(refused(b, "unsupported .ttrc version 2"), "version 2: unsupported version");
    put32(b, 8, 0);
    CHECK(refused(b, "unsupported .ttrc version 0"), "version 0: unsupported version");
    b = good;
    put32(b, 12, uint32_t(sizeof(PacketPayload) - 1));
    CHECK(refused(b, "payload size 4455 does not match"), "payload size 4455: another wire format");
    put32(b, 12, uint32_t(sizeof(PacketPayload) + 8));
    CHECK(refused(b, "payload size 4464 does not match"), "payload size 4464: another wire format");
    b = good;
    put32(b, 20, 1);
    CHECK(refused(b, "unsupported header flags 0x00000001"), "flags 1: unsupported");
    put32(b, 20, 0x80000000u);
    CHECK(refused(b, "unsupported header flags 0x80000000"), "flags 0x80000000: unsupported");
    b = good;
    put32(b, 16, tt::kTtrcMaxManifestBytes + 1);
    CHECK(refused(b, "exceeds the 1 MiB limit"), "manifest length 1 MiB + 1: refused before any allocation");
    const std::string json = tt::manifest_to_json(full_manifest());
    b = good;
    put32(b, 16, uint32_t(json.size() + 1));
    CHECK(refused(b, "not a valid JSON object"), "manifest length + 1 (a record byte joins it): invalid manifest");
    const std::string bare = encode(full_manifest(), {});
    b = bare;
    put32(b, 16, uint32_t(json.size() + 1));
    CHECK(refused(b, "runs past the end of the file"), "manifest length past the end of the file: truncated header");
    CHECK(refused(bare.substr(0, bare.size() - 1), "runs past the end of the file"),
          "file cut inside the manifest: truncated header");
    CHECK(refused(custom_file("[]"), "not a valid JSON object") && refused(custom_file(""), "not a valid JSON object") &&
              refused(custom_file("{\"model_id\":\"x\""), "not a valid JSON object") &&
              refused(custom_file("{} x"), "not a valid JSON object"),
          "manifest [], empty, unterminated or with trailing bytes: invalid manifest");
    CHECK(refused(custom_file("{\"model_id\":5}"), "not a valid JSON object") &&
              refused(custom_file("{\"seed\":-1}"), "not a valid JSON object"),
          "manifest members of the wrong type: invalid manifest");
    const Decoded minimal = decode_bytes(f, custom_file("{}", packets));
    CHECK(minimal.opened && minimal.packets.size() == packets.size() && minimal.end == TtrcStatus::End,
          "the minimal manifest {} is valid");
    const Decoded extra = decode_bytes(f, custom_file("{\"future_field\":[1,{\"x\":2}],\"model_id\":null,\"notes\":\"n\"}"));
    CHECK(extra.opened && extra.manifest.notes == "n" && extra.manifest.model_id.empty(),
          "unknown manifest members are ignored, null means unset");

    const Decoded is_dir = decode(dir);
    CHECK(!is_dir.opened && has(is_dir.open_error, "not a regular file"), "a directory: not a regular file");
    const Decoded missing = decode(dir + "/missing.ttrc");
    CHECK(!missing.opened && has(missing.open_error, "cannot open: No such file or directory"),
          "a missing file: cannot open (errno text)");
}

// ---------------------------------------------------------------------------------------
void test_record_errors() {
    std::printf("\n[record validation]\n");
    MemFile f;
    std::mt19937 rng(5);
    std::vector<PacketPayload> five;
    for (uint64_t i = 1; i <= 5; ++i) five.push_back(make_packet(i, TTRC_PKT_LAYER_STATS, i, rng));
    const std::string good = encode(tt::RunManifest{}, five);
    const size_t data = good.size() - 5 * kRec;
    const auto rec = [&](size_t k) { return data + (k - 1) * kRec; }; // 1-based record k

    std::string b = good;
    b[rec(3) + 8 + 2000] ^= 0x10;
    Decoded d = decode_bytes(f, b);
    CHECK(d.opened && d.packets.size() == 2 && is_prefix(d.packets, five) && d.end == TtrcStatus::BadCrc && d.sticky,
          "one flipped payload bit in record 3: records 1-2 returned, then BadCrc (sticky)");
    CHECK(has(d.error, "record 3 at byte " + std::to_string(rec(3)) + ": CRC-32 mismatch (stored 0x"),
          "the error names the record, its byte offset and both checksums");
    b = good;
    b[rec(3) + 5] ^= 0x01;
    d = decode_bytes(f, b);
    CHECK(d.opened && d.packets.size() == 2 && d.end == TtrcStatus::BadCrc, "a damaged stored CRC: BadCrc at record 3");
    b = good;
    put32(b, rec(2), uint32_t(sizeof(PacketPayload) + 1));
    d = decode_bytes(f, b);
    CHECK(d.opened && d.packets.size() == 1 && d.end == TtrcStatus::BadLength &&
              has(d.error, "record 2 at byte " + std::to_string(rec(2)) + ": length 4457, expected 4456"),
          "record_len 4457 in record 2: BadLength (framing lost), record 1 returned");
    put32(b, rec(2), 0);
    d = decode_bytes(f, b);
    CHECK(d.opened && d.packets.size() == 1 && d.end == TtrcStatus::BadLength, "record_len 0: BadLength");

    d = decode_bytes(f, good.substr(0, rec(4) + 100));
    CHECK(d.opened && d.packets.size() == 3 && d.end == TtrcStatus::Truncated &&
              has(d.error, "record 4 at byte " + std::to_string(rec(4)) + ": truncated, 100 of 4464 bytes"),
          "a file cut 100 bytes into record 4: 3 records, then Truncated with the byte count");
    d = decode_bytes(f, good + std::string(3, '\0'));
    CHECK(d.opened && d.packets.size() == 5 && d.end == TtrcStatus::Truncated, "3 stray bytes after the last record: Truncated");

    // Every cut position: inside the header the file is refused, inside the records the intact
    // prefix comes back, then End at a record boundary and Truncated anywhere else.
    size_t cuts = 0, bad = 0;
    for (size_t cut = 0; cut < good.size(); ++cut) {
        ++cuts;
        const Decoded c = decode_bytes(f, good.substr(0, cut));
        bool ok = true;
        if (cut < data) {
            ok = !c.opened && !c.open_error.empty();
        } else {
            const size_t whole = (cut - data) / kRec;
            const bool boundary = (cut - data) % kRec == 0;
            ok = c.opened && c.bounded && c.packets.size() == whole && is_prefix(c.packets, five) &&
                 c.end == (boundary ? TtrcStatus::End : TtrcStatus::Truncated) && c.sticky;
        }
        if (!ok && bad++ < 5) std::printf("    cut %zu: opened=%d packets=%zu end=%d\n", cut, int(c.opened), c.packets.size(), int(c.end));
    }
    CHECK(bad == 0, "truncation at every one of " + std::to_string(cuts) +
                        " byte offsets: header cuts refused, record cuts return the intact prefix");
}

// ---------------------------------------------------------------------------------------
void test_fuzz() {
    std::printf("\n[seeded mutation fuzzing]\n");
    MemFile f;
    const std::vector<PacketPayload> packets = sample_run(1, 21); // 8 records
    const std::string good = encode(full_manifest(), packets);
    const size_t data = good.size() - packets.size() * kRec;
    const int kCases = 3000;
    int refused = 0, short_reads = 0, full_reads = 0, violations = 0, single_missed = 0;
    for (int seed = 1; seed <= kCases; ++seed) {
        std::mt19937 rng{uint32_t(seed)};
        std::string b = good;
        // A third of the positions fall in the header + manifest (24 + ~400 of ~36k bytes), so
        // every region is reached whatever the seeds.
        const auto pos = [&](size_t limit) {
            const size_t span = rng() % 3 == 0 ? std::min(limit, data) : limit;
            return size_t(rng() % span);
        };
        const int op = int(rng() % 6);
        size_t single_at = SIZE_MAX; // the one byte changed by op 0
        switch (op) {
        case 0: { // one byte changed to another value
            single_at = pos(b.size());
            b[single_at] = char(uint8_t(b[single_at]) ^ uint8_t(1 + rng() % 255));
            break;
        }
        case 1: { // 2..8 random bytes overwritten
            const int n = 2 + int(rng() % 7);
            for (int i = 0; i < n; ++i) b[pos(b.size())] = char(rng());
            break;
        }
        case 2: b.resize(pos(b.size())); break; // truncated anywhere
        case 3: { // random bytes inserted
            const size_t at = pos(b.size());
            std::string ins(1 + rng() % 64, '\0');
            for (char& c : ins) c = char(rng());
            b.insert(at, ins);
            break;
        }
        case 4: { // a range deleted
            const size_t at = pos(b.size());
            b.erase(at, 1 + rng() % 5000);
            break;
        }
        default: { // a 32-bit field set to an extreme value
            const size_t at = pos(b.size() - 4);
            put32(b, at, (rng() & 1) != 0 ? 0xFFFFFFFFu : uint32_t(sizeof(PacketPayload)));
            break;
        }
        }
        const Decoded d = decode_bytes(f, b);
        bool ok = true;
        if (!d.opened) {
            ++refused;
            ok = !d.open_error.empty();
        } else {
            ok = d.bounded && d.sticky && is_prefix(d.packets, packets);
            if (d.packets.size() == packets.size()) ++full_reads;
            else ++short_reads;
            for (PacketPayload p : d.packets) ok = ok && tt::sanitize_packet(p).fixes == 0;
            // A single changed byte inside the records is always caught at its own record.
            if (op == 0 && single_at >= data) {
                const size_t k = (single_at - data) / kRec;
                if (d.packets.size() != k || d.end == TtrcStatus::End) ++single_missed;
            }
        }
        if (!ok && violations++ < 5) {
            std::printf("    seed %d op %d: opened=%d packets=%zu end=%d\n", seed, op, int(d.opened), d.packets.size(),
                        int(d.end));
        }
    }
    std::printf("    %d cases: %d refused at open, %d stopped early, %d read in full\n", kCases, refused, short_reads,
                full_reads);
    CHECK(violations == 0, std::to_string(kCases) +
                               " mutated files: never a crash or hang, only intact packets, always a prefix of the original");
    CHECK(single_missed == 0, "every single-byte change inside a record stops the read at that record");
    CHECK(refused > 0 && short_reads > 0 && full_reads > 0, "the mutations reach the header, the records and the manifest");
}

// ---------------------------------------------------------------------------------------
void test_sanitize_and_unknown() {
    std::printf("\n[sanitizing on read, unknown packet types]\n");
    MemFile f;
    std::mt19937 rng(9);
    std::vector<PacketPayload> in;
    in.push_back(make_packet(1, TTRC_PKT_LAYER_STATS, 0, rng));
    PacketPayload unknown = make_packet(2, TTRC_PKT_LAYER_STATS, 0, rng);
    unknown.packet_type = 200; // a packet type from a newer producer
    in.push_back(unknown);
    PacketPayload hostile = make_packet(3, TTRC_PKT_ATTN_HEAD, 0, rng);
    std::memset(hostile.layer_name, 'x', sizeof hostile.layer_name); // no NUL
    hostile.attn_rows = 40;                                            // > 32
    hostile.data_count = 5000;                                         // > data[]
    in.push_back(hostile);
    in.push_back(make_packet(4, TTRC_PKT_TOKEN_BOUNDARY, 0, rng));
    const Decoded d = decode_bytes(f, encode(tt::RunManifest{}, in));
    CHECK(d.opened && d.expected == 4 && d.packets.size() == 3 && d.end == TtrcStatus::End,
          "4 records with valid CRCs: 3 returned, the file still reads to its end");
    CHECK(d.skipped == 1 && d.records == 3 && d.packets.size() == 3 && d.packets[0].packet_id == 1 &&
              d.packets[1].packet_id == 3 && d.packets[2].packet_id == 4,
          "the unknown packet type 200 is skipped and counted");
    const bool clamped = d.packets.size() == 3 && d.packets[1].layer_name[tt::kMaxLayerName - 1] == '\0' &&
                         d.packets[1].attn_rows == tt::kMaxAttnDim && d.packets[1].data_count == tt::kDataElems;
    CHECK(d.sanitized == 1 && clamped && same(d.packets[0], in[0]) && same(d.packets[2], in[3]),
          "a hostile record is sanitized like shared memory (name NUL, 32-row tile, data_count), the others untouched");
}

// ---------------------------------------------------------------------------------------
void test_writer_errors() {
    std::printf("\n[writer errors]\n");
    tt::TtrcWriter w;
    CHECK(!w.open(-1, tt::RunManifest{}) && has(w.error(), "file is not open") && !w.ok(), "an invalid fd: file is not open");
    PacketPayload p{};
    CHECK(!w.write(p) && w.records() == 0, "write() after a failed open() writes nothing");

    MemFile f;
    tt::RunManifest big;
    big.notes.assign(tt::kTtrcMaxManifestBytes, 'n');
    const int fd = dup(f.fd());
    tt::TtrcWriter w2;
    const bool opened = w2.open(fd, big);
    errno = 0;
    const bool fd_closed = fcntl(fd, F_GETFD) == -1 && errno == EBADF;
    CHECK(!opened && has(w2.error(), "larger than 1 MiB") && fd_closed && f.get().empty(),
          "a manifest over 1 MiB is refused, nothing is written and the fd is closed");

    const int full = ::open("/dev/full", O_WRONLY | O_CLOEXEC);
    if (full < 0) {
        std::printf("  note  /dev/full is not available: the ENOSPC case is not run\n");
        return;
    }
    tt::TtrcWriter w3;
    bool ok = w3.open(full, full_manifest());
    std::mt19937 rng(1);
    for (uint64_t i = 1; i <= 40; ++i) ok = w3.write(make_packet(i, TTRC_PKT_LAYER_STATS, i, rng)) && ok;
    const bool closed = w3.close();
    CHECK(!ok && !closed && has(w3.error(), "No space left on device") && w3.records() < 40,
          "a full disk (/dev/full): writes fail, close() reports ENOSPC");
    CHECK(!w3.write(p), "write() after close() fails");
}

// ---------------------------------------------------------------------------------------
void test_manifest_json() {
    std::printf("\n[manifest_from_json]\n");
    const tt::RunManifest m = full_manifest();
    tt::RunManifest back;
    CHECK(tt::manifest_from_json(tt::manifest_to_json(m), back) && manifest_equal(back, m),
          "manifest_to_json -> manifest_from_json is the identity (every field)");
    tt::RunManifest text_pm;
    text_pm.producer_manifest = "not json";
    CHECK(tt::manifest_from_json(tt::manifest_to_json(text_pm), back) && back.producer_manifest == "not json",
          "a producer manifest that is not an object round-trips as text");
    tt::RunManifest zero_seed;
    zero_seed.has_seed = true;
    zero_seed.seed = 0;
    CHECK(tt::manifest_from_json(tt::manifest_to_json(zero_seed), back) && back.has_seed && back.seed == 0,
          "seed 0 is a seed (has_seed survives)");
    CHECK(tt::manifest_from_json("{\"seed\":null,\"n_layers\":null}", back) && !back.has_seed && back.n_layers == 0,
          "null seed and layer count mean unset");
    CHECK(tt::manifest_from_json("{\"n_layers\":4294967295,\"seed\":18446744073709551615}", back) &&
              back.n_layers == 4294967295u && back.seed == 18446744073709551615ull,
          "the largest u32 layer count and u64 seed are accepted");
    tt::RunManifest keep;
    keep.model_id = "keep";
    const char* bad[] = {"{\"n_layers\":4294967296}", "{\"seed\":18446744073709551616}", "{\"n_layers\":-1}",
                         "{\"n_layers\":1.5}",        "{\"n_layers\":1e3}",              "{\"n_layers\":\"7\"}",
                         "{\"model_id\":5}",          "{\"notes\":true}",                "{\"producer_manifest\":[1]}",
                         "[]",                        "{",                               "{}{}"};
    bool all_refused = true;
    for (const char* js : bad) {
        const bool accepted = tt::manifest_from_json(js, keep);
        if (accepted) std::printf("    accepted: %s\n", js);
        all_refused = all_refused && !accepted;
    }
    CHECK(all_refused && keep.model_id == "keep",
          "overflow, negative, fraction, exponent, string-typed number, wrong types, not an object: refused, output untouched");
}

bool make_private_dir(std::string* out) {
    char buf[96];
    std::snprintf(buf, sizeof buf, "/dev/shm/tensortrace-ttrc-test-%d", int(getpid()));
    if (::mkdir(buf, 0700) != 0) return false;
    *out = buf;
    return true;
}

} // namespace

int main() {
    std::printf("\n=== .ttrc record / replay file tests ===\n");
    std::string dir;
    CHECK(make_private_dir(&dir), "private test directory on tmpfs");
    test_crc();
    test_roundtrip(dir);
    test_header_rejections(dir);
    test_record_errors();
    test_fuzz();
    test_sanitize_and_unknown();
    test_writer_errors();
    test_manifest_json();
    CHECK(::rmdir(dir.c_str()) == 0, "test directory removed (nothing left behind)");
    std::printf("\n=== %d passed  %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
