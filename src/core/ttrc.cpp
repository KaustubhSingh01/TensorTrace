// .ttrc record / replay files (P3.2): CRC-32, TtrcWriter and TtrcReader. The format is in
// include/tensortrace/exporters.hpp and docs/PROTOCOL.md.
#include "tensortrace/exporters.hpp"
#include "tensortrace/reader.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <string>

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
              "the .ttrc format stores packets as raw little-endian bytes");

namespace tt {
namespace {

// Slicing-by-8 tables for the reflected IEEE polynomial.
struct CrcTables {
    uint32_t t[8][256];
    CrcTables() noexcept {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) != 0 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[0][i] = c;
        }
        for (uint32_t i = 0; i < 256; ++i) {
            for (int s = 1; s < 8; ++s) t[s][i] = (t[s - 1][i] >> 8) ^ t[0][t[s - 1][i] & 0xFFu];
        }
    }
};

const CrcTables& crc_tables() noexcept {
    static const CrcTables tables;
    return tables;
}

void put_le32(unsigned char* out, uint32_t v) noexcept {
    out[0] = static_cast<unsigned char>(v);
    out[1] = static_cast<unsigned char>(v >> 8);
    out[2] = static_cast<unsigned char>(v >> 16);
    out[3] = static_cast<unsigned char>(v >> 24);
}

uint32_t get_le32(const unsigned char* in) noexcept {
    return uint32_t(in[0]) | uint32_t(in[1]) << 8 | uint32_t(in[2]) << 16 | uint32_t(in[3]) << 24;
}

std::string errno_text(int err) {
    char buf[128];
    // GNU strerror_r returns the message (which may or may not use buf).
    return std::string(strerror_r(err, buf, sizeof buf));
}

std::string fmt(const char* f, unsigned long long a, unsigned long long b = 0, unsigned long long c = 0,
                unsigned long long d = 0) {
    char buf[200];
    std::snprintf(buf, sizeof buf, f, a, b, c, d);
    return buf;
}

} // namespace

uint32_t crc32_ieee(const void* data, size_t n, uint32_t crc) noexcept {
    const auto& T = crc_tables().t;
    const auto* p = static_cast<const unsigned char*>(data);
    uint32_t c = ~crc;
    while (n >= 8) {
        const uint32_t lo = get_le32(p) ^ c;
        const uint32_t hi = get_le32(p + 4);
        c = T[7][lo & 0xFFu] ^ T[6][(lo >> 8) & 0xFFu] ^ T[5][(lo >> 16) & 0xFFu] ^ T[4][lo >> 24] ^
            T[3][hi & 0xFFu] ^ T[2][(hi >> 8) & 0xFFu] ^ T[1][(hi >> 16) & 0xFFu] ^ T[0][hi >> 24];
        p += 8;
        n -= 8;
    }
    while (n-- > 0) c = T[0][(c ^ *p++) & 0xFFu] ^ (c >> 8);
    return ~c;
}

const char* ttrc_status_str(TtrcStatus s) noexcept {
    switch (s) {
    case TtrcStatus::Ok: return "ok";
    case TtrcStatus::End: return "end";
    case TtrcStatus::Truncated: return "truncated";
    case TtrcStatus::BadLength: return "bad length";
    case TtrcStatus::BadCrc: return "bad crc";
    case TtrcStatus::IoError: return "io error";
    }
    return "unknown";
}

// ---- writer ---------------------------------------------------------------------------------
bool TtrcWriter::open(int fd, const RunManifest& m) {
    out_ = FileWriter(fd);
    error_.clear();
    records_ = 0;
    if (!out_.is_open()) {
        error_ = "file is not open";
        return false;
    }
    const std::string json = manifest_to_json(m);
    if (json.size() > kTtrcMaxManifestBytes) {
        error_ = "the run manifest is larger than 1 MiB";
        out_.close();
        return false;
    }
    unsigned char h[kTtrcHeaderBytes];
    std::memcpy(h, kTtrcMagic, sizeof kTtrcMagic);
    put_le32(h + 8, kTtrcVersion);
    put_le32(h + 12, uint32_t(sizeof(PacketPayload)));
    put_le32(h + 16, uint32_t(json.size()));
    put_le32(h + 20, 0); // flags: none defined in version 1
    out_.write(std::string_view(reinterpret_cast<const char*>(h), sizeof h));
    out_.write(json);
    return ok();
}

bool TtrcWriter::write(const PacketPayload& p) {
    if (!ok()) return false;
    // PacketPayload has no implicit padding (protocol.hpp), so its bytes are its value.
    unsigned char head[kTtrcRecordHeaderBytes];
    put_le32(head, uint32_t(sizeof(PacketPayload)));
    put_le32(head + 4, crc32_ieee(&p, sizeof p));
    out_.write(std::string_view(reinterpret_cast<const char*>(head), sizeof head));
    if (!out_.write(std::string_view(reinterpret_cast<const char*>(&p), sizeof p))) return false;
    ++records_;
    return true;
}

bool TtrcWriter::close() {
    if (!out_.is_open()) return ok();
    const bool closed = out_.close();
    return closed && error_.empty();
}

// ---- reader ---------------------------------------------------------------------------------
TtrcReader::~TtrcReader() { close(); }

void TtrcReader::close() noexcept {
    if (f_ != nullptr) std::fclose(f_);
    f_ = nullptr;
}

TtrcStatus TtrcReader::fail(TtrcStatus s, std::string msg) {
    status_ = s;
    error_ = std::move(msg);
    return s;
}

uint64_t TtrcReader::expected_records() const noexcept {
    return file_size_ > data_offset_ ? (file_size_ - data_offset_) / kTtrcRecordBytes : 0;
}

bool TtrcReader::open(const std::string& path) {
    close();
    path_ = path;
    manifest_ = RunManifest{};
    manifest_json_.clear();
    records_ = skipped_ = sanitized_ = index_ = 0;
    offset_ = data_offset_ = file_size_ = 0;
    status_ = TtrcStatus::IoError;
    error_.clear();
    const auto bad = [&](const std::string& why) {
        close();
        status_ = TtrcStatus::IoError;
        error_ = path + ": " + why;
        return false;
    };

    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return bad("cannot open: " + errno_text(errno));
    struct stat st {};
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        return bad("not a regular file");
    }
    f_ = fdopen(fd, "rb");
    if (f_ == nullptr) {
        const int err = errno;
        ::close(fd);
        return bad("cannot open: " + errno_text(err));
    }
    std::setvbuf(f_, nullptr, _IOFBF, 1u << 20);
    file_size_ = uint64_t(st.st_size);

    unsigned char h[kTtrcHeaderBytes];
    if (file_size_ < kTtrcHeaderBytes || std::fread(h, 1, sizeof h, f_) != sizeof h) {
        return bad(fmt("not a .ttrc file (%llu bytes, shorter than the %llu-byte header)", file_size_,
                       kTtrcHeaderBytes));
    }
    if (std::memcmp(h, kTtrcMagic, sizeof kTtrcMagic) != 0) return bad("not a .ttrc file (bad magic)");
    const uint32_t version = get_le32(h + 8);
    const uint32_t payload = get_le32(h + 12);
    const uint32_t meta_len = get_le32(h + 16);
    const uint32_t flags = get_le32(h + 20);
    if (version != kTtrcVersion) {
        return bad(fmt("unsupported .ttrc version %llu (this build reads version %llu)", version, kTtrcVersion));
    }
    if (payload != sizeof(PacketPayload)) {
        return bad(fmt("payload size %llu does not match this build's %llu bytes (another wire format)", payload,
                       sizeof(PacketPayload)));
    }
    if (flags != 0) return bad(fmt("unsupported header flags 0x%08llx", flags));
    if (meta_len > kTtrcMaxManifestBytes) return bad(fmt("manifest of %llu bytes exceeds the 1 MiB limit", meta_len));
    if (uint64_t(kTtrcHeaderBytes) + meta_len > file_size_) {
        return bad(fmt("truncated header: the %llu-byte manifest runs past the end of the file", meta_len));
    }
    manifest_json_.resize(meta_len);
    if (meta_len > 0 && std::fread(manifest_json_.data(), 1, meta_len, f_) != meta_len) {
        return bad("cannot read the manifest");
    }
    if (!manifest_from_json(manifest_json_, manifest_)) return bad("the run manifest is not a valid JSON object");
    data_offset_ = offset_ = kTtrcHeaderBytes + meta_len;
    buf_.resize(kTtrcRecordBytes);
    status_ = TtrcStatus::Ok;
    return true;
}

TtrcStatus TtrcReader::next(PacketPayload& p) {
    if (status_ != TtrcStatus::Ok) return status_;
    if (f_ == nullptr) return fail(TtrcStatus::IoError, "no file is open");
    for (;;) {
        const size_t got = std::fread(buf_.data(), 1, kTtrcRecordBytes, f_);
        if (got == 0) {
            if (std::ferror(f_) != 0) return fail(TtrcStatus::IoError, fmt("read error at byte %llu", offset_));
            status_ = TtrcStatus::End;
            return status_;
        }
        const uint64_t record = ++index_; // 1-based, skipped records included
        if (got >= 4 && get_le32(buf_.data()) != sizeof(PacketPayload)) {
            return fail(TtrcStatus::BadLength, fmt("record %llu at byte %llu: length %llu, expected %llu (corrupt framing)",
                                                   record, offset_, get_le32(buf_.data()), sizeof(PacketPayload)));
        }
        if (got < kTtrcRecordBytes) {
            if (std::ferror(f_) != 0) return fail(TtrcStatus::IoError, fmt("read error at byte %llu", offset_));
            return fail(TtrcStatus::Truncated, fmt("record %llu at byte %llu: truncated, %llu of %llu bytes", record,
                                                   offset_, got, kTtrcRecordBytes));
        }
        const uint32_t stored = get_le32(buf_.data() + 4);
        const uint32_t computed = crc32_ieee(buf_.data() + kTtrcRecordHeaderBytes, sizeof(PacketPayload));
        if (stored != computed) {
            return fail(TtrcStatus::BadCrc,
                        fmt("record %llu at byte %llu: CRC-32 mismatch (stored 0x%08llx, computed 0x%08llx)", record,
                            offset_, stored, computed));
        }
        offset_ += kTtrcRecordBytes;
        PacketPayload tmp{};
        std::memcpy(&tmp, buf_.data() + kTtrcRecordHeaderBytes, sizeof tmp);
        const SanitizeResult r = sanitize_packet(tmp);
        if (!r.usable) {
            ++skipped_; // a packet type this build does not know
            continue;
        }
        if (r.fixes != 0) ++sanitized_;
        p = tmp;
        ++records_;
        return TtrcStatus::Ok;
    }
}

} // namespace tt
