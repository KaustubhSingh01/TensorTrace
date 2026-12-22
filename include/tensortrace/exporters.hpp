// Exporters and their building blocks: thread-safe enum names (L4), RFC 8259 JSON writing
// with NaN/Inf -> null (M7), the JSONL / CSV packet formats with a run-manifest header
// (S3-7), private, symlink-safe output files (L5) and the .ttrc record / replay files (P3.2).
#pragma once

#include "tensortrace/protocol.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace tt {

std::string_view library_version() noexcept; // the CMake project version, e.g. "2.0.0"
inline constexpr int kJsonlFormatVersion = 1;

// ---------------------------------------------------------------------------------------
// Names. The *_str functions return views of string literals: no static buffers, safe from
// any thread and any number of times in one expression (L4). Unknown values map to
// "unknown" (or "other" for devices and dtypes).
// ---------------------------------------------------------------------------------------
std::string_view packet_type_str(uint8_t type) noexcept; // "layer_stats", "attn_head", ...
std::string_view layer_kind_str(uint8_t kind) noexcept;  // "mlp", "attention", ...
std::string_view device_kind_str(uint8_t kind) noexcept; // "cpu", "cuda", ...
std::string_view phase_str(uint8_t phase) noexcept;      // "unknown", "prefill", "decode"
std::string_view dtype_str(uint8_t dtype) noexcept;      // "f32", "bf16", "q4_k", ...
std::string_view anomaly_bit_str(uint32_t bit) noexcept; // one TTRC_ANOM_* value -> "nan", ...
std::string_view flag_bit_str(uint32_t bit) noexcept;    // one TTRC_FLAG_* value
std::string device_label(uint8_t kind, uint8_t index);   // "cuda:1"; "cpu" for the CPU
std::string anomaly_list(uint32_t mask, char sep = ','); // "nan,absmax_z"; unknown bits "bit12"
std::string flag_list(uint32_t flags, char sep = ',');
std::string shape_str(const PacketPayload& p);           // "1x32x4096"; "" when ndim == 0

// ---------------------------------------------------------------------------------------
// JSON (RFC 8259). Everything written here is valid UTF-8 JSON: invalid input bytes become
// U+FFFD, control characters are escaped, non-finite numbers become null.
// ---------------------------------------------------------------------------------------
void json_append_escaped(std::string& out, std::string_view s); // string body, no quotes
void json_append_string(std::string& out, std::string_view s);  // "..."
void json_append_number(std::string& out, float v);  // shortest round-trip form; NaN/Inf -> null
void json_append_number(std::string& out, double v); // shortest round-trip form; NaN/Inf -> null
void json_append_uint(std::string& out, uint64_t v);
void json_append_int(std::string& out, int64_t v);

// Strict validator: RFC 8259 grammar (no NaN/Infinity, no trailing commas, no comments),
// valid UTF-8, paired \u surrogates, nesting depth <= 64, exactly one value per document.
bool json_is_valid(std::string_view text);

// Top-level members of a JSON object. String values are unescaped (UTF-8); every other
// value is returned as its raw JSON text. Returns false (and nothing) if `text` is not a
// valid JSON object.
struct JsonMember {
    std::string key;
    bool is_string = false;
    std::string value;
};
bool json_object_members(std::string_view text, std::vector<JsonMember>& out);

// Length of the valid UTF-8 sequence starting at s[i]; 0 if it is invalid (truncated,
// overlong, surrogate or above U+10FFFF).
size_t utf8_sequence_length(std::string_view s, size_t i) noexcept;

// ---------------------------------------------------------------------------------------
// Run manifest (S3-7): the first JSONL line, the .ttrc file header (P3.2) and the Perfetto
// metadata (P3.4) all carry it.
// ---------------------------------------------------------------------------------------
struct RunManifest {
    std::string model_id;
    std::string backend;       // "pytorch", "llama.cpp", "demo", ...
    std::string dtype;         // "bf16", "q4_k_m", ...
    std::string quant;
    std::string device;        // "cuda:0", "cpu"
    std::string timing_source; // "cuda_events", "cpu_clock", "ggml_cb_eval", ...
    std::string git_sha;
    std::string hostname;
    std::string prompt_hash;
    std::string notes;
    std::string session;  // SHM name or source file the data came from
    uint32_t n_layers = 0;
    uint64_t seed = 0;
    bool has_seed = false;
    uint64_t started_realtime_ns = 0;
    std::string producer_manifest; // the producer's raw manifest_json bytes ("" if none)
};

// Fills the still-empty fields of `m` from a SessionMeta packet: model id, dtype tag,
// n_layers, device, seed and start time from the packet itself, then backend / quant /
// timing_source / git_sha / hostname / prompt_hash / notes from the top-level string members
// of the producer's manifest JSON (if it is a valid object). Fields already set are kept.
// Other packet types are ignored.
void manifest_merge_session_meta(RunManifest& m, const PacketPayload& meta);
std::string manifest_to_json(const RunManifest& m); // one object; empty strings -> null
// The inverse of manifest_to_json(): fills `m` from a manifest object. Unknown members are
// ignored and null means "not set". Returns false and leaves `m` unchanged when `json` is not
// a valid object or a known member has the wrong type.
bool manifest_from_json(std::string_view json, RunManifest& m);

// ---------------------------------------------------------------------------------------
// Packet formats (documented in docs/PROTOCOL.md).
// ---------------------------------------------------------------------------------------
// JSONL: a header line {"type":"header","format":"tensortrace-jsonl",...,"manifest":{...}},
// then one object per packet. Both functions return a single line without the '\n'.
std::string jsonl_header_line(const RunManifest& m, uint64_t exported_realtime_ns);
std::string packet_to_json(const PacketPayload& p);
// CSV (RFC 4180): a flat per-packet table. Fields that the packet does not carry are empty;
// non-finite floats are written as nan / inf / -inf. Both return a line ending in "\r\n".
std::string csv_header_line();
std::string packet_to_csv(const PacketPayload& p);
// One RFC 4180 field: quoted when it contains , " CR or LF. A text field that starts with
// = + - @ TAB or CR gets a leading ' so spreadsheets never evaluate it (CSV injection).
void csv_append_field(std::string& out, std::string_view s, bool text = true);

// ---------------------------------------------------------------------------------------
// Private, symlink-safe output files (L5). No fixed /tmp paths.
// ---------------------------------------------------------------------------------------
// $XDG_RUNTIME_DIR/tensortrace when $XDG_RUNTIME_DIR is an absolute path to a directory
// owned by this user that is not group/world-writable; the subdirectory is created 0700 and
// must be a real directory owned by this user (a looser mode is tightened to 0700).
// Otherwise a fresh mkdtemp() directory "tensortrace-XXXXXX" (0700) under $TMPDIR, or /tmp
// when $TMPDIR is not an absolute path. Returns "" and sets *error on failure.
std::string private_export_dir(std::string* error = nullptr);
// Opens `path` for writing with O_NOFOLLOW | O_CLOEXEC; a symlink is always refused. New
// files are created 0600 with O_EXCL. With `overwrite`, an existing regular file owned by
// this user is truncated and set to 0600. Returns an fd, or -1 with *error set.
int open_export_file(const std::string& path, bool overwrite, std::string* error = nullptr);
// "<dir>/<stem>-YYYYmmdd-HHMMSS-<pid><ext>" created with open_export_file (a "-2", "-3", ...
// suffix is added if the name is taken). Returns an fd, or -1 with *error set; *path_out
// receives the path.
int create_unique_export_file(const std::string& dir, const std::string& stem, const std::string& ext,
                              std::string* path_out, std::string* error = nullptr);

// Buffered writer over a file descriptor it owns. Remembers the first error; later writes
// are ignored once an error occurred.
class FileWriter {
public:
    FileWriter() = default;
    explicit FileWriter(int fd) noexcept : fd_(fd) {}
    ~FileWriter();
    FileWriter(FileWriter&& other) noexcept;
    FileWriter& operator=(FileWriter&& other) noexcept;
    FileWriter(const FileWriter&) = delete;
    FileWriter& operator=(const FileWriter&) = delete;

    bool write(std::string_view bytes);
    bool write_line(std::string_view line); // line + '\n'
    bool flush();
    bool close(); // flush + close(2); true when every write and the close succeeded
    bool is_open() const noexcept { return fd_ >= 0; }
    bool ok() const noexcept { return error_.empty(); }
    const std::string& error() const noexcept { return error_; }
    uint64_t bytes_written() const noexcept { return written_; }

private:
    bool write_all(const char* data, size_t n);
    int fd_ = -1;
    std::string buf_;
    std::string error_;
    uint64_t written_ = 0;
};

// ---------------------------------------------------------------------------------------
// .ttrc record / replay files (P3.2, S3-7). All integers little-endian:
//   header  "TTRCFIL1" | u32 file_version (1) | u32 payload_size (sizeof(PacketPayload)) |
//           u32 meta_json_len | u32 flags (0) | meta_json_len bytes: the run manifest as one
//           UTF-8 JSON object (manifest_to_json)
//   record  u32 record_len (== payload_size) | u32 crc32_ieee(payload) | payload bytes
// A reader rejects a wrong magic, version, payload size, unknown flags or an invalid
// manifest; it stops at the first truncated record, wrong length or checksum mismatch, and
// sanitizes every packet it returns exactly like the shared-memory reader (M1).
// ---------------------------------------------------------------------------------------
inline constexpr char kTtrcMagic[8] = {'T', 'T', 'R', 'C', 'F', 'I', 'L', '1'};
inline constexpr uint32_t kTtrcVersion = 1;
inline constexpr size_t kTtrcHeaderBytes = 24;                // before the manifest
inline constexpr uint32_t kTtrcMaxManifestBytes = 1u << 20;   // 1 MiB
inline constexpr size_t kTtrcRecordHeaderBytes = 8;           // record_len + crc32
inline constexpr size_t kTtrcRecordBytes = kTtrcRecordHeaderBytes + sizeof(PacketPayload);

// CRC-32/IEEE 802.3 (reflected polynomial 0xEDB88320; zlib's crc32). Incremental: pass the
// previous result as `crc` to continue. crc32_ieee("123456789", 9) == 0xCBF43926.
uint32_t crc32_ieee(const void* data, size_t n, uint32_t crc = 0) noexcept;

class TtrcWriter {
public:
    TtrcWriter() = default;
    // Takes ownership of `fd` (e.g. from open_export_file) and writes the header with the
    // manifest. Returns false with error() set (the fd is closed).
    bool open(int fd, const RunManifest& m);
    bool write(const PacketPayload& p); // one record; false once any write failed
    bool close();                       // flush + close(2); true when every byte was written
    bool is_open() const noexcept { return out_.is_open(); }
    bool ok() const noexcept { return error_.empty() && out_.ok(); }
    const std::string& error() const noexcept { return error_.empty() ? out_.error() : error_; }
    uint64_t records() const noexcept { return records_; }
    uint64_t bytes() const noexcept { return out_.bytes_written(); }

private:
    FileWriter out_;
    std::string error_;
    uint64_t records_ = 0;
};

enum class TtrcStatus : uint8_t {
    Ok,        // *p holds the next packet
    End,       // the file ended after a whole record
    Truncated, // the file ends inside a record
    BadLength, // record_len != payload_size: the framing is lost
    BadCrc,    // the payload does not match its checksum
    IoError,   // read(2) failed, or no file is open
};
const char* ttrc_status_str(TtrcStatus s) noexcept; // "ok", "end", "truncated", ...

class TtrcReader {
public:
    TtrcReader() = default;
    ~TtrcReader();
    TtrcReader(const TtrcReader&) = delete;
    TtrcReader& operator=(const TtrcReader&) = delete;

    // Opens a regular file and validates the header and manifest. Returns false with error()
    // set ("<path>: not a .ttrc file (bad magic)", ...).
    bool open(const std::string& path);
    // The next record. Records of unknown packet types (a newer producer) are skipped and
    // counted. After End or an error every later call returns the same status; error() then
    // says where ("record 7 at byte 31272: CRC-32 mismatch ...").
    TtrcStatus next(PacketPayload& p);
    void close() noexcept;

    const std::string& path() const noexcept { return path_; }
    const RunManifest& manifest() const noexcept { return manifest_; }
    const std::string& manifest_json() const noexcept { return manifest_json_; }
    const std::string& error() const noexcept { return error_; }
    TtrcStatus status() const noexcept { return status_; } // of the last next()
    uint64_t records() const noexcept { return records_; }     // returned by next()
    uint64_t skipped() const noexcept { return skipped_; }     // unknown packet types
    uint64_t sanitized() const noexcept { return sanitized_; } // returned after clamping (M1)
    uint64_t offset() const noexcept { return offset_; }       // byte offset of the next record
    uint64_t data_offset() const noexcept { return data_offset_; } // first record
    uint64_t file_size() const noexcept { return file_size_; }
    // Whole records the file holds by its size (what a full replay returns when it is intact).
    uint64_t expected_records() const noexcept;

private:
    TtrcStatus fail(TtrcStatus s, std::string msg);
    std::FILE* f_ = nullptr;
    std::string path_;
    RunManifest manifest_;
    std::string manifest_json_;
    std::string error_;
    TtrcStatus status_ = TtrcStatus::IoError;
    uint64_t records_ = 0, skipped_ = 0, sanitized_ = 0;
    uint64_t index_ = 0; // records seen, including skipped ones
    uint64_t offset_ = 0, data_offset_ = 0, file_size_ = 0;
    std::vector<unsigned char> buf_;
};

} // namespace tt
