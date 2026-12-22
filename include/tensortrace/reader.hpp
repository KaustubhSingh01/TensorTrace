// ShmReader: the crash-proof consumer side of protocol v2.
//
//  * A segment is validated (fstat size, overflow-checked header + capacity * stride, magic,
//    ABI, layout constants, power-of-two capacity) before any slot is touched (audit C2).
//  * Slots are read with the exact seqlock reader from protocol.hpp. Lapped slots are counted
//    as drops, impossible sequence numbers / ids / epochs as corruption, and every accepted
//    packet is sanitized (M1) so renderers never see out-of-range dimensions, enums or
//    unterminated strings.
//  * A producer restart (same name, new inode and epoch) is detected and re-attached (H2); a
//    producer that closes cleanly (header_state CLOSING) is drained, then detached; a producer
//    that died (no flock holder) is reported as stale.
//
// ShmReader and RingCursor are not thread-safe: use one per consumer thread.
#pragma once

#include "tensortrace/protocol.hpp"

#include <sys/types.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tt {

inline constexpr const char* kShmDir = "/dev/shm"; // where glibc's shm_open() keeps objects

uint64_t monotonic_ns() noexcept;

// ---------------------------------------------------------------------------------------
// Packet sanitizing (M1): the ring is shared memory, so every field is untrusted.
// ---------------------------------------------------------------------------------------
enum : uint32_t {
    kFixNameTerminated = 1u << 0, // layer_name had no NUL in its 96 bytes
    kFixTagTerminated = 1u << 1,  // extra_tag had no NUL in its 32 bytes
    kFixShapeNdim = 1u << 2,      // shape_ndim > 8
    kFixAttnDims = 1u << 3,       // attn_rows / attn_cols > 32, or a half-empty tile
    kFixDataCount = 1u << 4,      // data_count beyond data[] (or the 4096-byte manifest)
    kFixEnums = 1u << 5,          // layer_kind / phase / device_kind / layer_index / depth
    kFixMasks = 1u << 6,          // unknown anomaly_mask / stats_valid bits
    kFixHeadIndex = 1u << 7,      // attn_head_idx >= attn_total_heads
};

struct SanitizeResult {
    bool usable;    // false: unknown packet type, the packet must be dropped
    uint32_t fixes; // kFix* bits for every field that was clamped
};

SanitizeResult sanitize_packet(PacketPayload& p) noexcept;

// ---------------------------------------------------------------------------------------
// Reader statistics. For a well-behaved producer and a cursor started at index s:
//   packets_read + dropped_packets + corrupt_packets == read_head - s.
// ---------------------------------------------------------------------------------------
struct ReaderStats {
    uint64_t packets_read = 0;
    uint64_t dropped_packets = 0;   // overwritten before they could be read (reader was lapped)
    uint64_t corrupt_packets = 0;   // impossible sequence numbers, ids, epochs or packet types
    uint64_t sanitized_packets = 0; // accepted after clamping at least one field
    uint64_t retries = 0;           // seqlock retries (slot rewritten while being read)
    uint64_t attaches = 0;
    uint64_t reattaches = 0; // attaches after the first one (producer restart / replacement)
};

// Drains committed packets from one mapped ring (the seqlock reader loop of PLAN §1). Used by
// ShmReader, and directly by tests on in-process rings so that ThreadSanitizer sees writer and
// reader accesses on the same addresses.
class RingCursor {
public:
    void reset(const RingHeader* hdr, const Slot* slots, uint32_t capacity, uint64_t epoch,
               bool from_tail) noexcept;
    void clear() noexcept;

    // Appends at most max_packets validated, sanitized packets to `out`; returns how many.
    // A slot that stays mid-write (odd sequence) for longer than stuck_timeout_ns while the
    // write head is past it is counted as corrupt and skipped, so the cursor never wedges.
    size_t drain(std::vector<PacketPayload>& out, size_t max_packets, ReaderStats& stats,
                 uint64_t now_ns, uint32_t spin_retries, uint64_t stuck_timeout_ns);

    uint64_t read_head() const noexcept { return rhead_; }
    uint64_t write_head() const noexcept { return whead_; } // as last observed
    bool caught_up() const noexcept { return rhead_ >= whead_; }

private:
    const RingHeader* hdr_ = nullptr;
    const Slot* slots_ = nullptr;
    uint32_t capacity_ = 0;
    uint64_t epoch_ = 0;
    uint64_t rhead_ = 0;
    uint64_t whead_ = 0;
    uint64_t stuck_index_ = UINT64_MAX;
    uint64_t stuck_since_ns_ = 0;
};

// ---------------------------------------------------------------------------------------
// Session discovery (/dev/shm/tt_*).
// ---------------------------------------------------------------------------------------
struct SessionInfo {
    std::string name;  // "/tt_1234_0badf00d"
    std::string error; // empty when the header validated
    int32_t producer_pid = 0;
    uint64_t epoch = 0;
    uint32_t capacity = 0;
    uint32_t state = 0; // TTRC_STATE_*
    uint64_t write_head = 0;
    uint64_t created_real_ns = 0;
    uint64_t size_bytes = 0;
    bool writer_alive = false; // a producer holds the ring's flock
};

// The ring `name` ("/tt_..."): false when it does not exist or this user cannot open it; true
// otherwise, with `error` set when its header does not validate or it cannot be read.
bool session_info(const std::string& name, SessionInfo* out);
// Every tt_* object this user can open, newest first (by creation time).
std::vector<SessionInfo> list_sessions();
// Name of the newest READY, valid session whose writer is alive; empty if there is none.
std::string newest_live_session();
// True while a producer holds the ring's exclusive flock (probes with a brief LOCK_SH).
bool writer_alive(int fd) noexcept;

// ---------------------------------------------------------------------------------------
// ShmReader
// ---------------------------------------------------------------------------------------
enum class ReaderState : uint8_t {
    Waiting,  // no ring mapped (none yet, or the previous one closed / was replaced)
    Attached, // mapped and the producer is alive
    Stale,    // mapped, but the producer died: the data stays readable, nothing new arrives
};
const char* reader_state_str(ReaderState s) noexcept;

struct ReaderOptions {
    std::string name;      // "": $TENSORTRACE_SHM_NAME if set, else the newest live session
    bool from_tail = false; // first attach starts at the write head instead of the oldest slot
    uint32_t spin_retries = 64;                 // per poll, for a slot being rewritten
    uint64_t attach_retry_ns = 100'000'000;     // wait between failed attach attempts
    uint64_t check_interval_ns = 250'000'000;   // inode / liveness / discovery checks
    uint64_t stuck_timeout_ns = 250'000'000;    // odd sequence that never commits -> corrupt
};

class ShmReader {
public:
    explicit ShmReader(ReaderOptions opts = {});
    ~ShmReader();
    ShmReader(const ShmReader&) = delete;
    ShmReader& operator=(const ShmReader&) = delete;

    // Non-blocking: attaches or re-attaches as needed, then appends up to max_packets new
    // packets to `out`. Returns the number appended.
    size_t poll(std::vector<PacketPayload>& out, size_t max_packets = 65536);
    void detach() noexcept;

    ReaderState state() const noexcept { return state_; }
    const ReaderStats& stats() const noexcept { return stats_; }
    const std::string& session_name() const noexcept { return name_; }
    const std::string& status() const noexcept { return status_; } // human-readable
    bool auto_discovery() const noexcept { return explicit_name_.empty(); }
    uint64_t epoch() const noexcept { return epoch_; }
    int32_t producer_pid() const noexcept { return pid_; }
    uint32_t capacity() const noexcept { return capacity_; }
    uint64_t created_real_ns() const noexcept { return created_real_ns_; }
    uint64_t generation() const noexcept { return generation_; } // +1 on every (re)attach
    uint64_t read_head() const noexcept { return cursor_.read_head(); }
    uint64_t write_head() const noexcept { return cursor_.write_head(); }

private:
    bool try_attach(uint64_t now);
    size_t drain(std::vector<PacketPayload>& out, size_t max_packets, uint64_t now);
    void unmap() noexcept;

    ReaderOptions opts_;
    std::string explicit_name_;
    RingCursor cursor_;
    ReaderStats stats_;
    ReaderState state_ = ReaderState::Waiting;
    std::string name_;
    std::string status_ = "not attached";
    int fd_ = -1;
    void* base_ = nullptr;
    size_t map_bytes_ = 0;
    const RingHeader* hdr_ = nullptr;
    uint32_t capacity_ = 0;
    uint64_t epoch_ = 0;
    int32_t pid_ = 0;
    uint64_t created_real_ns_ = 0;
    dev_t dev_ = 0;
    ino_t ino_ = 0;
    uint64_t generation_ = 0;
    uint64_t next_attach_ns_ = 0;
    uint64_t next_check_ns_ = 0;
    uint64_t progress_whead_ = 0;
    uint64_t progress_ns_ = 0;
};

} // namespace tt
