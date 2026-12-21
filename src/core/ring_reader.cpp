// ShmReader / RingCursor / session discovery (see include/tensortrace/reader.hpp).
#include "tensortrace/reader.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <thread>
#include <utility>

namespace tt {

namespace {

std::string errno_text(int e) {
    char buf[128];
    // GNU strerror_r: returns a pointer to the message (possibly a static literal).
    const char* msg = ::strerror_r(e, buf, sizeof buf);
    return msg != nullptr ? std::string(msg) : std::string("errno ") + std::to_string(e);
}

std::string shm_path(const std::string& name) { return std::string(kShmDir) + name; }

HeaderFields header_fields(const RingHeader* hdr) noexcept {
    // Plain loads: these fields are written before header_state = READY (release), and the
    // caller has acquire-loaded header_state first. They are copied once and never re-read.
    return HeaderFields{hdr->magic,        hdr->abi_version, hdr->header_size,
                        hdr->payload_size, hdr->slot_stride, hdr->capacity};
}

} // namespace

uint64_t monotonic_ns() noexcept {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}

// ---------------------------------------------------------------------------------------
// M1: sanitize
// ---------------------------------------------------------------------------------------
SanitizeResult sanitize_packet(PacketPayload& p) noexcept {
    SanitizeResult r{true, 0};
    if (p.packet_type >= TTRC_PKT_COUNT) {
        r.usable = false;
        return r;
    }
    if (p.layer_name[kMaxLayerName - 1] != '\0') {
        p.layer_name[kMaxLayerName - 1] = '\0';
        r.fixes |= kFixNameTerminated;
    }
    if (p.extra_tag[kMaxExtraTag - 1] != '\0') {
        p.extra_tag[kMaxExtraTag - 1] = '\0';
        r.fixes |= kFixTagTerminated;
    }
    if (p.shape_ndim > kMaxShapeDims) {
        p.shape_ndim = uint8_t(kMaxShapeDims);
        r.fixes |= kFixShapeNdim;
    }
    if (p.attn_rows > kMaxAttnDim || p.attn_cols > kMaxAttnDim) {
        p.attn_rows = uint8_t(std::min<uint32_t>(p.attn_rows, kMaxAttnDim));
        p.attn_cols = uint8_t(std::min<uint32_t>(p.attn_cols, kMaxAttnDim));
        r.fixes |= kFixAttnDims;
    }
    if ((p.attn_rows == 0) != (p.attn_cols == 0)) { // half-empty tile: no tile
        p.attn_rows = 0;
        p.attn_cols = 0;
        r.fixes |= kFixAttnDims;
    }
    if (p.attn_rows == 0 && (p.stats_valid & TTRC_STATS_ATTN_TILE) != 0) {
        p.stats_valid &= ~TTRC_STATS_ATTN_TILE;
        r.fixes |= kFixAttnDims;
    }
    const uint32_t max_count =
        p.packet_type == TTRC_PKT_SESSION_META ? uint32_t(kMaxManifestBytes) : uint32_t(kDataElems);
    if (p.data_count > max_count) {
        p.data_count = uint16_t(max_count);
        r.fixes |= kFixDataCount;
    }
    if (p.layer_kind >= TTRC_KIND_COUNT) {
        p.layer_kind = TTRC_KIND_UNKNOWN;
        r.fixes |= kFixEnums;
    }
    if (p.phase > TTRC_PHASE_DECODE) {
        p.phase = TTRC_PHASE_UNKNOWN;
        r.fixes |= kFixEnums;
    }
    if (p.device_kind > TTRC_DEV_OTHER) {
        p.device_kind = TTRC_DEV_OTHER;
        r.fixes |= kFixEnums;
    }
    if (p.layer_index < -1 || p.layer_index > 1000000) { // no real model has a million layers
        p.layer_index = -1;
        r.fixes |= kFixEnums;
    }
    if (p.depth > 255) {
        p.depth = 255;
        r.fixes |= kFixEnums;
    }
    if ((p.anomaly_mask & ~TTRC_ANOM_ALL_MASK) != 0 || (p.stats_valid & ~TTRC_STATS_ALL_MASK) != 0) {
        p.anomaly_mask &= TTRC_ANOM_ALL_MASK;
        p.stats_valid &= TTRC_STATS_ALL_MASK;
        r.fixes |= kFixMasks;
    }
    if (p.attn_total_heads != 0 && p.attn_head_idx >= p.attn_total_heads) {
        p.attn_head_idx = uint16_t(p.attn_total_heads - 1);
        r.fixes |= kFixHeadIndex;
    }
    return r;
}

// ---------------------------------------------------------------------------------------
// RingCursor
// ---------------------------------------------------------------------------------------
void RingCursor::reset(const RingHeader* hdr, const Slot* slots, uint32_t capacity, uint64_t epoch,
                       bool from_tail) noexcept {
    hdr_ = hdr;
    slots_ = slots;
    capacity_ = capacity;
    epoch_ = epoch;
    const uint64_t whead = hdr->write_head.load(std::memory_order_acquire);
    whead_ = whead;
    rhead_ = from_tail ? whead : (whead > capacity ? whead - capacity : 0);
    stuck_index_ = UINT64_MAX;
    stuck_since_ns_ = 0;
}

void RingCursor::clear() noexcept { *this = RingCursor{}; }

size_t RingCursor::drain(std::vector<PacketPayload>& out, size_t max_packets, ReaderStats& stats,
                         uint64_t now_ns, uint32_t spin_retries, uint64_t stuck_timeout_ns) {
    if (hdr_ == nullptr || max_packets == 0) return 0;
    const uint64_t mask = uint64_t(capacity_) - 1;
    uint64_t whead = hdr_->write_head.load(std::memory_order_acquire);
    if (whead < rhead_) { // a real producer never moves write_head backwards
        ++stats.corrupt_packets;
        rhead_ = whead;
    }
    size_t n = 0;
    uint32_t spins = 0;
    PacketPayload p{}; // fully overwritten by every successful read
    while (rhead_ < whead && n < max_packets) {
        if (whead - rhead_ > capacity_) { // lapped before we got here: skip to the oldest slot
            stats.dropped_packets += whead - capacity_ - rhead_;
            rhead_ = whead - capacity_;
        }
        const Slot& slot = slots_[rhead_ & mask];
        const ReadStatus st = seqlock_read(slot, rhead_, capacity_, p);
        if (st == ReadStatus::Ok) {
            stuck_index_ = UINT64_MAX;
            // Integrity: the producer stamps packet_id = index + 1 and its session epoch.
            if (p.packet_id != rhead_ + 1 || p.producer_epoch != epoch_) {
                ++stats.corrupt_packets;
                ++rhead_;
                continue;
            }
            const SanitizeResult r = sanitize_packet(p);
            if (!r.usable) {
                ++stats.corrupt_packets;
                ++rhead_;
                continue;
            }
            if (r.fixes != 0) ++stats.sanitized_packets;
            out.push_back(p);
            ++stats.packets_read;
            ++n;
            ++rhead_;
            continue;
        }
        if (st == ReadStatus::Retry) {
            ++stats.retries;
            // write_head (acquired above) is published after the slot's even sequence, so a
            // committed index can never still hold the initial sequence 0.
            if (slot.seq.load(std::memory_order_relaxed) == 0) {
                ++stats.corrupt_packets;
                ++rhead_;
                continue;
            }
            if (++spins <= spin_retries) { // the writer is rewriting this slot (next lap)
                std::this_thread::yield();
                whead = hdr_->write_head.load(std::memory_order_acquire);
                continue;
            }
            if (stuck_index_ != rhead_) {
                stuck_index_ = rhead_;
                stuck_since_ns_ = now_ns;
            } else if (now_ns - stuck_since_ns_ >= stuck_timeout_ns) {
                ++stats.corrupt_packets; // odd sequence that never commits: not a live writer
                ++rhead_;
                stuck_index_ = UINT64_MAX;
                continue;
            }
            break; // try again on the next poll
        }
        if (st == ReadStatus::Lapped) { // the slot already holds a newer lap
            whead = hdr_->write_head.load(std::memory_order_acquire);
            uint64_t target = whead > capacity_ ? whead - capacity_ : 0;
            if (target <= rhead_) target = rhead_ + 1; // index rhead_ itself is certainly gone
            stats.dropped_packets += target - rhead_;
            rhead_ = target;
            continue;
        }
        // Corrupt: an older lap than the committed write_head promises. Resync to the head.
        ++stats.corrupt_packets;
        whead = hdr_->write_head.load(std::memory_order_acquire);
        const uint64_t target = std::max(rhead_ + 1, whead);
        stats.dropped_packets += target - rhead_ - 1;
        rhead_ = target;
    }
    whead_ = whead;
    return n;
}

// ---------------------------------------------------------------------------------------
// Discovery
// ---------------------------------------------------------------------------------------
bool writer_alive(int fd) noexcept {
    if (fd < 0) return false;
    // A live producer holds LOCK_EX for the whole session; a shared lock is only grantable
    // when nobody does. The probe lock is released immediately (producers that take over a
    // stale ring retry their own flock briefly, so this probe cannot make them fail).
    if (flock(fd, LOCK_SH | LOCK_NB) == 0) {
        flock(fd, LOCK_UN);
        return false;
    }
    return true;
}

std::vector<SessionInfo> list_sessions() {
    std::vector<SessionInfo> out;
    DIR* dir = opendir(kShmDir);
    if (dir == nullptr) return out;
    while (const dirent* e = readdir(dir)) {
        const std::string_view entry(e->d_name);
        if (entry.substr(0, 3) != "tt_") continue;
        SessionInfo info;
        info.name = "/" + std::string(entry);
        if (!is_valid_shm_name(info.name)) continue;
        const int fd = shm_open(info.name.c_str(), O_RDONLY | O_CLOEXEC, 0);
        if (fd < 0) {
            if (errno == EACCES || errno == ENOENT) continue; // another user's ring / vanished
            info.error = errno_text(errno);
            out.push_back(std::move(info));
            continue;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0) {
            info.error = errno_text(errno);
            close(fd);
            out.push_back(std::move(info));
            continue;
        }
        info.size_bytes = uint64_t(st.st_size);
        if (info.size_bytes < kHeaderSize) {
            info.error = std::string(header_check_str(HeaderCheck::TooSmall));
            close(fd);
            out.push_back(std::move(info));
            continue;
        }
        void* m = mmap(nullptr, kHeaderSize, PROT_READ, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) {
            info.error = errno_text(errno);
            close(fd);
            out.push_back(std::move(info));
            continue;
        }
        const auto* hdr = static_cast<const RingHeader*>(m);
        info.state = hdr->header_state.load(std::memory_order_acquire);
        const HeaderFields f = header_fields(hdr);
        const HeaderCheck check = validate_header_fields(f, info.size_bytes);
        if (check != HeaderCheck::Ok) info.error = std::string(header_check_str(check));
        info.producer_pid = hdr->producer_pid;
        info.epoch = hdr->producer_epoch;
        info.capacity = f.capacity;
        info.created_real_ns = hdr->created_real_ns;
        info.write_head = hdr->write_head.load(std::memory_order_acquire);
        munmap(m, kHeaderSize);
        info.writer_alive = writer_alive(fd);
        close(fd);
        out.push_back(std::move(info));
    }
    closedir(dir);
    std::stable_sort(out.begin(), out.end(), [](const SessionInfo& a, const SessionInfo& b) {
        return a.created_real_ns > b.created_real_ns;
    });
    return out;
}

std::string newest_live_session() {
    for (const SessionInfo& s : list_sessions()) {
        if (s.error.empty() && s.state == TTRC_STATE_READY && s.writer_alive) return s.name;
    }
    return {};
}

// ---------------------------------------------------------------------------------------
// ShmReader
// ---------------------------------------------------------------------------------------
const char* reader_state_str(ReaderState s) noexcept {
    switch (s) {
    case ReaderState::Waiting: return "waiting";
    case ReaderState::Attached: return "attached";
    case ReaderState::Stale: return "stale";
    }
    return "unknown";
}

ShmReader::ShmReader(ReaderOptions opts) : opts_(std::move(opts)) {
    explicit_name_ = opts_.name;
    if (explicit_name_.empty()) {
        const char* env = std::getenv("TENSORTRACE_SHM_NAME");
        if (env != nullptr && *env != '\0') explicit_name_ = env;
    }
}

ShmReader::~ShmReader() { unmap(); }

void ShmReader::unmap() noexcept {
    if (base_ != nullptr) munmap(base_, map_bytes_);
    if (fd_ >= 0) close(fd_);
    base_ = nullptr;
    map_bytes_ = 0;
    hdr_ = nullptr;
    fd_ = -1;
    cursor_.clear();
}

void ShmReader::detach() noexcept {
    unmap();
    state_ = ReaderState::Waiting;
    status_ = "detached";
}

bool ShmReader::try_attach(uint64_t now) {
    next_attach_ns_ = now + opts_.attach_retry_ns;
    std::string name = explicit_name_;
    if (name.empty()) {
        name = newest_live_session();
        if (name.empty()) {
            status_ = "waiting for a live TensorTrace session in " + std::string(kShmDir);
            return false;
        }
    }
    if (!is_valid_shm_name(name)) {
        status_ = "invalid session name '" + name + "'";
        return false;
    }
    const int fd = shm_open(name.c_str(), O_RDONLY | O_CLOEXEC, 0);
    if (fd < 0) {
        status_ = "waiting for session " + name + " (" + errno_text(errno) + ")";
        return false;
    }
    auto reject = [&](const std::string& why, void* map = nullptr, size_t len = 0) {
        if (map != nullptr) munmap(map, len);
        close(fd);
        status_ = "session " + name + ": " + why;
        return false;
    };
    struct stat st{};
    if (fstat(fd, &st) != 0) return reject(errno_text(errno));
    const uint64_t size = uint64_t(st.st_size);
    if (size < kHeaderSize) return reject(std::string(header_check_str(HeaderCheck::TooSmall)));
    void* base = mmap(nullptr, size_t(size), PROT_READ, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) return reject(errno_text(errno));
    const auto* hdr = static_cast<const RingHeader*>(base);
    const uint32_t hs = hdr->header_state.load(std::memory_order_acquire);
    if (hs == TTRC_STATE_INIT) return reject("still initializing", base, size_t(size));
    const HeaderFields f = header_fields(hdr);
    const HeaderCheck check = validate_header_fields(f, size); // before any slot is touched
    if (check != HeaderCheck::Ok) return reject(std::string(header_check_str(check)), base, size_t(size));
    if (hs != TTRC_STATE_READY) return reject("closing", base, size_t(size));

    fd_ = fd;
    base_ = base;
    map_bytes_ = size_t(size);
    hdr_ = hdr;
    name_ = name;
    capacity_ = f.capacity;
    epoch_ = hdr->producer_epoch;
    pid_ = hdr->producer_pid;
    created_real_ns_ = hdr->created_real_ns;
    dev_ = st.st_dev;
    ino_ = st.st_ino;
    const auto* slots = reinterpret_cast<const Slot*>(static_cast<const char*>(base) + kHeaderSize);
    cursor_.reset(hdr, slots, f.capacity, epoch_, opts_.from_tail && generation_ == 0);
    ++generation_;
    ++stats_.attaches;
    if (generation_ > 1) ++stats_.reattaches;
    state_ = ReaderState::Attached;
    status_ = "attached to " + name;
    progress_whead_ = cursor_.write_head();
    progress_ns_ = now;
    next_check_ns_ = now + opts_.check_interval_ns;
    return true;
}

size_t ShmReader::drain(std::vector<PacketPayload>& out, size_t max_packets, uint64_t now) {
    return cursor_.drain(out, max_packets, stats_, now, opts_.spin_retries, opts_.stuck_timeout_ns);
}

size_t ShmReader::poll(std::vector<PacketPayload>& out, size_t max_packets) {
    const uint64_t now = monotonic_ns();
    if (base_ == nullptr) {
        if (now < next_attach_ns_ || !try_attach(now)) return 0;
    }
    size_t n = drain(out, max_packets, now);
    if (cursor_.write_head() != progress_whead_) {
        progress_whead_ = cursor_.write_head();
        progress_ns_ = now;
    }

    const uint32_t hs = hdr_->header_state.load(std::memory_order_acquire);
    if (hs != TTRC_STATE_READY) {
        // The producer is closing: everything it committed is visible. Drain, then detach.
        n += drain(out, max_packets - n, now);
        if (cursor_.caught_up()) {
            const std::string old = name_;
            unmap();
            state_ = ReaderState::Waiting;
            status_ = "session " + old + " was closed by its producer";
            next_attach_ns_ = now;
        }
        return n;
    }

    if (now < next_check_ns_) return n;
    next_check_ns_ = now + opts_.check_interval_ns;

    struct stat st{};
    if (::stat(shm_path(name_).c_str(), &st) == 0 && (st.st_dev != dev_ || st.st_ino != ino_)) {
        // Same name, different object: the producer restarted (stale-ring takeover).
        n += drain(out, max_packets - n, now); // whatever the old ring still holds
        const std::string old = name_;
        unmap();
        state_ = ReaderState::Waiting;
        status_ = "session " + old + " was replaced by a new producer";
        if (n < max_packets && try_attach(now)) n += drain(out, max_packets - n, now);
        return n;
    }

    if (now - progress_ns_ >= opts_.check_interval_ns) { // idle: is the writer still there?
        const bool alive = writer_alive(fd_);
        if (!alive && state_ == ReaderState::Attached) {
            state_ = ReaderState::Stale;
            status_ = "producer of " + name_ + " is gone (stale ring, data kept)";
        } else if (alive && state_ == ReaderState::Stale) {
            state_ = ReaderState::Attached;
            status_ = "attached to " + name_;
        }
        if (!alive && explicit_name_.empty()) { // auto mode: follow the newest live session
            const std::string next = newest_live_session();
            if (!next.empty() && next != name_) {
                unmap();
                state_ = ReaderState::Waiting;
                if (try_attach(now)) n += drain(out, max_packets - n, now);
            }
        }
    }
    return n;
}

} // namespace tt
