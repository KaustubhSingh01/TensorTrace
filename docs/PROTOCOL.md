# TensorTrace protocol v2

This document describes what crosses a process or file boundary in TensorTrace: the C ABI
that producers call, the shared-memory ring they write, the memory model that lets readers
copy packets without locks, the `.ttrc` recording format and the security model. The source of
truth is the code: `include/tensortrace/c_api.h` (the ABI and every constant),
`include/tensortrace/protocol.hpp` (the layouts, with a `static_assert` for every offset, and
the seqlock), `hook/hook.cpp` (the producer), `src/core/ring_reader.cpp` (the reader) and
`include/tensortrace/exporters.hpp` / `src/core/ttrc.cpp` (files).

```
producer process                              reader processes (same user)
  ttrc_publish_*()  ─┐                          tensortrace (TUI), record, tt_ring_dump
  ttrc_layer_end()  ─┼─► libtensortrace_hook.so ──► /dev/shm/tt_<pid>_<epoch> ──► ShmReader
  ttrc_end_token()  ─┘     (one writer, seqlock)      (mode 0600, flock)            │
                                                                                     ▼
                                                    .ttrc file ◄── tensortrace record
```

## 1. Versioning

| Constant | Value | Meaning |
|----------|-------|---------|
| `TTRC_ABI_VERSION` | 2 | Wire format and C ABI version |
| `TTRC_MAGIC` | `0x43525454` | `"TTRC"` read as a little-endian `uint32_t` |
| header size | 192 bytes | `sizeof(RingHeader)` |
| payload size | 4456 bytes | `sizeof(PacketPayload)` |
| slot stride | 4480 bytes | `sizeof(Slot)`: 70 cache lines |

A reader compares all five with its own build before it touches a slot and refuses a ring that
differs (`HeaderCheck`: bad magic, unsupported ABI version, header size / payload size / slot
stride mismatch, bad capacity, size overflow, truncated segment).

## 2. The C ABI

Producers in any language publish through the C functions of `libtensortrace_hook.so`
(`include/tensortrace/c_api.h`); nothing else writes a ring. Every parameter struct starts with
`{uint32_t struct_size; uint32_t abi_version;}`, and a call whose values do not match the
library is rejected with `TTRC_E_ABI` instead of being misread. The library also describes
itself: `ttrc_api_struct_size(name)`, `ttrc_api_field_offset(struct, field)` and
`ttrc_constant(name, &value)`. The Python binding (`python/tensortrace/_ffi.py`) checks every
ctypes struct size, field offset and constant against these at import, and refuses to load a
library that disagrees; Python never builds or parses a ring packet itself.

| Function | Purpose |
|----------|---------|
| `ttrc_session_open(cfg)` / `ttrc_session_close()` | Create / close the ring (a publish without an open session opens one with the defaults) |
| `ttrc_publish_layer_stats`, `ttrc_publish_attn_tile`, `ttrc_publish_sketch`, `ttrc_publish_session_meta` | One packet each |
| `ttrc_begin_token`, `ttrc_end_token`, `ttrc_end_token_ex` | Token boundaries (TokenBoundary packets with the step latency) |
| `ttrc_layer_begin`, `ttrc_layer_end` | Per-thread timing frames: inclusive and exclusive time, nesting depth |
| `ttrc_compute_stats_f32` | The reference statistics (strided sample, at most `max_samples` values) |
| `ttrc_classify_layer_name`, `ttrc_layer_index_from_name` | Layer kind and index from a module or tensor name |
| `ttrc_session_name`, `ttrc_session_epoch`, `ttrc_session_capacity`, `ttrc_producer_get_stats`, `ttrc_strerror` | Queries |

Error codes: `TTRC_OK` 0, `TTRC_E_IO` −5, `TTRC_E_INVAL` −22, `TTRC_E_NOSPC` −28,
`TTRC_E_ABI` −1001, `TTRC_E_NOSESSION` −1002, `TTRC_E_DETACHED` −1003 (a forked child),
`TTRC_E_BUSY` −1004 (a live writer owns the name), `TTRC_E_UNMATCHED` −1005 (`ttrc_layer_end`
without its `ttrc_layer_begin`).

## 3. The shared-memory ring

### Name and size

The segment is a POSIX shared-memory object (`/dev/shm` on Linux) named by the session
config, else by `$TENSORTRACE_SHM_NAME`, else `/tt_<pid>_<8 hex digits of the epoch>`. A name
is one leading `/` and 1 to 62 characters of `[A-Za-z0-9._-]`, never `/.` or `/..`. The
capacity is a power of two in [16, 2²⁰] slots, from the config, else `$TENSORTRACE_CAPACITY`,
else 1024 (`tensortrace_demo` asks for 4096). The segment is

```
[RingHeader: 192 B][Slot 0][Slot 1] ... [Slot capacity-1]        Slot = 4480 B
```

so 1024 slots take 4,587,712 bytes and 4096 slots 18,350,272 bytes.

### RingHeader

| Offset | Field | Type | Notes |
|--------|-------|------|-------|
| 0 | `magic` | u32 | `TTRC_MAGIC` |
| 4 | `abi_version` | u32 | 2 |
| 8 | `header_size` | u32 | 192 |
| 12 | `payload_size` | u32 | 4456 |
| 16 | `slot_stride` | u32 | 4480 |
| 20 | `capacity` | u32 | power of two, 16 .. 2²⁰ |
| 24 | `producer_epoch` | u64 | random per session, never 0 |
| 32 | `created_mono_ns` | u64 | `CLOCK_MONOTONIC` at creation |
| 40 | `created_real_ns` | u64 | `CLOCK_REALTIME` at creation |
| 48 | `producer_pid` | i32 | |
| 52 | `flags` | u32 | reserved, 0 |
| 56 | `header_state` | atomic u32 | `INIT` 0, `READY` 1, `CLOSING` 2 |
| 60 | `reserved0` | u32 | |
| 64 | `session_name` | char[64] | the object's name, NUL-terminated |
| 128 | `write_head` | atomic u64 | next logical packet index; alone on its cache line |
| 136 | `reserved1` | u8[56] | |

Each slot is `{atomic u64 seq; u64 words[557];}`, aligned to 64 bytes: the sequence word and
the 4456-byte payload stored as 557 64-bit words.

### Producer lifecycle (`hook/hook.cpp`)

1. `shm_open(name, O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600)`. If the name exists, it is
   replaced only when it is a stale TensorTrace ring: its writer's exclusive `flock` can be
   taken (five tries 1 ms apart, since readers probe it with brief shared locks) and its magic
   matches. Anything else is `TTRC_E_BUSY`.
2. `fchmod(0600)` (whatever the umask), then `flock(LOCK_EX | LOCK_NB)`, held for the whole
   session: one writer process per ring.
3. `posix_fallocate` of the whole segment (on a filesystem without it: `ftruncate` and a write
   to every page), so a full `/dev/shm` fails here with `ENOSPC` instead of `SIGBUS` later.
4. `mmap` through a second `shm_open` of the same object (checked by `st_dev` / `st_ino`), never
   through the locked descriptor: a `flock` lasts as long as its open file description, and a
   mapping holds that description too, so a mapped lock would outlive the producer while a
   child it forked still ran. Then every slot's `seq` set to 0, every header field written,
   `write_head` = 0, and `header_state = READY` stored last with release ordering.
5. Closing stores `header_state = CLOSING` (release), unmaps, `shm_unlink`s the name while the
   lock is still held, then closes the descriptor, which releases the lock.

Inside the process one mutex serializes every ring write, so any thread may publish. After
`fork()` a `pthread_atfork` child handler only sets an atomic flag and closes the descriptor
(both async-signal-safe); the child never touches the parent's ring, and its calls return
`TTRC_E_DETACHED`. The mapping it inherits is of the unlocked open, so a child that outlives
the producer does not keep the ring looking alive. The epoch comes from `getrandom`, with a
SplitMix64 mix of the clocks, the pid and an address as the fallback. When a lazy open (a
publish without a session) fails, the publishes of the next second return that error without
retrying.

## 4. Packets

`PacketPayload` is 4456 bytes, `alignas(8)`, trivially copyable and standard layout, with
every field at an explicit offset and no implicit padding (`protocol.hpp` asserts each
offset). Producers zero-initialize a packet before filling it, so the padding-free bytes are
deterministic.

| Offset | Field | Type | Offset | Field | Type |
|--------|-------|------|--------|-------|------|
| 0 | `packet_id` | u64 | 184 | `sample_count` | u32 |
| 8 | `producer_epoch` | u64 | 188 | `nan_count` | u32 |
| 16 | `t_mono_ns` | u64 | 192 | `inf_count` | u32 |
| 24 | `t_real_ns` | u64 | 196 | `anomaly_mask` | u32 |
| 32 | `inclusive_ns` | u64 | 200 | `stats_valid` | u32 |
| 40 | `exclusive_ns` | u64 | 204 | `layer_index` | i32 |
| 48 | `token_index` | u64 | 208 | `depth` | u32 |
| 56 | `numel` | u64 | 212 | `attn_head_idx` | u16 |
| 64 | `aux_u64` | u64 | 214 | `attn_total_heads` | u16 |
| 72 | `shape` | i64[8] | 216 | `data_count` | u16 |
| 136 | `mean` | f32 | 218 | `packet_type` | u8 |
| 140 | `stddev` | f32 | 219 | `layer_kind` | u8 |
| 144 | `rms` | f32 | 220 | `device_kind` | u8 |
| 148 | `min_val` | f32 | 221 | `device_index` | u8 |
| 152 | `max_val` | f32 | 222 | `phase` | u8 |
| 156 | `abs_max` | f32 | 223 | `dtype` | u8 |
| 160 | `sparsity` | f32 | 224 | `shape_ndim` | u8 |
| 164 | `kurtosis` | f32 | 225 | `attn_rows` | u8 |
| 168 | `attn_entropy` | f32 | 226 | `attn_cols` | u8 |
| 172 | `attn_max` | f32 | 227 | `flags` | u8 |
| 176 | `attn_sink_mass` | f32 | 228 | `reserved0` | u32 |
| 180 | `aux_f32` | f32 | 232 | `layer_name` | char[96] |
| | | | 328 | `extra_tag` | char[32] |
| | | | 360 | `data` | f32[1024] |

`packet_id` is the packet's logical index + 1 (1-based, strictly increasing per session) and
`producer_epoch` is the session's epoch: a reader discards a packet whose id or epoch does not
match the slot it came from. `t_mono_ns` orders packets; `t_real_ns` is for display only.

| `packet_type` | Use of the multi-purpose fields |
|---------------|--------------------------------|
| 0 LayerStats | The statistics of one layer call; optionally a representative attention tile in `data[]` (row stride 32, `attn_rows` × `attn_cols`, `aux_u64` = `(q_len << 32) \| k_len`) |
| 1 AttnHead | One more head's tile (`attn_head_idx` of `attn_total_heads`, `aux_u64` as above) with `attn_entropy`, `attn_max`, `attn_sink_mass` |
| 2 TokenBoundary | `token_index`, `phase`, `inclusive_ns` = step latency, `sample_count` = tokens processed in the step |
| 3 SessionMeta | `layer_name` = model id, `extra_tag` = dtype / quantization, `layer_index` = layer count, `aux_u64` = seed (low 32 bits also in `sample_count`), `data[]` = the producer's JSON manifest (`data_count` bytes, at most 4096) |
| 4 ActivationSketch | `data[0 .. data_count)` = a fixed-stride sample of the tensor, `aux_u64` = stride, `numel` = the tensor's element count |

Enumerations (all in `c_api.h`):

- `layer_kind`: 0 unknown, 1 embedding, 2 attention, 3 MLP, 4 norm, 5 linear, 6 activation,
  7 block, 8 LM head, 9 model.
- `device_kind`: 0 CPU, 1 CUDA, 2 MPS, 3 Metal, 4 Vulkan, 15 other. `phase`: 0 unknown,
  1 prefill, 2 decode.
- `dtype`: 0 f32, 1 f16, 2 bf16, 3 i8, 4 i32, 5 f64, 16 Q4_0, 17 Q4_1, 18 Q8_0, 19 Q4_K,
  20 Q5_K, 21 Q6_K, 255 other.
- `stats_valid` bits: 0 basic statistics, 1 kurtosis, 2 device-event timing, 3 attention tile
  in `data[]`, 4 attention metrics, 5 `exclusive_ns`.
- `flags` bits: 0 name truncated, 1 shape truncated (more than 8 dimensions), 2 attention
  tile downsampled, 3 tag truncated. Truncation cuts on a UTF-8 code-point boundary.
- `anomaly_mask` bits: 0 NaN, 1 Inf, 2 \|x\|max outlier, 3 rms drift, 4 sparsity shift,
  5 attention entropy collapse, 6 attention sink, 7 latency spike, 8 OOM fallback, 9
  quantization error. Producers set NaN / Inf from their counts and OOM fallback / quantization
  error only explicitly; the other checks are the consumer's adaptive detector (README,
  "Anomaly detection").

## 5. Memory model: a seqlock per slot

The writer for logical index `w` uses slot `w mod capacity`, lap `w / capacity`, and the
sequence numbers `2·lap + 1` while writing and `2·lap + 2` once committed (0 = never written).

```cpp
// writer (protocol.hpp: seqlock_write); one writer, so write_head is read relaxed
w = write_head.load(relaxed);
slot.seq.store(2 * (w / capacity) + 1, relaxed);
atomic_thread_fence(release);                         // F1: the odd value before any payload word
for (i : words) __atomic_store_n(&slot.words[i], local[i], __ATOMIC_RELAXED);
slot.seq.store(2 * (w / capacity) + 2, release);      // payload before the even value
write_head.store(w + 1, release);                     // publish the index after the commit

// reader (seqlock_read) for index r
seq1 = slot.seq.load(acquire);
if (seq1 == 0 || seq1 is odd) return Retry;           // being written
if (seq1 > 2 * (r / capacity) + 2) return Lapped;     // already overwritten by a newer lap
if (seq1 < 2 * (r / capacity) + 2) return Corrupt;    // older than write_head promised
for (i : words) local[i] = __atomic_load_n(&slot.words[i], __ATOMIC_RELAXED);
atomic_thread_fence(acquire);                         // pairs with F1
if (slot.seq.load(relaxed) != seq1) return Retry;     // torn: the writer came back
memcpy(&packet, local, 4456);                         // local to local
```

If the reader saw an even `seq1` through its acquire load, every payload store made before
that release store is visible to it. If any word it loaded came from a later write, the
release fence F1 and the reader's acquire fence make the later odd store visible to the second
`seq` load, which then differs from `seq1`: the copy is discarded. Shared payload bytes are
only touched with atomic word operations and copied into a local buffer, so there is no data
race in the C++ sense, ThreadSanitizer sees none, and no `PacketPayload` object ever lives in
shared memory (no strict-aliasing questions). GCC's ThreadSanitizer does not model
`atomic_thread_fence` (`-Wtsan`), which is why only the `tsan` preset adds `-Wno-tsan`; the
fence pairing is exercised by the multi-threaded burst and lap tests under every preset.

### Readers (`RingCursor::drain`, `ShmReader::poll`)

- Attach: `shm_open(O_RDONLY)`, `fstat`, `mmap(PROT_READ)`; `header_state` is loaded with
  acquire and must not be `INIT`; the header is validated against the build's constants and
  the real segment size before any slot is read; `CLOSING` is refused.
- The cursor starts at the oldest slot still held (`write_head − capacity`, or 0), or at the
  write head with `--from-tail`. A reader that fell more than `capacity` packets behind skips
  to the oldest slot and counts the overwritten packets as dropped; `Lapped` skips the same
  way, `Corrupt` resyncs to the write head.
- A slot left odd by a writer that died mid-write is counted corrupt after a timeout instead
  of blocking the reader.
- Liveness: a live writer holds `LOCK_EX`, so a reader's `LOCK_SH | LOCK_NB` probe only
  succeeds when the producer is gone: the session is then *stale* and its packets are kept.
- Restart: the same name with another inode means the producer was restarted (it replaced its
  stale ring): the reader drains the old mapping and attaches the new one.
- `CLOSING`: the reader drains everything committed, then detaches.

Every packet a reader returns is sanitized (M1): `layer_name` / `extra_tag` are
NUL-terminated, `shape_ndim` ≤ 8, `attn_rows` / `attn_cols` ≤ 32 (a half-empty tile becomes no
tile, and the tile bit is cleared without one), `data_count` ≤ 1024 (4096 bytes for
SessionMeta), unknown enum values become unknown / other, `layer_index` outside [−1, 10⁶]
becomes −1, `depth` ≤ 255, unknown mask bits are cleared and `attn_head_idx` <
`attn_total_heads`. An unknown `packet_type` is dropped and counted as corrupt. The read,
dropped, corrupt and sanitized counts are on the TUI's status bar and in
`tensortrace record --json`.

## 6. The session manifest

A producer publishes a SessionMeta packet first. Readers merge it into a `RunManifest`
(`exporters.hpp`): model id, dtype, layer count, device, seed and start time from the packet,
then `backend`, `quant`, `timing_source`, `git_sha`, `hostname`, `prompt_hash` and `notes` from
the top-level string members of the producer's JSON (if it is a valid object). The PyTorch
producer records a hash of the prompt's token ids, never the prompt text.

## 7. `.ttrc` recordings

All integers are little-endian (`src/core/ttrc.cpp` refuses to build on a big-endian target),
and a record's payload is the packet's 4456 bytes as laid out above.

| Offset | Size | Field |
|--------|------|-------|
| 0 | 8 | magic `TTRCFIL1` |
| 8 | 4 | `file_version` = 1 |
| 12 | 4 | `payload_size` = 4456 |
| 16 | 4 | `meta_json_len`, at most 1 MiB |
| 20 | 4 | `flags` = 0 |
| 24 | `meta_json_len` | the run manifest: one UTF-8 JSON object (`manifest_to_json`; empty strings are `null`) |

Then one record per packet, 4464 bytes each:

| Size | Field |
|------|-------|
| 4 | `record_len` = 4456 |
| 4 | CRC-32 (IEEE 802.3, zlib's `crc32`) of the payload |
| 4456 | the payload |

`TtrcReader` refuses a wrong magic, version, payload size, unknown flags or an invalid
manifest. It stops at the first truncated record, wrong `record_len` or checksum mismatch and
says where (`record 7 at byte 31272: CRC-32 mismatch`), so a damaged file is used up to its
last good record and never past it. Records of an unknown packet type are skipped and counted,
and every packet is sanitized exactly as the shared-memory reader does. `tensortrace record`
writes a file 0600 with `O_NOFOLLOW` and `O_EXCL` (`--force` replaces a regular file of the
same user) and always ends it on a whole record. The CRC detects accidental damage; it is not
an authenticity check.

## 8. Exports

`tensortrace export` writes Perfetto / Chrome Trace Event JSON, JSONL (a header line with the
manifest, then one object per packet) or CSV (RFC 4180, one row per packet); README,
"Exporting a recording", describes the Perfetto mapping. In JSON a non-finite number is
`null`, and every string is escaped: quotes, backslash, all control characters and DEL, with
each invalid UTF-8 byte replaced by U+FFFD. In CSV a text field that starts with `=`, `+`, `-`,
`@`, a tab or CR gets a leading `'`, so a spreadsheet never evaluates it.

## 9. Security model

TensorTrace is a single-host, same-user tool: it has no network code, and every channel it
uses (the ring, recordings, exports) is private to the user who runs it.

- **Other users** cannot open a ring (0600, set with `fchmod` regardless of the umask) or an
  export: outputs are created 0600 with `O_NOFOLLOW | O_EXCL` in a private directory,
  `$XDG_RUNTIME_DIR/tensortrace` when that is a directory of this user that nobody else can
  write, else a fresh `mkdtemp` directory (0700) under `$TMPDIR`. There are no fixed `/tmp`
  paths, and a symlink is never followed when a file is created.
- **Producers are untrusted input** to every reader. A reader maps the ring read-only,
  validates the header before touching a slot, checks each packet's id and epoch, sanitizes
  every field it uses (section 5), bounds every string by its field size instead of trusting a
  NUL, and passes producer strings (layer names, model ids, tags) through `display_safe`
  before they reach the terminal: C0 / C1 controls, DEL, bidi controls, line / paragraph
  separators and the BOM become `?`, and each invalid UTF-8 byte becomes U+FFFD. Recordings get the same checks plus the CRC and
  framing rules above.
- **Tests that hold this**: a corrupt-ring fuzzer and lap / restart / stale tests
  (`tests/test_ring.cpp`), `.ttrc` truncation at every byte and seeded mutation fuzzing
  (`tests/test_ttrc.cpp`), hostile packets in every TUI panel and key
  (`tests/test_tui_headless.cpp`), and every suite under AddressSanitizer + UBSan and
  ThreadSanitizer.
- **Not in scope**: authenticating a producer, encryption, and protection against a hostile
  process of the same user. Such a process can write anything into a ring the user's readers
  open; the readers then show wrong numbers but stay memory-safe.
