# TensorTrace v2 — Execution Progress Tracker

**Branch:** `feat/v2-production-upgrade` (created in P0.0 from `0742ec3`)
**Rule:** Execute tasks strictly in order (`P0.0` → `P5.3`). Mark `[x]` **only** after the task's verification command runs and passes with real output recorded below. Never skip gates or fabricate metrics.
**SHA convention:** a commit cannot contain its own hash, so each Task Execution Log row is committed with `(this commit)` and the next task's commit backfills the real SHA.

**Legend:** `[ ]` Not started · `[~]` In progress · `[x]` Verified done · `[!]` Blocked / Deferred (explain reason in Blockers table)

---

## Environment Snapshot (fill in P0.0)
- **Date:** 2026-12-21 22:04 UTC (2026-12-22 local)
- **Base Commit SHA:** `0742ec3027c5aa8967cb4962c043fe2f5405f528` (`main`, "tui updated Latency_Flame_Graph added")
- **OS / Kernel:** WSL2 Ubuntu 24.04.2 LTS — `Linux HACKJACK 6.6.87.1-microsoft-standard-WSL2 #1 SMP PREEMPT_DYNAMIC Mon Apr 21 17:08:54 UTC 2025 x86_64 GNU/Linux`; 16 cores, 7.4 GiB RAM. Repo lives on Windows `D:` (`/mnt/d`, DrvFS 9p mount **without** `metadata`, so chmod bits are not persisted there).
- **Compiler / CMake:** `g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0` (ASan/UBSan/TSan runtimes present); `cmake 3.28.3`; `GNU Make 4.3`; `git 2.43.0`. Not installed: clang, ninja, docker, nvcc/CUDA toolkit.
- **Python / Key Packages:** system `Python 3.12.3` (PEP 668 externally managed; no pip, no `venv` module, no passwordless sudo). `torch`, `transformers`, `accelerate`, `pytest`, `ruff`, `pyarrow`: **not installed** in WSL. Windows-only Conda envs on `D:\ANACONDA` are not usable from WSL. → Project venv via user-space `uv` on D: (P0.2).
- **GPU / CUDA / VRAM:** NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MiB, driver 580.88, `CUDA Version: 13.0` (visible inside WSL via `nvidia-smi`).
- **`/dev/shm` Size:** 3.7G tmpfs, 0% used.
- **Local `llama.cpp` Checkout:** none (searched `/mnt/d` top-level project dirs to depth 6, `~`, `/opt`, `/usr/local`, `/usr/include`). Approved: fetch pinned `v1.2.0` (`7b923e60af99239b876f33c192b736623ab573cf`) into `/mnt/d/tt_deps/llama.cpp` in P2.4.
- **Storage policy (user rule):** nothing on C: (97% full) or the WSL root fs. All tools/caches/temp under `/mnt/d/tt_cache` (`source /mnt/d/tt_cache/env.sh` sets `TMPDIR`, `UV_*`, `PIP_CACHE_DIR`, `XDG_*`, `HF_HOME`, `TORCH_HOME`, `CUDA_CACHE_PATH`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`), deps in `/mnt/d/tt_deps`, models in `/mnt/d/tt_models`. Free: `/mnt/d` 135G.

---

## Phase Checklist

### Phase 0 — Environment Audit, Build Fixes & CI Guardrails (`tt-phase0`)
- [x] **P0.0** Environment snapshot, clean `git status`, create branch `feat/v2-production-upgrade`
- [x] **P0.1** Fix `scripts/build.sh:20` quote (`L1`), CMake `if(LLAMA_LIB)` / remove unguarded `GGML_USE_CUDA` (`M8`), pin FTXUI commit SHA (`S3-9`), add `CMakePresets.json` & CTest (`S3-10`)
- [x] **P0.2** Create `pyproject.toml` with extras `[torch]`, `[parquet]`, `[dev]` (`S3-8`)
- [x] **P0.3** Remove `!is_cuda` → `OOMFallback` heuristic & fix `test_ring.cpp:103` (`H4`)
- [x] **P0.4** Add `.github/workflows/ci.yml` + minimal CPU `Dockerfile` (`S3-10`)
- [x] **GATE 0** `bash -n scripts/*.sh`, Release build, `ctest`, ASan+UBSan pass → tag `tt-phase0`

### Phase 1 — Protocol v2, Crash-Proof Transport, Modular TUI & Live Demo (`tt-phase1`)
- [x] **P1.1** `protocol.hpp` + `c_api.h` + refactored `hook.cpp` (seqlock, `static_assert`, `flock`, `0600`, `posix_fallocate`, `CLOCK_REALTIME`, thread-local timing stack, stride-32 attn helper) + `test_protocol_layout.cpp` (`C1`, `C2`, `H3`, `M6`, `M9`, `L5`, `L7`)
- [ ] **P1.2** `ring_reader.cpp` (`fstat`, overflow check, bounds checks, drop/corrupt tracking, epoch & `(st_dev, st_ino)` reattach, `--from-tail`, session list) (`C2`, `H2`, `M1`, `M10`)
- [ ] **P1.3** Thread-safe `device_kind_str` (`L4`), RFC-8259 JSONL escaper (`NaN`/`Inf`→`null` + metadata header, `M7`, `S3-7`), CSV exporter, safe private export dir (`L5`)
- [ ] **P1.4** Modular `session_state.cpp` (`std::deque`, dynamic topology, `uint64_t` IDs, `cmp_a` reset, rolling window drift foundation, exclusive flame totals, multi-head attn cache) + `test_session_and_export.cpp` (`M2`, `M3`, `M10`, `L3`, `L7`)
- [ ] **P1.5** Python `_ffi.py` calling `libtensortrace_hook.so` via `ctypes` (delete duplicated `_PKT`/classifier) + `test_cross_lang_contract.py` (`C1`, `C2`, `M6`)
- [ ] **P1.6** Split `tui_app.cpp` + `panels.cpp`, throttled `PostEvent` wake (~25 Hz), async-signal-safe `SIGINT`/`SIGTERM`, seeded 16-layer `demo_runner.cpp` + scripted anomalies, `run_demo.sh`, `test_tui_headless.cpp` (`H1`, `L2`, `L3`, `S3-4`)
- [ ] **GATE 1** Release + ASan/UBSan + **TSan** (burst/restart/fuzz) + cross-lang pytest + headless TUI tests pass → tag `tt-phase1`

### Phase 2 — Low-Overhead PyTorch Engine & Safe llama.cpp Bridge (`tt-phase2`)
- [ ] **P2.1** `torch_hook.py` `trace_session` context manager (`try/finally`), Fast mode (re-entrant CUDA Event stack, batched D2H/token, strided on-device stats, zero `randperm`, `kurtosis`, `ActivationSketch`, `SessionMeta`, `TokenBoundary`) (`H5`, `M3`, `M5`, `S3-3`, `S3-5`)
- [ ] **P2.2** Deep mode real 4D `[B,H,Q,K]` attention capture (`Q==K` prefill + `Q==1` decode), on-device entropy/max/sink mass, multi-head `AttnHead` packets wired to `n`/`p`, SDPA warning fallback (`H6`, `L2`, `S3-5`)
- [ ] **P2.3** `python/tensortrace/cli.py` (`run-hf` + `--synthetic-tiny`) + `tests/python/test_torch_hook.py` (RNG invariance, hook cleanup, timing order, prefill+decode attn, NaN JSONL, CUDA skipif)
- [ ] **P2.4** `include/tensortrace/ggml_bridge.h` + safe optional `src/ggml_bridge.cpp` (verify headers first; host check, `tensor_get`, strides, full-tensor strided sampling, dequant `F16`/`BF16`/`Q4_0`/`Q4_K`/`Q8_0`, allowlist `ask`, `examples/llama_cli_example.cpp` — or cleanly mark `[!]` deferred if no local llama.cpp) (`C3`, `H7`, `M8`, `S3-1`, `S3-2`)
- [ ] **GATE 2** C++/TSan/ASan + `pytest` (CPU mandatory, CUDA if present) + live PyTorch trace verified → tag `tt-phase2`

### Phase 3 — Adaptive Anomaly Engine, `.ttrc` Replay, Diff & Perfetto Export (`tt-phase3`)
- [ ] **P3.1** Online Welford/EWMA+MAD robust z-score per `(layer, phase)`, bitmask anomaly rules, true rolling-window per-token drift (`H4`, `M2`, `M4`, `S3-5`)
- [ ] **P3.2** `.ttrc` binary codec (`TTRCFIL1`, JSON manifest, IEEE CRC32) + `record` / `replay` with pause/step controls (`S3-7`)
- [ ] **P3.3** `diff` engine (latency/stats/entropy deltas + sketch SNR dB, cosine, relative L2, outlier amplification, `--fail-on-nan`, `--max-l2`, `--min-cosine` CI exit codes)
- [ ] **P3.4** Perfetto / Chrome Trace JSON exporter + optional Python `export-parquet`
- [ ] **GATE 3** `.ttrc` CRC/truncation fuzz, `diff` math accuracy test, Perfetto JSON validation, adaptive anomaly firing tests pass → tag `tt-phase3`

### Phase 4 — Unified CLI, Benchmarks, Packaging & CI (`tt-phase4`)
- [ ] **P4.1** Unified `tensortrace` CLI (`list`, `attach`, `record`, `replay`, `diff`, `export`, `demo`)
- [ ] **P4.2** `cmake --install` + `TensorTraceConfig.cmake` + editable `pip install -e .[dev]` + Docker build check (if Docker available)
- [ ] **P4.3** `benchmarks/bench_overhead.py` run on actual hardware (Baseline vs Fast vs Deep, greedy token match) (`S3-6`)
- [ ] **P4.4** Verify `.github/workflows/ci.yml` covers Release, ASan/UBSan, TSan, `bash -n`, `ruff`, `pytest`, CLI smoke test
- [ ] **GATE 4** Fresh-dir build + install + `demo → record → diff → export → replay` + real benchmark output → tag `tt-phase4`

### Phase 5 — Portfolio Polish & Showcase Readiness (`tt-phase5-portfolio`)
- [ ] **P5.1** TUI HUD polish (dark high-contrast palette, accurate footer key legend, `?` help overlay, 80×24 resize safety)
- [ ] **P5.2** Rewrite `README.md` (`L6`), add `docs/PROTOCOL.md` and `docs/PORTFOLIO_DEMO.md`
- [ ] **P5.3** Final clean audit (`git status`, executable bits, Release + ASan/UBSan + TSan + `pytest` + `ruff`) → tag `v2.0.0-portfolio`

---

## Audit Bug Closure Ledger (27 IDs + 10 §3 Gaps)

| ID | Status | Task | Evidence (Test / File:Line / Commit) |
|---|---|---|---|
| C1 | [~] | P1.1, P1.5 | P1.1 part: one C ABI for every producer, `include/tensortrace/c_api.h` (ABI v2, `struct_size` + `abi_version` checked on every struct, introspection `ttrc_api_struct_size` / `ttrc_api_field_offset` / `ttrc_constant` at `hook/hook.cpp:992-1015` for ctypes self-checks). `libtensortrace_hook.so` is built with hidden visibility: `nm -D` shows exactly 25 exported symbols, all `ttrc_*`. Python `_PKT` removal + cross-language test remain for P1.5. |
| C2 | [~] | P1.1, P1.2 | P1.1 part: the ring is created only by C++ (`hook/hook.cpp:313-395`). `tt::validate_header_fields` (`include/tensortrace/protocol.hpp:314`) checks magic/ABI/header/payload/stride/power-of-2 capacity and an overflow-checked `header + capacity*stride <= st_size` (via `ring_bytes`, `__builtin_*_overflow`) before any slot is touched. `test_protocol_layout` `[header validation]`: one-byte-short file → `Truncated`, `1<<20` capacity in a 16-slot file → `Truncated`, overflow cases detected, v1 Python payload size 4284 → `BadPayloadSize`. Reader side = P1.2. |
| C3 | [ ] | P2.4 | |
| H1 | [ ] | P1.6 | |
| H2 | [ ] | P1.2 | |
| H3 | [x] | P1.1 | Per-session SHM `/tt_<pid>_<epoch8hex>` (`TENSORTRACE_SHM_NAME` override validated by `tt::is_valid_shm_name`), created `O_CREAT\|O_EXCL` + `fchmod 0600` + `flock(LOCK_EX\|LOCK_NB)` held for the ring's life (`hook/hook.cpp:329-354`), intra-process `g_write_mutex` around every write (`:408-431`). `test_protocol_layout` `[cross-process ownership]`: second process → `TTRC_E_BUSY`; crashed producer's stale ring taken over with a new inode and epoch; a foreign SHM object with the same name is never replaced; `[fork safety]`: forked child → `TTRC_E_DETACHED`, its exit leaves the parent's ring READY; `[multi-threaded producers]`: 8 threads × 2000 → `write_head == 16000`, last 1024 ids contiguous. Green in release, asan-ubsan and tsan. |
| H4 | [~] | P0.3, P3.1 | P0.3 part done: the `!is_cuda` → `OOMFallback` heuristic is removed (`hook/hook.cpp:146-147` now documents that OOM fallback is explicit opt-in only). `tests/test_ring.cpp:100-114` replaces the buggy assertion with `norm_seen`, `norm_clean` (`AnomalyFlag::None`) and `!any_oom`. Red/green: v1 hook → 15 passed, 2 failed; fixed hook → 17 passed, 0 failed. Adaptive detector remains for P3.1. |
| H5 | [ ] | P2.1 | |
| H6 | [ ] | P2.2 | |
| H7 | [ ] | P2.4 | |
| M1 | [ ] | P1.2 | |
| M2 | [ ] | P1.4, P3.1 | |
| M3 | [~] | P1.1, P1.4, P2.1 | P1.1 foundation: thread-local timing stack (`hook/hook.cpp:439`, `ttrc_layer_begin`/`ttrc_layer_end` `:794-853`) computes inclusive and exclusive (= inclusive − Σ child inclusive) time and nesting depth; re-entrant same-name frames supported; unmatched end → `TTRC_E_UNMATCHED`, counted. `[timing stack (inclusive / exclusive)]` passes. Flame aggregation in P1.4, PyTorch in P2.1. |
| M4 | [ ] | P3.1 | Anomalies are already a `uint32_t` bitmask (`TTRC_ANOM_*`, `c_api.h:61-71`). Interim: the v1 fixed `abs_max > 6.0` rule survives only in `ttrc_layer_end` (`hook/hook.cpp:845-849`) until P3.1 (see Decisions). |
| M5 | [ ] | P2.1 | |
| M6 | [~] | P1.1, P1.5 | P1.1 part: single classifier `ttrc_classify_layer_name` (`hook/hook.cpp:855`), index parser `ttrc_layer_index_from_name` (`:899`, HF `.12.` and ggml `-12` forms) and `TTRC_SPARSITY_EPS` / `ttrc_sparsity_eps()` exported from the C library; `[layer classification and index]` covers 25 HF + ggml names (`post_attention_layernorm`, `attn_norm-5`, `kq_soft_max-5`, `Qcur-2`, `ffn_out-9`, `l_out-11`, `inp_embd`, `result_output`, …). Python switches to them in P1.5. |
| M7 | [ ] | P1.3 | |
| M8 | [~] | P0.1, P2.4 | P0.1 part done: `CMakeLists.txt:128` uses `if(LLAMA_INC AND LLAMA_LIB)` and fails with `FATAL_ERROR` when `TENSORTRACE_WITH_LLAMA=ON` finds nothing (verified: `cmake -DTENSORTRACE_WITH_LLAMA=ON -DLLAMA_CPP_DIR=/nonexistent` → exit 1 with a clear message); the unguarded global `GGML_USE_CUDA`/`WITH_CUDA` option is removed. `ggml_bridge.h` + `install()` remain for P2.4/P4.2. |
| M9 | [x] | P1.1 | `copy_attn_tile` (`hook/hook.cpp:174`) copies row by row with the caller's `row_stride` (`row_stride < cols` → `TTRC_E_INVAL`); tiles > 32 are downsampled with rows sampled evenly (first and last kept), sink column 0 kept exactly and 31 NaN-propagating max-pooled bins, `TTRC_FLAG_ATTN_DOWNSAMPLED`, source dims in `aux_u64`. `[attention tile copy (M9)]`: 2×2 tile with stride 7 never reads padding; 4×40 tile with stride 48 (poisoned padding) → exact sink column + bins, no poison; 64 rows → 32 sampled. |
| M10 | [ ] | P1.2, P1.4 | |
| L1 | [x] | P0.1 | `scripts/build.sh` rewritten as a quoted, `set -euo pipefail` preset wrapper (unterminated quote gone); `bash -n scripts/*.sh` → OK; `./scripts/build.sh --preset release` → exit 0, unknown option → exit 2. Commit: P0.1 row below. |
| L2 | [ ] | P1.6, P2.2 | |
| L3 | [ ] | P1.4, P1.6 | |
| L4 | [ ] | P1.3 | |
| L5 | [~] | P1.1, P1.3 | P1.1 part: rings are created with mode `0600` (`O_EXCL` create + `fchmod`, `hook/hook.cpp:329,353`); `[session + publish round trip]` asserts `st_mode & 0777 == 0600` on the real `/dev/shm` tmpfs. Private export dir = P1.3. |
| L6 | [ ] | P5.2 | |
| L7 | [~] | P1.1, P1.4 | P1.1 part: every packet carries `t_mono_ns` (`CLOCK_MONOTONIC`, ordering/deltas) and `t_real_ns` (`CLOCK_REALTIME`, wall clock) stamped in `stamp()` (`hook/hook.cpp:157`); the header also records both creation clocks. The test checks both are plausible. Display in P1.4/P1.6. |
| S3-1 | [ ] | P2.4 | |
| S3-2 | [ ] | P2.4 | |
| S3-3 | [ ] | P2.1 | |
| S3-4 | [ ] | P1.6 | |
| S3-5 | [ ] | P2.1, P2.2, P3.1 | |
| S3-6 | [ ] | P4.3 | |
| S3-7 | [ ] | P1.3, P3.2 | |
| S3-8 | [x] | P0.2 | `pyproject.toml:18-29` extras `[torch]` (`torch>=2.14.1,<3`, `transformers>=5.27.1,<6`, `accelerate>=1.16.0,<2`), `[parquet]` (`pyarrow>=27.0.0,<28`), `[dev]` (`pytest>=9.2.0,<10`, `ruff>=0.17.8,<0.18`); every lower bound is the version installed and verified in `.venv`. `uv pip install -e ".[torch,parquet,dev]"` → built `tensortrace==2.0.0`, kept `torch 2.14.1+cu130`; `tests/python/test_package.py` 2 passed. Commit: P0.2 row below. |
| S3-9 | [x] | P0.1 | FTXUI pinned to commit `cdf28903a7781f97ba94d30b79c3a4b0c97ccce7` (tag v5.0.0, resolved from local cache + `git ls-remote`) at `CMakeLists.txt:59,88` with `GIT_SHALLOW FALSE`; an optional pre-fetched checkout is verified against the SHA (`git rev-parse HEAD`) or configure aborts. Commit: P0.1 row below. |
| S3-10 | [~] | P0.4, P4.4 | P0.1 part: `CMakePresets.json` (`debug`, `release`, `asan-ubsan`, `tsan`; configure/build/test presets), `cmake_minimum_required(VERSION 3.20)`, `enable_testing()` + `add_test(test_ring)` (`CMakeLists.txt:1,145,152`); `ctest --preset release` → 1/1 passed. P0.4 part: `.github/workflows/ci.yml` (jobs `cpp` matrix `release`/`asan-ubsan`/`tsan` at `:23`, sanitizer ASLR sysctl `:36`, `lint` = `bash -n` + `ruff check .` `:53-67`, `python` = hook build + CPU torch + `pytest -q` `:94`), parsed with PyYAML and each job's commands run locally green. Multi-stage CPU `Dockerfile` + `.dockerignore` written but **not built** (no Docker locally). TSan tests go through `tensortrace_add_test` with `setarch -R` (`CMakeLists.txt:150-169`): `ctest --preset tsan` → `Test command: /usr/bin/setarch "-R" …/test_ring`, 17/17. CLI smoke step is added in P4.4. |

---

## Overhead Benchmark Results (populate ONLY from real runs in P4.3)

| Backend / Model | Mode | tok/s | Overhead % | TTFT (ms) | ITL p50/p95/p99 (ms) | Peak VRAM / RSS | Greedy Match |
|---|---|---|---|---|---|---|---|
| Pending run | Baseline | — | 0.0% | — | — | — | — |
| Pending run | Fast | — | — | — | — | — | — |
| Pending run | Deep | — | — | — | — | — | — |

---

## Task Execution Log

| Timestamp (UTC) | Task / Gate | Commit SHA | Commands Run | Result Summary |
|---|---|---|---|---|
| 2026-12-21 22:04 | P0.0 | `e845cad` | `git status --short --branch`; `git log -n 10 --oneline`; WSL: `uname -a`, `g++ --version`, `cmake --version`, `python3 --version`, module probes, `df -h /dev/shm / /mnt/d`, `nvidia-smi`, llama.cpp search; `git switch -c feat/v2-production-upgrade`; added `.gitattributes`; `git add --renormalize .` | Base `0742ec3` clean except the expected untracked `PLAN.md`/`PROGRESS.md`. Snapshot recorded above. Branch created. `.gitattributes` (`eol=lf`) added and the index renormalized; `.gitignore` extended (venv, caches, traces, weights, `CMakeUserPresets.json`). |
| 2026-12-21 22:10 | P0.1 | `cf7dab6` | pinned FTXUI checkout: `git fetch --depth 1 origin cdf28903…` into `/mnt/d/tt_cache/fc/ftxui-src`; `cmake --preset release`; `cmake --build --preset release -j 16`; `ctest --preset release`; `bash -n scripts/*.sh`; `./scripts/build.sh --preset release`; `./scripts/build.sh --bogus`; `cmake -S . -B $TMPDIR/llama-check -DTENSORTRACE_WITH_LLAMA=ON -DLLAMA_CPP_DIR=/nonexistent`; `git update-index --chmod=+x scripts/*.sh` | Configure used the pre-fetched pinned FTXUI (SHA verified). First build with `-Wall -Wextra -Wpedantic -Werror` failed on a real v1 defect: `demo_runner.cpp:38` ignored its `mean` argument → fixed by warping the generated ramp so the sample mean honours it (no warning suppressed). Rebuild: all 7 targets built, 0 warnings. `ctest`: 1/1 passed (`test_ring` 15 passed 0 failed). `bash -n` OK ×3. `build.sh` exit 0; unknown option exit 2. llama misconfig → `CMake Error … not found under LLAMA_CPP_DIR='/nonexistent'`, exit 1. FTXUI includes are `-isystem`. `run_demo.sh` now uses the `tensortrace_demo` CMake target instead of compiling into `/tmp`. Scripts are mode 100755 in the index. |
| 2026-12-21 22:31 | P0.2 | `a03b34b` | uv 0.14.0 tarball + `.sha256` → `sha256sum` match (`5ef09943…216b9`), unpacked to `/mnt/d/tt_cache/uv_bin`; `uv venv --python /usr/bin/python3.12 .venv`; `uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu130 "torch==2.14.1+cu130"`; CUDA smoke script (bf16 matmul vs fp32 CPU + CUDA events); `uv pip install … transformers accelerate pyarrow pytest ruff` (bounds as in `pyproject.toml`); `uv pip install -e ".[torch,parquet,dev]"`; `.venv/bin/python -m pytest -q`; `.venv/bin/ruff check .`; `.venv/bin/ruff format --check python tests/python`. Side checks: `cmake --preset asan-ubsan/tsan` + build + `ctest` | venv on DrvFS works (CPython 3.12.3). torch install: 29 pkgs, 604 s, `torch==2.14.1+cu130`. Smoke: `cuda available: True`, `NVIDIA GeForce RTX 4050 Laptop GPU`, 6140 MiB, sm_89, cuDNN 92400, bf16 2048³ matmul rel. max err 2.165e-03 vs fp32 CPU. Libs resolved exactly to the verified pins: transformers 5.27.1, accelerate 1.16.0, pyarrow 27.0.0, pytest 9.2.0, ruff 0.17.8 (+ numpy 2.5.5, safetensors 0.8.0, tokenizers 0.23.3, huggingface-hub 2.8.0). Editable install OK, torch untouched. pytest: 2 passed. ruff: all checks passed; format: clean. Side checks: asan-ubsan build + ctest 1/1 passed; tsan build OK but `test_ring` aborts with `FATAL: ThreadSanitizer: unexpected memory mapping` (kernel ASLR entropy vs GCC 13 TSan runtime, not a race), passes 15/15 under `setarch -R` → launcher fix scheduled in P0.4. |
| 2026-12-21 22:33 | P0.3 | `cd9d5d9` | edit `hook/hook.cpp` + `tests/test_ring.cpp:103`; `cmake --build --preset release -j 16`; `./build/release/bin/test_ring`; red check: `git show HEAD:hook/hook.cpp > hook/hook.cpp` → rebuild → `test_ring` → restore fix; `ctest --preset release` | Fixed: `=== 17 passed  0 failed ===` (new: "CPU LayerNorm packet published", "normal CPU LayerNorm carries AnomalyFlag::None", "OOMFallback never inferred from the CPU device"). With the v1 hook: `FAIL normal CPU LayerNorm carries AnomalyFlag::None`, `FAIL OOMFallback never inferred from the CPU device`, `=== 15 passed  2 failed ===`, exit 1. So the replacement assertions detect H4. `ctest`: 1/1 passed. This is the only intentionally replaced assertion (PLAN rule 3). |
| 2026-12-21 22:34 | P0.4 | `0f51dbb` | `git ls-remote --tags` for `actions/checkout`, `actions/setup-python` (latest majors v7) and `curl https://download.pytorch.org/whl/cpu/torch/` (`torch-2.14.1+cpu-cp312` x86_64 present) before writing `ci.yml`; `cmake --preset tsan` + build + `ctest --preset tsan -V`; PyYAML parse of `ci.yml`; local run of the `lint` job (`bash -n scripts/*.sh`, `ruff check .`, `ruff format --check python tests/python`) and the `python` job (`cmake --build --preset release --target tensortrace_hook`, `TENSORTRACE_LIB=…/build/release/lib/libtensortrace_hook.so pytest -q`); `command -v docker` | TSan via launcher: `1: Test command: /usr/bin/setarch "-R" "…/build/tsan/bin/test_ring"`, `=== 17 passed  0 failed ===`, `100% tests passed`. YAML: jobs `['cpp', 'lint', 'python']`, matrix `['release', 'asan-ubsan', 'tsan']`, triggers push/pull_request/workflow_dispatch. Lint job: `ok` ×3, `All checks passed!`, `2 files already formatted`. Python job: hook built, `2 passed`. All three presets named in CI exist as configure+test presets. Docker: not installed → Dockerfile not built (see Decisions). GitHub Actions: not run (nothing pushed). |
| 2026-12-21 22:36 | GATE 0 | `44fca2a` (tag `tt-phase0`) | `bash -n scripts/*.sh`; for `release`, `asan-ubsan`, `tsan`: `cmake --preset $p` + `cmake --build --preset $p --clean-first -j 16` + `ctest --preset $p --output-on-failure`; `TENSORTRACE_LIB=…/build/release/lib/libtensortrace_hook.so .venv/bin/python -m pytest -q`; `.venv/bin/ruff check .`; `.venv/bin/ruff format --check python tests/python` | `bash -n`: ok ×3. Clean rebuilds: release / asan-ubsan / tsan each `build exit=0, warnings=0, errors=0` under `-Wall -Wextra -Wpedantic -Werror`. ctest: `1/1 Test #1: test_ring … Passed` and `100% tests passed` in all three presets (17 checks each). pytest `2 passed`. ruff `All checks passed!`, format clean. **Gate 0 passed.** |
| 2026-12-21 22:59 | P1.1 | (this commit) | for `release`, `asan-ubsan`, `tsan`: `cmake --preset $p`, `cmake --build --preset $p -j16`, `ctest --preset $p`, then direct runs of `build/$p/bin/test_ring` and `build/$p/bin/test_protocol_layout` (TSan under `setarch -R`); `nm -D --defined-only build/release/lib/libtensortrace_hook.so`; `timeout -s INT 3 build/release/bin/tensortrace_demo`; `ls /dev/shm` after every run | New `include/tensortrace/protocol.hpp` (wire format v2, 4456-B payload with every offset `static_assert`ed, exact seqlock writer/reader, overflow-checked header validation) and `c_api.h` (ABI v2). `hook/hook.cpp` rewritten as the v2 producer. All three presets build with 0 warnings under `-Wall -Wextra -Wpedantic -Werror`. ctest: 2/2 passed in each preset. `test_protocol_layout`: `=== 175 passed  0 failed ===` in release, asan-ubsan and tsan (ENOSPC child: `open rc=-28 … leftover=0`). `test_ring` ported to v2 with every v1 check kept: `=== 17 passed  0 failed ===` in all three. 25 exported symbols, all `ttrc_*`. Demo: SIGINT → `stopped`, ring unlinked. No `/dev/shm/tt_*` left behind. |

---

## Blockers, Deferrals & Decisions Log

| Date | Item | Decision / Reason | Follow-up Required |
|---|---|---|---|
| 2026-12-22 | Python env | WSL has no pip/venv and sudo needs a password; user chose user-space `uv` v0.14.0 on D:, venv at `.venv` (copy link mode), all caches under `/mnt/d/tt_cache`. | Done in P0.2 |
| 2026-12-22 | PyTorch build | `torch==2.14.1+cu130` from the PyTorch cu130 index: exact match for driver CUDA 13.0 (PyPI default 2.16.0 targets CUDA 13.2). | Smoke-test CUDA in P0.2 |
| 2026-12-22 | llama.cpp | Approved pinned `v1.2.0` (`7b923e60af99…`), CPU-only build in `/mnt/d/tt_deps/llama.cpp`, plus `Qwen/Qwen2.5-0.5B-Instruct-GGUF` `q4_k_m` (491 MB). GPU-offload runtime cannot be tested (no nvcc). | P2.4 |
| 2026-12-22 | HF model | Approved `Qwen/Qwen2.5-0.5B-Instruct` (ungated, Apache-2.0, ~988 MB bf16) for live trace + P4.3 benchmarks; CI/pytest stay on the offline synthetic tiny model. | P2.3 / P4.3 |
| 2026-12-22 | Docker / remote CI | Docker is not installed and nothing is pushed: the Dockerfile and `ci.yml` are written and checked statically/locally only; the Docker build check and GitHub Actions run are recorded as not executed. | User can run them later |
| 2026-12-22 | FetchContent sharing (user tweak 2) | A literally shared `FETCHCONTENT_BASE_DIR` would also share `ftxui-build/` between presets, so Release/ASan/TSan objects would clobber each other. Instead, one pinned checkout at `/mnt/d/tt_cache/fc/ftxui-src` (exported as `TENSORTRACE_FTXUI_SOURCE_DIR` by `env.sh`) feeds `FETCHCONTENT_SOURCE_DIR_FTXUI` after a SHA check. FTXUI is downloaded once, and each preset keeps its own binary dir. Without the variable (CI), FetchContent clones the pinned SHA. | — |
| 2026-12-22 | Python on DrvFS | The venv lives on 9p DrvFS (`/mnt/d`, user storage rule), so `import torch` takes ≈18 s per process (measured twice: 17.8 s / 18.0 s; `cuda.init` 0.1 s). It is a one-time cost per process and never falls inside timed regions. The uv download cache (`/mnt/d/tt_cache/uv`) is kept until P5.3 so the venv can be rebuilt offline. | Revisit at P5.3 |
| 2026-12-22 | Legacy `scripts/torch_hook.py` | It fails 26 lint rules under the new ruff config and is scheduled for `git rm` in P1.5 (audit C1), so `pyproject.toml:44` excludes only that file until then rather than relaxing any rule. | Remove exclusion in P1.5 |
| 2026-12-22 | Approved downloads (done, verified) | llama.cpp `v1.2.0` shallow clone → `/mnt/d/tt_deps/llama.cpp`, `HEAD = 7b923e60af99239b876f33c192b736623ab573cf` ("bump version to 1.2.0", 2026-12-16). GGUF `qwen2.5-0.5b-instruct-q4_k_m.gguf` → `/mnt/d/tt_models/qwen2.5-0.5b-instruct-gguf/`, 491,400,032 B, sha256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` = HF LFS oid (repo rev `9217f5db79a29953eb74d5343926648285ec7e67`). `Qwen/Qwen2.5-0.5B-Instruct` rev `7ae557604adf67be50417f59c2c2f167def9a775` → `HF_HOME=/mnt/d/tt_cache/hf` (config, generation_config, tokenizer ×3, merges, `model.safetensors` 988,097,824 B), all 7 files size- and LFS-sha256-verified. | Used in P2.3, P2.4, P4.3 |
| 2026-12-22 | Line endings | Global `core.autocrlf=true` + DrvFS: added `.gitattributes` (`* text=auto eol=lf`) and ran `git add --renormalize .`; `PLAN.md`/`PROGRESS.md` stored as LF. | — |
| 2026-12-22 | Interim outlier rule (M4) | P1.1 keeps the v1 fixed `abs_max > 6.0 → TTRC_ANOM_ABSMAX_Z` rule only inside `ttrc_layer_end` (`hook/hook.cpp:845-849`), never on the raw `ttrc_publish_*` path, so the ported `test_ring` check "OutlierMax flagged when max > 6.0" keeps its v1 meaning. P3.1 removes the rule and replaces that assertion with the adaptive-detector spike test, documented there as the M4-mandated replacement. | P3.1 |
| 2026-12-22 | v1 TUI between P1.1 and P1.6 | `src/tui_app.cpp` still reads the v1 `/tensortrace` layout through `include/shm_protocol.hpp`. It builds, but shows no data from v2 producers until P1.6 moves it onto `ShmReader` and deletes the v1 header. | P1.6 |
| 2026-12-22 | Interim demo port | `scripts/demo_runner.cpp` got a minimal v2 port (same layers, timings and scripted events; the layer-7/token-12 CPU fallback is now flagged explicitly with `TTRC_ANOM_OOM_FALLBACK`, since v2 never infers it). It also gained a `sig_atomic_t` stop flag so SIGINT/SIGTERM close and unlink the ring instead of leaving 4.5 MB in `/dev/shm`. The seeded 16-layer simulator is P1.6. | P1.6 |
| 2026-12-22 | Producer ownership semantics | Only a segment with TensorTrace magic and no `flock` holder (crashed producer) is replaced, and the replacement gets a new inode and epoch; any other object with the name gives `TTRC_E_BUSY`. A forked child is permanently detached (`TTRC_E_DETACHED`): `flock` is shared across `fork`, so a child writing the parent's ring would break the single-writer rule. A child that wants its own trace must `exec`. | — |
