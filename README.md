# TensorTrace

TensorTrace shows what a transformer does inside, layer by layer, while it generates. It hooks a
PyTorch / Hugging Face model or a llama.cpp model without changing the model's code, streams
per-layer statistics, timings, attention tiles and anomaly flags through a shared-memory ring,
and draws them live in a six-panel terminal UI. A run can be recorded, replayed, compared with
another run (a bf16 reference against a quantized build, with SNR / cosine / relative-L2 gates
for CI) and exported to Perfetto.

![TensorTrace's terminal UI during the demo: six live panels, the attention heads, the flame graph zoomed in, the anomaly list and the key help](docs/media/tensortrace-demo.gif)

<sub>`tensortrace demo` in a 120×36 terminal, following the 20-second tour in
`docs/PORTFOLIO_DEMO.md`: the attention heads (`3`, `n`), the flame graph's scope and zoom
(`6`, `s`, `f`), the anomalies (`5`), the key help (`?`) and a clean exit (`q`). A script
pressed the keys at the tour's timings, and [agg](https://github.com/asciinema/agg) 1.9.0
rendered the recording.</sub>

```
╭ TOPOLOGY  83 layers · 85 node… ──╮╭ STREAM  8.1k packets · live ─────────────────────────────────────────────────────╮
│ ▾ model                          ││      ID TIME         TYPE P  TOKEN LAYER / DETAIL               LATENCY FLAGS    │
│   • embed_tokens        54.8 us  ││    8086 18:27:39.397 TOKN D     48 token 48 · 1 tok             5.75 ms          │
│   ▾ layers                       ││    8085 18:27:39.397 STAT D     48 lm_head                      53.7 us          │
│     ▾ 0                327.0 us  ││    8084 18:27:39.397 SKCH D     48 lm_head ×256                       -          │
│       • input_layernorm 53.6 us  ││    8083 18:27:39.397 STAT D     48 model.norm                   52.8 us          │
│       • self_attn       76.6 us  ││    8082 18:27:39.397 STAT D     48 model.layers.15             334.2 us          │
│       • post_attention… 53.5 us  ││    8081 18:27:39.397 SKCH D     48 model.layers.15 ×256               -          │
│       • mlp             68.3 us  ││    8080 18:27:39.397 STAT D     48 model.layers.15.mlp          57.9 us          │
│     ▾ 1                305.4 us  ││    8079 18:27:39.397 STAT D     48 …5.post_attention_layernorm  70.0 us          │
│       • input_layernorm 52.0 us  ││    8078 18:27:39.397 STAT D     48 model.layers.15.self_attn    73.6 us          │
╰──────────────────────────────────╯╰──────────────────────────────────────────────────────────────────────────────────╯
╭ ATTENTION  model.layers.9.self_attn ───────────────────────────────╮╭ METRICS  follows cursor / bottleneck ──────────╮
│ head 0/16 (4 traced) · live                                        ││ model.layers.9.self_attn                       │
│ prefill t0 · q28×k28              decode t48 · q1×k76 ↓1×32        ││ attention · cpu · bf16 · 1×1×2048 · #9 · 16 he…│
│ q0 ▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀   0.16 █                           ││ token 48 decode · 1 call                       │
│ q3 ▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀        █                           ││ mean  0.0045   std   0.5068   rms   0.5068     │
│ q7 ▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀        █                           ││ min   -2.0087  max   1.6470   |x|mx 2.0087     │
│q10 ▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀        █                           ││ sparsity ▱▱▱▱▱▱▱▱   0.0%   nan 0  inf 0        │
│q14 ▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀        █                          ▂││ kurtosis 0.029 excess                          │
│q17 ▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀        █                         ▃█││ attention H 2.884  max 0.674  sink 0.042       │
│q21 ▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀        █                     ▂▂▆███││ latency  incl 89.4 us  flame 89.4 us           │
│q24 ▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀        █           ▁▁▁▁▁▂▂▄▆███████││ drift W=16  t33-48 vs t17-32                   │
│ H 3.33  max 15.5%  sink 15.5%  ■ sink col 0                        ││ rms      -0.0007 ▼    |x|max   +0.294 ▲        │
╰────────────────────────────────────────────────────────────────────╯╰────────────────────────────────────────────────╯
╭ ANOMALIES  7 total ──────────────────────────────────────╮╭ FLAME  window 16 tok · s: scope ─────────────────────────╮
│ ✖    t38 INF          lm_head                       inf 2││ ….9.input_layernorm ███████████████████    1.7%   1.55 ms│
│ ✖    t38 INF          lm_head                       inf 2││ …layers.4.self_attn ██████████████████▉    1.7%   1.55 ms│
│ ▲    t30 LATENCY      model.layers.9.mlp          69.7 us││ …layers.9.self_attn █████████████████▊     1.6%   1.46 ms│
│ ▲    t22 SINK         …ayers.3.self_attn          H 1.982││ …ayers.10.self_attn ████████████████▌      1.5%   1.35 ms│
│ ▲    t22 ENTROPY,SINK …ayers.3.self_attn    H 0.53 (3.00)││ …layers.2.self_attn ████████████████▏      1.5%   1.32 ms│
│ ▲    t14 OUTLIER      …del.layers.11.mlp  |x| 48.00 ×14.1││ …layers.3.self_attn ████████████████▏      1.5%   1.31 ms│
│ ✖     t6 NAN          model.layers.7.mlp            nan 3││ …layers.1.self_attn ████████████████       1.5%   1.30 ms│
│                                                          ││ …ayers.13.self_attn ████████████████       1.5%   1.30 ms│
│                                                          ││ …layers.5.self_attn ███████████████▊       1.4%   1.29 ms│
│                                                          ││ …layers.8.self_attn ███████████████▊       1.4%   1.28 ms│
│                                                          ││ total 89.19 ms · 83 layers · exclusive time, nothing cou…│
╰──────────────────────────────────────────────────────────╯╰──────────────────────────────────────────────────────────╯
 j/k move · Space fold · Enter select · +/- all · n/p head · Tab panel · f zoom · c compare · … · ? help · q quit
 ● ATTACHED /tt_tuitest_3788_1 │ tensortrace-demo/sim-16L bf16 │ tok 48 │ 1.6k pkt/s │ read 8.1k drop 0 corrupt 0
```

<sub>The TUI at 120×40 on the seeded demo producer's packets: a frame rendered offscreen by the
test suite (`TT_TUI_DUMP=DIR ctest --preset release -R test_tui_headless`).</sub>

## What works, and how it was checked

| Part | What it does | Status |
|------|--------------|--------|
| PyTorch / Hugging Face producer | `trace_session(model, mode="fast" \| "deep")` and `tensortrace-py run-hf`: per-layer statistics and timings (CUDA events or the CPU clock), the real attention weights of eager-attention models, activation sketches | Verified on CPU and on CUDA (RTX 4050 Laptop GPU, torch 2.14.1+cu130, transformers 5.27.1) with Qwen2.5-0.5B-Instruct and a synthetic Qwen2 model; traced greedy generation is token-identical to an untraced run |
| llama.cpp / ggml producer | A `cb_eval` callback with a tensor-name allowlist: strided sampling of whole tensors, F16 / BF16 / quantized dequantization, attention metrics and tiles | Built and tested against llama.cpp v1.2.0 (`7b923e6`) on its CPU backend, including a traced Qwen2.5-0.5B-Instruct Q4_K_M run. **GPU offload has not been run**: no CUDA build of llama.cpp was available |
| C ABI | `libtensortrace_hook.so` (`include/tensortrace/c_api.h`): any language can publish packets | Every producer above uses it; the Python binding checks its layouts at import |
| Demo producer | `tensortrace_demo`: a seeded 16-layer prefill + decode simulator with scripted NaN / outlier / sink / latency / Inf anomalies; no GPU or model | Verified |
| Live TUI | Six panels (topology, packet stream, attention heatmap, metrics, anomalies, flame graph) at ~25 Hz: all six from 110×32, one at a time down to 60×16 | Offscreen renders at 60×16 to 200×60, every key, and the binary in a pty |
| Record, replay, diff, export | `.ttrc` recordings (CRC-32 per packet), replay into the TUI, per-layer diffs with CI gates, Perfetto / JSONL / CSV / Parquet exports | Verified end to end; damaged recordings fuzzed byte by byte |
| Install | `cmake --install`, a CMake package (`find_package(TensorTrace)`), an editable Python package | Verified (a consumer project is built and run against the installed package) |
| Docker image | `Dockerfile`: release build + `ctest`, demo as the default command | **Not built on the development machine** (no Docker); the CI `docker` job builds it, runs `ctest` in it and runs its binaries |
| CI | `.github/workflows/ci.yml`: every preset, sanitizers, llama.cpp, lint, pytest, Docker | Runs on GitHub Actions for pushes to `main` and `feat/**` and for pull requests; each job's commands were also run locally |

## Quick start: the demo, no GPU or model

Needs Linux, CMake 3.20 or newer, a C++17 compiler and git (tested on Ubuntu 24.04 under WSL2
with GCC 13.3; no other compiler was tried). The first configure fetches FTXUI v5.0.0.

```bash
git clone https://github.com/KaustubhSingh01/TensorTrace && cd TensorTrace
./scripts/build.sh                       # the release preset, into build/release
./build/release/bin/tensortrace demo     # q quits, ? lists every key
```

`./scripts/run_tests.sh` checks the shell scripts and runs `ctest --preset release` (11 suites).
`docs/PORTFOLIO_DEMO.md` walks through the demo, a recording, a diff and a Perfetto trace, and
how to capture them as a terminal GIF and a screenshot.

## Quick start: a PyTorch / Hugging Face model

The Python package (a ctypes binding, the PyTorch tracer and the `tensortrace-py` command) loads
`build/release/lib/libtensortrace_hook.so` in an editable install, or the library that
`TENSORTRACE_LIB` names. Python 3.10 or newer (tested with 3.12.3):

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e ".[torch]"   # install a CUDA torch first if you want one

# terminal 1: a seeded synthetic tiny Qwen2 model (no download); the ring stays open 60 s afterwards
.venv/bin/tensortrace-py run-hf --synthetic-tiny --device cpu --mode deep --session /tt_tiny --hold 60
# terminal 2
./build/release/bin/tensortrace --session /tt_tiny
```

In your own code:

```python
from tensortrace.torch_hook import trace_session

with trace_session(model, mode="fast") as tracer:  # or mode="deep"
    model.generate(**inputs, max_new_tokens=32)
print(tracer.summary())
```

Fast mode hooks the transformer blocks, the norms and `lm_head`. On CUDA it times every hooked
call with CUDA events, and on CPU with `perf_counter_ns`. Each output is sampled with a
deterministic stride (at most 65,536 values, no RNG, never a full-size copy). All statistics for
a step are computed on the device in a few batched reductions (one per output-size class), with
one device-to-host copy and one stream sync per step. Deep mode also hooks the attention and MLP
modules and publishes activation sketches. For a model loaded with
`attn_implementation="eager"` it captures the real `[batch, heads, queries, keys]` attention of
prefill and decode steps: per head, the entropy, the largest weight and the sink mass are
computed exactly on the device, and the first `max_heads` heads (default 4) are published as
32 × 32 tiles, which the TUI's `n` / `p` keys flip through. An SDPA or FlashAttention model
returns no weights: it gets a single warning and no attention data. Every hook is removed when
the `with` block exits, even if the block or the model raises, and the torch RNG state is left
exactly as it was.

`tensortrace-py run-hf` (also `python -m tensortrace`) loads a model by Hugging Face id or local
directory, traces one `generate()` call into a ring and prints the generated text:

```bash
# deep mode loads the model with eager attention so the real attention weights can be captured
.venv/bin/tensortrace-py run-hf --model Qwen/Qwen2.5-0.5B-Instruct --mode deep --max-new-tokens 16 \
    --prompt "Explain attention in two sentences." --session /tt_qwen
```

Deep mode refuses a prompt longer than `--max-prompt-tokens` (default 128) instead of
truncating it. `--local-files-only` and `--revision` run a downloaded snapshot offline, and
`--json` prints a summary on stdout (tokens/s, steps, packets, syncs, device-to-host copies).
The session manifest records the backend, dtype, device, timing source, seed and a hash of the
prompt's token ids, not the prompt text. Exit codes: 0 done, 1 the model failed to load or
tracing failed, 2 bad arguments, 130 / 143 / 129 after SIGINT / SIGTERM / SIGHUP; hooks are
removed and the ring is closed on each of these paths.

## Quick start: a llama.cpp model

The bridge is optional and needs a llama.cpp checkout built with CMake. Verified with v1.2.0 on
the CPU backend, built as CI builds it:

```bash
git clone --depth 1 --branch v1.2.0 https://github.com/ggml-org/llama.cpp ../llama.cpp
cmake -S ../llama.cpp -B ../llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF -DGGML_CPU_ALL_VARIANTS=OFF \
    -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build ../llama.cpp/build -j "$(nproc)"

./scripts/build.sh --preset llama --with-llama ../llama.cpp      # -> build/llama
./build/llama/bin/llama_cli_example -m model.gguf --mode deep --session tt_llama --hold 30
./build/release/bin/tensortrace --session tt_llama                # in a second terminal
```

In your own program, create a tracer and set `cb_eval` before the context is created
(`include/tensortrace/ggml_bridge.h`, `examples/llama_cli_example.cpp`):

```c
ttrc_ggml_tracer* tr = NULL;
ttrc_ggml_tracer_create(NULL, &tr);           /* allowlist: TTRC_GGML_ALLOW_FAST */
cparams.cb_eval = ttrc_ggml_eval_callback;
cparams.cb_eval_user_data = tr;
/* around every llama_process() call: */
ttrc_ggml_step_begin(tr, token_index, TTRC_PHASE_DECODE, n_past, n_tokens);
llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
ttrc_ggml_step_end(tr);
```

## The `tensortrace` command

| Command | What it does |
|---------|--------------|
| `tensortrace [attach] [--session NAME]` | The six-panel TUI on a live session (the newest one, or NAME); the default command |
| `tensortrace list [--json]` | The sessions in shared memory: live, stale (its producer died), closing, starting or invalid |
| `tensortrace demo [--headless]` | The seeded demo producer and the TUI in one command; `--headless` runs only the producer |
| `tensortrace record -o FILE` | Records a live session to a `.ttrc` file |
| `tensortrace replay FILE` | Plays a recording into the TUI |
| `tensortrace diff A B` | Compares two recordings, with regression gates for CI |
| `tensortrace export FILE` | Converts a recording to Perfetto JSON, JSONL or CSV |
| `tensortrace help [COMMAND]` | Help; every command also takes `--help` |

Exit codes: 0 success (q in the TUI), 1 a runtime failure (no terminal, an unreadable or damaged
file, a failed gate, a demo producer that failed), 2 invalid arguments, 128 + N after signal N.
`tensortrace demo` starts `tensortrace_demo` (installed next to `tensortrace`) on
`/tt_demo_<pid>` and, when the TUI exits (q, Ctrl+C, SIGTERM, SIGHUP), stops it and removes its
ring; if `tensortrace` itself is killed, the kernel sends the producer SIGTERM and it closes and
removes its ring. `--headless` runs the producer alone in the foreground, on `--name` or the
producer's own `/tt_<pid>_<epoch>` name (printed at start), so it can be recorded from a second
terminal.

### Recording and replaying a session

`tensortrace record` copies every packet of a live session into a `.ttrc` file (created 0600,
never through a symlink); `tensortrace replay` plays it back into the same six panels:

```bash
# terminal 1: waits for the session, then records until its producer closes it (or Ctrl+C)
./build/release/bin/tensortrace record --session /tt_demo -o run.ttrc
# terminal 2: two seeded requests, no TUI
./build/release/bin/tensortrace demo --headless --name /tt_demo --requests 2

# replay at the recorded pace; --speed 0 plays as fast as possible, --paused starts paused
./build/release/bin/tensortrace replay run.ttrc
```

A `.ttrc` file is a 24-byte header, the run manifest as JSON (model, backend, dtype, device,
host, session, seed, ...), then one record per packet: its length, its CRC-32 and the 4456-byte
packet (`docs/PROTOCOL.md`). The reader refuses a wrong magic, version, packet size, flags or
manifest, and stops at the first truncated record or checksum mismatch: the replay shows
everything before it and names the damaged record. Idle gaps longer than a second are shortened
to one second, and the anomaly detector judges the replay again with the same options as the
live TUI.

`record` stops when the producer closes its session, dies or restarts, after `--duration` or
`--max-packets`, or on Ctrl+C / SIGTERM / SIGHUP, and always ends the file on a whole record;
`--json` prints a summary (packets, bytes, dropped, corrupt, why it stopped). It exits 0 once
the recording is written (also after Ctrl+C), 1 when the file cannot be written, 2 for bad
arguments. `replay` exits like the live TUI (0 after `q`, 128 + the signal number), 1 when the
file cannot be read or there is no terminal, 2 for bad arguments.

### Comparing two runs

`tensortrace diff` compares two recordings of the same prompt and seed, typically a reference
(A) and a quantized or lower-precision candidate (B):

```bash
# a per-layer report
./build/release/bin/tensortrace diff bf16.ttrc q4.ttrc

# a regression gate for CI: exit 1 when a layer drifts too far or B has a NaN / Inf
./build/release/bin/tensortrace diff bf16.ttrc q4.ttrc --format json \
    --fail-on-nan --max-l2 0.05 --min-cosine 0.999
```

Packets are aligned by phase, token index and layer name (in order when a layer runs twice in
one step). Per layer the report gives B − A for the inclusive time, mean, rms, \|x\| max,
sparsity and attention entropy. Over the activation sketches, fixed-stride samples of the same
tensor (PyTorch deep mode, the ggml bridge's `sketch_values`, the demo), it computes these
metrics exactly, summed in double precision with e = b − a:

| Metric | Definition |
|--------|------------|
| SNR (dB) | 10 · log10(Σa² / Σe²); +inf when the values are identical |
| cosine | Σab / √(Σa² · Σb²) |
| relative L2 | √(Σe² / Σa²) |
| max abs diff | max \|e\| |
| outlier amplification | max \|b\| / max \|a\| |

A value that is finite in one run only counts as an unbounded error (relative L2 +inf, cosine
undefined). `--max-l2` and `--min-cosine` judge each layer's pooled value and also fail when no
sketch was compared, so a run recorded without sketches cannot pass them by accident;
`--fail-on-nan` fails when B has any NaN or Inf value. Exit codes: 0 when every gate passes (or
none was given), 1 when a gate fails, 2 for invalid arguments or a file that cannot be read
completely (a damaged recording is refused, not compared in part). In the JSON report a
non-finite number is `null`; `identical` tells +inf SNR from a missing value.

### Exporting a recording

`tensortrace export` converts a recording for other tools; `tensortrace-py export-parquet`
writes it as an Apache Parquet table (the `[parquet]` extra, pyarrow):

```bash
# Perfetto / Chrome Trace Event JSON: open run.perfetto.json at https://ui.perfetto.dev
./build/release/bin/tensortrace export run.ttrc

# one JSON object per packet after a manifest header line, or one CSV row per packet
./build/release/bin/tensortrace export run.ttrc --format jsonl -o run.jsonl
./build/release/bin/tensortrace export run.ttrc --format csv -o - | head

# typed columns, the run manifest in the file metadata
.venv/bin/tensortrace-py export-parquet run.ttrc -o run.parquet
```

In the Perfetto trace the run is one process named after the model, with a thread per phase
(prefill, decode). Every step is a slice (`prefill step` / `decode step`, as long as the step
latency), and its layer calls are slices nested inside it by depth: `dur` is the inclusive
time, and the args hold the shape, dtype, device, inclusive / exclusive ns and the statistics.
Start offsets are not recorded, so they are reconstructed: children are laid out back to back
from their parent's start in completion order, and the parent's exclusive time shows as the gap
after its last child (Perfetto's self time). Anomalies (the producer's bits plus the adaptive
detector's verdict, exactly as `tensortrace replay` judges the recording; `--no-detect` keeps
the producer's bits only) are slice args and instant events named `anomaly: <checks>`. A
`step latency (ms)` counter runs per phase, and the run manifest and the export's counts are in
the trace metadata (Perfetto: Info and stats → metadata). Timestamps are whole nanoseconds
written as microseconds with three decimals, which Perfetto reads back exactly, so nested slices
never overlap.

![The Perfetto UI with the demo's trace loaded and the slice model.layers.7.self_attn selected, showing its details and arguments](docs/media/perfetto-trace.png)

<sub>The demo recording's Perfetto export (`docs/PORTFOLIO_DEMO.md`) in the Perfetto UI: process
`tensortrace-demo/sim-16L (bf16, cpu)`, 4 s 839 ms. The selected slice is
`model.layers.7.self_attn` on the decode thread (token 28, 669 µs). Its arguments include the
shape (1x1x2048), dtype (bf16), device (cpu), inclusive and exclusive ns, the statistics (mean,
std, rms, min, max, sparsity, kurtosis), the NaN / Inf counts and the attention entropy, max
weight and sink mass.</sub>

JSONL and CSV carry the recorded packets as the producer wrote them; Parquet has the JSONL
columns, flattened (NaN / Inf are null, as in JSONL). Outputs are created 0600, never through a
symlink, and an existing file is replaced only with `--force`. Exit codes: 0 when the whole
recording was exported, 1 when it is damaged (the output holds every record before the damage),
2 for invalid arguments, a recording that cannot be opened or an output that cannot be written.

## Architecture

```mermaid
flowchart TB
    subgraph producer["producer process"]
        PT["PyTorch / Hugging Face model<br/>forward hooks, ctypes binding"]
        LC["llama.cpp<br/>cb_eval callback, ggml bridge"]
        DM["tensortrace_demo<br/>seeded simulator"]
        CA["your C / C++ code<br/>c_api.h"]
        HK["libtensortrace_hook.so<br/>statistics, timing frames, seqlock writer"]
        PT --> HK
        LC --> HK
        DM --> HK
        CA --> HK
    end
    HK --> RING[("/dev/shm/tt_&lt;pid&gt;_&lt;epoch&gt;<br/>ring of 4480-byte slots, mode 0600")]
    RING --> TUI["tensortrace attach / demo<br/>six-panel TUI, ~25 Hz"]
    RING --> REC["tensortrace record"]
    REC --> TTRC[("run.ttrc<br/>manifest + CRC-32 per packet")]
    TTRC --> RP["tensortrace replay"]
    TTRC --> DF["tensortrace diff<br/>per-layer deltas, CI gates"]
    TTRC --> EX["tensortrace export<br/>Perfetto, JSONL, CSV"]
    TTRC --> PQ["tensortrace-py export-parquet"]
```

The same in plain text:

```
    PyTorch model            llama.cpp          tensortrace_demo       your C / C++ code
   forward hooks,        cb_eval callback,      seeded simulator,          the C ABI
   ctypes binding           ggml bridge          no GPU or model           (c_api.h)
          │                      │                      │                      │
          └──────────────────────┴──────────┬───────────┴──────────────────────┘
                                            ▼
            libtensortrace_hook.so: statistics, timing frames, seqlock writer
                                            │ one writer process per ring (flock), mode 0600
                                            ▼
    /dev/shm/tt_<pid>_<epoch>: [192 B header][slot 0] ... [slot N-1], 4480 B per slot
                                            │ readers copy slots without taking a lock
                      ┌─────────────────────┴─────────────────────┐
                      ▼                                           ▼
         tensortrace (attach, demo)                      tensortrace record
            six-panel TUI, ~25 Hz                                 │
                                                                  ▼
                                               run.ttrc: manifest + CRC-32 per packet
                                                                  │
            ┌──────────────────────┬──────────────────────────────┼──────────────────────┐
            ▼                      ▼                              ▼                      ▼
   tensortrace replay      tensortrace diff              tensortrace export       tensortrace-py
   the same six panels     per-layer deltas,            Perfetto, JSONL, CSV      export-parquet
                               CI gates
```

Every producer publishes through one C ABI into a POSIX shared-memory ring that it alone
writes; readers map the ring read-only and never slow the producer down. `docs/PROTOCOL.md`
specifies the wire format, the memory model, the `.ttrc` format and the security model.

## Design highlights

- **A seqlock ring that cannot stall the model.** Each 4480-byte slot holds a sequence word and
  the packet as 557 relaxed atomic 64-bit words. The writer marks the slot odd, issues a release
  fence, stores the words, then publishes the even sequence and the write head with release
  stores; a reader copies the words into a local buffer and re-checks the sequence after an
  acquire fence. The producer never waits: a reader that falls a lap behind loses the oldest
  packets and counts them. No packet object ever lives in shared memory, and every layout
  offset is a `static_assert`.
- **One C ABI for every producer.** PyTorch (through ctypes), llama.cpp and the demo all publish
  through `libtensortrace_hook.so`. Every parameter struct starts with `struct_size` and
  `abi_version`, the library describes its own layouts and constants, and the Python binding
  checks every field offset against them at import: Python has no copy of the wire format.
- **Readers treat producers as untrusted.** The header is validated before a slot is read, each
  packet's id and session epoch are checked, every field is clamped before use, and producer
  strings pass through a terminal-safe filter (control characters, bidi controls and invalid
  UTF-8 never reach the terminal). Recordings add a CRC-32 per packet and are fuzzed at every byte.
- **Exact numbers for quantization diffs.** SNR, cosine, relative L2, max abs error and outlier
  amplification over fixed-stride sketches of the same tensor, summed in double precision and
  tested against closed forms and a long-double reference, with gates for CI.
- **Adaptive anomaly detection.** Each layer is judged against its own robust baseline (EWMA
  centre, MAD scale), separately for prefill and decode; a spike cannot poison the baseline.
- **Perfetto interop.** Recordings become Chrome / Perfetto traces with call trees rebuilt from
  completion order and depth, exact-nanosecond nesting, anomaly instants and latency counters.
- **Cheap where it counts.** Strided sampling without RNG and without full-size copies, batched
  on-device reductions, one device-to-host copy and one sync per step; hooks are removed in
  `finally`, and traced greedy generation is token-identical to an untraced one.
- **Built to be checked.** `-Wall -Wextra -Wpedantic -Werror` on every target, every C++ suite
  under AddressSanitizer + UBSan and ThreadSanitizer, the Python suite against the sanitized
  library too, private files (0600 rings and outputs, 0700 export directories, no fixed `/tmp`
  paths, no symlinks followed) and clean exits on SIGINT, SIGTERM and SIGHUP.

## Overhead

`benchmarks/bench_overhead.py` runs the same greedy generation without a tracer (baseline), with the
fast-mode tracer and with the deep-mode tracer, and checks that the traced runs produce exactly the
baseline's token IDs. The modes share one model, loaded with eager attention (deep mode needs the
attention weights), run after warm-up generations, and alternate in an order rotated every round.
tok/s = new tokens / median wall time of `generate()` (prefill included); overhead = median over
the rounds of the per-round wall-time ratio to the baseline; ITL = the gaps between consecutive
tokens, pooled over the rounds. Only the producer runs: no TUI or recorder reads the ring while a
run is timed. The raw runs (token IDs, environment, `nvidia-smi` samples) are in
`benchmarks/results/`, with `RESULTS.md` generated from them.

The CPU rows were measured on 2026-12-22 at commit `fab8a18` and the GPU rows on 2026-12-23 at
commit `f5a045f` (between the two, only the hook library's ring mapping changed: `6bcd536`), on
an AMD Ryzen 7 7840HS (PyTorch with 8 threads), NVIDIA GeForce RTX 4050 Laptop GPU (driver
580.88), WSL2 (kernel 6.6.87.1), Python 3.12.3, torch 2.14.1+cu130, transformers 5.27.1.
Synthetic: a randomly initialised Qwen2-architecture model (8 layers, hidden 256, 9.7 M
parameters), prompt 64 tokens, 64 new tokens, 5 rounds. Qwen2.5-0.5B-Instruct (494 M parameters,
revision `7ae5576`): the default chat prompt of `tensortrace-py run-hf` (43 tokens), 32 new
tokens, 3 rounds.

| Backend / Model | Mode | tok/s | Overhead % | TTFT (ms) | ITL p50/p95/p99 (ms) | Peak VRAM / RSS | Greedy Match |
|---|---|---|---|---|---|---|---|
| PyTorch cpu f32 / synthetic | baseline | 124.62 | 0.0 (reference) | 14.1 | 8.20 / 9.27 / 9.93 | 721 MiB RSS | reference (5/5 runs identical) |
| PyTorch cpu f32 / synthetic | fast | 96.09 | +29.7 | 19.2 | 10.74 / 12.42 / 14.68 | 759 MiB RSS | exact (5/5 runs) |
| PyTorch cpu f32 / synthetic | deep | 64.34 | +98.1 | 38.2 | 15.47 / 17.23 / 19.97 | 773 MiB RSS | exact (5/5 runs) |
| PyTorch cpu f32 / Qwen2.5-0.5B-Instruct | baseline | 6.85 | 0.0 (reference) | 213.1 | 141.80 / 152.55 / 193.69 | 2,622 MiB RSS | reference (3/3 runs identical) |
| PyTorch cpu f32 / Qwen2.5-0.5B-Instruct | fast | 6.50 | +5.3 | 290.0 | 148.91 / 158.28 / 167.69 | 2,799 MiB RSS | exact (3/3 runs) |
| PyTorch cpu f32 / Qwen2.5-0.5B-Instruct | deep | 5.61 | +18.9 | 411.4 | 164.33 / 196.47 / 237.01 | 2,928 MiB RSS | exact (3/3 runs) |
| PyTorch cuda bf16 / Qwen2.5-0.5B-Instruct | baseline | 47.91 | 0.0 (reference) | 24.1 | 20.44 / 23.11 / 26.06 | 964 MiB VRAM | reference (3/3 runs identical) |
| PyTorch cuda bf16 / Qwen2.5-0.5B-Instruct | fast | 36.10 | +33.4 | 34.6 | 28.00 / 29.84 / 33.33 | 1,141 MiB VRAM | exact (3/3 runs) |
| PyTorch cuda bf16 / Qwen2.5-0.5B-Instruct | deep | 22.07 | +115.6 | 59.5 | 44.52 / 47.93 / 52.19 | 1,243 MiB VRAM | exact (3/3 runs) |

**GPU clocks.** No clock cap was active while the GPU rows ran: none of the 34 `nvidia-smi` samples
taken during them reported a software power cap, a hardware slowdown or a thermal slowdown (the
only clock-event reason was GPU idle, in 28 samples). The GPU stayed in P0 at an SM clock of
1230–2580 MHz (its maximum is 3105 MHz) and an 8000 MHz memory clock, drawing 9.0–31.2 W against
an enforced limit of 85.8–95.2 W, at 5–51 % utilisation and 43–45 °C. These rows replace a run of
2026-12-22 (commit `fab8a18`) in which the SM clock was 210 MHz and the software power cap active
in every sample; that run generated the same token IDs, and its JSON is in the git history.

The relative overhead depends on how long a step takes. On Qwen2.5-0.5B the tracer adds about the
same time per token on both devices: the ITL p50 grows by 7.1 ms (fast) and 22.5 ms (deep) on the
CPU and by 7.6 ms and 24.1 ms on the GPU, whose step is about 7 times shorter (20.4 ms against
141.8 ms), so the same work costs 33.4 % and 115.6 % there against 5.3 % and 18.9 % on the CPU.
The synthetic model's decode step takes about 8 ms, so the tracer's work per hooked module
(statistics, packets) is a large share of it too.

```bash
# reproduce (results go to benchmarks/results/; RESULTS.md is regenerated)
.venv/bin/python benchmarks/bench_overhead.py --synthetic --device cpu --new-tokens 64 --rounds 5
Q='--model Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-files-only'
.venv/bin/python benchmarks/bench_overhead.py $Q --device cuda --dtype bf16
.venv/bin/python benchmarks/bench_overhead.py $Q --device cpu --dtype f32
```

## TUI controls

Six panels: TOPOLOGY, STREAM, ATTENTION, METRICS, ANOMALIES and FLAME. From 110×32 all six
are shown; smaller terminals (down to 60×16, e.g. 80×24) show one panel with a tab strip.
`?` shows this table inside the TUI; when it does not fit, `j` / `k`, `PgDn` / `PgUp` and
`Home` / `End` scroll it.
The line above the status bar lists the keys of the focused panel; on a narrow terminal it
leaves out whole keys, marked `…`, and always keeps `? help · q quit`.

| Key | Where | Action |
|-----|-------|--------|
| `q` | global | Quit (Ctrl+C, SIGTERM and SIGHUP also exit cleanly) |
| `?` | global | Show / hide the key help |
| `Tab` / `Shift+Tab` | global | Next / previous panel |
| `1` .. `6` | global | Jump to a panel |
| `f` | global | Zoom the focused panel to the whole screen |
| `Esc` | global | Close help, cancel A/B picking, leave zoom, clear selection |
| `c` | global | Compare two packets: pick A then B with `Enter` |
| `e` | global | Start / stop the JSONL export (private file) |
| `v` | global | Start / stop the CSV export (private file) |
| `n` / `p` | global | Next / previous attention head (when several are traced) |
| `[` / `]` | global | Older / newer attention token; `]` at the newest follows live |
| `s` | global | Flame scope: window, last token, session |
| `j` / `k`, `Down` / `Up` | lists | Move the cursor |
| `PgDn` / `PgUp` | lists | Move one page |
| `Home` / `End` | lists | First / last row; STREAM: `Home` follows live |
| `Enter` | lists | Select the layer or packet (A / B while comparing) |
| `Space` | topology | Fold / unfold the node under the cursor |
| `+` / `-` | topology | Unfold / fold every node |
| `P` | replay | Play / pause (after the end: play again) |
| `Right` | replay | Pause and play the next token |
| `<` / `>` | replay | Slower / faster: ×1/64 .. ×64, then as fast as possible |
| `r` | replay | Restart from the first record |

The replay keys are bound only in `tensortrace replay`, where its `?` help lists them first.

## Anomaly detection

The producer reports what it measured; the consumer (the TUI, and every command that analyses
packets) judges each layer against its own recent behaviour, separately for prefill and decode
(`include/tensortrace/anomaly.hpp`). There is no fixed global threshold.

| Flag | Fires when | Options |
|------|------------|---------|
| `NAN` / `INF` | the packet counted NaN / Inf values | always on |
| `ABSMAX_Z` (OUTLIER) | robust z of log \|x\|max ≥ 6 against the layer's baseline, and \|x\|max ≥ 2× that baseline | `--anomaly-z`, `--absmax-ratio` |
| `LATENCY_SPIKE` | robust z of log time ≥ 6 and time ≥ 5× the baseline (exclusive time when measured) | `--latency-ratio` |
| `ATTN_ENTROPY_COLLAPSE` | entropy z ≤ −6 and entropy ≤ 0.5× the baseline (per head for AttnHead packets) | `--entropy-ratio` |
| `ATTN_SINK` | sink-mass z ≥ 6 and the mass on key 0 ≥ 0.5 | `--sink-mass` |
| `RMS_DRIFT` | the mean rms of the last W tokens differs from the W tokens before by ≥ 25 % and ≥ 4 standard errors; one alarm per crossing | `--rms-drift`, `--drift-z`, `--drift-window` |
| `SPARSITY_SHIFT` | the same for the mean sparsity, change ≥ 0.15 | `--sparsity-shift` |
| `OOM_FALLBACK`, `QUANT_ERROR` | only when a producer sets them explicitly; never inferred | — |

Each series learns for 8 samples (`--anomaly-warmup`), then keeps an EWMA centre (α 0.1,
`--anomaly-alpha`) and a robust scale of 1.4826 × the median absolute deviation of its last 32
residuals. A spike is learned clamped to the z band, so it cannot poison the baseline; four
consecutive out-of-band samples are a new level, which the series then learns. `--anomaly-checks`
selects the checks (`all`, `none`, or a list such as `absmax,sink`).

## Installing

```bash
# the binaries, libtensortrace_hook.so, the static consumer core and ggml bridge, the headers and
# a CMake package (lib/cmake/TensorTrace); installed binaries find the library via RUNPATH
# $ORIGIN/../lib
cmake --install build/release --prefix ~/.local/tensortrace
```

A C or C++ project publishes or reads through the package:

```cmake
find_package(TensorTrace 2.0 REQUIRED)   # configure with -DCMAKE_PREFIX_PATH=<prefix>
target_link_libraries(my_producer PRIVATE TensorTrace::tensortrace_hook)  # the C ABI (c_api.h)
target_link_libraries(my_tool PRIVATE TensorTrace::tensortrace_core)      # reader, .ttrc, diff, exporters (C++17)
```

`TensorTrace::tensortrace_ggml` is the llama.cpp bridge (`ggml_bridge.h`): a stub unless the
build had `TENSORTRACE_WITH_LLAMA=ON`, and then it links the llama.cpp checkout it was built
against by absolute path. A sanitizer build's package must be linked with the same
`-fsanitize` flags. `tests/install_consumer` is such a project: the `install_consumer` test
installs the build tree into `build/<preset>/install-test`, builds the project against it and
runs it and the installed binaries, on every preset.

The Python package has no required dependencies; the extras add PyTorch, transformers and
accelerate (`torch`), pyarrow (`parquet`) and pytest / ruff (`dev`):

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"   # or: pip install -e ".[dev]"
uv pip install --python .venv/bin/python -e ".[dev,torch,parquet]"      # install a CUDA torch first if you want one
export TENSORTRACE_LIB=~/.local/tensortrace/lib/libtensortrace_hook.so  # e.g. an installed library
```

`docker build -t tensortrace .` builds the release preset, runs ctest and keeps the binaries in
a runtime image whose default command is the demo (`docker run --rm -it tensortrace`). It has
not been built on the development machine, which has no Docker; the CI `docker` job builds it
and runs its binaries. A container's `/dev/shm` is 64 MB unless `docker run --shm-size` raises
it: rings of up to 8192 slots (37 MB) fit.

## Testing and CI

| Preset | What it builds |
|--------|----------------|
| `debug` | CMake Debug: no optimization, assertions on |
| `release` | CMake Release (`-O3`, `NDEBUG`): the default, used by the quick starts |
| `asan-ubsan` | RelWithDebInfo with AddressSanitizer + UBSan; leak detection on, the first report fails the test |
| `tsan` | RelWithDebInfo with ThreadSanitizer; the first report fails the test |
| `llama` | `release` plus the llama.cpp bridge, built against `$LLAMA_CPP_DIR` |

```bash
cmake --preset asan-ubsan && cmake --build --preset asan-ubsan -j "$(nproc)" && ctest --preset asan-ubsan
.venv/bin/python -m pytest tests/python -q        # against build/${TENSORTRACE_PRESET:-release}, or $TENSORTRACE_LIB
scripts/ci_smoke.sh build/release                  # demo -> record -> list -> diff -> export -> replay in a pty
```

`ctest` runs 11 suites on every preset: the ring and its seqlock (multi-threaded bursts, laps,
crash and takeover, corrupt-segment fuzzing), the protocol layout, session state and exports,
anomaly detection, `.ttrc` files, diff, Perfetto, the TUI (every panel offscreen, every key, the
binary in a pty, the whole command line), a demo smoke test, the llama.cpp bridge and the
installed package. The pytest suite covers the ctypes binding, the PyTorch tracer (CPU, and
CUDA when available), the Python and C++ command lines end to end, Parquet and the benchmark.
`PROGRESS.md` logs every gate with its commands and real output: each preset with 0 compiler
warnings and 0 sanitizer reports, and the Python suite against both the release and the
sanitized library.

## Known limitations

- **Linux only.** POSIX shared memory, `flock` and `/dev/shm`; developed and tested on Ubuntu
  24.04 under WSL2 (kernel 6.6) with GCC 13.3. Other distributions and compilers are untested.
- **One host, one user.** There is no network transport and no authentication: any process of
  the same user can write into a ring that user's readers open (they stay memory-safe, but the
  numbers can be wrong). The `.ttrc` CRC detects damage, not tampering.
- **Sampled statistics.** Every statistic, NaN / Inf counts included, comes from a fixed-stride
  sample of at most 65,536 values per tensor (`numel` is exact), so a single non-finite value or
  outlier between sampled positions can be missed.
- **Attention capture needs eager attention.** SDPA and FlashAttention return no weights; deep
  mode also caps the prompt at `--max-prompt-tokens` (default 128).
- **Overhead is real.** Fast mode cost 5.3 % and deep mode 18.9 % on Qwen2.5-0.5B on the CPU, but
  33.4 % and 115.6 % on the RTX 4050, where a token takes about 20 ms, and 29.7 % and 98.1 % on a
  tiny model whose decode step takes 8 ms.
- **Unverified paths.** llama.cpp with GPU offload has not been run. The Docker image has been
  built and run only by the CI `docker` job, never on the development machine.
- **Readers can lose packets.** A reader more than a ring's capacity behind drops the oldest
  packets (counted on the status bar and in `record --json`) rather than slowing the producer;
  raise the capacity with `TENSORTRACE_CAPACITY` (default 1024 slots, 4.6 MB).
- **Reconstructed layout in Perfetto.** Layer start offsets are not recorded, so children are
  laid out back to back inside their parent.

## Documentation

- `docs/PROTOCOL.md`: the C ABI, the shared-memory ring and its memory model, the `.ttrc` format
  and the security model.
- `docs/PORTFOLIO_DEMO.md`: the showcase demo step by step, and how to capture a terminal GIF
  and a Perfetto screenshot.
- `benchmarks/results/RESULTS.md`: the overhead results, generated from the raw JSON.
- `PLAN.md` and `PROGRESS.md`: the upgrade plan and its log, with every verification command and
  its output.

## File map

| File | Purpose |
|------|---------|
| `include/tensortrace/c_api.h`, `hook/hook.cpp` → `libtensortrace_hook.so` | The C ABI and the producer behind it: ring lifecycle (0600, `flock`, `posix_fallocate`, READY last), seqlock writes, statistics, timing frames, fork safety |
| `include/tensortrace/protocol.hpp` | Wire format v2: packet, slot and header layouts (offsets asserted), the seqlock writer and reader |
| `src/core/ring_reader.cpp` | `ShmReader`: attach and header checks, packet sanitizing, lap / drop accounting, stale, restart and close handling, session discovery |
| `src/core/session_state.cpp`, `src/core/anomaly.cpp` | What the panels show: per-layer state, the adaptive anomaly detector |
| `include/tensortrace/ggml_bridge.h`, `src/ggml_bridge.cpp` → `libtensortrace_ggml` | llama.cpp / ggml producer: `cb_eval` callback with a tensor-name allowlist, strided sampling of whole tensors (host reads or bounded `ggml_backend_tensor_get`), F16 / BF16 / quantized dequantization, attention metrics and tiles; a stub when built without llama.cpp |
| `examples/llama_cli_example.cpp` → `llama_cli_example` | Traces a GGUF model with llama.cpp: greedy decode, fast / deep allowlists, `--trace off` baseline |
| `src/tui/panels.cpp`, `src/tui/tui_app.cpp`, `src/cli/main.cpp`, `src/cli/list.cpp`, `src/cli/record.cpp`, `src/cli/diff.cpp`, `src/cli/export.cpp`, `src/cli/demo.cpp` → `tensortrace` | Six-panel FTXUI TUI: pure panel renderers, ~25 Hz live wake-up, signal-safe exit; the command table (`attach`, `list`, `record`, `replay`, `diff`, `export`, `demo`, `help`); `list` of the sessions in shared memory; `record` and `replay` of `.ttrc` files; `diff` of two recordings; `export` to Perfetto / JSONL / CSV; `demo` runs the demo producer under the TUI |
| `src/core/diff.cpp` | Cross-run diff: alignment by (phase, token, layer), exact sketch metrics, regression gates, JSON and table reports |
| `src/core/perfetto.cpp` | Perfetto / Chrome Trace Event export: call trees rebuilt from completion order and depth, exact-nanosecond nesting, anomaly instants, latency counters, run metadata |
| `src/core/ttrc.cpp` | `.ttrc` files: CRC-32 (IEEE), `TtrcWriter` / `TtrcReader` with header, manifest and per-record checks |
| `src/demo/demo_sim.cpp`, `scripts/demo_runner.cpp` → `tensortrace_demo` | Seeded (`--seed 42`) 16-layer prefill + decode simulator: causal and 1×K attention, scripted NaN / outlier / sink / latency / Inf anomalies |
| `python/tensortrace/_ffi.py` | ctypes binding to the C ABI of `libtensortrace_hook.so` (layouts and constants verified at load) |
| `python/tensortrace/torch_hook.py` | PyTorch producer: `trace_session` (Fast / Deep mode), batched on-device statistics, CUDA-event timing |
| `python/tensortrace/cli.py`, `python/tensortrace/__main__.py` → `tensortrace-py` | Command line: `run-hf` traces one `generate()` of a Hugging Face model (or the offline synthetic tiny model) into a ring; `export-parquet` |
| `python/tensortrace/parquet_export.py` | `export-parquet`: a recording (decoded by `tensortrace export --format jsonl`) or JSONL as a typed Parquet table |
| `tests/test_ring.cpp` | Ring tests: seqlock reads, multi-threaded bursts, lap and drop accounting, clean close, crash + takeover (epoch / inode flip), hostile segments and live corruption fuzzing |
| `tests/test_tui_headless.cpp` | All six panels rendered offscreen (empty, demo, hostile data), every key, the help overlay at every size, the binary in a pty, `record` / `replay` end to end, the command line (help, every argument error, `list` live / stale / JSON, `demo` in a pty on q / SIGTERM / SIGKILL, `demo --headless` recorded) |
| `tests/test_ttrc.cpp` | `.ttrc` tests: CRC vectors, byte-identical round trips, every header rejection, truncation at every byte, seeded mutation fuzzing |
| `tests/test_diff.cpp` | Diff tests: SNR / cosine / L2 on FP32 vectors against closed forms and a long double reference, alignment, every gate, self-diff = 0, damaged files |
| `tests/test_perfetto.cpp` | Perfetto export tests: every document against Perfetto's importer rules, exact layouts, clipping and orphans, anomaly verdicts equal to a `SessionState`'s, metadata, hostile input, the memory guard |
| `tests/test_ggml_bridge.cpp` | Bridge tests: the stub's contract, or real ggml tensors (F32 / F16 / BF16 / Q4_0 / Q8_0 / Q4_K, views, backend buffers) read back through the `ShmReader` |
| `tests/python/` | pytest: the ctypes contract against the C++ reader, the PyTorch tracer (CPU and CUDA, RNG state, hook removal), the command lines end to end (record, diff, export, Parquet, every exit code), the benchmark |
| `tests/tools/tt_ring_dump.cpp` → `tt_ring_dump` | Test tool: reads a ring with the production `ShmReader` and writes every packet losslessly; `--jsonl` also writes the production JSONL export |
| `benchmarks/bench_overhead.py`, `benchmarks/results/` | Tracer overhead benchmark: baseline vs fast vs deep (tok/s, TTFT, ITL p50 / p95 / p99, peak VRAM or RSS, exact greedy token match, `nvidia-smi` clocks and throttle reasons); the raw JSON of each configuration and the generated `RESULTS.md` |
| `cmake/TensorTraceConfig.cmake.in`, `cmake/test_install_consumer.cmake`, `tests/install_consumer/` | The CMake package (`find_package(TensorTrace)`) and the `install_consumer` test: install into the build tree, build a project against it, run it and the installed binaries |
| `CMakeLists.txt`, `CMakePresets.json` | The build: FTXUI v5.0.0 fetched and pinned by commit, warnings as errors on every target, the five presets |
| `scripts/build.sh`, `scripts/run_tests.sh`, `scripts/run_demo.sh` | Build a preset (optionally with llama.cpp), run its tests, run the live demo |
| `scripts/ci_smoke.sh` | CLI smoke test: a headless demo recorded by `tensortrace record`, `list`, `diff` of the run against itself at zero-error gates, Perfetto / JSONL / CSV exports checked against the recording, and `replay` in an 80×24 pty (`scripts/ci_smoke.sh [BUILD_DIR]`) |
| `.github/workflows/ci.yml` | CI: the `debug`, `release`, `asan-ubsan` and `tsan` presets (build + `ctest`, the CLI smoke test on release), the `llama` preset against llama.cpp v1.2.0 built from source, `bash -n` + `ruff`, `pytest` with CPU torch and pyarrow, and the Docker image |
| `Dockerfile` | CPU image: the build stage builds the `release` preset and runs `ctest`; the runtime stage holds the binaries, `libtensortrace_hook.so` and `run_demo.sh` |
| `docs/PROTOCOL.md`, `docs/PORTFOLIO_DEMO.md` | The protocol specification and the showcase walkthrough |
