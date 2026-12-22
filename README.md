# TensorTrace

A lightweight, non-invasive telemetry and TUI debugger for local transformer models.
Hook into llama.cpp or any PyTorch/HuggingFace model and watch every layer execute in real time — attention matrices, activation stats, latency, and anomalies — without touching a single line of model code.

```
 [Tab] Cycle Focus  |  [Q] Quit  |  [E] Export JSONL
╔══ MODEL TOPOLOGY ══════════════╗╔══ LIVE PACKET STREAM ══════════════════════════════════╗
║ ▼ llama-3-8b                   ║║  ID  │ TIMESTAMP    │ TYPE        │ DEVICE    │ LATENCY ║
║   ► embed_tokens               ║║  104 │ 21:14:02.110 │ Attn(Self)  │ CUDA[0]   │ 1.2 ms  ║
║   ▼ layers                     ║║  105 │ 21:14:02.114 │ MLP         │ CUDA[0]   │ 3.5 ms  ║
║    ▼ layers.1 [pinned]         ║║  106 │ 21:14:02.119 │ LayerNorm   │ CPU       │ 0.4 ms  ║
║      ● layers.1.self_attn      ║╚════════════════════════════════════════════════════════╝
╚════════════════════════════════╝
╔══ ATTENTION MATRIX  head:[0] ════════════════════════════════════════════════════════════╗
║      0   1   2   3   4   5   6   7                                                       ║
║   0  █   ░   ░   ░   ░   ░   ░   ░      range:[0.012 → 0.891]  view:[0:7 × 0:7]         ║
║   1  ▓   █   ░   ░   ░   ░   ░   ░      [n/p] head  [hjkl] pan  [F] fullscreen          ║
║   2  ▒   ▒   █   ░   ░   ░   ░   ░                                                       ║
╚══════════════════════════════════════════════════════════════════════════════════════════╝
╔══ RUNTIME METRICS ═════════════╗╔══ ANOMALY LEDGER ══════════════════════════════════════╗
║ Layer   : layers.1.self_attn   ║║ ⚠ 21:14:02.114  Outlier Max > 6.0  layers.5.self_attn ║
║ Shape   : [1, 8, 4096]         ║║ ✖ 21:14:02.891  CUDA OOM Fallback  layers.7.mlp       ║
║ Sparsity: ████████░░░░  57%    ║╚════════════════════════════════════════════════════════╝
║ Latency : 1.214 ms  ✓          ║
╚════════════════════════════════╝
```

## Quick start

### Prerequisites
- Linux (Ubuntu 20.04+)
- CMake 3.16+, GCC 9+ or Clang 10+
- Git

### Build and run

```bash
# unzip and enter
unzip TensorTrace.zip && cd TensorTrace

# build everything (downloads ftxui automatically, ~2 min first time)
./scripts/build.sh

# run tests — must see: 15 passed  0 failed
./scripts/run_tests.sh

# run the demo (fake 8-layer transformer + live TUI, no GPU needed)
./scripts/run_demo.sh
```

### With a real llama.cpp model

```bash
./scripts/build.sh --with-llama /path/to/llama.cpp/install

# in your llama.cpp runner, before llama_decode():
install_ggml_hook(ctx);

# in a second terminal:
./build/bin/tensortrace
```

### From Python

The v1 `scripts/torch_hook.py` shim wrote its own copy of the wire format and was removed in
v2. Python producers call `libtensortrace_hook.so` through the verified ctypes binding
`python/tensortrace/_ffi.py`; the PyTorch tracer is built on top of it in Phase 2.

## TUI controls

| Key | Panel | Action |
|-----|-------|--------|
| `Tab` | Global | Cycle focus between panels |
| `Q` | Global | Quit |
| `E` | Global | Toggle JSONL export → `/tmp/tensortrace.jsonl` |
| `j` / `k` | Topology | Navigate layer tree |
| `Space` | Topology | Expand/collapse node; pin leaf layer to Metrics + Attn |
| `↑` / `↓` | Stream | Scroll packet history |
| `n` / `p` | Attention | Next / previous attention head |
| `h j k l` | Attention | Pan the attention matrix viewport |
| `F` | Attention | Toggle fullscreen attention panel |

## File map

| File | Purpose |
|------|---------|
| `include/shm_protocol.hpp` | Shared data contract: `LayerPacket`, `RingBuffer`, enums, helper strings |
| `hook/hook.cpp` → `libtensortrace_hook.so` | Intercepts layer ops, computes stats, writes packets to POSIX shared memory |
| `src/ggml_bridge.cpp` | Wires llama.cpp's `llama_set_eval_callback` into the hook |
| `src/tui_app.cpp` → `tensortrace` | Five-panel TUI built with ftxui |
| `tests/test_ring.cpp` | 15 correctness tests for the ring buffer |
| `scripts/demo_runner.cpp` | Fake 8-layer transformer — realistic timing, causal attention, deliberate anomalies |
| `python/tensortrace/_ffi.py` | ctypes binding to the C ABI of `libtensortrace_hook.so` (layouts and constants verified at load) |
| `CMakeLists.txt` | Build system — fetches ftxui v5 automatically via FetchContent |

## Architecture

```
Model process (llama.cpp or PyTorch)
  │
  ├── llama_set_eval_callback()   ← public API, zero source modification
  │     └── ggml_bridge.cpp
  │
  └── register_forward_hook()    ← PyTorch API
        └── tensortrace._ffi (ctypes)
              │
              ▼
        hook.cpp  (libtensortrace_hook.so)
          ├── layer_begin()  → record start timestamp
          └── layer_end()    → compute stats, detect anomaly, publish packet
                │
                ▼
         /dev/shm/tensortrace   (POSIX shared memory)
         RingBuffer[512] × LayerPacket   (~2.3 MB fixed)
                │
                ▼  poll every 50 ms
         tensortrace  (TUI process)
           ├── Panel 1: Model topology tree
           ├── Panel 2: Live packet stream table
           ├── Panel 3: Attention matrix heatmap
           ├── Panel 4: Runtime metrics inspector
           └── Panel 5: Anomaly ledger
```

## Anomaly detection

| Condition | Flag | What it means |
|-----------|------|---------------|
| `isnan(mean or max)` | `NaNDetected` | Corrupted weights or bad input propagated through softmax |
| `isinf(max or min)` | `InfDetected` | Overflow in attention logits before scaling |
| `max > 6.0` | `OutlierMax` | Activation clipping risk, possible bad quantisation step |
| `min < -6.0` | `OutlierMin` | Same on the negative side |
| Non-embedding layer on CPU | `OOMFallback` | VRAM exhausted — layer fell back to host memory |

## GitHub setup

```bash
cd TensorTrace
git init
git add .
git commit -m "init: TensorTrace — transformer telemetry TUI"
gh repo create TensorTrace --public --source=. --push
```
