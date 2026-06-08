# 🔭 TensorTrace: Local LLM Telemetry & Tracing

> A lightweight, non-invasive telemetry and diagnostic TUI for local transformer models.

Ever had trouble visualizing how data propagates through the complex layers of a Transformer? Or struggled to understand Attention mechanisms in practice? TensorTrace serves as a real-time, terminal-based diagnostic tool that hooks into local LLM inference engines to visualize network topology, layer latencies, and attention matrices on the fly.

## 🚀 Features

* **Non-Invasive Hooking:** Intercepts the forward pass to extract metadata and activations from submodules (embeddings, attention, MLP) *without* modifying the underlying model source code.
* **Real-Time State Capture:** Tracks intermediate states, tensor shapes, activation statistics, and layer latencies as tokens progress through the architecture.
* **Interactive TUI:** A responsive, keyboard-driven (Vim-style) terminal interface built for rapid navigation and low overhead.
* **Attention Matrix Visualization:** Live mapping of token-to-token attention weights.
* **Performance Profiling:** Layer-by-layer execution latency tracking to identify computational bottlenecks.
* **Runtime Metrics Inspection:** Monitor tensor shapes, sparsity rates, and exact timestamps.
* **Anomaly Detection (Optional):** Tracks sparsity, mean, and max values to automatically flag numerical anomalies, clipping risks, or outlier features.

## 🛠 Tech Stack

* **Language:** C++
* **UI Framework:** [FTXUI](https://github.com/ArthurSonzogni/FTXUI) (Functional Terminal User Interface)
* **Fonts:** NerdFonts (for clean, modern UI symbols)

## 🖥️ Interface Preview Sample

The dashboard is designed for high-density information display while maintaining low RAM consumption via fixed-size ring buffers for layer information. 

Use `Tab` to cycle focus, `j`/`k` to navigate layers, and `Space` to select.

```text
 [Tab]: Cycle Focus  |  [Q]: Quit App
╔══ █ 1. MODEL TOPOLOGY (Focus Active) ═══════════════╗┌── 2. LIVE PACKET STREAM ──────────────────────────────┐
║ ▼ llama-3-8b                                        ║│  ID  │ TIMESTAMP    │ LAYER TYPE   │ COMPUTE DEVICE   │
║   ► embed_tokens                                    ║├──────┼──────────────┼──────────────┼──────────────────┤
║   ▼ layers                                          ║│  104 │ 21:14:02.110 │ Attn (Self)  │ CUDA [GPU 0]     │
║    ▶ layers.0                                       ║│  105 │ 21:14:02.114 │ MLP (SwiGLU) │ CUDA [GPU 0]     │
║    ▼ layers.1  [Active Capture Target]              ║│  106 │ 21:14:02.119 │ Attn (Self)  │ CUDA [GPU 0]     │
║      ● layers.1.attn ───────────────────────────────╢│  107 │ 21:14:02.122 │ MLP (SwiGLU) │ CUDA [GPU 0]     │
║      ● layers.1.mlp                                 ║│  108 │ 21:14:02.128 │ LayerNorm    │ CPU (Fallback)   │
║    ► layers.2                                       ║│      │              │              │                  │ 
╚═════════════════════════ [Press j/k to Navigate] ═══╝└──────┴──────────────┴──────────────┴──────────────────┘
┌── 3. ATTENTION MATRIX VISUALIZER (HEAD 0) ───────────────────────────────────────────────────────────────────┐
│ Tokens:  [I]   [want]  [it]   [to]   [be]   [keyboard] [driven]               Viewport Window: [0-7] x [0-7] │
│ [I]       ██     ░░     ░░     ░░     ░░        ░░        ░░         ────────────────────────────────────────│
│ [want]    ▒▒     ██     ░░     ░░     ░░        ░░        ░░            [Focus + F]: Open Fullscreen         │
│ [it]      ░░     ▒▒     ██     ░░     ░░        ░░        ░░            [Arrows/(h,j,k,l)]: Pan Matrix       │
│ [to]      ░░     ░░     ▒▒     ██     ░░        ░░        ░░            [+/-]: Change Weight Contrast        │
└──────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
┌── 4. RUNTIME METRICS INSPECTOR ──────────────────────┐┌── 5. NUMERICAL ANOMALY LEDGER ───────────────────────┐
│ Tensor Shape : [1, 32, 4096]   Dtype: float16        ││ 21:14:02.114 ⚠ Outlier Feature Layer 0: Max > 6.0    │
│ Sparsity Rate: 🟩🟩🟩🟩🟩🟩🟩🟨⬜⬜⬜⬜⬜ 54.2%     ││ 21:14:02.128 ✖ CUDA OOM Fallback: Processing         │
│ Latency Delta: 1.142 ms (Within Normal Bounds)       ││ LayerNorm on CPU Host Memory.                        │
└──────────────────────────────────────────────────────┘└──────────────────────────────────────────────────────┘