# Portfolio demo

How to show TensorTrace without a GPU or a model: the live six-panel TUI, a 20-second terminal
GIF of it, a recording that is replayed, compared and exported, and a Perfetto UI screenshot.
Every command runs from the repository root after the quick-start build, and every file it
writes goes under `build/demo/`, which git ignores.

```bash
./scripts/build.sh          # once: the release preset, into build/release
mkdir -p build/demo
```

Steps marked *run here* were executed exactly as written on the development machine (Ubuntu
24.04 under WSL2) and show their real output; steps marked *not run here* need a tool or a
browser that machine does not have, so their commands are given but untested.

## 1. The live demo (run here)

```bash
./build/release/bin/tensortrace demo
```

`tensortrace demo` starts the seeded demo producer (`tensortrace_demo --seed 42`: a 16-layer
transformer simulation) on a private shared-memory ring and attaches the TUI to it at 25 Hz.
Each request is one prefill step over 28 prompt tokens and 48 decode steps, paced at 10 steps
per second (one request took 5.1 s here), and requests repeat until you quit. Every
request contains the same five scripted anomalies:

| Decode step | Layer | Anomaly |
|-------------|-------|---------|
| 6 | `model.layers.7.mlp` | 3 NaN activations |
| 14 | `model.layers.11.mlp` | a massive activation, \|x\| = 48 |
| 22 | `model.layers.3.self_attn` | head 2 puts 92 % of its attention on token 0 (a sink) |
| 30 | `model.layers.9.mlp` | 12× slower than usual |
| 38 | `lm_head` | 2 +Inf logits |

All six panels need a terminal of at least 110×32; a smaller one (down to 60×16) shows one
panel at a time with a tab strip. A short tour, which the GIF below follows:

| Keys | What they show |
|------|----------------|
| `3`, then `n` / `p` | ATTENTION: the next / previous traced head |
| `6`, then `s` | FLAME: the scope cycles through window, last token and session |
| `f`, then `Esc` | The focused panel zoomed to the whole screen, and back |
| `5` | ANOMALIES: every flagged layer, newest first |
| `?`, then `Esc` | Every key, and back |
| `q` | Quit: the producer is stopped and its ring removed |

## 2. A 20-second GIF of the live TUI

### With vhs (not run here)

[vhs](https://github.com/charmbracelet/vhs) renders a scripted terminal session to a GIF. Save
this as `build/demo/demo.tape` and run `vhs build/demo/demo.tape`:

```
Output build/demo/tensortrace-demo.gif
Set Shell "bash"
Set FontSize 14
Set Width 1400
Set Height 900
Set TypingSpeed 40ms
Type "./build/release/bin/tensortrace demo"
Enter
Sleep 5000ms
Type "3"
Sleep 1000ms
Type "n"
Sleep 1500ms
Type "n"
Sleep 1500ms
Type "6"
Sleep 1000ms
Type "s"
Sleep 2000ms
Type "f"
Sleep 2000ms
Escape
Sleep 1000ms
Type "5"
Sleep 1500ms
Type "?"
Sleep 2500ms
Escape
Sleep 500ms
Type "q"
Sleep 500ms
```

The tape lasts about 20 seconds plus the typing. Check the first frames: if they show one panel
with a tab strip instead of six panels, the virtual terminal is smaller than 110×32, so raise
`Width` / `Height` or lower `FontSize`.

### With asciinema and agg (not run here)

[asciinema](https://asciinema.org) records the session as you drive it, and
[agg](https://github.com/asciinema/agg) turns the recording into a GIF. Press the tour keys
while it records; after 20 seconds `timeout` sends SIGINT, which TensorTrace handles like `q`
(it restores the terminal and exits with 130):

```bash
asciinema rec -c "timeout --preserve-status -s INT 20 ./build/release/bin/tensortrace demo" build/demo/demo.cast
agg build/demo/demo.cast build/demo/tensortrace-demo.gif
```

### With script and scriptreplay (run here)

util-linux `script` records the terminal output with its timing; `scriptreplay` plays it back
in a terminal (no GIF). This fixes the size at 120×36 so the replay looks the same anywhere at
least that large:

```bash
script -q -T build/demo/demo.timing -O build/demo/demo.log \
  -c "stty cols 120 rows 36; timeout --preserve-status -s INT 20 ./build/release/bin/tensortrace demo"
scriptreplay -T build/demo/demo.timing -O build/demo/demo.log
```

Run here (inside a pseudo-terminal, with `TERM=xterm-256color`): the recording took 22.2 s,
`demo.log` came to 8.2 MB with 2,038 entries in `demo.timing`, and the log ends with
`COMMAND_EXIT_CODE="130"`: the SIGINT exit, after the terminal was restored. The TUI's last
line was:

```
tensortrace: /tt_demo_427: 33001 packets read, 0 dropped, 0 corrupt
```

`scriptreplay` played it back with all six panels (checked with `-d 1000`, which divides every
delay by 1000; `-d 2` plays it at double speed).

## 3. Record, replay, compare and export a run (run here)

Record one request of the demo with `tensortrace record`, from two terminals:

```bash
# terminal 1: waits for the session, then records until the producer closes it
./build/release/bin/tensortrace record --session /tt_portfolio -o build/demo/demo.ttrc

# terminal 2: one request (prefill + 48 decode steps, all five anomalies), no TUI
./build/release/bin/tensortrace demo --headless --name /tt_portfolio --requests 1 --capacity 16384
```

`--capacity 16384` gives the ring more slots than the request's 8,086 packets, so even a
recorder that falls behind loses nothing. Output here, terminal 1:

```
tensortrace record: recording /tt_portfolio to build/demo/demo.ttrc (Ctrl+C stops)
tensortrace record: 8086 packets -> build/demo/demo.ttrc (36.1 MB): 0 dropped, 0 corrupt, 0 sanitized; the producer closed the session
```

and terminal 2 (the request took 5.1 s):

```
tensortrace-demo: tensortrace-demo/sim-16L, seed 42, 16 layers, 4 heads, prompt 28 + 48 decode tokens per request
tensortrace-demo: publishing to /tt_portfolio (capacity 16384, 165 packets per step)
tensortrace-demo: watch with:  tensortrace attach --session /tt_portfolio
tensortrace-demo: request 1 (tokens from 0)
tensortrace-demo: stopped after 49 steps, 8086 packets published (0 errors)
```

Record a second run with another seed the same way, for the comparison below:

```bash
./build/release/bin/tensortrace record --session /tt_portfolio -o build/demo/demo-seed7.ttrc
./build/release/bin/tensortrace demo --headless --name /tt_portfolio --requests 1 --capacity 16384 --seed 7
```

Replay the first recording into the six panels (`P` pauses, `Right` plays the next token,
`<` / `>` change the speed, `r` restarts, `q` quits):

```bash
./build/release/bin/tensortrace replay build/demo/demo.ttrc
```

Run here in a 120×36 pseudo-terminal: the replay played the whole run at ×1 to `REPLAY ENDED`,
and the SIGINT sent after 8 s restored the terminal, exited with status 130 and printed:

```
tensortrace: replay of build/demo/demo.ttrc: 8086 of 8086 packets (complete)
```

Compare a run with itself (identical: every gate passes) and with the other seed (every gate
fails):

```bash
./build/release/bin/tensortrace diff build/demo/demo.ttrc build/demo/demo.ttrc --max-l2 0 --min-cosine 1
./build/release/bin/tensortrace diff build/demo/demo.ttrc build/demo/demo-seed7.ttrc --max-l2 0.05 --min-cosine 0.999
```

Here the first exits with status 0:

```
GATES
  --max-l2 0             pass  largest relative L2 error 0 in model.layers.0
  --min-cosine 1         pass  lowest cosine similarity 1.00000000 in model.layers.0
result: pass (2 of 2 gates)
```

and the second with status 1, so a CI step fails on it (shortened: the full report has a row
per layer in each table):

```
tensortrace diff (B - A)
  A  build/demo/demo.ttrc
     tensortrace-demo/sim-16L, bf16, demo, cpu, seed 42; 8086 packets: 4067 layer statistics, 833 sketches, 49 steps
  B  build/demo/demo-seed7.ttrc
     tensortrace-demo/sim-16L, bf16, demo, cpu, seed 7; 8086 packets: 4067 layer statistics, 833 sketches, 49 steps
  aligned: 4067 layer statistics, 833 sketches, 49 steps; without a counterpart: A 0, B 0
  step time: A 40.08 ms, B 40.37 ms per step (+0.72%)

LAYER STATISTICS: B - A over the aligned calls (time inclusive; rms and |x| max relative)
...

ACTIVATION SKETCHES: B against A over the sampled values
LAYER                                     PAIRS   VALUES   SNR dB      COSINE     REL L2    MAX ABS  OUTLIERx  WORST
...
all layers                                  833   213246    -2.95  0.02047640      1.404      7.972     1.000

NON-FINITE VALUES (statistics NaN / Inf, sketch values)
  A: 3 NaN, 2 Inf, 2 in sketches
  B: 3 NaN, 2 Inf, 2 in sketches; first in model.layers.7.mlp

warning: the seeds differ (A 42, B 7)

GATES
  --max-l2 0.05          FAIL  largest relative L2 error 1.42852 in model.layers.13
  --min-cosine 0.999     FAIL  lowest cosine similarity -0.01096425 in model.layers.3
result: FAIL (2 of 2 gates failed)
```

Export the recording as a Perfetto trace:

```bash
./build/release/bin/tensortrace export build/demo/demo.ttrc     # writes build/demo/demo.perfetto.json
```

Output here:

```
tensortrace export: 8086 packets -> build/demo/demo.perfetto.json (perfetto: 49 steps, 4067 layer slices, 9 anomalies)
```

The file (2.1 MB) holds 4,179 events: 49 step slices and 4,067 layer slices, 49 samples of the
`step latency (ms)` counter and 9 anomaly instants. Seven are the scripted anomalies: the NaN,
the massive activation, the sink with its entropy collapse, the slow MLP, and the +Inf logits,
found in both the statistics and the activation sketch. The other two are latency spikes the
detector found in this machine's real timing (`model.layers.14.input_layernorm` at token 25,
`model.layers.6` at token 39), so their number varies from run to run.

## 4. A Perfetto UI screenshot (not run here)

1. Open <https://ui.perfetto.dev> and choose **Open trace file** in the sidebar (or drop the
   file on the page): pick `build/demo/demo.perfetto.json`. The UI loads the trace in the
   browser.
2. The trace has one process, `tensortrace-demo/sim-16L (bf16, cpu)`, with two threads,
   `prefill` and `decode`. Each step is a `prefill step` or `decode step` slice with the step's
   layer calls nested under it (the 16 blocks with their attention, MLP and norm calls inside,
   plus the embedding, the final norm and `lm_head`); `step latency (ms)` is a counter with one
   series per phase; the anomalies are process-scoped instants named `anomaly: <kinds>`, such
   as `anomaly: nan`.
3. Press `W` / `S` to zoom and `A` / `D` to pan to a decode step that carries an anomaly
   instant, then click a layer slice: its args (shape, dtype, timings, statistics, anomalies)
   appear in the details panel below the timeline.
4. Take the screenshot with the operating system's tool (Windows: `Win+Shift+S`; macOS:
   `Shift+Cmd+4`; GNOME: `PrtSc`).

## 5. Clean up

```bash
./build/release/bin/tensortrace list    # sessions still in shared memory: none
rm -rf build/demo
```
