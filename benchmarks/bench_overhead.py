#!/usr/bin/env python3
"""Overhead and correctness of the PyTorch tracer (PLAN P4.3, audit gap S3-6).

Generates the same greedy continuation without a tracer (baseline), with the fast-mode tracer
and with the deep-mode tracer, and reports per mode: tokens/s, time to first token (TTFT),
inter-token latency (ITL) p50 / p95 / p99, peak VRAM (CUDA) or peak RSS (CPU), and whether
the generated token IDs equal the baseline's exactly.

    # offline, CPU: a randomly initialised multi-layer Qwen2-architecture model
    TENSORTRACE_LIB=build/release/lib/libtensortrace_hook.so \\
        .venv/bin/python benchmarks/bench_overhead.py --synthetic --device cpu

    # a real model from the local Hugging Face cache, bf16 on the GPU
    TENSORTRACE_LIB=build/release/lib/libtensortrace_hook.so \\
        .venv/bin/python benchmarks/bench_overhead.py --model Qwen/Qwen2.5-0.5B-Instruct \\
        --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-files-only \\
        --device cuda --dtype bf16

Method
  * One model, loaded once with eager attention (deep mode needs the attention weights), so
    the three modes differ only by the tracer.
  * Warm-up generations before anything is timed (CUDA context, cuBLAS handles, allocator).
  * ``--rounds`` rounds; each runs every mode once, in an order rotated per round, so slow
    drift (clocks, temperature) does not favour one mode.
  * One run: [install the tracer] -> an untimed 2-token generation -> synchronize -> the timed
    greedy generation of exactly ``--new-tokens`` tokens -> synchronize -> [remove it].
  * Token times come from a transformers streamer: ``generate()`` hands it every new token as
    a CPU tensor (on CUDA a device sync), so each timestamp marks a token that exists on the
    host. TTFT = the first token's time from the start of ``generate()``; ITL = the gaps
    between consecutive tokens, pooled over the rounds; tok/s = new tokens / the median wall
    time of ``generate()`` (prefill included); overhead = the median over the rounds of
    (mode wall time / baseline wall time of the same round) - 1.
  * Percentiles: linear interpolation between order statistics (``statistics.quantiles``,
    inclusive).
  * On CUDA, ``nvidia-smi --loop-ms`` samples the SM / memory clocks, P-state, power draw and
    limit, temperature, utilisation and clock-event (throttle) reasons while each run is
    timed; the samples are kept with the run. Clocks are reported as measured, never adjusted.

Output: ``<out-dir>/<label>.json`` (configuration, environment, every run with its token IDs
and samples, the per-mode summary) and ``<out-dir>/RESULTS.md``, regenerated from every JSON
file in the directory (``--table-only`` regenerates it without running anything). Nothing is
estimated: a configuration that was not run has no table.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCHEMA = "tensortrace-bench-overhead/1"
MODES = ("baseline", "fast", "deep")
DEFAULT_PROMPT = "Explain in two sentences what the attention layers of a transformer do."
REPO = Path(__file__).resolve().parents[1]
SMI_FIELDS = (
    "pstate",
    "clocks.sm",
    "clocks.max.sm",
    "clocks.mem",
    "clocks.max.mem",
    "power.draw",
    "enforced.power.limit",
    "temperature.gpu",
    "utilization.gpu",
    "memory.used",
    "clocks_event_reasons.active",
    "clocks_event_reasons.sw_power_cap",
    "clocks_event_reasons.hw_slowdown",
    "clocks_event_reasons.hw_thermal_slowdown",
    "clocks_event_reasons.sw_thermal_slowdown",
)


# ---- measurement helpers --------------------------------------------------------------------
class TokenClock:
    """A ``generate()`` streamer recording when each new token reaches the host. The first
    ``put()`` carries the prompt and is not a generated token."""

    def __init__(self) -> None:
        self.times_ns: list[int] = []
        self._prompt_seen = False

    def put(self, value: object) -> None:
        now = time.perf_counter_ns()
        if not self._prompt_seen:
            self._prompt_seen = True
            return
        self.times_ns.append(now)

    def end(self) -> None:
        pass


def percentiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None, "p99": None}
    if len(values) == 1:
        return {"p50": values[0], "p95": values[0], "p99": values[0]}
    q = statistics.quantiles(values, n=100, method="inclusive")
    return {"p50": q[49], "p95": q[94], "p99": q[98]}


def reset_peak_rss() -> bool:
    """Resets the kernel's peak-RSS counter (VmHWM) of this process (Linux >= 4.0)."""
    try:
        with open("/proc/self/clear_refs", "w", encoding="ascii") as f:
            f.write("5")
        return True
    except OSError:
        return False


def peak_rss_mib() -> float | None:
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def _smi_value(text: str) -> object:
    text = text.strip()
    try:
        return float(text) if "." in text else int(text)
    except ValueError:
        return text  # "P0", "Active", "Not Active", "[N/A]", "0x0000000000000004"


def smi_query(index: int) -> dict[str, object] | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    fields = ("name", "driver_version", *SMI_FIELDS)
    try:
        out = subprocess.run(
            [
                exe,
                f"--id={index}",
                f"--query-gpu={','.join(fields)}",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    values = [v.strip() for v in out.split(",")]
    if len(values) != len(fields):
        return {"unparsed": out}
    return {k: _smi_value(v) for k, v in zip(fields, values, strict=True)}


class GpuSampler:
    """``nvidia-smi --loop-ms`` writing to a temporary file while a run is timed. The first
    sample is awaited before timing starts, so the samples cover the whole timed region."""

    def __init__(self, index: int | None, period_ms: int) -> None:
        self.index = index
        self.period_ms = period_ms
        self.samples: list[dict[str, object]] = []
        self._proc: subprocess.Popen | None = None
        self._file = None

    def __enter__(self) -> GpuSampler:
        exe = shutil.which("nvidia-smi") if self.index is not None else None
        if exe is None:
            return self
        self._file = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
        self._proc = subprocess.Popen(
            [
                exe,
                f"--id={self.index}",
                f"--query-gpu={','.join(SMI_FIELDS)}",
                "--format=csv,noheader,nounits",
                f"--loop-ms={self.period_ms}",
            ],
            stdout=self._file,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 15.0
        while os.fstat(self._file.fileno()).st_size == 0 and time.monotonic() < deadline:
            if self._proc.poll() is not None:
                break
            time.sleep(0.02)
        return self

    def __exit__(self, *exc: object) -> None:
        if self._proc is None or self._file is None:
            return
        self._proc.terminate()
        try:
            self._proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        self._file.seek(0)
        for line in self._file.read().splitlines():
            values = [v.strip() for v in line.split(",")]
            if len(values) == len(SMI_FIELDS):
                self.samples.append(
                    {k: _smi_value(v) for k, v in zip(SMI_FIELDS, values, strict=True)}
                )
        self._file.close()


# ---- model -----------------------------------------------------------------------------------
def load(args: argparse.Namespace, torch, device, dtype):
    """(model, input_ids, attention_mask, description)."""
    from tensortrace import torch_hook

    if args.synthetic:
        model = torch_hook.synthetic_tiny_model(
            seed=args.seed,
            layers=args.syn_layers,
            hidden=args.syn_hidden,
            heads=args.syn_heads,
            kv_heads=args.syn_kv_heads,
            intermediate=args.syn_intermediate,
            vocab=args.syn_vocab,
            max_positions=max(512, args.prompt_bytes + args.new_tokens + 8),
            attn_implementation="eager",
            dtype=dtype,
        )
        vocab = int(model.config.vocab_size)
        text = (DEFAULT_PROMPT * (1 + args.prompt_bytes // len(DEFAULT_PROMPT)))[
            : args.prompt_bytes
        ]
        ids = torch.tensor([[2 + b % (vocab - 2) for b in text.encode("utf-8")]])
        mask = torch.ones_like(ids)
        desc = {
            "model": (
                f"synthetic Qwen2 {args.syn_layers}L x {args.syn_hidden} "
                f"(heads {args.syn_heads}/{args.syn_kv_heads}, ffn {args.syn_intermediate}, "
                f"vocab {args.syn_vocab}, seed {args.seed})"
            ),
            "model_id": model.config._name_or_path or "tensortrace/synthetic",
            "revision": None,
            "parameters": sum(p.numel() for p in model.parameters()),
            "prompt": f"{args.prompt_bytes} bytes of the default prompt as token IDs",
            "chat_template": False,
        }
    else:
        import transformers

        common = {"revision": args.revision, "local_files_only": args.local_files_only}
        tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, **common)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            args.model, dtype=dtype, attn_implementation="eager", **common
        )
        enc = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        ids, mask = enc["input_ids"], enc["attention_mask"]
        desc = {
            "model": args.model,
            "model_id": args.model,
            "revision": args.revision,
            "parameters": sum(p.numel() for p in model.parameters()),
            "prompt": args.prompt,
            "chat_template": True,
        }
    model.to(device).eval()
    return model, ids.to(device), mask.to(device), desc


# ---- one run ---------------------------------------------------------------------------------
def run_once(ctx: dict, mode: str, round_index: int, order: int) -> dict:
    torch, model, device = ctx["torch"], ctx["model"], ctx["device"]
    ids, mask, n = ctx["ids"], ctx["mask"], ctx["new_tokens"]
    cuda = device.type == "cuda"

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize(device)

    def generate(tokens: int, streamer: TokenClock | None = None):
        with torch.inference_mode():
            return model.generate(
                ids,
                attention_mask=mask,
                max_new_tokens=tokens,
                min_new_tokens=tokens,
                streamer=streamer,
                **ctx["gen_kwargs"],
            )

    tracer = None
    if mode != "baseline":
        from tensortrace import torch_hook

        tracer = torch_hook.Tracer(
            model,
            mode,
            model_id=ctx["desc"]["model_id"],
            manifest={"benchmark": "bench_overhead", "round": round_index},
        )
        tracer.install()
    try:
        generate(2)  # untimed: the tracer's first step, lazily created buffers
        sync()
        gc.collect()
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
            rss_reset = None
        else:
            rss_reset = reset_peak_rss()
        clock = TokenClock()
        with GpuSampler(ctx["gpu_index"], ctx["smi_period_ms"]) as gpu:
            sync()
            t0 = time.perf_counter_ns()
            out = generate(n, clock)
            sync()
            t1 = time.perf_counter_ns()
        if cuda:
            peak = torch.cuda.max_memory_allocated(device) / 2**20
        else:
            peak = peak_rss_mib()
        summary = tracer.summary() if tracer is not None else None
    finally:
        if tracer is not None:
            tracer.remove()

    tokens = out[0, ids.shape[1] :].tolist()
    times = clock.times_ns
    return {
        "round": round_index,
        "order": order,
        "mode": mode,
        "wall_s": (t1 - t0) / 1e9,
        "generated": len(tokens),
        "ttft_ms": (times[0] - t0) / 1e6 if times else None,
        "itl_ms": [(b - a) / 1e6 for a, b in zip(times, times[1:], strict=False)],
        "peak_mib": peak,
        "peak_kind": "vram_allocated" if cuda else ("rss" if rss_reset else "rss_process_peak"),
        "tokens": tokens,
        "tracer": summary,
        "gpu_samples": gpu.samples,
    }


def first_mismatch(tokens: list[int], reference: list[int]) -> int | None:
    """Index of the first token that differs from ``reference`` (the shorter length when one
    is a prefix of the other); None when the two are identical."""
    if tokens == reference:
        return None
    for i, (a, b) in enumerate(zip(tokens, reference, strict=False)):
        if a != b:
            return i
    return min(len(tokens), len(reference))


def summarize(runs: list[dict], modes: list[str]) -> dict:
    baseline = {r["round"]: r for r in runs if r["mode"] == "baseline"}
    reference = None
    if baseline:
        reference = baseline[min(baseline)]["tokens"]
    out = {}
    for mode in modes:
        mine = sorted((r for r in runs if r["mode"] == mode), key=lambda r: r["round"])
        if not mine:
            continue
        walls = [r["wall_s"] for r in mine]
        median_wall = statistics.median(walls)
        new_tokens = mine[0]["generated"]
        ratios = [
            r["wall_s"] / baseline[r["round"]]["wall_s"] for r in mine if r["round"] in baseline
        ]
        itl = [x for r in mine for x in r["itl_ms"]]
        ttft = [r["ttft_ms"] for r in mine if r["ttft_ms"] is not None]
        if reference is None:
            match = None
        else:
            mismatches = [first_mismatch(r["tokens"], reference) for r in mine]
            match = {
                "runs": len(mine),
                "identical": sum(m is None for m in mismatches),
                "first_mismatch": next((m for m in mismatches if m is not None), None),
            }
        tracer = [r["tracer"] for r in mine if r["tracer"]]
        samples = [s for r in mine for s in r["gpu_samples"]]
        out[mode] = {
            "runs": len(mine),
            "new_tokens": new_tokens,
            "wall_s": {"median": median_wall, "min": min(walls), "max": max(walls)},
            "tokens_per_s": new_tokens / median_wall if median_wall > 0 else None,
            "overhead_pct": (statistics.median(ratios) - 1.0) * 100.0 if ratios else None,
            "ttft_ms": statistics.median(ttft) if ttft else None,
            "itl_ms": {**percentiles(itl), "samples": len(itl)},
            "peak_mib": max(r["peak_mib"] for r in mine if r["peak_mib"] is not None)
            if any(r["peak_mib"] is not None for r in mine)
            else None,
            "peak_kind": mine[0]["peak_kind"],
            "greedy_match": match,
            "tracer": {
                "packets_per_run": statistics.median(t["packets"] for t in tracer),
                "publish_errors": sum(t["publish_errors"] for t in tracer),
                "steps_per_run": statistics.median(t["steps"] for t in tracer),
                "timing": tracer[0]["timing"],
                "hooked_modules": tracer[0]["hooked_modules"],
                "errors": sorted({e for t in tracer for e in t["errors"]}),
            }
            if tracer
            else None,
            "gpu": gpu_summary(samples),
        }
    return out


def gpu_summary(samples: list[dict]) -> dict | None:
    if not samples:
        return None

    def numbers(key: str) -> list[float]:
        return [float(s[key]) for s in samples if isinstance(s.get(key), int | float)]

    def span(key: str) -> dict | None:
        v = numbers(key)
        return {"min": min(v), "median": statistics.median(v), "max": max(v)} if v else None

    return {
        "samples": len(samples),
        "pstates": sorted({str(s.get("pstate")) for s in samples}),
        "sm_clock_mhz": span("clocks.sm"),
        "sm_clock_max_mhz": span("clocks.max.sm"),
        "mem_clock_mhz": span("clocks.mem"),
        "power_draw_w": span("power.draw"),
        "power_limit_w": span("enforced.power.limit"),
        "temperature_c": span("temperature.gpu"),
        "utilization_pct": span("utilization.gpu"),
        "sw_power_cap_active": sum(
            str(s.get("clocks_event_reasons.sw_power_cap")) == "Active" for s in samples
        ),
        "thermal_or_hw_slowdown_active": sum(
            any(
                str(s.get(k)) == "Active"
                for k in (
                    "clocks_event_reasons.hw_slowdown",
                    "clocks_event_reasons.hw_thermal_slowdown",
                    "clocks_event_reasons.sw_thermal_slowdown",
                )
            )
            for s in samples
        ),
        "event_reasons": sorted({str(s.get("clocks_event_reasons.active")) for s in samples}),
    }


# ---- report ----------------------------------------------------------------------------------
def _fmt(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value:,.{digits}f}"


def table(result: dict) -> str:
    cfg, summary = result["config"], result["summary"]
    lines = [
        f"### {result['label']}",
        "",
        f"{cfg['model']} · {cfg['device_name']} · {cfg['dtype']} · {cfg['attn_implementation']} "
        f"attention · prompt {cfg['prompt_tokens']} tokens · {cfg['new_tokens']} new tokens "
        f"(greedy) · {cfg['rounds']} rounds · {result['created_utc']} · commit "
        f"`{(result['git_commit'] or 'unknown')[:7]}`",
        "",
        "| Backend / Model | Mode | tok/s | Overhead % | TTFT (ms) | ITL p50/p95/p99 (ms) "
        "| Peak VRAM / RSS | Greedy Match |",
        "|---|---|---|---|---|---|---|---|",
    ]
    backend = f"PyTorch {cfg['device']} {cfg['dtype']} / {cfg['short_model']}"
    for mode, s in summary.items():
        itl = s["itl_ms"]
        peak_kind = {"vram_allocated": "VRAM", "rss": "RSS"}.get(s["peak_kind"], "RSS (process)")
        if mode == "baseline":
            overhead = "0.0 (reference)"
            m = s["greedy_match"]
            match = f"reference ({m['identical']}/{m['runs']} runs identical)" if m else "—"
        else:
            overhead = "—" if s["overhead_pct"] is None else f"{s['overhead_pct']:+.1f}"
            m = s["greedy_match"]
            if m is None:
                match = "—"
            elif m["identical"] == m["runs"]:
                match = f"exact ({m['runs']}/{m['runs']} runs)"
            else:
                match = (
                    f"MISMATCH ({m['identical']}/{m['runs']} identical, first at token "
                    f"{m['first_mismatch']})"
                )
        lines.append(
            f"| {backend} | {mode} | {_fmt(s['tokens_per_s'], 2)} | {overhead} | "
            f"{_fmt(s['ttft_ms'])} | {_fmt(itl['p50'], 2)} / {_fmt(itl['p95'], 2)} / "
            f"{_fmt(itl['p99'], 2)} | {_fmt(s['peak_mib'], 0)} MiB {peak_kind} | {match} |"
        )
    gpu = [s["gpu"] for s in summary.values() if s.get("gpu")]
    if gpu:
        lines += ["", gpu_line(gpu)]
    return "\n".join(lines)


def _span_text(spans: list[dict | None], unit: str, digits: int) -> str:
    present = [s for s in spans if s]
    if not present:
        return "n/a"
    lo, hi = min(s["min"] for s in present), max(s["max"] for s in present)
    if lo == hi:
        return f"{lo:.{digits}f} {unit}"
    return f"{lo:.{digits}f}–{hi:.{digits}f} {unit}"


def gpu_line(gpu: list[dict]) -> str:
    total = sum(g["samples"] for g in gpu)
    capped = sum(g["sw_power_cap_active"] for g in gpu)
    slow = sum(g["thermal_or_hw_slowdown_active"] for g in gpu)
    pstates = ", ".join(sorted({p for g in gpu for p in g["pstates"]}))
    return (
        f"GPU while timed ({total} `nvidia-smi` samples over every mode): SM clock "
        f"{_span_text([g['sm_clock_mhz'] for g in gpu], 'MHz', 0)} (max "
        f"{_span_text([g['sm_clock_max_mhz'] for g in gpu], 'MHz', 0)}), memory clock "
        f"{_span_text([g['mem_clock_mhz'] for g in gpu], 'MHz', 0)}, P-state {pstates}, "
        f"power draw {_span_text([g['power_draw_w'] for g in gpu], 'W', 1)} (enforced limit "
        f"{_span_text([g['power_limit_w'] for g in gpu], 'W', 1)}), utilisation "
        f"{_span_text([g['utilization_pct'] for g in gpu], '%', 0)}, temperature "
        f"{_span_text([g['temperature_c'] for g in gpu], '°C', 0)}; software power cap "
        f"active in {capped}/{total} samples, thermal / hardware slowdown in {slow}/{total}."
    )


def write_results_md(out_dir: Path) -> Path:
    results = []
    for path in sorted(out_dir.glob("*.json")):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("schema") == SCHEMA:
            results.append(data)
    body = [
        "# TensorTrace tracer overhead",
        "",
        "Generated by `benchmarks/bench_overhead.py` from the JSON files in this directory "
        "(raw runs, token IDs, environment and `nvidia-smi` samples); every number below was "
        "measured, nothing is extrapolated. Method: see the script's docstring. tok/s = new "
        "tokens / median wall time of `generate()` (prefill included); overhead = median over "
        "the rounds of the per-round wall-time ratio to the baseline; ITL percentiles pool every "
        "round; peak VRAM = `torch.cuda.max_memory_allocated`, peak RSS = `VmHWM` reset before "
        "each timed run.",
        "",
    ]
    for data in results:
        body += [table(data), ""]
    path = out_dir / "RESULTS.md"
    path.write_text("\n".join(body).rstrip("\n") + "\n", encoding="utf-8")
    return path


# ---- main ------------------------------------------------------------------------------------
def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def cpu_model() -> str | None:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = p.add_mutually_exclusive_group()
    src.add_argument("--model", help="Hugging Face model id or local path")
    src.add_argument(
        "--synthetic",
        action="store_true",
        help="a randomly initialised Qwen2-architecture model (offline; see --syn-*)",
    )
    p.add_argument("--revision", help="model revision (commit) to load")
    p.add_argument("--local-files-only", action="store_true", help="never download")
    p.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N (default cpu)")
    p.add_argument("--dtype", choices=("f32", "bf16", "f16"), default="f32")
    p.add_argument("--prompt", default=DEFAULT_PROMPT, help="user message (chat template)")
    p.add_argument("--prompt-bytes", type=int, default=64, help="--synthetic prompt length")
    p.add_argument("--new-tokens", type=int, default=32, help="tokens generated per run")
    p.add_argument("--rounds", type=int, default=3, help="rounds of every mode")
    p.add_argument("--warmup", type=int, default=2, help="untimed generations before round 1")
    p.add_argument(
        "--modes", default=",".join(MODES), help="comma-separated subset of " + ",".join(MODES)
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--syn-layers", type=int, default=8)
    p.add_argument("--syn-hidden", type=int, default=256)
    p.add_argument("--syn-heads", type=int, default=8)
    p.add_argument("--syn-kv-heads", type=int, default=2)
    p.add_argument("--syn-intermediate", type=int, default=1024)
    p.add_argument("--syn-vocab", type=int, default=4096)
    p.add_argument("--smi-period-ms", type=int, default=250, help="nvidia-smi sampling period")
    p.add_argument("--label", help="result file name (default: from model, device and dtype)")
    p.add_argument(
        "--out-dir", type=Path, default=REPO / "benchmarks" / "results", help="results directory"
    )
    p.add_argument(
        "--table-only", action="store_true", help="only regenerate RESULTS.md from the JSON files"
    )
    args = p.parse_args(argv)
    if args.table_only:
        return args
    if not args.synthetic and not args.model:
        p.error("one of --model or --synthetic is required")
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if not modes or any(m not in MODES for m in modes) or len(set(modes)) != len(modes):
        p.error(f"--modes must be a subset of {','.join(MODES)}")
    if "baseline" not in modes:
        p.error("--modes needs baseline: overhead and greedy match are relative to it")
    args.modes = [m for m in MODES if m in modes]
    for name in ("new_tokens", "rounds", "prompt_bytes", "smi_period_ms"):
        if getattr(args, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be >= 1")
    if args.warmup < 0:
        p.error("--warmup must be >= 0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.table_only:
        print(write_results_md(args.out_dir))
        return 0

    import tensortrace
    import torch
    import transformers

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("bench_overhead: --device cuda but no CUDA device is available", file=sys.stderr)
        return 2
    dtype = {"f32": torch.float32, "bf16": torch.bfloat16, "f16": torch.float16}[args.dtype]
    model, ids, mask, desc = load(args, torch, device, dtype)
    cuda = device.type == "cuda"
    gpu_index = (device.index or 0) if cuda else None
    gen_kwargs = {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.0}
    pad = getattr(model.generation_config, "pad_token_id", None)
    eos = getattr(model.generation_config, "eos_token_id", None)
    if pad is None and eos is not None:
        gen_kwargs["pad_token_id"] = eos[0] if isinstance(eos, list) else eos
    ctx = {
        "torch": torch,
        "model": model,
        "device": device,
        "ids": ids,
        "mask": mask,
        "new_tokens": args.new_tokens,
        "gen_kwargs": gen_kwargs,
        "desc": desc,
        "gpu_index": gpu_index,
        "smi_period_ms": args.smi_period_ms,
    }
    short = "synthetic" if args.synthetic else args.model.rsplit("/", 1)[-1]
    label = args.label or f"{short}-{device.type}-{args.dtype}".lower().replace(" ", "-")
    print(
        f"bench_overhead: {desc['model']} on {device} ({args.dtype}), prompt {ids.shape[1]} "
        f"tokens, {args.new_tokens} new tokens, {args.rounds} rounds of {', '.join(args.modes)}",
        file=sys.stderr,
    )
    smi_before = smi_query(gpu_index) if cuda else None

    for _ in range(args.warmup):
        with torch.inference_mode():
            model.generate(
                ids,
                attention_mask=mask,
                max_new_tokens=min(args.new_tokens, 8),
                min_new_tokens=min(args.new_tokens, 8),
                **gen_kwargs,
            )
        if cuda:
            torch.cuda.synchronize(device)

    runs = []
    for r in range(args.rounds):
        order = args.modes[r % len(args.modes) :] + args.modes[: r % len(args.modes)]
        for i, mode in enumerate(order):
            run = run_once(ctx, mode, r, i)
            runs.append(run)
            print(
                f"bench_overhead: round {r + 1}/{args.rounds} {mode:8s} "
                f"{run['generated']} tokens in {run['wall_s']:.3f} s, TTFT "
                f"{_fmt(run['ttft_ms'])} ms",
                file=sys.stderr,
            )

    smi_after = smi_query(gpu_index) if cuda else None
    summary = summarize(runs, args.modes)
    script = Path(__file__).resolve()
    result = {
        "schema": SCHEMA,
        "label": label,
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "git_commit": git_commit(),
        "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "argv": [
            script.relative_to(REPO).as_posix(),
            *(argv if argv is not None else sys.argv[1:]),
        ],
        "config": {
            **desc,
            "short_model": short,
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if cuda else cpu_model(),
            "dtype": args.dtype,
            "attn_implementation": getattr(model.config, "_attn_implementation", None),
            "prompt_tokens": int(ids.shape[1]),
            "new_tokens": args.new_tokens,
            "rounds": args.rounds,
            "warmup": args.warmup,
            "modes": args.modes,
            "generation": gen_kwargs,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "tensortrace": tensortrace.__version__,
            "torch_threads": torch.get_num_threads(),
            "cpu": cpu_model(),
            "cpu_count": os.cpu_count(),
            "kernel": platform.release(),
        },
        "gpu": {"before": smi_before, "after": smi_after} if cuda else None,
        "summary": summary,
        "runs": runs,
    }
    path = args.out_dir / f"{label}.json"
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    md = write_results_md(args.out_dir)
    print(table(result), file=sys.stdout)
    print(f"bench_overhead: wrote {path} and {md}", file=sys.stderr)
    bad = [
        m
        for m, s in summary.items()
        if m != "baseline"
        and (
            s["greedy_match"] is None
            or s["greedy_match"]["identical"] != s["greedy_match"]["runs"]
            or (s["tracer"] or {}).get("publish_errors")
        )
    ]
    base = summary.get("baseline", {}).get("greedy_match")
    if base and base["identical"] != base["runs"]:
        bad.append("baseline (not deterministic)")
    if bad:
        print(f"bench_overhead: FAILED correctness: {', '.join(bad)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
