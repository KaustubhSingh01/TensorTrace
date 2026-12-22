"""``tensortrace-py``: run a causal language model under the PyTorch tracer.

    tensortrace-py run-hf --model Qwen/Qwen2.5-0.5B-Instruct --prompt "Why is the sky blue?"
    tensortrace-py run-hf --model ./my-local-model --mode deep --max-new-tokens 16
    tensortrace-py run-hf --synthetic-tiny --mode deep        # offline, nothing downloaded
    tensortrace-py export-parquet run.ttrc -o run.parquet      # needs the [parquet] extra

``--model`` takes any Hugging Face model id or local directory; nothing is assumed about which
models exist. ``--synthetic-tiny`` builds a small random Qwen2-architecture model instead,
with a byte-level stand-in tokenizer, for offline tests and demos.

Watch it live from another terminal with ``tensortrace`` (it attaches to the newest session)
or ``tensortrace --session NAME`` (the name is printed when tracing starts). The ring exists
while the run lasts: ``--hold SECONDS`` keeps it open afterwards.

Exit status: 0 success, 1 runtime failure (model load, device, tracer; export-parquet: a
damaged recording, converted up to the damage), 2 usage error, 130 / 143 / 129 after SIGINT /
SIGTERM / SIGHUP (hooks removed and the ring unlinked first).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import sys
import threading
import time
from collections.abc import Sequence

from . import __version__

DEFAULT_PROMPT = "Explain in two sentences what the attention layers of a transformer do."
DEEP_PROMPT_LIMIT = 128  # deep mode materialises [heads, Q, K] attention per layer
_SIGNAL_EXIT = {
    getattr(signal, name): code
    for name, code in (("SIGTERM", 143), ("SIGHUP", 129))
    if hasattr(signal, name)
}


class UsageError(Exception):
    """Bad command-line input (exit status 2)."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tensortrace-py",
        description="Trace a PyTorch causal language model into a TensorTrace session.",
    )
    parser.add_argument("--version", action="version", version=f"tensortrace-py {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    run = sub.add_parser(
        "run-hf",
        help="generate text with a Hugging Face causal LM while tracing it",
        description=(
            "Load a causal LM with transformers (or the offline synthetic tiny model), generate "
            "from a prompt and publish every step to a TensorTrace ring. Attach the TUI with "
            "`tensortrace` or `tensortrace --session NAME`."
        ),
    )
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", metavar="ID_OR_PATH", help="Hugging Face model id or directory")
    source.add_argument(
        "--synthetic-tiny",
        action="store_true",
        help="a small random Qwen2-architecture model built locally (nothing is downloaded)",
    )
    run.add_argument("--revision", help="model revision (branch, tag or commit) for --model")
    run.add_argument(
        "--local-files-only", action="store_true", help="never download; use the local HF cache"
    )
    run.add_argument("--tiny-layers", type=int, default=4, help="layers of --synthetic-tiny")
    run.add_argument("--mode", choices=("fast", "deep"), default="fast", help="default: fast")
    text = run.add_mutually_exclusive_group()
    text.add_argument("--prompt", help="prompt text (default: a short question)")
    text.add_argument("--prompt-file", metavar="PATH", help="read the prompt from a UTF-8 file")
    run.add_argument(
        "--chat",
        choices=("auto", "on", "off"),
        default="auto",
        help="apply the tokenizer's chat template (auto: when it has one)",
    )
    run.add_argument("--max-new-tokens", type=int, default=32, help="default: 32")
    run.add_argument(
        "--max-prompt-tokens",
        type=int,
        default=None,
        help=f"refuse longer prompts (default: {DEEP_PROMPT_LIMIT} in deep mode, no limit in fast "
        "mode; 0 = no limit)",
    )
    run.add_argument("--device", default="auto", help="auto (CUDA if available), cpu, cuda, cuda:N")
    run.add_argument(
        "--dtype", choices=("auto", "bf16", "f16", "f32"), default="auto", help="default: auto"
    )
    run.add_argument(
        "--attn",
        choices=("auto", "eager", "sdpa"),
        default="auto",
        help="attention implementation (auto: eager in deep mode, the model's default in fast)",
    )
    run.add_argument("--do-sample", action="store_true", help="sample instead of greedy decoding")
    run.add_argument("--seed", type=int, default=0, help="torch seed, recorded in the session")
    run.add_argument("--session", metavar="NAME", help="ring name, e.g. /tt_run (default: new)")
    run.add_argument("--capacity", type=int, default=4096, help="ring slots (default: 4096)")
    run.add_argument("--max-heads", type=int, default=4, help="attention heads drawn (deep mode)")
    run.add_argument("--max-samples", type=int, default=65536, help="values sampled per output")
    run.add_argument("--warmup", type=int, default=1, help="untraced warm-up runs (default: 1)")
    run.add_argument(
        "--hold", type=float, default=0.0, help="keep the ring open this many seconds afterwards"
    )
    run.add_argument("--json", action="store_true", help="print a JSON summary on stdout")

    pq = sub.add_parser(
        "export-parquet",
        help="convert a recording to an Apache Parquet table (one row per packet)",
        description=(
            "Convert a .ttrc recording (tensortrace record), or JSONL from tensortrace export, to "
            "Apache Parquet: one row per packet, typed columns, the run manifest in the file "
            "metadata. Needs the [parquet] extra (pyarrow); .ttrc files are decoded by the "
            "tensortrace binary."
        ),
    )
    pq.add_argument("input", metavar="FILE", help=".ttrc recording or tensortrace JSONL")
    pq.add_argument(
        "-o",
        "--output",
        metavar="PATH",
        help="output file (default: FILE with .ttrc / .jsonl replaced by .parquet)",
    )
    pq.add_argument("--force", action="store_true", help="replace an existing output file")
    pq.add_argument(
        "--tensortrace",
        metavar="PATH",
        help="the tensortrace binary (default: $TENSORTRACE_BIN, bin/ next to the library, PATH)",
    )
    pq.add_argument("-q", "--quiet", action="store_true", help="no summary line on stderr")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help(sys.stderr)
        return 2
    handled = _SIGNAL_EXIT if threading.current_thread() is threading.main_thread() else {}
    previous = {s: signal.getsignal(s) for s in handled}
    for sig in handled:
        signal.signal(sig, _raise_exit)
    try:
        if args.command == "export-parquet":
            from . import parquet_export

            return parquet_export.main(args)
        return run_hf(args)
    except UsageError as exc:
        print(f"tensortrace-py: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("tensortrace-py: interrupted", file=sys.stderr)
        return 130
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _raise_exit(signum: int, frame: object) -> None:
    raise SystemExit(_SIGNAL_EXIT.get(signum, 1))  # unwinds: hooks removed, ring unlinked


def _check(args: argparse.Namespace) -> None:
    if args.max_new_tokens < 1:
        raise UsageError("--max-new-tokens must be at least 1")
    if args.max_prompt_tokens is not None and args.max_prompt_tokens < 0:
        raise UsageError("--max-prompt-tokens must be >= 0")
    if not 1 <= args.tiny_layers <= 64:
        raise UsageError("--tiny-layers must be in [1, 64]")
    if args.warmup < 0 or args.hold < 0:
        raise UsageError("--warmup and --hold must be >= 0")
    if args.synthetic_tiny and (args.revision or args.local_files_only):
        raise UsageError("--revision / --local-files-only apply to --model")
    cap = args.capacity
    if not 16 <= cap <= (1 << 20) or cap & (cap - 1):
        raise UsageError("--capacity must be a power of two in [16, 1048576]")
    if not 0 <= args.max_heads <= 0xFFFF:
        raise UsageError("--max-heads must be in [0, 65535]")
    if not 1 <= args.max_samples <= (1 << 24):
        raise UsageError("--max-samples must be in [1, 16777216]")
    if args.session is not None:
        if not args.session.startswith("/"):
            args.session = "/" + args.session  # like `tensortrace --session`
        if not _valid_session(args.session):
            raise UsageError("--session must be /NAME: 1 to 62 characters of [A-Za-z0-9_.-]")


def _valid_session(name: str) -> bool:
    """The rule of the C library (``tt::is_valid_shm_name``)."""
    body = name[1:]
    ok = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")
    return 1 <= len(body) <= 62 and body not in (".", "..") and all(c in ok for c in body)


def _prompt_text(args: argparse.Namespace) -> str:
    if args.prompt_file:
        try:
            with open(args.prompt_file, encoding="utf-8") as f:
                return f.read()
        except OSError as exc:
            raise UsageError(f"cannot read --prompt-file: {exc}") from exc
    return DEFAULT_PROMPT if args.prompt is None else args.prompt


def run_hf(args: argparse.Namespace) -> int:
    _check(args)
    prompt = _prompt_text(args)
    if not prompt:
        raise UsageError("the prompt is empty")

    import torch  # heavy imports only once the arguments are known to be valid

    from . import _ffi as F
    from . import torch_hook

    device = _device(torch, args.device)
    dtype = _dtype(torch, args.dtype, device)
    attn = args.attn if args.attn != "auto" else ("eager" if args.mode == "deep" else None)

    t_load = time.perf_counter()
    try:
        model, tokenizer = _load(torch, torch_hook, args, dtype, attn)
        model.to(device).eval()
    except UsageError:
        raise
    except Exception as exc:  # download / format / memory errors: report, do not trace
        print(f"tensortrace-py: could not load the model: {exc}", file=sys.stderr)
        return 1
    load_s = time.perf_counter() - t_load

    ids, mask, chat = _encode(torch, tokenizer, model, prompt, args)
    limit = args.max_prompt_tokens
    if limit is None:
        limit = DEEP_PROMPT_LIMIT if args.mode == "deep" else 0
    n_prompt = int(ids.shape[1])
    if limit and n_prompt > limit:
        raise UsageError(
            f"the prompt is {n_prompt} tokens; the limit is {limit} (--max-prompt-tokens). "
            "Deep mode materialises [heads, queries, keys] attention for every layer: raise the "
            "limit deliberately or use --mode fast"
        )
    prompt_hash = "sha256:" + hashlib.sha256(_id_bytes(ids)).hexdigest()[:16]
    ids, mask = ids.to(device), mask.to(device)
    gen_kwargs = {"attention_mask": mask, "do_sample": args.do_sample}
    pad = getattr(tokenizer, "pad_token_id", None) if tokenizer is not None else None
    eos = getattr(tokenizer, "eos_token_id", None) if tokenizer is not None else None
    if pad is not None or eos is not None:
        gen_kwargs["pad_token_id"] = pad if pad is not None else eos

    with torch.inference_mode():
        for _ in range(args.warmup):  # CUDA context, cuBLAS handles, HF's own lazy hooks
            model.generate(ids[:, : min(n_prompt, 8)], max_new_tokens=2, **_warm(gen_kwargs, ids))
        _sync(torch, device)

    model_id = model.config._name_or_path
    manifest = {
        "backend": "pytorch",
        "quant": "none",
        "prompt_hash": prompt_hash,
        "prompt_tokens": n_prompt,
        "max_new_tokens": args.max_new_tokens,
        "chat_template": chat,
        "do_sample": args.do_sample,
    }
    torch.manual_seed(args.seed)
    tracer = torch_hook.Tracer(
        model,
        args.mode,
        capacity=args.capacity,
        shm_name=args.session,
        max_heads=args.max_heads,
        max_samples=args.max_samples,
        model_id=model_id,
        seed=args.seed,
        manifest=manifest,
    )
    try:
        tracer.install()
    except (F.TensorTraceError, OSError, ValueError) as exc:
        print(f"tensortrace-py: could not start tracing: {exc}", file=sys.stderr)
        return 1
    try:
        session = tracer.session_name
        print(
            f"tensortrace-py: tracing {model_id} ({args.mode} mode, {device}, "
            f"{str(dtype).replace('torch.', '')}) into {session}\n"
            f"tensortrace-py: watch it with: tensortrace --session {session}",
            file=sys.stderr,
        )
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(ids, max_new_tokens=args.max_new_tokens, **gen_kwargs)
        _sync(torch, device)
        elapsed = time.perf_counter() - t0
        if args.hold:
            time.sleep(args.hold)
        summary = tracer.summary()
    finally:
        tracer.remove()  # hooks off, ring closed: also on errors, Ctrl+C and SIGTERM / SIGHUP

    new = out[0, n_prompt:].tolist()
    if tokenizer is not None:
        text = tokenizer.decode(new, skip_special_tokens=True)
    else:
        text = " ".join(str(t) for t in new)
    result = {
        "model": model_id,
        "mode": args.mode,
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "attn_implementation": getattr(model.config, "_attn_implementation", None),
        "session": session,
        "prompt_tokens": n_prompt,
        "generated_tokens": len(new),
        "text": text,
        "load_s": round(load_s, 3),
        "generate_s": round(elapsed, 4),
        "tokens_per_s": round(len(new) / elapsed, 2) if elapsed > 0 else None,
        **summary,
    }
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(text)
        print(
            f"tensortrace-py: {len(new)} tokens in {elapsed:.2f} s "
            f"({result['tokens_per_s']} tokens/s incl. tracing); {summary['steps']} steps, "
            f"{summary['packets']} packets, {summary['publish_errors']} publish errors",
            file=sys.stderr,
        )
    return 1 if summary["errors"] else 0


def _device(torch, spec: str):
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        device = torch.device(spec)
    except (RuntimeError, ValueError) as exc:
        raise UsageError(f"invalid --device {spec!r}: {exc}") from exc
    if device.type == "cuda" and not torch.cuda.is_available():
        raise UsageError("--device cuda: no CUDA device is available")
    if device.type not in ("cpu", "cuda"):
        raise UsageError(f"--device {spec!r}: only cpu and cuda are supported")
    return device


def _dtype(torch, spec: str, device):
    if spec == "auto":
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float32
    return {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}[spec]


def _load(torch, torch_hook, args: argparse.Namespace, dtype, attn: str | None):
    if args.synthetic_tiny:
        model = torch_hook.synthetic_tiny_model(
            seed=args.seed,
            layers=args.tiny_layers,
            attn_implementation=attn or "sdpa",
            dtype=dtype,
        )
        return model, None
    import transformers

    common = {"revision": args.revision, "local_files_only": args.local_files_only}
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, **common)
    kwargs = dict(common, dtype=dtype)
    if attn is not None:
        kwargs["attn_implementation"] = attn
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    return model, tokenizer


def _encode(torch, tokenizer, model, prompt: str, args: argparse.Namespace):
    """(input_ids [1, n], attention_mask, chat_template_used)."""
    if tokenizer is None:  # --synthetic-tiny: bytes -> ids 2..255 (0 = pad, 1 = bos)
        vocab = int(model.config.vocab_size)
        ids = torch.tensor([[2 + b % (vocab - 2) for b in prompt.encode("utf-8")]])
        return ids, torch.ones_like(ids), False
    has_template = bool(getattr(tokenizer, "chat_template", None))
    if args.chat == "on" and not has_template:
        raise UsageError("--chat on: this tokenizer has no chat template")
    if args.chat == "on" or (args.chat == "auto" and has_template):
        enc = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        return enc["input_ids"], enc["attention_mask"], True
    enc = tokenizer(prompt, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"], False


def _warm(gen_kwargs: dict, ids) -> dict:
    out = dict(gen_kwargs)
    out["attention_mask"] = gen_kwargs["attention_mask"][:, : min(int(ids.shape[1]), 8)]
    return out


def _sync(torch, device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _id_bytes(ids) -> bytes:
    return b"".join(int(t).to_bytes(4, "little") for t in ids[0].tolist())


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
