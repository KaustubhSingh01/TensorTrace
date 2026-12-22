"""``tensortrace-py export-parquet``: a recording as an Apache Parquet table, one row per packet.

The packets are decoded by the C++ ``tensortrace`` binary (``tensortrace export --format jsonl``),
so Python never mirrors the binary packet layout: this module reads the documented JSONL format
(a header line with the run manifest, then one object per packet) and writes typed columns with
pyarrow, which the ``[parquet]`` extra installs. A ``.jsonl`` file written by
``tensortrace export`` is accepted as input too.

Columns follow the JSONL members, flattened: ``stats.mean`` becomes ``mean``,
``attn_metrics.entropy`` becomes ``attn_entropy``, an attention tile becomes ``attn_rows``,
``attn_cols`` and the row-major ``attn_tile``, a sketch becomes ``sketch_stride``,
``sketch_count`` and ``sketch_values``. A field the packet does not carry is null, and so is a
NaN / Inf value (JSONL writes those as null). The run manifest and the source are in the file's
key-value metadata (``tensortrace.manifest``, ``tensortrace.source``, ...).

The binary is found as ``--tensortrace PATH``, else ``$TENSORTRACE_BIN``, else ``bin/tensortrace``
next to the library :func:`tensortrace._ffi.find_library` resolves (build tree and install
prefix), else ``tensortrace`` on ``PATH``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

from . import __version__

FORMAT = "tensortrace-parquet"
FORMAT_VERSION = 1
BATCH_ROWS = 4096
TTRC_MAGIC = b"TTRCFIL1"


class ExportUsageError(Exception):
    """Bad input, a missing dependency or an output that cannot be created (exit status 2)."""


class DamagedRecordingError(Exception):
    """The recording is damaged; the table holds every packet before the damage (exit status 1)."""


def _schema(pa):
    f32, u32, u64, i32 = pa.float32(), pa.uint32(), pa.uint64(), pa.int32()
    text = pa.string()
    return pa.schema(
        [
            ("type", text),
            ("packet_id", u64),
            ("t_mono_ns", u64),
            ("t_real_ns", u64),
            ("token", u64),
            ("phase", text),
            ("layer", text),
            ("layer_index", i32),
            ("kind", text),
            ("device", text),
            ("dtype", text),
            ("shape", pa.list_(pa.int64())),
            ("numel", u64),
            ("depth", u32),
            ("inclusive_ns", u64),
            ("exclusive_ns", u64),
            ("gpu_timed", pa.bool_()),
            ("latency_ns", u64),
            ("n_tokens", u32),
            ("mean", f32),
            ("std", f32),
            ("rms", f32),
            ("min", f32),
            ("max", f32),
            ("abs_max", f32),
            ("sparsity", f32),
            ("kurtosis", f32),
            ("sample_count", u32),
            ("nan_count", u32),
            ("inf_count", u32),
            ("attn_entropy", f32),
            ("attn_max", f32),
            ("attn_sink_mass", f32),
            ("attn_rows", u32),
            ("attn_cols", u32),
            ("attn_q_len", u32),
            ("attn_k_len", u32),
            ("attn_head", u32),
            ("attn_heads", u32),
            ("attn_downsampled", pa.bool_()),
            ("attn_tile", pa.list_(f32)),
            ("sketch_stride", u64),
            ("sketch_count", u32),
            ("sketch_values", pa.list_(f32)),
            ("model", text),
            ("n_layers", i32),
            ("seed", u64),
            ("manifest", text),
            ("extra_tag", text),
            ("anomaly_mask", u32),
            ("anomalies", pa.list_(text)),
            ("flags", pa.list_(text)),
        ]
    )


_TOP = (
    "type",
    "packet_id",
    "t_mono_ns",
    "t_real_ns",
    "token",
    "phase",
    "layer",
    "layer_index",
    "kind",
    "device",
    "dtype",
    "shape",
    "numel",
    "depth",
    "inclusive_ns",
    "exclusive_ns",
    "gpu_timed",
    "latency_ns",
    "n_tokens",
    "model",
    "n_layers",
    "seed",
    "extra_tag",
    "anomaly_mask",
    "anomalies",
    "flags",
)
_STATS = (
    "mean",
    "std",
    "rms",
    "min",
    "max",
    "abs_max",
    "sparsity",
    "kurtosis",
    "sample_count",
    "nan_count",
    "inf_count",
)


def flatten(obj: dict) -> dict:
    """One JSONL packet object as a row of the table (see the module docstring)."""
    row = {key: obj.get(key) for key in _TOP}
    stats = obj.get("stats") or {}
    for key in _STATS:
        row[key] = stats.get(key)
    metrics = obj.get("attn_metrics") or {}
    row["attn_entropy"] = metrics.get("entropy")
    row["attn_max"] = metrics.get("max")
    row["attn_sink_mass"] = metrics.get("sink_mass")
    attn = obj.get("attn")
    if attn:
        row["attn_rows"] = attn.get("rows")
        row["attn_cols"] = attn.get("cols")
        row["attn_q_len"] = attn.get("q_len")
        row["attn_k_len"] = attn.get("k_len")
        row["attn_head"] = attn.get("head")
        row["attn_heads"] = attn.get("heads")
        row["attn_downsampled"] = attn.get("downsampled")
        row["attn_tile"] = [v for r in attn.get("tile") or () for v in r]
    sketch = obj.get("sketch")
    if sketch:
        row["sketch_stride"] = sketch.get("stride")
        row["sketch_count"] = sketch.get("count")
        row["sketch_values"] = sketch.get("values")
        row["nan_count"] = sketch.get("nan_count")
        row["inf_count"] = sketch.get("inf_count")
    manifest = obj.get("manifest")
    if manifest is not None and not isinstance(manifest, str):
        manifest = json.dumps(manifest, separators=(",", ":"), ensure_ascii=False)
    row["manifest"] = manifest
    return row


def find_tensortrace(explicit: str | None = None) -> Path:
    """The ``tensortrace`` binary (see the module docstring)."""
    for source, value in (
        ("--tensortrace", explicit),
        ("TENSORTRACE_BIN", os.environ.get("TENSORTRACE_BIN")),
    ):
        if value:
            path = Path(value).expanduser()
            if not path.is_file() or not os.access(path, os.X_OK):
                raise ExportUsageError(f"{source}={value!r} is not an executable file")
            return path
    try:
        from . import _ffi

        candidate = _ffi.find_library().resolve().parents[1] / "bin" / "tensortrace"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    except Exception:  # no library: look on PATH
        pass
    found = shutil.which("tensortrace")
    if found:
        return Path(found)
    raise ExportUsageError(
        "cannot find the tensortrace binary: pass --tensortrace PATH or set TENSORTRACE_BIN"
    )


def _sniff(path: Path) -> str:
    try:
        with open(path, "rb") as f:
            head = f.read(8)
    except OSError as exc:
        raise ExportUsageError(f"cannot read {path}: {exc.strerror or exc}") from exc
    if head == TTRC_MAGIC:
        return "ttrc"
    if head.lstrip()[:1] == b"{":
        return "jsonl"
    raise ExportUsageError(f"{path}: neither a .ttrc recording nor a tensortrace JSONL file")


def _lines_from_ttrc(path: Path, exe: Path, failure: list[str]) -> Iterator[bytes]:
    cmd = [str(exe), "export", str(path), "--format", "jsonl", "-o", "-", "-q"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert proc.stdout is not None
        yield from proc.stdout
        err = proc.stderr.read().decode("utf-8", "replace").strip() if proc.stderr else ""
        rc = proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    if rc == 1:
        failure.append(err.removeprefix("tensortrace export: ") or "the recording is damaged")
    elif rc != 0:
        raise ExportUsageError(err.removeprefix("tensortrace export: ") or f"{exe} failed ({rc})")


def _lines_from_jsonl(path: Path) -> Iterator[bytes]:
    with open(path, "rb") as f:
        yield from f


def _open_output(path: Path, force: bool):
    flags = os.O_WRONLY | os.O_CREAT | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0)
    if force:
        if path.is_symlink():
            raise ExportUsageError(f"{path} is a symbolic link")
        if path.exists() and not path.is_file():
            raise ExportUsageError(f"{path} is not a regular file")
        flags |= os.O_TRUNC
    else:
        flags |= os.O_EXCL
    try:
        fd = os.open(path, flags, 0o600)
    except FileExistsError as exc:
        raise ExportUsageError(f"{path} exists (use --force to replace it)") from exc
    except OSError as exc:
        raise ExportUsageError(f"{path}: {exc.strerror or exc}") from exc
    os.fchmod(fd, 0o600)
    return os.fdopen(fd, "wb")


def default_output(path: Path) -> Path:
    name = path.name
    for ext in (".ttrc", ".jsonl"):
        if name.endswith(ext) and len(name) > len(ext):
            return path.with_name(name[: -len(ext)] + ".parquet")
    return path.with_name(name + ".parquet")


def export_parquet(
    src: str | os.PathLike[str],
    dst: str | os.PathLike[str] | None = None,
    *,
    force: bool = False,
    tensortrace: str | None = None,
) -> dict:
    """Writes ``src`` (a ``.ttrc`` recording or tensortrace JSONL) as Parquet; returns a summary.

    Raises :class:`ExportUsageError`, or :class:`DamagedRecordingError` after writing every packet
    before the damage."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ExportUsageError(
            "export-parquet needs pyarrow: pip install 'tensortrace[parquet]'"
        ) from exc
    src = Path(src)
    kind = _sniff(src)
    out = Path(dst) if dst is not None else default_output(src)
    if out.exists() and src.exists() and os.path.samefile(src, out):
        raise ExportUsageError(f"{out} is the input file itself")
    failure: list[str] = []
    lines = (
        _lines_from_ttrc(src, find_tensortrace(tensortrace), failure)
        if kind == "ttrc"
        else _lines_from_jsonl(src)
    )
    it = iter(lines)
    try:
        header = json.loads(next(it))
    except StopIteration as exc:
        if failure:
            raise DamagedRecordingError(failure[0]) from exc
        raise ExportUsageError(f"{src}: empty JSONL") from exc
    except ValueError as exc:
        raise ExportUsageError(f"{src}: the first line is not JSON") from exc
    if (
        not isinstance(header, dict)
        or header.get("type") != "header"
        or header.get("format") != "tensortrace-jsonl"
    ):
        raise ExportUsageError(f"{src}: the first line is not a tensortrace-jsonl header")
    if header.get("format_version") != 1:
        raise ExportUsageError(
            f"{src}: tensortrace-jsonl format_version {header.get('format_version')!r} "
            "is not supported (1 is)"
        )
    manifest = header.get("manifest")
    schema = _schema(pa).with_metadata(
        {
            "tensortrace.format": FORMAT,
            "tensortrace.format_version": str(FORMAT_VERSION),
            "tensortrace.version": __version__,
            "tensortrace.source": src.name,
            "tensortrace.manifest": json.dumps(manifest, separators=(",", ":"), ensure_ascii=False),
        }
    )
    rows: list[dict] = []
    packets = 0
    f = _open_output(out, force)
    ok = False
    try:
        with pq.ParquetWriter(f, schema) as writer:
            for raw in it:
                if not raw.strip():
                    continue
                try:
                    obj = json.loads(raw)
                except ValueError as exc:
                    raise ExportUsageError(f"{src}: packet {packets + 1} is not JSON") from exc
                rows.append(flatten(obj))
                packets += 1
                if len(rows) >= BATCH_ROWS:
                    writer.write_table(pa.Table.from_pylist(rows, schema=schema))
                    rows.clear()
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=schema))
        ok = True
    finally:
        f.close()
        if not ok:
            out.unlink(missing_ok=True)
    summary = {"input": str(src), "output": str(out), "packets": packets, "complete": not failure}
    if failure:
        raise DamagedRecordingError(f"{failure[0]}; {out} holds the {packets} packets before it")
    return summary


def main(args) -> int:
    """The ``export-parquet`` subcommand (see :mod:`tensortrace.cli`)."""
    try:
        summary = export_parquet(
            args.input, args.output, force=args.force, tensortrace=args.tensortrace
        )
    except DamagedRecordingError as exc:
        print(f"tensortrace-py export-parquet: {exc}", file=sys.stderr)
        return 1
    except ExportUsageError as exc:
        print(f"tensortrace-py export-parquet: {exc}", file=sys.stderr)
        return 2
    if not args.quiet:
        print(
            f"tensortrace-py export-parquet: {summary['packets']} packets -> {summary['output']}",
            file=sys.stderr,
        )
    return 0
