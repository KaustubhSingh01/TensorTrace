"""Reading rings back with the production C++ ``ShmReader`` (``tt_ring_dump``) in tests.

``tt_ring_dump`` writes every ``PacketPayload`` field losslessly: floats as IEEE-754 bit
patterns, the name and tag bytes as hex, data[] as ``[index, bits]`` pairs of non-zero words.
"""

from __future__ import annotations

import ctypes
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

FLOAT_FIELDS = (
    "mean",
    "stddev",
    "rms",
    "min_val",
    "max_val",
    "abs_max",
    "sparsity",
    "kurtosis",
    "attn_entropy",
    "attn_max",
    "attn_sink_mass",
    "aux_f32",
)


@dataclass
class Dump:
    returncode: int
    events: list[dict]
    packets: list[dict]
    stderr: str

    @property
    def summary(self) -> dict:
        return self.events[-1]


def parse_events(stdout: str) -> list[dict]:
    return [json.loads(line) for line in stdout.splitlines() if line.strip()]


def read_packets(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def dump_ring(
    exe: Path, name: str, out: Path, timeout_ms: int = 10000, jsonl: Path | None = None
) -> Dump:
    """Reads ring ``name`` until caught up. With ``jsonl``, also writes the production JSONL
    export of the packets there (``tt_ring_dump --jsonl``)."""
    extra = ["--jsonl", str(jsonl)] if jsonl is not None else []
    proc = subprocess.run(
        [str(exe), "--name", name, "--out", str(out), "--until", "caught-up"]
        + ["--timeout-ms", str(timeout_ms), *extra],
        capture_output=True,
        text=True,
        timeout=timeout_ms / 1000 + 30,
    )
    return Dump(proc.returncode, parse_events(proc.stdout), read_packets(out), proc.stderr)


def from_bits(bits: int) -> float:
    return ctypes.c_float.from_buffer(ctypes.c_uint32(bits)).value


def shm_path(name: str) -> Path:
    return Path("/dev/shm") / name.lstrip("/")


def text_of(hex_bytes: str) -> str:
    """A NUL-padded name or tag field as text."""
    return bytes.fromhex(hex_bytes).split(b"\0", 1)[0].decode("utf-8", "replace")


def decoded(packet: dict) -> dict:
    """``packet`` with floats as Python floats, ``name`` / ``tag`` as text and ``data`` as a
    list of ``data_count`` floats (absent words are 0.0)."""
    out = dict(packet)
    for field in FLOAT_FIELDS:
        if field in out:
            out[field] = from_bits(out[field])
    out["name"] = text_of(packet["layer_name_hex"])
    out["tag"] = text_of(packet["extra_tag_hex"])
    words = {index: bits for index, bits in packet.get("data_nz", [])}
    out["data"] = [from_bits(words.get(i, 0)) for i in range(packet.get("data_count", 0))]
    return out
