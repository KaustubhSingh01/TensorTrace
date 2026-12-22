"""``tensortrace-py`` (``python -m tensortrace``): the PyTorch runner's command line."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

import pytest
from conftest import REPO, ring_name
from ringdump import decoded, dump_ring, shm_path
from tensortrace import _ffi as F
from tensortrace import cli

linux = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="TensorTrace rings are POSIX shared memory (Linux)"
)


def python(*args: str, timeout: float = 60) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(REPO / "python"))
    return subprocess.run(
        [sys.executable, *args], capture_output=True, text=True, timeout=timeout, env=env
    )


def test_help_and_version_do_not_import_torch():
    code = "import sys, tensortrace.cli as c; c.build_parser(); print('torch' in sys.modules)"
    assert python("-c", code).stdout.strip() == "False"
    out = python("-m", "tensortrace", "run-hf", "--help")
    assert out.returncode == 0 and "--synthetic-tiny" in out.stdout and "--mode" in out.stdout
    version = python("-m", "tensortrace", "--version")
    assert version.returncode == 0 and version.stdout.strip() == "tensortrace-py 2.0.0"


@pytest.mark.parametrize(
    "argv",
    [
        ["run-hf"],  # neither --model nor --synthetic-tiny
        ["run-hf", "--model", "m", "--synthetic-tiny"],
        ["run-hf", "--synthetic-tiny", "--mode", "turbo"],
    ],
)
def test_argument_errors_exit_2(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    assert "usage:" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--max-new-tokens", "0"], "--max-new-tokens"),
        (["--capacity", "1000"], "--capacity"),
        (["--max-heads", "-1"], "--max-heads"),
        (["--session", "/bad name"], "--session"),
        (["--session", "/.."], "--session"),
        (["--prompt", ""], "prompt is empty"),
        (["--revision", "main"], "--revision"),
    ],
)
def test_invalid_values_exit_2_before_loading_anything(extra, message, capsys):
    assert cli.main(["run-hf", "--synthetic-tiny", *extra]) == 2
    assert message in capsys.readouterr().err


@linux
def test_synthetic_run_traces_into_the_ring(producer, ring_dump_exe, tmp_path, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    name = ring_name("cli")
    producer.session_open(4096, name)  # the CLI uses the open session and leaves it open
    prompt = "hello tensortrace"
    argv = ["run-hf", "--synthetic-tiny", "--tiny-layers", "2", "--mode", "deep"]
    argv += ["--prompt", prompt, "--max-new-tokens", "3", "--device", "cpu", "--json"]
    assert cli.main(argv) == 0
    io = capsys.readouterr()
    result = json.loads(io.out)
    assert f"into {name}" in io.err and f"tensortrace --session {name}" in io.err
    assert result["session"] == name and result["mode"] == "deep" and result["device"] == "cpu"
    assert result["model"] == "tensortrace/synthetic-tiny-qwen2-2L"
    assert result["attn_implementation"] == "eager" and result["errors"] == []
    assert (result["prompt_tokens"], result["generated_tokens"]) == (len(prompt), 3)
    assert result["steps"] == 3 and result["publish_errors"] == 0
    assert len(result["text"].split()) == 3

    dump = dump_ring(ring_dump_exe, name, tmp_path / "cli.jsonl")
    assert dump.returncode == 0 and dump.summary["read"] == result["packets"]
    assert producer.session_close() and not shm_path(name).exists()
    packets = [decoded(p) for p in dump.packets]
    meta = packets[0]
    assert meta["packet_type"] == F.PKT_SESSION_META and meta["aux_u64"] == 0  # --seed 0
    tbs = [p for p in packets if p["packet_type"] == F.PKT_TOKEN_BOUNDARY]
    assert [p["phase"] for p in tbs] == [F.PHASE_PREFILL, F.PHASE_DECODE, F.PHASE_DECODE]
    assert tbs[0]["sample_count"] == len(prompt)
    heads = [p for p in packets if p["packet_type"] == F.PKT_ATTN_HEAD]
    assert len(heads) == 3 * 2 * 4  # steps x layers x heads
    words = {i: b for i, b in meta["data_nz"]}
    raw = b"".join(
        words.get(i, 0).to_bytes(4, "little") for i in range((meta["data_count"] + 3) // 4)
    )
    manifest = json.loads(raw[: meta["data_count"]].decode("utf-8"))
    assert manifest["backend"] == "pytorch" and manifest["mode"] == "deep"
    assert manifest["prompt_tokens"] == len(prompt) and manifest["chat_template"] is False
    assert manifest["prompt_hash"].startswith("sha256:") and len(manifest["prompt_hash"]) == 23


@linux
def test_deep_mode_refuses_long_prompts(producer, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    argv = ["run-hf", "--synthetic-tiny", "--mode", "deep", "--device", "cpu", "--warmup", "0"]
    assert cli.main([*argv, "--prompt", "x" * 129]) == 2
    err = capsys.readouterr().err
    assert "129 tokens" in err and "--max-prompt-tokens" in err
    assert not producer.session_is_open()


@linux
def test_sigterm_removes_the_ring(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    name = ring_name("term")
    env = dict(os.environ, PYTHONPATH=str(REPO / "python"))
    argv = [sys.executable, "-m", "tensortrace", "run-hf", "--synthetic-tiny", "--device", "cpu"]
    argv += ["--max-new-tokens", "2", "--session", name, "--hold", "120", "--json"]
    proc = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 120
        while not shm_path(name).exists():
            assert proc.poll() is None, proc.communicate()
            assert time.monotonic() < deadline, "the ring never appeared"
            time.sleep(0.1)
        time.sleep(0.5)  # inside --hold now (or about to be)
        proc.send_signal(signal.SIGTERM)
        out, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode == 143, err
    assert not shm_path(name).exists(), "SIGTERM must unlink the ring"
    assert out == b""  # killed before the summary
