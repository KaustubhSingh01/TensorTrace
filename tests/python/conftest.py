"""Shared pytest configuration.

``TENSORTRACE_LIB`` must name the library of the CMake preset under test. Unless it is set, it
defaults to ``build/<TENSORTRACE_PRESET or release>/lib/libtensortrace_hook.so`` (never the
pre-v2 ``build/lib``). The C++ ring-dump helper is taken from the same build tree
(``build/<preset>/bin/tt_ring_dump``) unless ``TENSORTRACE_RING_DUMP`` is set.
"""

from __future__ import annotations

import itertools
import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PRESET = os.environ.get("TENSORTRACE_PRESET", "release")

if sys.platform.startswith("linux"):
    os.environ.setdefault(
        "TENSORTRACE_LIB", str(REPO / "build" / PRESET / "lib" / "libtensortrace_hook.so")
    )

_ring_counter = itertools.count(1)


def ring_name(tag: str) -> str:
    """A unique POSIX shared-memory name for one test ring."""
    return f"/tt_pytest_{os.getpid()}_{tag}_{next(_ring_counter)}"


@pytest.fixture(scope="session")
def ffi():
    """The verified libtensortrace_hook.so of the preset under test."""
    from tensortrace import _ffi

    lib_path = Path(os.environ["TENSORTRACE_LIB"])
    if not lib_path.is_file():
        pytest.fail(f"TENSORTRACE_LIB={lib_path} does not exist: build the '{PRESET}' preset first")
    lib = _ffi.load()
    assert lib.path == lib_path.resolve(), (lib.path, lib_path)
    return lib


@pytest.fixture(scope="session")
def ring_dump_exe(ffi) -> Path:
    explicit = os.environ.get("TENSORTRACE_RING_DUMP", "")
    path = Path(explicit) if explicit else ffi.path.parents[1] / "bin" / "tt_ring_dump"
    if not path.is_file():
        pytest.fail(f"{path} not found: build the 'tt_ring_dump' target of the same preset")
    return path


@pytest.fixture
def producer(ffi) -> Iterator[object]:
    """The process-wide producer session: closed (ring unlinked) before and after the test."""
    ffi.session_close()
    try:
        yield ffi
    finally:
        ffi.session_close()
