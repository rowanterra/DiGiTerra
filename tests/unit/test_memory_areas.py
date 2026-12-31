"""The app keeps few memory areas on Linux, so its memory does not rise with the number of runs (2026-12-29)."""

import subprocess
import sys

import pytest

from core import memory_areas

PROGRAM = """
import ctypes, sys, threading
from core import memory_areas

if sys.argv[1] == "limited":
    assert memory_areas.keep_few_memory_areas()

# Threads that are alive together, each with memory of its own.
together = threading.Barrier(12)
def work():
    kept = [bytes(200) for _ in range(5000)]
    together.wait()
threads = [threading.Thread(target=work) for _ in range(12)]
[t.start() for t in threads]
[t.join() for t in threads]
print("counting", flush=True)
ctypes.CDLL(None).malloc_stats()
"""


def _areas(mode):
    done = subprocess.run([sys.executable, "-c", PROGRAM, mode], capture_output=True, text=True, timeout=60, check=True)
    return done.stderr.count("Arena ")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="The setting is of the C library of Linux.")
def test_threads_share_two_memory_areas(monkeypatch):
    monkeypatch.delenv("MALLOC_ARENA_MAX", raising=False)
    assert _areas("limited") <= memory_areas.MEMORY_AREAS < _areas("as it is")


def test_the_number_of_the_person_stays(monkeypatch):
    monkeypatch.setenv("MALLOC_ARENA_MAX", "8")
    assert memory_areas.keep_few_memory_areas() is False


def test_other_systems_are_left_as_they_are(monkeypatch):
    monkeypatch.delenv("MALLOC_ARENA_MAX", raising=False)
    monkeypatch.setattr(memory_areas.sys, "platform", "win32")
    assert memory_areas.keep_few_memory_areas() is False
