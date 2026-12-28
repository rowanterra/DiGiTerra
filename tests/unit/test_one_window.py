"""The desktop application has one window: a second start shows the open one and ends."""

import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import one_window as module
from core.one_window import NoAnswer, OneWindow

ROOT = Path(__file__).resolve().parents[2]

# A copy that holds the window until it is ended, and prints what it did.
COPY = """
import sys, time
from pathlib import Path
from core.one_window import OneWindow
copy = OneWindow(Path(sys.argv[1]))
copy.on_later_start = lambda launch: print("shown", launch, flush=True)
if not copy.start():
    print("ended", flush=True)
    sys.exit(0)
print("window", flush=True)
time.sleep(60)
"""


def _start_copy(folder):
    return subprocess.Popen(
        [sys.executable, "-c", COPY, str(folder)], cwd=ROOT, stdout=subprocess.PIPE, text=True, encoding="utf-8"
    )


@pytest.fixture
def copies(tmp_path):
    started = []

    def start():
        started.append(_start_copy(tmp_path))
        return started[-1]

    yield start
    for process in started:
        process.kill()
        process.wait()
        process.stdout.close()


@pytest.fixture
def first(tmp_path):
    copy = OneWindow(tmp_path)
    assert copy.start(wait=0)
    yield copy
    copy.close()


def test_a_second_start_shows_the_open_window_and_ends(copies, monkeypatch):
    monkeypatch.delenv("XDG_ACTIVATION_TOKEN", raising=False)
    monkeypatch.setenv("DESKTOP_STARTUP_ID", "click-7")
    first = copies()
    assert first.stdout.readline().strip() == "window"
    second = copies()
    assert second.stdout.readline().strip() == "ended"
    assert second.wait(20) == 0
    assert first.stdout.readline().split() == ["shown", "click-7"]
    assert first.poll() is None


def test_starts_at_the_same_moment_give_one_window(copies):
    lines = [process.stdout.readline().strip() for process in [copies() for _ in range(6)]]
    assert sorted(lines) == ["ended"] * 5 + ["window"]


def test_a_killed_copy_does_not_stop_the_next_start(copies, tmp_path):
    first = copies()
    assert first.stdout.readline().strip() == "window"
    first.kill()
    first.wait()
    assert list(tmp_path.glob("*.lock")) and list(tmp_path.glob("*.json")), "the crash leaves both files"
    assert copies().stdout.readline().strip() == "window"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="the system has no fork")
def test_a_worker_that_outlives_the_copy_does_not_keep_the_lock(copies, tmp_path):
    code = COPY.replace(
        "time.sleep(60)", "import os\nchild = os.fork()\nif child: print(child, flush=True)\ntime.sleep(60)"
    )
    process = subprocess.Popen([sys.executable, "-c", code, str(tmp_path)], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    assert process.stdout.readline().strip() == "window"
    child = int(process.stdout.readline())
    process.kill()
    process.wait()
    try:
        assert copies().stdout.readline().strip() == "window"
    finally:
        os.kill(child, 9)
        process.stdout.close()


def test_a_start_after_the_window_closed_opens_a_window(first, tmp_path, copies):
    first.close()
    assert copies().stdout.readline().strip() == "window"


def test_a_start_while_the_window_closes_waits_and_opens_its_own(first, copies):
    """The open copy has no window any more, so it does not answer, and the later start takes the lock."""
    asked = threading.Event()

    def closed(_launch):
        asked.set()
        raise RuntimeError("the window has closed")

    first.on_later_start = closed
    later = copies()
    assert asked.wait(30)
    first.close()
    assert later.stdout.readline().strip() == "window"


def test_the_open_copy_answers_while_it_is_still_starting(first, copies):
    assert first.on_later_start is None
    assert copies().stdout.readline().strip() == "ended"


def test_a_copy_that_does_not_answer_is_reported(copies, tmp_path):
    first = copies()
    assert first.stdout.readline().strip() == "window"
    address = next(tmp_path.glob("*.json"))
    address.write_text(json.dumps({"port": 1, "token": "x", "pid": first.pid}), encoding="utf-8")
    with pytest.raises(NoAnswer):
        OneWindow(tmp_path).start(wait=0.5)


@pytest.mark.parametrize("sent", [b'{"token": "wrong"}\n', b"GET / HTTP/1.1\r\n\r\n", b"[]\n", b"\xff\xfe\n"])
def test_a_request_without_the_token_moves_no_window(first, tmp_path, sent):
    shown = []
    first.on_later_start = shown.append
    address = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    with socket.create_connection(("127.0.0.1", address["port"]), timeout=10) as connection:
        connection.sendall(sent)
        try:
            assert connection.recv(100) == b""
        except ConnectionError:
            pass  # The other side closed with unread data.
    assert shown == []
    # The next request still has an answer.
    assert first._ask_the_open_copy() is True
    assert len(shown) == 1


@pytest.mark.skipif(os.name == "nt", reason="the folder of a Windows user is private")
def test_only_the_user_can_read_the_address(first, tmp_path):
    assert next(tmp_path.glob("*.json")).stat().st_mode & 0o077 == 0


def test_a_folder_without_locks_does_not_stop_the_start(tmp_path, monkeypatch):
    def refuse(self):
        raise OSError(95, "Operation not supported")

    monkeypatch.setattr(OneWindow, "_take_lock", refuse)
    assert OneWindow(tmp_path).start(wait=0) is True


def test_the_window_of_the_application_is_shown_and_a_closed_one_is_not(monkeypatch):
    webview = pytest.importorskip("webview")
    from core import desktop

    shown = []
    monkeypatch.setattr(desktop, "bring_to_front", lambda window, launch: shown.append((window, launch)))
    monkeypatch.setattr(desktop, "_window_has_opened", threading.Event())
    monkeypatch.setattr(webview, "windows", [])
    desktop.show_the_open_window("a")
    assert shown == [], "the window is about to open"
    monkeypatch.setattr(webview, "windows", ["window"])
    desktop.show_the_open_window("b")
    assert shown == [("window", "b")]
    desktop._window_has_opened.set()
    monkeypatch.setattr(webview, "windows", [])
    with pytest.raises(desktop.WindowClosed):
        desktop.show_the_open_window("c")


def test_the_lock_goes_when_the_window_closes(monkeypatch):
    from core import desktop

    order = []
    guard = SimpleNamespace(on_later_start=None, close=lambda: order.append("released"))
    monkeypatch.setattr(desktop, "_open_window", lambda: order.append("window"))
    desktop.main(guard)
    assert order == ["window", "released"]
    assert guard.on_later_start is desktop.show_the_open_window


def test_the_check_comes_before_the_import_of_the_application():
    source = (ROOT / "desktop_app.py").read_text(encoding="utf-8")
    assert source.index("freeze_support()") < source.index("one_window.start()") < source.index("from core.desktop")
    started = time.monotonic()
    code = (
        "import sys; import core.one_window, python_scripts.config; "
        "print([m for m in ('pandas', 'sklearn', 'flask', 'webview') if m in sys.modules])"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
    assert time.monotonic() - started < 30


def test_a_window_that_does_not_exist_yet_is_left_alone():
    module.bring_to_front(None)
    module.bring_to_front(SimpleNamespace(native=None))
