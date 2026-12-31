"""One open copy of the desktop application for each user of a computer.

The first copy locks a file and listens on a port of this computer. A later start finds
the lock taken, asks the first copy to bring its window to the front, and ends. The
operating system releases the lock when a process ends, also after a crash, so a file
that was left behind never stops a start.

desktop_app.py calls this module before the application is imported. The import takes
several seconds, and two quick clicks would otherwise both pass a later check.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import re
import secrets
import socket
import sys
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# The first copy can be busy with its imports for some seconds before it answers.
WAIT_SECONDS = 30.0
_ANSWER_SECONDS = 5.0
_ANSWER = b"DiGiTerra is open"
_LARGEST_REQUEST = 4096


def _tell_the_windows_setup() -> None:
    """Hold the name that build/windows_setup.iss looks for (AppMutex), until this process ends.

    The setup and the uninstaller then ask the user to close DiGiTerra before they change its files.
    """
    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.CreateMutexW(None, False, "DiGiTerra_is_open")


class NoAnswer(Exception):
    """Another copy has the lock and did not answer."""


class OneWindow:
    """The lock and the listener of the copy that has the window."""

    def __init__(self, folder: Path):
        # A home folder on Linux can be shared by several computers, and each has its own window.
        host = re.sub(r"[^A-Za-z0-9-]", "_", socket.gethostname()) if sys.platform.startswith("linux") else ""
        name = f"open_window_{host}" if host else "open_window"
        self._lock_path = folder / f"{name}.lock"
        self._address_path = folder / f"{name}.json"
        self._lock = None
        self._listener = None
        self._token = secrets.token_hex(16)
        # Called with the launch id of the later start. None while the application is imported.
        # An exception means that there is no window to show, and the later start tries again.
        self.on_later_start = None

    def start(self, wait: float = WAIT_SECONDS) -> bool:
        """True for the copy that opens the window, False when another copy was asked to show its window.

        Raises NoAnswer when another copy keeps the lock and does not answer.
        """
        deadline = time.monotonic() + wait
        while True:
            try:
                locked = self._take_lock()
            except OSError as error:
                # Some network drives have no locks. The application then starts as before.
                logger.warning("The check for an open window is off: %s", error)
                return True
            if locked:
                self._listen()
                return True
            if self._ask_the_open_copy():
                return False
            if time.monotonic() >= deadline:
                raise NoAnswer
            time.sleep(0.1)

    def close(self) -> None:
        """Let the next start open a window. Called when the window of this copy has closed."""
        listener, self._listener = self._listener, None
        if listener is not None:
            listener.close()
        lock, self._lock = self._lock, None
        if lock is not None:
            lock.close()

    def _take_lock(self) -> bool:
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock = open(self._lock_path, "a+b")  # noqa: SIM115  The file stays open as long as the window.
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                # A process that is forked from this one does not inherit a lock of this kind,
                # so a worker that outlives a crash does not keep the lock.
                fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            lock.close()
            if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                return False
            raise
        self._lock = lock
        _tell_the_windows_setup()
        return True

    def _listen(self) -> None:
        try:
            listener = socket.create_server(("127.0.0.1", 0))
            address = {"port": listener.getsockname()[1], "token": self._token, "pid": os.getpid()}
            partial = self._address_path.with_suffix(".part")
            partial.unlink(missing_ok=True)
            # Only this user can read the token, so another user cannot move the window.
            with open(os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as fh:
                json.dump(address, fh)
            os.replace(partial, self._address_path)
        except OSError as error:
            logger.warning("A later start cannot show this window: %s", error)
            return
        self._listener = listener
        threading.Thread(target=self._answer, args=(listener,), daemon=True, name="digiterra-one-window").start()

    def _answer(self, listener) -> None:
        while True:
            try:
                connection, _ = listener.accept()
            except OSError:
                if self._listener is not listener:
                    return
                time.sleep(0.1)
                continue
            try:
                with connection:
                    connection.settimeout(_ANSWER_SECONDS)
                    request = json.loads(_read_line(connection))
                    if not secrets.compare_digest(str(request["token"]), self._token):
                        continue
                    show = self.on_later_start
                    if show is not None:
                        show(str(request.get("launch") or ""))
                    connection.sendall(_ANSWER + b"\n")
            except Exception as error:
                logger.warning("A request to show the window failed: %s", error)

    def _ask_the_open_copy(self) -> bool:
        try:
            address = json.loads(self._address_path.read_text(encoding="utf-8"))
            _let_it_come_to_the_front(int(address["pid"]))
            request = {"token": address["token"], "launch": _launch_id()}
            with socket.create_connection(("127.0.0.1", int(address["port"])), timeout=_ANSWER_SECONDS) as connection:
                connection.sendall(json.dumps(request).encode() + b"\n")
                return _read_line(connection) == _ANSWER
        except (OSError, ValueError, KeyError, TypeError):
            # The copy has not written its address yet, or the address is of an ended copy.
            return False


def _read_line(connection) -> bytes:
    data = b""
    while not data.endswith(b"\n") and len(data) < _LARGEST_REQUEST:
        part = connection.recv(_LARGEST_REQUEST)
        if not part:
            break
        data += part
    return data.strip()


def _launch_id() -> str:
    """The id that a Linux desktop gives to a click. With it, the desktop lets the open window take the focus."""
    return os.environ.get("XDG_ACTIVATION_TOKEN") or os.environ.get("DESKTOP_STARTUP_ID") or ""


def _let_it_come_to_the_front(pid: int) -> None:
    """Windows lets only the program that was clicked change the front window. Give that right to the open copy."""
    if os.name == "nt":
        import ctypes

        ctypes.windll.user32.AllowSetForegroundWindow(ctypes.c_ulong(pid))


def bring_to_front(window, launch: str = "") -> None:
    """Show a window of the window library in front of the other windows, also when it was minimized."""
    if window is None or window.native is None:
        return  # The window is about to open, and it opens in front.
    if sys.platform == "win32":
        _windows_to_front(window.native.Handle.ToInt64())
    elif sys.platform == "darwin":
        _macos_to_front(window.native)
    else:
        _linux_to_front(window, launch)


def _windows_to_front(handle: int) -> None:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32")
    user32.GetLastActivePopup.restype = wintypes.HWND
    for ask in (user32.IsIconic, user32.GetLastActivePopup, user32.SetForegroundWindow):
        ask.argtypes = (wintypes.HWND,)
    user32.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)
    if user32.IsIconic(handle):
        user32.ShowWindow(handle, 9)  # SW_RESTORE keeps a window maximized that was maximized before.
    # An open dialog of the window, such as the Save dialog, takes the focus in its place.
    user32.SetForegroundWindow(user32.GetLastActivePopup(handle) or handle)


def _macos_to_front(native) -> None:
    import AppKit
    from PyObjCTools import AppHelper

    def show():
        if native.isMiniaturized():
            native.deminiaturize_(None)
        native.makeKeyAndOrderFront_(None)
        AppKit.NSApplication.sharedApplication().activateIgnoringOtherApps_(True)

    AppHelper.callAfter(show)


def _linux_to_front(window, launch: str) -> None:
    if hasattr(window.native, "windowState"):
        _qt_to_front(window.native, launch)
        return
    if launch and hasattr(window.native, "set_startup_id"):
        from gi.repository import GLib

        GLib.idle_add(window.native.set_startup_id, launch)
    window.restore()


def _qt_to_front(native, launch: str) -> None:
    from qtpy.QtCore import Qt, QTimer

    def show():
        if launch:
            # Qt gives this id to a Wayland desktop with the next request for the focus.
            os.environ["XDG_ACTIVATION_TOKEN"] = launch
        # A window that was maximized stays maximized.
        native.setWindowState(native.windowState() & ~Qt.WindowMinimized | Qt.WindowActive)
        native.show()
        native.raise_()
        native.activateWindow()

    # The request arrives in a thread of its own, and only the thread of the window may change it.
    QTimer.singleShot(0, native, show)
