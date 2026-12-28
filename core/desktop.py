"""
Desktop launcher: Flask in a thread + pywebview window.
Save-file dialogs via js_api (DesktopApi). See docs/CONFIGURATION.md.
"""

import errno
import logging
import os
import re
import socket
import sys
import threading
import time
import traceback
from pathlib import Path

import webview

from core.files import (
    HeldCopyGone,
    as_it_is_now,
    copy_beside_then_replace,
    remove_unfinished_saves,
    windows_name_problem,
)
from core.flask_app import create_app
from core.model_change import refusal_of_a_saved_file
from core.one_window import bring_to_front
from python_scripts import config

APP_SUPPORT_DIR = config.APP_SUPPORT_DIR
LOG_DIR = config.LOG_DIR
LOG_FILE = LOG_DIR / "digiterra.log"


def default_save_directory() -> str:
    """Folder the Save dialog opens in: Downloads when it exists, else home.

    Without a directory the GTK dialog on Linux opens in the working folder.
    """
    home = Path.home()
    for downloads in (_downloads_folder_of_the_system(), home / "Downloads"):
        if downloads is not None and downloads.is_dir():
            return str(downloads)
    return str(home)


def _downloads_folder_of_the_system() -> Path | None:
    """The Downloads folder that the system names, or None. The folder can be moved to another place."""
    try:
        if sys.platform == "win32":
            return _windows_downloads_folder()
        if sys.platform.startswith("linux"):
            return _linux_downloads_folder()
    except Exception as error:
        logging.warning("The system did not name a Downloads folder: %s", error)
    return None


def _windows_downloads_folder() -> Path | None:
    """Ask Windows for the known folder Downloads (SHGetKnownFolderPath)."""
    import ctypes
    import uuid

    # FOLDERID_Downloads
    folder_id = (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID("374DE290-123F-4565-9164-39C4925E467B").bytes_le)
    ask = ctypes.windll.shell32.SHGetKnownFolderPath
    ask.argtypes = (ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
    ask.restype = ctypes.c_long
    release = ctypes.windll.ole32.CoTaskMemFree
    release.argtypes = (ctypes.c_void_p,)
    text = ctypes.c_void_p()
    try:
        if ask(ctypes.byref(folder_id), 0, None, ctypes.byref(text)) != 0 or not text.value:
            return None
        return Path(ctypes.wstring_at(text.value))
    finally:
        release(text)


def _linux_downloads_folder() -> Path | None:
    """Read XDG_DOWNLOAD_DIR from the user-dirs file. An account can have no such file."""
    settings = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "user-dirs.dirs"
    if not settings.is_file():
        return None
    named = re.search(r'^\s*XDG_DOWNLOAD_DIR="(.+)"\s*$', settings.read_text(encoding="utf-8"), re.MULTILINE)
    if named is None:
        return None
    folder = Path(named.group(1).replace("$HOME", str(Path.home()), 1))
    return folder if folder.is_absolute() else None


class _IgnoreUnsupportedResult(logging.Filter):
    """Drop the pywebview GTK message "Unsupported result type". WebKit logs it
    when a bridge call returns a value it does not convert; the save still
    completes."""

    def filter(self, record: logging.LogRecord) -> bool:
        text = record.getMessage()
        if record.exc_info and record.exc_info[1] is not None:
            text += " " + str(record.exc_info[1])
        return "Unsupported result type" not in text


logging.getLogger("pywebview").addFilter(_IgnoreUnsupportedResult())


def resolve_download_source(output_dir, filename: str, session: str | None = None) -> Path | None:
    """Return the file to save for a name sent by the page, or None.

    The server writes each session's files to output_dir/<session_id>/, and the
    page sends only the file name. The name is looked up at the root of
    output_dir first and then in the folder of ``session``. A file of another
    session is not returned. With no session given, as in a script, the newest
    copy in any session folder is returned. Every candidate is resolved and
    must be inside output_dir.
    """
    base = Path(output_dir).resolve()

    def inside(path: Path) -> bool:
        try:
            path.relative_to(base)
        except ValueError:
            return False
        return True

    direct = (base / filename).resolve()
    if not inside(direct):
        logging.error("Refusing download outside the output directory: %s", filename)
        return None
    if direct.is_file():
        return direct

    name = Path(filename).name
    if "/" in filename or "\\" in filename or name in ("", ".", ".."):
        logging.error("Download source not found: %s", direct)
        return None
    if session:
        # The folder of the session of this window, and no other session's folder.
        own = (base / session / name).resolve()
        if inside(own) and own.is_file():
            return own
        logging.error("Download source not found in the session folder: %s", name)
        return None
    candidates = []
    for folder in base.iterdir():
        if not folder.is_dir():
            continue
        resolved = (folder / name).resolve()
        if inside(resolved) and resolved.is_file():
            candidates.append(resolved)
    if not candidates:
        logging.error("Download source not found: %s", direct)
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


class DesktopApi:
    def __init__(self, output_dir: Path, window=None) -> None:
        self._output_dir = output_dir
        self._window = window
        self._saving = False

    def test_api(self) -> str:
        try:
            return "API is working"
        except Exception as error:
            logging.error("Error in test_api: %s", error)
            return "API error"

    def save_file(self, filename: str, download_name: str | None = None, marks: dict | None = None) -> dict:
        """Ask where to save a file of this session and copy the file there.

        Returns {"saved": bool, "cancelled": bool, "path": str or None, "message": str or None}.
        The page shows the message, so a save that fails does not end without a word.
        marks has the run that the page shows and the time of the file (core/model_change.py).
        """
        if self._saving:
            logging.info("save_file called while another save is in progress; ignoring")
            return _save_answer(False, cancelled=True)

        self._saving = True
        try:
            # filename arrives from page JavaScript. Path's / operator discards the
            # base when the right operand is absolute, so an unchecked value here
            # would copy any file the user can read to wherever the dialog points.
            from python_scripts import config

            source_path = resolve_download_source(self._output_dir, filename, config.last_session_scope())
            if source_path is None:
                return _save_answer(False, message="DiGiTerra did not find the file to save. Run the step again.")

            window = self._window
            if window is None:
                try:
                    if webview.windows:
                        window = webview.windows[0]
                        self._window = window
                except (AttributeError, IndexError) as e:
                    logging.warning("Could not access webview.windows: %s", e)

            if window is None:
                logging.error("No window is available for the Save dialog")
                return _save_answer(False, message="DiGiTerra could not open the Save dialog.")
            with as_it_is_now(source_path) as content:
                refusal = refusal_of_a_saved_file(source_path, marks)
                if refusal:
                    return _save_answer(False, message=refusal)
                return self._ask_and_save(window, source_path, content, download_name or filename)
        except Exception as error:
            _log_exception("Failed to save file", error)
            return _save_answer(False, message="DiGiTerra could not save the file. The log has the details.")
        finally:
            self._saving = False

    def _ask_and_save(self, window, source_path: Path, content, name: str) -> dict:
        """Open the Save dialog, then copy the file as it was when the dialog opened."""
        try:
            result = window.create_file_dialog(
                webview.SAVE_DIALOG,
                directory=default_save_directory(),
                save_filename=name,
            )
        except Exception as e:
            logging.error("The Save dialog failed: %s", e)
            return _save_answer(False, message="DiGiTerra could not open the Save dialog.")

        # A dialog that the user cancels returns nothing. That is not an error.
        if not result:
            logging.info("User cancelled file save dialog")
            return _save_answer(False, cancelled=True)

        chosen = Path(result[0] if isinstance(result, (list, tuple)) else result)
        problem = windows_name_problem(chosen.name) if os.name == "nt" else None
        if problem:
            return _save_answer(
                False, message=f"DiGiTerra did not save the file. {problem} Use another name and save again."
            )
        destination = destination_with_extension(chosen, source_path.suffix)
        try:
            copy_beside_then_replace(content(), destination)
        except HeldCopyGone as error:
            _log_exception("Failed to save file", error)
            return _save_answer(
                False,
                message="DiGiTerra did not save the file. The copy made when the Save window opened has gone. "
                "Save the file again.",
            )
        except OSError as error:
            _log_exception("Failed to save file", error)
            return _save_answer(False, message=_save_failure_sentence(destination, error))
        logging.info("File saved successfully: %s -> %s", source_path, destination)
        message = None
        if destination != chosen:
            message = f"The file was saved as {destination.name}, with its extension."
        return _save_answer(True, path=str(destination), message=message)


def _save_answer(saved: bool, cancelled: bool = False, path: str | None = None, message: str | None = None) -> dict:
    return {"saved": saved, "cancelled": cancelled, "path": path, "message": message}


def destination_with_extension(chosen: Path, extension: str) -> Path:
    """The path to write: the chosen path, with the extension of the file when the name has lost it.

    A Save dialog cuts a name that makes the path too long, and the cut removes the
    extension. A file with no extension does not open in its program. When the corrected
    name exists already, a number is added, because the dialog asked about the other name.
    """
    if not extension or chosen.suffix.lower() == extension.lower():
        return chosen
    fixed = chosen.with_name(chosen.name + extension)
    counter = 1
    while fixed.exists():
        fixed = chosen.with_name(f"{chosen.name} ({counter}){extension}")
        counter += 1
    return fixed


def _save_failure_sentence(destination: Path, error: OSError) -> str:
    """Why the copy failed, in words about the folder and the file."""
    if error.errno == errno.ENAMETOOLONG or len(os.fsencode(destination.name)) > 255:
        return (
            f"DiGiTerra could not save {_short_name(destination)}. The name is too long. "
            "Use a shorter name and save again."
        )
    if isinstance(error, PermissionError):
        reason = "The folder does not allow writing, or a file of this name is read-only or open in another program."
    elif isinstance(error, FileNotFoundError):
        reason = "The folder does not exist, or the path is longer than the system allows."
    elif getattr(error, "errno", None) == 28:
        reason = "The disk is full."
    else:
        reason = "The system refused to write the file."
    return f"DiGiTerra could not save {_short_name(destination)}. {reason} Select another folder and save again."


def _short_name(path: Path, limit: int = 60) -> str:
    """The name of a file for a message. The middle of a long name is left out."""
    name = path.name
    if len(name) <= limit:
        return name
    return f"{name[: limit - 15]}\u2026{name[-14:]}"


def _configure_logging(debug: bool) -> None:
    """Send desktop logs to LOG_FILE at the requested level.

    core.flask_app calls basicConfig(force=True) when it is imported, which happens
    above. Without force here, basicConfig sees handlers already attached and
    returns without doing anything, so DIGITERRA_DEBUG=1 changes nothing and
    LOG_FILE stays empty.
    """
    from core.helpers import make_console_streams_tolerant

    make_console_streams_tolerant()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8"), logging.StreamHandler()],
        force=True,
    )
    logging.getLogger("shap").setLevel(logging.WARNING)


def _log_exception(context: str, error: BaseException) -> None:
    logging.error("%s: %s", context, error)
    logging.error("Traceback:\n%s", "".join(traceback.format_exception(error)))


def _find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# The first launch after an install builds the matplotlib font cache and imports
# the scientific stack from a cold disk, which took about 35 s on a 2026 Mac, so a
# 10 s wait showed the error window although the server came up later.
SERVER_START_TIMEOUT_SECONDS = 180.0


def _wait_for_server(host, port, timeout=SERVER_START_TIMEOUT_SECONDS, thread=None):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if thread is not None and not thread.is_alive():
            return False
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            if sock.connect_ex((host, port)) == 0:
                return True
        time.sleep(0.1)
    return False


def _start_server(host, port):
    try:
        app = create_app()
        app.run(host=host, port=port, debug=False, use_reloader=False)
    except Exception as error:
        _log_exception("Server failed to start", error)


def _show_error_window(message: str, title: str = "DiGiTerra could not start") -> None:
    html = f"""
    <html>
      <head><title>DiGiTerra Error</title></head>
      <body style="font-family: -apple-system, Helvetica, Arial, sans-serif; padding: 24px;">
        <h2>{title}</h2>
        <p>{message}</p>
        <p>Check the log file at <code>{LOG_FILE}</code> for details.</p>
      </body>
    </html>
    """
    webview.create_window("DiGiTerra Error", html=html)
    webview.start()


# The question the window asks when it is closed while a model run is in progress.
CLOSE_DURING_RUN_QUESTION = "A model run is in progress. Closing the window ends the run. Close the window?"
# macOS shows the two buttons under these names. The other systems name them OK and Cancel.
CLOSE_QUESTION_WORDS = {"global.quitConfirmation": CLOSE_DURING_RUN_QUESTION, "global.quit": "Close"}


def ask_before_close_during_run(window) -> None:
    """Closing handler. The window asks for confirmation only while a run is in progress.

    The window library reads confirm_close after the closing handlers return, so the
    value set here decides whether the question appears for this close.
    """
    try:
        from core import jobs

        window.confirm_close = jobs.active_count() > 0
    except Exception as error:
        logging.warning("The run state could not be read at window close: %s", error)
        window.confirm_close = False


def cancel_is_the_default_button(alert) -> None:
    """On a macOS alert with two buttons, give the Return key to the second button.

    The window library adds the closing button first, and macOS gives Return to the first button, so
    Return closed the window and ended the run. Escape and Return now both cancel.
    """
    buttons = alert.buttons()
    buttons[0].setKeyEquivalent_("")
    buttons[1].setKeyEquivalent_("\r")


def install_macos_close_question() -> bool:
    """Replace the close confirmation of the window library on macOS. True when replaced.

    The library has no setting for the default button. The replacement builds the
    same alert and moves the Return key to Cancel. On an error the library's own
    alert is shown.
    """
    if sys.platform != "darwin":
        return False
    try:
        import AppKit
        from webview.platforms import cocoa

        original = cocoa.BrowserView.display_confirmation_dialog

        def display_confirmation_dialog(first_button, second_button, message):
            try:
                AppKit.NSApplication.sharedApplication()
                AppKit.NSRunningApplication.currentApplication().activateWithOptions_(
                    AppKit.NSApplicationActivateIgnoringOtherApps
                )
                alert = AppKit.NSAlert.alloc().init()
                alert.addButtonWithTitle_(first_button)
                alert.addButtonWithTitle_(second_button)
                alert.setMessageText_(message)
                alert.setAlertStyle_(AppKit.NSWarningAlertStyle)
                cancel_is_the_default_button(alert)
            except Exception as error:
                logging.warning("The close question of the application could not be shown: %s", error)
                return original(first_button, second_button, message)
            return alert.runModal() == AppKit.NSAlertFirstButtonReturn

        cocoa.BrowserView.display_confirmation_dialog = staticmethod(display_confirmation_dialog)
        return True
    except Exception as error:
        logging.warning("The close question keeps the default button of the window library: %s", error)
        return False


def give_the_linux_dialog_a_folder() -> bool:
    """Let a file dialog of the window library on Linux open without a named folder.

    For a download, the library asks the system for the Downloads folder. An account with
    no user-dirs file has none, and the dialog then ended with an error in the library,
    so the download stopped with no message. True when replaced.
    """
    if not sys.platform.startswith("linux"):
        return False
    try:
        from webview.platforms import gtk

        gtk.BrowserView.create_file_dialog = with_a_start_folder(gtk.BrowserView.create_file_dialog)
        return True
    except Exception as error:
        logging.info("The file dialog of the window library was not changed: %s", error)
        return False


def with_a_start_folder(create_file_dialog):
    """Wrap a dialog function of the window library. An empty folder becomes the Downloads folder."""

    def create(self, dialog_type, directory, *rest):
        return create_file_dialog(self, dialog_type, directory or default_save_directory(), *rest)

    return create


def remove_leftovers() -> None:
    """Remove what an earlier copy of the application left when it was ended during its work."""
    try:
        from python_scripts.models.addon_boosting import remove_abandoned_fit_folders

        remove_unfinished_saves()
        remove_abandoned_fit_folders()
    except Exception as error:
        logging.warning("The files of an earlier copy could not be removed: %s", error)


class WindowClosed(Exception):
    """The window of this copy has closed, so a later start opens its own."""


_window_has_opened = threading.Event()


def show_the_open_window(launch: str = "") -> None:
    """Called when DiGiTerra is started again: the window of this copy comes to the front."""
    if webview.windows:
        bring_to_front(webview.windows[0], launch)
    elif _window_has_opened.is_set():
        raise WindowClosed


def show_open_copy_without_answer() -> None:
    """A copy is open and does not answer, so its window cannot be shown."""
    _configure_logging(os.environ.get("DIGITERRA_DEBUG") == "1")
    logging.error("DiGiTerra is already open, and the open copy does not answer.")
    program = {"win32": "Task Manager", "darwin": "Activity Monitor"}.get(sys.platform, "the system monitor")
    _show_error_window(
        f"The open copy does not answer. Close its window, or end DiGiTerra in {program}, then start it again.",
        title="DiGiTerra is already open",
    )


def main(one_window=None):
    """Open the window. one_window is the lock of this copy (core/one_window.py), taken before the imports."""
    if one_window is not None:
        one_window.on_later_start = show_the_open_window
    try:
        _open_window()
    finally:
        # The window has closed. The process can need a moment to end, and a new start does not wait for it.
        if one_window is not None:
            one_window.close()


def _open_window():
    debug = os.environ.get("DIGITERRA_DEBUG") == "1"
    _configure_logging(debug)

    base_dir = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    os.environ["DIGITERRA_BASE_DIR"] = str(base_dir)
    output_dir = Path(os.path.abspath(os.environ.get("DIGITERRA_OUTPUT_DIR", APP_SUPPORT_DIR / "user_visualizations")))
    # A dialog that has no folder of its own opens in the working folder. The folder of
    # the program holds nothing for the user, and in a built app its name is _internal.
    os.chdir(default_save_directory())
    remove_leftovers()
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ["DIGITERRA_OUTPUT_DIR"] = str(output_dir)

    host = "127.0.0.1"
    port_env = os.environ.get("DIGITERRA_PORT")
    port = int(port_env) if port_env else _find_free_port()

    api = DesktopApi(output_dir)

    try:
        server_thread = threading.Thread(
            target=_start_server,
            args=(host, port),
            daemon=True,
            name="digiterra-server",
        )
        server_thread.start()

        if not _wait_for_server(host, port, thread=server_thread):
            raise RuntimeError("Failed to start DiGiTerra server.")

        window = webview.create_window(
            "DiGiTerra",
            f"http://{host}:{port}",
            js_api=api,
            width=1280,
            height=860,
            min_size=(1024, 768),
            resizable=True,
            # The window library turns text selection off unless this is set, and then no
            # message, table or code of the page can be copied.
            text_select=True,
            localization=CLOSE_QUESTION_WORDS,
        )
        api._window = window
        _window_has_opened.set()
        window.events.closing += lambda: ask_before_close_during_run(window)
        install_macos_close_question()
        give_the_linux_dialog_a_folder()
        # Fallback for Save: let the web view hand a download to the system when
        # the js_api bridge is not available.
        webview.settings["ALLOW_DOWNLOADS"] = True
        webview.start(debug=debug)
    except Exception as error:
        _log_exception("Desktop app failed to launch", error)
        _show_error_window("The app encountered an unexpected error while launching.")
