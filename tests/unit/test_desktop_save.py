"""The desktop Save dialog finds the file the page names.

The server writes each session's files to user_visualizations/<session_id>/,
and the page sends only the file name.
"""

import os
import time

import pytest

pytest.importorskip("webview")

from core.desktop import resolve_download_source


def test_a_file_at_the_root_of_the_output_folder_is_found(tmp_path):
    target = tmp_path / "stats.xlsx"
    target.write_bytes(b"x")
    assert resolve_download_source(tmp_path, "stats.xlsx") == target.resolve()


def test_a_file_in_a_session_folder_is_found(tmp_path):
    session = tmp_path / "abc123"
    session.mkdir()
    target = session / "correlation_matrices.xlsx"
    target.write_bytes(b"x")
    assert resolve_download_source(tmp_path, "correlation_matrices.xlsx") == target.resolve()


def test_the_newest_session_copy_is_chosen(tmp_path):
    old = tmp_path / "old" / "report.pdf"
    new = tmp_path / "new" / "report.pdf"
    for path in (old, new):
        path.parent.mkdir()
        path.write_bytes(b"x")
    past = time.time() - 600
    os.utime(old, (past, past))
    assert resolve_download_source(tmp_path, "report.pdf") == new.resolve()


def test_a_session_relative_path_is_found(tmp_path):
    session = tmp_path / "abc123"
    session.mkdir()
    target = session / "model.zip"
    target.write_bytes(b"x")
    assert resolve_download_source(tmp_path, "abc123/model.zip") == target.resolve()


@pytest.mark.parametrize("name", ["../secret.txt", "/etc/passwd", "abc123/../../secret.txt"])
def test_a_path_outside_the_output_folder_is_refused(tmp_path, name):
    out = tmp_path / "out"
    out.mkdir()
    (tmp_path / "secret.txt").write_bytes(b"x")
    assert resolve_download_source(out, name) is None


def test_a_missing_file_returns_none(tmp_path):
    (tmp_path / "abc123").mkdir()
    assert resolve_download_source(tmp_path, "nothing.xlsx") is None


def test_the_save_dialog_opens_in_downloads_or_home(tmp_path, monkeypatch):
    from core.desktop import default_save_directory

    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setattr("core.desktop._downloads_folder_of_the_system", lambda: None)
    assert default_save_directory() == str(tmp_path)
    (tmp_path / "Downloads").mkdir()
    assert default_save_directory() == str(tmp_path / "Downloads")


def test_the_unsupported_result_message_is_dropped():
    import logging

    from core.desktop import _IgnoreUnsupportedResult

    f = _IgnoreUnsupportedResult()
    message = "WebKitJavascriptError: Unsupported result type"
    drop = logging.LogRecord("pywebview", logging.ERROR, "", 0, message, None, None)
    keep = logging.LogRecord("pywebview", logging.ERROR, "", 0, "Some other error", None, None)
    assert not f.filter(drop)
    assert f.filter(keep)


# --- the Save dialog (Windows dialog test of 2026-12-21) -------------------------------


class _Window:
    """A window whose Save dialog returns a set answer."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = 0

    def create_file_dialog(self, *args, **kwargs):
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _api(tmp_path, answer):
    from core.desktop import DesktopApi

    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    (out / "graphics.pdf").write_bytes(b"%PDF-1.4 test")
    return DesktopApi(out, window=_Window(answer))


@pytest.mark.parametrize("answer", [None, (), ""])
def test_a_cancelled_save_ends_quietly(tmp_path, caplog, answer):
    import logging

    api = _api(tmp_path, answer)
    with caplog.at_level(logging.WARNING):
        result = api.save_file("graphics.pdf")
    assert result == {"saved": False, "cancelled": True, "path": None, "message": None}
    assert api._window.calls == 1
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_name_that_the_dialog_cut_gets_its_extension_back(tmp_path):
    chosen = tmp_path / "graphics_long_path"
    result = _api(tmp_path, (str(chosen),)).save_file("graphics.pdf")
    saved = tmp_path / "graphics_long_path.pdf"
    assert result["saved"] is True and result["path"] == str(saved)
    assert result["message"] == "The file was saved as graphics_long_path.pdf, with its extension."
    assert saved.read_bytes() == b"%PDF-1.4 test" and not chosen.exists()


def test_a_name_with_its_extension_is_saved_as_chosen(tmp_path):
    chosen = tmp_path / "My Graphics.PDF"
    result = _api(tmp_path, str(chosen)).save_file("graphics.pdf")
    assert result == {"saved": True, "cancelled": False, "path": str(chosen), "message": None}
    assert chosen.is_file()


def test_the_corrected_name_does_not_replace_another_file(tmp_path):
    from core.desktop import destination_with_extension

    (tmp_path / "report.pdf").write_bytes(b"other")
    assert destination_with_extension(tmp_path / "report", ".pdf") == tmp_path / "report (1).pdf"
    result = _api(tmp_path, str(tmp_path / "report")).save_file("graphics.pdf")
    assert result["path"] == str(tmp_path / "report (1).pdf")
    assert (tmp_path / "report.pdf").read_bytes() == b"other"


def test_a_save_that_fails_answers_with_a_sentence_for_the_page(tmp_path):
    missing = tmp_path / "no_such_folder" / "graphics.pdf"
    result = _api(tmp_path, str(missing)).save_file("graphics.pdf")
    assert result["saved"] is False and result["cancelled"] is False
    assert result["message"].startswith("DiGiTerra could not save graphics.pdf. The folder does not exist")
    result = _api(tmp_path, RuntimeError("dialog broke")).save_file("graphics.pdf")
    assert result == {
        "saved": False,
        "cancelled": False,
        "path": None,
        "message": "DiGiTerra could not open the Save dialog.",
    }
    result = _api(tmp_path, str(tmp_path / "x.pdf")).save_file("not_there.pdf")
    assert result["saved"] is False and "did not find the file" in result["message"]


@pytest.mark.parametrize("name", ["CON.pdf", "aux.pdf", "graphics.pdf:hidden"])
def test_a_name_that_windows_reserves_is_refused_on_windows(tmp_path, monkeypatch, name):
    from types import SimpleNamespace

    from core import desktop

    api = _api(tmp_path, str(tmp_path / name))
    monkeypatch.setattr(desktop, "os", SimpleNamespace(name="nt"))
    result = api.save_file("graphics.pdf")
    assert result["saved"] is False and "Windows" in result["message"]
    assert [p.name for p in tmp_path.iterdir()] == ["out"]


def test_the_page_shows_the_message_of_a_save():
    from pathlib import Path

    source = (Path(__file__).resolve().parents[2] / "static" / "js" / "core.js").read_text(encoding="utf-8")
    assert "showSaveNotice(result.message, !result.saved)" in source
    assert "File save was cancelled or failed" not in source


# --- closing the window during a run --------------------------------------------------


def test_the_window_asks_before_it_closes_only_while_a_run_is_in_progress():
    from types import SimpleNamespace

    from core import desktop, jobs

    window = SimpleNamespace(confirm_close=False)
    desktop.ask_before_close_during_run(window)
    assert window.confirm_close is False

    jobs.acquire("close-test-session", "close-test-run")
    try:
        desktop.ask_before_close_during_run(window)
        assert window.confirm_close is True
    finally:
        jobs.release("close-test-session", "close-test-run")
    desktop.ask_before_close_during_run(window)
    assert window.confirm_close is False


def test_the_close_question_reaches_the_window_library_and_names_the_run():
    import inspect

    from core import desktop

    source = inspect.getsource(desktop._open_window)
    assert "localization=CLOSE_QUESTION_WORDS" in source
    assert "window.events.closing +=" in source
    assert "run is in progress" in desktop.CLOSE_DURING_RUN_QUESTION


def test_the_closing_event_runs_the_handler_before_the_library_reads_the_setting():
    # The handler has to finish before the platform code reads confirm_close.
    from webview.window import Window

    window = Window("uid", "DiGiTerra", "about:blank", localization={"global.quitConfirmation": "q"})
    seen = []
    window.events.closing += lambda: seen.append("handler")
    cancelled = window.events.closing.set()
    assert seen == ["handler"] and cancelled is False
    assert window.localization_override == {"global.quitConfirmation": "q"}


def test_on_the_macos_alert_the_return_key_goes_to_cancel():
    from core import desktop

    class Button:
        def __init__(self, key):
            self.key = key

        def setKeyEquivalent_(self, key):  # noqa: N802  the AppKit name
            self.key = key

    class Alert:
        def __init__(self):
            self.items = [Button("\r"), Button("\x1b")]

        def buttons(self):
            return self.items

    alert = Alert()
    desktop.cancel_is_the_default_button(alert)
    assert [b.key for b in alert.items] == ["", "\r"]


def test_the_close_question_is_replaced_on_macos_only(monkeypatch):
    import inspect

    from core import desktop

    monkeypatch.setattr(desktop.sys, "platform", "linux")
    assert desktop.install_macos_close_question() is False
    assert "install_macos_close_question()" in inspect.getsource(desktop._open_window)


def test_a_file_that_is_written_again_while_the_dialog_is_open_is_saved_as_it_was(tmp_path, monkeypatch):
    from python_scripts import config

    monkeypatch.setattr(config, "APP_SUPPORT_DIR", tmp_path / "support")
    source = tmp_path / "out" / "predictions.csv"
    source.parent.mkdir(exist_ok=True)
    source.write_text("the file that the person saved")
    target = tmp_path / "chosen.csv"
    api = _api(tmp_path, str(target))
    answer = api._window.create_file_dialog

    def dialog(*args, **kwargs):
        source.write_text("the file of a later prediction")
        return answer(*args, **kwargs)

    api._window.create_file_dialog = dialog
    assert api.save_file("predictions.csv")["saved"] is True
    assert target.read_text() == "the file that the person saved"
    # The copy for the dialog and its record are gone.
    assert [p for p in (tmp_path / "support").rglob("*") if p.is_file()] == []


def test_a_save_works_when_no_copy_for_the_dialog_can_be_made(tmp_path, monkeypatch):
    from python_scripts import config

    (tmp_path / "support").write_text("a file where the folder would be")
    monkeypatch.setattr(config, "APP_SUPPORT_DIR", tmp_path / "support")
    source = tmp_path / "out" / "predictions.csv"
    source.parent.mkdir(exist_ok=True)
    source.write_text("content")
    target = tmp_path / "chosen.csv"
    assert _api(tmp_path, str(target)).save_file("predictions.csv")["saved"] is True
    assert target.read_text() == "content"
