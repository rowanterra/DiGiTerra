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
