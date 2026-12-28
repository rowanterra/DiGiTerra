"""The Save dialog of the desktop app, and the files an ended copy of the application leaves."""

import ntpath
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import files, jobs
from core.files import copy_beside_then_replace, remove_unfinished_saves
from python_scripts import config
from python_scripts.models import addon_boosting, addon_fit_worker


@pytest.fixture
def support(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "APP_SUPPORT_DIR", tmp_path / "support")
    return tmp_path / "support" / "unfinished_saves"


def _ended_process_id() -> int:
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


# --- partial copies -------------------------------------------------------------------


def test_a_finished_save_leaves_no_partial_copy_and_no_record(tmp_path, support):
    source, target = tmp_path / "a.pdf", tmp_path / "saved.pdf"
    source.write_bytes(b"new")
    copy_beside_then_replace(source, target)
    assert target.read_bytes() == b"new"
    assert list(support.iterdir()) == []


def test_a_partial_copy_that_could_not_be_deleted_goes_at_the_next_start(tmp_path, support, monkeypatch):
    source, folder = tmp_path / "a.pdf", tmp_path / "to"
    folder.mkdir()
    source.write_bytes(b"new")

    def refuse(*_args):
        raise PermissionError(13, "no")

    with monkeypatch.context() as patch:
        patch.setattr("core.files.os.replace", refuse)
        patch.setattr("core.files._remove", lambda path: None)
        with pytest.raises(PermissionError):
            copy_beside_then_replace(source, folder / "saved.pdf")
    left = list(folder.iterdir())
    assert [p.suffix for p in left] == [".part"]
    # A copy that changed a moment ago can belong to another open window.
    assert remove_unfinished_saves() == 0 and left[0].exists()
    assert remove_unfinished_saves(now=left[0].stat().st_mtime + 120) == 1
    assert list(folder.iterdir()) == [] and list(support.iterdir()) == []


def test_the_copy_of_an_open_save_dialog_stays_when_a_second_window_starts(tmp_path, support):
    """The second window is a process of its own. It removed a copy older than one minute."""
    source = tmp_path / "result.xlsx"
    source.write_bytes(b"earlier run")
    start = "import sys; from pathlib import Path; from python_scripts import config; "
    start += "config.APP_SUPPORT_DIR = Path(sys.argv[1]); from core.files import remove_unfinished_saves; "
    start += "print('removed', remove_unfinished_saves())"

    def second_window():
        done = subprocess.run(
            [sys.executable, "-c", start, str(support.parent)],
            cwd=Path(files.__file__).resolve().parent.parent,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stderr
        return done.stdout.strip().splitlines()[-1]

    with files.as_it_is_now(source) as content:
        an_hour_ago = content().stat().st_mtime - 3600
        os.utime(content(), (an_hour_ago, an_hour_ago))
        assert second_window() == "removed 0"
        source.write_bytes(b"newer run")
        assert content().read_bytes() == b"earlier run"
    assert list(support.iterdir()) == []


def test_the_copy_of_an_application_that_has_ended_goes(tmp_path, support):
    support.mkdir(parents=True)
    partial = support / ".digiterra-0123abcd.part"
    partial.write_bytes(b"x")
    (support / "0123abcd.txt").write_text(f"{partial}\n{_ended_process_id()}", encoding="utf-8")
    assert remove_unfinished_saves(now=partial.stat().st_mtime + 120) == 1
    assert list(support.iterdir()) == []


def test_a_save_whose_copy_has_gone_does_not_save_newer_content(tmp_path, support):
    source = tmp_path / "result.xlsx"
    source.write_bytes(b"earlier run")
    with files.as_it_is_now(source) as content:
        content().unlink()
        source.write_bytes(b"newer run")
        with pytest.raises(files.HeldCopyGone):
            content()


def test_a_record_never_removes_a_file_with_another_name(tmp_path, support):
    support.mkdir(parents=True)
    mine = tmp_path / "thesis.docx"
    mine.write_bytes(b"x")
    (support / "a.txt").write_text(str(mine), encoding="utf-8")
    (support / "b.txt").write_bytes(b"\xff\xfe\x00")
    gone = tmp_path / ".digiterra-0123abcd.part"
    (support / "c.txt").write_text(str(gone), encoding="utf-8")
    away = tmp_path / "drive" / ".digiterra-0123abcd.part"
    (support / "d.txt").write_text(str(away), encoding="utf-8")
    assert remove_unfinished_saves(now=9e12) == 0
    assert mine.exists()
    # The record of a drive that is not connected stays for a later start.
    assert sorted(p.name for p in support.iterdir()) == ["b.txt", "d.txt"]


def test_a_save_works_when_the_record_cannot_be_written(tmp_path, monkeypatch):
    blocked = tmp_path / "file"
    blocked.write_text("")
    monkeypatch.setattr(files, "_unfinished_saves", lambda: blocked / "unfinished_saves")
    (tmp_path / "a.pdf").write_bytes(b"new")
    copy_beside_then_replace(tmp_path / "a.pdf", tmp_path / "b.pdf")
    assert (tmp_path / "b.pdf").read_bytes() == b"new"


# --- folders of an add-on fit ----------------------------------------------------------


def test_the_fit_folder_of_an_ended_copy_is_removed_and_no_other(tmp_path):
    ended, running, unknown, other = (
        tmp_path / name
        for name in ("digiterra_addon_fit_a", "digiterra_addon_fit_b", "digiterra_addon_fit_c", "another_folder")
    )
    for folder in (ended, running, unknown, other):
        folder.mkdir()
        (folder / "stderr.txt").write_text("")
    (ended / "owner.txt").write_text(str(_ended_process_id()))
    (running / "owner.txt").write_text(str(os.getpid()))
    assert addon_boosting.remove_abandoned_fit_folders(str(tmp_path)) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == [other.name, running.name, unknown.name]
    # A folder that names no owner goes when it is older than a week.
    later = unknown.stat().st_mtime + 8 * 24 * 3600
    assert addon_boosting.remove_abandoned_fit_folders(str(tmp_path), now=later) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == [other.name, running.name]


# --- the training slot of a stopped run -------------------------------------------------


def test_a_refusal_for_a_stopped_run_says_so_and_the_slot_can_be_asked_for(monkeypatch):
    from app import app

    monkeypatch.setattr(jobs, "MAX_CONCURRENT_TRAINING", 1)
    client = app.test_client()
    jobs.acquire("slot-a", "run-a")
    try:
        with pytest.raises(jobs.SlotUnavailable) as busy:
            jobs.acquire("slot-b", "run-b")
        assert busy.value.stopped_run is False
        jobs.release_stopped("slot-a", "run-a")
        with pytest.raises(jobs.SlotUnavailable) as stopping:
            jobs.acquire("slot-b", "run-b")
        assert stopping.value.stopped_run is True
        assert client.get("/run-slot").get_json() == {"free": False}
    finally:
        jobs.release("slot-a", "run-a")
    assert client.get("/run-slot").get_json() == {"free": True}


# --- the desktop window ----------------------------------------------------------------


@pytest.fixture
def desktop():
    pytest.importorskip("webview")
    from core import desktop

    return desktop


def test_the_save_dialog_opens_in_the_downloads_folder_the_system_names(tmp_path, monkeypatch, desktop):
    (tmp_path / "Downloads").mkdir()
    moved = tmp_path / "Moved"
    moved.mkdir()
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setattr(desktop, "_downloads_folder_of_the_system", lambda: moved)
    assert desktop.default_save_directory() == str(moved)
    monkeypatch.setattr(desktop, "_downloads_folder_of_the_system", lambda: tmp_path / "gone")
    assert desktop.default_save_directory() == str(tmp_path / "Downloads")


def test_the_linux_user_dirs_file_names_the_downloads_folder(tmp_path, monkeypatch, desktop):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert desktop._linux_downloads_folder() is None
    (tmp_path / "user-dirs.dirs").write_text(
        '# XDG_DOWNLOAD_DIR="$HOME/no"\nXDG_DESKTOP_DIR="$HOME/Desk"\nXDG_DOWNLOAD_DIR="$HOME/Mine é"\n',
        encoding="utf-8",
    )
    assert desktop._linux_downloads_folder() == tmp_path / "Mine é"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows names the folder")
def test_windows_names_the_downloads_folder(desktop):
    folder = desktop._windows_downloads_folder()
    assert folder is not None and folder.is_absolute()


def test_a_linux_dialog_without_a_folder_opens_in_the_downloads_folder(monkeypatch, desktop):
    monkeypatch.setattr(desktop, "default_save_directory", lambda: "/downloads")
    seen = []
    dialog = desktop.with_a_start_folder(lambda _self, *rest: seen.append(rest))
    dialog(None, 30, None, False, "a.pdf", ())
    dialog(None, 30, "/chosen", False, "a.pdf", ())
    assert seen == [(30, "/downloads", False, "a.pdf", ()), (30, "/chosen", False, "a.pdf", ())]


def test_the_message_for_a_name_that_is_too_long_names_the_cause_and_is_short(tmp_path, desktop):
    import errno

    sentence = desktop._save_failure_sentence(tmp_path / ("a" * 300 + ".pdf"), OSError(errno.ENAMETOOLONG, "long"))
    assert "The name is too long." in sentence and "aaa.pdf" in sentence and len(sentence) < 200
    short = desktop._save_failure_sentence(tmp_path / "a.pdf", OSError(28, "full"))
    assert short.startswith("DiGiTerra could not save a.pdf. The disk is full.")


def test_the_close_button_uses_the_word_of_the_question(desktop):
    words = desktop.CLOSE_QUESTION_WORDS
    assert words["global.quitConfirmation"].endswith("Close the window?") and words["global.quit"] == "Close"


def test_the_launcher_works_outside_the_folder_of_the_program(tmp_path, monkeypatch, desktop):
    monkeypatch.setattr(desktop, "default_save_directory", lambda: str(tmp_path))
    monkeypatch.setattr(desktop, "_configure_logging", lambda debug: None)
    monkeypatch.setattr(desktop, "_wait_for_server", lambda *a, **k: False)
    monkeypatch.setattr(desktop, "_start_server", lambda *a: None)
    monkeypatch.setattr(desktop, "_show_error_window", lambda message: None)
    monkeypatch.setattr(desktop, "remove_leftovers", lambda: None)
    monkeypatch.setenv("DIGITERRA_BASE_DIR", os.environ.get("DIGITERRA_BASE_DIR", str(config.BASE_DIR)))
    monkeypatch.setenv("DIGITERRA_OUTPUT_DIR", str(tmp_path / "out"))
    before = os.getcwd()
    try:
        desktop.main()
        assert Path.cwd() == tmp_path.resolve()
    finally:
        os.chdir(before)


# --- a file that is still open in the folder of an add-on fit ---------------------------


def _busy(monkeypatch, name, times):
    """Refuse to remove the file `name` this many times, as Windows does for an open file."""
    left = {"n": times}
    remove = os.remove

    def refuse(path, *args, **kwargs):
        if os.path.basename(path) == name and left["n"]:
            left["n"] -= 1
            raise PermissionError(32, "The process cannot access the file")
        return remove(path, *args, **kwargs)

    monkeypatch.setattr(addon_fit_worker.os, "remove", refuse)


def _fit_folder(tmp_path, owner):
    folder = tmp_path / "digiterra_addon_fit_a"
    folder.mkdir()
    (folder / "owner.txt").write_text(str(owner))
    (folder / "stderr.txt").write_text("")
    (folder / "data.npz").write_text("x")
    return folder


def test_a_fit_folder_goes_as_soon_as_its_file_is_closed(tmp_path, monkeypatch):
    folder = _fit_folder(tmp_path, os.getpid())
    _busy(monkeypatch, "stderr.txt", 3)
    assert addon_fit_worker.remove_fit_folder(str(folder)) is True
    assert not folder.exists()


def test_a_fit_folder_that_stays_keeps_its_owner_for_the_next_start(tmp_path, monkeypatch):
    """The file with the owner went first, so the folder stayed for seven days."""
    folder = _fit_folder(tmp_path, _ended_process_id())
    with monkeypatch.context() as patch:
        _busy(patch, "stderr.txt", 1000)
        assert addon_fit_worker.remove_fit_folder(str(folder), seconds=0.3) is False
    assert sorted(p.name for p in folder.iterdir()) == ["owner.txt", "stderr.txt"]
    assert addon_boosting.remove_abandoned_fit_folders(str(tmp_path)) == 1
    assert not folder.exists()


def test_the_fit_worker_of_a_virtual_environment_on_windows_is_the_real_python(monkeypatch):
    """The launcher of the environment starts a second process, which outlived the launcher."""
    launcher, real = r"C:\app\.venv\Scripts\python.exe", r"C:\Python312\python.exe"
    monkeypatch.setattr(addon_boosting, "os", SimpleNamespace(name="nt", path=ntpath, environ={"A": "1"}))
    monkeypatch.setattr(addon_boosting, "sys", SimpleNamespace(executable=launcher, _base_executable=real))
    assert addon_boosting._worker_python() == (real, {"A": "1", "__PYVENV_LAUNCHER__": launcher})
    monkeypatch.setattr(addon_boosting, "sys", SimpleNamespace(executable=real, _base_executable=real))
    assert addon_boosting._worker_python() == (real, None)
