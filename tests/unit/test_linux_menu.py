"""The menu entry of a Linux desktop. A long command typed by hand gave no entry on a Red Hat computer (2026-12-28)."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from core.linux_menu import add_to_the_menu, menu_entry_path

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def entry(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    return menu_entry_path()


def _values(path):
    return dict(line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines() if "=" in line)


def test_the_entry_starts_this_copy(entry):
    assert str(entry) in add_to_the_menu(terminal=True)
    values = _values(entry)
    assert values["Exec"].replace("\\", "").count('"') == 4 or os.name == "nt"
    assert "desktop_app.py" in values["Exec"] and values["Terminal"] == "true"
    assert Path(values["Icon"].replace("\\\\", "\\")).is_file()
    assert add_to_the_menu(terminal=True) is None, "a right entry is left alone"
    assert add_to_the_menu(terminal=False) and _values(entry)["Terminal"] == "false"


def test_the_entry_of_a_built_application_is_its_program(entry, monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", "/opt/My Apps/_internal", raising=False)
    monkeypatch.setattr(sys, "executable", "/opt/My Apps/50% $x/DiGiTerra")
    add_to_the_menu(terminal=True)
    values = _values(entry)
    assert values["Exec"] == '"/opt/My Apps/50%% \\\\$x/DiGiTerra"'
    icon = Path(values["Icon"].replace("\\\\", "\\"))
    assert values["Terminal"] == "false" and icon.is_relative_to("/opt/My Apps/_internal")
    assert values["StartupWMClass"] == "DiGiTerra", "the desktop shows the open window under this entry"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the menu entry is for Linux")
def test_the_start_of_a_built_application_writes_its_entry(entry, tmp_path, monkeypatch):
    pytest.importorskip("webview")
    from core import desktop

    for_all = tmp_path / "all" / "applications"
    for_all.mkdir(parents=True)
    closed = tmp_path / "closed"
    closed.mkdir(mode=0)
    monkeypatch.setenv("XDG_DATA_DIRS", f"{closed}:{for_all.parent}")
    desktop.add_the_built_application_to_the_menu()
    assert not entry.exists(), "a start from the source writes no entry by itself"

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    (for_all / "digiterra.desktop").write_text("[Desktop Entry]\n", encoding="utf-8")
    desktop.add_the_built_application_to_the_menu()
    assert not entry.exists(), "the entry of an administrator is enough"

    # The entry of a copy in a folder would hide the installed application.
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text("[Desktop Entry]\nExec=/home/user/DiGiTerra/DiGiTerra\n", encoding="utf-8")
    desktop.add_the_built_application_to_the_menu()
    assert not entry.exists()
    entry.write_text("[Desktop Entry]\nExec=python /home/user/code/desktop_app.py\n", encoding="utf-8")
    desktop.add_the_built_application_to_the_menu()
    assert entry.exists(), "an entry that --add-to-menu wrote for the source code stays"
    entry.unlink()

    (for_all / "digiterra.desktop").unlink()
    desktop.add_the_built_application_to_the_menu()
    assert _values(entry)["Exec"] == f'"{sys.executable}"'


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the option is for Linux")
def test_the_option_writes_the_entry_and_ends(entry):
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    command = [sys.executable, str(ROOT / "desktop_app.py"), "--add-to-menu"]
    for words in ("is in the application menu now", "is in the application menu already"):
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=120)
        assert done.returncode == 0 and words in done.stdout, done.stderr
    assert _values(entry)["Terminal"] == "true", "the browser start is closed in its terminal"
    if shutil.which("desktop-file-validate"):
        assert subprocess.run(["desktop-file-validate", str(entry)]).returncode == 0
