"""The files that make the installers name the same things as the application."""

import re
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def _read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def test_the_setup_looks_for_the_name_that_the_open_copy_holds():
    name = re.search(r"^AppMutex=(\S+)$", _read("build/windows_setup.iss"), re.M).group(1)
    assert f'CreateMutexW(None, False, "{name}")' in _read("core/one_window.py")


def test_the_setup_keeps_its_id():
    """With another ID, Windows would install a second DiGiTerra beside the earlier one."""
    assert "AppId={{6B0E2C1A-6C0B-4E0B-9C6E-3D1F6C2B7A54}" in _read("build/windows_setup.iss")


def test_the_package_has_the_menu_entry_that_the_application_looks_for():
    from core.linux_menu import menu_entry_path

    assert (ROOT / "build" / menu_entry_path().name).is_file()
    assert "StartupWMClass=DiGiTerra" in _read("build/digiterra.desktop")


def test_the_ubuntu_package_allows_the_sandbox_for_the_program_of_the_menu_entry():
    program = re.search(r"^Exec=(\S+)$", _read("build/digiterra.desktop"), re.M).group(1)
    folder, name = program.rsplit("/", 1)
    assert f"{folder}/{{{name}," in _read("build/deb/apparmor")


def test_the_icons_have_the_sizes_that_the_systems_ask_for():
    with Image.open(ROOT / "static" / "Terra_Axe_Logo.ico") as icon:
        assert {(16, 16), (32, 32), (48, 48), (256, 256)} <= set(icon.info["sizes"])
    with Image.open(ROOT / "static" / "Terra_Axe_Logo.icns") as icon:
        assert max(size[0] * size[2] for size in icon.info["sizes"]) >= 1024


def test_the_linux_packages_install_every_size_of_the_icon():
    sizes = sorted(int(path.stem.rsplit("_", 1)[1]) for path in (ROOT / "static").glob("app_icon_*.png"))
    for size in sizes:
        with Image.open(ROOT / "static" / f"app_icon_{size}.png") as icon:
            assert icon.size == (size, size)
    loop = "for size in " + " ".join(map(str, sizes)) + "; do"
    for name in ("build_deb.sh", "check_deb.sh", "digiterra.rpm.spec", "check_rpm.sh"):
        assert loop in _read(f"build/{name}"), name


def test_the_window_the_menu_and_the_browser_tab_have_the_application_icon():
    names = {
        "core/desktop.py": r'icon = str\(base_dir / "static" / "([^"]+)"\)',
        "core/linux_menu.py": r"Icon=.*'static' / '([^']+)'",
        "templates/index.html": r'rel="icon".*/([^/"]+)"',
        "templates/guided.html": r'rel="icon".*/([^/"]+)"',
    }
    for path, pattern in names.items():
        name = re.search(pattern, _read(path)).group(1)
        assert name.startswith("app_icon_") and (ROOT / "static" / name).is_file(), path


def test_a_window_without_a_web_view_does_not_stop_the_close(monkeypatch):
    pytest.importorskip("webview")
    from core import desktop

    log = []
    monkeypatch.setattr(desktop.logging, "warning", lambda text, *values: log.append(text % values))

    class Edge:
        def clear_user_data(self):
            raise AttributeError("no browser process")

    Edge.clear_user_data = desktop.without_an_error(Edge.clear_user_data)
    Edge().clear_user_data()
    assert "no browser process" in log[0]
