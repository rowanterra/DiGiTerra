"""Put DiGiTerra in the application menu of a Linux desktop, for the user who runs the command."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def add_to_the_menu(terminal: bool = False) -> str | None:
    """Write the menu entry of this copy. Returns a line that says what was done, or None when the entry is right.

    terminal opens the start in a terminal. A copy that runs in the browser needs one, because
    Ctrl+C in the terminal closes it. A built application never does.
    """
    built = getattr(sys, "frozen", False)
    files = Path(getattr(sys, "_MEIPASS", ROOT))
    program = [sys.executable] if built else [sys.executable, str(ROOT / "desktop_app.py")]
    entry = "\n".join(
        (
            "[Desktop Entry]",
            "Type=Application",
            "Name=DiGiTerra",
            "Comment=Data exploration and machine learning on tables",
            f"Exec={_text(' '.join(_argument(part) for part in program))}",
            f"Icon={_text(str(files / 'static' / 'app_icon_256.png'))}",
            f"Terminal={'true' if terminal and not built else 'false'}",
            "Categories=Science;",
            # The desktop shows the open window under this entry when the names are equal.
            *(["StartupWMClass=DiGiTerra"] if built else []),
            "",
        )
    )
    path = menu_entry_path()
    if path.is_file() and path.read_text(encoding="utf-8") == entry:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(entry, encoding="utf-8")
    return f"DiGiTerra is in the application menu now. The entry is {path}"


def menu_entry_path() -> Path:
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return data / "applications" / "digiterra.desktop"


def installed_for_all_users() -> bool:
    """True when an administrator has put an entry of DiGiTerra in the menu of every user."""
    folders = (os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share").split(":")
    # os.path.isfile answers False for a folder that this user may not read, where Path.is_file raises an error.
    return any(os.path.isfile(os.path.join(folder, "applications", menu_entry_path().name)) for folder in folders)


def remove_the_entry_of_an_earlier_copy() -> str | None:
    """Remove the menu entry of a copy in a folder, once DiGiTerra is installed for all users.

    The desktop shows the entry of the user in place of the installed one, also when its folder is gone.
    An entry that opens the source code stays, because --add-to-menu wrote it on request.
    """
    path = menu_entry_path()
    if not path.is_file() or "desktop_app.py" in path.read_text(encoding="utf-8"):
        return None
    path.unlink()
    return f"The menu entry of an earlier copy was removed: {path}"


def _argument(part: str) -> str:
    """One argument of Exec, in quotes, as the Desktop Entry Specification asks for a path with spaces."""
    for sign in ("\\", '"', "`", "$"):
        part = part.replace(sign, "\\" + sign)
    return '"' + part.replace("%", "%%") + '"'


def _text(value: str) -> str:
    return value.replace("\\", "\\\\")
