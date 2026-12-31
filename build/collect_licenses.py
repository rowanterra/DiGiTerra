"""Write the license files of the packages in the build environment to a folder.

Usage: python build/collect_licenses.py dist/DiGiTerra/licenses
build/build_redhat.sh and the PyInstaller files for macOS and Windows run it, because the built
application contains these packages.
"""

import re
import shutil
import sys
from importlib.metadata import distributions
from pathlib import Path

NAMES = re.compile(r"(licen[cs]e|copying|notice|copyright|authors)", re.IGNORECASE)
QT_SOURCE = "https://download.qt.io/official_releases/qt/{series}/{version}/submodules/"
WEBENGINE_SOURCE = "https://download.qt.io/official_releases/qtwebengine/"
PYSIDE_SOURCE = "https://download.qt.io/official_releases/QtForPython/pyside6/"


def files_of(package):
    """License files and software lists that a package installed in its own metadata folder."""
    for file in package.files or []:
        in_metadata = ".dist-info" in file.parts[0]
        if in_metadata and (NAMES.search(file.name) or "licenses" in file.parts or file.suffix == ".spdx"):
            yield file


def main(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["Packages in this application, with their versions and licenses", ""]
    qt = None
    for package in sorted(distributions(), key=lambda p: p.metadata["Name"].lower()):
        name = package.metadata["Name"]
        license_name = package.metadata.get("License-Expression") or package.metadata.get("License") or ""
        if not license_name.strip() or len(license_name) > 100:
            groups = [c for c in package.metadata.get_all("Classifier") or [] if c.startswith("License ::")]
            license_name = groups[0].split("::")[-1].strip() if groups else "see the files"
        lines.append(f"{name} {package.version}: {license_name.strip()}")
        for file in files_of(package):
            source = Path(package.locate_file(file))
            if source.is_file():
                target = folder / name / "_".join(file.parts[1:])
                target.parent.mkdir(exist_ok=True)
                shutil.copy(source, target)
        if name.lower() == "pyside6":
            qt = package.version
    lines.append(f"Python {sys.version.split()[0]}: PSF-2.0 (https://docs.python.org/3/license.html)")
    if qt:
        lines += _qt_lines(qt)
        for text in sorted((Path(__file__).resolve().parent / "licenses").glob("*.txt")):
            shutil.copy(text, folder)
    (folder / "PACKAGES.txt").write_text("\n".join([*lines, ""]), encoding="utf-8")


def _qt_lines(qt: str) -> list[str]:
    """What the license of Qt asks an application to state. Only the Red Hat build contains Qt."""
    series = ".".join(qt.split(".")[:2])
    return [
        "",
        f"Qt {qt} and Qt for Python (PySide6) {qt}",
        "",
        "DiGiTerra uses these libraries under the GNU Lesser General Public License, version 3. The files",
        "LGPL-3.0.txt and GPL-3.0.txt have the texts. The libraries are separate, unchanged files in the folder",
        "_internal/PySide6, and a changed version of a library can take the place of its file there.",
        "The source code is at:",
        "  " + QT_SOURCE.format(series=series, version=qt),
        "  " + WEBENGINE_SOURCE,
        "  " + PYSIDE_SOURCE,
        "Qt WebEngine contains parts of Chromium, and https://doc.qt.io/qt-6/qtwebengine-licensing.html lists",
        "their licenses.",
        "",
        "The libxcb-cursor, libxcb-icccm, libxcb-image, libxcb-keysyms, libxcb-render-util, and libxcb-util",
        "files are the XCB utility libraries (https://xcb.freedesktop.org) under the MIT license.",
    ]


if __name__ == "__main__":
    main(Path(sys.argv[1]))
