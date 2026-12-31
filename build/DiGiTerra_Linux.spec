# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec file for Linux. Run from project root: pyinstaller build/DiGiTerra_Linux.spec
# With DIGITERRA_WINDOW=qt the application gets its own Qt window library (build/build_redhat.sh).

from PyInstaller.utils.hooks import collect_submodules, copy_metadata
import os
import re

# Paths relative to spec file (build/); SPECPATH is the directory containing the spec
_SPEC_DIR = os.path.abspath(SPECPATH)
_PROJECT_ROOT = os.path.normpath(os.path.join(_SPEC_DIR, '..'))

hiddenimports = (
    collect_submodules("xlsxwriter")
    + collect_submodules("openpyxl")
    + collect_submodules("seaborn")
    + collect_submodules("shap")
    # scikit-learn 1.9 indexes frames through narwhals, whose interchange module is
    # imported inside a function (narwhals/translate.py), so the analysis misses it
    + collect_submodules("narwhals")
    # skops.io imports its per-library serializers (skops.io._sklearn etc.) by name
    # at save time, so the analysis misses them and every fitted model is discarded
    + collect_submodules("skops")
    # skops/io/old has no __init__.py, so collect_submodules skips it, but
    # skops.io._persist imports these by name to read older bundle protocols
    + ["skops.io.old._general_v0", "skops.io.old._numpy_v0", "skops.io.old._numpy_v1"]
)

# package_versions() in reporting/bundle.py reads installed versions with
# importlib.metadata, which needs the dist-info folders, and the app's own version
# from pyproject.toml when it is not installed as a package.
_metadata = []
for _pkg in ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "seaborn", "shap", "skops",
             "scikit-optimize", "openpyxl", "xlsxwriter", "flask", "pyarrow", "joblib"):
    try:
        _metadata += copy_metadata(_pkg)
    except Exception:
        pass

datas = [
    (os.path.join(_PROJECT_ROOT, "templates"), "templates"),
    (os.path.join(_PROJECT_ROOT, "static"), "static"),
    (os.path.join(_PROJECT_ROOT, "python_scripts"), "python_scripts"),
    # The welcome screen's example and the inference page's example rows are served
    # from this folder, so the built application has to carry it.
    (os.path.join(_PROJECT_ROOT, "examples"), "examples"),
    (os.path.join(_PROJECT_ROOT, "pyproject.toml"), "."),
] + _metadata

_QT = os.environ.get("DIGITERRA_WINDOW") == "qt"
if _QT:
    hiddenimports += ["qtpy", "webview.platforms.qt"]

# The parts of Qt that the window needs, all of them offered under the LGPL. PyInstaller also
# collects the rest of Qt, and some of that has the GPL only, such as Qt Virtual Keyboard
# (https://doc.qt.io/qt-6/licensing.html). A part that is not named here stays out.
_QT_PARTS = {
    "Core", "DBus", "Gui", "Network", "OpenGL", "OpenGLWidgets", "Positioning", "PrintSupport", "Qml", "QmlMeta",
    "QmlModels", "QmlWorkerScript", "Quick", "QuickWidgets", "Svg", "WaylandClient", "WebChannel", "WebChannelQuick",
    "WebEngineCore", "WebEngineWidgets", "Widgets", "WlShellIntegration", "XcbQpa",
}  # fmt: skip
_QT_LIBRARY = re.compile(r"(?:^|/)(?:libQt6(\w+)\.so|Qt(\w+)\.abi3\.so)")
_QT_PLUGINS = re.compile(
    r"/plugins/(platforms/libq(xcb|wayland|offscreen)\.|platformthemes/|xcbglintegrations/|wayland-(shell|graphics|dec)"
    r"|platforminputcontexts/lib(compose|ibus)|imageformats/|iconengines/|tls/|printsupport/)"
)
_QT_FILES_LEFT_OUT = re.compile(
    r"PySide6/Qt/qml/|qtwebengine_devtools_resources|\.debug\.(pak|bin)|libpyside6qml"
    r"|PySide6/Qt/translations/(?!qtwebengine_locales/en-US\.pak)"
)
# Qt needs these helpers of the window system, and Red Hat does not install libxcb-cursor by default.
# Every other library that the build computer has in its system folders stays out, and the application
# uses the one of the computer where it runs. A graphics driver, for example, loads the C++ library
# of its own system, and an older copy from the application would stop it.
_BUNDLED_SYSTEM_LIBRARIES = re.compile(r"libxcb-(cursor|icccm|image|keysyms|render-util|util)\.so")


def _is_in_the_qt_build(entry):
    name, source = entry[0], str(entry[1])
    if source.startswith(("/usr/lib", "/lib")):
        return bool(_BUNDLED_SYSTEM_LIBRARIES.match(name))
    library = _QT_LIBRARY.search(name)
    if library:
        return (library.group(1) or library.group(2)) in _QT_PARTS
    if "PySide6/Qt/plugins/" in name:
        return bool(_QT_PLUGINS.search(name))
    return not _QT_FILES_LEFT_OUT.search(name)


block_cipher = None

a = Analysis(
    [os.path.join(_PROJECT_ROOT, "desktop_app.py")],
    pathex=[_PROJECT_ROOT],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[os.path.join(_SPEC_DIR, "qt_window_hook.py")] if _QT else [],
    # The optional installs (requirements/nn.txt, requirements/boost.txt) stay out of the
    # desktop application, also when the build environment has them. The application then
    # lists the 69 base models. PyTorch alone adds about 1 GB to the build.
    excludes=["torch", "torchvision", "torchaudio", "tabicl", "huggingface_hub", "lightgbm", "catboost"]
    + (["gi", "tkinter"] if _QT else []),
    noarchive=False,
)

if _QT:
    a.binaries = [entry for entry in a.binaries if _is_in_the_qt_build(entry)]
    a.datas = [entry for entry in a.datas if _is_in_the_qt_build(entry)]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DiGiTerra",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,  # Set to True if you want to see console output for debugging
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=os.path.join(_PROJECT_ROOT, "static", "app_icon_256.png") if os.path.exists(os.path.join(_PROJECT_ROOT, "static", "app_icon_256.png")) else None,  # Linux can use PNG or create .xpm format
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="DiGiTerra",
)
