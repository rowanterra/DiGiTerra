# -*- mode: python ; coding: utf-8 -*-
# macOS build. Run from project root: pyinstaller build/DiGiTerra.spec

from PyInstaller.utils.hooks import collect_submodules, copy_metadata
import os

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

block_cipher = None


a = Analysis(
    [os.path.join(_PROJECT_ROOT, "desktop_app.py")],
    pathex=[_PROJECT_ROOT],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # The optional installs (requirements-nn.txt, requirements-boost.txt) stay out of the
    # desktop application, also when the build environment has them. The application then
    # lists the 69 base models. PyTorch alone adds about 1 GB to the build.
    excludes=["torch", "torchvision", "torchaudio", "tabicl", "huggingface_hub", "lightgbm", "catboost"],
    noarchive=False,
)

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
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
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

# Note: macOS requires .icns format for app icons (PNG will not work)
# To create Terra_Axe_Logo.icns:
#   1. Use an online converter: https://cloudconvert.com/png-to-icns
#   2. Or use Image2icon app (macOS App Store)
#   3. Save the .icns file to static/Terra_Axe_Logo.icns
#   4. Then set icon to the path below (optional)
_ICNS = os.path.join(_PROJECT_ROOT, "static", "Terra_Axe_Logo.icns")
# The version shown in Finder and About comes from pyproject.toml, so the app
# and the package cannot report different numbers.
with open(os.path.join(_PROJECT_ROOT, "pyproject.toml"), "rb") as _fh:
    import tomllib

    _VERSION = tomllib.load(_fh)["project"]["version"]
app = BUNDLE(
    coll,
    name="DiGiTerra.app",
    icon=_ICNS if os.path.exists(_ICNS) else None,
    bundle_identifier=None,
    version=_VERSION,
    info_plist={"CFBundleShortVersionString": _VERSION, "CFBundleVersion": _VERSION},
)
