# Desktop build instructions

This page covers the desktop build on macOS, Windows, and Linux, and the web deployment with Docker or waitress.

Build commands run from the project root (the directory with `app.py`, `requirements.txt`, and `build/`), because the PyInstaller spec files resolve paths relative to the project root.

## Desktop and web

| Use | Command | Reference |
|-----|---------|-----------|
| Desktop app (macOS, Windows, Linux) | PyInstaller build, then a setup file, disk image, or package (Distribution) | this file |
| Web app, development | `python app.py` at http://127.0.0.1:5000 | README.md |
| Web app, production | waitress with one process (session state is in process memory) | docs/CONFIGURATION.md |
| Web app, container | Docker or Helm, with waitress inside the image | deploy/README.md |

Under a URL prefix (`URL_PREFIX=digiterra` in Docker), the app serves both `/` and `/digiterra/`, and health checks and reverse-proxy mounts work at either path.

### Frontend bundle

The page loads `static/js/init.js`, `core.js`, `upload.js`, `preprocess.js`, `modeling.js`, `inference.js`, and `app.js`. With `DIGITERRA_USE_JS_BUNDLE=1` the template loads `static/js/app.bundle.js` instead. `npm --prefix scripts/frontend run build` writes the bundle, and the bundle is committed. A deployment does not need npm. `npm run check-bundle` in CI fails when the committed bundle differs from a fresh build.

## Prerequisites

The build needs Python 3.11, 3.12, or 3.13, pip, and the packages in `requirements.txt` (`docs/DEPENDENCIES.md` lists the pins).

The build scripts use the Python of the project environment that the README install steps make, `.venv/bin/python` on macOS and Linux and `.venv\Scripts\python.exe` on Windows. `DIGITERRA_PYTHON` names another Python. Without a `.venv` folder, the macOS and Linux scripts use the `python` of the active environment. The scripts stop when the selected Python is not version 3.11 or 3.12 or does not have the DiGiTerra packages.

macOS: macOS 10.13 or later and the Xcode Command Line Tools.

Windows: Windows 10 or later. Some packages need the Visual C++ Redistributable. The desktop window needs the Microsoft Edge WebView2 Runtime, which Windows 11 includes and which Microsoft provides as a separate installer for Windows 10.

Linux: a current distribution (Ubuntu 20.04 or later, Fedora 32 or later), `build-essential` or the equivalent, and the GTK 3 development libraries for pywebview (`sudo apt-get install python3-dev libgtk-3-dev` on Debian and Ubuntu, `sudo dnf install python3-devel gtk3-devel` on Fedora). On Ubuntu, the build also needs the cairo, GObject introspection, and WebKit2GTK packages, and PyGObject from pip:

```bash
sudo apt-get install build-essential pkg-config libcairo2-dev libgirepository-2.0-dev gir1.2-webkit2-4.1
.venv/bin/python -m pip install PyGObject
```

Running the built app on Ubuntu needs `gir1.2-webkit2-4.1`. The browser tests (`tests/integration/test_browser_*.py`) need `libnss3`, `libnspr4`, and `libasound2t64`, or `playwright install --with-deps chromium`, which installs them.

### Optional installs

The three build files exclude PyTorch, LightGBM, and CatBoost (`excludes` in `build/*.spec`). A desktop application therefore has the 69 base models, also when the build environment has `requirements/nn.txt` or `requirements/boost.txt` installed. A build of 2026-12-24 on Windows without the exclusion contained PyTorch (1,168 MB in `dist`) and CatBoost and did not contain the LightGBM library. The optional models run from a source install (`python app.py` or `python desktop_app.py`).

## macOS

Script:

```bash
chmod +x build/build_macos.sh
./build/build_macos.sh
```

Manual:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install pyinstaller
.venv/bin/python -m PyInstaller build/DiGiTerra.spec
```

Output: `dist/DiGiTerra.app`. `./build/build_macos_dmg.sh` then writes the disk image `dist/DiGiTerra-Mac-AppleSilicon.dmg`, in which the user drags DiGiTerra to Applications. There is no image for a Mac with an Intel processor because some pins have no ready-made package for it.

## Windows

Script (double-click or run from a Command Prompt at the project root):

```cmd
build\build_windows.bat
```

Manual:

```cmd
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install pyinstaller
.venv\Scripts\python -m PyInstaller build\DiGiTerra_Windows.spec
```

Output: `dist/DiGiTerra/` with `DiGiTerra.exe`, the supporting DLLs and Python libraries, and the `templates/`, `static/`, and `python_scripts/` directories.

`build\build_windows_setup.bat` then writes the setup file `dist\DiGiTerra-Windows-Setup.exe` with [Inno Setup 6](https://jrsoftware.org/isinfo.php). The setup asks whether to install for one user, which needs no administrator, or for all users. DiGiTerra goes into the Start menu and into the list of installed apps, where it is removed. A newer setup replaces the earlier version, and the results in `%APPDATA%\DiGiTerra` stay. An administrator can install without questions:

```cmd
DiGiTerra-Windows-Setup.exe /VERYSILENT /NORESTART /ALLUSERS
```

## Linux

Script:

```bash
chmod +x build/build_linux.sh
./build/build_linux.sh
```

Manual:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install pyinstaller
.venv/bin/python -m PyInstaller build/DiGiTerra_Linux.spec
```

Icon (optional): the spec uses `static/app_icon_256.png` when the file exists. `scripts/make_app_icon.py` draws the icon files of every system.

Output: `dist/DiGiTerra/` with the `DiGiTerra` executable, the supporting libraries, and the `templates/`, `static/`, and `python_scripts/` directories. The whole folder is distributed. The end user extracts the folder, runs `chmod +x DiGiTerra/DiGiTerra`, and starts `./DiGiTerra/DiGiTerra`.

## Red Hat Enterprise Linux

`build/build_redhat.sh` makes an application for Red Hat Enterprise Linux 9 and 10, AlmaLinux, and Rocky Linux on 64-bit Intel and AMD computers. The application has Python, the packages, and its own Qt window library, because Red Hat has no GTK web view for Python 3.12. The computer where it runs needs a desktop and no other install.

The build runs on version 9, also for version 10, because an application that was built on a newer system does not start on an older one. The script stops on a system that is too new. A container of AlmaLinux 9 is enough. The Python for the build comes from [uv](https://docs.astral.sh/uv/), because the application cannot include the library of the system Python:

```bash
sudo dnf install epel-release
sudo dnf install python3-pip binutils xz xcb-util xcb-util-cursor xcb-util-image xcb-util-keysyms xcb-util-renderutil xcb-util-wm
python3 -m pip install --user uv
uv venv --seed --managed-python --python 3.12 .venv
.venv/bin/python -m pip install -r requirements.txt -r build/requirements_qt.txt
./build/build_redhat.sh
```

Output: `dist/DiGiTerra-<version>-RedHat-x86_64.tar.xz`, about 270 MB, and 950 MB after it is extracted. The user extracts the file and double-clicks `DiGiTerra` in the folder. The first start puts DiGiTerra in the application menu of the user, and a later start corrects the entry when the folder was moved. A `.zip` in place of the `.tar.xz` loses the links between the libraries.

`./build/build_rpm.sh` (`sudo dnf install rpm-build`) then writes the package `dist/DiGiTerra-RedHat.x86_64.rpm`, which an administrator installs for all users. The package puts DiGiTerra in `/opt/DiGiTerra` and in the application menu, and `dnf` adds the system libraries that are missing. The first start of the installed copy removes the menu entry of an extracted copy.

```bash
sudo dnf install ./DiGiTerra-RedHat.x86_64.rpm
sudo dnf remove digiterra
```

Before the window opens, the application tries Qt once in a separate process (`DiGiTerra --check-window`). When that fails, for example because the computer has no `libxkbcommon-x11`, DiGiTerra opens in the default browser, and the log file has the reason. DiGiTerra then runs until the user logs out, and another double-click opens its page again. Ctrl+C ends it when it was started in a terminal.

A test of the build needs a computer without the `xcb-util` packages, because the application has these libraries itself and the build computer hides a mistake there.

The `licenses` folder has to stay in the application (`docs/THIRD_PARTY_NOTICES.md`).

## Ubuntu

The application of `build/build_redhat.sh` also runs on Ubuntu 22.04 and later. `./build/build_deb.sh` writes the package `dist/DiGiTerra-Ubuntu.amd64.deb` from `dist/DiGiTerra`, or from the application folder that is its first argument. The package puts DiGiTerra in `/opt/DiGiTerra` and in the application menu, and `apt` adds the system libraries that are missing.

```bash
sudo apt install ./DiGiTerra-Ubuntu.amd64.deb
sudo apt remove digiterra
```

Ubuntu 24.04 and later allow the sandbox of a web view only for programs with an AppArmor profile. The package installs one (`build/deb/apparmor`) and removes it again.

## Troubleshooting

"Module not found" at runtime: `python scripts/check_requirements.py` confirms that each package in `requirements.txt` imports. A package that PyInstaller does not detect goes in `hiddenimports` in the spec file.

Executable size: PyInstaller includes the interpreter and the dependencies. DiGiTerra builds have been 400 to 800 MB.

Crash at startup: set `DIGITERRA_DEBUG=1` (`set DIGITERRA_DEBUG=1` on Windows) and read the log file listed in README.md. Building with `console=True` in the spec file shows the error in a terminal.

Linux "No module named 'webview'": install the GTK 3 development libraries, then `.venv/bin/python -m pip install --force-reinstall pywebview`.

Antivirus on Windows: some antivirus programs report PyInstaller executables as suspicious. A signed executable or an allowlist entry stops the report.

macOS first launch: macOS stops an application without a Developer ID signature. After the first try, System Settings, Privacy & Security has the button Open Anyway. A Developer ID signature and notarization by Apple avoid the message.

Windows first launch: Windows Defender may show a SmartScreen prompt. More info, then Run anyway, starts the app. Code signing avoids the prompt.

Linux: library requirements differ between distributions, and a build is tested on the distribution where the build will run.

## Checking the build

1. macOS: double-click `dist/DiGiTerra.app`.
2. Windows: double-click `dist/DiGiTerra/DiGiTerra.exe`.
3. Linux: run `dist/DiGiTerra/DiGiTerra`.

A working build starts without an error, displays the page, accepts a CSV upload, plots a figure, and writes files to the platform directories listed in README.md.

## Distribution

| System | File | Script |
|--------|------|--------|
| Windows 10 and 11 (64-bit) | `DiGiTerra-Windows-Setup.exe` | `build\build_windows_setup.bat` |
| macOS (Apple silicon) | `DiGiTerra-Mac-AppleSilicon.dmg` | `build/build_macos_dmg.sh` |
| Red Hat Enterprise Linux 9 and 10 | `DiGiTerra-RedHat.x86_64.rpm` | `build/build_rpm.sh` |
| Ubuntu 22.04, 24.04, and 26.04 | `DiGiTerra-Ubuntu.amd64.deb` | `build/build_deb.sh` |

The workflow Installers (`.github/workflows/installers.yml`) builds the four files for a version tag, installs each on a clean system, starts DiGiTerra, and removes it again. The files are on the page of the run under Artifacts for 30 days, and a person attaches them to the release. The file names have no version, because the links in `README.md` open the file with that name in the newest release. The checks are `build/check_windows_setup.ps1`, `build/check_macos_dmg.sh`, `build/check_rpm.sh`, and `build/check_deb.sh`. The Red Hat package is also installed on the free system images of Red Hat (`redhat/ubi9` and `redhat/ubi10`), where AlmaLinux supplies the desktop libraries that the images lack.

Other Linux distributions: a `.tar.xz` of `dist/DiGiTerra`.
