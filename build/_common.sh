#!/bin/bash
# Common functions for build scripts

# Ensure we're in the project root
ensure_project_root() {
    if [ -f "../desktop_app.py" ]; then
        cd ..
    fi
}

# Select the Python that builds the application.
# The order is DIGITERRA_PYTHON, the project environment .venv that the README install
# steps make, and the python of the active environment. A system python3 is not used,
# because it can be a newer version without the DiGiTerra packages.
select_python() {
    if [ -n "$DIGITERRA_PYTHON" ]; then
        PY="$DIGITERRA_PYTHON"
    elif [ -x ".venv/bin/python" ]; then
        PY=".venv/bin/python"
    elif command -v python >/dev/null 2>&1; then
        PY="python"
    else
        echo "No Python for the build was found."
        echo "Make the project environment with the README install steps (.venv),"
        echo "or set DIGITERRA_PYTHON to a Python 3.11, 3.12, or 3.13 that has the packages."
        exit 1
    fi
    if ! "$PY" -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3, 11), (3, 12), (3, 13)) else 1)"; then
        echo "$PY is not Python 3.11, 3.12, or 3.13. DiGiTerra builds on these three versions."
        exit 1
    fi
    if ! "$PY" -c "import flask, sklearn, shap, webview" 2>/dev/null; then
        echo "$PY does not have the DiGiTerra packages. Install them first:"
        echo "  $PY -m pip install -r requirements.txt"
        exit 1
    fi
    echo "Building with $PY ($("$PY" -c 'import sys; print(sys.version.split()[0])'))"
}

# Check and install PyInstaller if needed
check_pyinstaller() {
    select_python
    if ! "$PY" -c "import PyInstaller" 2>/dev/null; then
        echo "PyInstaller is not installed. Installing..."
        "$PY" -m pip install pyinstaller
    else
        echo "PyInstaller is already installed."
    fi
}

# Run PyInstaller build
run_build() {
    local spec_file=$1
    echo
    echo "Running PyInstaller..."
    "$PY" -m PyInstaller --noconfirm "$spec_file"

    if [ $? -ne 0 ]; then
        echo
        echo "Build failed! Check the output above for errors."
        exit 1
    fi
}
