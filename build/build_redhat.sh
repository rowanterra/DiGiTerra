#!/bin/bash
# Build the DiGiTerra application for Red Hat Enterprise Linux 9 and later, AlmaLinux, and Rocky Linux.
# The application has Python, the packages, and its own Qt window library, so the computer where it
# runs needs no install. Run this script on version 9, also for version 10: an application built on a
# newer system does not start on an older one. docs/BUILD_INSTRUCTIONS.md has the packages to install first.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_common.sh"
cd "$SCRIPT_DIR/.."

# The C library of Red Hat Enterprise Linux 9. The application must not ask for a newer one.
NEWEST_GLIBC=2.34

glibc="$(getconf GNU_LIBC_VERSION | cut -d' ' -f2)"
if [ "$(printf '%s\n' "$glibc" "$NEWEST_GLIBC" | sort -V | tail -1)" != "$NEWEST_GLIBC" ]; then
    echo "This system has glibc $glibc. Build on Red Hat Enterprise Linux 9, AlmaLinux 9, or Rocky Linux 9 (glibc $NEWEST_GLIBC)."
    exit 1
fi

check_pyinstaller
if ! "$PY" -c "import PySide6, qtpy" 2>/dev/null; then
    echo "The window library is not installed. Install it first:"
    echo "  $PY -m pip install -r build/requirements_qt.txt"
    exit 1
fi

# The application takes no Python library from the system folders, and the Python of Red Hat has its
# library there. The Python that uv installs has its own library and its own OpenSSL.
if [ "$("$PY" -c 'import sys; print(sys.base_prefix)')" = "/usr" ]; then
    echo "$PY is the Python of the system, and an application built with it does not start on another computer."
    echo "Make the environment with uv, as docs/BUILD_INSTRUCTIONS.md states:"
    echo "  uv venv --seed --managed-python --python 3.12 .venv"
    exit 1
fi

export DIGITERRA_WINDOW=qt
run_build "build/DiGiTerra_Linux.spec"

app="dist/DiGiTerra"
for library in cursor icccm image keysyms render-util util; do
    if ! ls "$app/_internal/libxcb-$library.so"* >/dev/null 2>&1; then
        echo "libxcb-$library is not in the application. Install the xcb-util packages of docs/BUILD_INSTRUCTIONS.md and build again."
        exit 1
    fi
done

if ! ls "$app/_internal/libpython3."*.so* >/dev/null 2>&1; then
    echo "The library of Python is not in the application, so it would not start."
    exit 1
fi

cp LICENSE "$app/LICENSE"
"$PY" build/collect_licenses.py "$app/licenses"

version="$("$PY" -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')"
archive="dist/DiGiTerra-$version-RedHat-x86_64.tar.xz"
echo "Writing $archive (some minutes) ..."
XZ_OPT="-T0 -6" tar --owner=0 --group=0 -cJf "$archive" -C dist DiGiTerra

echo
echo "Build successful: $archive"
echo "build/build_rpm.sh makes the package that installs with dnf."
sha256sum "$archive"
