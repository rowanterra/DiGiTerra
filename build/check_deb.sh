#!/bin/bash
# Install the package, start DiGiTerra, and remove it. For a test system, as root.
# Run: build/check_deb.sh dist/DiGiTerra-0.4.1-Ubuntu.amd64.deb

set -e

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y "$(realpath "$1")"
test -f /usr/share/applications/digiterra.desktop
for size in 32 48 64 128 256; do
    test -f "/usr/share/icons/hicolor/${size}x$size/apps/digiterra.png"
done
echo "ok: the package installs, with its menu entry and icon"

# At a start, the application puts its own folder first in the search for libraries.
missing="$(find /opt/DiGiTerra/_internal -name 'libQt6WebEngineCore.so*' -o -name QtWebEngineProcess -o -name 'libqxcb.so' -o -name 'libqwayland*.so' -o -name 'libQt6WlShell*.so*' | LD_LIBRARY_PATH=/opt/DiGiTerra/_internal xargs -n1 ldd | grep 'not found' | sort -u || true)"
if [ -n "$missing" ]; then
    echo "FAILED: the package does not name these libraries: $missing"
    exit 1
fi
echo "ok: the window library finds every system library"

# The tools of this check come after the test of the libraries, because they install more of them.
apt-get install -y curl

# Without a screen DiGiTerra serves the browser, which is enough to see that it starts.
DIGITERRA_PORT=5873 digiterra >/tmp/digiterra_output.txt 2>&1 &
app=$!
for _ in $(seq 60); do
    if curl -s "http://127.0.0.1:5873/" | grep -q DiGiTerra; then
        echo "ok: the application starts and answers"
        kill "$app"
        wait "$app" || true
        apt-get remove -y digiterra
        test ! -e /opt/DiGiTerra
        test ! -e /etc/apparmor.d/digiterra
        echo "ok: the removal leaves no files"
        exit 0
    fi
    sleep 2
done
echo "FAILED: no answer in 2 minutes"
cat /tmp/digiterra_output.txt
exit 1
