#!/bin/bash
# Open a disk image of DiGiTerra, copy the application out as a user does, and start it.
# Run: build/check_macos_dmg.sh dist/DiGiTerra-0.4.1-Mac-AppleSilicon.dmg

set -e

work="$(mktemp -d)"
mount="$work/image"
trap 'pkill -f "$work/DiGiTerra.app" || true; hdiutil detach "$mount" -quiet || true; rm -rf "$work"' EXIT

hdiutil attach "$1" -mountpoint "$mount" -nobrowse -readonly -quiet
[ "$(readlink "$mount/Applications")" = "/Applications" ]
echo "ok: the image has the application and a link to Applications"
ditto "$mount/DiGiTerra.app" "$work/DiGiTerra.app"
codesign --verify --deep --strict "$work/DiGiTerra.app"
echo "ok: the signature matches the files"

DIGITERRA_PORT=5872 "$work/DiGiTerra.app/Contents/MacOS/DiGiTerra" >"$work/output.txt" 2>&1 &
app=$!
for _ in $(seq 120); do
    if curl -s "http://127.0.0.1:5872/" | grep -q DiGiTerra; then
        sleep 5
        kill -0 "$app"
        echo "ok: the application starts and answers"
        exit 0
    fi
    sleep 2
done
echo "FAILED: no answer in 4 minutes"
cat "$work/output.txt"
exit 1
