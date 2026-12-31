#!/bin/bash
# Make the disk image for macOS from dist/DiGiTerra.app, which build/build_macos.sh writes.
# The image shows the application beside a link to the Applications folder, and the user drags one to the other.

set -e

cd "$(dirname "${BASH_SOURCE[0]}")/.."

app="dist/DiGiTerra.app"
if [ ! -d "$app" ]; then
    echo "$app was not found. Run build/build_macos.sh first."
    exit 1
fi

# A Mac calls a downloaded application damaged when a file in it does not match the signature.
codesign --verify --deep --strict "$app"

version="$(/usr/libexec/PlistBuddy -c 'Print CFBundleShortVersionString' "$app/Contents/Info.plist")"
case "$(uname -m)" in
    arm64) chip="AppleSilicon" ;;
    *) chip="Intel" ;;
esac
image="dist/DiGiTerra-$version-Mac-$chip.dmg"

folder="$(mktemp -d)"
trap 'rm -rf "$folder"' EXIT
# ditto keeps the links and the signature of the application.
ditto "$app" "$folder/DiGiTerra.app"
ln -s /Applications "$folder/Applications"
hdiutil create -volname "DiGiTerra $version" -srcfolder "$folder" -ov -format UDZO "$image"

echo
echo "Build successful: $image"
shasum -a 256 "$image"
