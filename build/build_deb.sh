#!/bin/bash
# Make the package for Ubuntu from dist/DiGiTerra, which build/build_redhat.sh writes: the same
# application runs on both systems. Needs dpkg-deb, which Ubuntu has.
# The first argument names another application folder.

set -e

cd "$(dirname "${BASH_SOURCE[0]}")/.."

app="$(realpath "${1:-dist/DiGiTerra}")"
if [ ! -x "$app/DiGiTerra" ] || [ ! -d "$app/licenses" ]; then
    echo "$app is not an application of build/build_redhat.sh. Run that script first."
    exit 1
fi
version="$(sed -n 's/^version = "\(.*\)"$/\1/p' "$app/_internal/pyproject.toml")"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
chmod 755 "$work"
mkdir -p "$work/DEBIAN" "$work/opt" "$work/usr/bin" dist
cp -a "$app" "$work/opt/DiGiTerra"
ln -s /opt/DiGiTerra/DiGiTerra "$work/usr/bin/digiterra"
install -D -m 644 build/digiterra.desktop "$work/usr/share/applications/digiterra.desktop"
for size in 32 48 64 128 256; do
    install -D -m 644 "static/app_icon_$size.png" "$work/usr/share/icons/hicolor/${size}x$size/apps/digiterra.png"
done
install -D -m 644 build/deb/apparmor "$work/usr/share/digiterra/apparmor"
install -D -m 644 LICENSE "$work/usr/share/doc/digiterra/copyright"
size="$(du -sk "$work" | cut -f1)"
sed -e "s/@VERSION@/$version/" -e "s/@SIZE@/$size/" build/deb/control > "$work/DEBIAN/control"
install -m 755 build/deb/postinst build/deb/postrm "$work/DEBIAN/"

package="dist/DiGiTerra-$version-Ubuntu.amd64.deb"
echo "Writing the package (some minutes) ..."
dpkg-deb --root-owner-group -Zxz --build "$work" "$package"

echo
echo "Build successful: $package"
sha256sum "$package"
