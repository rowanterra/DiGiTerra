#!/bin/bash
# Make the package for Red Hat Enterprise Linux from dist/DiGiTerra, which build/build_redhat.sh writes.
# Needs rpmbuild (sudo dnf install rpm-build). The first argument names another application folder.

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
mkdir -p "$work/SOURCES" dist
cp build/digiterra.desktop static/app_icon_*.png "$work/SOURCES/"
echo "Writing the package (some minutes) ..."
rpmbuild -bb --quiet --define "_topdir $work" --define "app_version $version" --define "app_folder $app" \
    build/digiterra.rpm.spec

package="dist/DiGiTerra-$version-RedHat.x86_64.rpm"
cp "$work/RPMS/x86_64/digiterra-$version-1.x86_64.rpm" "$package"

echo
echo "Build successful: $package"
sha256sum "$package"
