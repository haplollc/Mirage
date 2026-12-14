#!/usr/bin/env bash
# Package the signed-off native slices. No weights or local build records.
set -euo pipefail
cd "$(dirname "$0")/.."
input=${MIRAGE_OUTPUT_DIR:-Frameworks}/sdcpp.xcframework
archive=${1:-Frameworks/sdcpp.xcframework.zip}
test -d "$input"
version=$(sed -n 's/^tag=sdcpp-//p' Scripts/fetch-xcframework.sh)
if [[ ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "Missing native version" >&2
    exit 1
fi
grep -Fq "return \"$version\";" Sources/CMirage/sd/MirageC.cpp
if [[ -e "$archive" ]]; then
    echo "Choose a new output file. $archive already exists." >&2
    exit 1
fi
stage=$(mktemp -d "${TMPDIR:-/tmp}/MirageRelease.XXXXXXXX")
trap 'rm -r "$stage"' EXIT
package="$stage/sdcpp.xcframework"
mkdir "$package"
cp "$input/Info.plist" "$package"
cp ThirdPartyNotices.txt "$package/"
for slice in macos-arm64 ios-arm64 ios-arm64-simulator; do
    src="$input/$slice"
    lib="$src/libmirage-sdcpp.a"
    cmp Sources/CMirage/include/MirageC.h "$src/Headers/MirageC.h"
    if LC_ALL=C grep -aEq '(/Users/|/private/var/folders/)' "$lib"; then
        echo "Build paths found in $slice. Rebuild the framework." >&2
        exit 1
    fi
    strings "$lib" | grep -Fx "$version" > "$stage/version" || {
        echo "Wrong native version in $slice" >&2
        exit 1
    }
    nm -gU "$lib" 2>/dev/null | awk '$NF ~ /^_mirage_/ {print $NF}' | LC_ALL=C sort -u > "$stage/actual"
    grep '^_mirage_' Scripts/mirage-exported-symbols.txt | LC_ALL=C sort -u > "$stage/expected"
    diff "$stage/expected" "$stage/actual"
    mkdir -p "$package/$slice/Headers"
    cp "$lib" "$package/$slice/"
    cp "$src"/Headers/{MirageC.h,module.modulemap} "$package/$slice/Headers/"
done
ditto -c -k --keepParent --norsrc "$package" "$stage/native.zip"
mv "$stage/native.zip" "$archive"
shasum -a 256 "$archive"
