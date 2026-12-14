#!/usr/bin/env bash
# Use the matching native ABI. New Swift sources may need symbols that the
# most recently published archive does not have.
set -euo pipefail
cd "$(dirname "$0")/.."
repo=haplollc/Mirage
tag=sdcpp-0.4.3
asset=sdcpp.xcframework.zip
expected=sha256:086859b6203c46ed63cb43bdcb71d7772b214a6454557ebeab0d3a47964ad1b2

from_source() {
    echo "Building $tag from the pinned sources."
    if [[ ! -f Sources/CMirage/vendor/sd-cpp/ggml/CMakeLists.txt ||
          ! -f Sources/CMirage/vendor/qwentts/src/qwen.cpp ]]; then
        git submodule update --init --recursive
    fi
    ./Scripts/build-xcframework.sh all
}

if ! command -v gh >/dev/null; then
    from_source
    exit
fi

# Older gh releases omit the digest when converting release view --json.
# The REST endpoint preserves GitHub's asset metadata across CLI versions.
digest=$(gh api "repos/$repo/releases/tags/$tag" \
    --jq '.assets[] | select(.name == "sdcpp.xcframework.zip") | .digest' 2>/dev/null || true)
if [[ ! "$digest" =~ ^sha256:[a-f0-9]{64}$ ]]; then
    from_source
    exit
fi
if [[ "$digest" != "$expected" ]]; then
    echo "Release digest differs from the pinned checksum for $tag" >&2
    exit 1
fi
mkdir -p Frameworks
stage=$(mktemp -d Frameworks/.fetch.XXXXXXXX)
trap 'rm -r "$stage"' EXIT
if ! gh release download "$tag" --repo "$repo" --pattern "$asset" --dir "$stage"; then
    from_source
    exit
fi
if [[ "sha256:$(shasum -a 256 "$stage/$asset" | awk '{print $1}')" != "$digest" ]]; then
    echo "Checksum mismatch for $tag" >&2
    exit 1
fi
ditto -x -k "$stage/$asset" "$stage/"
cmp ThirdPartyNotices.txt "$stage/sdcpp.xcframework/ThirdPartyNotices.txt"
for slice in macos-arm64 ios-arm64 ios-arm64-simulator; do
    location="$stage/sdcpp.xcframework/$slice"
    cmp "$location/Headers/MirageC.h" Sources/CMirage/include/MirageC.h
    nm -gU "$location/libmirage-sdcpp.a" 2>/dev/null | awk '{print $NF}' > "$stage/symbols"
    while read -r sym; do
        [[ "$sym" == _mirage_* ]] || continue
        grep -Fxq "$sym" "$stage/symbols" || { echo "Missing $sym for $slice" >&2; exit 1; }
    done < Scripts/mirage-exported-symbols.txt
done
dest=Frameworks/sdcpp.xcframework
if [[ -d "$dest" ]]; then mv "$dest" "$stage/previous"; fi
if ! mv "$stage/sdcpp.xcframework" "$dest"; then
    if [[ -d "$stage/previous" ]]; then mv "$stage/previous" "$dest"; fi
    exit 1
fi
echo "Installed $tag in $dest"
