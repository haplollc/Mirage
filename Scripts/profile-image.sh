#!/usr/bin/env bash
# Profile one fixed synthetic prompt on an Apple Silicon Mac.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MIRAGE_TEST_MODELS_DIR:?Set MIRAGE_TEST_MODELS_DIR to the Z-Image bundle}"
: "${MIRAGE_TEST_OUTPUT:?Set MIRAGE_TEST_OUTPUT to a new PNG path}"
if [[ -e "$MIRAGE_TEST_OUTPUT" ]]; then
    echo "Choose a new MIRAGE_TEST_OUTPUT path" >&2
    exit 1
fi
slice="$PWD/Frameworks/sdcpp.xcframework/macos-arm64"
tmp=$(mktemp -d)
trap 'rm -r "$tmp"' EXIT
xcrun swiftc -parse-as-library -O -I "$slice/Headers" -L "$slice" -lmirage-sdcpp \
    Sources/Mirage/*.swift Scripts/ImageProfile.swift -o "$tmp/profile"
export GGML_METAL_FUSION_DISABLE=1 GGML_METAL_TENSOR_DISABLE=1
/usr/bin/time -l "$tmp/profile"
