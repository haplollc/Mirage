#!/usr/bin/env bash
# Exercise native callback lifetime and isolation without any model downloads.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(mktemp -d "${TMPDIR:-/tmp}/mirage-preview.XXXXXXXX")
trap 'rm -rf "$out"' EXIT
wrap=Sources/CMirage
sd="$wrap/vendor/sd-cpp"
xcrun clang++ -std=c++17 -g -O1 -Wl,-dead_strip -fsanitize="${MIRAGE_SANITIZER:-address,undefined}" \
    -I"$wrap/sd" -I"$wrap/include" -I"$sd/include" -I"$sd/ggml/include" \
    Tests/Native/ScopedPreviewTests.cpp -o "$out/preview"
"$out/preview"
echo "800 simulated renders passed."
