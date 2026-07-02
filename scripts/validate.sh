#!/usr/bin/env bash
# Compile geom shader tests to WGSL and validate them with naga.

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

if ! command -v naga >/dev/null 2>&1; then
    echo "naga not found. Install with: brew install naga-cli (or cargo install naga-cli)" >&2
    exit 1
fi

if [[ -n "${SLANGC:-}" ]]; then
    slangc="$SLANGC"
elif command -v slangc >/dev/null 2>&1; then
    slangc="slangc"
else
    echo "slangc not found. Set SLANGC or install slangc on PATH." >&2
    exit 1
fi

mkdir -p build/geom
test_names=(compile_test robustness_test)
test_entries=(fsTest fsRobustness)

for i in "${!test_names[@]}"; do
    test_name="${test_names[$i]}"
    entry="${test_entries[$i]}"
    out="build/geom/${test_name}.wgsl"

    "$slangc" "geom/tests/${test_name}.slang" -I geom \
        -target wgsl -entry "$entry" -stage fragment \
        -o "$out"

    naga "$out"
    printf "  ok    %s\n" "$out"
done
