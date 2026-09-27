#!/usr/bin/env bash
# Compile the geom test shaders to all five targets; naga validates the WGSL.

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
targets=(wgsl glsl spirv hlsl metal)
extensions=(wgsl glsl spv hlsl metal)

for i in "${!test_names[@]}"; do
    test_name="${test_names[$i]}"
    entry="${test_entries[$i]}"

    for j in "${!targets[@]}"; do
        target="${targets[$j]}"
        out="build/geom/${test_name}.${extensions[$j]}"

        "$slangc" "geom/tests/${test_name}.slang" -I geom \
            -target "$target" -entry "$entry" -stage fragment \
            -o "$out"

        if [[ "$target" == wgsl ]]; then
            naga "$out"
        fi
        printf "  ok    %-6s %s\n" "$target" "$out"
    done
done
