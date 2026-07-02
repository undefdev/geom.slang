#!/usr/bin/env bash
# Inline the geom module into a playground demo so it can be pasted into the
# https://shader-slang.org/slang-playground/ sandbox, which is single-file and
# doesn't resolve user `import` statements.
#
# Strips:
#   - `module geom;`           (only meaningful inside a module file)
#   - `implementing geom;`     (included files are flattened)
#   - `__include ...;`         (we expand includes here)
#   - `import geom;`           (we're inlining instead)
# Leaves `public` keywords alone — they're harmless outside a module.

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

demos=(playground/hex_height.slang playground/csg_2d.slang playground/raymarch_3d.slang playground/lit_3d.slang playground/landscape.slang playground/terrain_3d.slang playground/extruded_3d.slang playground/helix.slang playground/advanced_erosion_terrain.slang)
mkdir -p playground/dist

# Filter the geom module once. Each demo appends after the same prelude.
geom_filtered="$(mktemp -t geom.XXXXXX.slang)"
trap 'rm -f "$geom_filtered"' EXIT

geom_sources=()

geom_source_seen() {
    local candidate="$1"
    local src
    if [[ ${#geom_sources[@]} -gt 0 ]]; then
        for src in "${geom_sources[@]}"; do
            if [[ "$src" == "$candidate" ]]; then
                return 0
            fi
        done
    fi
    return 1
}

collect_geom_source() {
    local src="$1"
    if geom_source_seen "$src"; then
        return
    fi
    geom_sources+=("$src")

    local src_dir include_path resolved
    src_dir="$(dirname "$src")"
    while IFS= read -r include_path; do
        resolved="$src_dir/$include_path"
        if [[ ! -f "$resolved" && -f "${resolved}.slang" ]]; then
            resolved="${resolved}.slang"
        fi
        if [[ ! -f "$resolved" ]]; then
            echo "missing __include source: $resolved" >&2
            exit 1
        fi
        collect_geom_source "$resolved"
    done < <(sed -n 's/^[[:space:]]*__include[[:space:]]*"\([^"]*\)"[[:space:]]*;.*/\1/p' "$src")
}

collect_geom_source geom/geom.slang

for src in "${geom_sources[@]}"; do
    sed \
        -e '/^[[:space:]]*module[[:space:]][[:space:]]*geom[[:space:]]*;/d' \
        -e '/^[[:space:]]*implementing[[:space:]][[:space:]]*geom[[:space:]]*;/d' \
        -e '/^[[:space:]]*__include[[:space:]]/d' \
        "$src"
done > "$geom_filtered"

for demo in "${demos[@]}"; do
    name="$(basename "$demo" .slang)"
    out="playground/dist/${name}.playground.slang"

    {
        printf '// === auto-bundled: geom module inlined into %s ===\n' "$demo"
        printf '// Edit the originals (geom/geom.slang, geom/src/*.slang, or %s) then\n' "$demo"
        printf '// re-run scripts/playground-bundle.sh.\n\n'

        cat "$geom_filtered"
        printf '\n// ─── demo ───\n\n'
        sed '/^import geom;/d' "$demo"
    } > "$out"

    printf '  %s  (%d lines)\n' "$out" "$(wc -l < "$out")"
done
