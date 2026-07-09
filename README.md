# geom.slang

A differentiable geometry library for [Slang](https://shader-slang.org/):
2D/3D signed distance fields, typed CSG combinators, raymarching, autodiff
surface normals, quaternions, noise, color spaces, and PBR helpers — designed
so call-site code reads like geometry, not like inline assembly.

```slang
import geom;

// Composition is a value; Slang monomorphises it into one inlined function.
let scene = smoothUnion3(
    translated3(Sphere(1.0), float3(1.0, 0.0, 0.0)),
    Box3D(float3(0.6)),
    0.2
);

let hit = scene.raymarch(ray);        // sphere trace + autodiff normal
let n   = scene.surfaceNormal(p);     // one backward-AD pass, not 6 SDF evals
let d   = (Circle(20.0) | Box2D(float2(15.0))).distance(p);   // operator CSG
```

## Why this library

- **Autodiff-first.** Anything differentiable almost everywhere gets
  `[Differentiable]`, kinks included — every `min` in a union and `abs` in a fold
  fails only on a measure-zero set, and autodiff carries a subgradient through
  (the ReLU-at-zero move), so almost-everywhere is enough. What stays out is code
  with *dead* gradients (`floor`-based indexing) or hard branches, and it says so
  in its doc comments. Surface normals come from one backward-mode pass through
  the SDF instead of six central-difference evaluations, and the whole stack
  stays composable for inverse-rendering and optimisation work.
- **Two API styles, one codegen.** A functional layer (`sdCircle`,
  `opSmoothUnion`, …) and a typed-generic layer (`Circle`, `SmoothUnion2<A, B>`,
  operators `|`/`&`/`-`). Slang specialises the generics at compile time, so
  both styles emit the same machine code — pick per call site.
- **Batteries for procedural scenes.** Hex-grid math (axial coords, cube
  rounding), path extrusion along polylines and *arbitrary parametric curves*
  (closest-point solved per pixel with bracketed Newton iterations, made
  autodiff-correct via `detach()`), Perlin/value/Worley noise with
  compile-time-unrolled FBM, Oklab, ACES, GGX, and a fast terrain erosion
  filter with analytically tracked slopes.

See [`geom/README.md`](geom/README.md) for the full API overview.

## Try it in 30 seconds

Every demo in `playground/` has a **single-file bundle** in `playground/dist/`
with the library inlined. Paste one into the
[Slang playground](https://shader-slang.org/slang-playground/) and run —
no install, no build.

Good starting points: `csg_2d` (typed CSG), `raymarch_3d` (lit 3D scene),
`helix` (a user-defined parametric curve extruded into a solid — the library
does the closest-point solve), `terrain_3d` (FBM heightfield, AD normals,
Oklab altitude ramp, ACES), and `advanced_erosion_terrain` (the erosion
filter end-to-end — a faithful port of Rune Skovbo Johansen's Shadertoy,
with the filter's analytically tracked slopes driving the shading).

After editing library or demo sources, regenerate the bundles with
`scripts/playground-bundle.sh`.

## Using it in your project

Put the `geom/` directory on your include path and import the module:

```sh
slangc your_shader.slang -I path/to/geom.slang/geom -target metal ...
```

```slang
import geom;
```

`geom/geom.slang` is the public umbrella module; implementation files live
under `geom/src/` and are `__include`d into it, so callers see one stable
module.

## Compiler

The known-good compiler is **Slang 2026.9.1** — the newest release that
builds this library on all five targets (WGSL, GLSL, SPIR-V, HLSL, Metal).

> ℹ️ Slang 2026.9.2 and 2026.10 break `__bwd_diff` of a member method
> ([shader-slang/slang#11356](https://github.com/shader-slang/slang/issues/11356)),
> which is the natural way to write the library's autodiff normals — and it is
> what the online Slang playground runs. The library sidesteps the bug (the
> `gradient` default methods differentiate free-function relays instead of
> `this.distance`), so validation passes on 2026.7.1 / 2026.9.1 / 2026.9.2 /
> 2026.10 and the playground bundles load on current compilers. 2026.9.1
> remains the most-tested release. If you extend the library: never apply
> `__bwd_diff`/`__fwd_diff` to a member method — route it through a free
> generic function.

A versioned install with a stable symlink makes the pin painless:

```
~/.local/slang/
├── 2026.9.1/            # known-good
└── current -> 2026.9.1  # put current/bin on PATH
```

## Validation

```sh
scripts/validate.sh
```

Compiles the test shaders under `geom/tests/` to WGSL with `slangc`
(`$SLANGC` if set, otherwise `slangc` on `PATH`) and validates the output
with [naga](https://github.com/gfx-rs/wgpu/tree/trunk/naga)
(`brew install naga-cli` or `cargo install naga-cli`).
`geom/tests/compile_test.slang` exercises every public symbol;
`geom/tests/robustness_test.slang` covers degenerate inputs. CI runs the same
script on every push.

## Layout

| path | contents |
|---|---|
| `geom/` | the library — see [`geom/README.md`](geom/README.md) |
| `geom/tests/` | compile + robustness test shaders |
| `playground/` | demo shaders for the Slang playground |
| `playground/dist/` | generated single-file bundles (library inlined) |
| `scripts/` | validation + bundling |

## License

[Apache-2.0](LICENSE), with one exception: `geom/src/erosion.slang` is a port
of Rune Skovbo Johansen's MPL-2.0 erosion filter and remains
[MPL-2.0](https://mozilla.org/MPL/2.0/) (MPL applies per file; see that
file's header).

## References

- Inigo Quilez's distance functions: [2D](https://iquilezles.org/articles/distfunctions2d/) & [3D](https://iquilezles.org/articles/distfunctions/)
- [hg_sdf](https://mercury.sexy/hg_sdf) (Mercury)
- [Red Blob Games — hexagons](https://www.redblobgames.com/grids/hexagons/)
- [Slang autodiff documentation](https://shader-slang.org/slang/user-guide/autodiff.html)
- [Fast and Gorgeous Erosion Filter](https://blog.runevision.com/2026/03/fast-and-gorgeous-erosion-filter.html) (Rune Skovbo Johansen)
