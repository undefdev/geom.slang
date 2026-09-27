# geom.slang

A Slang module of geometry primitives, transforms, CSG operators, and
supporting math. Designed so call-site code reads like geometry, not like
inline assembly. Put the `geom/` directory on your include path,
`import geom;`, and start composing.

## Layout

`geom.slang` is the public umbrella module. The implementation is split into
included files under `geom/src/`, all `implementing geom;`, so callers still
see one stable module:

| file | contents |
|---|---|
| `src/core.slang` | constants, scalar/vector helpers, angle conversion, 2D transforms |
| `src/sdf2.slang` | 2D SDF primitives, typed 2D shapes/combinators, hex grids, SDF viz |
| `src/sdf3.slang` | 3D coords/transforms, 3D primitives/combinators, camera, raymarching/autodiff normals |
| `src/rendering.slang` | ray/box intersection, Shadertoy-style camera helpers, Rayleigh/Mie phase functions |
| `src/quat_frames.slang` | quaternions and coordinate frames/TBN |
| `src/brdf.slang` | lighting and PBR helpers |
| `src/noise.slang` | hashes, value/perlin/worley noise, FBM |
| `src/erosion.slang` | phacelle noise + terrain erosion filter (MPL-2.0 — see file header) |
| `src/color.slang` | color spaces and tonemapping |
| `src/path.slang` | elongation, path extrusion, parametric curves |
| `src/grid_field.slang` | sampled 2D grid fields over row-major `StructuredBuffer<float4>` data |

## What's inside

| section | what's in it |
|---|---|
| **Constants** | `PI`, `TAU`, `PI_2`, `PI_3`, `PI_4`, `PI_6`, `E`, `PHI`, `SQRT2`, `SQRT3`, `INV_SQRT2`, `INV_SQRT3`, `DEG_TO_RAD`, `RAD_TO_DEG`, plus `COS_30`, `SIN_30`, `COS_45`, `SIN_45`, `COS_60`, `SIN_60`, `TAN_30`, `TAN_60` (pre-bound trig at common angles, since Slang doesn't reliably fold `cos(literal)`). |
| **Scalar helpers** | `sqr`, `cube`, `inverseLerp`, `remap` |
| **Vector helpers** | `lengthSquared` (2D + 3D), `exactLength` (2D + 3D; `length` with an unfloored autodiff derivative, for surface distances), `cross2d`, `safeNormalize` (2D + 3D) |
| **Angle / coords** | `wrapAngle`, `toPolar`, `fromPolar` |
| **2D transforms** | `rotation2d` (matrix), `rotate2d`, `mirror2d`, `repeat2d` |
| **2D SDF primitives (functional)** | `sdCircle`, `sdSegment`, `sdBox`, `sdRoundBox`, `sdHexagonPointy`, `sdHexagonFlat`, `sdRegularPolygon` |
| **CSG operators (functional, dimension-agnostic)** | `opUnion`, `opIntersect`, `opSubtract`, `opSmoothUnion`, `opSmoothIntersect`, `opSmoothSubtract`, `opRound`, `opOnion` |
| **2D shape interface** | `IShape2D` — implement `distance(p)` to plug your own shape into the typed pipeline. |
| **2D typed primitives** | `Circle`, `Box2D`, `RoundBox`, `HexagonPointy`, `HexagonFlat`, `Segment2D` |
| **2D typed combinators** | `Union2`, `Intersect2`, `Subtract2`, `SmoothUnion2`, `SmoothIntersect2`, `SmoothSubtract2`, `Translated2`, `Rotated2`, `Scaled2`, `Onion2` plus lowercase helpers (`union2`, `smoothUnion2`, `translated2`, …) for type inference. Operators `\|`, `&`, `-` overloaded for union/intersect/subtract: `Circle(20) \| Box2D(float2(15))` |
| **Hex grid utilities** | `hexCircumradiusToApothem`, `hexApothemToCircumradius`, `hexPointyAxialToPixel`, `hexPointyPixelToAxial`, `hexFlatAxialToPixel`, `hexFlatPixelToAxial`, `hexAxialRound` (cube rounding), `hexAxialDistance` |
| **Debug viz** | `fillSdf` (anti-aliased fill), `strokeSdf` (anti-aliased outline), `vizSdf` (signed-distance heatmap) |
| **3D coord conversions** | `toSpherical`, `fromSpherical`, `toCylindrical`, `fromCylindrical` |
| **3D transforms** | `rotation3dX`, `rotation3dY`, `rotation3dZ`, `rotation3dAxis` (Rodrigues), `rotate3dX/Y/Z`, `rotate3dAxis`, `lookAtMatrix` (camera looks down −Z), `perspective`, `orthographic` |
| **3D SDF primitives** | `sdSphere`, `sdBox`, `sdRoundBox` (overloads of the 2D versions), `sdEllipsoid`, `sdCylinder`, `sdCapsule`, `sdTorus`, `sdOctahedron`, `sdHexPrism`, `sdPlane` |
| **3D domain transforms** | `repeat3d`, `mirror3d`, `opExtrudeY` (2D SDF → 3D), `opRevolveY` (2D SDF → axially-symmetric 3D) |
| **3D shape interface** | `IShape3D` |
| **3D typed primitives** | `Sphere`, `Box3D`, `RoundBox3D`, `Ellipsoid`, `Cylinder`, `Capsule`, `Torus`, `Octahedron`, `HexPrism`, `Plane` |
| **3D typed combinators** | `Union3`, `Intersect3`, `Subtract3`, `SmoothUnion3`, `SmoothIntersect3`, `SmoothSubtract3`, `Translated3`, `RotatedX`, `RotatedY`, `RotatedZ`, `RotatedQ` (quaternion, caches the inverse), `Scaled3`, `Onion3` plus lowercase helpers. Operators `\|`, `&`, `-` overloaded same as 2D |
| **Raymarching + autodiff** | `Ray3`, `Hit3`, `CameraBasis`, `buildCameraBasis`, `cameraRayFrom`, `cameraRay3` (one-shot), `gradient2`/`gradient3` (backward autodiff), `surfaceNormal3` (autodiff normal), `estimateNormal3` (central-diff fallback), `raymarchHit3`/`raymarchFixedHit3<S, let MAX_STEPS>` (hit-only sphere tracing), `withSurfaceNormal3` (adds an AD normal to a hit), `raymarch3`/`raymarchFixed3<S, let MAX_STEPS>` (convenience wrappers that return hit + AD normal) |
| **Quaternions** | `Quat`, `quatIdentity`, `quatFromAxisAngle`, `quatFromEuler` (extrinsic XYZ: world X, then Y, then Z), `quatFromTo`, `quatMul`, `quatConj`, `quatNormalize`, `quatDot`, `quatLengthSquared`, `slerpQ`, `rotateByQuat`, `quatToMat3`, `quatFromMat3` |
| **Coordinate frames / TBN** | `Frame3` (camera-style: right × up = −forward), `frameFromForward`, `frameFromForwardUp`, `frameToMatrix` (rotation with columns right, up, −forward), `tangentBasis` (Duff et al. 2017 branch-free TBN from a normal) |
| **BRDFs** | `lambertDiffuse`, `lambertDiffuseEnergy`, `blinnPhongSpecular`, `fresnelSchlick` (RGB f0), `ggxNDF`, `ggxGeometry` (Smith-Schlick), `cookTorranceSpecular`, `pbrMetallicRoughness` (glTF metallic-roughness, energy-conserving (1 − F) diffuse); Filament-style terms for ports: `pow5`, `ggxDistributionLinearRoughness`, `smithGGXCorrelatedVisibility`, `fresnelSchlickUnclamped`, `fresnelSchlickScalar`, `burleyDiffuse`, `lambertBRDF`, `shadeBurleyGGX` |
| **Rendering utilities** | `rayBoxIntersection`, `shadertoyCameraRay`, `shadertoyCameraRotation`, `phaseRayleigh`, `phaseMie` |
| **Erosion (MPL-2.0)** | `noised2` (gradient noise + analytic derivative), `fractalNoised2<OCTAVES>`, `phacelleNoise2`, `ErosionParams` (+ `defaults()`), `ErosionResult`, `erosionFilter2<OCTAVES>` |
| **Hashes** | `pcgHash`, `pcgHash2`, `pcgHash3` (integer); `hash11`, `hash21`, `hash31`, `hash22`, `hash32`, `hash33` (float wrappers, output ∈ [0, 1)) |
| **Noise** | `fade5` (Perlin's C2 fade); `valueNoise2`, `valueNoise3`; `perlin2`, `perlin3` (gradient noise via random unit vectors); `worley2`, `worley3` (cellular F1 distance); `fbm2<let OCTAVES: int>`, `fbm3<let OCTAVES: int>` (compile-time-bounded fractional Brownian motion — Slang specialises and unrolls) |
| **Colour spaces** | `rgbToHsv`/`hsvToRgb`, `rgbToHsl`/`hslToRgb`, `linearToOklab`/`oklabToLinear`, `srgbToLinear`/`linearToSrgb`, `luminance` (Rec. 709) |
| **Tonemapping** | `reinhardTonemap`, `acesTonemap` (Narkowicz fit), `filmicTonemap` (Hejl-Burgess-Dawson; bakes in its own gamma) |
| **Minkowski-with-AABB elongation** | `opElongate2`/`opElongate3` (free coord transforms — `p - clamp(p, -h, h)`), typed `Elongated2<S>`/`Elongated3<S>` + `elongated2`/`elongated3` helpers. Gives capsules, stadia, swept slabs, etc. as Minkowski sums of an inner SDF with an AABB |
| **Path extrusion** | `PathQuery` struct, `IPath3D` interface, `LineSegment3D` (closed-form, ~5 ops), `Polyline3D<let N: int>` (compile-time-bounded, O(N) per pixel, segments share an `upHint`; the nearest segment wins, so the field is discontinuous near convex joints; min per-segment extrusions for an exact union), `Extruded<P, S>` typed combinator + `extruded` helper |
| **Parametric curves** | `ICurve3D` interface (define a curve as `[Differentiable] float3 eval(float t)`); `ParametricCurve3D<C, SAMPLES = 16, NEWTON_ITERS = 8>` solves closest-point per pixel via bracket samples + finite-difference Newton iterations, with step sizes relative to the parameter range; the solved parameter carries its implicit-function derivative, so autodiff normals are correct for any cross-section, up to finite-difference error. `parametricCurve3D` helper for inference, `parametricCurve3DN<C, SAMPLES, NEWTON_ITERS>` to set the counts. Implements `IPath3D` so the same `Extruded<P, S>` combinator wraps any user-defined parametric curve |
| **Sampled grid fields** | `Grid2D`, `gridClamp`, `gridIndex`, `gridFetchClamped`, `gridChannel<CHANNEL>`, `gridSampleLinear`, `catmullRom`, compile-time channel `gridSampleCubicChannel<CHANNEL>`, `gridSampleHeight<CUBIC_HEIGHT>`, and compile-time linear/cubic forward-difference height normals via `gridHeightNormalForward<CUBIC_HEIGHT>` over row-major `StructuredBuffer<float4>` data |

## Two API styles

```slang
// Functional — each call site is its own SDF expression.
let d = opSmoothUnion(
    sdCircle(p - float2(50, 0), 20),
    sdHexagonPointy(p, 30),
    8
);

// Typed-generic — composition is a value, distance is a method.
let scene = smoothUnion2(
    translated2(Circle(20), float2(50, 0)),
    HexagonPointy(30),
    8
);
let d = scene.distance(p);
```

Slang specialises generics at compile time, so `SmoothUnion2<Translated2<Circle>, HexagonPointy>` monomorphises into a single inlined function. Pick whichever style fits — they emit the same machine code.

The lowercase helpers (`smoothUnion2`, `translated2`, …) exist because Slang can infer generic *function* args from call args but not generic *struct* args from constructor calls. The helper is one line and gives you `let s = smoothUnion2(a, b, k)` instead of `let s = SmoothUnion2<TypeA, TypeB>(a, b, k)`.

The `2` and `3` suffixes mark the shape dimension.

### Normals and raymarching: methods or free functions

`IShape2D`/`IShape3D` carry **default methods** built off `distance`, so any
shape — built-in or your own — gets them for free:

```slang
let n   = scene.surfaceNormal(p);     // autodiff normal
let g   = scene.gradient(p);          // backward-mode SDF gradient
let hit = scene.raymarch(ray);        // hit + autodiff normal (defaults: 128 steps, far 100, eps 1e-3)
let h0  = scene.raymarchHit(ray);     // hit only, no normal — for shadow/occlusion rays
```

The free functions (`surfaceNormal3(scene, p)`, `raymarch3(scene, ray)`, …)
still exist and now forward to these methods, so both call styles share one
implementation. Raymarch/normal parameters have **defaults**, so the common
case is a one-argument call.

Mark a method `override` to supply a cheaper analytic version — e.g. a sphere's
exact normal — and it's honoured through both the method and the free function:

```slang
struct UnitSphere : IShape3D {
    [Differentiable] [NoDiffThis] float distance(float3 p) { return length(p) - 1.0; }
    override float3 surfaceNormal(float3 p) { return normalize(p); }
}
```

(`raymarchFixed3<S, MAX_STEPS>` keeps `MAX_STEPS` as a compile-time generic;
omitting it to take the `128` default needs Slang 2026.9.1+.)

## Conventions

- **SDF radius arguments are apothems.** Centre to perpendicular distance to the nearest flat edge. Hex grid `size` arguments are **circumradii** (centre to vertex) — that's the redblobgames convention.
- **Functional combinators take SDF distance values, not shapes.** `opSmoothUnion(d1, d2, k)` returns a distance you can feed into another operator.
- **Functions taking a 2D point take it first.** `sdCircle(p, radius)`, `rotate2d(p, angle)`, etc.
- **Named constants over magic numbers.** Rather than `0.86602540`, write `COS_30` or `apothem * COS_30`.
- **`[Differentiable]` wherever the math is.** Every `sd*`, `op*`, typed shape, and pure transform supports forward and backward autodiff, kinks included: a `min` in a union or an `abs` in a fold is non-smooth only on a measure-zero set, and autodiff pushes a subgradient through it. Lattice and period indices (`repeat2d`, `repeat3d`, `wrapAngle`, noise) use `no_diff(floor(...))`, which is exact. What stays out has no meaningful derivative: `hexAxialRound`, and the degenerate-input fallbacks of `safeNormalize`, `quatFromTo`, `slerpQ` and `lookAtMatrix`. Typed shapes are `[NoDiffThis]`: they differentiate with respect to the query point, not their parameters. Use `exactLength` for vectors whose magnitude is the returned distance; the builtin `length` has a floored derivative that under-scales `gradient()` near the surface.

## Examples

`playground/hex_height.slang` — animated heightmap on a pointy-top hex grid — the three-line hex snippet below, plus colour.

`playground/csg_2d.slang` — three typed-2D-CSG blobs side by side: smooth-union, subtract, hollow-shell, all built from the typed combinators.

`playground/raymarch_3d.slang` — orbital camera ray-marching a smooth-blended 3D scene (sphere + box + animated torus), Lambertian + ambient + rim shading, sky gradient, fog.

`playground/lit_3d.slang` — PBR + tumbling quaternion rotation (`rotatedQ`).

`playground/landscape.slang` — animated heightfield from `fbm2<6>`, lit by gradient-derived normals, coloured by altitude through an Oklab gradient, ACES-tonemapped + sRGB-converted. 2D top-down view.

`playground/terrain_3d.slang` — same world from a 3D ray-marched perspective. Wraps the FBM heightfield as an `IShape3D` whose `distance` is differentiable end to end, so `surfaceNormal` works by backward autodiff; camera orbits above the snow line, atmospheric perspective fades distant terrain into the sky.

`playground/extruded_3d.slang` — three side-by-side extrusion demos: hex extruded along a 4-vertex animated polyline, capsule built as `elongated3(Sphere, ...)` (sphere ⊕ AABB), and a rounded square extruded along a tilted segment.

`playground/helix.slang` — hex cross-section extruded along a helix (no closed-form closest-point). User defines `Helix : ICurve3D { eval(t) -> float3(cos t, pitch*t, sin t) }` and the library handles the rest via per-pixel Newton solve.

`playground/advanced_erosion_terrain.slang` — faithful port of Rune Skovbo Johansen's "Advanced Terrain Erosion Filter" Shadertoy: `fractalNoised2` seeds a heightfield, `erosionFilter2` carves it, and the filter's analytically tracked slopes (no autodiff pass needed) drive the normals, materials, and atmosphere.

The hex demo uses these three lines:

```slang
import geom;

let axial  = hexAxialRound(hexPointyPixelToAxial(p, CELL_R));
let center = hexPointyAxialToPixel(axial, CELL_R);
let d      = sdHexagonPointy(p - center, CELL_APOTHEM);
```

Three lines. No magic numbers. The implementation of `sdHexagonPointy` lives once in `geom/src/sdf2.slang` with the iq-fold algorithm explained inline.

## References

- Inigo Quilez's distance-function zoo:   https://iquilezles.org/articles/distfunctions2d/  &  https://iquilezles.org/articles/distfunctions/ (3D)
- hg_sdf (Mercury):                       https://mercury.sexy/hg_sdf
- Red Blob Games — hexagons:              https://www.redblobgames.com/grids/hexagons/
- Slang autodiff documentation:           https://shader-slang.org/slang/user-guide/autodiff.html

## Testing

`geom/tests/compile_test.slang` calls every public symbol in a single fragment
entry point; `geom/tests/robustness_test.slang` exercises degenerate inputs
(zero-length segments, parallel up hints, out-of-gamut colours).
`scripts/validate.sh` compiles both to WGSL, GLSL, SPIR-V, HLSL and Metal and
runs naga over the WGSL — run it after any library change.
