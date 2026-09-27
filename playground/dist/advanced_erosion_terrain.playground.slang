// === auto-bundled: geom module inlined into playground/advanced_erosion_terrain.slang ===
// Edit the originals (geom/geom.slang, geom/src/*.slang, or playground/advanced_erosion_terrain.slang) then
// re-run scripts/playground-bundle.sh.

// geom.slang - geometry library for Slang.
//
// This is the public umbrella module. Implementation files live under
// `geom/src/` and are included into this module so callers can keep using:
//
//     import geom;
//
// References:
//   iq distance functions:  https://iquilezles.org/articles/distfunctions2d/
//   hg_sdf (Mercury):       https://mercury.sexy/hg_sdf
//   redblobgames hexagons:  https://www.redblobgames.com/grids/hexagons/
//
// Conventions:
//   - SDF radius arguments are apothems (centre -> flat edge) unless named.
//   - Hex axial helpers: `size` is the circumradius (centre -> vertex).
//   - Functions taking a 2D point take it as the first parameter.



// ─── 1. Constants ───────────────────────────────────────────────────────────

public static const float PI         = 3.14159265358979;
public static const float TAU        = 6.28318530717958;
public static const float PI_2       = 1.57079632679489;
public static const float PI_3       = 1.04719755119659;
public static const float PI_4       = 0.78539816339744;
public static const float PI_6       = 0.52359877559829;
public static const float E          = 2.71828182845904;
public static const float PHI        = 1.61803398874989;
public static const float SQRT2      = 1.41421356237309;
public static const float SQRT3      = 1.73205080756887;
public static const float INV_SQRT2  = 1.0 / SQRT2;
public static const float INV_SQRT3  = 1.0 / SQRT3;
public static const float DEG_TO_RAD = PI / 180.0;
public static const float RAD_TO_DEG = 180.0 / PI;

// Pre-bound trig at common angles. Slang's optimiser doesn't reliably fold
// `cos(literal)`, so we keep named constants — but each value is sourced once,
// not duplicated under each (cos, sin) name.
public static const float SIN_30     = 0.5;
public static const float COS_60     = SIN_30;
public static const float COS_30     = SQRT3 * 0.5;
public static const float SIN_60     = COS_30;
public static const float COS_45     = INV_SQRT2;
public static const float SIN_45     = INV_SQRT2;
public static const float TAN_30     = INV_SQRT3;
public static const float TAN_60     = SQRT3;

// ─── 2. Scalar helpers ─────────────────────────────────────────────────────

[Differentiable] public float sqr(float x)             { return x * x; }
[Differentiable] public float cube(float x)            { return x * x * x; }

[Differentiable] public float inverseLerp(float a, float b, float x) {
    return (x - a) / (b - a);
}

[Differentiable] public float remap(float x, float fromLo, float fromHi, float toLo, float toHi) {
    return toLo + (toHi - toLo) * (x - fromLo) / (fromHi - fromLo);
}

// ─── 3. Vector helpers ─────────────────────────────────────────────────────

[Differentiable] public float lengthSquared(float2 v)  { return dot(v, v); }
[Differentiable] public float lengthSquared(float3 v)  { return dot(v, v); }

// `length` with an exact AD derivative v/|v| (0 at v = 0). The builtin's sqrt
// derivative is floored, under-scaling `gradient()` when |v| < ~3e-4.
DifferentialPair<float> exactLength2Fwd(DifferentialPair<float2> dp) {
    let l = length(dp.p);
    return diffPair(l, l > 0.0 ? dot(dp.p, dp.d) / l : 0.0);
}
DifferentialPair<float> exactLength3Fwd(DifferentialPair<float3> dp) {
    let l = length(dp.p);
    return diffPair(l, l > 0.0 ? dot(dp.p, dp.d) / l : 0.0);
}
void exactLength2Bwd(inout DifferentialPair<float2> dp, float dOut) {
    let l = length(dp.p);
    dp = diffPair(dp.p, l > 0.0 ? dp.p * (dOut / l) : float2(0.0));
}
void exactLength3Bwd(inout DifferentialPair<float3> dp, float dOut) {
    let l = length(dp.p);
    dp = diffPair(dp.p, l > 0.0 ? dp.p * (dOut / l) : float3(0.0));
}
[ForwardDerivative(exactLength2Fwd)]
[BackwardDerivative(exactLength2Bwd)]
public float exactLength(float2 v) { return length(v); }
[ForwardDerivative(exactLength3Fwd)]
[BackwardDerivative(exactLength3Bwd)]
public float exactLength(float3 v) { return length(v); }

// Returns the scalar z-component of the 3D cross product.
[Differentiable] public float cross2d(float2 a, float2 b) {
    return a.x * b.y - a.y * b.x;
}

// Normalises but returns `fallback` if the input is too small for `rsqrt` to
// be numerically stable. Not [Differentiable]: the fallback has no meaningful
// derivative.
public float2 safeNormalize(float2 v, float2 fallback) {
    let lenSq = dot(v, v);
    return lenSq > 1e-20 ? v * rsqrt(lenSq) : fallback;
}
public float3 safeNormalize(float3 v, float3 fallback) {
    let lenSq = dot(v, v);
    return lenSq > 1e-20 ? v * rsqrt(lenSq) : fallback;
}

// ─── 4. Angle / coord conversions ──────────────────────────────────────────

// Wraps an angle to [-π, π) — round-half-up maps +π to -π. The period index
// is piecewise constant, so `no_diff(floor)` is exact for AD.
[Differentiable]
public float wrapAngle(float theta) {
    return theta - TAU * no_diff(floor(theta / TAU + 0.5));
}

[Differentiable]
public float2 toPolar(float2 p) {
    return float2(length(p), atan2(p.y, p.x));
}

[Differentiable]
public float2 fromPolar(float radius, float theta) {
    return radius * float2(cos(theta), sin(theta));
}

// ─── 5. 2D transforms ──────────────────────────────────────────────────────

[Differentiable]
public float2x2 rotation2d(float angle) {
    let c = cos(angle);
    let s = sin(angle);
    return float2x2(c, -s, s, c);
}

// Positive `angle` rotates the point counter-clockwise.
[Differentiable]
public float2 rotate2d(float2 p, float angle) {
    return mul(rotation2d(angle), p);
}

// Fold the negative-`axisNormal` half-plane onto the positive side: mirror
// symmetry across the line through the origin with normal `axisNormal`
// (hg_sdf `pReflect` with offset 0). Points already on the +side are unchanged, so model a
// shape there and it appears reflected on the other side. `axisNormal` must be
// unit length. Differentiable — the `min` carries a subgradient at the fold.
[Differentiable]
public float2 mirror2d(float2 p, float2 axisNormal) {
    return p - 2.0 * min(dot(p, axisNormal), 0.0) * axisNormal;
}

// Result is centred on each cell (range [-period/2, period/2)). Pair with an
// SDF to tile it across the plane. The cell index is piecewise constant, so
// `no_diff(floor)` is exact for AD.
[Differentiable]
public float2 repeat2d(float2 p, float2 period) {
    return p - period * no_diff(floor(p / period + 0.5));
}


// ─── 6. 2D SDF primitives ──────────────────────────────────────────────────

[Differentiable]
public float sdCircle(float2 p, float radius) {
    return length(p) - radius;
}

[Differentiable]
public float sdSegment(float2 p, float2 a, float2 b) {
    let pa = p - a;
    let ba = b - a;
    let h = saturate(dot(pa, ba) / max(dot(ba, ba), 1e-20));
    return exactLength(pa - ba * h);
}

// Axis-aligned box centred at origin, full size = 2 * halfSize.
[Differentiable]
public float sdBox(float2 p, float2 halfSize) {
    let q = abs(p) - halfSize;
    return exactLength(max(q, float2(0.0))) + min(max(q.x, q.y), 0.0);
}

[Differentiable]
public float sdRoundBox(float2 p, float2 halfSize, float cornerRadius) {
    return sdBox(p, halfSize - float2(cornerRadius)) - cornerRadius;
}

// Pointy-top regular hexagon. apothem = perpendicular distance centre → flat edge.
//
// Algorithm (iq): exploit 6-fold symmetry to reduce to one edge.
//   1. abs(p)         folds 4 quadrants into upper-right.
//   2. reflect across the 30° line if above it: folds the wedge so only the
//      vertical right edge remains to consider.
//   3. distance to the right edge segment, signed by which side of x = apothem
//      we landed on.
[Differentiable]
public float sdHexagonPointy(float2 pIn, float apothem) {
    // k.xy = unit vector at -60° (normal of the reflection axis at 30°).
    // k.z  = tan(30°) — half-length of the right edge in apothem units.
    let k = float3(COS_60, -SIN_60, TAN_30);
    var p = abs(pIn);
    p = p - 2.0 * min(dot(k.xy, p), 0.0) * k.xy;
    p = p - float2(apothem, clamp(p.y, -k.z * apothem, k.z * apothem));
    return exactLength(p) * sign(p.x);
}

// Flat-top regular hexagon. apothem = perpendicular distance centre → flat edge.
// The original iq form. Same as Pointy but rotated 30°: reflection axis at
// 150° instead of 30°, project onto the horizontal top edge.
[Differentiable]
public float sdHexagonFlat(float2 pIn, float apothem) {
    // k.xy = reflection-axis normal, k.z = tan(30°) — same roles as in Pointy.
    let k = float3(-COS_30, SIN_30, TAN_30);
    var p = abs(pIn);
    p = p - 2.0 * min(dot(k.xy, p), 0.0) * k.xy;
    p = p - float2(clamp(p.x, -k.z * apothem, k.z * apothem), apothem);
    return exactLength(p) * sign(p.y);
}

// Regular n-gon centred at origin with one vertex along +y (n = 6 matches
// `sdHexagonPointy` orientation). iq's general form.
// Use `sdHexagonPointy`/`sdHexagonFlat` for hexes — they're closed-form and skip
// the atan2 + sin/cos this function does.
[Differentiable]
public float sdRegularPolygon(float2 p, float circumradius, int sides) {
    let n = float(sides);
    let an = PI / n;                   // half-apex angle
    let acs = float2(cos(an), sin(an));
    // Fold to one slice with a *floored* mod (GLSL `mod`). Slang's `%` is
    // truncated (sign follows the dividend): atan2 < 0 in the x < 0 half-plane
    // would land those points in the wrong slice — wrong distance, wrong sign.
    // The slice index is piecewise constant, so `no_diff(floor)` is exact for
    // AD (subgradient at slice boundaries, like the lattice noise in §22).
    let theta = atan2(p.x, p.y);
    let bn = theta - 2.0 * an * no_diff(floor(theta / (2.0 * an))) - an;
    var q = length(p) * float2(cos(bn), abs(sin(bn)));
    q = q - circumradius * acs;
    q.y = q.y + clamp(-q.y, 0.0, circumradius * acs.y);
    return exactLength(q) * sign(q.x);
}

// ─── 7. 2D CSG operators ───────────────────────────────────────────────────
// Each operator takes pre-computed distance values, not shapes — composes
// freely with the functional `sd*` primitives. The typed equivalent is in §9.

[Differentiable] public float opUnion(float a, float b)     { return min(a, b); }
[Differentiable] public float opIntersect(float a, float b) { return max(a, b); }
[Differentiable] public float opSubtract(float a, float b)  { return max(a, -b); }

// `k` controls the blend radius and must be > 0 (k = 0 divides by zero — use
// the hard ops for that). Polynomial form, C1-continuous. Same for the other
// two smooth ops below.
[Differentiable]
public float opSmoothUnion(float a, float b, float k) {
    let h = saturate(0.5 + 0.5 * (b - a) / k);
    return lerp(b, a, h) - k * h * (1.0 - h);
}

[Differentiable]
public float opSmoothIntersect(float a, float b, float k) {
    let h = saturate(0.5 - 0.5 * (b - a) / k);
    return lerp(b, a, h) + k * h * (1.0 - h);
}

[Differentiable]
public float opSmoothSubtract(float a, float b, float k) {
    let h = saturate(0.5 - 0.5 * (b + a) / k);
    return lerp(a, -b, h) + k * h * (1.0 - h);
}

// Dilate the shape by `r`. Equivalent to rounding sharp corners.
[Differentiable] public float opRound(float d, float r) { return d - r; }

// Hollow shell: |d| - thickness.
[Differentiable] public float opOnion(float d, float thickness) { return abs(d) - thickness; }

// ─── 8. Shape interface + typed primitives ─────────────────────────────────
// `IShape2D` is the contract every typed shape implements. Each typed
// primitive forwards `.distance(p)` to the matching `sd*` function from §6.
// User-defined shapes just need `struct Foo : IShape2D { distance(p) }`.

public interface IShape2D {
    [Differentiable] [NoDiffThis]
    float distance(float2 p);

    // Gradient of the SDF via backward-mode autodiff — one reverse pass through
    // the differentiated `distance` (vs 4 evals for central differences).
    // Handy for SDF-driven shading and domain warping. Default method; the free
    // `gradient2(shape, p)` forwards here, so a shape can override it.
    float2 gradient(float2 p) {
        var dp = diffPair(p);
        __bwd_diff(evalDistance2)(this, dp, 1.0);
        return dp.d;
    }
}

// Free relay for the reverse pass in `IShape2D.gradient`. Applying
// `__bwd_diff` directly to the member (`this.distance`) trips an upstream
// compiler bug on Slang 2026.9.2+ ("unimplemented: assignment",
// shader-slang/slang#11356); differentiating a free generic function that
// calls the member sidesteps the broken path on every version we support.
[Differentiable]
float evalDistance2<S : IShape2D>(S shape, float2 p) { return shape.distance(p); }

public struct Circle : IShape2D {
    public float radius;
    public __init(float r) { radius = r; }
    [Differentiable] [NoDiffThis]
    public float distance(float2 p) { return sdCircle(p, radius); }
}

public struct Box2D : IShape2D {
    public float2 halfSize;
    public __init(float2 h) { halfSize = h; }
    [Differentiable] [NoDiffThis]
    public float distance(float2 p) { return sdBox(p, halfSize); }
}

public struct RoundBox : IShape2D {
    public float2 halfSize;
    public float cornerRadius;
    public __init(float2 h, float r) { halfSize = h; cornerRadius = r; }
    [Differentiable] [NoDiffThis]
    public float distance(float2 p) { return sdRoundBox(p, halfSize, cornerRadius); }
}

public struct HexagonPointy : IShape2D {
    public float apothem;
    public __init(float a) { apothem = a; }
    [Differentiable] [NoDiffThis]
    public float distance(float2 p) { return sdHexagonPointy(p, apothem); }
}

public struct HexagonFlat : IShape2D {
    public float apothem;
    public __init(float a) { apothem = a; }
    [Differentiable] [NoDiffThis]
    public float distance(float2 p) { return sdHexagonFlat(p, apothem); }
}

public struct Segment2D : IShape2D {
    public float2 a;
    public float2 b;
    public __init(float2 a_, float2 b_) { a = a_; b = b_; }
    [Differentiable] [NoDiffThis]
    public float distance(float2 p) { return sdSegment(p, a, b); }
}

// ─── 9. Typed combinators ──────────────────────────────────────────────────
// Generic structs parameterised on their operands. Slang specialises at
// compile time — a deeply-nested `SmoothUnion2<Translated2<Circle>, …>`
// monomorphises into a single inlined function, no virtual dispatch.
//
// Each combinator ships with a lowercase free-function helper. Slang infers
// generic args on function calls but not on struct constructors, so the
// helper is what gives you `let s = smoothUnion2(a, b, k)` instead of
// `SmoothUnion2<TypeA, TypeB>(a, b, k)`.

// CSG: hard ops
public struct Union2<A: IShape2D, B: IShape2D> : IShape2D {
    public A a; public B b;
    public __init(A a_, B b_) { a = a_; b = b_; }
    [Differentiable] [NoDiffThis]
    public float distance(float2 p) { return opUnion(a.distance(p), b.distance(p)); }
}
public Union2<A, B> union2<A: IShape2D, B: IShape2D>(A a, B b) {
    return Union2<A, B>(a, b);
}

public struct Intersect2<A: IShape2D, B: IShape2D> : IShape2D {
    public A a; public B b;
    public __init(A a_, B b_) { a = a_; b = b_; }
    [Differentiable] [NoDiffThis]
    public float distance(float2 p) { return opIntersect(a.distance(p), b.distance(p)); }
}
public Intersect2<A, B> intersect2<A: IShape2D, B: IShape2D>(A a, B b) {
    return Intersect2<A, B>(a, b);
}

public struct Subtract2<A: IShape2D, B: IShape2D> : IShape2D {
    public A a; public B b;
    public __init(A a_, B b_) { a = a_; b = b_; }
    [Differentiable] [NoDiffThis]
    public float distance(float2 p) { return opSubtract(a.distance(p), b.distance(p)); }
}
public Subtract2<A, B> subtract2<A: IShape2D, B: IShape2D>(A a, B b) {
    return Subtract2<A, B>(a, b);
}

// CSG: smooth ops
public struct SmoothUnion2<A: IShape2D, B: IShape2D> : IShape2D {
    public A a; public B b; public float k;
    public __init(A a_, B b_, float k_) { a = a_; b = b_; k = k_; }
    [Differentiable] [NoDiffThis]
    public float distance(float2 p) { return opSmoothUnion(a.distance(p), b.distance(p), k); }
}
public SmoothUnion2<A, B> smoothUnion2<A: IShape2D, B: IShape2D>(A a, B b, float k) {
    return SmoothUnion2<A, B>(a, b, k);
}

public struct SmoothIntersect2<A: IShape2D, B: IShape2D> : IShape2D {
    public A a; public B b; public float k;
    public __init(A a_, B b_, float k_) { a = a_; b = b_; k = k_; }
    [Differentiable] [NoDiffThis]
    public float distance(float2 p) { return opSmoothIntersect(a.distance(p), b.distance(p), k); }
}
public SmoothIntersect2<A, B> smoothIntersect2<A: IShape2D, B: IShape2D>(A a, B b, float k) {
    return SmoothIntersect2<A, B>(a, b, k);
}

public struct SmoothSubtract2<A: IShape2D, B: IShape2D> : IShape2D {
    public A a; public B b; public float k;
    public __init(A a_, B b_, float k_) { a = a_; b = b_; k = k_; }
    [Differentiable] [NoDiffThis]
    public float distance(float2 p) { return opSmoothSubtract(a.distance(p), b.distance(p), k); }
}
public SmoothSubtract2<A, B> smoothSubtract2<A: IShape2D, B: IShape2D>(A a, B b, float k) {
    return SmoothSubtract2<A, B>(a, b, k);
}

// Domain transforms — wrap a shape and rewrite the input point.
public struct Translated2<S: IShape2D> : IShape2D {
    public S inner; public float2 offset;
    public __init(S s, float2 o) { inner = s; offset = o; }
    [Differentiable] [NoDiffThis]
    public float distance(float2 p) { return inner.distance(p - offset); }
}
public Translated2<S> translated2<S: IShape2D>(S s, float2 offset) {
    return Translated2<S>(s, offset);
}

public struct Rotated2<S: IShape2D> : IShape2D {
    public S inner; public float angle;
    public __init(S s, float a) { inner = s; angle = a; }
    [Differentiable] [NoDiffThis]
    public float distance(float2 p) {
        // To rotate the shape by +angle, rotate the *query point* by -angle.
        return inner.distance(rotate2d(p, -angle));
    }
}
public Rotated2<S> rotated2<S: IShape2D>(S s, float angle) {
    return Rotated2<S>(s, angle);
}

// Uniform scaling. `k` must be > 0; `k > 1` enlarges, `k < 1` shrinks. The
// returned distance is scaled by `k` so it remains a true Lipschitz-1 SDF
// (important for raymarching).
public struct Scaled2<S: IShape2D> : IShape2D {
    public S inner; public float k;
    public __init(S s, float k_) { inner = s; k = k_; }
    [Differentiable] [NoDiffThis]
    public float distance(float2 p) { return inner.distance(p / k) * k; }
}
public Scaled2<S> scaled2<S: IShape2D>(S s, float k) {
    return Scaled2<S>(s, k);
}

// Hollow shell: |d| - thickness.
public struct Onion2<S: IShape2D> : IShape2D {
    public S inner; public float thickness;
    public __init(S s, float t) { inner = s; thickness = t; }
    [Differentiable] [NoDiffThis]
    public float distance(float2 p) { return opOnion(inner.distance(p), thickness); }
}
public Onion2<S> onion2<S: IShape2D>(S s, float thickness) {
    return Onion2<S>(s, thickness);
}

// Operator overloads — let CSG read like the math:
//     let scene = Circle(20) | Box2D(float2(15));   // union
//     let scene = Circle(20) & Box2D(float2(15));   // intersect
//     let scene = Circle(20) - Box2D(float2(15));   // subtract
public Union2<A, B> operator|<A: IShape2D, B: IShape2D>(A a, B b) {
    return Union2<A, B>(a, b);
}
public Intersect2<A, B> operator&<A: IShape2D, B: IShape2D>(A a, B b) {
    return Intersect2<A, B>(a, b);
}
public Subtract2<A, B> operator-<A: IShape2D, B: IShape2D>(A a, B b) {
    return Subtract2<A, B>(a, b);
}

// ─── 10. Hex grid utilities (axial coords) ────────────────────────────────
// `size` here is the **circumradius** (centre → vertex). The matching SDF
// apothem is `size * COS_30`; convert with `hexCircumradiusToApothem(size)`.

[Differentiable] public float hexCircumradiusToApothem(float circumradius) { return circumradius * COS_30; }
[Differentiable] public float hexApothemToCircumradius(float apothem)      { return apothem / COS_30; }

// Pointy-top axial coordinates (redblobgames): rows extend horizontally,
// columns offset by half a hex width per row.
[Differentiable]
public float2 hexPointyAxialToPixel(float2 axial, float size) {
    return float2(
        size * (SQRT3 * axial.x + 0.5 * SQRT3 * axial.y),
        size * (1.5 * axial.y)
    );
}
[Differentiable]
public float2 hexPointyPixelToAxial(float2 p, float size) {
    return float2(
        (INV_SQRT3 * p.x - p.y / 3.0) / size,
        (2.0 / 3.0 * p.y) / size
    );
}

// Flat-top axial coordinates: columns extend vertically, rows offset by
// half a hex height per column.
[Differentiable]
public float2 hexFlatAxialToPixel(float2 axial, float size) {
    return float2(
        size * (1.5 * axial.x),
        size * (0.5 * SQRT3 * axial.x + SQRT3 * axial.y)
    );
}
[Differentiable]
public float2 hexFlatPixelToAxial(float2 p, float size) {
    return float2(
        (2.0 / 3.0 * p.x) / size,
        (-1.0 / 3.0 * p.x + INV_SQRT3 * p.y) / size
    );
}

// Snap fractional axial coords to the nearest hex centre (cube rounding).
// Naive `round(q), round(r)` partitions axial space into rhombi; the Voronoi
// cell of a hex centre is a hexagon. Uses round/abs/branches, so not
// [Differentiable].
public float2 hexAxialRound(float2 axial) {
    let sIn = -axial.x - axial.y;
    var q = round(axial.x);
    var r = round(axial.y);
    let s = round(sIn);
    let dq = abs(q - axial.x);
    let dr = abs(r - axial.y);
    let ds = abs(s - sIn);
    if (dq > dr && dq > ds) q = -r - s;
    else if (dr > ds)       r = -q - s;
    return float2(q, r);
}

// Number of edge-steps between two hex cells.
[Differentiable]
public float hexAxialDistance(float2 axialA, float2 axialB) {
    let d = axialA - axialB;
    return (abs(d.x) + abs(d.x + d.y) + abs(d.y)) * 0.5;
}

// ─── 11. Debug / shading helpers ───────────────────────────────────────────

// Same value as `smoothstep`, which has no registered derivative in Slang.
[Differentiable]
float smoothstepDiff(float e0, float e1, float x) {
    let t = saturate((x - e0) / (e1 - e0));
    return t * t * (3.0 - 2.0 * t);
}

// Returned colour is premultiplied by alpha — composite over a background
// with `bg * (1.0 - fill.a) + fill.rgb`. (Don't un-premultiply with
// `fill.rgb / fill.a`: alpha is 0 over most of the screen → NaN.)
[Differentiable]
public float4 fillSdf(float d, float3 color, float aaWidth) {
    let alpha = 1.0 - smoothstepDiff(-aaWidth * 0.5, aaWidth * 0.5, d);
    return float4(color * alpha, alpha);
}

[Differentiable]
public float4 strokeSdf(float d, float3 color, float halfThickness, float aaWidth) {
    let band = abs(d) - halfThickness;
    let alpha = 1.0 - smoothstepDiff(-aaWidth * 0.5, aaWidth * 0.5, band);
    return float4(color * alpha, alpha);
}

// Diverging ramp: inside → blue, contour → white, outside → red.
[Differentiable]
public float3 vizSdf(float d, float scale) {
    let t = saturate(0.5 + 0.5 * d / scale);
    let inside  = float3(0.10, 0.30, 0.85);
    let outside = float3(0.85, 0.20, 0.15);
    let mid     = float3(0.95, 0.95, 0.95);
    return t < 0.5
        ? lerp(inside,  mid,     t * 2.0)
        : lerp(mid,     outside, (t - 0.5) * 2.0);
}

// ─── 12. 3D coord conversions ──────────────────────────────────────────────
// Spherical: (radius, theta = polar from +y, phi = azimuth from +x).
// Cylindrical: (radius from y-axis, theta = azimuth, z = height along y).

[Differentiable]
public float3 toSpherical(float3 p) {
    let r = length(p);
    return float3(r, acos(clamp(p.y / max(r, 1e-20), -1.0, 1.0)), atan2(p.z, p.x));
}

[Differentiable]
public float3 fromSpherical(float radius, float theta, float phi) {
    let s = sin(theta);
    return radius * float3(s * cos(phi), cos(theta), s * sin(phi));
}

[Differentiable]
public float3 toCylindrical(float3 p) {
    return float3(length(p.xz), atan2(p.z, p.x), p.y);
}

[Differentiable]
public float3 fromCylindrical(float radius, float theta, float y) {
    return float3(radius * cos(theta), y, radius * sin(theta));
}

// ─── 13. 3D transforms ─────────────────────────────────────────────────────

[Differentiable]
public float3x3 rotation3dX(float angle) {
    let c = cos(angle); let s = sin(angle);
    return float3x3(1, 0, 0,
                    0, c, -s,
                    0, s, c);
}
[Differentiable]
public float3x3 rotation3dY(float angle) {
    let c = cos(angle); let s = sin(angle);
    return float3x3( c, 0, s,
                     0, 1, 0,
                    -s, 0, c);
}
[Differentiable]
public float3x3 rotation3dZ(float angle) {
    let c = cos(angle); let s = sin(angle);
    return float3x3(c, -s, 0,
                    s,  c, 0,
                    0,  0, 1);
}

// Rodrigues: rotate around an arbitrary axis. `axis` must be unit length.
[Differentiable]
public float3x3 rotation3dAxis(float3 axis, float angle) {
    let c = cos(angle); let s = sin(angle); let t = 1.0 - c;
    let x = axis.x; let y = axis.y; let z = axis.z;
    return float3x3(
        t*x*x + c,    t*x*y - s*z, t*x*z + s*y,
        t*x*y + s*z,  t*y*y + c,   t*y*z - s*x,
        t*x*z - s*y,  t*y*z + s*x, t*z*z + c
    );
}

// Rotate a point around a fixed axis. Positive `angle` rotates the point
// counter-clockwise seen from the positive end of the axis — same convention
// as `rotate2d` in §5. (The typed `RotatedX/Y/Z` combinators pass `-angle`
// to rotate the *shape* by `+angle`.)
[Differentiable] public float3 rotate3dX(float3 p, float angle) { return mul(rotation3dX(angle), p); }
[Differentiable] public float3 rotate3dY(float3 p, float angle) { return mul(rotation3dY(angle), p); }
[Differentiable] public float3 rotate3dZ(float3 p, float angle) { return mul(rotation3dZ(angle), p); }
[Differentiable]
public float3 rotate3dAxis(float3 p, float3 axis, float angle) {
    return mul(rotation3dAxis(axis, angle), p);
}

// View matrix: world → camera space, looking from `eye` toward `target` with
// `worldUp` as the up hint. Camera space looks down −Z. Not [Differentiable]:
// the frame's degenerate-input fallback has no meaningful derivative.
public float4x4 lookAtMatrix(float3 eye, float3 target, float3 worldUp) {
    let f = frameFromForwardUp(safeNormalize(target - eye, float3(0, 0, -1)), worldUp);
    return float4x4(
        f.right.x,    f.right.y,    f.right.z,   -dot(f.right, eye),
        f.up.x,       f.up.y,       f.up.z,      -dot(f.up, eye),
       -f.forward.x, -f.forward.y, -f.forward.z,  dot(f.forward, eye),
        0,            0,            0,            1
    );
}

// Right-handed perspective with clip-space depth in [0, 1] (near→0, far→1) —
// the WebGPU/Metal/D3D convention. Pair with a depth buffer cleared to 1.0 and
// a LESS comparison. This is *not* OpenGL's [-1, 1] z; don't reuse it for GL.
[Differentiable]
public float4x4 perspective(float fovYRadians, float aspect, float near, float far) {
    let f = 1.0 / tan(fovYRadians * 0.5);
    let nf = 1.0 / (near - far);          // negative (near < far)
    return float4x4(
        f / aspect, 0, 0,         0,
        0,          f, 0,         0,
        0,          0, far * nf,  near * far * nf,
        0,          0, -1,        0
    );
}

// Right-handed orthographic with clip-space depth in [0, 1] (near→0, far→1) —
// WebGPU/Metal/D3D convention, not OpenGL's [-1, 1]. (x, y stay in [-1, 1],
// which all of those APIs share.)
[Differentiable]
public float4x4 orthographic(float left, float right, float bottom, float top, float near, float far) {
    let w = right - left; let h = top - bottom; let d = far - near;
    return float4x4(
        2.0 / w, 0,        0,        -(right + left) / w,
        0,       2.0 / h,  0,        -(top + bottom) / h,
        0,       0,       -1.0 / d,  -near / d,
        0,       0,        0,         1
    );
}

// ─── 14. 3D SDF primitives ─────────────────────────────────────────────────
// Iq's distfunctions reference: https://iquilezles.org/articles/distfunctions/

[Differentiable]
public float sdSphere(float3 p, float radius) {
    return length(p) - radius;
}

[Differentiable]
public float sdBox(float3 p, float3 halfSize) {
    let q = abs(p) - halfSize;
    return exactLength(max(q, float3(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

[Differentiable]
public float sdRoundBox(float3 p, float3 halfSize, float cornerRadius) {
    return sdBox(p, halfSize - float3(cornerRadius)) - cornerRadius;
}

// `radii` = (rx, ry, rz). NB: not an exact SDF — bounded above by the true
// distance (iq calls this "approximated"). Good enough for raymarching.
[Differentiable]
public float sdEllipsoid(float3 p, float3 radii) {
    let k0 = length(p / radii);
    let k1 = length(p / (radii * radii));
    return k0 * (k0 - 1.0) / max(k1, 1e-20);
}

// Y-axis cylinder, capped at y = ±halfHeight: an extruded circle.
[Differentiable]
public float sdCylinder(float3 p, float radius, float halfHeight) {
    return opExtrudeY(sdCircle(p.xz, radius), p.y, halfHeight);
}

// Capsule along the line segment a→b, with given radius.
[Differentiable]
public float sdCapsule(float3 p, float3 a, float3 b, float radius) {
    let pa = p - a;
    let ba = b - a;
    let h = saturate(dot(pa, ba) / max(dot(ba, ba), 1e-20));
    return length(pa - ba * h) - radius;
}

// Torus on the XZ plane. `majorRadius` = ring centre to tube centre.
//                       `minorRadius` = tube radius.
[Differentiable]
public float sdTorus(float3 p, float majorRadius, float minorRadius) {
    let q = float2(length(p.xz) - majorRadius, p.y);
    return length(q) - minorRadius;
}

// Octahedron. `size` = vertex distance from centre along each axis.
// NB: not an exact SDF — this is iq's "bound" form, which underestimates
// distance near edges/vertices. Conservative, so safe for raymarching.
[Differentiable]
public float sdOctahedron(float3 p, float size) {
    let q = abs(p);
    return (q.x + q.y + q.z - size) * INV_SQRT3;
}

// Hexagonal prism: a pointy-top hex (apothem in the XZ plane) extruded along
// Y. Total height = 2 * halfHeight.
[Differentiable]
public float sdHexPrism(float3 p, float apothem, float halfHeight) {
    return opExtrudeY(sdHexagonPointy(p.xz, apothem), p.y, halfHeight);
}

// Signed distance to an infinite plane defined by `(normal, distance)` such
// that `dot(normal, p) + distance == 0` on the plane. `normal` must be unit.
[Differentiable]
public float sdPlane(float3 p, float3 normal, float distance) {
    return dot(p, normal) + distance;
}

// ─── 15. 3D domain transforms ──────────────────────────────────────────────

// Tile space with `period` per axis, cells centred on the lattice. The cell
// index is piecewise constant, so `no_diff(floor)` is exact for AD.
[Differentiable]
public float3 repeat3d(float3 p, float3 period) {
    return p - period * no_diff(floor(p / period + 0.5));
}

// Fold the negative-`axisNormal` half-space onto the positive side: mirror
// symmetry across the plane through the origin with normal `axisNormal`
// (hg_sdf `pReflect` with zero offset) — the 3D counterpart of `mirror2d`. Points on the +side
// are unchanged. `axisNormal` must be unit length.
[Differentiable]
public float3 mirror3d(float3 p, float3 axisNormal) {
    return p - 2.0 * min(dot(p, axisNormal), 0.0) * axisNormal;
}

// Extrude a 2D SDF along Y. Caller passes the 2D evaluation `dXZ` and the
// extrusion half-height; we add the slab clip in y.
[Differentiable]
public float opExtrudeY(float dXZ, float py, float halfHeight) {
    let dY = abs(py) - halfHeight;
    return min(max(dXZ, dY), 0.0) + exactLength(max(float2(dXZ, dY), float2(0.0)));
}

// Revolve a 2D SDF around the Y axis. The 2D query becomes (length(p.xz), p.y).
[Differentiable]
public float2 opRevolveY(float3 p) {
    return float2(length(p.xz), p.y);
}

// ─── 16. IShape3D + typed 3D primitives + combinators ──────────────────────
// Mirror of §8/§9 for 3D. Same patterns: each typed shape forwards .distance()
// to the matching free `sd*`; combinators take other shapes generically;
// lowercase helper functions give type inference at call sites.

public interface IShape3D {
    [Differentiable] [NoDiffThis]
    float distance(float3 p);

    // ── Default methods ───────────────────────────────────────────────────
    // Every conformer gets these off its `distance`, callable as
    // `shape.surfaceNormal(p)` / `shape.raymarch(ray)` / etc. Mark a method
    // `override` to supply a cheaper analytic version (e.g. an exact normal).
    // The free `gradient3`/`surfaceNormal3`/`raymarch3`/… functions forward
    // here, so overrides apply through either call style.

    // Gradient via backward-mode autodiff: one reverse pass recovers all three
    // partials, vs 6 SDF evals for central differences. Routed through the
    // free `evalDistance3` relay — see the note on `evalDistance2` in §8.
    float3 gradient(float3 p) {
        var dp = diffPair(p);
        __bwd_diff(evalDistance3)(this, dp, 1.0);
        return dp.d;
    }

    // Outward unit surface normal (autodiff gradient of a true SDF, normalized).
    float3 surfaceNormal(float3 p) {
        return normalize(this.gradient(p));
    }

    // Central-difference normal — for SDFs that can't be marked [Differentiable].
    float3 estimateNormal(float3 p, float eps = 1e-3) {
        let dx = this.distance(p + float3(eps, 0, 0)) - this.distance(p - float3(eps, 0, 0));
        let dy = this.distance(p + float3(0, eps, 0)) - this.distance(p - float3(0, eps, 0));
        let dz = this.distance(p + float3(0, 0, eps)) - this.distance(p - float3(0, 0, eps));
        return normalize(float3(dx, dy, dz));
    }

    // Hit-only sphere trace (no normal computed). Cheapest for shadow/occlusion
    // rays and multi-candidate dispatch; add a normal later with
    // `withSurfaceNormal`, or call `raymarch` to do both.
    Hit3 raymarchHit(Ray3 ray, int maxSteps = 128, float maxDist = 100.0, float surfaceEpsilon = 1e-3) {
        var result = raymarchInit(ray);
        var t = 0.0;
        for (int i = 0; i < maxSteps; ++i) {
            if (raymarchStep(this, ray, i, maxDist, surfaceEpsilon, t, result)) {
                if (result.hit) return result;
                break;
            }
        }
        return raymarchFinish(ray, t, result);
    }

    // Attach an autodiff normal to a hit from `raymarchHit` or a custom intersector.
    Hit3 withSurfaceNormal(Hit3 hit) {
        var result = hit;
        if (result.hit) result.normal = this.surfaceNormal(result.position);
        return result;
    }

    // Hit test + autodiff normal in one call.
    Hit3 raymarch(Ray3 ray, int maxSteps = 128, float maxDist = 100.0, float surfaceEpsilon = 1e-3) {
        return this.withSurfaceNormal(this.raymarchHit(ray, maxSteps, maxDist, surfaceEpsilon));
    }
}

// 3D counterpart of the `evalDistance2` relay (see §8): keeps `__bwd_diff`
// off member methods to sidestep shader-slang/slang#11356.
[Differentiable]
float evalDistance3<S : IShape3D>(S shape, float3 p) { return shape.distance(p); }

public struct Sphere : IShape3D {
    public float radius;
    public __init(float r) { radius = r; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return sdSphere(p, radius); }
}

public struct Box3D : IShape3D {
    public float3 halfSize;
    public __init(float3 h) { halfSize = h; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return sdBox(p, halfSize); }
}

public struct RoundBox3D : IShape3D {
    public float3 halfSize;
    public float cornerRadius;
    public __init(float3 h, float r) { halfSize = h; cornerRadius = r; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return sdRoundBox(p, halfSize, cornerRadius); }
}

public struct Ellipsoid : IShape3D {
    public float3 radii;
    public __init(float3 r) { radii = r; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return sdEllipsoid(p, radii); }
}

public struct Cylinder : IShape3D {
    public float radius; public float halfHeight;
    public __init(float r, float h) { radius = r; halfHeight = h; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return sdCylinder(p, radius, halfHeight); }
}

public struct Capsule : IShape3D {
    public float3 a; public float3 b; public float radius;
    public __init(float3 a_, float3 b_, float r) { a = a_; b = b_; radius = r; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return sdCapsule(p, a, b, radius); }
}

public struct Torus : IShape3D {
    public float majorRadius; public float minorRadius;
    public __init(float major, float minor) { majorRadius = major; minorRadius = minor; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return sdTorus(p, majorRadius, minorRadius); }
}

public struct Octahedron : IShape3D {
    public float size;
    public __init(float s) { size = s; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return sdOctahedron(p, size); }
}

public struct HexPrism : IShape3D {
    public float apothem; public float halfHeight;
    public __init(float a, float h) { apothem = a; halfHeight = h; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return sdHexPrism(p, apothem, halfHeight); }
}

public struct Plane : IShape3D {
    public float3 normal; public float distance_;
    public __init(float3 n, float d) { normal = n; distance_ = d; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return sdPlane(p, normal, distance_); }
}

// CSG: hard ops
public struct Union3<A: IShape3D, B: IShape3D> : IShape3D {
    public A a; public B b;
    public __init(A a_, B b_) { a = a_; b = b_; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return opUnion(a.distance(p), b.distance(p)); }
}
public Union3<A, B> union3<A: IShape3D, B: IShape3D>(A a, B b) {
    return Union3<A, B>(a, b);
}

public struct Intersect3<A: IShape3D, B: IShape3D> : IShape3D {
    public A a; public B b;
    public __init(A a_, B b_) { a = a_; b = b_; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return opIntersect(a.distance(p), b.distance(p)); }
}
public Intersect3<A, B> intersect3<A: IShape3D, B: IShape3D>(A a, B b) {
    return Intersect3<A, B>(a, b);
}

public struct Subtract3<A: IShape3D, B: IShape3D> : IShape3D {
    public A a; public B b;
    public __init(A a_, B b_) { a = a_; b = b_; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return opSubtract(a.distance(p), b.distance(p)); }
}
public Subtract3<A, B> subtract3<A: IShape3D, B: IShape3D>(A a, B b) {
    return Subtract3<A, B>(a, b);
}

// CSG: smooth ops
public struct SmoothUnion3<A: IShape3D, B: IShape3D> : IShape3D {
    public A a; public B b; public float k;
    public __init(A a_, B b_, float k_) { a = a_; b = b_; k = k_; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return opSmoothUnion(a.distance(p), b.distance(p), k); }
}
public SmoothUnion3<A, B> smoothUnion3<A: IShape3D, B: IShape3D>(A a, B b, float k) {
    return SmoothUnion3<A, B>(a, b, k);
}

public struct SmoothIntersect3<A: IShape3D, B: IShape3D> : IShape3D {
    public A a; public B b; public float k;
    public __init(A a_, B b_, float k_) { a = a_; b = b_; k = k_; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return opSmoothIntersect(a.distance(p), b.distance(p), k); }
}
public SmoothIntersect3<A, B> smoothIntersect3<A: IShape3D, B: IShape3D>(A a, B b, float k) {
    return SmoothIntersect3<A, B>(a, b, k);
}

public struct SmoothSubtract3<A: IShape3D, B: IShape3D> : IShape3D {
    public A a; public B b; public float k;
    public __init(A a_, B b_, float k_) { a = a_; b = b_; k = k_; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return opSmoothSubtract(a.distance(p), b.distance(p), k); }
}
public SmoothSubtract3<A, B> smoothSubtract3<A: IShape3D, B: IShape3D>(A a, B b, float k) {
    return SmoothSubtract3<A, B>(a, b, k);
}

// Domain transforms.
public struct Translated3<S: IShape3D> : IShape3D {
    public S inner; public float3 offset;
    public __init(S s, float3 o) { inner = s; offset = o; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return inner.distance(p - offset); }
}
public Translated3<S> translated3<S: IShape3D>(S s, float3 offset) {
    return Translated3<S>(s, offset);
}

public struct RotatedX<S: IShape3D> : IShape3D {
    public S inner; public float angle;
    public __init(S s, float a) { inner = s; angle = a; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return inner.distance(rotate3dX(p, -angle)); }
}
public RotatedX<S> rotatedX<S: IShape3D>(S s, float angle) {
    return RotatedX<S>(s, angle);
}

public struct RotatedY<S: IShape3D> : IShape3D {
    public S inner; public float angle;
    public __init(S s, float a) { inner = s; angle = a; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return inner.distance(rotate3dY(p, -angle)); }
}
public RotatedY<S> rotatedY<S: IShape3D>(S s, float angle) {
    return RotatedY<S>(s, angle);
}

public struct RotatedZ<S: IShape3D> : IShape3D {
    public S inner; public float angle;
    public __init(S s, float a) { inner = s; angle = a; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return inner.distance(rotate3dZ(p, -angle)); }
}
public RotatedZ<S> rotatedZ<S: IShape3D>(S s, float angle) {
    return RotatedZ<S>(s, angle);
}

// Quaternion-rotated shape. Caches the inverse quaternion at construction so
// per-distance evaluation is one `rotateByQuat` instead of conj+rotate.
public struct RotatedQ<S: IShape3D> : IShape3D {
    public S inner;
    public Quat orientation;
    public Quat invOrientation;
    public __init(S s, Quat q) {
        inner = s;
        orientation = quatNormalize(q);
        invOrientation = quatConj(orientation);
    }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) {
        return inner.distance(rotateByQuat(invOrientation, p));
    }
}
public RotatedQ<S> rotatedQ<S: IShape3D>(S s, Quat orientation) {
    return RotatedQ<S>(s, orientation);
}

// Uniform scaling; `k` must be > 0 (see `Scaled2` in §9).
public struct Scaled3<S: IShape3D> : IShape3D {
    public S inner; public float k;
    public __init(S s, float k_) { inner = s; k = k_; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return inner.distance(p / k) * k; }
}
public Scaled3<S> scaled3<S: IShape3D>(S s, float k) {
    return Scaled3<S>(s, k);
}

public struct Onion3<S: IShape3D> : IShape3D {
    public S inner; public float thickness;
    public __init(S s, float t) { inner = s; thickness = t; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return opOnion(inner.distance(p), thickness); }
}
public Onion3<S> onion3<S: IShape3D>(S s, float thickness) {
    return Onion3<S>(s, thickness);
}

// 3D operator overloads — same convention as 2D (§9).
public Union3<A, B> operator|<A: IShape3D, B: IShape3D>(A a, B b) {
    return Union3<A, B>(a, b);
}
public Intersect3<A, B> operator&<A: IShape3D, B: IShape3D>(A a, B b) {
    return Intersect3<A, B>(a, b);
}
public Subtract3<A, B> operator-<A: IShape3D, B: IShape3D>(A a, B b) {
    return Subtract3<A, B>(a, b);
}

// ─── 17. Raymarching ───────────────────────────────────────────────────────

// IDifferentiable so `cameraRayFrom` (and any user AD over ray origin/direction)
// has an explicit Differential rather than relying on auto-synthesis. The
// constructor is [Differentiable] to match.
public struct Ray3 : IDifferentiable {
    public float3 origin;
    public float3 direction;     // unit length
    [Differentiable] public __init(float3 o, float3 d) { origin = o; direction = d; }
}

public struct Hit3 {
    public bool hit;
    public float t;              // distance along ray to surface
    public float3 position;      // origin + t * direction
    public float3 normal;        // unit length, points outward
    public int steps;            // raymarch iterations consumed
}

// Pre-computed pinhole-camera basis. Build once per dispatch with
// `buildCameraBasis`; spawn rays per pixel with `cameraRayFrom`. Not
// IDifferentiable: it's built in `no_diff` context (`buildCameraBasis`), and
// `cameraRayFrom` differentiates the ray w.r.t. the screen `uv`, not the basis.
public struct CameraBasis {
    public float3 eye;
    public float3 forward;
    public float3 right;
    public float3 up;
    public float halfWidth;     // tan(fovY/2) * aspect
    public float halfHeight;    // tan(fovY/2)
}

public CameraBasis buildCameraBasis(float3 eye, float3 target, float3 worldUp, float fovY, float aspect) {
    let f = frameFromForwardUp(safeNormalize(target - eye, float3(0, 0, -1)), worldUp);
    let h = tan(fovY * 0.5);
    CameraBasis cb;
    cb.eye = eye;
    cb.forward = f.forward;
    cb.right = f.right;
    cb.up = f.up;
    cb.halfWidth = h * aspect;
    cb.halfHeight = h;
    return cb;
}

// Spawn a primary ray for screen-space NDC `uv` ∈ [-1, 1]². Cheap; safe to
// call once per pixel.
[Differentiable]
public Ray3 cameraRayFrom(CameraBasis cb, float2 uv) {
    let dir = normalize(cb.forward + uv.x * cb.halfWidth * cb.right + uv.y * cb.halfHeight * cb.up);
    return Ray3(cb.eye, dir);
}

// One-shot convenience: build the basis and spawn one ray. Use the two-stage
// `buildCameraBasis` + `cameraRayFrom` form when calling per pixel.
[Differentiable]
public Ray3 cameraRay3(float2 uv, float3 eye, float3 target, float3 worldUp, float fovY, float aspect) {
    return cameraRayFrom(buildCameraBasis(eye, target, worldUp, fovY, aspect), uv);
}

// Free-function forms of the `IShape3D`/`IShape2D` default methods, kept for
// the functional call style and back-compat. Each forwards to the method, so a
// shape that `override`s (e.g.) `surfaceNormal` is honoured through both forms.

public float3 gradient3<S: IShape3D>(S shape, float3 p) { return shape.gradient(p); }
public float2 gradient2<S: IShape2D>(S shape, float2 p) { return shape.gradient(p); }
public float3 surfaceNormal3<S: IShape3D>(S shape, float3 p) { return shape.surfaceNormal(p); }
public float3 estimateNormal3<S: IShape3D>(S shape, float3 p, float eps = 1e-3) {
    return shape.estimateNormal(p, eps);
}

// Shared sphere-tracing internals for the two raymarchers below. The dynamic
// and compile-time-bounded variants differ *only* in their loop bound, so all
// per-step logic lives here — there's no second copy to keep in sync.

Hit3 raymarchInit(Ray3 ray) {
    Hit3 r;
    r.hit = false;
    r.t = 0.0;
    r.position = ray.origin;
    r.normal = float3(0, 1, 0);
    r.steps = 0;
    return r;
}

// One sphere-tracing step. Advances `t` and updates `result`; returns true when
// the march should stop — either a hit (with `result.hit` set) or past the far
// plane (with `result.hit` still false).
[ForceInline]
bool raymarchStep<S: IShape3D>(
    S shape, Ray3 ray, int step, float maxDist, float surfaceEpsilon,
    inout float t, inout Hit3 result
) {
    result.steps = step + 1;
    let p = ray.origin + t * ray.direction;
    let d = shape.distance(p);
    if (d < surfaceEpsilon) {
        result.hit = true;
        result.t = t;
        result.position = p;
        return true;
    }
    t += d;
    return t >= maxDist;
}

// Finalise a miss: record where the ray ended up.
Hit3 raymarchFinish(Ray3 ray, float t, Hit3 result) {
    var r = result;
    r.t = t;
    r.position = ray.origin + t * ray.direction;
    return r;
}

// Free-function forms of the raymarch default methods (functional style /
// back-compat); each forwards to the `IShape3D` method. Defaults: 128 steps,
// far plane 100, hit threshold 1e-3.
//   `maxSteps`        max iterations before giving up
//   `maxDist`         far plane — stop if the cumulative distance exceeds this
//   `surfaceEpsilon`  hit threshold; smaller = sharper but more iterations
public Hit3 raymarchHit3<S: IShape3D>(
    S shape, Ray3 ray, int maxSteps = 128, float maxDist = 100.0, float surfaceEpsilon = 1e-3
) {
    return shape.raymarchHit(ray, maxSteps, maxDist, surfaceEpsilon);
}

public Hit3 withSurfaceNormal3<S: IShape3D>(S shape, Hit3 hit) {
    return shape.withSurfaceNormal(hit);
}

public Hit3 raymarch3<S: IShape3D>(
    S shape, Ray3 ray, int maxSteps = 128, float maxDist = 100.0, float surfaceEpsilon = 1e-3
) {
    return shape.raymarch(ray, maxSteps, maxDist, surfaceEpsilon);
}

// Generic-int variant of `raymarchHit3`: `MAX_STEPS` becomes a compile-time
// constant so the inner loop bound is known at codegen. The user must spell
// the shape type explicitly — Slang has no `typeof` — which makes this
// awkward for nested generics. Use the dynamic `raymarchHit3`/`raymarch3`
// unless you need the compile-time guarantee (e.g. `[ForceUnroll]` on a
// small budget). Shares its per-step body with `raymarchHit3` via the helpers
// above; the only difference is the compile-time loop bound. (Omitting
// `MAX_STEPS` to take the default requires Slang 2026.9.1+; on older compilers
// spell it explicitly, e.g. `raymarchFixedHit3<Sphere, 96>(...)`.)
public Hit3 raymarchFixedHit3<S: IShape3D, let MAX_STEPS: int = 128>(
    S shape,
    Ray3 ray,
    float maxDist = 100.0,
    float surfaceEpsilon = 1e-3
) {
    var result = raymarchInit(ray);
    var t = 0.0;
    for (int i = 0; i < MAX_STEPS; ++i) {
        if (raymarchStep(shape, ray, i, maxDist, surfaceEpsilon, t, result)) {
            if (result.hit) return result;
            break;
        }
    }
    return raymarchFinish(ray, t, result);
}

public Hit3 raymarchFixed3<S: IShape3D, let MAX_STEPS: int = 128>(
    S shape,
    Ray3 ray,
    float maxDist = 100.0,
    float surfaceEpsilon = 1e-3
) {
    return withSurfaceNormal3(shape, raymarchFixedHit3<S, MAX_STEPS>(shape, ray, maxDist, surfaceEpsilon));
}

// ─── 18. Quaternions ───────────────────────────────────────────────────────
// Stored as float4 with `w` as the scalar part: (x, y, z, w).
// Convention: a quaternion `q` rotates a vector `v` via
//     v' = q ⊗ v ⊗ q⁻¹ = rotateByQuat(q, v)
// where ⊗ is Hamilton product. Unit quaternions only — keep them normalized.

// IDifferentiable so the quaternion algebra (`rotateByQuat`, `quatMul`, …) has
// an explicit Differential for inverse-rendering / AD-over-orientation use,
// rather than relying on auto-synthesis.
public struct Quat : IDifferentiable {
    public float4 xyzw;      // (x, y, z, w) — w is the scalar part
    [Differentiable] public __init(float4 q) { xyzw = q; }
    [Differentiable] public __init(float x, float y, float z, float w) { xyzw = float4(x, y, z, w); }
}

[Differentiable] public Quat quatIdentity() { return Quat(0, 0, 0, 1); }

// `axis` must be unit length.
[Differentiable]
public Quat quatFromAxisAngle(float3 axis, float angle) {
    let h = angle * 0.5;
    return Quat(float4(axis * sin(h), cos(h)));
}

// Extrinsic XYZ Euler angles: rotate about world X, then world Y, then world Z
// (matrix Rz·Ry·Rx, i.e. quatMul(qz, quatMul(qy, qx))).
[Differentiable]
public Quat quatFromEuler(float3 anglesXYZ) {
    let h = anglesXYZ * 0.5;
    let c = cos(h);
    let s = sin(h);
    return Quat(
        s.x * c.y * c.z - c.x * s.y * s.z,
        c.x * s.y * c.z + s.x * c.y * s.z,
        c.x * c.y * s.z - s.x * s.y * c.z,
        c.x * c.y * c.z + s.x * s.y * s.z
    );
}

// Shortest rotation that maps the unit vector `from` onto the unit vector `to`.
// Not [Differentiable]: the antiparallel branch picks an arbitrary axis.
public Quat quatFromTo(float3 from, float3 to) {
    let d = dot(from, to);
    if (d > 0.99999) return quatIdentity();
    if (d < -0.99999) {
        // Antiparallel: pick any orthogonal axis and rotate 180°.
        let ortho = abs(from.x) < 0.9 ? float3(1, 0, 0) : float3(0, 1, 0);
        let axis = normalize(cross(from, ortho));
        return Quat(float4(axis, 0));
    }
    // The unnormalised quaternion mapping `from` onto `to` is
    // (cross(from, to), 1 + dot); its norm works out to exactly
    // sqrt(2(1 + d)). Compute that once as `s` and reuse it to normalise both
    // parts (axis / s, s / 2) -- cheaper than assembling the 4-vector and
    // calling normalize, which would recompute the same magnitude.
    let axis = cross(from, to);
    let s = sqrt((1.0 + d) * 2.0);
    return Quat(float4(axis / s, s * 0.5));
}

[Differentiable] public float quatDot(Quat a, Quat b)   { return dot(a.xyzw, b.xyzw); }
[Differentiable] public float quatLengthSquared(Quat q) { return dot(q.xyzw, q.xyzw); }

[Differentiable]
public Quat quatNormalize(Quat q) {
    return Quat(q.xyzw * rsqrt(max(quatLengthSquared(q), 1e-20)));
}

[Differentiable]
public Quat quatConj(Quat q) {
    return Quat(float4(-q.xyzw.xyz, q.xyzw.w));
}

// Hamilton product: (a ⊗ b) applied as a rotation = first b, then a.
[Differentiable]
public Quat quatMul(Quat a, Quat b) {
    let av = a.xyzw.xyz; let aw = a.xyzw.w;
    let bv = b.xyzw.xyz; let bw = b.xyzw.w;
    return Quat(float4(aw * bv + bw * av + cross(av, bv),
                       aw * bw - dot(av, bv)));
}

// Spherical linear interpolation between two unit quaternions. Takes the
// shortest arc — flips `b` if its dot with `a` is negative. Not
// [Differentiable]: the parallel-arc fallback branches.
public Quat slerpQ(Quat a, Quat b, float t) {
    var d = quatDot(a, b);
    var bb = b;
    if (d < 0.0) { bb = Quat(-b.xyzw); d = -d; }
    if (d > 0.9995) {
        // Nearly parallel — fall back to nlerp to avoid sin(0) blowup.
        return quatNormalize(Quat(lerp(a.xyzw, bb.xyzw, t)));
    }
    let theta0 = acos(clamp(d, -1.0, 1.0));
    let theta = theta0 * t;
    let sinTheta = sin(theta);
    let sinTheta0 = sin(theta0);
    let s0 = cos(theta) - d * sinTheta / sinTheta0;
    let s1 = sinTheta / sinTheta0;
    return Quat(a.xyzw * s0 + bb.xyzw * s1);
}

// Rotate a vector by a unit quaternion. Uses the optimised form:
//   v' = v + 2 * cross(q.xyz, cross(q.xyz, v) + q.w * v)
[Differentiable]
public float3 rotateByQuat(Quat q, float3 v) {
    let qv = q.xyzw.xyz;
    let t = 2.0 * cross(qv, v);
    return v + q.xyzw.w * t + cross(qv, t);
}

[Differentiable]
public float3x3 quatToMat3(Quat q) {
    let x = q.xyzw.x; let y = q.xyzw.y; let z = q.xyzw.z; let w = q.xyzw.w;
    let xx = x * x; let yy = y * y; let zz = z * z;
    let xy = x * y; let xz = x * z; let yz = y * z;
    let wx = w * x; let wy = w * y; let wz = w * z;
    return float3x3(
        1.0 - 2.0 * (yy + zz),  2.0 * (xy - wz),       2.0 * (xz + wy),
        2.0 * (xy + wz),        1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
        2.0 * (xz - wy),        2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)
    );
}

// Quaternion from rotation matrix. Shepperd's method — picks the largest
// diagonal-derived component to maximise numerical stability. Not
// [Differentiable]: branches on the trace.
public Quat quatFromMat3(float3x3 m) {
    let trace = m[0][0] + m[1][1] + m[2][2];
    if (trace > 0.0) {
        let s = sqrt(trace + 1.0) * 2.0;
        return Quat((m[2][1] - m[1][2]) / s,
                    (m[0][2] - m[2][0]) / s,
                    (m[1][0] - m[0][1]) / s,
                    0.25 * s);
    } else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
        let s = sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0;
        return Quat(0.25 * s,
                    (m[0][1] + m[1][0]) / s,
                    (m[0][2] + m[2][0]) / s,
                    (m[2][1] - m[1][2]) / s);
    } else if (m[1][1] > m[2][2]) {
        let s = sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0;
        return Quat((m[0][1] + m[1][0]) / s,
                    0.25 * s,
                    (m[1][2] + m[2][1]) / s,
                    (m[0][2] - m[2][0]) / s);
    } else {
        let s = sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0;
        return Quat((m[0][2] + m[2][0]) / s,
                    (m[1][2] + m[2][1]) / s,
                    0.25 * s,
                    (m[1][0] - m[0][1]) / s);
    }
}

// ─── 19. Coordinate frames / TBN ───────────────────────────────────────────

// Camera-style basis: right × up = −forward, so local −Z looks along `forward`.
// Not IDifferentiable: frames are only built in `no_diff` context.
public struct Frame3 {
    public float3 right;
    public float3 up;
    public float3 forward;
    public __init(float3 r, float3 u, float3 f) { right = r; up = u; forward = f; }
}

// Build an arbitrary right-handed frame with the given `forward` direction.
// Picks an internal up reference robustly.
public Frame3 frameFromForward(float3 forwardIn) {
    let forward = safeNormalize(forwardIn, float3(0, 0, 1));
    // Standard trick: use world-up unless `forward` is too parallel to it.
    let up = abs(forward.y) < 0.999 ? float3(0, 1, 0) : float3(1, 0, 0);
    let right = safeNormalize(cross(forward, up), float3(1, 0, 0));
    return Frame3(right, cross(right, forward), forward);
}

// Build a right-handed frame with the given `forward` direction and a
// preferred up hint. Falls back to `frameFromForward` if the hint is parallel.
// Branchless `?:` so per-pixel callers (LineSegment3D.query, buildCameraBasis)
// don't pay divergence when only some lanes hit the degenerate case.
public Frame3 frameFromForwardUp(float3 forwardIn, float3 hintUp) {
    let forward = safeNormalize(forwardIn, float3(0, 0, 1));
    let rightCandidate = cross(forward, hintUp);
    let rightLenSq = dot(rightCandidate, rightCandidate);
    let primaryRight = rightCandidate * rsqrt(max(rightLenSq, 1e-20));
    let fallback = frameFromForward(forward);
    let right = rightLenSq <= 1e-20 ? fallback.right : primaryRight;
    return Frame3(right, cross(right, forward), forward);
}

// Local → world rotation. Columns (right, up, −forward); the transpose of
// `lookAtMatrix`'s rotation block.
public float3x3 frameToMatrix(Frame3 f) {
    return float3x3(f.right.x, f.up.x, -f.forward.x,
                    f.right.y, f.up.y, -f.forward.y,
                    f.right.z, f.up.z, -f.forward.z);
}

// Build a tangent basis (TBN) from just a normal. The tangent is arbitrary
// but stable — useful when you don't have a preferred tangent direction.
// Duff et al., "Building an Orthonormal Basis, Revisited", JCGT 2017
// (https://jcgt.org/published/0006/01/01/).
public float3x3 tangentBasis(float3 normal) {
    let sign_ = normal.z >= 0.0 ? 1.0 : -1.0;
    let a = -1.0 / (sign_ + normal.z);
    let b = normal.x * normal.y * a;
    let tangent  = float3(1.0 + sign_ * normal.x * normal.x * a, sign_ * b, -sign_ * normal.x);
    let bitangent = float3(b, sign_ + normal.y * normal.y * a, -normal.y);
    return float3x3(tangent.x,   bitangent.x, normal.x,
                    tangent.y,   bitangent.y, normal.y,
                    tangent.z,   bitangent.z, normal.z);
}

// ─── Rendering Utilities ───────────────────────────────────────────────────

// Ray / axis-aligned box intersection for a box centred at the origin.
// Returns (near, far), or (-1, -1) on miss, and reports the entry normal.
// Caveat (standard slab method): a ray whose origin lies exactly on a slab
// plane of an axis where `rd` is 0 produces 0 * inf = NaN. Nudge the origin
// if that case can occur.
public float2 rayBoxIntersection(float3 ro, float3 rd, float3 boxSize, out float3 outNormal) {
    let m = 1.0 / rd;
    let n = m * ro;
    let k = abs(m) * boxSize;
    let t1 = -n - k;
    let t2 = -n + k;
    let tN = max(max(t1.x, t1.y), t1.z);
    let tF = min(min(t2.x, t2.y), t2.z);
    if (tN > tF || tF < 0.0) {
        outNormal = float3(0.0);
        return float2(-1.0, -1.0);
    }
    // Entry normal: the face hit is the axis whose near-plane t (t1) was the
    // largest. Each `step` product is 1 only on that axis (its t1 >= both
    // others on each of the two comparisons), 0 elsewhere; `-sign(rd)` flips
    // the surviving axis to point back toward the incoming ray.
    outNormal = -sign(rd) * step(t1.yzx, t1.xyz) * step(t1.zxy, t1.xyz);
    return float2(tN, tF);
}

// Local-space camera ray matching the common Shadertoy helper: `pos` is in
// pixel coordinates, `size` is the render target size, and `fovDeg` is vertical.
[Differentiable]
public float3 shadertoyCameraRay(float fovDeg, float2 size, float2 pos) {
    let xy = pos - size * 0.5;
    let cotHalfFov = tan((90.0 - fovDeg * 0.5) * DEG_TO_RAD);
    let z = size.y * 0.5 * cotHalfFov;
    return normalize(float3(xy, -z));
}

// Orbit-camera rotation matrix matching the Shadertoy convention used by the
// terrain demos. Arguments are yaw and elevation, both in radians.
[Differentiable]
public float3x3 shadertoyCameraRotation(float yaw, float elev) {
    let cy = cos(yaw);
    let sy = sin(yaw);
    let cx = cos(elev);
    let sx = sin(elev);
    return float3x3(
        cy,  sy * sx,  sy * cx,
        0.0, cx,       -sx,
        -sy, cy * sx,  cy * cx
    );
}

[Differentiable]
public float phaseRayleigh(float costh) {
    return 3.0 * (1.0 + costh * costh) / (16.0 * PI);
}

// Schlick's cheap approximation to the Henyey-Greenstein phase function.
// `g` is the asymmetry parameter in (-1, 1); `k = 1.55g - 0.55g^3` remaps it
// to Schlick's coefficient. The clamp at 0.9381 is exact, not a fudge: it's
// the `g` at which `k` reaches 1 (the root of 1.55g - 0.55g^3 = 1), and past
// it the `(1 - k^2)` numerator would go negative and invert the lobe.
[Differentiable]
public float phaseMie(float costh, float g) {
    let gc = min(g, 0.9381);
    let k = 1.55 * gc - 0.55 * gc * gc * gc;
    let kcosth = k * costh;
    return (1.0 - k * k) / ((4.0 * PI) * (1.0 - kcosth) * (1.0 - kcosth));
}

// ─── 20. BRDFs ─────────────────────────────────────────────────────────────
// All functions take unit-length vectors. Convention:
//   n = surface normal     (points away from surface)
//   v = view direction     (from surface toward camera)
//   l = light direction    (from surface toward light)
//   h = half vector        = normalize(v + l)
// BRDFs return scalar (diffuse / single-channel specular) or float3 (where
// Fresnel makes the result wavelength-dependent). All are [Differentiable]
// for inverse-rendering use.

[Differentiable]
public float lambertDiffuse(float3 n, float3 l) {
    return saturate(dot(n, l));
}

// Energy-normalised so a perfectly white Lambertian surface integrates to 1.
[Differentiable]
public float3 lambertDiffuseEnergy(float3 albedo, float3 n, float3 l) {
    return albedo * (saturate(dot(n, l)) / PI);
}

// Blinn-Phong specular with `shininess` exponent (typical 8–256).
[Differentiable]
public float blinnPhongSpecular(float3 n, float3 v, float3 l, float shininess) {
    let h = normalize(v + l);
    return pow(saturate(dot(n, h)), shininess);
}

// Schlick Fresnel — RGB version. `f0` is the reflectance at normal incidence
// (per channel; 0.04 for dielectrics, the metal's albedo for metals).
[Differentiable]
public float3 fresnelSchlick(float3 f0, float cosTheta) {
    let t = 1.0 - saturate(cosTheta);
    return f0 + (float3(1.0) - f0) * pow5(t);
}

// GGX / Trowbridge-Reitz normal distribution. `roughness` ∈ (0, 1].
[Differentiable]
public float ggxNDF(float3 n, float3 h, float roughness) {
    let a = roughness * roughness;
    let a2 = a * a;
    let nh = saturate(dot(n, h));
    let denom = nh * nh * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-7);
}

// Smith-Schlick geometry term, paired with GGX. `roughness` ∈ (0, 1].
[Differentiable]
public float ggxGeometry(float3 n, float3 v, float3 l, float roughness) {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    let nv = saturate(dot(n, v));
    let nl = saturate(dot(n, l));
    let gv = nv / (nv * (1.0 - k) + k);
    let gl = nl / (nl * (1.0 - k) + k);
    return gv * gl;
}

// D·G·F / (4 (n·v)(n·l)) with the caller's F, so callers can reuse F.
[Differentiable]
float3 cookTorranceSpecularWithFresnel(
    float3 n, float3 v, float3 l, float3 h, float roughness, float3 F
) {
    let nv = saturate(dot(n, v));
    let nl = saturate(dot(n, l));
    let D = ggxNDF(n, h, roughness);
    let G = ggxGeometry(n, v, l, roughness);
    return (D * G) * F / max(4.0 * nv * nl, 1e-7);
}

// Full Cook-Torrance specular BRDF (microfacet GGX + Smith + Schlick Fresnel).
// Returns wavelength-dependent reflectance.
[Differentiable]
public float3 cookTorranceSpecular(float3 n, float3 v, float3 l, float roughness, float3 f0) {
    let h = normalize(v + l);
    let F = fresnelSchlick(f0, saturate(dot(v, h)));
    return cookTorranceSpecularWithFresnel(n, v, l, h, roughness, F);
}

// Metallic-roughness PBR (glTF 2.0 Appendix B). f0 = lerp(0.04, albedo,
// metallic); diffuse is weighted by (1 - F)(1 - metallic) to conserve energy.
[Differentiable]
public float3 pbrMetallicRoughness(
    float3 n, float3 v, float3 l,
    float3 albedo, float metallic, float roughness
) {
    let h = normalize(v + l);
    let f0 = lerp(float3(0.04), albedo, metallic);
    let F = fresnelSchlick(f0, saturate(dot(v, h)));
    let specular = cookTorranceSpecularWithFresnel(n, v, l, h, roughness, F);
    let kD = (float3(1.0) - F) * (1.0 - metallic);
    let diffuse = kD * albedo / PI;
    return (diffuse + specular) * saturate(dot(n, l));
}

// Filament/Shadertoy-style helpers used by the terrain demos. These keep the
// original equations exposed directly for ports that already work in terms of
// NoV/NoL/NoH/LoH and linear roughness.
// Written as explicit multiplies rather than `pow(x, 5)` for the derivative's
// sake. Autodiff of `pow(x, y)` uses the general rule (`pow*y/x` and
// `pow*log(x)`), which divides by x and takes log(x) -- both NaN at x = 0. Here
// x is `1 - VoH`, which is exactly 0 at head-on incidence, so the pow form would
// produce NaN gradients. The multiply chain differentiates to a finite 5*x^4
// everywhere (and costs 3 muls instead of a transcendental on the value path).
[Differentiable]
public float pow5(float x) {
    let x2 = x * x;
    return x2 * x2 * x;
}

[Differentiable]
public float ggxDistributionLinearRoughness(float linearRoughness, float noH) {
    let oneMinusNoH2 = 1.0 - noH * noH;
    let a = noH * linearRoughness;
    let k = linearRoughness / (oneMinusNoH2 + a * a);
    return k * k * (1.0 / PI);
}

[Differentiable]
public float smithGGXCorrelatedVisibility(float linearRoughness, float noV, float noL) {
    let a2 = linearRoughness * linearRoughness;
    let ggxV = noL * sqrt((noV - a2 * noV) * noV + a2);
    let ggxL = noV * sqrt((noL - a2 * noL) * noL + a2);
    return 0.5 / (ggxV + ggxL);
}

[Differentiable]
public float3 fresnelSchlickUnclamped(float3 f0, float voH) {
    return f0 + (float3(1.0) - f0) * pow5(1.0 - voH);
}

[Differentiable]
public float fresnelSchlickScalar(float f0, float f90, float voH) {
    return f0 + (f90 - f0) * pow5(1.0 - voH);
}

[Differentiable]
public float burleyDiffuse(float linearRoughness, float noV, float noL, float loH) {
    let f90 = 0.5 + 2.0 * linearRoughness * loH * loH;
    let lightScatter = fresnelSchlickScalar(1.0, f90, noL);
    let viewScatter = fresnelSchlickScalar(1.0, f90, noV);
    return lightScatter * viewScatter * (1.0 / PI);
}

[Differentiable]
public float lambertBRDF() {
    return 1.0 / PI;
}

[Differentiable]
public float3 shadeBurleyGGX(
    float3 diffuse,
    float3 f0,
    float smoothness,
    float3 n,
    float3 v,
    float3 l,
    float3 lightColor
) {
    let h = normalize(v + l);
    let noV = abs(dot(n, v)) + 1e-5;
    let noL = saturate(dot(n, l));
    let noH = saturate(dot(n, h));
    let loH = saturate(dot(l, h));

    let roughness = 1.0 - smoothness;
    let linearRoughness = roughness * roughness;
    let D = ggxDistributionLinearRoughness(linearRoughness, noH);
    let V = smithGGXCorrelatedVisibility(linearRoughness, noV, noL);
    let F = fresnelSchlickUnclamped(f0, loH);
    let Fr = (D * V) * F;
    let Fd = diffuse * burleyDiffuse(linearRoughness, noV, noL, loH);

    return (Fd + Fr) * lightColor * noL;
}

// ─── 21. Hashes ────────────────────────────────────────────────────────────
// PCG-based, stable across runs and platforms. The integer hashes are
// internal — call sites use the float  wrappers below.

uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

uint2 pcgHash2(uint2 v) {
    uint2 r = v * uint2(1664525u, 1013904223u) + uint2(1013904223u, 1664525u);
    r.x += r.y * 1664525u;
    r.y += r.x * 1664525u;
    r ^= r >> 16u;
    r.x += r.y * 1664525u;
    r.y += r.x * 1664525u;
    r ^= r >> 16u;
    return r;
}

uint3 pcgHash3(uint3 v) {
    uint3 r = v * 1664525u + 1013904223u;
    r.x += r.y * r.z;
    r.y += r.z * r.x;
    r.z += r.x * r.y;
    r ^= r >> 16u;
    r.x += r.y * r.z;
    r.y += r.z * r.x;
    r.z += r.x * r.y;
    return r;
}

// Float wrappers — each output uniform in [0, 1). Uses the top 24 bits so the
// float conversion is exact; float(uint) of all 32 bits can round up to 1.0.
static const float HASH24_NORM = 1.0 / 16777216.0;

public float hash11(float x)    { return float(pcgHash(asuint(x)) >> 8u) * HASH24_NORM; }
public float hash21(float2 p)   { return float(pcgHash2(asuint(p)).x >> 8u) * HASH24_NORM; }
public float hash31(float3 p)   { return float(pcgHash3(asuint(p)).x >> 8u) * HASH24_NORM; }

public float2 hash22(float2 p)  { return float2(pcgHash2(asuint(p)) >> 8u)    * HASH24_NORM; }
public float2 hash32(float3 p)  { return float2(pcgHash3(asuint(p)).xy >> 8u) * HASH24_NORM; }
public float3 hash33(float3 p)  { return float3(pcgHash3(asuint(p)) >> 8u)    * HASH24_NORM; }

// ─── 22. Noise ─────────────────────────────────────────────────────────────
// All noise functions are [Differentiable]. Internally they `no_diff()` the
// non-smooth bits — `floor()` for cell indexing, `hash*` for lattice values
// — so autodiff treats them as constants and flows through the smooth
// interpolation between cell corners. Same trick as the path extrusion in §26.

// Ken Perlin's improved fade — C2-continuous, unlike Slang's `smoothstep` (C1).
[Differentiable]
public float fade5(float t) {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}
[Differentiable]
public float2 fade5(float2 t) { return float2(fade5(t.x), fade5(t.y)); }
[Differentiable]
public float3 fade5(float3 t) { return float3(fade5(t.x), fade5(t.y), fade5(t.z)); }

// Value noise: hash at integer lattice points, smooth-blend across the cell.
[Differentiable]
public float valueNoise2(float2 p) {
    let i = no_diff(floor(p));
    let f = p - i;
    let u = fade5(f);
    let a = no_diff(hash21(i + float2(0, 0)));
    let b = no_diff(hash21(i + float2(1, 0)));
    let c = no_diff(hash21(i + float2(0, 1)));
    let d = no_diff(hash21(i + float2(1, 1)));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y) * 2.0 - 1.0;
}

[Differentiable]
public float valueNoise3(float3 p) {
    let i = no_diff(floor(p));
    let f = p - i;
    let u = fade5(f);
    let aaa = no_diff(hash31(i + float3(0,0,0))); let baa = no_diff(hash31(i + float3(1,0,0)));
    let aba = no_diff(hash31(i + float3(0,1,0))); let bba = no_diff(hash31(i + float3(1,1,0)));
    let aab = no_diff(hash31(i + float3(0,0,1))); let bab = no_diff(hash31(i + float3(1,0,1)));
    let abb = no_diff(hash31(i + float3(0,1,1))); let bbb = no_diff(hash31(i + float3(1,1,1)));
    let x00 = lerp(aaa, baa, u.x); let x10 = lerp(aba, bba, u.x);
    let x01 = lerp(aab, bab, u.x); let x11 = lerp(abb, bbb, u.x);
    let y0 = lerp(x00, x10, u.y); let y1 = lerp(x01, x11, u.y);
    return lerp(y0, y1, u.z) * 2.0 - 1.0;
}

// Random gradient on the unit circle / sphere from a hash. Internal helpers.
[Differentiable]
float2 gradHash2(no_diff float2 i) {
    let h = no_diff(hash21(i)) * TAU;
    return float2(cos(h), sin(h));
}
[Differentiable]
float3 gradHash3(no_diff float3 i) {
    let h = no_diff(hash33(i));
    let theta = h.x * TAU;
    let phi = acos(2.0 * h.y - 1.0);
    let s = sin(phi);
    return float3(s * cos(theta), s * sin(theta), cos(phi));
}

// Perlin gradient noise. Output roughly in [-1, 1] (normalised by √2).
[Differentiable]
public float perlin2(float2 p) {
    let i = no_diff(floor(p));
    let f = p - i;
    let u = fade5(f);
    let g00 = gradHash2(i + float2(0, 0));
    let g10 = gradHash2(i + float2(1, 0));
    let g01 = gradHash2(i + float2(0, 1));
    let g11 = gradHash2(i + float2(1, 1));
    let n00 = dot(g00, f - float2(0, 0));
    let n10 = dot(g10, f - float2(1, 0));
    let n01 = dot(g01, f - float2(0, 1));
    let n11 = dot(g11, f - float2(1, 1));
    return lerp(lerp(n00, n10, u.x), lerp(n01, n11, u.x), u.y) * SQRT2;
}

// Unlike `perlin2`, not normalised: output roughly in [-0.87, 0.87]
// (theoretical max √3/2). Multiply by 2/√3 ≈ 1.1547 if you need [-1, 1].
[Differentiable]
public float perlin3(float3 p) {
    let i = no_diff(floor(p));
    let f = p - i;
    let u = fade5(f);
    let g000 = gradHash3(i + float3(0,0,0)); let g100 = gradHash3(i + float3(1,0,0));
    let g010 = gradHash3(i + float3(0,1,0)); let g110 = gradHash3(i + float3(1,1,0));
    let g001 = gradHash3(i + float3(0,0,1)); let g101 = gradHash3(i + float3(1,0,1));
    let g011 = gradHash3(i + float3(0,1,1)); let g111 = gradHash3(i + float3(1,1,1));
    let n000 = dot(g000, f - float3(0,0,0)); let n100 = dot(g100, f - float3(1,0,0));
    let n010 = dot(g010, f - float3(0,1,0)); let n110 = dot(g110, f - float3(1,1,0));
    let n001 = dot(g001, f - float3(0,0,1)); let n101 = dot(g101, f - float3(1,0,1));
    let n011 = dot(g011, f - float3(0,1,1)); let n111 = dot(g111, f - float3(1,1,1));
    let x00 = lerp(n000, n100, u.x); let x10 = lerp(n010, n110, u.x);
    let x01 = lerp(n001, n101, u.x); let x11 = lerp(n011, n111, u.x);
    let y0 = lerp(x00, x10, u.y); let y1 = lerp(x01, x11, u.y);
    return lerp(y0, y1, u.z);
}

// Worley / cellular noise — distance to the nearest of one feature point per
// integer cell. Returns the F1 distance. The `min` propagates as a subgradient.
[Differentiable]
public float worley2(float2 p) {
    let i = no_diff(floor(p));
    let f = p - i;
    var minDist = 1e9;
    [ForceUnroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [ForceUnroll]
        for (int dx = -1; dx <= 1; ++dx) {
            let cell = no_diff(float2(dx, dy));
            let feat = cell + no_diff(hash22(i + cell));
            let v = feat - f;
            minDist = min(minDist, dot(v, v));
        }
    }
    return sqrt(minDist);
}

[Differentiable]
public float worley3(float3 p) {
    let i = no_diff(floor(p));
    let f = p - i;
    var minDist = 1e9;
    [ForceUnroll]
    for (int dz = -1; dz <= 1; ++dz) {
        [ForceUnroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [ForceUnroll]
            for (int dx = -1; dx <= 1; ++dx) {
                let cell = no_diff(float3(dx, dy, dz));
                let feat = cell + no_diff(hash33(i + cell));
                let v = feat - f;
                minDist = min(minDist, dot(v, v));
            }
        }
    }
    return sqrt(minDist);
}

// Fractional Brownian Motion. `OCTAVES` is a generic int — Slang specialises
// the loop to a known count, and `[ForceUnroll]` lets the optimiser unroll it.
// Typical values: 4–8 octaves, gain 0.5, lacunarity 2.0.
[Differentiable]
public float fbm2<let OCTAVES: int>(float2 p, no_diff float gain, no_diff float lacunarity) {
    var sum = 0.0;
    var amp = 0.5;
    var freq = 1.0;
    [ForceUnroll]
    for (int i = 0; i < OCTAVES; ++i) {
        sum += amp * perlin2(p * freq);
        amp *= gain;
        freq *= lacunarity;
    }
    return sum;
}

[Differentiable]
public float fbm3<let OCTAVES: int>(float3 p, no_diff float gain, no_diff float lacunarity) {
    var sum = 0.0;
    var amp = 0.5;
    var freq = 1.0;
    [ForceUnroll]
    for (int i = 0; i < OCTAVES; ++i) {
        sum += amp * perlin3(p * freq);
        amp *= gain;
        freq *= lacunarity;
    }
    return sum;
}

// ─── 28. Phacelle Noise + Advanced Terrain Erosion Filter ──────────────────
// Rune Skovbo Johansen's "Fast and Gorgeous Erosion Filter" (MPL 2.0, 2025):
//   https://blog.runevision.com/2026/03/fast-and-gorgeous-erosion-filter.html
//   https://www.shadertoy.com/view/wXcfWn
// Ported from the burstable C# reference at
//   https://github.com/lpmitchell/AdvancedTerrainErosion
// and the GLSL Shadertoy. The algorithm tracks its own analytical slope by
// the chain rule (`d(cos)/dp = -sin * d(waveInput)/dp`), so `erosionFilter2`
// returns `(height, slope, magnitude)` directly — autodiff over the whole
// chain would just rederive the same gradient at much higher cost.
// `noised2`, `fractalNoised2`, and `phacelleNoise2` stay [Differentiable] so
// they remain composable in other autodiff pipelines.
//
// Licence: as a derivative of MPL-2.0-covered code, THIS FILE is licensed
// under the Mozilla Public License 2.0 (https://mozilla.org/MPL/2.0/). MPL 2.0
// applies per file, which is why the port lives in its own file rather than in
// noise.slang — the rest of the library is unencumbered by it.
//
// Deliberate deltas from the reference: zero gully slope normalises to +x
// (reference: zero vector), and epsilons are 1e-6 (reference: 1e-10).

// Branchless quadratic slow-start: 0.5*t²/s on [0, s], then t - 0.5*s. Matches
// the reference for t >= 0 (the only inputs the filter produces).
float erosionSmoothStart(float t, float smoothing) {
    let s = max(smoothing, 1e-6);
    let tc = clamp(t, 0.0, s);
    return 0.5 * tc * tc / s + max(t - s, 0.0);
}

// Clamped flipped square — smooth easing.
float erosionEaseOut(float t) {
    let v = 1.0 - saturate(t);
    return 1.0 - v * v;
}

// 1 - (1 - t)^power — mask falloff with a soft heel toward 1.
float erosionPowInv(float t, float power) {
    return 1.0 - pow(max(1.0 - saturate(t), 1e-6), power);
}

// iq's two-irrational hash from the Shadertoy reference, returning a vec2 in
// [-1, 1]². Used by `noised2` and `phacelleNoise2` instead of geom's PCG
// `hash22` so the output of the erosion stack stays byte-compatible with the
// published Shadertoy implementation. `perlin2`, `valueNoise2`, and friends
// continue to use the PCG `hash22`.
float2 iqHash22(float2 x) {
    let k = float2(0.3183099, 0.3678794);
    let xk = x * k + k.yx;
    return -1.0 + 2.0 * frac(16.0 * k * frac(xk.x * xk.y * (xk.x + xk.y)));
}

// iq-style gradient noise with explicit (smooth) derivatives.
//   .x  = value, roughly in [-1, 1]
//   .yz = analytical gradient of .x with respect to p
// Distinct from `perlin2` because the algorithm here needs the slope cheaply
// without paying for an autodiff pass per heightfield sample.
//   ref: https://www.shadertoy.com/view/XdXBRH
[Differentiable]
public float3 noised2(float2 p) {
    let i = no_diff(floor(p));
    let f = p - i;
    let u  = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    // iq-style hash (already in [-1, 1]) — kept on the Shadertoy lineage so
    // `noised2` matches the reference. PCG `hash22` is reserved for the
    // generic noise primitives.
    let ga = no_diff(iqHash22(i + float2(0, 0)));
    let gb = no_diff(iqHash22(i + float2(1, 0)));
    let gc = no_diff(iqHash22(i + float2(0, 1)));
    let gd = no_diff(iqHash22(i + float2(1, 1)));
    let va = dot(ga, f - float2(0, 0));
    let vb = dot(gb, f - float2(1, 0));
    let vc = dot(gc, f - float2(0, 1));
    let vd = dot(gd, f - float2(1, 1));
    let val = va + u.x * (vb - va) + u.y * (vc - va) + u.x * u.y * (va - vb - vc + vd);
    let der = ga + u.x * (gb - ga) + u.y * (gc - ga) + u.x * u.y * (ga - gb - gc + gd)
            + du * (u.yx * (va - vb - vc + vd) + float2(vb, vc) - va);
    return float3(val, der);
}

// FBM over `noised2`. `.yz` is the *manually tracked* gradient of `.x`,
// useful when the algorithm needs both quantities without an autodiff pass.
[Differentiable]
public float3 fractalNoised2<let OCTAVES: int>(
    float2 p, no_diff float freq, no_diff float lacunarity, no_diff float gain
) {
    var n  = float3(0.0);
    var nf = freq;
    var na = 1.0;
    [ForceUnroll]
    for (int i = 0; i < OCTAVES; ++i) {
        let oct = noised2(p * nf);
        n.x  += oct.x  * na;
        n.yz += oct.yz * (na * nf);
        na *= gain;
        nf *= lacunarity;
    }
    return n;
}

// Phacelle Noise — "phase + cell": cos/sin waves oriented along `normDir`,
// interpolated between 16 random per-cell pivots. Output:
//   .xy  = (cosNorm, sinNorm) — point on the unit circle (or shorter when the
//          surrounding cells disagree about phase, controlled by `normalization`)
//   .zw  = sideDir — multiply `sinNorm * sideDir` to get the cosine's slope
//          contribution per cell of horizontal travel.
//
// `normDir` must be (approximately) unit length. `freq` is cycles-per-cell —
// keep it near 1 to avoid grid-aligned artefacts.
[Differentiable]
public float4 phacelleNoise2(
    float2 p,
    float2 normDir,
    no_diff float freq,
    no_diff float offset,
    no_diff float normalization
) {
    let sideDir = float2(-normDir.y, normDir.x) * (freq * TAU);
    let phaseOffset = offset * TAU;

    let pInt  = no_diff(floor(p));
    let pFrac = p - pInt;

    var phaseDir = float2(0.0);
    var weightSum = 0.0;
    [ForceUnroll]
    for (int j = -1; j <= 2; ++j) {
        [ForceUnroll]
        for (int i = -1; i <= 2; ++i) {
            let gridOffset   = float2(float(i), float(j));
            let gridPoint    = pInt + gridOffset;
            // iq-style hash * 0.5 → [-0.5, 0.5]², same as Shadertoy.
            let randomOffset = no_diff(iqHash22(gridPoint)) * 0.5;
            let v   = pFrac - gridOffset - randomOffset;
            let sq  = dot(v, v);
            var w   = exp(-sq * 2.0);
            // Subtract a small bias so the falloff actually reaches 0 by
            // ~dist 1.5 — removes faint grid lines without distorting the
            // bulk of the interpolation. The value is the weight at that
            // distance: exp(-2 * 1.5^2) = exp(-4.5) ≈ 0.01111.
            w = max(0.0, w - 0.01111);
            weightSum += w;
            let waveInput = dot(v, sideDir) + phaseOffset;
            phaseDir += float2(cos(waveInput), sin(waveInput)) * w;
        }
    }

    let interpolated = phaseDir / max(weightSum, 1e-6);
    var mag = sqrt(dot(interpolated, interpolated) + 1e-12);
    // Below the threshold the result stays where it is; above, it's
    // normalised onto the unit circle so gully magnitudes stay consistent.
    mag = max(1.0 - normalization, mag);
    return float4(interpolated / mag, sideDir);
}

// Style parameters for `erosionFilter2`. POD.
//
// Field semantics (see the original blog post for the underlying intuition):
//   strength      — overall erosion magnitude
//   gullyWeight   — how strongly each octave's gully shape carves
//   detail        — combiMask falloff power (1 = linear, higher = crisper)
//   rounding.xyzw — (peak, valley, input, octave-falloff) rounding controls
//   onset.xyzw    — (combi, combi-octave, ridge, ridge-octave) onsets
//   assumedSlope  — (magnitude, mix). 0 = use real slope; 1 = use assumed.
//   scale         — global size of erosion features
//   cellScale     — phacelle cell size + per-cell stripe frequency
//   lacunarity    — freq multiplier per octave (typical 2.0)
//   gain          — amplitude multiplier per octave (typical 0.5)
//   normalization — [0,1]; phacelle magnitudes above (1 - this) get rescaled
public struct ErosionParams {
    public float  strength;
    public float  gullyWeight;
    public float  detail;
    public float4 rounding;
    public float4 onset;
    public float2 assumedSlope;
    public float  scale;
    public float  cellScale;
    public float  lacunarity;
    public float  gain;
    public float  normalization;

    public static ErosionParams defaults() {
        ErosionParams q;
        q.strength      = 0.55;
        q.gullyWeight   = 1.0;
        q.detail        = 1.5;
        q.rounding      = float4(0.5, 0.1, 1.0, 0.5);
        q.onset         = float4(1.25, 1.0, 1.5, 1.0);
        q.assumedSlope  = float2(0.6, 0.5);
        q.scale         = 1.0;
        q.cellScale     = 1.0;
        q.lacunarity    = 2.0;
        q.gain          = 0.5;
        q.normalization = 0.5;
        return q;
    }
}

// Eroded height + its analytical slope. The slope is what the inner loop
// tracks via `gully.yz = ph.y * ph.zw` — closed-form `d(cos)/dp` from the
// stripe-cosine chain rule. Use it directly to build surface normals
// (`(-slope.x, 1, -slope.y).normalize()`); skipping autodiff over the
// 16-cell × OCTAVES phacelle loop is a large speedup.
//
//   height    — eroded h(p)
//   slope     — (dh/dx, dh/dy) accumulated through the filter
//   magnitude — sum of per-octave strengths (matches the reference's `h.w`,
//               useful for the optional flatten-toward-mean offset)
//   ridgeMap  — a separate scalar field that is ~0 along creases/ridges and
//               grows toward ±1 elsewhere. Useful for drainage and tree masks.
public struct ErosionResult {
    public float  height;
    public float2 slope;
    public float  magnitude;
    public float  ridgeMap;
}

// The erosion filter. `heightAndSlope = (h, dh/dx, dh/dy)` comes from
// `fractalNoised2` (or any noise that hands back analytical derivatives).
// The slope input orients the per-cell stripe pattern; the output slope is
// the algorithm's tracked smooth gradient (mask-faded — *not* including the
// sharp combiMask transitions, which is what gives gully shading a clean
// look). Apply the chain rule for any pre-multiplier on `p` (e.g. if you do
// `terrainHeight(p) = filter(p * k, ...)`, the world-space slope is
// `result.slope * k`).
public ErosionResult erosionFilter2<let OCTAVES: int>(
    float2 p,
    float3 heightAndSlope,
    float fadeTargetIn,
    ErosionParams param
) {
    let strengthBase = param.strength * param.scale;
    let initialFreq  = 1.0 / (param.scale * max(param.cellScale, 1e-6));

    // Mask onset, parameterised on the pre-eroded altitude. Peaks (fadeTarget
    // near 1) and valleys (near -1) get different rounding — peaks crisp,
    // valleys soft, controlled by rounding.xy. `rounding.z` is a global
    // multiplier for the input-mask rounding only.
    let roundingForInput =
        lerp(param.rounding.y, param.rounding.x, saturate(fadeTargetIn + 0.5))
        * param.rounding.z;

    var hs       = heightAndSlope;
    let slopeLen = max(length(hs.yz), 1e-6);

    var combiMask = erosionEaseOut(
        erosionSmoothStart(slopeLen * param.onset.x,
                           roundingForInput * param.onset.x)
    );

    // Ridge mask + target track separately so the output `ridgeMap` ends up
    // ~0 along creases/ridges (high mask survives the multiplications) and
    // large in smooth interior regions (mask decays, target drifts).
    var ridgeMapCombiMask  = erosionEaseOut(slopeLen * param.onset.z);
    var ridgeMapFadeTarget = clamp(fadeTargetIn, -1.0, 1.0);

    // Mix the actual slope with an "assumed slope" magnitude so flat areas
    // still get a stable orientation. Scalar multiplier form keeps it cheap
    // and branchless.
    let invLen = 1.0 / slopeLen;
    let mix01  = param.assumedSlope.y;
    let gsScale = (1.0 - mix01) + mix01 * param.assumedSlope.x * invLen;
    var gullySlope = hs.yz * gsScale;

    var fadeTarget   = clamp(fadeTargetIn, -1.0, 1.0);
    var strength     = strengthBase;
    var freq         = initialFreq;
    var roundingMult = 1.0;
    var magnitude    = 0.0;

    [ForceUnroll]
    for (int o = 0; o < OCTAVES; ++o) {
        let nd = safeNormalize(gullySlope, float2(1.0, 0.0));
        var ph = phacelleNoise2(
            p * freq, nd, param.cellScale, 0.25, param.normalization
        );
        // The reference passes `freq` into the inner stripe computation by
        // pre-multiplying it onto sideDir. Negate so slopes point downhill.
        ph.zw *= -freq;

        let sloping = abs(ph.y);

        // Direction tracker: sign-of-sin keeps the steepest face of each
        // stripe carving in the same direction across the gully.
        gullySlope += sign(ph.y) * ph.zw * strength * param.gullyWeight;

        // Analytical slope of `gully.x = ph.x = cos(waveInput)`:
        // d(cos)/dp = -sin * d(waveInput)/dp, where d(waveInput)/dp = ph.zw
        // (after the *-freq pre-multiply). So `gully.yz = ph.y * ph.zw`.
        let gully = float3(ph.x, ph.y * ph.zw);
        let faded = lerp(
            float3(fadeTarget, 0.0, 0.0),
            gully * param.gullyWeight,
            combiMask
        );

        hs += faded * strength;
        magnitude += strength;
        fadeTarget = faded.x;

        let roundingForOctave =
            lerp(param.rounding.y, param.rounding.x, saturate(ph.x + 0.5))
            * roundingMult;
        let newMask = erosionEaseOut(
            erosionSmoothStart(sloping * param.onset.y,
                               roundingForOctave * param.onset.y)
        );
        combiMask = erosionPowInv(combiMask, param.detail) * newMask;

        // Ridge map tracks unfaded gully heights — `gully.x` not `faded.x`.
        ridgeMapFadeTarget = lerp(ridgeMapFadeTarget, gully.x, ridgeMapCombiMask);
        ridgeMapCombiMask *= erosionEaseOut(sloping * param.onset.w);

        strength     *= param.gain;
        freq         *= param.lacunarity;
        roundingMult *= param.rounding.w;
    }

    ErosionResult r;
    r.height    = hs.x;
    r.slope     = hs.yz;
    r.magnitude = magnitude;
    r.ridgeMap  = ridgeMapFadeTarget * (1.0 - ridgeMapCombiMask);
    return r;
}

// ─── 23. Color spaces ──────────────────────────────────────────────────────
// All `rgb` here is *linear-light* RGB unless otherwise noted. sRGB ↔ Linear
// helpers below convert the gamma-encoded display space to/from linear.

// Branchless RGB<->HSV (Sam Hocevar / lolengine, popularised by iq). The two
// `lerp`+`step` stages in `rgbToHsv` are a tiny sorting network that extracts
// the max/min channel without branching: the first orders (g, b), the second
// slots r into place, leaving q.x = max channel and min(q.w, q.y) = min. Hue
// then falls out of which channel won. `hsvToRgb` is the inverse -- fold the
// hue into three phase-shifted ramps and scale by saturation/value. Terse by
// design; edit with care.
// ref: https://lolengine.net/blog/2013/07/27/rgb-to-hsv-in-glsl
public float3 rgbToHsv(float3 c) {
    let pK = float4(0.0, -1.0/3.0, 2.0/3.0, -1.0);
    let p = lerp(float4(c.bg, pK.wz), float4(c.gb, pK.xy), step(c.b, c.g));
    let q = lerp(float4(p.xyw, c.r), float4(c.r, p.yzx), step(p.x, c.r));
    let d = q.x - min(q.w, q.y);
    let e = 1e-10;
    return float3(abs(q.z + (q.w - q.y) / (6.0 * d + e)), d / (q.x + e), q.x);
}

public float3 hsvToRgb(float3 c) {
    let pK = float3(1.0, 2.0/3.0, 1.0/3.0);
    let p = abs(frac(c.xxx + pK) * 6.0 - float3(3.0));
    return c.z * lerp(float3(1.0), saturate(p - float3(1.0)), c.y);
}

public float3 rgbToHsl(float3 c) {
    let cmax = max(max(c.r, c.g), c.b);
    let cmin = min(min(c.r, c.g), c.b);
    let l = (cmax + cmin) * 0.5;
    let d = cmax - cmin;
    if (d < 1e-10) return float3(0.0, 0.0, l);
    let s = d / (l < 0.5 ? (cmax + cmin) : (2.0 - cmax - cmin));
    var h = 0.0;
    if      (cmax == c.r) h = (c.g - c.b) / d + (c.g < c.b ? 6.0 : 0.0);
    else if (cmax == c.g) h = (c.b - c.r) / d + 2.0;
    else                  h = (c.r - c.g) / d + 4.0;
    return float3(h / 6.0, s, l);
}

float hueChannel(float p, float q, float t) {
    var x = t;
    if (x < 0.0) x += 1.0;
    if (x > 1.0) x -= 1.0;
    if (x < 1.0 / 6.0) return p + (q - p) * 6.0 * x;
    if (x < 0.5)       return q;
    if (x < 2.0 / 3.0) return p + (q - p) * (2.0 / 3.0 - x) * 6.0;
    return p;
}
public float3 hslToRgb(float3 c) {
    if (c.y < 1e-10) return float3(c.z);
    let q = c.z < 0.5 ? c.z * (1.0 + c.y) : c.z + c.y - c.z * c.y;
    let p = 2.0 * c.z - q;
    return float3(hueChannel(p, q, c.x + 1.0 / 3.0),
                  hueChannel(p, q, c.x),
                  hueChannel(p, q, c.x - 1.0 / 3.0));
}

// Oklab — a perceptually uniform colour space (Björn Ottosson 2020).
// https://bottosson.github.io/posts/oklab/. Better for gradients than HSV/HSL.
// Matrices transcribed from the reference; named so forward/inverse line up.
static const float3 OKLAB_M1_R0 = float3(0.4122214708, 0.5363325363, 0.0514459929);
static const float3 OKLAB_M1_R1 = float3(0.2119034982, 0.6806995451, 0.1073969566);
static const float3 OKLAB_M1_R2 = float3(0.0883024619, 0.2817188376, 0.6299787005);
static const float3 OKLAB_M2_R0 = float3(0.2104542553,  0.7936177850, -0.0040720468);
static const float3 OKLAB_M2_R1 = float3(1.9779984951, -2.4285922050,  0.4505937099);
static const float3 OKLAB_M2_R2 = float3(0.0259040371,  0.7827717662, -0.8086757660);
static const float3 OKLAB_M2_INV_R0 = float3(1.0,  0.3963377774,  0.2158037573);
static const float3 OKLAB_M2_INV_R1 = float3(1.0, -0.1055613458, -0.0638541728);
static const float3 OKLAB_M2_INV_R2 = float3(1.0, -0.0894841775, -1.2914855480);
static const float3 OKLAB_M1_INV_R0 = float3( 4.0767416621, -3.3077115913,  0.2309699292);
static const float3 OKLAB_M1_INV_R1 = float3(-1.2684380046,  2.6097574011, -0.3413193965);
static const float3 OKLAB_M1_INV_R2 = float3(-0.0041960863, -0.7034186147,  1.7076147010);

// AD-friendly signed cube root. Identity: `cbrt(x) = x * |x|^(-2/3)`.
// The `max(|x|, eps)` floor keeps the inverse-pow finite near zero; multiplying
// by x gives the correct value of 0 at x = 0.
// Avoids `sign(x) * pow(|x|, 1/3)`, whose AD derivative is NaN at x = 0
// (Slang's pow rule divides by x), which black LMS values hit exactly.
[Differentiable]
float signedCbrt(float x) {
    return x * pow(max(abs(x), 1e-20), -2.0 / 3.0);
}

[Differentiable]
public float3 linearToOklab(float3 c) {
    let lms = float3(dot(OKLAB_M1_R0, c), dot(OKLAB_M1_R1, c), dot(OKLAB_M1_R2, c));
    let lmsCbrt = float3(signedCbrt(lms.x), signedCbrt(lms.y), signedCbrt(lms.z));
    return float3(dot(OKLAB_M2_R0, lmsCbrt), dot(OKLAB_M2_R1, lmsCbrt), dot(OKLAB_M2_R2, lmsCbrt));
}

[Differentiable]
public float3 oklabToLinear(float3 c) {
    let lmsCbrt = float3(dot(OKLAB_M2_INV_R0, c), dot(OKLAB_M2_INV_R1, c), dot(OKLAB_M2_INV_R2, c));
    let lmsLin = float3(lmsCbrt.x * lmsCbrt.x * lmsCbrt.x,
                        lmsCbrt.y * lmsCbrt.y * lmsCbrt.y,
                        lmsCbrt.z * lmsCbrt.z * lmsCbrt.z);
    return float3(dot(OKLAB_M1_INV_R0, lmsLin),
                  dot(OKLAB_M1_INV_R1, lmsLin),
                  dot(OKLAB_M1_INV_R2, lmsLin));
}

// sRGB ↔ Linear (per-channel piecewise — the standard srgb gamma curve).
float srgbChannelToLinear(float c) {
    return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
}

float linearChannelToSrgb(float c) {
    return c <= 0.0031308 ? c * 12.92 : 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

public float3 srgbToLinear(float3 c) {
    return float3(srgbChannelToLinear(c.r), srgbChannelToLinear(c.g), srgbChannelToLinear(c.b));
}
public float3 linearToSrgb(float3 c) {
    return float3(linearChannelToSrgb(c.r), linearChannelToSrgb(c.g), linearChannelToSrgb(c.b));
}

// Standard luminance from linear-light RGB (Rec. 709 weights).
[Differentiable]
public float luminance(float3 linearRgb) {
    return dot(linearRgb, float3(0.2126, 0.7152, 0.0722));
}

// ─── 24. Tonemapping ───────────────────────────────────────────────────────
// All take linear HDR colour, return linear LDR colour ∈ [0, 1] (approximately;
// some operators slightly exceed). Apply gamma (linearToSrgb) afterwards if
// you're writing to an sRGB display.

[Differentiable]
public float3 reinhardTonemap(float3 c) {
    return c / (c + float3(1.0));
}

// Krzysztof Narkowicz's ACES filmic fit — 1 mad away from the full ACES.
[Differentiable]
public float3 acesTonemap(float3 x) {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

// Hejl-Burgess-Dawson filmic — has its own implicit gamma curve (do *not*
// apply linearToSrgb after this one).
[Differentiable]
public float3 filmicTonemap(float3 c) {
    // 0.004 is the black point: crush near-black to 0 before the curve so the
    // toe doesn't lift shadows. The 6.2 / 0.5 / 1.7 / 0.06 coefficients are
    // HBD's published fit (with baked-in sRGB gamma — see the note above).
    let x = max(float3(0.0), c - float3(0.004));
    return (x * (6.2 * x + 0.5)) / (x * (6.2 * x + 1.7) + 0.06);
}

// ─── 25. Minkowski-with-AABB elongation ────────────────────────────────────
// Closed-form Minkowski sum of any SDF with an axis-aligned box of half-extents
// `h`: transform the query point with `p - clamp(p, -h, h)`, then evaluate the
// underlying SDF at the result. iq's elongation trick. Sphere ⊕ segment-box
// gives a capsule; box ⊕ box gives a bigger box; etc.

[Differentiable]
public float2 opElongate2(float2 p, float2 halfExtents) {
    return p - clamp(p, -halfExtents, halfExtents);
}

[Differentiable]
public float3 opElongate3(float3 p, float3 halfExtents) {
    return p - clamp(p, -halfExtents, halfExtents);
}

public struct Elongated2<S: IShape2D> : IShape2D {
    public S inner;
    public float2 halfExtents;
    public __init(S s, float2 h) { inner = s; halfExtents = h; }
    [Differentiable] [NoDiffThis]
    public float distance(float2 p) { return inner.distance(opElongate2(p, halfExtents)); }
}
public Elongated2<S> elongated2<S: IShape2D>(S s, float2 halfExtents) {
    return Elongated2<S>(s, halfExtents);
}

public struct Elongated3<S: IShape3D> : IShape3D {
    public S inner;
    public float3 halfExtents;
    public __init(S s, float3 h) { inner = s; halfExtents = h; }
    [Differentiable] [NoDiffThis]
    public float distance(float3 p) { return inner.distance(opElongate3(p, halfExtents)); }
}
public Elongated3<S> elongated3<S: IShape3D>(S s, float3 halfExtents) {
    return Elongated3<S>(s, halfExtents);
}

// ─── 26. Path extrusion ────────────────────────────────────────────────────
// Sweep a 2D cross-section along a 3D path. Path types implement `IPath3D`,
// returning a `PathQuery` that gives (a) the 2D coord in the plane
// perpendicular to the path's tangent at the closest point, and (b) the
// signed distance from the path's parametric range (0 inside, > 0 outside).
//
// `PathQuery` is `IDifferentiable` and `query` is `[Differentiable]`, so
// `surfaceNormal3` / `gradient3` work correctly on `Extruded` shapes via
// autodiff — kinks at segment endpoints and between adjacent polyline
// segments propagate as subgradients (same idea as autodiff'ing a ReLU at
// zero). Path geometry (segment endpoints, upHints) is `no_diff` because
// it's constant per dispatch, not part of the per-pixel diff variable.

public struct PathQuery : IDifferentiable {
    public float2 perpCoords;
    public float alongDist;
}

public interface IPath3D {
    [Differentiable]
    PathQuery query(float3 p);
}

public struct LineSegment3D : IPath3D {
    public no_diff float3 a;
    public no_diff float3 b;
    public no_diff float3 upHint;       // for orienting the cross-section frame; need not be perpendicular to (b-a)
    public __init(float3 a_, float3 b_, float3 up_) { a = a_; b = b_; upHint = up_; }

    [Differentiable] [NoDiffThis]
    public PathQuery query(float3 p) {
        let ba = b - a;
        let baLenSq = dot(ba, ba);
        let pa = p - a;
        if (baLenSq <= 1e-20) {
            let f = no_diff(frameFromForwardUp(float3(0, 0, 1), upHint));
            PathQuery q;
            q.perpCoords = float2(dot(pa, f.right), dot(pa, f.up));
            q.alongDist = abs(dot(pa, f.forward));
            return q;
        }

        let baLen = sqrt(baLenSq);
        let t01 = dot(pa, ba) / baLenSq;
        let tCl = saturate(t01);
        let cp = a + ba * tCl;
        let perp = p - cp;
        let dir = ba / baLen;
        let f = no_diff(frameFromForwardUp(dir, upHint));
        PathQuery q;
        q.perpCoords = float2(dot(perp, f.right), dot(perp, f.up));
        q.alongDist = max(0.0, max(-t01 * baLen, (t01 - 1.0) * baLen));
        return q;
    }
}

public struct Polyline3D<let N: int> : IPath3D {
    public no_diff float3 points[N];
    public no_diff float3 upHint;

    [Differentiable] [NoDiffThis]
    public PathQuery query(float3 p) {
        var bestSq = 1.0e30;
        PathQuery best;
        best.perpCoords = float2(0);
        best.alongDist = 1e9;
        [ForceUnroll]
        for (int i = 0; i < N - 1; ++i) {
            LineSegment3D seg;
            seg.a = points[i];
            seg.b = points[i + 1];
            seg.upHint = upHint;
            let q = seg.query(p);
            // Nearest centreline segment wins; the section is not min'd across
            // segments, so wide non-circular sections can seam near joints.
            let sq = dot(q.perpCoords, q.perpCoords) + q.alongDist * q.alongDist;
            if (sq < bestSq) {
                bestSq = sq;
                best = q;
            }
        }
        return best;
    }
}

public struct Extruded<P: IPath3D, S: IShape2D> : IShape3D {
    public P path;
    public S section;
    public __init(P p_, S s_) { path = p_; section = s_; }

    [Differentiable] [NoDiffThis]
    public float distance(float3 p) {
        let q = path.query(p);
        let q2 = float2(section.distance(q.perpCoords), q.alongDist);
        return min(max(q2.x, q2.y), 0.0) + exactLength(max(q2, float2(0.0)));
    }
}

public Extruded<P, S> extruded<P: IPath3D, S: IShape2D>(P path, S section) {
    return Extruded<P, S>(path, section);
}

// ─── 27. Parametric curves (Newton + autodiff) ─────────────────────────────
// `ParametricCurve3D` solves closest-point-on-curve per pixel: bracket sampling,
// then Newton. t* gets its implicit-function derivative so the frame is exact.
// Tangents are finite differences: `__fwd_diff` on an interface-constrained
// generic's method crashes slangc (shader-slang/slang#11004).

public interface ICurve3D {
    [Differentiable]
    float3 eval(float t);
}

struct SectionAxes : IDifferentiable {
    float3 right;
    float3 up;
    float3 forward;
}

// frameFromForwardUp, but differentiable in `tan`.
[Differentiable]
SectionAxes sectionAxes(float3 tan, no_diff float3 upHint) {
    let degenerate = dot(tan, tan) <= 1e-20;
    let forward = normalize(degenerate ? float3(0, 0, 1) : tan);
    let rc = cross(forward, upHint);
    let parallel = dot(rc, rc) <= 1e-20;
    let fallback = no_diff(frameFromForward(forward));
    SectionAxes a;
    a.right = normalize(parallel ? fallback.right : rc);
    a.up = cross(a.right, forward);
    a.forward = forward;
    return a;
}

public struct ParametricCurve3D<C: ICurve3D, let SAMPLES: int = 16, let NEWTON_ITERS: int = 8> : IPath3D {
    public no_diff C curve;
    public no_diff float tMin;
    public no_diff float tMax;
    public no_diff float3 upHint;

    [Differentiable] [NoDiffThis]
    public PathQuery query(float3 p) {
        let pConst = detach(p);
        // FD step and endpoint tolerance, relative to the parameter span.
        let h = max(tMax - tMin, 1e-6) * 1e-4;

        var bestT = tMin;
        var bestSq = 1.0e30;
        [ForceUnroll]
        for (int i = 0; i < SAMPLES; ++i) {
            let tSample = lerp(tMin, tMax, float(i) / float(max(SAMPLES - 1, 1)));
            let pos = no_diff(curve.eval(tSample));
            let toP = pConst - pos;
            let sq = dot(toP, toP);
            if (sq < bestSq) { bestSq = sq; bestT = tSample; }
        }

        // Newton on g(t) = (c(t) - p)·c'(t); Gauss-Newton where g' <= 0.
        // One extra pass leaves step/denom at the final t for the implicit term.
        var t = bestT;
        var tanStar = float3(0.0);
        var denomStar = 1.0;
        [ForceUnroll]
        for (int i = 0; i <= NEWTON_ITERS; ++i) {
            let tPrev = max(tMin, t - h);
            let tNext = min(tMax, t + h);
            let leftSpan = t - tPrev;
            let rightSpan = tNext - t;
            let posPrev = no_diff(curve.eval(tPrev));
            let pos0 = no_diff(curve.eval(t));
            let posNext = no_diff(curve.eval(tNext));
            let tan = (posNext - posPrev) / max(tNext - tPrev, h);
            let accel = (leftSpan > 0.0 && rightSpan > 0.0)
                ? (posNext - 2.0 * pos0 + posPrev) / (leftSpan * rightSpan)
                : float3(0.0);
            let toP = pConst - pos0;
            let gnDenom = max(dot(tan, tan), 1e-9);
            let newtonDenom = dot(tan, tan) - dot(toP, accel);
            let denom = newtonDenom > 1e-6 ? newtonDenom : gnDenom;
            if (i < NEWTON_ITERS) {
                t = clamp(t + dot(toP, tan) / denom, tMin, tMax);
            } else {
                tanStar = tan;
                denomStar = denom;
            }
        }

        // dt*/dp = c'/g' at an interior optimum; 0 when clamped to an endpoint.
        let interior = t > tMin && t < tMax;
        let dtdp = interior ? tanStar / denomStar : float3(0.0);
        let tStar = detach(t) + dot(p - pConst, dtdp);

        let posStar = curve.eval(tStar);
        let tPrev = max(tMin, tStar - h);
        let tNext = min(tMax, tStar + h);
        let tan = (curve.eval(tNext) - curve.eval(tPrev)) / max(tNext - tPrev, h);
        let f = sectionAxes(tan, upHint);
        let perp = p - posStar;

        // Outward axial overshoot past a clamped endpoint; ~0 in the interior.
        let axial = dot(perp, f.forward);
        PathQuery q;
        q.perpCoords = float2(dot(perp, f.right), dot(perp, f.up));
        q.alongDist = t <= tMin + h
            ? max(0.0, -axial)
            : (t >= tMax - h ? max(0.0, axial) : 0.0);
        return q;
    }
}

public ParametricCurve3D<C, 16, 8> parametricCurve3D<C: ICurve3D>(
    C curve, float tMin, float tMax, float3 upHint
) {
    return parametricCurve3DN<C, 16, 8>(curve, tMin, tMax, upHint);
}

// Same, with explicit bracket-sample and Newton-iteration counts.
public ParametricCurve3D<C, SAMPLES, NEWTON_ITERS> parametricCurve3DN<C: ICurve3D, let SAMPLES: int, let NEWTON_ITERS: int>(
    C curve, float tMin, float tMax, float3 upHint
) {
    ParametricCurve3D<C, SAMPLES, NEWTON_ITERS> result;
    result.curve = curve;
    result.tMin = tMin;
    result.tMax = tMax;
    result.upHint = upHint;
    return result;
}

// ─── Sampled 2D grid fields ────────────────────────────────────────────────

public struct Grid2D {
    public int2 size;

    public __init(int2 s) { size = s; }
    public __init(int w, int h) { size = int2(w, h); }
}

public int2 gridClamp(Grid2D grid, int2 p) {
    return clamp(p, int2(0), grid.size - int2(1));
}

public int gridIndex(Grid2D grid, int2 p) {
    let q = gridClamp(grid, p);
    return q.y * grid.size.x + q.x;
}

// CHANNEL is a compile-time constant in [0, 3]; the vector subscript folds to
// the matching component with no runtime branch.
public float gridChannel<let CHANNEL: int>(float4 v) {
    return v[CHANNEL];
}

public float4 gridFetchClamped(StructuredBuffer<float4> data, Grid2D grid, int2 p) {
    return data[gridIndex(grid, p)];
}

public float4 gridSampleLinear(StructuredBuffer<float4> data, Grid2D grid, float2 uv) {
    let p = saturate(uv) * float2(grid.size - int2(1));
    let i0 = int2(floor(p));
    let i1 = min(i0 + int2(1), grid.size - int2(1));
    let b = frac(p);

    let aa = gridFetchClamped(data, grid, i0);
    let ba = gridFetchClamped(data, grid, int2(i1.x, i0.y));
    let ab = gridFetchClamped(data, grid, int2(i0.x, i1.y));
    let bb = gridFetchClamped(data, grid, i1);
    return lerp(lerp(aa, ba, b.x), lerp(ab, bb, b.x), b.y);
}

public float catmullRom(float p0, float p1, float p2, float p3, float t) {
    let t2 = t * t;
    let t3 = t2 * t;
    return 0.5 * (
        2.0 * p1
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    );
}

public float gridSampleCubicChannel<let CHANNEL: int>(StructuredBuffer<float4> data, Grid2D grid, float2 uv) {
    let p = saturate(uv) * float2(grid.size - int2(1));
    let i = int2(floor(p));
    let b = frac(p);

    var row = float4(0.0);
    [ForceUnroll]
    for (int j = 0; j < 4; ++j) {
        let y = i.y + j - 1;
        let v0 = gridChannel<CHANNEL>(gridFetchClamped(data, grid, int2(i.x - 1, y)));
        let v1 = gridChannel<CHANNEL>(gridFetchClamped(data, grid, int2(i.x + 0, y)));
        let v2 = gridChannel<CHANNEL>(gridFetchClamped(data, grid, int2(i.x + 1, y)));
        let v3 = gridChannel<CHANNEL>(gridFetchClamped(data, grid, int2(i.x + 2, y)));
        row[j] = catmullRom(v0, v1, v2, v3, b.x);
    }

    return catmullRom(row.x, row.y, row.z, row.w, b.y);
}

public float gridSampleHeight<let CUBIC_HEIGHT: bool>(
    StructuredBuffer<float4> data,
    Grid2D grid,
    float2 uv
) {
    return CUBIC_HEIGHT ? gridSampleCubicChannel<0>(data, grid, uv) : gridSampleLinear(data, grid, uv).x;
}

public float3 gridHeightNormalForward<let CUBIC_HEIGHT: bool>(
    StructuredBuffer<float4> data,
    Grid2D grid,
    float2 uv,
    float2 uvStep
) {
    let h0 = gridSampleHeight<CUBIC_HEIGHT>(data, grid, uv);
    let h1 = gridSampleHeight<CUBIC_HEIGHT>(data, grid, uv + float2(uvStep.x, 0.0));
    let h2 = gridSampleHeight<CUBIC_HEIGHT>(data, grid, uv + float2(0.0, uvStep.y));
    let v1 = float3(uvStep.x, 0.0, h1 - h0);
    let v2 = float3(0.0, uvStep.y, h2 - h0);
    return normalize(cross(v1, v2)).xzy;
}

// ─── demo ───

// Port of "Advanced Terrain Erosion Filter" by Rune Skovbo Johansen
//   https://blog.runevision.com/2026/03/fast-and-gorgeous-erosion-filter.html
//   https://www.shadertoy.com/view/wXcfWn  (Common + Buffer A/B + Image)
// Shadertoy buffers collapsed into a single Slang compute pass:
//   - Buffer A's procedural FBM heightmap and animated erosion parameters
//     are evaluated on demand.
//   - The erosion filter uses geom's `erosionFilter2` directly.
//   - Buffer B's detail noise is evaluated inline.
//   - Raymarch + materials + atmosphere (Image) ported with the same camera,
//     erosion parameters, colours and atmosphere constants as the Shadertoy.

import playground;
import rendering;

[playground::TIME] uniform float time;

// ─── Camera ──────────────────────────────────────────────────────────────
static const float3 CAMERA_LOOKAT    = float3(0.0, 0.40, 0.0);

// ─── Render ──────────────────────────────────────────────────────────────
static const float GRASS_HEIGHT     = 0.465;
static const float DRAINAGE_WIDTH   = 0.3;
static const float RAYMARCH_QUALITY = 2.0;
static const int   MARCH_SAMPLES    = 96;
static const float3 BOX_SIZE        = float3(0.5, 1.0, 0.5);

static const int M_GROUND = 0;
static const int M_STRATA = 1;
static const int M_WATER  = 2;

static const float3 CLIFF_COLOR       = float3(0.22, 0.20, 0.20);
static const float3 DIRT_COLOR        = float3(0.60, 0.50, 0.40);
static const float3 TREE_COLOR        = float3(0.12, 0.26, 0.10);
static const float3 GRASS_COLOR1      = float3(0.15, 0.30, 0.10);
static const float3 GRASS_COLOR2      = float3(0.40, 0.50, 0.20);
static const float3 SAND_COLOR        = float3(0.80, 0.70, 0.60);
static const float3 WATER_COLOR       = float3(0.00, 0.05, 0.10);
static const float3 WATER_SHORE_COLOR = float3(0.00, 0.25, 0.25);
static const float3 SUN_COLOR         = float3(1.00, 0.98, 0.95) * 2.0;
static const float3 AMBIENT_COLOR     = float3(0.30, 0.50, 0.70) * 0.1;

static const float3 C_RAYLEIGH = float3(5.802, 13.558, 33.100) * 1e-6;
static const float3 C_MIE      = float3(3.996,  3.996,  3.996) * 1e-6;


float animLoHi(float current, float lo, float hi, float t) {
    let og = current;
    current = lerp(current, lo, smoothstep(0.0, 1.0, t));
    current = lerp(current, hi, smoothstep(0.0, 1.0, t - 2.0));
    return lerp(current, og, smoothstep(0.0, 1.0, t - 4.0));
}

float animWaveTo(float current, float target, float t) {
    let tc = clamp(t, 0.0, 1.0);
    return lerp(current, target, 0.5 - 0.5 * cos(3.0 * tc * PI));
}

bool lowAngle(float t) { return fmod(t, 240.0) >= 120.0; }
float cameraDist(float t) { return lowAngle(t) ? 1.5 : 3.25; }
float cameraFov(float t) { return lowAngle(t) ? 20.0 : 11.0; }
float cameraAngle(float t) { return lowAngle(t) ? 0.25 : -0.45; }
float cameraElevation(float t) { return lowAngle(t) ? -0.35 : -0.43; }
float timeCamSpin(float t) { return lowAngle(t) ? 0.0 : 1.0 / 60.0; }

float waterHeightAt(float t) {
    let w = fmod(t, 120.0);
    return 0.36 + 0.1 * (smoothstep(54.0, 60.0, w) - smoothstep(114.0, 120.0, w));
}

float2 timeScrollOffset(float t) {
    let a = t / 60.0 * 2.0 * PI;
    return float2(cos(a) * 2.0, -sin(a) * 0.1);
}

float2 timeScrollOffsetInt(float t, float2 bufferSize) {
    return round(timeScrollOffset(t) * bufferSize) / bufferSize;
}

float2 timeScrollOffsetFrac(float t, float2 bufferSize) {
    return timeScrollOffset(t) - timeScrollOffsetInt(t, bufferSize);
}

float quantizePacked01(float v) {
    return floor(saturate(v) * 255.0) / 255.0;
}

float3 baseHeightAndSlope(float2 uv) {
    static const float HEIGHT_FREQUENCY = 3.0;
    static const float HEIGHT_AMP = 0.125;
    static const float HEIGHT_LACUNARITY = 2.0;
    static const float HEIGHT_GAIN = 0.1;

    let n = fractalNoised2<3>(uv, HEIGHT_FREQUENCY, HEIGHT_LACUNARITY, HEIGHT_GAIN)
          * HEIGHT_AMP * float3(1.0, 1.0, 1.0);
    return n * 0.5 + float3(0.5, 0.0, 0.0);
}

float baseFadeTarget(float2 uv) {
    static const float HEIGHT_AMP = 0.125;
    let n = fractalNoised2<3>(uv, 3.0, 2.0, 0.1) * HEIGHT_AMP;
    return clamp(n.x / (HEIGHT_AMP * 0.6), -1.0, 1.0);
}

// Mirrors Buffer C's FBM-of-`noised`: each octave is `noised(uv*f) * a` with
// no chain-rule `* f` factor on the gradient channels. That's mathematically
// wrong (the stored .yz isn't the true gradient of .x w.r.t. uv) but the
// Shadertoy reads `breakupTex.zy * 0.1` as a water ripple perturbation and
// the missing `*f` is what keeps that perturbation bounded.
float4 detailTexture(float2 uv) {
    var c = float3(0.0);
    var a = 0.5;
    var f = 2.0;
    [ForceUnroll]
    for (int i = 0; i < 8; ++i) {
        c += noised2(uv * f) * a;
        a *= 0.95;
        f *= 2.0;
    }
    return float4(c.x, c.y, c.z, 1.0);  // (val, dx, dy, 1)
}

struct TerrainSample {
    float height;
    float2 slope;
    float erosion;
    float ridgeMap;
    float trees;
};

ErosionResult sampleErosion(float2 uv, float t) {
    let animT = fmod(t * 0.5, 30.0);
    var erosionScale = 0.15;
    erosionScale = animLoHi(erosionScale, 0.08, 0.25, animT - 7.0);
    var erosionStrength = 0.22;
    erosionStrength = animLoHi(erosionStrength, 0.01, 0.10, animT - 1.0);
    var erosionDetail = 1.5;
    erosionDetail = animLoHi(erosionDetail, 3.0, 0.7, animT - 13.0);
    var ridgeRounding = 0.1;
    var creaseRounding = 0.0;
    creaseRounding = animWaveTo(creaseRounding, 1.0, animT - 19.0);
    ridgeRounding = animWaveTo(ridgeRounding, 1.0, animT - 21.0);
    creaseRounding = animWaveTo(creaseRounding, 0.0, animT - 23.0);
    ridgeRounding = animWaveTo(ridgeRounding, 0.1, animT - 25.0);

    let n = baseHeightAndSlope(uv);
    let fadeTarget = baseFadeTarget(uv);
    var prm = ErosionParams::defaults();
    prm.strength      = erosionStrength;
    prm.gullyWeight   = 0.5;
    prm.detail        = erosionDetail;
    prm.rounding      = float4(ridgeRounding, creaseRounding, 0.1, 2.0);
    prm.onset         = float4(1.25, 1.25, 2.8, 1.5);
    prm.assumedSlope  = float2(0.7, 1.0);
    prm.scale         = erosionScale;
    prm.cellScale     = 0.7;
    prm.lacunarity    = 2.0;
    prm.gain          = 0.5;
    prm.normalization = 0.5;
    return erosionFilter2<5>(uv, n, fadeTarget, prm);
}

float treesAmount(float height, float normalY, float occlusion, float ridgeMap, float waterHeight) {
    return ((
        smoothstep(GRASS_HEIGHT + 0.05, GRASS_HEIGHT + 0.01, height + 0.01 + (occlusion - 0.8) * 0.05)
      * smoothstep(0.0, 0.4, occlusion)
      * smoothstep(0.95, 1.0, normalY)
      * smoothstep(-1.4, 0.0, ridgeMap)
      * smoothstep(waterHeight + 0.000, waterHeight + 0.007, height)
    ) - 0.5) / 0.6;
}

float treeNoise(float2 uv, float treesAmt) {
    let detail = noised2((uv + 0.5) * 200.0).x;
    return (1.0 - pow(detail * 0.5 + 0.5, 2.0) - 1.0 + 1.0 * treesAmt) * 1.5;
}

TerrainSample terrainSample(float2 uv, float t) {
    let r = sampleErosion(uv, t);
    let base = baseHeightAndSlope(uv);
    let erosion = (r.magnitude > 1e-6) ? ((r.height - base.x) / r.magnitude) : 0.0;
    let eroded = r.height + (-0.65 * r.magnitude);
    let deriv = r.slope;
    let normalY = 1.0 / sqrt(1.0 + dot(deriv, deriv));
    let treeAmt = treesAmount(eroded, normalY, erosion + 0.5, r.ridgeMap, waterHeightAt(t));
    let trees = treeNoise(uv, treeAmt);

    TerrainSample s;
    s.height = eroded + (trees > 0.0 ? trees / 300.0 : 0.0);
    s.slope = deriv;
    s.erosion = erosion;
    s.ridgeMap = r.ridgeMap;
    s.trees = trees;
    return s;
}

float mapHeight(float2 uv, float t, float2 bufferSize) {
    return terrainSample(uv + timeScrollOffsetInt(t, bufferSize), t).height;
}

struct MapData {
    float height;
    float3 normal;
    float erosion;
    float ridgeMap;
    float trees;
};

MapData map(float2 uv, float t, float2 bufferSize) {
    let s = terrainSample(uv + timeScrollOffsetInt(t, bufferSize), t);
    let h0 = s.height;
    let uv1 = uv + float2(1.0 / bufferSize.x, 0.0);
    let uv2 = uv + float2(0.0, 1.0 / bufferSize.y);
    let h1 = mapHeight(uv1, t, bufferSize);
    let h2 = mapHeight(uv2, t, bufferSize);
    let v1 = float3(uv1 - uv, h1 - h0);
    let v2 = float3(uv2 - uv, h2 - h0);

    MapData m;
    m.height = h0;
    m.normal = normalize(cross(v1, v2)).xzy;
    m.erosion = quantizePacked01(s.erosion * 0.5 + 0.5) * 2.0 - 1.0;
    m.ridgeMap = quantizePacked01(s.ridgeMap * 0.5 + 0.5);
    m.trees = quantizePacked01(s.trees * 0.5 + 0.5);
    return m;
}

struct MarchHit {
    float  t;
    float3 normal;
    int    material;
    float  softT;
};

float2 uvFromPos(float3 p, float t, float2 bufferSize) {
    let pixel = 1.0 / bufferSize;
    var uv = p.xz * (1.0 - pixel * 2.0) + float2(0.5);
    uv = clamp(uv, pixel, float2(1.0) - pixel);
    return uv + timeScrollOffsetFrac(t, bufferSize);
}

MarchHit march(float3 ro, float3 rd, float tNow, float2 bufferSize) {
    MarchHit hit;
    hit.t = -1.0;
    hit.material = M_GROUND;
    hit.softT = 9999.0;
    hit.normal = float3(0);

    float3 boxNormal;
    let box = rayBoxIntersection(ro, rd, BOX_SIZE, boxNormal);
    let tStart = max(0.0, box.x) + 1e-2;
    let tEnd   = box.y - 1e-2;
    if (box.y < 0.0) { return hit; }

    var stepSize = 0.0;
    var stepScale = 1.0 / RAYMARCH_QUALITY;
    var t = tStart;
    bool struck = false;

    for (int i = 0; i < MARCH_SAMPLES; ++i) {
        let pos = ro + rd * t;
        let h = mapHeight(uvFromPos(pos, tNow, bufferSize), tNow, bufferSize);
        let altitude = pos.y - h;
        hit.softT = max(0.0, min(hit.softT, altitude / max(t, 1e-6)));
        if (altitude < 0.0) {
            if (i < 1) {
                if (pos.y < 0.35) { hit.softT = 9999.0; return hit; }
                hit.normal = boxNormal;
                hit.material = M_STRATA;
                hit.t = t;
                struck = true;
                break;
            }
            stepScale *= 0.5;
            t -= stepSize * stepScale;
        } else {
            stepSize = abs(altitude) + min(1e-2, abs(altitude) * 0.01);
            t += stepSize * stepScale;
        }
        if (t > tEnd) { break; }
    }

    if (!struck) {
        if (t > tEnd) { hit.t = -1.0; }
        else { hit.t = t; struck = true; }
    }

    float3 waterNormal;
    let waterHeight = waterHeightAt(tNow);
    let waterBox = rayBoxIntersection(ro, rd, float3(BOX_SIZE.x, waterHeight, BOX_SIZE.z), waterNormal);
    if (waterBox.y > 0.0 && (waterBox.x < hit.t || hit.t < 0.0) && hit.material != M_STRATA) {
        hit.t = max(0.0, waterBox.x);
        hit.normal = waterNormal;
        hit.material = M_WATER;
    }
    return hit;
}

float3 skyColor(float3 rd, float3 sun) {
    let costh = dot(rd, sun);
    return AMBIENT_COLOR * PI * (1.0 - abs(costh) * 0.8);
}
float3 getReflection(float3 p, float3 r, float3 sun, float smoothness, float tNow, float2 bufferSize) {
    let refl = skyColor(r, sun) * 4.0;
    let h = march(p, r, tNow, bufferSize);
    return refl * (1.0 - exp(-h.softT * 10.0 * smoothness * smoothness));
}

[shader("compute")]
[numthreads(16, 16, 1)]
[playground::CALL::SIZE_OF("outputTexture")]
void imageMain(uint2 dispatchThreadID: SV_DispatchThreadID)
{
    let iRev = time * 2.0 * PI;
    let yaw = iRev * timeCamSpin(time) + cameraAngle(time) * 2.0 * PI;
    let rot = shadertoyCameraRotation(yaw, cameraElevation(time));
    let sun = normalize(float3(-1.0, 0.4, 0.05));

    drawPixel(dispatchThreadID, (int2 size) => {
        // Playground's drawPixel writes to a texture with (0,0) at the bottom
        // when displayed (OpenGL-style origin), so no y-flip here. The viewer
        // build has the opposite convention and flips explicitly.
        let resf = float2(float(size.x), float(size.y));
        let bufferSize = float2(min(min(resf.x, resf.y), 1080.0));
        let frag = float2(float(dispatchThreadID.x), float(dispatchThreadID.y));
        let rd = mul(rot, shadertoyCameraRay(cameraFov(time), resf, frag));
        let ro = CAMERA_LOOKAT + mul(rot, float3(0.0, 0.0, cameraDist(time)));

        let hit = march(ro, rd, time, bufferSize);
        let fogCol = 1.0 - exp(-skyColor(rd, sun) * 2.0);

        float3 color;
        if (hit.t < 0.0) {
            // Playground's dispatchThreadID.y = 0 is at the *bottom* of the
            // displayed image, so y/size is already in [0=bottom, 1=top]
            // — same as Shadertoy fragCoord.y.
            let uvY = float(dispatchThreadID.y) / resf.y;
            color = fogCol * (1.0 + pow(uvY, 3.0) * 3.0) * 0.5;
        } else {
            let pos = ro + rd * hit.t;
            var normal = hit.normal;
            let uv = uvFromPos(pos, time, bufferSize);
            let sampleUv = uv + timeScrollOffsetInt(time, bufferSize);
            let m = map(uv, time, bufferSize);
            let diff = pos.y - m.height;
            let drainage = saturate((1.0 - saturate(m.ridgeMap / DRAINAGE_WIDTH)) * 1.5);

            let breakupTex = detailTexture(sampleUv);
            let breakup = breakupTex.x;
            if (hit.material == M_WATER) {
                normal.xz += breakupTex.zy * 0.1;
                normal = normalize(normal);
            }

            float3 f0 = float3(0.04);
            var smoothness = 0.0;
            var occlusion = 1.0;
            var diffuseColor = float3(0.5);

            if (hit.material == M_GROUND) {
                normal = m.normal;
                occlusion = saturate(m.erosion + 0.5);
                diffuseColor = CLIFF_COLOR * smoothstep(0.4, 0.52, pos.y);
                diffuseColor = lerp(diffuseColor, DIRT_COLOR, smoothstep(0.6, 0.0, occlusion + breakup * 1.5));
                diffuseColor = lerp(diffuseColor, float3(1.0), smoothstep(0.53, 0.6, pos.y + breakup * 0.1));
                let waterHeight = waterHeightAt(time);
                diffuseColor = lerp(diffuseColor, SAND_COLOR,
                    smoothstep(waterHeight + 0.005, waterHeight, pos.y + breakup * 0.01));
                let grassMix = lerp(GRASS_COLOR1, GRASS_COLOR2,
                    smoothstep(0.4, 0.6, pos.y - m.erosion * 0.05 + breakup * 0.3));
                diffuseColor = lerp(diffuseColor, grassMix,
                    smoothstep(GRASS_HEIGHT + 0.05, GRASS_HEIGHT + 0.02, pos.y + 0.01 + (occlusion - 0.8) * 0.05 - breakup * 0.02)
                  * smoothstep(0.8, 1.0, 1.0 - (1.0 - normal.y) * (1.0 - m.trees) + breakup * 0.1));
                diffuseColor = lerp(diffuseColor, TREE_COLOR * pow(m.trees, 8.0), saturate(m.trees * 2.2 - 0.8) * 0.6);
                diffuseColor *= 1.0 + breakup * 0.5;
                diffuseColor = lerp(diffuseColor, float3(1.0), drainage);
            } else if (hit.material == M_STRATA) {
                let strata = smoothstep(float3(0.0), float3(1.0), cos(diff * float3(130.0, 190.0, 250.0)));
                diffuseColor = float3(0.3);
                diffuseColor = lerp(diffuseColor, float3(0.50), strata.x);
                diffuseColor = lerp(diffuseColor, float3(0.55), strata.y);
                diffuseColor = lerp(diffuseColor, float3(0.60), strata.z);
                diffuseColor *= exp(diff * 10.0) * float3(1.0, 0.9, 0.7);
            } else {
                let shore = normal.y > 1e-2 ? exp(-diff * 60.0) : 0.0;
                let foam  = normal.y > 1e-2 ? smoothstep(0.005, 0.0, diff + breakup * 0.005) : 0.0;
                diffuseColor = lerp(WATER_COLOR, WATER_SHORE_COLOR, shore);
                diffuseColor = lerp(diffuseColor, float3(1.0), foam);
                smoothness = 0.95;
            }

            var shadow = 1.0;
            if (hit.material != M_STRATA) {
                let sh = march(pos + float3(0.0, 1.0, 0.0) * 1e-4, sun, time, bufferSize);
                shadow = 1.0 - exp(-sh.softT * 20.0);
            }

            color = diffuseColor * skyColor(normal, sun) * lambertBRDF();
            color *= occlusion;
            color += shadeBurleyGGX(diffuseColor, f0, smoothness, normal, -rd, sun, SUN_COLOR * shadow);
            color += diffuseColor * SUN_COLOR
                   * (dot(normal, sun * float3(1.0, -1.0, 1.0)) * 0.5 + 0.5)
                   * lambertBRDF() / PI;
            let r = reflect(rd, normal);
            color += getReflection(pos, r, sun, smoothness, time, bufferSize) * fresnelSchlickUnclamped(f0, dot(-rd, normal));
        }

        // Atmosphere (16-step in-scatter)
        float3 _normForBox;
        let boxAtm = rayBoxIntersection(ro, rd, BOX_SIZE, _normForBox);
        let costh = dot(rd, sun);
        let phaseR = phaseRayleigh(costh);
        let phaseM = phaseMie(costh, 0.6);
        var od = float2(0.0);
        var tsm = float3(1.0);
        var sct = float3(0.0);
        let rayLength = ((hit.t > 0.0 ? hit.t : boxAtm.y) - boxAtm.x);
        let astep = rayLength / 16.0;
        for (int i = 0; i < 16; ++i) {
            let p = ro + rd * (boxAtm.x + (float(i) + 0.5) * astep);
            var d = 1.0 - saturate(max(0.0, p.y - 0.35) / 0.2);
            if (p.y < 0.35) d = 0.0;
            let densityR = d * 1e5;
            let densityM = d * 1e5;
            od += astep * float2(densityR, densityM);
            tsm = exp(-(od.x * C_RAYLEIGH + od.y * C_MIE));
            sct += tsm * C_RAYLEIGH * phaseR * densityR * astep;
            sct += tsm * C_MIE      * phaseM * densityM * astep;
        }
        color = color * tsm + sct * 10.0;

        color = acesTonemap(color);
        color = pow(color, float3(1.0 / 2.2));
        return float4(color, 1.0);
    });
}
