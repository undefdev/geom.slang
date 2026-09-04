implementing geom;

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
// `fillSdf` / `strokeSdf` are not [Differentiable] — not because the maths
// isn't (it's a C1 polynomial ramp) but because Slang's core module registers
// no derivative for `smoothstep`, so marking them fails with E41022 on every
// version we support (2026.7.1–2026.10). `vizSdf` only uses saturate / lerp /
// select, which do have derivatives, so it is marked.

// Returned colour is premultiplied by alpha — composite over a background
// with `bg * (1.0 - fill.a) + fill.rgb`. (Don't un-premultiply with
// `fill.rgb / fill.a`: alpha is 0 over most of the screen → NaN.)
public float4 fillSdf(float d, float3 color, float aaWidth) {
    let alpha = 1.0 - smoothstep(-aaWidth * 0.5, aaWidth * 0.5, d);
    return float4(color * alpha, alpha);
}

public float4 strokeSdf(float d, float3 color, float halfThickness, float aaWidth) {
    let band = abs(d) - halfThickness;
    let alpha = 1.0 - smoothstep(-aaWidth * 0.5, aaWidth * 0.5, band);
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
