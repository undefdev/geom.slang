implementing geom;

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

// `length` with an exact autodiff derivative. Slang's core-module `sqrt`
// derivative is floored (`0.5 / sqrt(max(1e-7, x))`), so the gradient of the
// builtin `length(v)` shrinks linearly toward 0 for |v| below ~3e-4 instead of
// staying unit length. In an SDF the vector handed to `length` usually has
// magnitude equal to the distance to the surface (`length(max(q, 0))` in a
// box, the folded edge offset in the hexagons), so every sphere-traced hit
// point (d < surfaceEpsilon) sits inside that band and the raw `gradient()`
// comes back under-scaled. `surfaceNormal` survives because it normalises;
// `gradient` does not. Same value as `length`; derivative v / |v|, and 0 at
// v = 0 (a valid subgradient, like `abs` at 0). Use it wherever the argument's
// magnitude is the distance being returned.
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
// be numerically stable. Deliberately not [Differentiable] — branches are fine
// for autodiff; the problem is the fallback. Below the threshold the result is
// an arbitrary constant with no meaningful derivative, so marking this would
// silently hand back a zero gradient there. Callers that need AD should
// normalise explicitly where the input is known to be non-degenerate.
public float2 safeNormalize(float2 v, float2 fallback) {
    let lenSq = dot(v, v);
    return lenSq > 1e-20 ? v * rsqrt(lenSq) : fallback;
}
public float3 safeNormalize(float3 v, float3 fallback) {
    let lenSq = dot(v, v);
    return lenSq > 1e-20 ? v * rsqrt(lenSq) : fallback;
}

// ─── 4. Angle / coord conversions ──────────────────────────────────────────

// Wraps an angle to [-π, π) — round-half-up maps +π to -π. Differentiable:
// the period index from `floor` is piecewise constant (hence `no_diff`), so
// the derivative is exactly 1 everywhere except at the wrap boundary, where
// autodiff pushes through a subgradient.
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
// (hg_sdf `pReflect` with offset 0 — hg_sdf's `pMirror` is the 1D
// `abs(p) - dist`). Points already on the +side are unchanged, so model a
// shape there and it appears reflected on the other side. `axisNormal` must be
// unit length. Differentiable — the `min` carries a subgradient at the fold.
[Differentiable]
public float2 mirror2d(float2 p, float2 axisNormal) {
    return p - 2.0 * min(dot(p, axisNormal), 0.0) * axisNormal;
}

// Result is centred on each cell (range [-period/2, period/2)). Pair with an
// SDF to tile it across the plane. Differentiable: the cell index from `floor`
// is piecewise constant (hence `no_diff`), so the Jacobian in `p` is the
// identity everywhere except on cell boundaries, where autodiff pushes through
// a subgradient — a tiled shape's `gradient()` is just the inner shape's.
[Differentiable]
public float2 repeat2d(float2 p, float2 period) {
    return p - period * no_diff(floor(p / period + 0.5));
}

