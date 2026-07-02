implementing geom;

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
            // 3D distance from p to this segment, squared.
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
        return min(max(q2.x, q2.y), 0.0) + length(max(q2, float2(0.0)));
    }
}

public Extruded<P, S> extruded<P: IPath3D, S: IShape2D>(P path, S section) {
    return Extruded<P, S>(path, section);
}

// ─── 27. Parametric curves (Newton + autodiff) ─────────────────────────────
// `ICurve3D` is a parametric curve `c : float -> float3`. Implementations mark
// `eval` as [Differentiable] so users define their curve in the natural form
// and we get tangents for free.
//
// `ParametricCurve3D<C>` is an `IPath3D` that solves closest-point-on-curve
// per pixel via two phases: (1) bracket sampling — evaluate `eval` at 16
// equispaced t values and pick the closest as the initial guess; (2) Newton
// iterations using finite-difference tangent + curvature to refine. After
// convergence, `t*` is `detach()`ed so the surrounding autodiff sees it as
// a constant — standard "implicit differentiation" trick from differentiable
// optimisation: at the optimum, ∂t*/∂p doesn't actually contribute to the
// SDF gradient, so detaching is mathematically correct.
//
// Slang note: we'd prefer `__fwd_diff(curve.eval)` for the tangent, but the
// compiler asserts (`paramCount == callArgCount`) when `__fwd_diff` is applied
// to a method on a generic param constrained to an interface — the bare call
// site triggers it; no enclosing loop or `[Differentiable]` context required.
// Finite differences keep the solve generic while still giving us the curvature
// term needed for stable Newton convergence.
// Tracked upstream: shader-slang/slang#11004 (OPEN, milestone Q2 2026). Fix is
// PR shader-slang/slang#11234 (still draft/unmerged as of 2026-05-29, so not in
// any release — latest is v2026.10). Note #10827 (`__func_extension`) is a
// different feature and does NOT fix this. Drop the workaround once #11234
// merges and ships in a release we build against.

public interface ICurve3D {
    [Differentiable]
    float3 eval(float t);
}

public struct ParametricCurve3D<C: ICurve3D> : IPath3D {
    public no_diff C curve;
    public no_diff float tMin;
    public no_diff float tMax;
    public no_diff float3 upHint;

    [Differentiable] [NoDiffThis]
    public PathQuery query(float3 p) {
        let pConst = detach(p);
        let dt = 1e-3;

        // Bracket: 16 equispaced samples in [tMin, tMax].
        var bestT = tMin;
        var bestSq = 1.0e30;
        [ForceUnroll]
        for (int i = 0; i < 16; ++i) {
            let tSample = lerp(tMin, tMax, float(i) / 15.0);
            let pos = no_diff(curve.eval(tSample));
            let toP = pConst - pos;
            let sq = dot(toP, toP);
            if (sq < bestSq) { bestSq = sq; bestT = tSample; }
        }

        // Newton refine: solve dot(c(t)-p, c'(t)) = 0. The curvature term in
        // the denominator is important; the older Gauss-Newton-only update can
        // leave a large axial residual, which turns the swept section into
        // false sheets during raymarching.
        var t = bestT;
        [ForceUnroll]
        for (int i = 0; i < 8; ++i) {
            let tPrev = max(tMin, t - dt);
            let tNext = min(tMax, t + dt);
            let span = max(tNext - tPrev, 1e-6);
            let leftSpan = t - tPrev;
            let rightSpan = tNext - t;
            let posPrev = no_diff(curve.eval(tPrev));
            let pos0 = no_diff(curve.eval(t));
            let posNext = no_diff(curve.eval(tNext));
            let tan = (posNext - posPrev) / span;
            let accel = (leftSpan > 0.0 && rightSpan > 0.0)
                ? (posNext - 2.0 * pos0 + posPrev) / max(leftSpan * rightSpan, 1e-9)
                : float3(0.0);
            let toP = pConst - pos0;
            let gnDenom = max(dot(tan, tan), 1e-9);
            let newtonDenom = dot(tan, tan) - dot(toP, accel);
            let denom = newtonDenom > 1e-6 ? newtonDenom : gnDenom;
            t = clamp(t + dot(toP, tan) / denom, tMin, tMax);
        }

        // Final differentiable eval at t* (treated as constant w.r.t. p).
        let tStar = detach(t);
        let posStar = curve.eval(tStar);
        let tPrev = max(tMin, tStar - dt);
        let tNext = min(tMax, tStar + dt);
        let tan = no_diff((curve.eval(tNext) - curve.eval(tPrev)) / max(tNext - tPrev, 1e-6));
        let perp = p - posStar;
        let f = no_diff(frameFromForwardUp(tan, upHint));
        let dir = f.forward;

        // alongDist: how far past the parametric endpoints we are. Newton was
        // clamped to [tMin, tMax], so `tStar - tMax`-style formulas always read
        // 0; instead detect boundary cases and take only the outward axial
        // component. At convergence inside the range, perp ⊥ dir (the
        // optimality condition), so axial ≈ 0 there.
        let axial = dot(perp, dir);
        PathQuery q;
        q.perpCoords = float2(dot(perp, f.right), dot(perp, f.up));
        q.alongDist = tStar <= tMin + 1e-3
            ? max(0.0, -axial)
            : (tStar >= tMax - 1e-3 ? max(0.0, axial) : 0.0);
        return q;
    }
}

public ParametricCurve3D<C> parametricCurve3D<C: ICurve3D>(
    C curve, no_diff float tMin, no_diff float tMax, no_diff float3 upHint
) {
    ParametricCurve3D<C> result;
    result.curve = curve;
    result.tMin = tMin;
    result.tMax = tMax;
    result.upHint = upHint;
    return result;
}
