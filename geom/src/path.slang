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
// Sweep a 2D cross-section along a 3D path. `IPath3D.query` returns the 2D
// coord in the normal plane and the signed distance to the end caps (< 0 between).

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
        // Signed: negative between the caps, so the tube interior is negative.
        q.alongDist = max(-t01 * baLen, (t01 - 1.0) * baLen);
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
            // Nearest centreline segment wins, so the field jumps near convex joints;
            // min `extruded` over the segments instead if you need it exact.
            let outside = max(q.alongDist, 0.0);
            let sq = dot(q.perpCoords, q.perpCoords) + outside * outside;
            if (sq < bestSq) {
                bestSq = sq;
                best = q;
            }
        }
        // The chosen segment's own signed cap distance: exact for that segment,
        // conservative inside near joints.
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
// Closest point per pixel by bracketing + Newton; t* carries its implicit derivative.
// FD tangents because `__fwd_diff` on a generic's method crashes (shader-slang/slang#11004).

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
        let h = max(tMax - tMin, 1e-6) * 1e-3;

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
            let denom = newtonDenom > 1e-3 * gnDenom ? newtonDenom : gnDenom;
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

        // Past a clamped endpoint: outward axial overshoot. Inside: minus the
        // distance to the nearer end-cap plane, a lower bound on the cap distance.
        let axial = dot(perp, f.forward);
        let c0 = no_diff(curve.eval(tMin));
        let c1 = no_diff(curve.eval(tMax));
        // Second-order one-sided tangents; a first-order one tilts the cap plane.
        let n0 = no_diff(safeNormalize(4.0 * curve.eval(tMin + h) - curve.eval(tMin + 2.0 * h) - 3.0 * c0, float3(0, 0, 1)));
        let n1 = no_diff(safeNormalize(3.0 * c1 - 4.0 * curve.eval(tMax - h) + curve.eval(tMax - 2.0 * h), float3(0, 0, 1)));
        let toEnds = min(abs(dot(p - c0, n0)), abs(dot(p - c1, n1)));
        PathQuery q;
        q.perpCoords = float2(dot(perp, f.right), dot(perp, f.up));
        q.alongDist = t <= tMin + h
            ? max(0.0, -axial)
            : (t >= tMax - h ? max(0.0, axial) : -toEnds);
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
