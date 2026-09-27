implementing geom;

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
