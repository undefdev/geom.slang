implementing geom;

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
