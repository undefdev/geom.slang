implementing geom;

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
