// Exercises edge cases that should stay finite: degenerate segments/capsules,
// parallel up hints, zero camera forward vectors, signed color inputs, and the
// hit-only raymarch path. This is still a shader compile test, but it keeps the
// robustness API surface type-checked.

import geom;

[shader("fragment")]
float4 fsRobustness(float4 pos : SV_Position) : SV_Target {
    let p2 = pos.xy * 0.0;
    let p3 = float3(p2, 0.0);

    let dSeg0 = sdSegment(p2, float2(1.0, 1.0), float2(1.0, 1.0));
    let dCap0 = sdCapsule(p3, float3(1.0, 0.0, 0.0), float3(1.0, 0.0, 0.0), 0.25);

    let fParallel = frameFromForwardUp(float3(0.0, 1.0, 0.0), float3(0.0, 2.0, 0.0));
    let fZero = frameFromForward(float3(0.0));
    let cam = buildCameraBasis(float3(0.0), float3(0.0), float3(0.0, 1.0, 0.0), radians(60.0), 1.0);

    LineSegment3D seg;
    seg.a = float3(0.0);
    seg.b = float3(0.0);
    seg.upHint = float3(0.0, 0.0, 1.0);
    let qSeg0 = seg.query(p3);

    struct ConstantCurve : ICurve3D {
        [Differentiable] [NoDiffThis]
        float3 eval(float t) { return float3(0.0, 0.0, 0.0); }
    }
    ConstantCurve curve;
    let path0 = parametricCurve3D(curve, 2.0, 2.0, float3(0.0, 0.0, 1.0));
    let qCurve0 = path0.query(p3);

    let srgbNeg = linearToSrgb(float3(-0.1, 0.0, 0.5));
    let linNeg = srgbToLinear(float3(-0.1, 0.0, 0.5));
    let labNeg = linearToOklab(float3(-0.2, 0.3, 0.1));

    let scene = Sphere(1.0);
    let ray = Ray3(float3(0.0, 0.0, 3.0), float3(0.0, 0.0, -1.0));
    let hitOnly = raymarchHit3(scene, ray, 16, 10.0, 1e-3);
    let hitWithNormal = withSurfaceNormal3(scene, hitOnly);
    let fixedHitOnly = raymarchFixedHit3<Sphere, 16>(scene, ray, 10.0, 1e-3);

    // A shape that overrides the default autodiff normal with an analytic one;
    // the override must be honoured through both method and free-function calls.
    struct AnalyticSphere : IShape3D {
        [Differentiable] [NoDiffThis]
        float distance(float3 p) { return length(p) - 1.0; }
        override float3 surfaceNormal(float3 p) { return normalize(p); }
    }
    AnalyticSphere aSphere;
    let nOverrideMethod = aSphere.surfaceNormal(float3(0.0, 0.0, 2.0));
    let nOverrideFree   = surfaceNormal3(aSphere, float3(0.0, 0.0, 2.0));
    let aHit            = aSphere.raymarch(ray);   // default-param method path

    let total = dSeg0 + dCap0
        + fParallel.right.x + fParallel.up.y + fZero.forward.z
        + cam.forward.z + cam.right.x
        + qSeg0.perpCoords.x + qSeg0.alongDist
        + qCurve0.perpCoords.y + qCurve0.alongDist
        + srgbNeg.x + linNeg.x + labNeg.x
        + hitOnly.t + hitWithNormal.normal.z + fixedHitOnly.t
        + nOverrideMethod.z + nOverrideFree.z + aHit.normal.z;

    return float4(total, total, total, 1.0);
}
