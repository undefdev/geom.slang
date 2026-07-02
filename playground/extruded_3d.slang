// Phase-6 demo: path extrusion + Minkowski-with-AABB elongation.
// Three shapes side by side, each showing one of the new primitives:
//   - left:   hex extruded along a 4-vertex polyline (a "Z" shape).
//   - centre: sphere ⊕ axis-aligned box (= a capsule, via Elongated3).
//   - right:  rounded-box extruded along a single segment (a swept slab).

import playground;
import rendering;
import geom;

[playground::TIME] uniform float time;

[shader("compute")]
[numthreads(16, 16, 1)]
[playground::CALL::SIZE_OF("outputTexture")]
void imageMain(uint2 dispatchThreadID: SV_DispatchThreadID)
{
    // ── Left blob: hex extruded along a polyline that wiggles in time.
    let bend = 0.4 * sin(time * 0.7);
    Polyline3D<4> poly;
    poly.points = {
        float3(-1.6, -0.6 + bend,  0.0),
        float3(-0.7,  0.5,        0.0),
        float3( 0.0, -0.4,        0.0),
        float3( 0.9,  0.6 - bend,  0.0)
    };
    poly.upHint = float3(0, 0, 1);
    let leftScene = extruded(poly, HexagonPointy(0.18));

    // ── Centre blob: sphere with horizontal AABB elongation = capsule.
    let stretch = 0.6 + 0.3 * sin(time * 0.5);
    let centerScene = elongated3(Sphere(0.35), float3(stretch, 0.0, 0.0));

    // ── Right blob: rounded square extruded along a tilted segment.
    LineSegment3D seg;
    seg.a = float3(0.0, -0.7, 0.0);
    seg.b = float3(0.0,  0.7, 0.0);
    seg.upHint = float3(1, 0, 0);
    let rightScene = extruded(seg, RoundBox(float2(0.18, 0.18), 0.06));

    // World layout: place each shape with translated3.
    let leftPlaced  = translated3(leftScene,  float3(-2.5, 0.0, 0.0));
    let centerPlaced = translated3(centerScene, float3( 0.0, 0.0, 0.0));
    let rightPlaced = translated3(rightScene, float3( 2.5, 0.0, 0.0));

    // Camera + lighting — same recipe as lit_3d.
    let camAngle = time * 0.15;
    let eye = float3(5.5 * sin(camAngle), 1.0, 5.5 * cos(camAngle));

    let keyDir = normalize(float3(0.5, 0.9, 0.4));
    let keyColor = float3(1.0, 0.95, 0.85) * 1.6;

    drawPixel(dispatchThreadID, (int2 size) => {
        let pp = float2(dispatchThreadID) - float2(size) * 0.5;
        let aspect = float(size.x) / float(size.y);
        let uv = float2(pp.x, pp.y) / float(size.y) * 2.0;
        let cam = buildCameraBasis(eye, float3(0), float3(0, 1, 0), radians(35.0), aspect);
        let ray = cameraRayFrom(cam, uv);

        // Pick which blob this pixel hits — we raymarch each separately so
        // we can pull per-shape albedo without writing a polymorphic scene.
        let hL = raymarchHit3(leftPlaced,   ray, 96, 30.0, 1e-3);
        let hC = raymarchHit3(centerPlaced, ray, 96, 30.0, 1e-3);
        let hR = raymarchHit3(rightPlaced,  ray, 96, 30.0, 1e-3);

        let bg = float3(0.06, 0.08, 0.11);
        let anyHit = hL.hit || hC.hit || hR.hit;
        if (!anyHit) return float4(bg, 1.0);

        // Closest hit wins.
        var best = hL;
        var bestShape = 0;
        var albedo = float3(0.85, 0.45, 0.30);    // warm orange for the polyline
        if (hC.hit && (!best.hit || hC.t < best.t)) { best = hC; bestShape = 1; albedo = float3(0.30, 0.65, 0.85); }
        if (hR.hit && (!best.hit || hR.t < best.t)) { best = hR; bestShape = 2; albedo = float3(0.55, 0.85, 0.45); }

        if      (bestShape == 0) best = withSurfaceNormal3(leftPlaced, best);
        else if (bestShape == 1) best = withSurfaceNormal3(centerPlaced, best);
        else                     best = withSurfaceNormal3(rightPlaced, best);

        let n = best.normal;
        let v = -ray.direction;
        let direct = pbrMetallicRoughness(n, v, keyDir, albedo, 0.15, 0.4) * keyColor;
        let ambient = float3(0.2, 0.22, 0.28) * albedo * 0.5;

        var color = direct + ambient;
        color = linearToSrgb(reinhardTonemap(color));
        return float4(color, 1.0);
    });
}
