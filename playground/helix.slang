// Phase-7 demo: a helix extruded with a hex cross-section. The closest-point
// on the helix has no closed form, so `ParametricCurve3D<Helix>` solves it
// per pixel via bracketed Newton iterations. The helix is
// defined by its `eval(t)` parametric form — geom handles all the rest.

import playground;
import rendering;
import geom;

[playground::TIME] uniform float time;

struct Helix : ICurve3D {
    no_diff float radius;
    no_diff float pitch;
    [Differentiable] [NoDiffThis]
    float3 eval(float t) {
        return float3(radius * cos(t), pitch * t, radius * sin(t));
    }
}

[shader("compute")]
[numthreads(16, 16, 1)]
[playground::CALL::SIZE_OF("outputTexture")]
void imageMain(uint2 dispatchThreadID: SV_DispatchThreadID)
{
    Helix h;
    h.radius = 0.9;
    h.pitch = 0.22;
    // Range covers ~1.5 helix turns. Keep tMin/tMax static so the SDF doesn't
    // shift under the raymarcher mid-frame.
    let path = parametricCurve3D(h, -4.5, 4.5, float3(0, 1, 0));
    let scene = extruded(path, HexagonPointy(0.14));

    let camAngle = time * 0.1;
    let eye = float3(3.0 * cos(camAngle), 0.5, 3.0 * sin(camAngle));

    let keyDir = normalize(float3(0.5, 0.9, 0.4));
    let keyColor = float3(1.0, 0.95, 0.85) * 1.6;

    drawPixel(dispatchThreadID, (int2 size) => {
        let pp = float2(dispatchThreadID) - float2(size) * 0.5;
        let aspect = float(size.x) / float(size.y);
        let uv = float2(pp.x, pp.y) / float(size.y) * 2.0;
        let cam = buildCameraBasis(eye, float3(0, 0, 0), float3(0, 1, 0), radians(45.0), aspect);
        let ray = cameraRayFrom(cam, uv);
        let hit = raymarch3(scene, ray, 128, 30.0, 2e-3);

        if (!hit.hit) {
            let t = saturate(0.5 * ray.direction.y + 0.5);
            return float4(linearToSrgb(reinhardTonemap(lerp(float3(0.5, 0.45, 0.4),
                                                            float3(0.18, 0.28, 0.5), t))), 1.0);
        }

        let n = hit.normal;
        let v = -ray.direction;
        let albedo = float3(0.85, 0.45, 0.20);
        // Dielectric-leaning material — too metallic and the Fresnel takes over.
        let direct = pbrMetallicRoughness(n, v, keyDir, albedo, 0.15, 0.5) * keyColor;
        let ambient = float3(0.22, 0.25, 0.30) * albedo * 0.6;
        var color = direct + ambient;
        color = linearToSrgb(reinhardTonemap(color));
        return float4(color, 1.0);
    });
}
