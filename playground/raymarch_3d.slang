// Phase-3 demo: a 3D ray-marched scene built entirely with typed combinators.
// Animated camera orbit around a smooth-blended composition of primitives.
//
// Built on `geom.slang`. Paste the bundled version from playground/dist/.

import playground;
import rendering;
import geom;

[playground::TIME] uniform float time;

[shader("compute")]
[numthreads(16, 16, 1)]
[playground::CALL::SIZE_OF("outputTexture")]
void imageMain(uint2 dispatchThreadID: SV_DispatchThreadID)
{
    // ─── Scene ─── built once per dispatch, monomorphised by Slang into a
    // single inlined function. The orbit timer drives the inner translation.
    let bob = 0.15 * sin(time * 1.3);
    let scene = smoothUnion3(
        smoothUnion3(
            translated3(Sphere(0.7), float3(0.0, 0.5 + bob, 0.0)),
            Box3D(float3(0.55, 0.45, 0.55)),
            0.18
        ),
        translated3(
            rotatedY(Torus(0.85, 0.18), time * 0.6),
            float3(0.0, -0.35, 0.0)
        ),
        0.12
    );

    // ─── Camera ─── orbiting around the origin.
    let camRadius = 3.5;
    let camAngle = time * 0.25;
    let eye = float3(camRadius * cos(camAngle), 1.2, camRadius * sin(camAngle));
    let target = float3(0.0, 0.0, 0.0);
    let worldUp = float3(0.0, 1.0, 0.0);
    let fovY = radians(45.0);

    // ─── Lights ───
    let keyLight = normalize(float3(0.8, 1.0, 0.5));     // direction toward light
    let keyColor = float3(1.0, 0.95, 0.85) * 1.4;
    let skyTop = float3(0.45, 0.55, 0.8);
    let skyBot = float3(0.85, 0.7, 0.6);

    drawPixel(dispatchThreadID, (int2 size) => {
        // Centred NDC, y-up. aspect = w/h.
        let pp = float2(dispatchThreadID) - float2(size) * 0.5;
        let aspect = float(size.x) / float(size.y);
        let uv = float2(pp.x, -pp.y) / float(size.y) * 2.0;

        let ray = cameraRay3(uv, eye, target, worldUp, fovY, aspect);
        let hit = raymarch3(scene, ray, 96, 30.0, 1e-3);

        if (!hit.hit) {
            // Sky gradient: blue overhead, warm at the horizon.
            let t = saturate(0.5 * ray.direction.y + 0.5);
            return float4(lerp(skyBot, skyTop, t), 1.0);
        }

        // Lambertian + a touch of ambient. View-space rim term picks out
        // silhouettes against the sky.
        let n = hit.normal;
        let lambert = saturate(dot(n, keyLight));
        let ambient = lerp(skyBot, skyTop, saturate(0.5 * n.y + 0.5)) * 0.35;
        let rim = pow(saturate(1.0 - dot(n, -ray.direction)), 3.0) * 0.4;

        // Surface tint shifts with normal direction so we can read the form.
        let albedo = lerp(float3(0.55, 0.40, 0.30), float3(0.85, 0.78, 0.65), saturate(n.y * 0.5 + 0.5));
        let lit = albedo * (keyColor * lambert + ambient) + rim * float3(0.85, 0.95, 1.0);

        // Cheap fog toward the far plane.
        let fog = saturate(hit.t / 12.0);
        let final = lerp(lit, lerp(skyBot, skyTop, 0.6), fog * 0.3);

        return float4(final, 1.0);
    });
}
