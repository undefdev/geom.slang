// Phase-4 demo: PBR + quaternion-driven rotation on a raymarched scene.

import playground;
import rendering;
import geom;

[playground::TIME] uniform float time;

[shader("compute")]
[numthreads(16, 16, 1)]
[playground::CALL::SIZE_OF("outputTexture")]
void imageMain(uint2 dispatchThreadID: SV_DispatchThreadID)
{
    let qSpin = quatFromAxisAngle(normalize(float3(0.3, 1.0, 0.2)), time * 0.6);

    let scene = rotatedQ(
        smoothUnion3(
            smoothUnion3(
                translated3(Sphere(0.55), float3(0.0, 0.45, 0.0)),
                Box3D(float3(0.5, 0.4, 0.5)),
                0.18
            ),
            Torus(0.85, 0.18),
            0.12
        ),
        qSpin
    );

    let camAngle = time * 0.18;
    let eye = float3(3.5 * cos(camAngle), 1.1, 3.5 * sin(camAngle));

    let keyDir   = normalize(float3(0.6, 0.9, 0.4));
    let keyColor = float3(1.0, 0.95, 0.85) * 1.8;
    let skyTop   = float3(0.45, 0.55, 0.85);
    let skyHorz  = float3(0.85, 0.75, 0.65);
    let rimColor = float3(0.55, 0.75, 1.0);

    let albedo    = float3(0.92, 0.55, 0.18);
    let metallic  = 0.85;
    let roughness = 0.32;

    drawPixel(dispatchThreadID, (int2 size) => {
        let aspect = float(size.x) / float(size.y);
        let cam = buildCameraBasis(eye, float3(0), float3(0, 1, 0), radians(40.0), aspect);
        let pp = float2(dispatchThreadID) - float2(size) * 0.5;
        let uv = float2(pp.x, -pp.y) / float(size.y) * 2.0;

        let ray = cameraRayFrom(cam, uv);
        let hit = raymarch3(scene, ray, 96, 30.0, 1e-3);

        if (!hit.hit) {
            let t = saturate(0.5 * ray.direction.y + 0.5);
            return float4(lerp(skyHorz, skyTop, t), 1.0);
        }

        let n = hit.normal;
        let v = -ray.direction;
        let nv = saturate(dot(n, v));

        let direct = pbrMetallicRoughness(n, v, keyDir, albedo, metallic, roughness) * keyColor;

        let ambientT = saturate(0.5 * n.y + 0.5);
        let ambient = lerp(skyHorz, skyTop, ambientT) * albedo * (1.0 - metallic) * 0.4;

        // Rim glow: bright at silhouettes (small nv) via Fresnel directly.
        let rim = fresnelSchlick(float3(0.04), nv) * rimColor * 0.35;

        var color = direct + ambient + rim;

        let fog = saturate(hit.t / 12.0);
        color = lerp(color, skyHorz, fog * 0.25);

        color = linearToSrgb(reinhardTonemap(color));

        return float4(color, 1.0);
    });
}
