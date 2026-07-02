// Phase-5 demo: 3D ray-marched terrain. The heightfield comes from `fbm2<6>`
// in the XZ plane; wrapping it as an `IShape3D` lets us reuse the typed
// raymarcher. The classic terrain SDF `(p.y - height(p.xz))` isn't a true
// SDF (gradient norm > 1 on slopes), so we scale by ~0.6 to keep
// sphere-tracing stable on steep faces.

import playground;
import rendering;
import geom;

[playground::TIME] uniform float time;

[Differentiable]
float terrainHeight(float2 xz) {
    let drift = no_diff(float2(time * 0.04, time * 0.02));
    return 1.4 * fbm2<6>(xz * 0.18 + drift, 0.5, 2.0);
}

// Sphere-traceable terrain. `fbm2` is now [Differentiable] (it `no_diff`s the
// integer-lattice / hash bits internally), so `distance` flows through the
// chain cleanly and `surfaceNormal3` recovers the geometric normal via
// backward AD — no manual finite differences needed.
struct Terrain : IShape3D {
    [Differentiable] [NoDiffThis]
    float distance(float3 p) {
        return (p.y - terrainHeight(p.xz)) * 0.6;
    }
}

// Sun-lit altitude ramp — same Oklab stops as the 2D landscape demo, so the
// two read as the same world.
static const float3 ALT_DEEP_LAB  = float3( 0.4730082, -0.0087221, -0.1016927);
static const float3 ALT_GRASS_LAB = float3( 0.7683463, -0.0781248,  0.0777565);
static const float3 ALT_ROCK_LAB  = float3( 0.7727090,  0.0062739,  0.0448522);
static const float3 ALT_SNOW_LAB  = float3( 0.9840141,  0.0012746, -0.0043544);

float3 altitudeColor(float h) {
    let t = saturate(remap(h, -1.4, 1.4, 0.0, 1.0));
    var lab = ALT_DEEP_LAB;
    if      (t < 0.35) lab = lerp(ALT_DEEP_LAB,  ALT_GRASS_LAB, smoothstep(0.20, 0.35, t));
    else if (t < 0.65) lab = lerp(ALT_GRASS_LAB, ALT_ROCK_LAB,  smoothstep(0.35, 0.65, t));
    else               lab = lerp(ALT_ROCK_LAB,  ALT_SNOW_LAB,  smoothstep(0.65, 0.85, t));
    return oklabToLinear(lab);
}

// Two-band sky gradient — warm at the horizon, cool overhead.
// Values are linear-light, deliberately on the dim side so Reinhard + sRGB
// on the back end don't push the result toward a washed-out look.
float3 skyColor(float3 dir) {
    let horizon = float3(0.55, 0.50, 0.42);
    let zenith  = float3(0.18, 0.28, 0.50);
    let t = saturate(0.5 * dir.y + 0.5);
    return lerp(horizon, zenith, smoothstep(0.0, 0.6, t));
}

[shader("compute")]
[numthreads(16, 16, 1)]
[playground::CALL::SIZE_OF("outputTexture")]
void imageMain(uint2 dispatchThreadID: SV_DispatchThreadID)
{
    Terrain terrain;

    // Slowly orbiting camera, just above the snow line.
    let camAngle = time * 0.08;
    let camR = 4.5;
    let eye = float3(camR * cos(camAngle), 1.6, camR * sin(camAngle));
    let target = float3(0.0, 0.5, 0.0);
    let worldUp = float3(0.0, 1.0, 0.0);
    let fovY = radians(55.0);

    let sunDir = normalize(float3(0.55, 0.6, 0.55));

    drawPixel(dispatchThreadID, (int2 size) => {
        let pp = float2(dispatchThreadID) - float2(size) * 0.5;
        let aspect = float(size.x) / float(size.y);
        // No y-flip: the playground's `drawPixel` writes to a texture whose
        // (0, 0) is top-left, and we want top-of-screen to look upward in
        // world space — so larger dispatchThreadID.y maps to lower world-up.
        let uv = float2(pp.x, pp.y) / float(size.y) * 2.0;

        let cam = buildCameraBasis(eye, target, worldUp, fovY, aspect);
        let ray = cameraRayFrom(cam, uv);
        let hit = raymarch3(terrain, ray, 192, 60.0, 1e-3);

        if (!hit.hit) {
            return float4(linearToSrgb(reinhardTonemap(skyColor(ray.direction))), 1.0);
        }

        let n = hit.normal;

        // Slope-aware albedo: steep faces darken toward rock regardless of
        // altitude, so peaks read as a mix of rock and snow rather than pure
        // snow on every face.
        let altCol = altitudeColor(hit.position.y);
        let slope = 1.0 - n.y;
        let rockCol = oklabToLinear(ALT_ROCK_LAB);
        let albedo = lerp(altCol, rockCol, smoothstep(0.35, 0.75, slope));

        let lambert = saturate(dot(n, sunDir));
        let ambient = skyColor(n) * 0.18;
        let direct = albedo * (float3(1.05, 1.00, 0.85) * lambert + ambient);

        // Lighter atmospheric fog so the geometry stays legible.
        let fog = saturate(hit.t / 35.0);
        var color = lerp(direct, skyColor(ray.direction), fog * fog * 0.6);

        color = linearToSrgb(reinhardTonemap(color));
        return float4(color, 1.0);
    });
}
