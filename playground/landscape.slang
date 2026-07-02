// Phase-5 demo: noise-driven heightfield rendered as colour + lit slopes.
// Top-down view of a procedural "landscape" — height is FBM2 of pixel coords,
// shading uses the gradient of that field for normal-style lighting, colour
// ramps along altitude in Oklab space for a perceptually-uniform gradient.

import playground;
import rendering;
import geom;

[playground::TIME] uniform float time;

// The height field. Used for both the colour ramp and the slope shading.
float heightField(float2 p) {
    let drift = float2(time * 0.05, time * 0.03);
    return 0.5 * fbm2<6>(p * 0.012 + drift, 0.5, 2.0) + 0.5;
}

// Forward difference reusing the centre sample. This demo shades a scalar
// height field directly, so finite differences avoid building a shape wrapper.
float2 heightGrad(float2 p, float h) {
    let eps = 1.5;
    let dx = heightField(p + float2(eps, 0)) - h;
    let dy = heightField(p + float2(0, eps)) - h;
    return float2(dx, dy) / eps;
}

// Altitude colour ramp — Oklab gives a perceptually uniform deep→snow gradient.
// Stops are precomputed: Slang inlines `linearToOklab` rather than folding it
// at compile time (the `pow(x, 1/3)` blocks the optimiser), so feeding it RGB
// constants would still cost a cube root per pixel per stop.
static const float3 ALT_DEEP_LAB  = float3( 0.4730082, -0.0087221, -0.1016927);
static const float3 ALT_GRASS_LAB = float3( 0.7683463, -0.0781248,  0.0777565);
static const float3 ALT_ROCK_LAB  = float3( 0.7727090,  0.0062739,  0.0448522);
static const float3 ALT_SNOW_LAB  = float3( 0.9840141,  0.0012746, -0.0043544);

float3 altitudeColor(float h) {
    var lab = ALT_DEEP_LAB;
    if      (h < 0.35) lab = lerp(ALT_DEEP_LAB,  ALT_GRASS_LAB, smoothstep(0.20, 0.35, h));
    else if (h < 0.65) lab = lerp(ALT_GRASS_LAB, ALT_ROCK_LAB,  smoothstep(0.35, 0.65, h));
    else               lab = lerp(ALT_ROCK_LAB,  ALT_SNOW_LAB,  smoothstep(0.65, 0.85, h));
    return oklabToLinear(lab);
}

[shader("compute")]
[numthreads(16, 16, 1)]
[playground::CALL::SIZE_OF("outputTexture")]
void imageMain(uint2 dispatchThreadID: SV_DispatchThreadID)
{
    let lightDir2d = normalize(float2(0.6, 0.7));      // sun direction in plane
    let lightHeight = 0.6;                              // sun height above plane

    drawPixel(dispatchThreadID, (int2 size) => {
        let pp = float2(dispatchThreadID) - float2(size) * 0.5;
        let p = float2(pp.x, -pp.y);

        let h = heightField(p);
        let grad = heightGrad(p, h);

        // Treat the heightfield as a 3D surface: normal = (-dh/dx, -dh/dy, 1)
        // (scaled to make slopes visible).
        let n = normalize(float3(-grad * 60.0, 1.0));
        let l = normalize(float3(lightDir2d * lightHeight, 1.0));
        let lambert = saturate(dot(n, l));

        let albedo = altitudeColor(h);
        var color = albedo * (0.25 + 0.75 * lambert);

        // Ridge highlight: bright wherever the gradient is steep.
        let slope = length(grad) * 80.0;
        color = color + float3(0.6, 0.55, 0.4) * smoothstep(0.6, 1.5, slope) * 0.15;

        // ACES tonemap + gamma so the highlights stay sane.
        color = acesTonemap(color);
        color = linearToSrgb(color);

        return float4(color, 1.0);
    });
}
