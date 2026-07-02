// Animated hex grid with per-cell heights rendered as a heatmap.
// Built on `geom.slang` — see ../geom/geom.slang.
// Paste into https://shader-slang.org/slang-playground/ — uses the playground's
// compute-as-image convention (imageMain + drawPixel).
//
// Knob: cellHeight() — replace with anything from a buffer to noise to mouse input.

import playground;
import rendering;
import geom;

[playground::TIME]
uniform float time;

static const float CELL_R = 28.0;
static const float CELL_APOTHEM = CELL_R * COS_30;

// Per-cell scalar in [0, 1]. Animated; replace freely.
float cellHeight(float2 axial) {
    let v = sin(axial.x * 0.6 + time * 0.7) * cos(axial.y * 0.5 + time * 0.3);
    return 0.5 + 0.5 * v;
}

// Three-stop colour ramp: deep blue → cyan → warm orange.
float3 heatColor(float h) {
    if (h < 0.5) {
        return lerp(float3(0.10, 0.20, 0.55), float3(0.20, 0.75, 0.85), h * 2.0);
    }
    return lerp(float3(0.20, 0.75, 0.85), float3(0.95, 0.55, 0.20), (h - 0.5) * 2.0);
}

[shader("compute")]
[numthreads(16, 16, 1)]
[playground::CALL::SIZE_OF("outputTexture")]
void imageMain(uint2 dispatchThreadID: SV_DispatchThreadID)
{
    drawPixel(dispatchThreadID, (int2 size) => {
        // Centre origin, y-up.
        let pp = float2(dispatchThreadID) - float2(size) * 0.5;
        let p = float2(pp.x, -pp.y);

        // Find which hex this pixel sits in.
        let axial  = hexAxialRound(hexPointyPixelToAxial(p, CELL_R));
        let center = hexPointyAxialToPixel(axial, CELL_R);
        let d      = sdHexagonPointy(p - center, CELL_APOTHEM);

        // Outside any hex (shouldn't trigger with perfect tiling, but FP).
        if (d > 0.0) {
            return float4(0.04, 0.05, 0.07, 1.0);
        }

        let h = cellHeight(axial);
        var c = heatColor(h);

        // Subtle inner-edge falloff to give cells a faintly raised look.
        let innerFade = 1.0 - smoothstep(-2.5, 0.0, d);
        c *= 0.85 + 0.15 * (1.0 - innerFade);

        // Dark rim line right at the cell boundary.
        let rim = smoothstep(-2.0, -0.5, d) * smoothstep(0.0, -0.5, d);
        c = lerp(c, float3(0.05, 0.05, 0.07), rim * 0.6);

        return float4(c, 1.0);
    });
}
