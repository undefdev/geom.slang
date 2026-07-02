// Phase-2 typed-CSG demo. Three different blobs side by side, each composed
// from typed shapes (Circle, Box2D, HexagonPointy, …) using the typed
// combinators (smoothUnion2, subtract2, rotated2, translated2, …).
//
// Why typed? At this scale the typed and free-function styles are equally
// concise. The difference shows up when you want:
//   - autodiff on the whole scene (gradient w.r.t. the query point)
//   - swapping out a sub-shape via a parameter without rewriting plumbing
//   - composing helpers that take or return scenes
//
// Paste into https://shader-slang.org/slang-playground/ and hit Run.

import playground;
import rendering;
import geom;

[playground::TIME] uniform float time;

[shader("compute")]
[numthreads(16, 16, 1)]
[playground::CALL::SIZE_OF("outputTexture")]
void imageMain(uint2 dispatchThreadID: SV_DispatchThreadID)
{
    // Per-frame uniforms. Hoisted out of the per-pixel lambda so the
    // transcendentals run once per dispatch, not once per pixel.
    let orbit = float2(35.0 * cos(time * 1.2), 35.0 * sin(time * 1.2));
    let thickness = 4.0 + 3.0 * sin(time * 0.8);

    // Left blob: orbiting circle smooth-unioned with a hex.
    let leftScene = smoothUnion2(
        translated2(Circle(22.0), orbit),
        HexagonPointy(28.0),
        10.0
    );
    // Centre blob: a "C" — rounded box minus a horizontal slot, written with
    // the operator overload (`-` is `subtract2`).
    let centerScene = RoundBox(float2(50.0, 35.0), 8.0)
                    - translated2(Box2D(float2(40.0, 12.0)), float2(20.0, 0.0));
    // Right blob: hollow shell (Onion) of a smooth-union, animated thickness.
    let rightScene = onion2(
        smoothUnion2(
            translated2(Circle(20.0), float2(0.0, 25.0)),
            Box2D(float2(28.0, 22.0)),
            8.0
        ),
        thickness
    );

    drawPixel(dispatchThreadID, (int2 size) => {
        let pp = float2(dispatchThreadID) - float2(size) * 0.5;
        let p = float2(pp.x, -pp.y);

        let dLeft   = leftScene.distance(p - float2(-180.0, 0.0));
        let dCenter = centerScene.distance(p);
        let dRight  = rightScene.distance(p - float2(180.0, 0.0));

        // Combine all three for rendering.
        let d = min(min(dLeft, dCenter), dRight);

        // Background.
        var color = float3(0.05, 0.06, 0.08);

        // Fill inside d < 0 with a colour ramp depending on which blob.
        // Use the per-blob distances to choose a tint.
        let inLeft   = step(dLeft,   0.0);
        let inCenter = step(dCenter, 0.0);
        let inRight  = step(dRight,  0.0);
        let tint =
              inLeft   * float3(0.20, 0.70, 0.85)
            + inCenter * float3(0.85, 0.70, 0.30)
            + inRight  * float3(0.80, 0.40, 0.65);

        // Anti-aliased fill — fade across 1.5 px around the contour.
        let aa = 1.5;
        let alpha = 1.0 - smoothstep(-aa * 0.5, aa * 0.5, d);
        color = lerp(color, tint, alpha);

        // Thin dark contour line just inside each shape's edge.
        let contour = smoothstep(-1.5, -0.5, d) * smoothstep(0.5, -0.5, d);
        color = lerp(color, float3(0.05), contour * 0.7);

        return float4(color, 1.0);
    });
}
