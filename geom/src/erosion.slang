implementing geom;

// ─── 28. Phacelle Noise + Advanced Terrain Erosion Filter ──────────────────
// Rune Skovbo Johansen's "Fast and Gorgeous Erosion Filter" (MPL 2.0, 2025):
//   https://blog.runevision.com/2026/03/fast-and-gorgeous-erosion-filter.html
//   https://www.shadertoy.com/view/wXcfWn
// Ported from the burstable C# reference at
//   https://github.com/lpmitchell/AdvancedTerrainErosion
// and the GLSL Shadertoy. The algorithm tracks its own analytical slope by
// the chain rule (`d(cos)/dp = -sin * d(waveInput)/dp`), so `erosionFilter2`
// returns `(height, slope, magnitude)` directly — autodiff over the whole
// chain would just rederive the same gradient at much higher cost.
// `noised2`, `fractalNoised2`, and `phacelleNoise2` stay [Differentiable] so
// they remain composable in other autodiff pipelines.
//
// Licence: as a derivative of MPL-2.0-covered code, THIS FILE is licensed
// under the Mozilla Public License 2.0 (https://mozilla.org/MPL/2.0/). MPL 2.0
// applies per file, which is why the port lives in its own file rather than in
// noise.slang — the rest of the library is unencumbered by it.
//
// Deliberate deltas from the reference: zero gully slope normalises to +x
// (reference: zero vector), and epsilons are 1e-6 (reference: 1e-10).

// Branchless quadratic slow-start: 0.5*t²/s on [0, s], then t - 0.5*s. Matches
// the reference for t >= 0 (the only inputs the filter produces).
float erosionSmoothStart(float t, float smoothing) {
    let s = max(smoothing, 1e-6);
    let tc = clamp(t, 0.0, s);
    return 0.5 * tc * tc / s + max(t - s, 0.0);
}

// Clamped flipped square — smooth easing.
float erosionEaseOut(float t) {
    let v = 1.0 - saturate(t);
    return 1.0 - v * v;
}

// 1 - (1 - t)^power — mask falloff with a soft heel toward 1.
float erosionPowInv(float t, float power) {
    return 1.0 - pow(max(1.0 - saturate(t), 1e-6), power);
}

// iq's two-irrational hash from the Shadertoy reference, returning a vec2 in
// [-1, 1]². Used by `noised2` and `phacelleNoise2` instead of geom's PCG
// `hash22` so the output of the erosion stack stays byte-compatible with the
// published Shadertoy implementation. `perlin2`, `valueNoise2`, and friends
// continue to use the PCG `hash22`.
float2 iqHash22(float2 x) {
    let k = float2(0.3183099, 0.3678794);
    let xk = x * k + k.yx;
    return -1.0 + 2.0 * frac(16.0 * k * frac(xk.x * xk.y * (xk.x + xk.y)));
}

// iq-style gradient noise with explicit (smooth) derivatives.
//   .x  = value, roughly in [-1, 1]
//   .yz = analytical gradient of .x with respect to p
// Distinct from `perlin2` because the algorithm here needs the slope cheaply
// without paying for an autodiff pass per heightfield sample.
//   ref: https://www.shadertoy.com/view/XdXBRH
[Differentiable]
public float3 noised2(float2 p) {
    let i = no_diff(floor(p));
    let f = p - i;
    let u  = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    // iq-style hash (already in [-1, 1]) — kept on the Shadertoy lineage so
    // `noised2` matches the reference. PCG `hash22` is reserved for the
    // generic noise primitives.
    let ga = no_diff(iqHash22(i + float2(0, 0)));
    let gb = no_diff(iqHash22(i + float2(1, 0)));
    let gc = no_diff(iqHash22(i + float2(0, 1)));
    let gd = no_diff(iqHash22(i + float2(1, 1)));
    let va = dot(ga, f - float2(0, 0));
    let vb = dot(gb, f - float2(1, 0));
    let vc = dot(gc, f - float2(0, 1));
    let vd = dot(gd, f - float2(1, 1));
    let val = va + u.x * (vb - va) + u.y * (vc - va) + u.x * u.y * (va - vb - vc + vd);
    let der = ga + u.x * (gb - ga) + u.y * (gc - ga) + u.x * u.y * (ga - gb - gc + gd)
            + du * (u.yx * (va - vb - vc + vd) + float2(vb, vc) - va);
    return float3(val, der);
}

// FBM over `noised2`. `.yz` is the *manually tracked* gradient of `.x`,
// useful when the algorithm needs both quantities without an autodiff pass.
[Differentiable]
public float3 fractalNoised2<let OCTAVES: int>(
    float2 p, no_diff float freq, no_diff float lacunarity, no_diff float gain
) {
    var n  = float3(0.0);
    var nf = freq;
    var na = 1.0;
    [ForceUnroll]
    for (int i = 0; i < OCTAVES; ++i) {
        let oct = noised2(p * nf);
        n.x  += oct.x  * na;
        n.yz += oct.yz * (na * nf);
        na *= gain;
        nf *= lacunarity;
    }
    return n;
}

// Phacelle Noise — "phase + cell": cos/sin waves oriented along `normDir`,
// interpolated between 16 random per-cell pivots. Output:
//   .xy  = (cosNorm, sinNorm) — point on the unit circle (or shorter when the
//          surrounding cells disagree about phase, controlled by `normalization`)
//   .zw  = sideDir — multiply `sinNorm * sideDir` to get the cosine's slope
//          contribution per cell of horizontal travel.
//
// `normDir` must be (approximately) unit length. `freq` is cycles-per-cell —
// keep it near 1 to avoid grid-aligned artefacts.
[Differentiable]
public float4 phacelleNoise2(
    float2 p,
    float2 normDir,
    no_diff float freq,
    no_diff float offset,
    no_diff float normalization
) {
    let sideDir = float2(-normDir.y, normDir.x) * (freq * TAU);
    let phaseOffset = offset * TAU;

    let pInt  = no_diff(floor(p));
    let pFrac = p - pInt;

    var phaseDir = float2(0.0);
    var weightSum = 0.0;
    [ForceUnroll]
    for (int j = -1; j <= 2; ++j) {
        [ForceUnroll]
        for (int i = -1; i <= 2; ++i) {
            let gridOffset   = float2(float(i), float(j));
            let gridPoint    = pInt + gridOffset;
            // iq-style hash * 0.5 → [-0.5, 0.5]², same as Shadertoy.
            let randomOffset = no_diff(iqHash22(gridPoint)) * 0.5;
            let v   = pFrac - gridOffset - randomOffset;
            let sq  = dot(v, v);
            var w   = exp(-sq * 2.0);
            // Subtract a small bias so the falloff actually reaches 0 by
            // ~dist 1.5 — removes faint grid lines without distorting the
            // bulk of the interpolation. The value is the weight at that
            // distance: exp(-2 * 1.5^2) = exp(-4.5) ≈ 0.01111.
            w = max(0.0, w - 0.01111);
            weightSum += w;
            let waveInput = dot(v, sideDir) + phaseOffset;
            phaseDir += float2(cos(waveInput), sin(waveInput)) * w;
        }
    }

    let interpolated = phaseDir / max(weightSum, 1e-6);
    var mag = sqrt(dot(interpolated, interpolated) + 1e-12);
    // Below the threshold the result stays where it is; above, it's
    // normalised onto the unit circle so gully magnitudes stay consistent.
    mag = max(1.0 - normalization, mag);
    return float4(interpolated / mag, sideDir);
}

// Style parameters for `erosionFilter2`. POD.
//
// Field semantics (see the original blog post for the underlying intuition):
//   strength      — overall erosion magnitude
//   gullyWeight   — how strongly each octave's gully shape carves
//   detail        — combiMask falloff power (1 = linear, higher = crisper)
//   rounding.xyzw — (peak, valley, input, octave-falloff) rounding controls
//   onset.xyzw    — (combi, combi-octave, ridge, ridge-octave) onsets
//   assumedSlope  — (magnitude, mix). 0 = use real slope; 1 = use assumed.
//   scale         — global size of erosion features
//   cellScale     — phacelle cell size + per-cell stripe frequency
//   lacunarity    — freq multiplier per octave (typical 2.0)
//   gain          — amplitude multiplier per octave (typical 0.5)
//   normalization — [0,1]; phacelle magnitudes above (1 - this) get rescaled
public struct ErosionParams {
    public float  strength;
    public float  gullyWeight;
    public float  detail;
    public float4 rounding;
    public float4 onset;
    public float2 assumedSlope;
    public float  scale;
    public float  cellScale;
    public float  lacunarity;
    public float  gain;
    public float  normalization;

    public static ErosionParams defaults() {
        ErosionParams q;
        q.strength      = 0.55;
        q.gullyWeight   = 1.0;
        q.detail        = 1.5;
        q.rounding      = float4(0.5, 0.1, 1.0, 0.5);
        q.onset         = float4(1.25, 1.0, 1.5, 1.0);
        q.assumedSlope  = float2(0.6, 0.5);
        q.scale         = 1.0;
        q.cellScale     = 1.0;
        q.lacunarity    = 2.0;
        q.gain          = 0.5;
        q.normalization = 0.5;
        return q;
    }
}

// Eroded height + its analytical slope. The slope is what the inner loop
// tracks via `gully.yz = ph.y * ph.zw` — closed-form `d(cos)/dp` from the
// stripe-cosine chain rule. Use it directly to build surface normals
// (`(-slope.x, 1, -slope.y).normalize()`); skipping autodiff over the
// 16-cell × OCTAVES phacelle loop is a large speedup.
//
//   height    — eroded h(p)
//   slope     — (dh/dx, dh/dy) accumulated through the filter
//   magnitude — sum of per-octave strengths (matches the reference's `h.w`,
//               useful for the optional flatten-toward-mean offset)
//   ridgeMap  — a separate scalar field that is ~0 along creases/ridges and
//               grows toward ±1 elsewhere. Useful for drainage and tree masks.
public struct ErosionResult {
    public float  height;
    public float2 slope;
    public float  magnitude;
    public float  ridgeMap;
}

// The erosion filter. `heightAndSlope = (h, dh/dx, dh/dy)` comes from
// `fractalNoised2` (or any noise that hands back analytical derivatives).
// The slope input orients the per-cell stripe pattern; the output slope is
// the algorithm's tracked smooth gradient (mask-faded — *not* including the
// sharp combiMask transitions, which is what gives gully shading a clean
// look). Apply the chain rule for any pre-multiplier on `p` (e.g. if you do
// `terrainHeight(p) = filter(p * k, ...)`, the world-space slope is
// `result.slope * k`).
public ErosionResult erosionFilter2<let OCTAVES: int>(
    float2 p,
    float3 heightAndSlope,
    float fadeTargetIn,
    ErosionParams param
) {
    let strengthBase = param.strength * param.scale;
    let initialFreq  = 1.0 / (param.scale * max(param.cellScale, 1e-6));

    // Mask onset, parameterised on the pre-eroded altitude. Peaks (fadeTarget
    // near 1) and valleys (near -1) get different rounding — peaks crisp,
    // valleys soft, controlled by rounding.xy. `rounding.z` is a global
    // multiplier for the input-mask rounding only.
    let roundingForInput =
        lerp(param.rounding.y, param.rounding.x, saturate(fadeTargetIn + 0.5))
        * param.rounding.z;

    var hs       = heightAndSlope;
    let slopeLen = max(length(hs.yz), 1e-6);

    var combiMask = erosionEaseOut(
        erosionSmoothStart(slopeLen * param.onset.x,
                           roundingForInput * param.onset.x)
    );

    // Ridge mask + target track separately so the output `ridgeMap` ends up
    // ~0 along creases/ridges (high mask survives the multiplications) and
    // large in smooth interior regions (mask decays, target drifts).
    var ridgeMapCombiMask  = erosionEaseOut(slopeLen * param.onset.z);
    var ridgeMapFadeTarget = clamp(fadeTargetIn, -1.0, 1.0);

    // Mix the actual slope with an "assumed slope" magnitude so flat areas
    // still get a stable orientation. Scalar multiplier form keeps it cheap
    // and branchless.
    let invLen = 1.0 / slopeLen;
    let mix01  = param.assumedSlope.y;
    let gsScale = (1.0 - mix01) + mix01 * param.assumedSlope.x * invLen;
    var gullySlope = hs.yz * gsScale;

    var fadeTarget   = clamp(fadeTargetIn, -1.0, 1.0);
    var strength     = strengthBase;
    var freq         = initialFreq;
    var roundingMult = 1.0;
    var magnitude    = 0.0;

    [ForceUnroll]
    for (int o = 0; o < OCTAVES; ++o) {
        let nd = safeNormalize(gullySlope, float2(1.0, 0.0));
        var ph = phacelleNoise2(
            p * freq, nd, param.cellScale, 0.25, param.normalization
        );
        // The reference passes `freq` into the inner stripe computation by
        // pre-multiplying it onto sideDir. Negate so slopes point downhill.
        ph.zw *= -freq;

        let sloping = abs(ph.y);

        // Direction tracker: sign-of-sin keeps the steepest face of each
        // stripe carving in the same direction across the gully.
        gullySlope += sign(ph.y) * ph.zw * strength * param.gullyWeight;

        // Analytical slope of `gully.x = ph.x = cos(waveInput)`:
        // d(cos)/dp = -sin * d(waveInput)/dp, where d(waveInput)/dp = ph.zw
        // (after the *-freq pre-multiply). So `gully.yz = ph.y * ph.zw`.
        let gully = float3(ph.x, ph.y * ph.zw);
        let faded = lerp(
            float3(fadeTarget, 0.0, 0.0),
            gully * param.gullyWeight,
            combiMask
        );

        hs += faded * strength;
        magnitude += strength;
        fadeTarget = faded.x;

        let roundingForOctave =
            lerp(param.rounding.y, param.rounding.x, saturate(ph.x + 0.5))
            * roundingMult;
        let newMask = erosionEaseOut(
            erosionSmoothStart(sloping * param.onset.y,
                               roundingForOctave * param.onset.y)
        );
        combiMask = erosionPowInv(combiMask, param.detail) * newMask;

        // Ridge map tracks unfaded gully heights — `gully.x` not `faded.x`.
        ridgeMapFadeTarget = lerp(ridgeMapFadeTarget, gully.x, ridgeMapCombiMask);
        ridgeMapCombiMask *= erosionEaseOut(sloping * param.onset.w);

        strength     *= param.gain;
        freq         *= param.lacunarity;
        roundingMult *= param.rounding.w;
    }

    ErosionResult r;
    r.height    = hs.x;
    r.slope     = hs.yz;
    r.magnitude = magnitude;
    r.ridgeMap  = ridgeMapFadeTarget * (1.0 - ridgeMapCombiMask);
    return r;
}
