// Port of "Advanced Terrain Erosion Filter" by Rune Skovbo Johansen
//   https://blog.runevision.com/2026/03/fast-and-gorgeous-erosion-filter.html
//   https://www.shadertoy.com/view/wXcfWn  (Common + Buffer A/B + Image)
// Shadertoy buffers collapsed into a single Slang compute pass:
//   - Buffer A's procedural FBM heightmap and animated erosion parameters
//     are evaluated on demand.
//   - The erosion filter uses geom's `erosionFilter2` directly.
//   - Buffer B's detail noise is evaluated inline.
//   - Raymarch + materials + atmosphere (Image) ported with the same camera,
//     erosion parameters, colours and atmosphere constants as the Shadertoy.

import playground;
import rendering;
import geom;

[playground::TIME] uniform float time;

// ─── Camera ──────────────────────────────────────────────────────────────
static const float3 CAMERA_LOOKAT    = float3(0.0, 0.40, 0.0);

// ─── Render ──────────────────────────────────────────────────────────────
static const float GRASS_HEIGHT     = 0.465;
static const float DRAINAGE_WIDTH   = 0.3;
static const float RAYMARCH_QUALITY = 2.0;
static const int   MARCH_SAMPLES    = 96;
static const float3 BOX_SIZE        = float3(0.5, 1.0, 0.5);

static const int M_GROUND = 0;
static const int M_STRATA = 1;
static const int M_WATER  = 2;

static const float3 CLIFF_COLOR       = float3(0.22, 0.20, 0.20);
static const float3 DIRT_COLOR        = float3(0.60, 0.50, 0.40);
static const float3 TREE_COLOR        = float3(0.12, 0.26, 0.10);
static const float3 GRASS_COLOR1      = float3(0.15, 0.30, 0.10);
static const float3 GRASS_COLOR2      = float3(0.40, 0.50, 0.20);
static const float3 SAND_COLOR        = float3(0.80, 0.70, 0.60);
static const float3 WATER_COLOR       = float3(0.00, 0.05, 0.10);
static const float3 WATER_SHORE_COLOR = float3(0.00, 0.25, 0.25);
static const float3 SUN_COLOR         = float3(1.00, 0.98, 0.95) * 2.0;
static const float3 AMBIENT_COLOR     = float3(0.30, 0.50, 0.70) * 0.1;

static const float3 C_RAYLEIGH = float3(5.802, 13.558, 33.100) * 1e-6;
static const float3 C_MIE      = float3(3.996,  3.996,  3.996) * 1e-6;


float animLoHi(float current, float lo, float hi, float t) {
    let og = current;
    current = lerp(current, lo, smoothstep(0.0, 1.0, t));
    current = lerp(current, hi, smoothstep(0.0, 1.0, t - 2.0));
    return lerp(current, og, smoothstep(0.0, 1.0, t - 4.0));
}

float animWaveTo(float current, float target, float t) {
    let tc = clamp(t, 0.0, 1.0);
    return lerp(current, target, 0.5 - 0.5 * cos(3.0 * tc * PI));
}

bool lowAngle(float t) { return fmod(t, 240.0) >= 120.0; }
float cameraDist(float t) { return lowAngle(t) ? 1.5 : 3.25; }
float cameraFov(float t) { return lowAngle(t) ? 20.0 : 11.0; }
float cameraAngle(float t) { return lowAngle(t) ? 0.25 : -0.45; }
float cameraElevation(float t) { return lowAngle(t) ? -0.35 : -0.43; }
float timeCamSpin(float t) { return lowAngle(t) ? 0.0 : 1.0 / 60.0; }

float waterHeightAt(float t) {
    let w = fmod(t, 120.0);
    return 0.36 + 0.1 * (smoothstep(54.0, 60.0, w) - smoothstep(114.0, 120.0, w));
}

float2 timeScrollOffset(float t) {
    let a = t / 60.0 * 2.0 * PI;
    return float2(cos(a) * 2.0, -sin(a) * 0.1);
}

float2 timeScrollOffsetInt(float t, float2 bufferSize) {
    return round(timeScrollOffset(t) * bufferSize) / bufferSize;
}

float2 timeScrollOffsetFrac(float t, float2 bufferSize) {
    return timeScrollOffset(t) - timeScrollOffsetInt(t, bufferSize);
}

float quantizePacked01(float v) {
    return floor(saturate(v) * 255.0) / 255.0;
}

float3 baseHeightAndSlope(float2 uv) {
    static const float HEIGHT_FREQUENCY = 3.0;
    static const float HEIGHT_AMP = 0.125;
    static const float HEIGHT_LACUNARITY = 2.0;
    static const float HEIGHT_GAIN = 0.1;

    let n = fractalNoised2<3>(uv, HEIGHT_FREQUENCY, HEIGHT_LACUNARITY, HEIGHT_GAIN)
          * HEIGHT_AMP * float3(1.0, 1.0, 1.0);
    return n * 0.5 + float3(0.5, 0.0, 0.0);
}

float baseFadeTarget(float2 uv) {
    static const float HEIGHT_AMP = 0.125;
    let n = fractalNoised2<3>(uv, 3.0, 2.0, 0.1) * HEIGHT_AMP;
    return clamp(n.x / (HEIGHT_AMP * 0.6), -1.0, 1.0);
}

// Mirrors Buffer C's FBM-of-`noised`: each octave is `noised(uv*f) * a` with
// no chain-rule `* f` factor on the gradient channels. That's mathematically
// wrong (the stored .yz isn't the true gradient of .x w.r.t. uv) but the
// Shadertoy reads `breakupTex.zy * 0.1` as a water ripple perturbation and
// the missing `*f` is what keeps that perturbation bounded.
float4 detailTexture(float2 uv) {
    var c = float3(0.0);
    var a = 0.5;
    var f = 2.0;
    [ForceUnroll]
    for (int i = 0; i < 8; ++i) {
        c += noised2(uv * f) * a;
        a *= 0.95;
        f *= 2.0;
    }
    return float4(c.x, c.y, c.z, 1.0);  // (val, dx, dy, 1)
}

struct TerrainSample {
    float height;
    float2 slope;
    float erosion;
    float ridgeMap;
    float trees;
};

ErosionResult sampleErosion(float2 uv, float t) {
    let animT = fmod(t * 0.5, 30.0);
    var erosionScale = 0.15;
    erosionScale = animLoHi(erosionScale, 0.08, 0.25, animT - 7.0);
    var erosionStrength = 0.22;
    erosionStrength = animLoHi(erosionStrength, 0.01, 0.10, animT - 1.0);
    var erosionDetail = 1.5;
    erosionDetail = animLoHi(erosionDetail, 3.0, 0.7, animT - 13.0);
    var ridgeRounding = 0.1;
    var creaseRounding = 0.0;
    creaseRounding = animWaveTo(creaseRounding, 1.0, animT - 19.0);
    ridgeRounding = animWaveTo(ridgeRounding, 1.0, animT - 21.0);
    creaseRounding = animWaveTo(creaseRounding, 0.0, animT - 23.0);
    ridgeRounding = animWaveTo(ridgeRounding, 0.1, animT - 25.0);

    let n = baseHeightAndSlope(uv);
    let fadeTarget = baseFadeTarget(uv);
    var prm = ErosionParams::defaults();
    prm.strength      = erosionStrength;
    prm.gullyWeight   = 0.5;
    prm.detail        = erosionDetail;
    prm.rounding      = float4(ridgeRounding, creaseRounding, 0.1, 2.0);
    prm.onset         = float4(1.25, 1.25, 2.8, 1.5);
    prm.assumedSlope  = float2(0.7, 1.0);
    prm.scale         = erosionScale;
    prm.cellScale     = 0.7;
    prm.lacunarity    = 2.0;
    prm.gain          = 0.5;
    prm.normalization = 0.5;
    return erosionFilter2<5>(uv, n, fadeTarget, prm);
}

float treesAmount(float height, float normalY, float occlusion, float ridgeMap, float waterHeight) {
    return ((
        smoothstep(GRASS_HEIGHT + 0.05, GRASS_HEIGHT + 0.01, height + 0.01 + (occlusion - 0.8) * 0.05)
      * smoothstep(0.0, 0.4, occlusion)
      * smoothstep(0.95, 1.0, normalY)
      * smoothstep(-1.4, 0.0, ridgeMap)
      * smoothstep(waterHeight + 0.000, waterHeight + 0.007, height)
    ) - 0.5) / 0.6;
}

float treeNoise(float2 uv, float treesAmt) {
    let detail = noised2((uv + 0.5) * 200.0).x;
    return (1.0 - pow(detail * 0.5 + 0.5, 2.0) - 1.0 + 1.0 * treesAmt) * 1.5;
}

TerrainSample terrainSample(float2 uv, float t) {
    let r = sampleErosion(uv, t);
    let base = baseHeightAndSlope(uv);
    let erosion = (r.magnitude > 1e-6) ? ((r.height - base.x) / r.magnitude) : 0.0;
    let eroded = r.height + (-0.65 * r.magnitude);
    let deriv = r.slope;
    let normalY = 1.0 / sqrt(1.0 + dot(deriv, deriv));
    let treeAmt = treesAmount(eroded, normalY, erosion + 0.5, r.ridgeMap, waterHeightAt(t));
    let trees = treeNoise(uv, treeAmt);

    TerrainSample s;
    s.height = eroded + (trees > 0.0 ? trees / 300.0 : 0.0);
    s.slope = deriv;
    s.erosion = erosion;
    s.ridgeMap = r.ridgeMap;
    s.trees = trees;
    return s;
}

float mapHeight(float2 uv, float t, float2 bufferSize) {
    return terrainSample(uv + timeScrollOffsetInt(t, bufferSize), t).height;
}

struct MapData {
    float height;
    float3 normal;
    float erosion;
    float ridgeMap;
    float trees;
};

MapData map(float2 uv, float t, float2 bufferSize) {
    let s = terrainSample(uv + timeScrollOffsetInt(t, bufferSize), t);
    let h0 = s.height;
    let uv1 = uv + float2(1.0 / bufferSize.x, 0.0);
    let uv2 = uv + float2(0.0, 1.0 / bufferSize.y);
    let h1 = mapHeight(uv1, t, bufferSize);
    let h2 = mapHeight(uv2, t, bufferSize);
    let v1 = float3(uv1 - uv, h1 - h0);
    let v2 = float3(uv2 - uv, h2 - h0);

    MapData m;
    m.height = h0;
    m.normal = normalize(cross(v1, v2)).xzy;
    m.erosion = quantizePacked01(s.erosion * 0.5 + 0.5) * 2.0 - 1.0;
    m.ridgeMap = quantizePacked01(s.ridgeMap * 0.5 + 0.5);
    m.trees = quantizePacked01(s.trees * 0.5 + 0.5);
    return m;
}

struct MarchHit {
    float  t;
    float3 normal;
    int    material;
    float  softT;
};

float2 uvFromPos(float3 p, float t, float2 bufferSize) {
    let pixel = 1.0 / bufferSize;
    var uv = p.xz * (1.0 - pixel * 2.0) + float2(0.5);
    uv = clamp(uv, pixel, float2(1.0) - pixel);
    return uv + timeScrollOffsetFrac(t, bufferSize);
}

MarchHit march(float3 ro, float3 rd, float tNow, float2 bufferSize) {
    MarchHit hit;
    hit.t = -1.0;
    hit.material = M_GROUND;
    hit.softT = 9999.0;
    hit.normal = float3(0);

    float3 boxNormal;
    let box = rayBoxIntersection(ro, rd, BOX_SIZE, boxNormal);
    let tStart = max(0.0, box.x) + 1e-2;
    let tEnd   = box.y - 1e-2;
    if (box.y < 0.0) { return hit; }

    var stepSize = 0.0;
    var stepScale = 1.0 / RAYMARCH_QUALITY;
    var t = tStart;
    bool struck = false;

    for (int i = 0; i < MARCH_SAMPLES; ++i) {
        let pos = ro + rd * t;
        let h = mapHeight(uvFromPos(pos, tNow, bufferSize), tNow, bufferSize);
        let altitude = pos.y - h;
        hit.softT = max(0.0, min(hit.softT, altitude / max(t, 1e-6)));
        if (altitude < 0.0) {
            if (i < 1) {
                if (pos.y < 0.35) { hit.softT = 9999.0; return hit; }
                hit.normal = boxNormal;
                hit.material = M_STRATA;
                hit.t = t;
                struck = true;
                break;
            }
            stepScale *= 0.5;
            t -= stepSize * stepScale;
        } else {
            stepSize = abs(altitude) + min(1e-2, abs(altitude) * 0.01);
            t += stepSize * stepScale;
        }
        if (t > tEnd) { break; }
    }

    if (!struck) {
        if (t > tEnd) { hit.t = -1.0; }
        else { hit.t = t; struck = true; }
    }

    float3 waterNormal;
    let waterHeight = waterHeightAt(tNow);
    let waterBox = rayBoxIntersection(ro, rd, float3(BOX_SIZE.x, waterHeight, BOX_SIZE.z), waterNormal);
    if (waterBox.y > 0.0 && (waterBox.x < hit.t || hit.t < 0.0) && hit.material != M_STRATA) {
        hit.t = max(0.0, waterBox.x);
        hit.normal = waterNormal;
        hit.material = M_WATER;
    }
    return hit;
}

float3 skyColor(float3 rd, float3 sun) {
    let costh = dot(rd, sun);
    return AMBIENT_COLOR * PI * (1.0 - abs(costh) * 0.8);
}
float3 getReflection(float3 p, float3 r, float3 sun, float smoothness, float tNow, float2 bufferSize) {
    let refl = skyColor(r, sun) * 4.0;
    let h = march(p, r, tNow, bufferSize);
    return refl * (1.0 - exp(-h.softT * 10.0 * smoothness * smoothness));
}

[shader("compute")]
[numthreads(16, 16, 1)]
[playground::CALL::SIZE_OF("outputTexture")]
void imageMain(uint2 dispatchThreadID: SV_DispatchThreadID)
{
    let iRev = time * 2.0 * PI;
    let yaw = iRev * timeCamSpin(time) + cameraAngle(time) * 2.0 * PI;
    let rot = shadertoyCameraRotation(yaw, cameraElevation(time));
    let sun = normalize(float3(-1.0, 0.4, 0.05));

    drawPixel(dispatchThreadID, (int2 size) => {
        // Playground's drawPixel writes to a texture with (0,0) at the bottom
        // when displayed (OpenGL-style origin), so no y-flip here. The viewer
        // build has the opposite convention and flips explicitly.
        let resf = float2(float(size.x), float(size.y));
        let bufferSize = float2(min(min(resf.x, resf.y), 1080.0));
        let frag = float2(float(dispatchThreadID.x), float(dispatchThreadID.y));
        let rd = mul(rot, shadertoyCameraRay(cameraFov(time), resf, frag));
        let ro = CAMERA_LOOKAT + mul(rot, float3(0.0, 0.0, cameraDist(time)));

        let hit = march(ro, rd, time, bufferSize);
        let fogCol = 1.0 - exp(-skyColor(rd, sun) * 2.0);

        float3 color;
        if (hit.t < 0.0) {
            // Playground's dispatchThreadID.y = 0 is at the *bottom* of the
            // displayed image, so y/size is already in [0=bottom, 1=top]
            // — same as Shadertoy fragCoord.y.
            let uvY = float(dispatchThreadID.y) / resf.y;
            color = fogCol * (1.0 + pow(uvY, 3.0) * 3.0) * 0.5;
        } else {
            let pos = ro + rd * hit.t;
            var normal = hit.normal;
            let uv = uvFromPos(pos, time, bufferSize);
            let sampleUv = uv + timeScrollOffsetInt(time, bufferSize);
            let m = map(uv, time, bufferSize);
            let diff = pos.y - m.height;
            let drainage = saturate((1.0 - saturate(m.ridgeMap / DRAINAGE_WIDTH)) * 1.5);

            let breakupTex = detailTexture(sampleUv);
            let breakup = breakupTex.x;
            if (hit.material == M_WATER) {
                normal.xz += breakupTex.zy * 0.1;
                normal = normalize(normal);
            }

            float3 f0 = float3(0.04);
            var smoothness = 0.0;
            var occlusion = 1.0;
            var diffuseColor = float3(0.5);

            if (hit.material == M_GROUND) {
                normal = m.normal;
                occlusion = saturate(m.erosion + 0.5);
                diffuseColor = CLIFF_COLOR * smoothstep(0.4, 0.52, pos.y);
                diffuseColor = lerp(diffuseColor, DIRT_COLOR, smoothstep(0.6, 0.0, occlusion + breakup * 1.5));
                diffuseColor = lerp(diffuseColor, float3(1.0), smoothstep(0.53, 0.6, pos.y + breakup * 0.1));
                let waterHeight = waterHeightAt(time);
                diffuseColor = lerp(diffuseColor, SAND_COLOR,
                    smoothstep(waterHeight + 0.005, waterHeight, pos.y + breakup * 0.01));
                let grassMix = lerp(GRASS_COLOR1, GRASS_COLOR2,
                    smoothstep(0.4, 0.6, pos.y - m.erosion * 0.05 + breakup * 0.3));
                diffuseColor = lerp(diffuseColor, grassMix,
                    smoothstep(GRASS_HEIGHT + 0.05, GRASS_HEIGHT + 0.02, pos.y + 0.01 + (occlusion - 0.8) * 0.05 - breakup * 0.02)
                  * smoothstep(0.8, 1.0, 1.0 - (1.0 - normal.y) * (1.0 - m.trees) + breakup * 0.1));
                diffuseColor = lerp(diffuseColor, TREE_COLOR * pow(m.trees, 8.0), saturate(m.trees * 2.2 - 0.8) * 0.6);
                diffuseColor *= 1.0 + breakup * 0.5;
                diffuseColor = lerp(diffuseColor, float3(1.0), drainage);
            } else if (hit.material == M_STRATA) {
                let strata = smoothstep(float3(0.0), float3(1.0), cos(diff * float3(130.0, 190.0, 250.0)));
                diffuseColor = float3(0.3);
                diffuseColor = lerp(diffuseColor, float3(0.50), strata.x);
                diffuseColor = lerp(diffuseColor, float3(0.55), strata.y);
                diffuseColor = lerp(diffuseColor, float3(0.60), strata.z);
                diffuseColor *= exp(diff * 10.0) * float3(1.0, 0.9, 0.7);
            } else {
                let shore = normal.y > 1e-2 ? exp(-diff * 60.0) : 0.0;
                let foam  = normal.y > 1e-2 ? smoothstep(0.005, 0.0, diff + breakup * 0.005) : 0.0;
                diffuseColor = lerp(WATER_COLOR, WATER_SHORE_COLOR, shore);
                diffuseColor = lerp(diffuseColor, float3(1.0), foam);
                smoothness = 0.95;
            }

            var shadow = 1.0;
            if (hit.material != M_STRATA) {
                let sh = march(pos + float3(0.0, 1.0, 0.0) * 1e-4, sun, time, bufferSize);
                shadow = 1.0 - exp(-sh.softT * 20.0);
            }

            color = diffuseColor * skyColor(normal, sun) * lambertBRDF();
            color *= occlusion;
            color += shadeBurleyGGX(diffuseColor, f0, smoothness, normal, -rd, sun, SUN_COLOR * shadow);
            color += diffuseColor * SUN_COLOR
                   * (dot(normal, sun * float3(1.0, -1.0, 1.0)) * 0.5 + 0.5)
                   * lambertBRDF() / PI;
            let r = reflect(rd, normal);
            color += getReflection(pos, r, sun, smoothness, time, bufferSize) * fresnelSchlickUnclamped(f0, dot(-rd, normal));
        }

        // Atmosphere (16-step in-scatter)
        float3 _normForBox;
        let boxAtm = rayBoxIntersection(ro, rd, BOX_SIZE, _normForBox);
        let costh = dot(rd, sun);
        let phaseR = phaseRayleigh(costh);
        let phaseM = phaseMie(costh, 0.6);
        var od = float2(0.0);
        var tsm = float3(1.0);
        var sct = float3(0.0);
        let rayLength = ((hit.t > 0.0 ? hit.t : boxAtm.y) - boxAtm.x);
        let astep = rayLength / 16.0;
        for (int i = 0; i < 16; ++i) {
            let p = ro + rd * (boxAtm.x + (float(i) + 0.5) * astep);
            var d = 1.0 - saturate(max(0.0, p.y - 0.35) / 0.2);
            if (p.y < 0.35) d = 0.0;
            let densityR = d * 1e5;
            let densityM = d * 1e5;
            od += astep * float2(densityR, densityM);
            tsm = exp(-(od.x * C_RAYLEIGH + od.y * C_MIE));
            sct += tsm * C_RAYLEIGH * phaseR * densityR * astep;
            sct += tsm * C_MIE      * phaseM * densityM * astep;
        }
        color = color * tsm + sct * 10.0;

        color = acesTonemap(color);
        color = pow(color, float3(1.0 / 2.2));
        return float4(color, 1.0);
    });
}
