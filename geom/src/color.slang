implementing geom;

// ─── 23. Color spaces ──────────────────────────────────────────────────────
// All `rgb` here is *linear-light* RGB unless otherwise noted. sRGB ↔ Linear
// helpers below convert the gamma-encoded display space to/from linear.

// Branchless RGB<->HSV (Sam Hocevar / lolengine, popularised by iq). The two
// `lerp`+`step` stages in `rgbToHsv` are a tiny sorting network that extracts
// the max/min channel without branching: the first orders (g, b), the second
// slots r into place, leaving q.x = max channel and min(q.w, q.y) = min. Hue
// then falls out of which channel won. `hsvToRgb` is the inverse -- fold the
// hue into three phase-shifted ramps and scale by saturation/value. Terse by
// design; edit with care.
// ref: https://lolengine.net/blog/2013/07/27/rgb-to-hsv-in-glsl
public float3 rgbToHsv(float3 c) {
    let pK = float4(0.0, -1.0/3.0, 2.0/3.0, -1.0);
    let p = lerp(float4(c.bg, pK.wz), float4(c.gb, pK.xy), step(c.b, c.g));
    let q = lerp(float4(p.xyw, c.r), float4(c.r, p.yzx), step(p.x, c.r));
    let d = q.x - min(q.w, q.y);
    let e = 1e-10;
    return float3(abs(q.z + (q.w - q.y) / (6.0 * d + e)), d / (q.x + e), q.x);
}

public float3 hsvToRgb(float3 c) {
    let pK = float3(1.0, 2.0/3.0, 1.0/3.0);
    let p = abs(frac(c.xxx + pK) * 6.0 - float3(3.0));
    return c.z * lerp(float3(1.0), saturate(p - float3(1.0)), c.y);
}

public float3 rgbToHsl(float3 c) {
    let cmax = max(max(c.r, c.g), c.b);
    let cmin = min(min(c.r, c.g), c.b);
    let l = (cmax + cmin) * 0.5;
    let d = cmax - cmin;
    if (d < 1e-10) return float3(0.0, 0.0, l);
    let s = d / (l < 0.5 ? (cmax + cmin) : (2.0 - cmax - cmin));
    var h = 0.0;
    if      (cmax == c.r) h = (c.g - c.b) / d + (c.g < c.b ? 6.0 : 0.0);
    else if (cmax == c.g) h = (c.b - c.r) / d + 2.0;
    else                  h = (c.r - c.g) / d + 4.0;
    return float3(h / 6.0, s, l);
}

float hueChannel(float p, float q, float t) {
    var x = t;
    if (x < 0.0) x += 1.0;
    if (x > 1.0) x -= 1.0;
    if (x < 1.0 / 6.0) return p + (q - p) * 6.0 * x;
    if (x < 0.5)       return q;
    if (x < 2.0 / 3.0) return p + (q - p) * (2.0 / 3.0 - x) * 6.0;
    return p;
}
public float3 hslToRgb(float3 c) {
    if (c.y < 1e-10) return float3(c.z);
    let q = c.z < 0.5 ? c.z * (1.0 + c.y) : c.z + c.y - c.z * c.y;
    let p = 2.0 * c.z - q;
    return float3(hueChannel(p, q, c.x + 1.0 / 3.0),
                  hueChannel(p, q, c.x),
                  hueChannel(p, q, c.x - 1.0 / 3.0));
}

// Oklab — a perceptually uniform colour space (Björn Ottosson 2020).
// https://bottosson.github.io/posts/oklab/. Better for gradients than HSV/HSL.
// Matrices transcribed from the reference; named so forward/inverse line up.
static const float3 OKLAB_M1_R0 = float3(0.4122214708, 0.5363325363, 0.0514459929);
static const float3 OKLAB_M1_R1 = float3(0.2119034982, 0.6806995451, 0.1073969566);
static const float3 OKLAB_M1_R2 = float3(0.0883024619, 0.2817188376, 0.6299787005);
static const float3 OKLAB_M2_R0 = float3(0.2104542553,  0.7936177850, -0.0040720468);
static const float3 OKLAB_M2_R1 = float3(1.9779984951, -2.4285922050,  0.4505937099);
static const float3 OKLAB_M2_R2 = float3(0.0259040371,  0.7827717662, -0.8086757660);
static const float3 OKLAB_M2_INV_R0 = float3(1.0,  0.3963377774,  0.2158037573);
static const float3 OKLAB_M2_INV_R1 = float3(1.0, -0.1055613458, -0.0638541728);
static const float3 OKLAB_M2_INV_R2 = float3(1.0, -0.0894841775, -1.2914855480);
static const float3 OKLAB_M1_INV_R0 = float3( 4.0767416621, -3.3077115913,  0.2309699292);
static const float3 OKLAB_M1_INV_R1 = float3(-1.2684380046,  2.6097574011, -0.3413193965);
static const float3 OKLAB_M1_INV_R2 = float3(-0.0041960863, -0.7034186147,  1.7076147010);

// AD-friendly signed cube root. Identity: `cbrt(x) = x * |x|^(-2/3)`.
// The `max(|x|, eps)` floor keeps the inverse-pow finite near zero; multiplying
// by x gives the correct value of 0 at x = 0.
// Avoids `sign(x) * pow(|x|, 1/3)`, whose AD derivative is NaN at x = 0
// (Slang's pow rule divides by x), which black LMS values hit exactly.
[Differentiable]
float signedCbrt(float x) {
    return x * pow(max(abs(x), 1e-20), -2.0 / 3.0);
}

[Differentiable]
public float3 linearToOklab(float3 c) {
    let lms = float3(dot(OKLAB_M1_R0, c), dot(OKLAB_M1_R1, c), dot(OKLAB_M1_R2, c));
    let lmsCbrt = float3(signedCbrt(lms.x), signedCbrt(lms.y), signedCbrt(lms.z));
    return float3(dot(OKLAB_M2_R0, lmsCbrt), dot(OKLAB_M2_R1, lmsCbrt), dot(OKLAB_M2_R2, lmsCbrt));
}

[Differentiable]
public float3 oklabToLinear(float3 c) {
    let lmsCbrt = float3(dot(OKLAB_M2_INV_R0, c), dot(OKLAB_M2_INV_R1, c), dot(OKLAB_M2_INV_R2, c));
    let lmsLin = float3(lmsCbrt.x * lmsCbrt.x * lmsCbrt.x,
                        lmsCbrt.y * lmsCbrt.y * lmsCbrt.y,
                        lmsCbrt.z * lmsCbrt.z * lmsCbrt.z);
    return float3(dot(OKLAB_M1_INV_R0, lmsLin),
                  dot(OKLAB_M1_INV_R1, lmsLin),
                  dot(OKLAB_M1_INV_R2, lmsLin));
}

// sRGB ↔ Linear (per-channel piecewise — the standard srgb gamma curve).
float srgbChannelToLinear(float c) {
    return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
}

float linearChannelToSrgb(float c) {
    return c <= 0.0031308 ? c * 12.92 : 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

public float3 srgbToLinear(float3 c) {
    return float3(srgbChannelToLinear(c.r), srgbChannelToLinear(c.g), srgbChannelToLinear(c.b));
}
public float3 linearToSrgb(float3 c) {
    return float3(linearChannelToSrgb(c.r), linearChannelToSrgb(c.g), linearChannelToSrgb(c.b));
}

// Standard luminance from linear-light RGB (Rec. 709 weights).
[Differentiable]
public float luminance(float3 linearRgb) {
    return dot(linearRgb, float3(0.2126, 0.7152, 0.0722));
}

// ─── 24. Tonemapping ───────────────────────────────────────────────────────
// All take linear HDR colour, return linear LDR colour ∈ [0, 1] (approximately;
// some operators slightly exceed). Apply gamma (linearToSrgb) afterwards if
// you're writing to an sRGB display.

[Differentiable]
public float3 reinhardTonemap(float3 c) {
    return c / (c + float3(1.0));
}

// Krzysztof Narkowicz's ACES filmic fit — 1 mad away from the full ACES.
[Differentiable]
public float3 acesTonemap(float3 x) {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

// Hejl-Burgess-Dawson filmic — has its own implicit gamma curve (do *not*
// apply linearToSrgb after this one).
[Differentiable]
public float3 filmicTonemap(float3 c) {
    // 0.004 is the black point: crush near-black to 0 before the curve so the
    // toe doesn't lift shadows. The 6.2 / 0.5 / 1.7 / 0.06 coefficients are
    // HBD's published fit (with baked-in sRGB gamma — see the note above).
    let x = max(float3(0.0), c - float3(0.004));
    return (x * (6.2 * x + 0.5)) / (x * (6.2 * x + 1.7) + 0.06);
}
