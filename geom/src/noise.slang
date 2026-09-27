implementing geom;

// ─── 21. Hashes ────────────────────────────────────────────────────────────
// PCG-based, stable across runs and platforms. The integer hashes are
// internal — call sites use the float  wrappers below.

uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

uint2 pcgHash2(uint2 v) {
    uint2 r = v * uint2(1664525u, 1013904223u) + uint2(1013904223u, 1664525u);
    r.x += r.y * 1664525u;
    r.y += r.x * 1664525u;
    r ^= r >> 16u;
    r.x += r.y * 1664525u;
    r.y += r.x * 1664525u;
    r ^= r >> 16u;
    return r;
}

uint3 pcgHash3(uint3 v) {
    uint3 r = v * 1664525u + 1013904223u;
    r.x += r.y * r.z;
    r.y += r.z * r.x;
    r.z += r.x * r.y;
    r ^= r >> 16u;
    r.x += r.y * r.z;
    r.y += r.z * r.x;
    r.z += r.x * r.y;
    return r;
}

// Float wrappers — each output uniform in [0, 1). Uses the top 24 bits so the
// float conversion is exact; float(uint) of all 32 bits can round up to 1.0.
static const float HASH24_NORM = 1.0 / 16777216.0;

public float hash11(float x)    { return float(pcgHash(asuint(x)) >> 8u) * HASH24_NORM; }
public float hash21(float2 p)   { return float(pcgHash2(asuint(p)).x >> 8u) * HASH24_NORM; }
public float hash31(float3 p)   { return float(pcgHash3(asuint(p)).x >> 8u) * HASH24_NORM; }

public float2 hash22(float2 p)  { return float2(pcgHash2(asuint(p)) >> 8u)    * HASH24_NORM; }
public float2 hash32(float3 p)  { return float2(pcgHash3(asuint(p)).xy >> 8u) * HASH24_NORM; }
public float3 hash33(float3 p)  { return float3(pcgHash3(asuint(p)) >> 8u)    * HASH24_NORM; }

// ─── 22. Noise ─────────────────────────────────────────────────────────────
// All noise functions are [Differentiable]. Internally they `no_diff()` the
// non-smooth bits — `floor()` for cell indexing, `hash*` for lattice values
// — so autodiff treats them as constants and flows through the smooth
// interpolation between cell corners. Same trick as the path extrusion in §26.

// Ken Perlin's improved fade — C2-continuous, unlike Slang's `smoothstep` (C1).
[Differentiable]
public float fade5(float t) {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}
[Differentiable]
public float2 fade5(float2 t) { return float2(fade5(t.x), fade5(t.y)); }
[Differentiable]
public float3 fade5(float3 t) { return float3(fade5(t.x), fade5(t.y), fade5(t.z)); }

// Value noise: hash at integer lattice points, smooth-blend across the cell.
[Differentiable]
public float valueNoise2(float2 p) {
    let i = no_diff(floor(p));
    let f = p - i;
    let u = fade5(f);
    let a = no_diff(hash21(i + float2(0, 0)));
    let b = no_diff(hash21(i + float2(1, 0)));
    let c = no_diff(hash21(i + float2(0, 1)));
    let d = no_diff(hash21(i + float2(1, 1)));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y) * 2.0 - 1.0;
}

[Differentiable]
public float valueNoise3(float3 p) {
    let i = no_diff(floor(p));
    let f = p - i;
    let u = fade5(f);
    let aaa = no_diff(hash31(i + float3(0,0,0))); let baa = no_diff(hash31(i + float3(1,0,0)));
    let aba = no_diff(hash31(i + float3(0,1,0))); let bba = no_diff(hash31(i + float3(1,1,0)));
    let aab = no_diff(hash31(i + float3(0,0,1))); let bab = no_diff(hash31(i + float3(1,0,1)));
    let abb = no_diff(hash31(i + float3(0,1,1))); let bbb = no_diff(hash31(i + float3(1,1,1)));
    let x00 = lerp(aaa, baa, u.x); let x10 = lerp(aba, bba, u.x);
    let x01 = lerp(aab, bab, u.x); let x11 = lerp(abb, bbb, u.x);
    let y0 = lerp(x00, x10, u.y); let y1 = lerp(x01, x11, u.y);
    return lerp(y0, y1, u.z) * 2.0 - 1.0;
}

// Random gradient on the unit circle / sphere from a hash. Internal helpers.
[Differentiable]
float2 gradHash2(no_diff float2 i) {
    let h = no_diff(hash21(i)) * TAU;
    return float2(cos(h), sin(h));
}
[Differentiable]
float3 gradHash3(no_diff float3 i) {
    let h = no_diff(hash33(i));
    let theta = h.x * TAU;
    let phi = acos(2.0 * h.y - 1.0);
    let s = sin(phi);
    return float3(s * cos(theta), s * sin(theta), cos(phi));
}

// Perlin gradient noise. Output roughly in [-1, 1] (normalised by √2).
[Differentiable]
public float perlin2(float2 p) {
    let i = no_diff(floor(p));
    let f = p - i;
    let u = fade5(f);
    let g00 = gradHash2(i + float2(0, 0));
    let g10 = gradHash2(i + float2(1, 0));
    let g01 = gradHash2(i + float2(0, 1));
    let g11 = gradHash2(i + float2(1, 1));
    let n00 = dot(g00, f - float2(0, 0));
    let n10 = dot(g10, f - float2(1, 0));
    let n01 = dot(g01, f - float2(0, 1));
    let n11 = dot(g11, f - float2(1, 1));
    return lerp(lerp(n00, n10, u.x), lerp(n01, n11, u.x), u.y) * SQRT2;
}

// Unlike `perlin2`, not normalised: output roughly in [-0.87, 0.87]
// (theoretical max √3/2). Multiply by 2/√3 ≈ 1.1547 if you need [-1, 1].
[Differentiable]
public float perlin3(float3 p) {
    let i = no_diff(floor(p));
    let f = p - i;
    let u = fade5(f);
    let g000 = gradHash3(i + float3(0,0,0)); let g100 = gradHash3(i + float3(1,0,0));
    let g010 = gradHash3(i + float3(0,1,0)); let g110 = gradHash3(i + float3(1,1,0));
    let g001 = gradHash3(i + float3(0,0,1)); let g101 = gradHash3(i + float3(1,0,1));
    let g011 = gradHash3(i + float3(0,1,1)); let g111 = gradHash3(i + float3(1,1,1));
    let n000 = dot(g000, f - float3(0,0,0)); let n100 = dot(g100, f - float3(1,0,0));
    let n010 = dot(g010, f - float3(0,1,0)); let n110 = dot(g110, f - float3(1,1,0));
    let n001 = dot(g001, f - float3(0,0,1)); let n101 = dot(g101, f - float3(1,0,1));
    let n011 = dot(g011, f - float3(0,1,1)); let n111 = dot(g111, f - float3(1,1,1));
    let x00 = lerp(n000, n100, u.x); let x10 = lerp(n010, n110, u.x);
    let x01 = lerp(n001, n101, u.x); let x11 = lerp(n011, n111, u.x);
    let y0 = lerp(x00, x10, u.y); let y1 = lerp(x01, x11, u.y);
    return lerp(y0, y1, u.z);
}

// Worley / cellular noise — distance to the nearest of one feature point per
// integer cell. Returns the F1 distance. The `min` propagates as a subgradient.
[Differentiable]
public float worley2(float2 p) {
    let i = no_diff(floor(p));
    let f = p - i;
    var minDist = 1e9;
    [ForceUnroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [ForceUnroll]
        for (int dx = -1; dx <= 1; ++dx) {
            let cell = no_diff(float2(dx, dy));
            let feat = cell + no_diff(hash22(i + cell));
            let v = feat - f;
            minDist = min(minDist, dot(v, v));
        }
    }
    return sqrt(minDist);
}

[Differentiable]
public float worley3(float3 p) {
    let i = no_diff(floor(p));
    let f = p - i;
    var minDist = 1e9;
    [ForceUnroll]
    for (int dz = -1; dz <= 1; ++dz) {
        [ForceUnroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [ForceUnroll]
            for (int dx = -1; dx <= 1; ++dx) {
                let cell = no_diff(float3(dx, dy, dz));
                let feat = cell + no_diff(hash33(i + cell));
                let v = feat - f;
                minDist = min(minDist, dot(v, v));
            }
        }
    }
    return sqrt(minDist);
}

// Fractional Brownian Motion. `OCTAVES` is a generic int — Slang specialises
// the loop to a known count, and `[ForceUnroll]` lets the optimiser unroll it.
// Typical values: 4–8 octaves, gain 0.5, lacunarity 2.0.
[Differentiable]
public float fbm2<let OCTAVES: int>(float2 p, no_diff float gain, no_diff float lacunarity) {
    var sum = 0.0;
    var amp = 0.5;
    var freq = 1.0;
    [ForceUnroll]
    for (int i = 0; i < OCTAVES; ++i) {
        sum += amp * perlin2(p * freq);
        amp *= gain;
        freq *= lacunarity;
    }
    return sum;
}

[Differentiable]
public float fbm3<let OCTAVES: int>(float3 p, no_diff float gain, no_diff float lacunarity) {
    var sum = 0.0;
    var amp = 0.5;
    var freq = 1.0;
    [ForceUnroll]
    for (int i = 0; i < OCTAVES; ++i) {
        sum += amp * perlin3(p * freq);
        amp *= gain;
        freq *= lacunarity;
    }
    return sum;
}
