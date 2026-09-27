implementing geom;

// ─── 20. BRDFs ─────────────────────────────────────────────────────────────
// All functions take unit-length vectors. Convention:
//   n = surface normal     (points away from surface)
//   v = view direction     (from surface toward camera)
//   l = light direction    (from surface toward light)
//   h = half vector        = normalize(v + l)
// BRDFs return scalar (diffuse / single-channel specular) or float3 (where
// Fresnel makes the result wavelength-dependent). All are [Differentiable]
// for inverse-rendering use.

[Differentiable]
public float lambertDiffuse(float3 n, float3 l) {
    return saturate(dot(n, l));
}

// Energy-normalised so a perfectly white Lambertian surface integrates to 1.
[Differentiable]
public float3 lambertDiffuseEnergy(float3 albedo, float3 n, float3 l) {
    return albedo * (saturate(dot(n, l)) / PI);
}

// Blinn-Phong specular with `shininess` exponent (typical 8–256).
[Differentiable]
public float blinnPhongSpecular(float3 n, float3 v, float3 l, float shininess) {
    let h = normalize(v + l);
    return pow(saturate(dot(n, h)), shininess);
}

// Schlick Fresnel — RGB version. `f0` is the reflectance at normal incidence
// (per channel; 0.04 for dielectrics, the metal's albedo for metals).
[Differentiable]
public float3 fresnelSchlick(float3 f0, float cosTheta) {
    let t = 1.0 - saturate(cosTheta);
    return f0 + (float3(1.0) - f0) * pow5(t);
}

// GGX / Trowbridge-Reitz normal distribution. `roughness` ∈ (0, 1].
[Differentiable]
public float ggxNDF(float3 n, float3 h, float roughness) {
    let a = roughness * roughness;
    let a2 = a * a;
    let nh = saturate(dot(n, h));
    let denom = nh * nh * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-7);
}

// Smith-Schlick geometry term, paired with GGX. `roughness` ∈ (0, 1].
[Differentiable]
public float ggxGeometry(float3 n, float3 v, float3 l, float roughness) {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    let nv = saturate(dot(n, v));
    let nl = saturate(dot(n, l));
    let gv = nv / (nv * (1.0 - k) + k);
    let gl = nl / (nl * (1.0 - k) + k);
    return gv * gl;
}

// D·G·F / (4 (n·v)(n·l)) with the caller's F, so callers can reuse F.
[Differentiable]
float3 cookTorranceSpecularWithFresnel(
    float3 n, float3 v, float3 l, float3 h, float roughness, float3 F
) {
    let nv = saturate(dot(n, v));
    let nl = saturate(dot(n, l));
    let D = ggxNDF(n, h, roughness);
    let G = ggxGeometry(n, v, l, roughness);
    return (D * G) * F / max(4.0 * nv * nl, 1e-7);
}

// Full Cook-Torrance specular BRDF (microfacet GGX + Smith + Schlick Fresnel).
// Returns wavelength-dependent reflectance.
[Differentiable]
public float3 cookTorranceSpecular(float3 n, float3 v, float3 l, float roughness, float3 f0) {
    let h = normalize(v + l);
    let F = fresnelSchlick(f0, saturate(dot(v, h)));
    return cookTorranceSpecularWithFresnel(n, v, l, h, roughness, F);
}

// Metallic-roughness PBR (glTF 2.0 Appendix B). f0 = lerp(0.04, albedo,
// metallic); diffuse is weighted by (1 - F)(1 - metallic) to conserve energy.
[Differentiable]
public float3 pbrMetallicRoughness(
    float3 n, float3 v, float3 l,
    float3 albedo, float metallic, float roughness
) {
    let h = normalize(v + l);
    let f0 = lerp(float3(0.04), albedo, metallic);
    let F = fresnelSchlick(f0, saturate(dot(v, h)));
    let specular = cookTorranceSpecularWithFresnel(n, v, l, h, roughness, F);
    let kD = (float3(1.0) - F) * (1.0 - metallic);
    let diffuse = kD * albedo / PI;
    return (diffuse + specular) * saturate(dot(n, l));
}

// Filament/Shadertoy-style helpers used by the terrain demos. These keep the
// original equations exposed directly for ports that already work in terms of
// NoV/NoL/NoH/LoH and linear roughness.
// Written as explicit multiplies rather than `pow(x, 5)` for the derivative's
// sake. Autodiff of `pow(x, y)` uses the general rule (`pow*y/x` and
// `pow*log(x)`), which divides by x and takes log(x) -- both NaN at x = 0. Here
// x is `1 - VoH`, which is exactly 0 at head-on incidence, so the pow form would
// produce NaN gradients. The multiply chain differentiates to a finite 5*x^4
// everywhere (and costs 3 muls instead of a transcendental on the value path).
[Differentiable]
public float pow5(float x) {
    let x2 = x * x;
    return x2 * x2 * x;
}

[Differentiable]
public float ggxDistributionLinearRoughness(float linearRoughness, float noH) {
    let oneMinusNoH2 = 1.0 - noH * noH;
    let a = noH * linearRoughness;
    let k = linearRoughness / (oneMinusNoH2 + a * a);
    return k * k * (1.0 / PI);
}

[Differentiable]
public float smithGGXCorrelatedVisibility(float linearRoughness, float noV, float noL) {
    let a2 = linearRoughness * linearRoughness;
    let ggxV = noL * sqrt((noV - a2 * noV) * noV + a2);
    let ggxL = noV * sqrt((noL - a2 * noL) * noL + a2);
    return 0.5 / (ggxV + ggxL);
}

[Differentiable]
public float3 fresnelSchlickUnclamped(float3 f0, float voH) {
    return f0 + (float3(1.0) - f0) * pow5(1.0 - voH);
}

[Differentiable]
public float fresnelSchlickScalar(float f0, float f90, float voH) {
    return f0 + (f90 - f0) * pow5(1.0 - voH);
}

[Differentiable]
public float burleyDiffuse(float linearRoughness, float noV, float noL, float loH) {
    let f90 = 0.5 + 2.0 * linearRoughness * loH * loH;
    let lightScatter = fresnelSchlickScalar(1.0, f90, noL);
    let viewScatter = fresnelSchlickScalar(1.0, f90, noV);
    return lightScatter * viewScatter * (1.0 / PI);
}

[Differentiable]
public float lambertBRDF() {
    return 1.0 / PI;
}

[Differentiable]
public float3 shadeBurleyGGX(
    float3 diffuse,
    float3 f0,
    float smoothness,
    float3 n,
    float3 v,
    float3 l,
    float3 lightColor
) {
    let h = normalize(v + l);
    let noV = abs(dot(n, v)) + 1e-5;
    let noL = saturate(dot(n, l));
    let noH = saturate(dot(n, h));
    let loH = saturate(dot(l, h));

    let roughness = 1.0 - smoothness;
    let linearRoughness = roughness * roughness;
    let D = ggxDistributionLinearRoughness(linearRoughness, noH);
    let V = smithGGXCorrelatedVisibility(linearRoughness, noV, noL);
    let F = fresnelSchlickUnclamped(f0, loH);
    let Fr = (D * V) * F;
    let Fd = diffuse * burleyDiffuse(linearRoughness, noV, noL, loH);

    return (Fd + Fr) * lightColor * noL;
}
