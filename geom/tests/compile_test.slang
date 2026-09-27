// Touches every public symbol in `geom`. If this compiles and naga validates
// the generated WGSL, the library's external API is intact.

import geom;

StructuredBuffer<float4> gridFieldData;

// Autodiff smoke tests: forward and backward mode through functions that were
// only ever called at the primal level.
struct TestHelix : ICurve3D {
    [Differentiable] [NoDiffThis]
    float3 eval(float t) { return float3(cos(t), 0.2 * t, sin(t)); }
}
[Differentiable]
float adScene2(float2 p) {
    let q = repeat2d(p, float2(64.0)) + float2(wrapAngle(p.x), 0.0);
    return fillSdf(sdBox(q, float2(10.0)), float3(1.0), 1.5).a
         + strokeSdf(sdHexagonPointy(q, 8.0), float3(1.0), 1.0, 1.5).a
         + vizSdf(sdSegment(q, float2(0.0), float2(5.0, 0.0)), 20.0).x
         + exactLength(q);
}
[Differentiable]
float adScene3(float3 p) {
    let q = repeat3d(p, float3(4.0));
    return sdBox(q, float3(0.5)) + opExtrudeY(sdCircle(q.xz, 0.3), q.y, 0.2)
         + exactLength(q) + perspective(1.0, 1.5, 0.1, 100.0)[0][0] * p.x
         + orthographic(-1, 1, -1, 1, 0.1, 100.0)[2][3] * p.y;
}
[Differentiable]
float adShape<S : IShape3D>(S shape, float3 p) { return shape.distance(p); }

[shader("fragment")]
float4 fsTest(float4 pos : SV_Position) : SV_Target {
    let p = pos.xy - 256.0;

    // §1 constants — fold them into a vector so the optimiser can't strip.
    let consts = PI + TAU + PI_2 + PI_3 + PI_4 + PI_6 + E + PHI + SQRT2 + SQRT3
               + INV_SQRT2 + INV_SQRT3 + DEG_TO_RAD + RAD_TO_DEG
               + COS_30 + SIN_30 + COS_45 + SIN_45 + COS_60 + SIN_60 + TAN_30 + TAN_60;

    // §2 scalar
    let s = saturate(0.7) + sqr(2.0) + cube(2.0)
          + inverseLerp(0.0, 10.0, 3.0) + remap(5.0, 0.0, 10.0, -1.0, 1.0);

    // §3 vector
    let lsq2 = lengthSquared(p);
    let lsq3 = lengthSquared(float3(p, 1.0));
    let cross = cross2d(p, float2(1.0, 0.0));
    let n2 = safeNormalize(p, float2(1.0, 0.0));
    let n3 = safeNormalize(float3(p, 1.0), float3(0.0, 0.0, 1.0));

    // §4 angle / coord
    let theta = wrapAngle(consts);
    let pol = toPolar(p);
    let unp = fromPolar(pol.x, pol.y);

    // §5 transforms
    let R = rotation2d(0.7);
    let pr = rotate2d(p, 0.7);
    let pm = mirror2d(p, float2(1.0, 0.0));
    let pp = repeat2d(p, float2(64.0, 64.0));

    // §6 primitives
    let dCircle  = sdCircle(p, 28.0);
    let dSeg     = sdSegment(p, float2(-50.0, 0.0), float2(50.0, 0.0));
    let dBox     = sdBox(p, float2(40.0, 30.0));
    let dRound   = sdRoundBox(p, float2(40.0, 30.0), 8.0);
    let dHexP    = sdHexagonPointy(p, 24.0);
    let dHexF    = sdHexagonFlat(p, 24.0);
    let dPoly    = sdRegularPolygon(p, 28.0, 5);

    // §7 CSG
    let dU       = opUnion(dCircle, dBox);
    let dI       = opIntersect(dCircle, dBox);
    let dS       = opSubtract(dCircle, dBox);
    let dSU      = opSmoothUnion(dCircle, dHexP, 6.0);
    let dSI      = opSmoothIntersect(dCircle, dHexP, 6.0);
    let dSS      = opSmoothSubtract(dCircle, dHexP, 6.0);
    let dRnd     = opRound(dBox, 4.0);
    let dOn      = opOnion(dCircle, 2.0);

    // §10 hex
    let apo  = hexCircumradiusToApothem(28.0);
    let crc  = hexApothemToCircumradius(apo);
    let pAx  = hexPointyAxialToPixel(float2(2.0, 1.0), 28.0);
    let pAxR = hexPointyPixelToAxial(p, 28.0);
    let fAx  = hexFlatAxialToPixel(float2(2.0, 1.0), 28.0);
    let fAxR = hexFlatPixelToAxial(p, 28.0);
    let snp  = hexAxialRound(float2(1.3, 0.7));
    let hd   = hexAxialDistance(float2(0.0, 0.0), float2(3.0, -1.0));

    // §11 viz
    let fill   = fillSdf(dHexP, float3(0.2, 0.7, 0.9), 1.5);
    let stroke = strokeSdf(dHexP, float3(0.9, 0.2, 0.3), 1.0, 1.5);
    let viz    = vizSdf(dHexP, 20.0);

    // §8-§9 typed shapes + combinators. Build a deeply nested generic and
    // call .distance(p) — exercises every combinator in one expression.
    //   ((Translated(Circle) ⊔smooth Hex) ⊓ RoundBox) − Translated(Box)
    //   wrapped in Rotated, Scaled, Onion.
    let typedScene = onion2(
        scaled2(
            rotated2(
                subtract2(
                    intersect2(
                        smoothUnion2(
                            translated2(Circle(20.0), float2(10.0, 0.0)),
                            HexagonPointy(18.0),
                            6.0
                        ),
                        RoundBox(float2(30.0, 25.0), 4.0)
                    ),
                    translated2(Box2D(float2(8.0, 8.0)), float2(-15.0, 0.0))
                ),
                0.4
            ),
            1.2
        ),
        2.0
    );
    let dTyped = typedScene.distance(p);

    // Each leaf type alone — make sure single-shape calls work too.
    let dCircleT  = Circle(20.0).distance(p);
    let dHexFT    = HexagonFlat(18.0).distance(p);
    let dSegT     = Segment2D(float2(-20.0, 0.0), float2(20.0, 0.0)).distance(p);
    let dRotated  = rotated2(Box2D(float2(15.0, 8.0)), 0.3).distance(p);
    let dSI2      = smoothIntersect2(Circle(20.0), HexagonPointy(18.0), 4.0).distance(p);
    let dSS2      = smoothSubtract2(Circle(20.0), HexagonPointy(12.0), 4.0).distance(p);
    // Operator overloads on IShape2D
    let dOpU2 = (Circle(20.0) | Box2D(float2(15.0))).distance(p);
    let dOpI2 = (Circle(20.0) & Box2D(float2(15.0))).distance(p);
    let dOpS2 = (Circle(20.0) - Box2D(float2(15.0))).distance(p);

    // ─── Phase 3: 3D ──────────────────────────────────────────────────────
    let p3 = float3(p, 0.0);

    // §12 coords
    let sph   = toSpherical(p3);
    let unsph = fromSpherical(sph.x, sph.y, sph.z);
    let cyl   = toCylindrical(p3);
    let uncyl = fromCylindrical(cyl.x, cyl.y, cyl.z);

    // §13 transforms
    let rx    = rotation3dX(0.5);
    let ry    = rotation3dY(0.5);
    let rz    = rotation3dZ(0.5);
    let ra    = rotation3dAxis(float3(0,1,0), 0.5);
    let prX   = rotate3dX(p3, 0.5);
    let prAx  = rotate3dAxis(p3, float3(0,1,0), 0.5);
    let view  = lookAtMatrix(float3(0,0,5), float3(0), float3(0,1,0));
    let proj  = perspective(radians(60.0), 1.6, 0.1, 100.0);
    let ortho = orthographic(-1, 1, -1, 1, 0.1, 100.0);

    // §14 primitives
    let dSph = sdSphere(p3, 1.0);
    let dB3  = sdBox(p3, float3(0.5));
    let dRB3 = sdRoundBox(p3, float3(0.5), 0.1);
    let dEll = sdEllipsoid(p3, float3(1.0, 0.5, 0.7));
    let dCyl = sdCylinder(p3, 0.5, 1.0);
    let dCap = sdCapsule(p3, float3(-1,0,0), float3(1,0,0), 0.3);
    let dTor = sdTorus(p3, 1.0, 0.3);
    let dOct = sdOctahedron(p3, 1.0);
    let dHP  = sdHexPrism(p3, 0.5, 1.0);
    let dPl  = sdPlane(p3, float3(0,1,0), 0.0);

    // §15 domain
    let pr3 = repeat3d(p3, float3(2.0));
    let pm3 = mirror3d(p3, float3(0,1,0));
    let dExt = opExtrudeY(dSph, p3.y, 0.5);
    let pRev = opRevolveY(p3);

    // §16 typed primitives + combinators (deeply nested to exercise specialization)
    let scene3d = onion3(
        scaled3(
            rotatedY(
                subtract3(
                    smoothUnion3(
                        translated3(Sphere(1.0), float3(1.0, 0.0, 0.0)),
                        Box3D(float3(0.6)),
                        0.2
                    ),
                    Cylinder(0.3, 1.5)
                ),
                0.3
            ),
            1.1
        ),
        0.05
    );
    let dScene3d = scene3d.distance(p3);

    let dSI3 = smoothIntersect3(Sphere(1.0), Box3D(float3(0.6)), 0.2).distance(p3);
    let dSS3 = smoothSubtract3(Sphere(1.0), Box3D(float3(0.6)), 0.2).distance(p3);
    let dI3  = intersect3(Sphere(1.0), Torus(1.0, 0.3)).distance(p3);
    let dRX3 = rotatedX(Capsule(float3(-1,0,0), float3(1,0,0), 0.2), 0.5).distance(p3);
    let dRZ3 = rotatedZ(Octahedron(1.0), 0.5).distance(p3);
    let dHexPrism = HexPrism(0.5, 1.0).distance(p3);
    let dPlane = Plane(float3(0,1,0), 0.0).distance(p3);
    // Operator overloads on IShape3D
    let dOpU3 = (Sphere(1.0) | Box3D(float3(0.6))).distance(p3);
    let dOpI3 = (Sphere(1.0) & Box3D(float3(0.6))).distance(p3);
    let dOpS3 = (Sphere(1.0) - Box3D(float3(0.6))).distance(p3);

    // §17 raymarcher (one-shot + two-stage camera)
    let ray = cameraRay3(float2(0,0), float3(0,0,5), float3(0,0,0), float3(0,1,0), radians(60.0), 1.6);
    let cam = buildCameraBasis(float3(0,0,5), float3(0,0,0), float3(0,1,0), radians(60.0), 1.6);
    let ray2 = cameraRayFrom(cam, float2(0.1, 0.2));
    let hit = raymarch3(scene3d, ray, 64, 100.0, 1e-3);
    let hitRaw = raymarchHit3(scene3d, ray2, 64, 100.0, 1e-3);
    let hitRawN = withSurfaceNormal3(scene3d, hitRaw);
    // raymarchFixed3 needs the type spelled out (Slang has no `typeof`).
    let simpleScene = Sphere(1.0);
    let hit2 = raymarchFixed3<Sphere, 32>(simpleScene, ray, 100.0, 1e-3);
    let hit2Raw = raymarchFixedHit3<Sphere, 32>(simpleScene, ray, 100.0, 1e-3);
    // Autodiff gradients
    let g3 = gradient3(simpleScene, p3);
    let g2 = gradient2(Circle(20.0), p);
    let n3a = surfaceNormal3(simpleScene, p3);
    let nrm = estimateNormal3(scene3d, p3, 1e-4);

    // §16 default methods (method-call style) + default params (free + method)
    let nMethod   = simpleScene.surfaceNormal(p3);
    let gMethod   = simpleScene.gradient(p3);
    let enMethod  = simpleScene.estimateNormal(p3);             // method default eps
    let hMethod   = simpleScene.raymarch(ray);                  // method defaults
    let hHitMeth  = simpleScene.raymarchHit(ray2, 48);          // partial override
    let hWithN    = simpleScene.withSurfaceNormal(hHitMeth);
    let g2Method  = Circle(20.0).gradient(p);
    let hDef      = raymarch3(simpleScene, ray);                // free-fn defaults
    let hHitDef   = raymarchHit3(simpleScene, ray2);
    // NB: spell MAX_STEPS explicitly — omitting it to take the default needs
    // Slang 2026.9.1+, but this test must also build on the vendored 2026.7.1.
    let hFixedDef = raymarchFixed3<Sphere, 48>(simpleScene, ray);   // default maxDist/eps
    let enDef     = estimateNormal3(scene3d, p3);               // free-fn default eps
    float3 boxN;
    let boxHit = rayBoxIntersection(float3(0, 0, 3), normalize(float3(0.1, 0.2, -1)), float3(1.0), boxN);
    let stRay = shadertoyCameraRay(45.0, float2(800.0, 600.0), float2(400.0, 300.0));
    let stRot = shadertoyCameraRotation(0.25, -0.4);
    let grid = Grid2D(int2(4, 4));
    let gridWH = Grid2D(4, 4);                                  // (w, h) ctor overload
    let gridIdx = gridIndex(grid, int2(3, 1)) + gridClamp(gridWH, int2(9, -1)).x;
    let gridCell = gridFetchClamped(gridFieldData, grid, int2(1, 2));
    let gridCh = gridChannel<2>(gridCell);
    let gridLinear = gridSampleLinear(gridFieldData, grid, float2(0.35, 0.65));
    let gridCubic = gridSampleCubicChannel<0>(gridFieldData, grid, float2(0.35, 0.65));
    let gridCR = catmullRom(0.0, 1.0, 2.0, 3.0, 0.4);
    let gridH = gridSampleHeight<false>(gridFieldData, grid, float2(0.5))
              + gridSampleHeight<true>(gridFieldData, grid, float2(0.5));
    let gridNormalLinear = gridHeightNormalForward<false>(gridFieldData, grid, float2(0.35, 0.65), float2(1.0 / 4.0));
    let gridNormalCubic = gridHeightNormalForward<true>(gridFieldData, grid, float2(0.35, 0.65), float2(1.0 / 4.0));

    // ─── Phase 4: quaternions, frames, BRDFs ──────────────────────────────
    // §18 quaternions
    let qid = quatIdentity();
    let qa  = quatFromAxisAngle(float3(0, 1, 0), 1.2);
    let qe  = quatFromEuler(float3(0.1, 0.2, 0.3));
    let qft = quatFromTo(float3(0, 0, 1), float3(1, 0, 0));
    let qm  = quatMul(qa, qe);
    let qc  = quatConj(qa);
    let qn  = quatNormalize(qa);
    let qsl = slerpQ(qa, qe, 0.5);
    let qRot = rotateByQuat(qa, p3);
    let qmat = quatToMat3(qa);
    let qfm  = quatFromMat3(qmat);
    let qRotShape = rotatedQ(Sphere(1.0), qa).distance(p3);

    // §19 frames
    let fwd = normalize(float3(0, 0, -1));
    let f1 = frameFromForward(fwd);
    let f2 = frameFromForwardUp(fwd, float3(0, 1, 0));
    let fmat = frameToMatrix(f1);
    let tbn = tangentBasis(nrm);

    // §20 BRDFs
    let lightDir = normalize(float3(0.5, 1, 0.3));
    let viewDir  = normalize(float3(0, 1, 1));
    let lD  = lambertDiffuse(nrm, lightDir);
    let lDe = lambertDiffuseEnergy(float3(0.7, 0.5, 0.3), nrm, lightDir);
    let bps = blinnPhongSpecular(nrm, viewDir, lightDir, 64.0);
    let f0  = float3(0.04);
    let fres = fresnelSchlick(f0, saturate(dot(nrm, viewDir)));
    let D = ggxNDF(nrm, normalize(viewDir + lightDir), 0.4);
    let G = ggxGeometry(nrm, viewDir, lightDir, 0.4);
    let cts = cookTorranceSpecular(nrm, viewDir, lightDir, 0.4, f0);
    let pbr = pbrMetallicRoughness(nrm, viewDir, lightDir, float3(0.7, 0.6, 0.4), 0.2, 0.4);
    let hvec = normalize(viewDir + lightDir);
    let noV = abs(dot(nrm, viewDir)) + 1e-5;
    let noL = saturate(dot(nrm, lightDir));
    let noH = saturate(dot(nrm, hvec));
    let loH = saturate(dot(lightDir, hvec));
    let p5 = pow5(0.7);
    let Dlin = ggxDistributionLinearRoughness(0.16, noH);
    let Vcorr = smithGGXCorrelatedVisibility(0.16, noV, noL);
    let Fuc = fresnelSchlickUnclamped(f0, loH);
    let Fsc = fresnelSchlickScalar(1.0, 0.5, 0.7);
    let Fdb = burleyDiffuse(0.16, noV, noL, loH);
    let Lbrdf = lambertBRDF();
    let shd = shadeBurleyGGX(float3(0.7, 0.5, 0.3), f0, 0.25, nrm, viewDir, lightDir, float3(1.0));
    let phase = phaseRayleigh(0.2) + phaseMie(0.2, 0.6);

    // ─── Phase 5: hashes, noise, colour, tonemap ──────────────────────────
    // §21 hashes
    let h11 = hash11(0.7);
    let h21 = hash21(p);
    let h22 = hash22(p);
    let h31 = hash31(p3);
    let h32 = hash32(p3);
    let h33 = hash33(p3);

    // §22 noise
    let fd  = fade5(0.3) + fade5(p * 0.001).x + fade5(float3(0.1, 0.5, 0.9)).z;
    let v2  = valueNoise2(p);
    let v3  = valueNoise3(p3);
    let pn2 = perlin2(p);
    let pn3 = perlin3(p3);
    let w2  = worley2(p);
    let w3  = worley3(p3);
    let fb2 = fbm2<4>(p, 0.5, 2.0);
    let fb3 = fbm3<4>(p3, 0.5, 2.0);

    // §23 colour
    let rgbIn = float3(0.6, 0.4, 0.7);
    let hsv = rgbToHsv(rgbIn);
    let rgbHsv = hsvToRgb(hsv);
    let hsl = rgbToHsl(rgbIn);
    let rgbHsl = hslToRgb(hsl);
    let oklab = linearToOklab(rgbIn);
    let rgbOklab = oklabToLinear(oklab);
    let lin = srgbToLinear(rgbIn);
    let srgb = linearToSrgb(rgbIn);
    let lum = luminance(rgbIn);

    // §24 tonemap
    let t1 = reinhardTonemap(rgbIn * 5.0);
    let t2 = acesTonemap(rgbIn * 5.0);
    let t3 = filmicTonemap(rgbIn * 5.0);

    // ─── Phase 6: Minkowski elongation + path extrusion ───────────────────
    // §25 elongation
    let pe2 = opElongate2(p, float2(10.0, 5.0));
    let pe3 = opElongate3(p3, float3(0.5, 0.0, 0.5));
    let dEl2 = elongated2(Circle(20.0), float2(30.0, 0.0)).distance(p);
    let dEl3 = elongated3(Sphere(0.4), float3(1.0, 0.0, 0.0)).distance(p3);
    let dEllT = Ellipsoid(float3(1.0, 0.5, 0.7)).distance(p3);
    let dRB3T = RoundBox3D(float3(0.5), 0.1).distance(p3);
    let dUn2  = union2(Circle(20.0), Box2D(float2(15.0))).distance(p);
    let dUn3  = union3(Sphere(1.0), Box3D(float3(0.6))).distance(p3);

    // §26 path extrusion
    LineSegment3D seg;
    seg.a = float3(-1, 0, 0); seg.b = float3(1, 0, 0); seg.upHint = float3(0, 1, 0);
    let dExtSeg = extruded(seg, HexagonPointy(0.2)).distance(p3);
    Polyline3D<4> poly;
    poly.points = { float3(-1, 0, 0), float3(0, 0, 0), float3(0, 1, 0), float3(1, 1, 0) };
    poly.upHint = float3(0, 0, 1);
    let dExtPoly = extruded(poly, Circle(0.1)).distance(p3);
    let pq = seg.query(p3);

    // §27 parametric curves: define a tiny curve and exercise the chain.
    struct CTest : ICurve3D {
        [Differentiable] [NoDiffThis]
        float3 eval(float t) { return float3(cos(t), 0.2 * t, sin(t)); }
    }
    CTest c;
    let pcurve = parametricCurve3D(c, -4.0, 4.0, float3(0, 1, 0));
    let dParam = extruded(pcurve, Circle(0.1)).distance(p3);
    TestHelix th;
    let pcurveN = parametricCurve3DN<TestHelix, 24, 6>(th, -4.0, 4.0, float3(0, 1, 0));
    let dParamN = extruded(pcurveN, HexagonPointy(0.1)).distance(p3);

    // Autodiff smoke tests (forward + backward).
    var dp2 = diffPair(p);
    __bwd_diff(adScene2)(dp2, 1.0);
    let fw2 = __fwd_diff(adScene2)(diffPair(p, float2(1.0, 0.0)));
    var dp3 = diffPair(p3);
    __bwd_diff(adScene3)(dp3, 1.0);
    let fw3 = __fwd_diff(adScene3)(diffPair(p3, float3(0.0, 1.0, 0.0)));
    let fwShape = __fwd_diff(adShape<Extruded<ParametricCurve3D<TestHelix, 16, 8>, HexagonPointy>>)(
        extruded(parametricCurve3D(th, -4.0, 4.0, float3(0, 1, 0)), HexagonPointy(0.1)),
        diffPair(p3, float3(1.0, 0.0, 0.0)));
    let gHelix = extruded(pcurveN, HexagonPointy(0.1)).gradient(p3);

    // §28 phacelle + erosion filter
    let nd       = noised2(p);
    let fnd      = fractalNoised2<4>(p, 1.0, 2.0, 0.5);
    let phacelle = phacelleNoise2(p, float2(1, 0), 1.0, 0.25, 0.5);
    let epDef    = ErosionParams::defaults();
    let eroded   = erosionFilter2<4>(p, fnd, 0.2, epDef);
    let erodedV  = eroded.height + eroded.slope.x + eroded.magnitude + eroded.ridgeMap;

    // Fold everything together so nothing gets dead-code-eliminated.
    // Split into sub-totals — Slang has a type-inference nesting limit that
    // a single 80-term `+` chain blows past.
    let totalA = consts + s + lsq2 + lsq3 + cross
               + n2.x + n3.y + theta + pol.y + unp.x
               + R[0][0] + pr.x + pm.y + pp.x;
    let totalB = dCircle + dSeg + dBox + dRound + dHexP + dHexF + dPoly
               + dU + dI + dS + dSU + dSI + dSS + dRnd + dOn
               + apo + crc + pAx.x + pAxR.y + fAx.y + fAxR.x + snp.x + hd
               + fill.a + stroke.r + viz.b;
    let totalC = dTyped + dCircleT + dHexFT + dSegT + dRotated + dSI2 + dSS2
               + dOpU2 + dOpI2 + dOpS2 + dOpU3 + dOpI3 + dOpS3
               + sph.x + unsph.y + cyl.z + uncyl.x
               + rx[0][0] + ry[1][1] + rz[2][2] + ra[0][1] + prX.y + prAx.x
               + view[0][0] + proj[0][0] + ortho[0][0];
    let totalD = dSph + dB3 + dRB3 + dEll + dCyl + dCap + dTor + dOct + dHP + dPl
               + pr3.x + pm3.y + dExt + pRev.x
               + dScene3d + dSI3 + dSS3 + dI3 + dRX3 + dRZ3 + dHexPrism + dPlane
               + (hit.hit ? 1.0 : 0.0) + hit.t + (hitRaw.hit ? 1.0 : 0.0) + hitRawN.normal.y
               + nrm.x + ray2.direction.x + cam.halfWidth
               + (hit2.hit ? 1.0 : 0.0) + hit2.t + (hit2Raw.hit ? 1.0 : 0.0) + hit2Raw.t
               + g3.x + g2.x + n3a.y
               + nMethod.y + gMethod.x + enMethod.z + hMethod.normal.x + hWithN.t
               + g2Method.y + (hDef.hit ? 1.0 : 0.0) + hHitDef.t + hFixedDef.normal.z + enDef.x
               + boxHit.x + boxHit.y + boxN.x + stRay.z + stRot[0][0];
    let totalE = qid.xyzw.w + qa.xyzw.x + qe.xyzw.y + qft.xyzw.z
               + qm.xyzw.x + qc.xyzw.x + qn.xyzw.x + qsl.xyzw.x
               + qRot.x + qmat[0][0] + qfm.xyzw.x + qRotShape
               + f1.right.x + f2.up.y + fmat[0][0] + tbn[0][0]
               + lD + lDe.x + bps + fres.x + D + G + cts.x + pbr.x
               + p5 + Dlin + Vcorr + Fuc.x + Fsc + Fdb + Lbrdf + shd.x + phase;
    let totalF = h11 + h21 + h22.x + h31 + h32.y + h33.z
               + fd + v2 + v3 + pn2 + pn3 + w2 + w3 + fb2 + fb3
               + hsv.x + rgbHsv.x + hsl.y + rgbHsl.y + oklab.z + rgbOklab.z + lin.x + srgb.x + lum
               + t1.x + t2.y + t3.z;
    let totalG = pe2.x + pe3.y + dEl2 + dEl3 + dExtSeg + dExtPoly
               + pq.perpCoords.x + pq.alongDist + dParam;
    let totalH = nd.x + fnd.y + phacelle.z + erodedV + epDef.strength
               + float(gridIdx) + gridCell.w + gridCh + gridLinear.y + gridCubic
               + gridCR + gridH + gridNormalLinear.y + gridNormalCubic.y;
    let totalI = dEllT + dRB3T + dUn2 + dUn3 + dParamN
               + dp2.d.x + fw2.d + dp3.d.y + fw3.d + fwShape.d + gHelix.z;
    let total = totalI + totalA + totalB + totalC + totalD + totalE + totalF + totalG + totalH;

    return float4(total, total, total, 1.0);
}
