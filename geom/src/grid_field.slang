implementing geom;

// ─── Sampled 2D grid fields ────────────────────────────────────────────────

public struct Grid2D {
    public int2 size;

    public __init(int2 s) { size = s; }
    public __init(int w, int h) { size = int2(w, h); }
}

public int2 gridClamp(Grid2D grid, int2 p) {
    return clamp(p, int2(0), grid.size - int2(1));
}

public int gridIndex(Grid2D grid, int2 p) {
    let q = gridClamp(grid, p);
    return q.y * grid.size.x + q.x;
}

// CHANNEL is a compile-time constant in [0, 3]; the vector subscript folds to
// the matching component with no runtime branch.
public float gridChannel<let CHANNEL: int>(float4 v) {
    return v[CHANNEL];
}

public float4 gridFetchClamped(StructuredBuffer<float4> data, Grid2D grid, int2 p) {
    return data[gridIndex(grid, p)];
}

public float4 gridSampleLinear(StructuredBuffer<float4> data, Grid2D grid, float2 uv) {
    let p = saturate(uv) * float2(grid.size - int2(1));
    let i0 = int2(floor(p));
    let i1 = min(i0 + int2(1), grid.size - int2(1));
    let b = frac(p);

    let aa = gridFetchClamped(data, grid, i0);
    let ba = gridFetchClamped(data, grid, int2(i1.x, i0.y));
    let ab = gridFetchClamped(data, grid, int2(i0.x, i1.y));
    let bb = gridFetchClamped(data, grid, i1);
    return lerp(lerp(aa, ba, b.x), lerp(ab, bb, b.x), b.y);
}

public float catmullRom(float p0, float p1, float p2, float p3, float t) {
    let t2 = t * t;
    let t3 = t2 * t;
    return 0.5 * (
        2.0 * p1
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    );
}

public float gridSampleCubicChannel<let CHANNEL: int>(StructuredBuffer<float4> data, Grid2D grid, float2 uv) {
    let p = saturate(uv) * float2(grid.size - int2(1));
    let i = int2(floor(p));
    let b = frac(p);

    var row = float4(0.0);
    [ForceUnroll]
    for (int j = 0; j < 4; ++j) {
        let y = i.y + j - 1;
        let v0 = gridChannel<CHANNEL>(gridFetchClamped(data, grid, int2(i.x - 1, y)));
        let v1 = gridChannel<CHANNEL>(gridFetchClamped(data, grid, int2(i.x + 0, y)));
        let v2 = gridChannel<CHANNEL>(gridFetchClamped(data, grid, int2(i.x + 1, y)));
        let v3 = gridChannel<CHANNEL>(gridFetchClamped(data, grid, int2(i.x + 2, y)));
        row[j] = catmullRom(v0, v1, v2, v3, b.x);
    }

    return catmullRom(row.x, row.y, row.z, row.w, b.y);
}

public float gridSampleHeight<let CUBIC_HEIGHT: bool>(
    StructuredBuffer<float4> data,
    Grid2D grid,
    float2 uv
) {
    return CUBIC_HEIGHT ? gridSampleCubicChannel<0>(data, grid, uv) : gridSampleLinear(data, grid, uv).x;
}

public float3 gridHeightNormalForward<let CUBIC_HEIGHT: bool>(
    StructuredBuffer<float4> data,
    Grid2D grid,
    float2 uv,
    float2 uvStep
) {
    let h0 = gridSampleHeight<CUBIC_HEIGHT>(data, grid, uv);
    let h1 = gridSampleHeight<CUBIC_HEIGHT>(data, grid, uv + float2(uvStep.x, 0.0));
    let h2 = gridSampleHeight<CUBIC_HEIGHT>(data, grid, uv + float2(0.0, uvStep.y));
    let v1 = float3(uvStep.x, 0.0, h1 - h0);
    let v2 = float3(0.0, uvStep.y, h2 - h0);
    return normalize(cross(v1, v2)).xzy;
}
