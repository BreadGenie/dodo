export const INGEST_LINEAR_WGSL = `
@group(0) @binding(0) var srcFrame: texture_external;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var fullLinearOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var inferOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var fgfGuideOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var prevLumaTex: texture_2d<f32>;
@group(0) @binding(6) var currLumaOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var<storage, read_write> motionAccum: array<atomic<u32>>;

fn srgbToLinear(c: vec3f) -> vec3f {
  let lo = c / 12.92;
  let hi = pow((c + vec3f(0.055)) / 1.055, vec3f(2.4));
  return select(hi, lo, c <= vec3f(0.04045));
}

fn luma709(rgb: vec3f) -> f32 {
  return dot(rgb, vec3f(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let fullDims = textureDimensions(fullLinearOut);
  if (gid.x < fullDims.x && gid.y < fullDims.y) {
    let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(fullDims);
    let srgb = clamp(textureSampleBaseClampToEdge(srcFrame, linearSampler, uv).rgb, vec3f(0.0), vec3f(1.0));
    let lin = srgbToLinear(srgb);
    textureStore(fullLinearOut, vec2i(gid.xy), vec4f(lin, 1.0));
  }

  let fgfDims = textureDimensions(fgfGuideOut);
  if (gid.x < fgfDims.x && gid.y < fgfDims.y) {
    let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(fgfDims);
    let srgb = clamp(textureSampleBaseClampToEdge(srcFrame, linearSampler, uv).rgb, vec3f(0.0), vec3f(1.0));
    let lin = srgbToLinear(srgb);
    let l = luma709(lin);
    textureStore(fgfGuideOut, vec2i(gid.xy), vec4f(lin, l));
  }

  let inferDims = textureDimensions(inferOut);
  if (gid.x < inferDims.x && gid.y < inferDims.y) {
    let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(inferDims);
    let srgb = clamp(textureSampleBaseClampToEdge(srcFrame, linearSampler, uv).rgb, vec3f(0.0), vec3f(1.0));
    let lin = srgbToLinear(srgb);
    let currL = luma709(lin);
    let prevL = textureLoad(prevLumaTex, vec2i(gid.xy), 0).r;
    textureStore(inferOut, vec2i(gid.xy), vec4f(lin, 1.0));
    textureStore(currLumaOut, vec2i(gid.xy), vec4f(currL, 0.0, 0.0, 1.0));
    let diffQ = u32(clamp(abs(currL - prevL), 0.0, 1.0) * 1024.0);
    atomicAdd(&motionAccum[0], diffQ);
    atomicAdd(&motionAccum[1], 1u);
  }
}
`

export const FGF_STATS_WGSL = `
@group(0) @binding(0) var guideTex: texture_2d<f32>;
@group(0) @binding(1) var coarseAlphaTex: texture_2d<f32>;
@group(0) @binding(2) var linearSampler: sampler;
@group(0) @binding(3) var stats0Out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var stats1Out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var stats2Out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var stats3Out: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = vec2i(textureDimensions(stats0Out));
  let coord = vec2i(gid.xy);
  if (coord.x >= dims.x || coord.y >= dims.y) {
    return;
  }
  let guideRgb = textureLoad(guideTex, coord, 0).rgb;
  let g = sqrt(max(guideRgb, vec3f(1e-6)));
  let uv = (vec2f(coord) + vec2f(0.5)) / vec2f(dims);
  let p = clamp(textureSampleLevel(coarseAlphaTex, linearSampler, uv, 0.0).r, 0.0, 1.0);
  textureStore(stats0Out, coord, vec4f(g, p));
  textureStore(stats1Out, coord, vec4f(g * p, 0.0));
  textureStore(stats2Out, coord, vec4f(g * g, g.r * g.g));
  textureStore(stats3Out, coord, vec4f(g.r * g.b, g.g * g.b, 0.0, 0.0));
}
`

export const FGF_BOX4_H_WGSL = `
struct FgfBoxParams {
  radius: i32,
  pad0: i32,
  pad1: i32,
  pad2: i32,
}

@group(0) @binding(0) var<uniform> params: FgfBoxParams;
@group(0) @binding(1) var src0Tex: texture_2d<f32>;
@group(0) @binding(2) var src1Tex: texture_2d<f32>;
@group(0) @binding(3) var src2Tex: texture_2d<f32>;
@group(0) @binding(4) var src3Tex: texture_2d<f32>;
@group(0) @binding(5) var dst0Tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var dst1Tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var dst2Tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var dst3Tex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = vec2i(textureDimensions(dst0Tex));
  let coord = vec2i(gid.xy);
  if (coord.x >= dims.x || coord.y >= dims.y) {
    return;
  }
  let r = max(1, params.radius);
  var sum0 = vec4f(0.0);
  var sum1 = vec4f(0.0);
  var sum2 = vec4f(0.0);
  var sum3 = vec4f(0.0);
  var count = 0.0;
  for (var dx = -r; dx <= r; dx = dx + 1) {
    let clamped = clamp(vec2i(coord.x + dx, coord.y), vec2i(0), dims - vec2i(1));
    sum0 = sum0 + textureLoad(src0Tex, clamped, 0);
    sum1 = sum1 + textureLoad(src1Tex, clamped, 0);
    sum2 = sum2 + textureLoad(src2Tex, clamped, 0);
    sum3 = sum3 + textureLoad(src3Tex, clamped, 0);
    count = count + 1.0;
  }
  let invCount = 1.0 / max(count, 1.0);
  textureStore(dst0Tex, coord, sum0 * invCount);
  textureStore(dst1Tex, coord, sum1 * invCount);
  textureStore(dst2Tex, coord, sum2 * invCount);
  textureStore(dst3Tex, coord, sum3 * invCount);
}
`

export const FGF_BOX4_V_WGSL = `
struct FgfBoxParams {
  radius: i32,
  pad0: i32,
  pad1: i32,
  pad2: i32,
}

@group(0) @binding(0) var<uniform> params: FgfBoxParams;
@group(0) @binding(1) var src0Tex: texture_2d<f32>;
@group(0) @binding(2) var src1Tex: texture_2d<f32>;
@group(0) @binding(3) var src2Tex: texture_2d<f32>;
@group(0) @binding(4) var src3Tex: texture_2d<f32>;
@group(0) @binding(5) var dst0Tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var dst1Tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var dst2Tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var dst3Tex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = vec2i(textureDimensions(dst0Tex));
  let coord = vec2i(gid.xy);
  if (coord.x >= dims.x || coord.y >= dims.y) {
    return;
  }
  let r = max(1, params.radius);
  var sum0 = vec4f(0.0);
  var sum1 = vec4f(0.0);
  var sum2 = vec4f(0.0);
  var sum3 = vec4f(0.0);
  var count = 0.0;
  for (var dy = -r; dy <= r; dy = dy + 1) {
    let clamped = clamp(vec2i(coord.x, coord.y + dy), vec2i(0), dims - vec2i(1));
    sum0 = sum0 + textureLoad(src0Tex, clamped, 0);
    sum1 = sum1 + textureLoad(src1Tex, clamped, 0);
    sum2 = sum2 + textureLoad(src2Tex, clamped, 0);
    sum3 = sum3 + textureLoad(src3Tex, clamped, 0);
    count = count + 1.0;
  }
  let invCount = 1.0 / max(count, 1.0);
  textureStore(dst0Tex, coord, sum0 * invCount);
  textureStore(dst1Tex, coord, sum1 * invCount);
  textureStore(dst2Tex, coord, sum2 * invCount);
  textureStore(dst3Tex, coord, sum3 * invCount);
}
`

export const FGF_BOX_H_WGSL = `
struct FgfBoxParams {
  radius: i32,
  pad0: i32,
  pad1: i32,
  pad2: i32,
}

@group(0) @binding(0) var<uniform> params: FgfBoxParams;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var dstTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = vec2i(textureDimensions(dstTex));
  let coord = vec2i(gid.xy);
  if (coord.x >= dims.x || coord.y >= dims.y) {
    return;
  }
  let r = max(1, params.radius);
  var sum = vec4f(0.0);
  var count = 0.0;
  for (var dx = -r; dx <= r; dx = dx + 1) {
    let clamped = clamp(vec2i(coord.x + dx, coord.y), vec2i(0), dims - vec2i(1));
    sum = sum + textureLoad(srcTex, clamped, 0);
    count = count + 1.0;
  }
  textureStore(dstTex, coord, sum / max(count, 1.0));
}
`

export const FGF_BOX_V_WGSL = `
struct FgfBoxParams {
  radius: i32,
  pad0: i32,
  pad1: i32,
  pad2: i32,
}

@group(0) @binding(0) var<uniform> params: FgfBoxParams;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var dstTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = vec2i(textureDimensions(dstTex));
  let coord = vec2i(gid.xy);
  if (coord.x >= dims.x || coord.y >= dims.y) {
    return;
  }
  let r = max(1, params.radius);
  var sum = vec4f(0.0);
  var count = 0.0;
  for (var dy = -r; dy <= r; dy = dy + 1) {
    let clamped = clamp(vec2i(coord.x, coord.y + dy), vec2i(0), dims - vec2i(1));
    sum = sum + textureLoad(srcTex, clamped, 0);
    count = count + 1.0;
  }
  textureStore(dstTex, coord, sum / max(count, 1.0));
}
`

export const FGF_SOLVE_AB_WGSL = `
struct FgfSolveParams {
  eps: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
}

@group(0) @binding(0) var<uniform> params: FgfSolveParams;
@group(0) @binding(1) var meanIpTex: texture_2d<f32>;
@group(0) @binding(2) var meanIProdTex: texture_2d<f32>;
@group(0) @binding(3) var meanIIaTex: texture_2d<f32>;
@group(0) @binding(4) var meanIIbTex: texture_2d<f32>;
@group(0) @binding(5) var abOut: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = vec2i(textureDimensions(abOut));
  let coord = vec2i(gid.xy);
  if (coord.x >= dims.x || coord.y >= dims.y) {
    return;
  }
  let m0 = textureLoad(meanIpTex, coord, 0);
  let m1 = textureLoad(meanIProdTex, coord, 0);
  let m2 = textureLoad(meanIIaTex, coord, 0);
  let m3 = textureLoad(meanIIbTex, coord, 0);

  let meanR = m0.x;
  let meanG = m0.y;
  let meanB = m0.z;
  let meanP = m0.w;

  let covRp = m1.x - meanR * meanP;
  let covGp = m1.y - meanG * meanP;
  let covBp = m1.z - meanB * meanP;

  let eps = max(params.eps, 1e-6);
  let varRr = max(m2.x - meanR * meanR, 0.0) + eps;
  let varGg = max(m2.y - meanG * meanG, 0.0) + eps;
  let varBb = max(m2.z - meanB * meanB, 0.0) + eps;
  let varRg = m2.w - meanR * meanG;
  let varRb = m3.x - meanR * meanB;
  let varGb = m3.y - meanG * meanB;

  let cRr = varGg * varBb - varGb * varGb;
  let cRg = varRb * varGb - varRg * varBb;
  let cRb = varRg * varGb - varRb * varGg;
  let cGg = varRr * varBb - varRb * varRb;
  let cGb = varRg * varRb - varRr * varGb;
  let cBb = varRr * varGg - varRg * varRg;

  let det = max(varRr * cRr + varRg * cRg + varRb * cRb, 1e-12);
  let invDet = 1.0 / det;

  let ar = (cRr * covRp + cRg * covGp + cRb * covBp) * invDet;
  let ag = (cRg * covRp + cGg * covGp + cGb * covBp) * invDet;
  let ab = (cRb * covRp + cGb * covGp + cBb * covBp) * invDet;
  let b = meanP - (ar * meanR + ag * meanG + ab * meanB);

  textureStore(abOut, coord, vec4f(ar, ag, ab, b));
}
`

export const FGF_APPLY_WGSL = `
@group(0) @binding(0) var fullLinearTex: texture_2d<f32>;
@group(0) @binding(1) var meanAbTex: texture_2d<f32>;
@group(0) @binding(2) var linearSampler: sampler;
@group(0) @binding(3) var alphaHiOut: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = textureDimensions(alphaHiOut);
  if (gid.x >= dims.x || gid.y >= dims.y) {
    return;
  }
  let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(dims);
  let rgb = textureLoad(fullLinearTex, vec2i(gid.xy), 0).rgb;
  let g = sqrt(max(rgb, vec3f(1e-6)));
  let ab = textureSampleLevel(meanAbTex, linearSampler, uv, 0.0);
  let alphaHi = clamp(dot(ab.rgb, g) + ab.a, 0.0, 1.0);
  textureStore(alphaHiOut, vec2i(gid.xy), vec4f(alphaHi, 0.0, 0.0, 1.0));
}
`

export const ISLAND_SEED_WGSL = `
@group(0) @binding(0) var alphaHiTex: texture_2d<f32>;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var islandOut: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = vec2i(textureDimensions(islandOut));
  let coord = vec2i(gid.xy);
  if (coord.x >= dims.x || coord.y >= dims.y) {
    return;
  }
  let fdims = vec2f(dims);
  let stepUv = vec2f(1.0) / fdims;
  let baseUv = (vec2f(coord) + vec2f(0.5)) / fdims;

  var min5 = 1.0;
  var min3 = 1.0;
  var max3 = 0.0;
  var centerA = 0.0;

  for (var dy = -2; dy <= 2; dy = dy + 1) {
    for (var dx = -2; dx <= 2; dx = dx + 1) {
      let sampleUv = clamp(baseUv + vec2f(f32(dx), f32(dy)) * stepUv, vec2f(0.0), vec2f(1.0));
      let a = clamp(textureSampleLevel(alphaHiTex, linearSampler, sampleUv, 0.0).r, 0.0, 1.0);
      min5 = min(min5, a);
      if (abs(dx) <= 1 && abs(dy) <= 1) {
        min3 = min(min3, a);
        max3 = max(max3, a);
      }
      if (dx == 0 && dy == 0) {
        centerA = a;
      }
    }
  }

  let yNorm = (f32(coord.y) + 0.5) / f32(dims.y);
  let seed = select(
    0.0,
    1.0,
    (min5 >= 0.70) ||
      (min3 >= 0.78 && yNorm > 0.18) ||
      (min3 >= 0.55 && yNorm > 0.74) ||
      (centerA >= 0.88 && yNorm > 0.22)
  );
  let support = select(0.0, 1.0, max3 >= 0.10);
  textureStore(islandOut, coord, vec4f(seed, support, 0.0, 1.0));
}
`

export const ISLAND_GROW_WGSL = `
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var dstTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = vec2i(textureDimensions(dstTex));
  let coord = vec2i(gid.xy);
  if (coord.x >= dims.x || coord.y >= dims.y) {
    return;
  }
  let center = textureLoad(srcTex, coord, 0);
  var best = center.r;
  for (var dy = -1; dy <= 1; dy = dy + 1) {
    for (var dx = -1; dx <= 1; dx = dx + 1) {
      let clamped = clamp(coord + vec2i(dx, dy), vec2i(0), dims - vec2i(1));
      best = max(best, textureLoad(srcTex, clamped, 0).r);
    }
  }
  textureStore(dstTex, coord, vec4f(best * center.g, center.g, 0.0, 1.0));
}
`

export const TEMPORAL_STABILIZE_WGSL = `
struct TemporalParams {
  resetHistory: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}

@group(0) @binding(0) var<uniform> params: TemporalParams;
@group(0) @binding(1) var alphaHiTex: texture_2d<f32>;
@group(0) @binding(2) var islandTex: texture_2d<f32>;
@group(0) @binding(3) var linearSampler: sampler;
@group(0) @binding(4) var currLinearTex: texture_2d<f32>;
@group(0) @binding(5) var prevLinearTex: texture_2d<f32>;
@group(0) @binding(6) var prevAlphaStableTex: texture_2d<f32>;
@group(0) @binding(7) var alphaStableOut: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = vec2i(textureDimensions(alphaStableOut));
  let coord = vec2i(gid.xy);
  if (coord.x >= dims.x || coord.y >= dims.y) {
    return;
  }
  let rawAlpha = clamp(textureLoad(alphaHiTex, coord, 0).r, 0.0, 1.0);
  let centerRgb = textureLoad(currLinearTex, coord, 0).rgb;
  let centerLuma = dot(centerRgb, vec3f(0.2126, 0.7152, 0.0722));
  let darkBoost = mix(1.0, 2.5, 1.0 - smoothstep(0.03, 0.16, centerLuma));
  let boostedAlpha = (rawAlpha * darkBoost) / max(rawAlpha * darkBoost + (1.0 - rawAlpha), 1e-5);
  let uv = (vec2f(coord) + vec2f(0.5)) / vec2f(dims);
  let connected = textureSampleLevel(islandTex, linearSampler, uv, 0.0).r;
  let islandGate = smoothstep(0.05, 0.55, connected);
  let gatedCurr = smoothstep(0.03, 0.94, clamp(boostedAlpha * islandGate, 0.0, 1.0));

  if (params.resetHistory != 0u) {
    textureStore(alphaStableOut, coord, vec4f(gatedCurr, 0.0, 0.0, 1.0));
    return;
  }

  var meanDiff = vec3f(0.0);
  for (var dy = -1; dy <= 1; dy = dy + 1) {
    for (var dx = -1; dx <= 1; dx = dx + 1) {
      let clamped = clamp(coord + vec2i(dx, dy), vec2i(0), dims - vec2i(1));
      let c = sqrt(max(textureLoad(currLinearTex, clamped, 0).rgb, vec3f(1e-6)));
      let p = sqrt(max(textureLoad(prevLinearTex, clamped, 0).rgb, vec3f(1e-6)));
      meanDiff = meanDiff + (c - p);
    }
  }
  let motion = length(meanDiff / 9.0);
  let prevAlpha = textureLoad(prevAlphaStableTex, coord, 0).r;
  let motionW = smoothstep(0.010, 0.038, motion);
  let blend = mix(0.18, 0.98, motionW);
  let stableAlpha = mix(prevAlpha, gatedCurr, blend);
  textureStore(alphaStableOut, coord, vec4f(stableAlpha, 0.0, 0.0, 1.0));
}
`

export const BG_PREPASS_WGSL = `
@group(0) @binding(0) var fullLinearTex: texture_2d<f32>;
@group(0) @binding(1) var alphaHiTex: texture_2d<f32>;
@group(0) @binding(2) var linearSampler: sampler;
@group(0) @binding(3) var bgWeightedOut: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = textureDimensions(bgWeightedOut);
  if (gid.x >= dims.x || gid.y >= dims.y) {
    return;
  }
  let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(dims);
  let lin = textureSampleLevel(fullLinearTex, linearSampler, uv, 0.0).rgb;
  let alphaHi = textureSampleLevel(alphaHiTex, linearSampler, uv, 0.0).r;
  let bgW = 1.0 - smoothstep(0.02, 0.45, alphaHi);
  textureStore(bgWeightedOut, vec2i(gid.xy), vec4f(lin * bgW, bgW));
}
`

export const VOGEL_BOKEH_WGSL = `
struct BokehParams {
  radiusPx: f32,
  bokehBoost: f32,
  pad0: f32,
  pad1: f32,
}

@group(0) @binding(0) var<uniform> params: BokehParams;
@group(0) @binding(1) var bgWeightedTex: texture_2d<f32>;
@group(0) @binding(2) var linearSampler: sampler;
@group(0) @binding(3) var bokehOut: texture_storage_2d<rgba16float, write>;

fn luma709(rgb: vec3f) -> f32 {
  return dot(rgb, vec3f(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = textureDimensions(bokehOut);
  if (gid.x >= dims.x || gid.y >= dims.y) {
    return;
  }
  let texel = vec2f(1.0) / vec2f(dims);
  let uv = (vec2f(gid.xy) + vec2f(0.5)) * texel;
  let goldenAngle = 2.39996323;
  let sampleCount = 24;

  var rgbSum = vec3f(0.0);
  var wSum = 0.0;

  for (var i = 0; i < sampleCount; i = i + 1) {
    let fi = f32(i) + 0.5;
    let r = sqrt(fi / f32(sampleCount)) * params.radiusPx;
    let theta = fi * goldenAngle;
    let offset = vec2f(cos(theta), sin(theta)) * r * texel;
    let s = textureSampleLevel(bgWeightedTex, linearSampler, clamp(uv + offset, vec2f(0.0), vec2f(1.0)), 0.0);
    let bgW = max(s.a, 0.0);
    let rgb = s.rgb / max(bgW, 1e-4);
    let lumW = 1.0 + params.bokehBoost * smoothstep(0.6, 1.0, luma709(rgb));
    let w = bgW * lumW;
    rgbSum = rgbSum + rgb * w;
    wSum = wSum + w;
  }

  let resolved = rgbSum / max(wSum, 1e-4);
  let valid = select(0.0, 1.0, wSum > 1e-4);
  textureStore(bokehOut, vec2i(gid.xy), vec4f(resolved * valid, valid));
}
`

export const VOGEL_BOKEH_UPSAMPLE_WGSL = `
@group(0) @binding(0) var lowResTex: texture_2d<f32>;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var fullOut: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = textureDimensions(fullOut);
  if (gid.x >= dims.x || gid.y >= dims.y) {
    return;
  }
  let lowDims = vec2f(textureDimensions(lowResTex));
  let texel = vec2f(1.0) / lowDims;
  let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(dims);

  var acc = vec4f(0.0);
  acc = acc + textureSampleLevel(lowResTex, linearSampler, clamp(uv + texel * vec2f(-1.0, -1.0), vec2f(0.0), vec2f(1.0)), 0.0) * 1.0;
  acc = acc + textureSampleLevel(lowResTex, linearSampler, clamp(uv + texel * vec2f(0.0, -1.0), vec2f(0.0), vec2f(1.0)), 0.0) * 2.0;
  acc = acc + textureSampleLevel(lowResTex, linearSampler, clamp(uv + texel * vec2f(1.0, -1.0), vec2f(0.0), vec2f(1.0)), 0.0) * 1.0;
  acc = acc + textureSampleLevel(lowResTex, linearSampler, clamp(uv + texel * vec2f(-1.0, 0.0), vec2f(0.0), vec2f(1.0)), 0.0) * 2.0;
  acc = acc + textureSampleLevel(lowResTex, linearSampler, clamp(uv, vec2f(0.0), vec2f(1.0)), 0.0) * 4.0;
  acc = acc + textureSampleLevel(lowResTex, linearSampler, clamp(uv + texel * vec2f(1.0, 0.0), vec2f(0.0), vec2f(1.0)), 0.0) * 2.0;
  acc = acc + textureSampleLevel(lowResTex, linearSampler, clamp(uv + texel * vec2f(-1.0, 1.0), vec2f(0.0), vec2f(1.0)), 0.0) * 1.0;
  acc = acc + textureSampleLevel(lowResTex, linearSampler, clamp(uv + texel * vec2f(0.0, 1.0), vec2f(0.0), vec2f(1.0)), 0.0) * 2.0;
  acc = acc + textureSampleLevel(lowResTex, linearSampler, clamp(uv + texel * vec2f(1.0, 1.0), vec2f(0.0), vec2f(1.0)), 0.0) * 1.0;

  let avg = acc / 16.0;
  let rgb = avg.rgb / max(avg.a, 1e-4);
  textureStore(fullOut, vec2i(gid.xy), vec4f(rgb, avg.a));
}
`

export const DUAL_KAWASE_DOWN_WGSL = `
struct KawaseParams {
  offsetScale: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
}

@group(0) @binding(0) var<uniform> params: KawaseParams;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var linearSampler: sampler;
@group(0) @binding(3) var dstTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = textureDimensions(dstTex);
  if (gid.x >= dims.x || gid.y >= dims.y) {
    return;
  }
  let srcDims = vec2f(textureDimensions(srcTex));
  let hp = (vec2f(0.5) / srcDims) * max(0.5, params.offsetScale);
  let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(dims);

  var acc = textureSampleLevel(srcTex, linearSampler, uv, 0.0) * 4.0;
  acc = acc + textureSampleLevel(srcTex, linearSampler, clamp(uv - hp, vec2f(0.0), vec2f(1.0)), 0.0);
  acc = acc + textureSampleLevel(srcTex, linearSampler, clamp(uv + hp, vec2f(0.0), vec2f(1.0)), 0.0);
  acc = acc + textureSampleLevel(srcTex, linearSampler, clamp(uv + vec2f(hp.x, -hp.y), vec2f(0.0), vec2f(1.0)), 0.0);
  acc = acc + textureSampleLevel(srcTex, linearSampler, clamp(uv - vec2f(hp.x, -hp.y), vec2f(0.0), vec2f(1.0)), 0.0);

  textureStore(dstTex, vec2i(gid.xy), acc / 8.0);
}
`

export const DUAL_KAWASE_UP_WGSL = `
struct KawaseParams {
  offsetScale: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
}

@group(0) @binding(0) var<uniform> params: KawaseParams;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var linearSampler: sampler;
@group(0) @binding(3) var dstTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = textureDimensions(dstTex);
  if (gid.x >= dims.x || gid.y >= dims.y) {
    return;
  }
  let srcDims = vec2f(textureDimensions(srcTex));
  let hp = (vec2f(0.5) / srcDims) * max(0.5, params.offsetScale);
  let uv = (vec2f(gid.xy) + vec2f(0.5)) / vec2f(dims);

  var acc = textureSampleLevel(srcTex, linearSampler, clamp(uv + vec2f(-hp.x * 2.0, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
  acc = acc + textureSampleLevel(srcTex, linearSampler, clamp(uv + vec2f(-hp.x, hp.y), vec2f(0.0), vec2f(1.0)), 0.0) * 2.0;
  acc = acc + textureSampleLevel(srcTex, linearSampler, clamp(uv + vec2f(0.0, hp.y * 2.0), vec2f(0.0), vec2f(1.0)), 0.0);
  acc = acc + textureSampleLevel(srcTex, linearSampler, clamp(uv + vec2f(hp.x, hp.y), vec2f(0.0), vec2f(1.0)), 0.0) * 2.0;
  acc = acc + textureSampleLevel(srcTex, linearSampler, clamp(uv + vec2f(hp.x * 2.0, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
  acc = acc + textureSampleLevel(srcTex, linearSampler, clamp(uv + vec2f(hp.x, -hp.y), vec2f(0.0), vec2f(1.0)), 0.0) * 2.0;
  acc = acc + textureSampleLevel(srcTex, linearSampler, clamp(uv + vec2f(0.0, -hp.y * 2.0), vec2f(0.0), vec2f(1.0)), 0.0);
  acc = acc + textureSampleLevel(srcTex, linearSampler, clamp(uv + vec2f(-hp.x, -hp.y), vec2f(0.0), vec2f(1.0)), 0.0) * 2.0;

  textureStore(dstTex, vec2i(gid.xy), acc / 12.0);
}
`

export const FINAL_COMPOSITE_WGSL = `
struct CompositeParams {
  effectMode: f32,
  edgeWrapStrength: f32,
  ditherEnabled: f32,
  hasDeltaFg: f32,
  coverScaleOffset: vec4f,
  hasBgImage: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
}

struct VsOut {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
}

@group(0) @binding(0) var<uniform> params: CompositeParams;
@group(0) @binding(1) var fullLinearTex: texture_2d<f32>;
@group(0) @binding(2) var alphaHiTex: texture_2d<f32>;
@group(0) @binding(3) var bgBlurredTex: texture_2d<f32>;
@group(0) @binding(4) var bgImageTex: texture_2d<f32>;
@group(0) @binding(5) var deltaFgTex: texture_2d<f32>;
@group(0) @binding(6) var linearSampler: sampler;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var pos = array<vec2f, 3>(
    vec2f(-1.0, -1.0),
    vec2f(3.0, -1.0),
    vec2f(-1.0, 3.0)
  );
  var outPos = pos[vid];
  var result: VsOut;
  result.position = vec4f(outPos, 0.0, 1.0);
  result.uv = vec2f(outPos.x * 0.5 + 0.5, 0.5 - outPos.y * 0.5);
  return result;
}

fn srgbToLinear(c: vec3f) -> vec3f {
  let lo = c / 12.92;
  let hi = pow((c + vec3f(0.055)) / 1.055, vec3f(2.4));
  return select(hi, lo, c <= vec3f(0.04045));
}

fn linearToSrgb(c: vec3f) -> vec3f {
  let clamped = clamp(c, vec3f(0.0), vec3f(1.0));
  let lo = clamped * 12.92;
  let hi = 1.055 * pow(clamped, vec3f(1.0 / 2.4)) - vec3f(0.055);
  return select(hi, lo, clamped <= vec3f(0.0031308));
}

fn interleavedGradientNoise(px: vec2f) -> f32 {
  return fract(52.9829189 * fract(dot(px, vec2f(0.06711056, 0.00583715)))) - 0.5;
}

@fragment
fn fs_main(inData: VsOut) -> @location(0) vec4f {
  let srcRgb = textureSampleLevel(fullLinearTex, linearSampler, inData.uv, 0.0).rgb;

  var finalLinear = srcRgb;
  if (params.effectMode > 0.5) {
    let alphaHi = clamp(textureSampleLevel(alphaHiTex, linearSampler, inData.uv, 0.0).r, 0.0, 1.0);
    let blurredRaw = textureSampleLevel(bgBlurredTex, linearSampler, inData.uv, 0.0);
    let bEst = blurredRaw.rgb / max(blurredRaw.a, 1e-4);

    var bgLinear = bEst;
    if (params.effectMode > 1.5 && params.hasBgImage > 0.5) {
      let coverUv = clamp(inData.uv * params.coverScaleOffset.xy + params.coverScaleOffset.zw, vec2f(0.0), vec2f(1.0));
      bgLinear = srgbToLinear(textureSampleLevel(bgImageTex, linearSampler, coverUv, 0.0).rgb);
    }

    let edgeBand = smoothstep(0.02, 0.25, alphaHi) * (1.0 - smoothstep(0.75, 0.98, alphaHi));
    let isVirtualBg = params.effectMode > 1.5;
    let deltaScale = select(0.55, 1.0, isVirtualBg);
    var fgLinear = srcRgb;

    if (params.hasDeltaFg > 0.5) {
      let deltaFg = textureSampleLevel(deltaFgTex, linearSampler, inData.uv, 0.0).rgb;
      fgLinear = clamp(srcRgb + (1.0 - alphaHi) * deltaFg * edgeBand * deltaScale, vec3f(0.0), vec3f(1.0));
    } else {
      let unmixed = clamp((srcRgb - (1.0 - alphaHi) * bEst) / max(alphaHi, 0.35), vec3f(0.0), vec3f(1.0));
      fgLinear = mix(srcRgb, unmixed, edgeBand * deltaScale);
    }

    let wrapMask = 4.0 * alphaHi * (1.0 - alphaHi) * params.edgeWrapStrength;
    fgLinear = mix(fgLinear, bgLinear, clamp(wrapMask, 0.0, 0.35));
    finalLinear = mix(bgLinear, fgLinear, alphaHi);
  }

  var srgb = linearToSrgb(finalLinear);
  if (params.ditherEnabled > 0.5) {
    let dither = interleavedGradientNoise(inData.position.xy) / 255.0;
    srgb = clamp(srgb + vec3f(dither), vec3f(0.0), vec3f(1.0));
  }
  return vec4f(srgb, 1.0);
}
`
