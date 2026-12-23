export const TEX_TO_CHW_AND_HALF_RGB_WGSL = `
struct IngestParams {
  width: u32,
  height: u32,
  halfWidth: u32,
  halfHeight: u32,
  normalizeEncoder: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}

@group(0) @binding(0) var<uniform> params: IngestParams;
@group(0) @binding(1) var inputTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> rgbOut: array<f32>;
@group(0) @binding(3) var<storage, read_write> rgbHalfOut: array<f32>;
@group(0) @binding(4) var<storage, read_write> rgbNormOut: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let w = params.width;
  let h = params.height;
  if (gid.x < w && gid.y < h) {
    let px = textureLoad(inputTex, vec2i(i32(gid.x), i32(gid.y)), 0);
    let hw = w * h;
    let idx = gid.y * w + gid.x;
    rgbOut[idx] = px.r;
    rgbOut[hw + idx] = px.g;
    rgbOut[hw * 2u + idx] = px.b;
    if (params.normalizeEncoder != 0u) {
      rgbNormOut[idx] = (sqrt(max(px.r, 1e-6)) - 0.485) / 0.229;
      rgbNormOut[hw + idx] = (sqrt(max(px.g, 1e-6)) - 0.456) / 0.224;
      rgbNormOut[hw * 2u + idx] = (sqrt(max(px.b, 1e-6)) - 0.406) / 0.225;
    }
  }

  let halfW = params.halfWidth;
  let halfH = params.halfHeight;
  if (gid.x < halfW && gid.y < halfH) {
    let scaleX = f32(w) / f32(halfW);
    let scaleY = f32(h) / f32(halfH);
    let srcX = (f32(gid.x) + 0.5) * scaleX - 0.5;
    let srcY = (f32(gid.y) + 0.5) * scaleY - 0.5;
    let x0 = i32(floor(srcX));
    let y0 = i32(floor(srcY));
    let wx = srcX - f32(x0);
    let wy = srcY - f32(y0);
    let maxX = i32(w) - 1;
    let maxY = i32(h) - 1;
    let cx0 = clamp(x0, 0, maxX);
    let cx1 = clamp(x0 + 1, 0, maxX);
    let cy0 = clamp(y0, 0, maxY);
    let cy1 = clamp(y0 + 1, 0, maxY);

    let p00 = textureLoad(inputTex, vec2i(cx0, cy0), 0).rgb;
    let p01 = textureLoad(inputTex, vec2i(cx1, cy0), 0).rgb;
    let p10 = textureLoad(inputTex, vec2i(cx0, cy1), 0).rgb;
    let p11 = textureLoad(inputTex, vec2i(cx1, cy1), 0).rgb;
    let top = mix(p00, p01, wx);
    let bot = mix(p10, p11, wx);
    let val = mix(top, bot, wy);

    let halfHW = halfW * halfH;
    let hIdx = gid.y * halfW + gid.x;
    rgbHalfOut[hIdx] = val.r;
    rgbHalfOut[halfHW + hIdx] = val.g;
    rgbHalfOut[halfHW * 2u + hIdx] = val.b;
  }
}
`

export const CONV2D_WGSL = `
struct ConvParams {
  inC: u32,
  inH: u32,
  inW: u32,
  outC: u32,
  outH: u32,
  outW: u32,
  kSize: u32,
  stride: u32,
  padding: u32,
  groups: u32,
  activation: u32,
  addResidual: u32,
  dilation: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}

@group(0) @binding(0) var<uniform> params: ConvParams;
@group(0) @binding(1) var<storage, read> inputBuf: array<f32>;
@group(0) @binding(2) var<storage, read> weightBuf: array<f32>;
@group(0) @binding(3) var<storage, read> biasBuf: array<f32>;
@group(0) @binding(4) var<storage, read> residualBuf: array<f32>;
@group(0) @binding(5) var<storage, read_write> outputBuf: array<f32>;

fn applyAct(v: f32, act: u32) -> f32 {
  if (act == 1u) {
    return clamp(v, 0.0, 6.0);
  }
  if (act == 2u) {
    if (v <= -3.0) { return 0.0; }
    if (v >= 3.0) { return v; }
    return v * (v + 3.0) / 6.0;
  }
  if (act == 3u) {
    return max(v, 0.0);
  }
  return v;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let ox = gid.x;
  let oy = gid.y;
  let oc = gid.z;
  if (ox >= params.outW || oy >= params.outH || oc >= params.outC) {
    return;
  }

  let inCPerGroup = params.inC / params.groups;
  let outPerGroup = params.outC / params.groups;
  let group = oc / outPerGroup;
  let icStart = group * inCPerGroup;
  let k = params.kSize;
  let kk = k * k;
  let inHW = params.inH * params.inW;
  let outHW = params.outH * params.outW;
  let iyBase = i32(oy * params.stride) - i32(params.padding);
  let ixBase = i32(ox * params.stride) - i32(params.padding);
  let dilation = i32(params.dilation);
  let wOcBase = oc * inCPerGroup * kk;

  var acc = biasBuf[oc];
  for (var icg = 0u; icg < inCPerGroup; icg = icg + 1u) {
    let inChBase = (icStart + icg) * inHW;
    let wChBase = wOcBase + icg * kk;
    for (var ky = 0u; ky < k; ky = ky + 1u) {
      let iy = iyBase + i32(ky) * dilation;
      if (iy < 0 || iy >= i32(params.inH)) { continue; }
      let inRowBase = inChBase + u32(iy) * params.inW;
      let wRowBase = wChBase + ky * k;
      for (var kx = 0u; kx < k; kx = kx + 1u) {
        let ix = ixBase + i32(kx) * dilation;
        if (ix < 0 || ix >= i32(params.inW)) { continue; }
        acc = acc + inputBuf[inRowBase + u32(ix)] * weightBuf[wRowBase + kx];
      }
    }
  }

  let outIdx = oc * outHW + oy * params.outW + ox;
  var result = applyAct(acc, params.activation);
  if (params.addResidual != 0u) {
    result = result + residualBuf[outIdx];
  }
  outputBuf[outIdx] = result;
}
`

export const SE_GATE_WGSL = `
struct SeParams {
  ch: u32,
  mid: u32,
  height: u32,
  width: u32,
  act: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}

@group(0) @binding(0) var<uniform> params: SeParams;
@group(0) @binding(1) var<storage, read> inputBuf: array<f32>;
@group(0) @binding(2) var<storage, read> fc1W: array<f32>;
@group(0) @binding(3) var<storage, read> fc1B: array<f32>;
@group(0) @binding(4) var<storage, read> fc2W: array<f32>;
@group(0) @binding(5) var<storage, read> fc2B: array<f32>;
@group(0) @binding(6) var<storage, read_write> outputBuf: array<f32>;

var<workgroup> pooled: array<f32, 704>;
var<workgroup> hidden: array<f32, 192>;
var<workgroup> scales: array<f32, 704>;

fn applySeAct(v: f32, act: u32) -> f32 {
  if (act == 3u) {
    return max(v, 0.0);
  }
  return clamp(v, 0.0, 6.0);
}

fn hardSigmoid(v: f32) -> f32 {
  return clamp((v + 3.0) / 6.0, 0.0, 1.0);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let ch = params.ch;
  let mid = params.mid;
  let hw = params.height * params.width;
  let invHW = 1.0 / f32(max(hw, 1u));

  var c = tid;
  while (c < ch) {
    let base = c * hw;
    var sum = 0.0;
    for (var i = 0u; i < hw; i = i + 1u) {
      sum = sum + inputBuf[base + i];
    }
    pooled[c] = sum * invHW;
    c = c + 64u;
  }
  workgroupBarrier();

  var m = tid;
  while (m < mid) {
    var acc = fc1B[m];
    let rowBase = m * ch;
    for (var i = 0u; i < ch; i = i + 1u) {
      acc = acc + pooled[i] * fc1W[rowBase + i];
    }
    hidden[m] = applySeAct(acc, params.act);
    m = m + 64u;
  }
  workgroupBarrier();

  c = tid;
  while (c < ch) {
    var acc = fc2B[c];
    let rowBase = c * mid;
    for (var i = 0u; i < mid; i = i + 1u) {
      acc = acc + hidden[i] * fc2W[rowBase + i];
    }
    scales[c] = hardSigmoid(acc);
    c = c + 64u;
  }
  workgroupBarrier();

  let total = ch * hw;
  var idx = tid;
  while (idx < total) {
    let channel = idx / hw;
    outputBuf[idx] = inputBuf[idx] * scales[channel];
    idx = idx + 64u;
  }
}
`

export const STAR_MUL_WGSL = `
struct SizeParams {
  count: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}

@group(0) @binding(0) var<uniform> params: SizeParams;
@group(0) @binding(1) var<storage, read> inputA: array<f32>;
@group(0) @binding(2) var<storage, read> inputB: array<f32>;
@group(0) @binding(3) var<storage, read_write> outputBuf: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= params.count) {
    return;
  }
  outputBuf[idx] = inputA[idx] * inputB[idx];
}
`

export const LRASPP_GATE_WGSL = `
struct LrasppParams {
  inC: u32,
  outC: u32,
  height: u32,
  width: u32,
}

@group(0) @binding(0) var<uniform> params: LrasppParams;
@group(0) @binding(1) var<storage, read> inputX: array<f32>;
@group(0) @binding(2) var<storage, read> localBranch: array<f32>;
@group(0) @binding(3) var<storage, read> globalW: array<f32>;
@group(0) @binding(4) var<storage, read> globalB: array<f32>;
@group(0) @binding(5) var<storage, read_write> outputBuf: array<f32>;

var<workgroup> pooled: array<f32, 256>;
var<workgroup> gates: array<f32, 128>;

fn hardSigmoid(v: f32) -> f32 {
  return clamp((v + 3.0) / 6.0, 0.0, 1.0);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let inC = params.inC;
  let outC = params.outC;
  let hw = params.height * params.width;
  let invHW = 1.0 / f32(max(hw, 1u));

  var c = tid;
  while (c < inC) {
    let base = c * hw;
    var sum = 0.0;
    for (var i = 0u; i < hw; i = i + 1u) {
      sum = sum + inputX[base + i];
    }
    pooled[c] = sum * invHW;
    c = c + 64u;
  }
  workgroupBarrier();

  var oc = tid;
  while (oc < outC) {
    var acc = globalB[oc];
    let rowBase = oc * inC;
    for (var i = 0u; i < inC; i = i + 1u) {
      acc = acc + pooled[i] * globalW[rowBase + i];
    }
    gates[oc] = hardSigmoid(acc);
    oc = oc + 64u;
  }
  workgroupBarrier();

  let total = outC * hw;
  var idx = tid;
  while (idx < total) {
    let channel = idx / hw;
    outputBuf[idx] = localBranch[idx] * gates[channel];
    idx = idx + 64u;
  }
}
`

export const DS_CONV_GRU_PREP_WGSL = `
struct GruPrepParams {
  hiddenC: u32,
  height: u32,
  width: u32,
  mode: u32,
  resetState: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}

@group(0) @binding(0) var<uniform> params: GruPrepParams;
@group(0) @binding(1) var<storage, read> inputX: array<f32>;
@group(0) @binding(2) var<storage, read> hPrev: array<f32>;
@group(0) @binding(3) var<storage, read> gatesBuf: array<f32>;
@group(0) @binding(4) var<storage, read_write> catOut: array<f32>;

fn sigmoid(v: f32) -> f32 {
  return 1.0 / (1.0 + exp(-v));
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let hw = params.height * params.width;
  let hiddenLen = params.hiddenC * hw;
  let idx = gid.x;
  if (idx >= hiddenLen) {
    return;
  }
  let xVal = inputX[idx];
  var hVal = 0.0;
  if (params.resetState == 0u) {
    hVal = hPrev[idx];
  }
  catOut[idx] = xVal;
  if (params.mode == 0u) {
    catOut[hiddenLen + idx] = hVal;
  } else {
    let r = sigmoid(gatesBuf[idx]);
    catOut[hiddenLen + idx] = r * hVal;
  }
}
`

export const DS_CONV_GRU_COMBINE_WGSL = `
struct GruCombineParams {
  inC: u32,
  hiddenC: u32,
  height: u32,
  width: u32,
  resetState: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}

@group(0) @binding(0) var<uniform> params: GruCombineParams;
@group(0) @binding(1) var<storage, read> inputX: array<f32>;
@group(0) @binding(2) var<storage, read> hPrev: array<f32>;
@group(0) @binding(3) var<storage, read> gatesBuf: array<f32>;
@group(0) @binding(4) var<storage, read> candBuf: array<f32>;
@group(0) @binding(5) var<storage, read_write> hNextOut: array<f32>;
@group(0) @binding(6) var<storage, read_write> mergedOut: array<f32>;

fn sigmoid(v: f32) -> f32 {
  return 1.0 / (1.0 + exp(-v));
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let hw = params.height * params.width;
  let totalLen = params.inC * hw;
  let hiddenLen = params.hiddenC * hw;
  let idx = gid.x;
  if (idx >= totalLen) {
    return;
  }
  if (idx < hiddenLen) {
    var hVal = 0.0;
    if (params.resetState == 0u) {
      hVal = hPrev[idx];
    }
    let z = sigmoid(gatesBuf[hiddenLen + idx]);
    let hTilde = tanh(candBuf[idx]);
    let hNext = (1.0 - z) * hVal + z * hTilde;
    hNextOut[idx] = hNext;
    mergedOut[idx] = hNext;
  } else {
    mergedOut[idx] = inputX[idx];
  }
}
`

export const UPSAMPLE_CONCAT_WGSL = `
struct UpsampleConcatParams {
  lowC: u32,
  lowH: u32,
  lowW: u32,
  skipC: u32,
  extraC: u32,
  outH: u32,
  outW: u32,
  pad0: u32,
}

@group(0) @binding(0) var<uniform> params: UpsampleConcatParams;
@group(0) @binding(1) var<storage, read> lowBuf: array<f32>;
@group(0) @binding(2) var<storage, read> skipBuf: array<f32>;
@group(0) @binding(3) var<storage, read> extraBuf: array<f32>;
@group(0) @binding(4) var<storage, read_write> outputBuf: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let ox = gid.x;
  let oy = gid.y;
  let oc = gid.z;
  let totalC = params.lowC + params.skipC + params.extraC;
  if (ox >= params.outW || oy >= params.outH || oc >= totalC) {
    return;
  }

  let outHW = params.outH * params.outW;
  let outPixel = oy * params.outW + ox;
  let outIdx = oc * outHW + outPixel;

  if (oc < params.lowC) {
    let scaleY = f32(params.lowH) / f32(params.outH);
    let scaleX = f32(params.lowW) / f32(params.outW);
    let srcY = (f32(oy) + 0.5) * scaleY - 0.5;
    let srcX = (f32(ox) + 0.5) * scaleX - 0.5;
    let y0 = i32(floor(srcY));
    let x0 = i32(floor(srcX));
    let wy = srcY - f32(y0);
    let wx = srcX - f32(x0);
    let maxY = i32(params.lowH) - 1;
    let maxX = i32(params.lowW) - 1;
    let cy0 = u32(clamp(y0, 0, maxY));
    let cy1 = u32(clamp(y0 + 1, 0, maxY));
    let cx0 = u32(clamp(x0, 0, maxX));
    let cx1 = u32(clamp(x0 + 1, 0, maxX));
    let chBase = oc * params.lowH * params.lowW;
    let v00 = lowBuf[chBase + cy0 * params.lowW + cx0];
    let v01 = lowBuf[chBase + cy0 * params.lowW + cx1];
    let v10 = lowBuf[chBase + cy1 * params.lowW + cx0];
    let v11 = lowBuf[chBase + cy1 * params.lowW + cx1];
    let top = mix(v00, v01, wx);
    let bot = mix(v10, v11, wx);
    outputBuf[outIdx] = mix(top, bot, wy);
    return;
  }

  let skipLimit = params.lowC + params.skipC;
  if (oc < skipLimit) {
    let sc = oc - params.lowC;
    outputBuf[outIdx] = skipBuf[sc * outHW + outPixel];
    return;
  }

  let ec = oc - skipLimit;
  outputBuf[outIdx] = extraBuf[ec * outHW + outPixel];
}
`

export const HEAD_TO_TEXTURES_WGSL = `
struct HeadParams {
  width: u32,
  height: u32,
  pad0: u32,
  pad1: u32,
}

@group(0) @binding(0) var<uniform> params: HeadParams;
@group(0) @binding(1) var<storage, read> headBuf: array<f32>;
@group(0) @binding(2) var alphaOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var deltaFgOut: texture_storage_2d<rgba16float, write>;

fn sigmoid(v: f32) -> f32 {
  return 1.0 / (1.0 + exp(-v));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }
  let hw = params.width * params.height;
  let idx = gid.y * params.width + gid.x;
  let alpha = sigmoid(headBuf[idx]);
  let dfR = tanh(headBuf[hw + idx]);
  let dfG = tanh(headBuf[hw * 2u + idx]);
  let dfB = tanh(headBuf[hw * 3u + idx]);
  textureStore(alphaOut, vec2i(i32(gid.x), i32(gid.y)), vec4f(alpha, alpha, alpha, 1.0));
  textureStore(deltaFgOut, vec2i(i32(gid.x), i32(gid.y)), vec4f(dfR, dfG, dfB, 1.0));
}
`
