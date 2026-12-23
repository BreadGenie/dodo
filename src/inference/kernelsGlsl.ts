export const INFER_FULLSCREEN_VERT_GLSL = `#version 300 es
precision highp float;
precision highp int;

out vec2 vUv;

void main() {
  vec2 positions[3] = vec2[3](
    vec2(-1.0, -1.0),
    vec2(3.0, -1.0),
    vec2(-1.0, 3.0)
  );
  vec2 pos = positions[gl_VertexID];
  vUv = pos * 0.5 + 0.5;
  gl_Position = vec4(pos, 0.0, 1.0);
}
`

export const INFER_INGEST_RGB_GLSL = `#version 300 es
precision highp float;
precision highp int;

out vec4 fragColor;

uniform sampler2D uInputTex;
uniform ivec2 uOutSize;
uniform int uNormalize;

void main() {
  ivec2 coord = ivec2(gl_FragCoord.xy);
  if (coord.x >= uOutSize.x || coord.y >= uOutSize.y) {
    fragColor = vec4(0.0);
    return;
  }
  vec2 uv = vec2(
    (float(coord.x) + 0.5) / float(uOutSize.x),
    1.0 - (float(coord.y) + 0.5) / float(uOutSize.y)
  );
  vec3 rgb = texture(uInputTex, uv).rgb;
  if (uNormalize != 0) {
    vec3 mean = vec3(0.485, 0.456, 0.406);
    vec3 stdVal = vec3(0.229, 0.224, 0.225);
    rgb = (sqrt(max(rgb, vec3(1e-6))) - mean) / stdVal;
  }
  fragColor = vec4(rgb, 0.0);
}
`

export const INFER_CONV2D_GLSL = `#version 300 es
precision highp float;
precision highp int;

out vec4 fragColor;

uniform sampler2D uInputTex;
uniform sampler2D uWeightTex;
uniform sampler2D uBiasTex;
uniform sampler2D uResidualTex;
uniform int uWeightTexWidth;
uniform int uBiasTexWidth;
uniform int uInC;
uniform int uInH;
uniform int uInW;
uniform int uOutC;
uniform int uOutH;
uniform int uOutW;
uniform int uKernelSize;
uniform int uStride;
uniform int uPadding;
uniform int uDilation;
uniform int uGroups;
uniform int uActivation;
uniform int uAddResidual;

float fetchScalar(sampler2D tex, int texW, int idx) {
  int y = idx / texW;
  int x = idx - y * texW;
  return texelFetch(tex, ivec2(x, y), 0).r;
}

float fetchChannel(sampler2D tex, int c, int y, int x, int h) {
  int g = c >> 2;
  int comp = c & 3;
  vec4 v = texelFetch(tex, ivec2(x, g * h + y), 0);
  if (comp == 0) return v.r;
  if (comp == 1) return v.g;
  if (comp == 2) return v.b;
  return v.a;
}

float applyAct(float v, int act) {
  if (act == 1) return clamp(v, 0.0, 6.0);
  if (act == 2) {
    if (v <= -3.0) return 0.0;
    if (v >= 3.0) return v;
    return v * (v + 3.0) / 6.0;
  }
  if (act == 3) return max(v, 0.0);
  return v;
}

void main() {
  ivec2 coord = ivec2(gl_FragCoord.xy);
  int ox = coord.x;
  int groupIdx = coord.y / uOutH;
  int oy = coord.y - groupIdx * uOutH;
  int ocBase = groupIdx * 4;
  if (ox >= uOutW || oy >= uOutH || ocBase >= uOutC) {
    fragColor = vec4(0.0);
    return;
  }

  int inCPerGroup = uInC / uGroups;
  int outPerGroup = uOutC / uGroups;
  int kk = uKernelSize * uKernelSize;
  int iyBase = oy * uStride - uPadding;
  int ixBase = ox * uStride - uPadding;

  vec4 resVal = uAddResidual != 0 ? texelFetch(uResidualTex, coord, 0) : vec4(0.0);
  vec4 outVal = vec4(0.0);

  for (int lane = 0; lane < 4; lane++) {
    int oc = ocBase + lane;
    if (oc >= uOutC) break;
    int group = oc / outPerGroup;
    int icStart = group * inCPerGroup;
    int wOcBase = oc * inCPerGroup * kk;
    float acc = fetchScalar(uBiasTex, uBiasTexWidth, oc);

    for (int icg = 0; icg < 704; icg++) {
      if (icg >= inCPerGroup) break;
      int ic = icStart + icg;
      int wChBase = wOcBase + icg * kk;
      for (int ky = 0; ky < 5; ky++) {
        if (ky >= uKernelSize) break;
        int iy = iyBase + ky * uDilation;
        if (iy < 0 || iy >= uInH) continue;
        int wRowBase = wChBase + ky * uKernelSize;
        for (int kx = 0; kx < 5; kx++) {
          if (kx >= uKernelSize) break;
          int ix = ixBase + kx * uDilation;
          if (ix < 0 || ix >= uInW) continue;
          float inp = fetchChannel(uInputTex, ic, iy, ix, uInH);
          float wt = fetchScalar(uWeightTex, uWeightTexWidth, wRowBase + kx);
          acc += inp * wt;
        }
      }
    }

    float activated = applyAct(acc, uActivation);
    if (lane == 0) outVal.r = activated + resVal.r;
    else if (lane == 1) outVal.g = activated + resVal.g;
    else if (lane == 2) outVal.b = activated + resVal.b;
    else outVal.a = activated + resVal.a;
  }

  fragColor = outVal;
}
`

export const INFER_GAP_GLSL = `#version 300 es
precision highp float;
precision highp int;

out vec4 fragColor;

uniform sampler2D uInputTex;
uniform int uInC;
uniform int uInH;
uniform int uInW;

void main() {
  ivec2 coord = ivec2(gl_FragCoord.xy);
  int groupIdx = coord.y;
  if (coord.x != 0 || groupIdx * 4 >= uInC) {
    fragColor = vec4(0.0);
    return;
  }
  vec4 sum = vec4(0.0);
  int yBase = groupIdx * uInH;
  for (int y = 0; y < 128; y++) {
    if (y >= uInH) break;
    for (int x = 0; x < 128; x++) {
      if (x >= uInW) break;
      sum += texelFetch(uInputTex, ivec2(x, yBase + y), 0);
    }
  }
  fragColor = sum / float(max(1, uInH * uInW));
}
`

export const INFER_CHANNEL_GATE_GLSL = `#version 300 es
precision highp float;
precision highp int;

out vec4 fragColor;

uniform sampler2D uFeatureTex;
uniform sampler2D uGateTex;
uniform int uOutC;
uniform int uH;
uniform int uW;
uniform int uHardSigmoid;

void main() {
  ivec2 coord = ivec2(gl_FragCoord.xy);
  int groupIdx = coord.y / uH;
  int oy = coord.y - groupIdx * uH;
  if (coord.x >= uW || oy >= uH || groupIdx * 4 >= uOutC) {
    fragColor = vec4(0.0);
    return;
  }
  vec4 feat = texelFetch(uFeatureTex, coord, 0);
  vec4 gate = texelFetch(uGateTex, ivec2(0, groupIdx), 0);
  if (uHardSigmoid != 0) {
    gate = clamp((gate + 3.0) / 6.0, 0.0, 1.0);
  }
  fragColor = feat * gate;
}
`

export const INFER_MUL_GLSL = `#version 300 es
precision highp float;
precision highp int;

out vec4 fragColor;

uniform sampler2D uTexA;
uniform sampler2D uTexB;

void main() {
  ivec2 coord = ivec2(gl_FragCoord.xy);
  fragColor = texelFetch(uTexA, coord, 0) * texelFetch(uTexB, coord, 0);
}
`

export const INFER_GRU_PREP_GLSL = `#version 300 es
precision highp float;
precision highp int;

out vec4 fragColor;

uniform sampler2D uInputTex;
uniform sampler2D uHPrevTex;
uniform sampler2D uGatesTex;
uniform int uHiddenC;
uniform int uH;
uniform int uW;
uniform int uMode;
uniform int uResetState;

float fetchChannel(sampler2D tex, int c, int y, int x, int h) {
  int g = c >> 2;
  int comp = c & 3;
  vec4 v = texelFetch(tex, ivec2(x, g * h + y), 0);
  if (comp == 0) return v.r;
  if (comp == 1) return v.g;
  if (comp == 2) return v.b;
  return v.a;
}

float sigmoid(float v) {
  return 1.0 / (1.0 + exp(-v));
}

void main() {
  ivec2 coord = ivec2(gl_FragCoord.xy);
  int x = coord.x;
  int groupIdx = coord.y / uH;
  int y = coord.y - groupIdx * uH;
  int totalC = uHiddenC * 2;
  if (x >= uW || y >= uH || groupIdx * 4 >= totalC) {
    fragColor = vec4(0.0);
    return;
  }
  vec4 outVal = vec4(0.0);
  for (int lane = 0; lane < 4; lane++) {
    int c = groupIdx * 4 + lane;
    if (c >= totalC) break;
    float v = 0.0;
    if (c < uHiddenC) {
      v = fetchChannel(uInputTex, c, y, x, uH);
    } else {
      int hc = c - uHiddenC;
      float h = uResetState != 0 ? 0.0 : fetchChannel(uHPrevTex, hc, y, x, uH);
      if (uMode == 0) {
        v = h;
      } else {
        float r = sigmoid(fetchChannel(uGatesTex, hc, y, x, uH));
        v = r * h;
      }
    }
    if (lane == 0) outVal.r = v;
    else if (lane == 1) outVal.g = v;
    else if (lane == 2) outVal.b = v;
    else outVal.a = v;
  }
  fragColor = outVal;
}
`

export const INFER_GRU_COMBINE_GLSL = `#version 300 es
precision highp float;
precision highp int;

out vec4 fragColor;

uniform sampler2D uInputTex;
uniform sampler2D uHPrevTex;
uniform sampler2D uGatesTex;
uniform sampler2D uCandTex;
uniform int uInC;
uniform int uHiddenC;
uniform int uH;
uniform int uW;
uniform int uWriteStateOnly;
uniform int uResetState;

float fetchChannel(sampler2D tex, int c, int y, int x, int h) {
  int g = c >> 2;
  int comp = c & 3;
  vec4 v = texelFetch(tex, ivec2(x, g * h + y), 0);
  if (comp == 0) return v.r;
  if (comp == 1) return v.g;
  if (comp == 2) return v.b;
  return v.a;
}

float sigmoid(float v) {
  return 1.0 / (1.0 + exp(-v));
}

void main() {
  ivec2 coord = ivec2(gl_FragCoord.xy);
  int x = coord.x;
  int groupIdx = coord.y / uH;
  int y = coord.y - groupIdx * uH;
  int targetC = uWriteStateOnly != 0 ? uHiddenC : uInC;
  if (x >= uW || y >= uH || groupIdx * 4 >= targetC) {
    fragColor = vec4(0.0);
    return;
  }
  vec4 outVal = vec4(0.0);
  for (int lane = 0; lane < 4; lane++) {
    int c = groupIdx * 4 + lane;
    if (c >= targetC) break;
    float v = 0.0;
    if (c < uHiddenC) {
      float h = uResetState != 0 ? 0.0 : fetchChannel(uHPrevTex, c, y, x, uH);
      float z = sigmoid(fetchChannel(uGatesTex, uHiddenC + c, y, x, uH));
      float hTilde = tanh(fetchChannel(uCandTex, c, y, x, uH));
      v = (1.0 - z) * h + z * hTilde;
    } else {
      v = fetchChannel(uInputTex, c, y, x, uH);
    }
    if (lane == 0) outVal.r = v;
    else if (lane == 1) outVal.g = v;
    else if (lane == 2) outVal.b = v;
    else outVal.a = v;
  }
  fragColor = outVal;
}
`

export const INFER_UPSAMPLE_CONCAT_GLSL = `#version 300 es
precision highp float;
precision highp int;

out vec4 fragColor;

uniform sampler2D uLowTex;
uniform sampler2D uSkipTex;
uniform sampler2D uExtraTex;
uniform int uLowC;
uniform int uLowH;
uniform int uLowW;
uniform int uSkipC;
uniform int uExtraC;
uniform int uOutH;
uniform int uOutW;

float fetchChannel(sampler2D tex, int c, int y, int x, int h) {
  int g = c >> 2;
  int comp = c & 3;
  vec4 v = texelFetch(tex, ivec2(x, g * h + y), 0);
  if (comp == 0) return v.r;
  if (comp == 1) return v.g;
  if (comp == 2) return v.b;
  return v.a;
}

float sampleBilinearLow(int c, int oy, int ox) {
  vec2 scale = vec2(float(uLowW), float(uLowH)) / vec2(float(uOutW), float(uOutH));
  vec2 src = (vec2(float(ox), float(oy)) + 0.5) * scale - 0.5;
  ivec2 p0 = ivec2(floor(src));
  vec2 f = src - vec2(p0);
  ivec2 maxC = ivec2(uLowW - 1, uLowH - 1);
  ivec2 c00 = clamp(p0, ivec2(0), maxC);
  ivec2 c01 = clamp(p0 + ivec2(1, 0), ivec2(0), maxC);
  ivec2 c10 = clamp(p0 + ivec2(0, 1), ivec2(0), maxC);
  ivec2 c11 = clamp(p0 + ivec2(1, 1), ivec2(0), maxC);
  float v00 = fetchChannel(uLowTex, c, c00.y, c00.x, uLowH);
  float v01 = fetchChannel(uLowTex, c, c01.y, c01.x, uLowH);
  float v10 = fetchChannel(uLowTex, c, c10.y, c10.x, uLowH);
  float v11 = fetchChannel(uLowTex, c, c11.y, c11.x, uLowH);
  return mix(mix(v00, v01, f.x), mix(v10, v11, f.x), f.y);
}

void main() {
  ivec2 coord = ivec2(gl_FragCoord.xy);
  int ox = coord.x;
  int groupIdx = coord.y / uOutH;
  int oy = coord.y - groupIdx * uOutH;
  int totalC = uLowC + uSkipC + uExtraC;
  if (ox >= uOutW || oy >= uOutH || groupIdx * 4 >= totalC) {
    fragColor = vec4(0.0);
    return;
  }

  vec4 outVal = vec4(0.0);
  for (int lane = 0; lane < 4; lane++) {
    int c = groupIdx * 4 + lane;
    if (c >= totalC) break;
    float v = 0.0;
    if (c < uLowC) {
      v = sampleBilinearLow(c, oy, ox);
    } else if (c < uLowC + uSkipC) {
      v = fetchChannel(uSkipTex, c - uLowC, oy, ox, uOutH);
    } else {
      v = fetchChannel(uExtraTex, c - uLowC - uSkipC, oy, ox, uOutH);
    }
    if (lane == 0) outVal.r = v;
    else if (lane == 1) outVal.g = v;
    else if (lane == 2) outVal.b = v;
    else outVal.a = v;
  }
  fragColor = outVal;
}
`

export const INFER_HEAD_OUT_GLSL = `#version 300 es
precision highp float;
precision highp int;

out vec4 fragColor;

uniform sampler2D uHeadTex;
uniform int uMode;

float sigmoid(float v) {
  return 1.0 / (1.0 + exp(-v));
}

void main() {
  ivec2 coord = ivec2(gl_FragCoord.xy);
  int texH = textureSize(uHeadTex, 0).y;
  ivec2 srcCoord = ivec2(coord.x, clamp(texH - 1 - coord.y, 0, texH - 1));
  vec4 v = texelFetch(uHeadTex, srcCoord, 0);
  if (uMode == 0) {
    float a = sigmoid(v.r);
    fragColor = vec4(a, a, a, 1.0);
  } else {
    fragColor = vec4(tanh(v.g), tanh(v.b), tanh(v.a), 1.0);
  }
}
`
