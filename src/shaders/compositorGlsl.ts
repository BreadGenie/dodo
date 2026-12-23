export const FULLSCREEN_VERT_GLSL = `#version 300 es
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

export const INGEST_LINEAR_GLSL = `#version 300 es
precision highp float;
precision highp int;

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uSourceTex;
uniform float uFlipY;

vec3 srgbToLinear(vec3 c) {
  vec3 lo = c / 12.92;
  vec3 hi = pow((c + vec3(0.055)) / 1.055, vec3(2.4));
  return mix(hi, lo, step(c, vec3(0.04045)));
}

void main() {
  vec2 uv = vec2(vUv.x, mix(vUv.y, 1.0 - vUv.y, uFlipY));
  vec3 srgb = clamp(texture(uSourceTex, uv).rgb, 0.0, 1.0);
  vec3 lin = srgbToLinear(srgb);
  float luma = dot(lin, vec3(0.2126, 0.7152, 0.0722));
  fragColor = vec4(lin, luma);
}
`

export const FGF_STATS_GLSL = `#version 300 es
precision highp float;
precision highp int;

in vec2 vUv;
layout(location = 0) out vec4 outStats0;
layout(location = 1) out vec4 outStats1;
layout(location = 2) out vec4 outStats2;
layout(location = 3) out vec4 outStats3;

uniform sampler2D uGuideTex;
uniform sampler2D uCoarseAlphaTex;

void main() {
  vec3 g = sqrt(max(texture(uGuideTex, vUv).rgb, vec3(1e-6)));
  float p = clamp(texture(uCoarseAlphaTex, vUv).r, 0.0, 1.0);
  outStats0 = vec4(g, p);
  outStats1 = vec4(g * p, 0.0);
  outStats2 = vec4(g * g, g.r * g.g);
  outStats3 = vec4(g.r * g.b, g.g * g.b, 0.0, 0.0);
}
`

export const FGF_BOX4_H_GLSL = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) out vec4 outDst0;
layout(location = 1) out vec4 outDst1;
layout(location = 2) out vec4 outDst2;
layout(location = 3) out vec4 outDst3;

uniform sampler2D uSrc0Tex;
uniform sampler2D uSrc1Tex;
uniform sampler2D uSrc2Tex;
uniform sampler2D uSrc3Tex;
uniform int uRadius;

void main() {
  ivec2 dims = textureSize(uSrc0Tex, 0);
  ivec2 coord = ivec2(gl_FragCoord.xy);
  int r = clamp(uRadius, 1, 8);
  vec4 sum0 = vec4(0.0);
  vec4 sum1 = vec4(0.0);
  vec4 sum2 = vec4(0.0);
  vec4 sum3 = vec4(0.0);
  float count = 0.0;
  for (int dx = -8; dx <= 8; dx++) {
    if (abs(dx) > r) continue;
    ivec2 clamped = clamp(coord + ivec2(dx, 0), ivec2(0), dims - ivec2(1));
    sum0 += texelFetch(uSrc0Tex, clamped, 0);
    sum1 += texelFetch(uSrc1Tex, clamped, 0);
    sum2 += texelFetch(uSrc2Tex, clamped, 0);
    sum3 += texelFetch(uSrc3Tex, clamped, 0);
    count += 1.0;
  }
  float invCount = 1.0 / max(count, 1.0);
  outDst0 = sum0 * invCount;
  outDst1 = sum1 * invCount;
  outDst2 = sum2 * invCount;
  outDst3 = sum3 * invCount;
}
`

export const FGF_BOX4_V_GLSL = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) out vec4 outDst0;
layout(location = 1) out vec4 outDst1;
layout(location = 2) out vec4 outDst2;
layout(location = 3) out vec4 outDst3;

uniform sampler2D uSrc0Tex;
uniform sampler2D uSrc1Tex;
uniform sampler2D uSrc2Tex;
uniform sampler2D uSrc3Tex;
uniform int uRadius;

void main() {
  ivec2 dims = textureSize(uSrc0Tex, 0);
  ivec2 coord = ivec2(gl_FragCoord.xy);
  int r = clamp(uRadius, 1, 8);
  vec4 sum0 = vec4(0.0);
  vec4 sum1 = vec4(0.0);
  vec4 sum2 = vec4(0.0);
  vec4 sum3 = vec4(0.0);
  float count = 0.0;
  for (int dy = -8; dy <= 8; dy++) {
    if (abs(dy) > r) continue;
    ivec2 clamped = clamp(coord + ivec2(0, dy), ivec2(0), dims - ivec2(1));
    sum0 += texelFetch(uSrc0Tex, clamped, 0);
    sum1 += texelFetch(uSrc1Tex, clamped, 0);
    sum2 += texelFetch(uSrc2Tex, clamped, 0);
    sum3 += texelFetch(uSrc3Tex, clamped, 0);
    count += 1.0;
  }
  float invCount = 1.0 / max(count, 1.0);
  outDst0 = sum0 * invCount;
  outDst1 = sum1 * invCount;
  outDst2 = sum2 * invCount;
  outDst3 = sum3 * invCount;
}
`

export const FGF_BOX_H_GLSL = `#version 300 es
precision highp float;
precision highp int;

out vec4 fragColor;

uniform sampler2D uSrcTex;
uniform int uRadius;

void main() {
  ivec2 dims = textureSize(uSrcTex, 0);
  ivec2 coord = ivec2(gl_FragCoord.xy);
  int r = clamp(uRadius, 1, 8);
  vec4 sum = vec4(0.0);
  float count = 0.0;
  for (int dx = -8; dx <= 8; dx++) {
    if (abs(dx) > r) continue;
    ivec2 clamped = clamp(coord + ivec2(dx, 0), ivec2(0), dims - ivec2(1));
    sum += texelFetch(uSrcTex, clamped, 0);
    count += 1.0;
  }
  fragColor = sum / max(count, 1.0);
}
`

export const FGF_BOX_V_GLSL = `#version 300 es
precision highp float;
precision highp int;

out vec4 fragColor;

uniform sampler2D uSrcTex;
uniform int uRadius;

void main() {
  ivec2 dims = textureSize(uSrcTex, 0);
  ivec2 coord = ivec2(gl_FragCoord.xy);
  int r = clamp(uRadius, 1, 8);
  vec4 sum = vec4(0.0);
  float count = 0.0;
  for (int dy = -8; dy <= 8; dy++) {
    if (abs(dy) > r) continue;
    ivec2 clamped = clamp(coord + ivec2(0, dy), ivec2(0), dims - ivec2(1));
    sum += texelFetch(uSrcTex, clamped, 0);
    count += 1.0;
  }
  fragColor = sum / max(count, 1.0);
}
`

export const FGF_SOLVE_AB_GLSL = `#version 300 es
precision highp float;
precision highp int;

out vec4 fragColor;

uniform sampler2D uMeanIpTex;
uniform sampler2D uMeanIProdTex;
uniform sampler2D uMeanIIaTex;
uniform sampler2D uMeanIIbTex;
uniform float uEps;

void main() {
  ivec2 coord = ivec2(gl_FragCoord.xy);
  vec4 m0 = texelFetch(uMeanIpTex, coord, 0);
  vec4 m1 = texelFetch(uMeanIProdTex, coord, 0);
  vec4 m2 = texelFetch(uMeanIIaTex, coord, 0);
  vec4 m3 = texelFetch(uMeanIIbTex, coord, 0);

  float meanR = m0.x;
  float meanG = m0.y;
  float meanB = m0.z;
  float meanP = m0.w;

  float covRp = m1.x - meanR * meanP;
  float covGp = m1.y - meanG * meanP;
  float covBp = m1.z - meanB * meanP;

  float eps = max(uEps, 1e-6);
  float varRr = max(m2.x - meanR * meanR, 0.0) + eps;
  float varGg = max(m2.y - meanG * meanG, 0.0) + eps;
  float varBb = max(m2.z - meanB * meanB, 0.0) + eps;
  float varRg = m2.w - meanR * meanG;
  float varRb = m3.x - meanR * meanB;
  float varGb = m3.y - meanG * meanB;

  float cRr = varGg * varBb - varGb * varGb;
  float cRg = varRb * varGb - varRg * varBb;
  float cRb = varRg * varGb - varRb * varGg;
  float cGg = varRr * varBb - varRb * varRb;
  float cGb = varRg * varRb - varRr * varGb;
  float cBb = varRr * varGg - varRg * varRg;

  float det = max(varRr * cRr + varRg * cRg + varRb * cRb, 1e-12);
  float invDet = 1.0 / det;

  float ar = (cRr * covRp + cRg * covGp + cRb * covBp) * invDet;
  float ag = (cRg * covRp + cGg * covGp + cGb * covBp) * invDet;
  float ab = (cRb * covRp + cGb * covGp + cBb * covBp) * invDet;
  float b = meanP - (ar * meanR + ag * meanG + ab * meanB);

  fragColor = vec4(ar, ag, ab, b);
}
`

export const FGF_APPLY_GLSL = `#version 300 es
precision highp float;
precision highp int;

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uFullLinearTex;
uniform sampler2D uMeanAbTex;

void main() {
  vec3 rgb = texture(uFullLinearTex, vUv).rgb;
  vec3 g = sqrt(max(rgb, vec3(1e-6)));
  vec4 ab = texture(uMeanAbTex, vUv);
  float alphaHi = clamp(dot(ab.rgb, g) + ab.a, 0.0, 1.0);
  fragColor = vec4(alphaHi, 0.0, 0.0, 1.0);
}
`

export const ISLAND_SEED_GLSL = `#version 300 es
precision highp float;
precision highp int;

out vec4 fragColor;

uniform sampler2D uAlphaHiTex;
uniform vec2 uGridDims;

void main() {
  vec2 dims = max(uGridDims, vec2(1.0));
  vec2 coord = floor(gl_FragCoord.xy);
  vec2 stepUv = vec2(1.0) / dims;
  vec2 baseUv = (coord + vec2(0.5)) / dims;

  float min5 = 1.0;
  float min3 = 1.0;
  float max3 = 0.0;
  float centerA = 0.0;

  for (int dy = -2; dy <= 2; dy++) {
    for (int dx = -2; dx <= 2; dx++) {
      vec2 sampleUv = clamp(baseUv + vec2(float(dx), float(dy)) * stepUv, vec2(0.0), vec2(1.0));
      float a = clamp(texture(uAlphaHiTex, sampleUv).r, 0.0, 1.0);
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

  float yNorm = 1.0 - (float(coord.y) + 0.5) / float(dims.y);
  float seed = (min5 >= 0.70 ||
    (min3 >= 0.78 && yNorm > 0.18) ||
    (min3 >= 0.55 && yNorm > 0.74) ||
    (centerA >= 0.88 && yNorm > 0.22)) ? 1.0 : 0.0;
  float support = max3 >= 0.10 ? 1.0 : 0.0;
  fragColor = vec4(seed, support, 0.0, 1.0);
}
`

export const ISLAND_GROW_GLSL = `#version 300 es
precision highp float;
precision highp int;

out vec4 fragColor;

uniform sampler2D uSrcTex;

void main() {
  ivec2 dims = textureSize(uSrcTex, 0);
  ivec2 coord = ivec2(gl_FragCoord.xy);
  vec4 center = texelFetch(uSrcTex, clamp(coord, ivec2(0), dims - ivec2(1)), 0);
  float best = center.r;
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      ivec2 clamped = clamp(coord + ivec2(dx, dy), ivec2(0), dims - ivec2(1));
      best = max(best, texelFetch(uSrcTex, clamped, 0).r);
    }
  }
  fragColor = vec4(best * center.g, center.g, 0.0, 1.0);
}
`

export const TEMPORAL_STABILIZE_GLSL = `#version 300 es
precision highp float;
precision highp int;

out vec4 fragColor;

uniform sampler2D uAlphaHiTex;
uniform sampler2D uIslandTex;
uniform sampler2D uCurrLinearTex;
uniform sampler2D uPrevLinearTex;
uniform sampler2D uPrevAlphaStableTex;
uniform int uResetHistory;

void main() {
  ivec2 dims = textureSize(uCurrLinearTex, 0);
  ivec2 coord = clamp(ivec2(gl_FragCoord.xy), ivec2(0), dims - ivec2(1));
  vec2 uv = (vec2(coord) + vec2(0.5)) / vec2(dims);
  float rawAlpha = clamp(texture(uAlphaHiTex, uv).r, 0.0, 1.0);
  vec3 centerRgb = texelFetch(uCurrLinearTex, coord, 0).rgb;
  float centerLuma = dot(centerRgb, vec3(0.2126, 0.7152, 0.0722));
  float darkBoost = mix(1.0, 2.5, 1.0 - smoothstep(0.03, 0.16, centerLuma));
  float boostedAlpha = (rawAlpha * darkBoost) / max(rawAlpha * darkBoost + (1.0 - rawAlpha), 1e-5);
  float connected = texture(uIslandTex, uv).r;
  float islandGate = smoothstep(0.05, 0.55, connected);
  float gatedCurr = smoothstep(0.03, 0.94, clamp(boostedAlpha * islandGate, 0.0, 1.0));

  if (uResetHistory != 0) {
    fragColor = vec4(gatedCurr, 0.0, 0.0, 1.0);
    return;
  }

  vec3 meanDiff = vec3(0.0);
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      ivec2 clamped = clamp(coord + ivec2(dx, dy), ivec2(0), dims - ivec2(1));
      vec3 c = sqrt(max(texelFetch(uCurrLinearTex, clamped, 0).rgb, vec3(1e-6)));
      vec3 p = sqrt(max(texelFetch(uPrevLinearTex, clamped, 0).rgb, vec3(1e-6)));
      meanDiff += (c - p);
    }
  }
  float motion = length(meanDiff / 9.0);
  float prevAlpha = texelFetch(uPrevAlphaStableTex, coord, 0).r;
  float motionW = smoothstep(0.010, 0.038, motion);
  float blend = mix(0.18, 0.98, motionW);
  float stableAlpha = mix(prevAlpha, gatedCurr, blend);
  fragColor = vec4(stableAlpha, 0.0, 0.0, 1.0);
}
`

export const BG_PREPASS_GLSL = `#version 300 es
precision highp float;
precision highp int;

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uFullLinearTex;
uniform sampler2D uAlphaHiTex;

void main() {
  vec3 lin = texture(uFullLinearTex, vUv).rgb;
  float alphaHi = texture(uAlphaHiTex, vUv).r;
  float bgW = 1.0 - smoothstep(0.02, 0.45, alphaHi);
  fragColor = vec4(lin * bgW, bgW);
}
`

export const DUAL_KAWASE_DOWN_GLSL = `#version 300 es
precision highp float;
precision highp int;

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uSrcTex;
uniform vec2 uHalfPixel;

void main() {
  vec4 acc = texture(uSrcTex, vUv) * 4.0;
  acc += texture(uSrcTex, clamp(vUv - uHalfPixel, 0.0, 1.0));
  acc += texture(uSrcTex, clamp(vUv + uHalfPixel, 0.0, 1.0));
  acc += texture(uSrcTex, clamp(vUv + vec2(uHalfPixel.x, -uHalfPixel.y), 0.0, 1.0));
  acc += texture(uSrcTex, clamp(vUv - vec2(uHalfPixel.x, -uHalfPixel.y), 0.0, 1.0));
  fragColor = acc / 8.0;
}
`

export const DUAL_KAWASE_UP_GLSL = `#version 300 es
precision highp float;
precision highp int;

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uSrcTex;
uniform vec2 uHalfPixel;

void main() {
  vec4 acc = texture(uSrcTex, clamp(vUv + vec2(-uHalfPixel.x * 2.0, 0.0), 0.0, 1.0));
  acc += texture(uSrcTex, clamp(vUv + vec2(-uHalfPixel.x, uHalfPixel.y), 0.0, 1.0)) * 2.0;
  acc += texture(uSrcTex, clamp(vUv + vec2(0.0, uHalfPixel.y * 2.0), 0.0, 1.0));
  acc += texture(uSrcTex, clamp(vUv + vec2(uHalfPixel.x, uHalfPixel.y), 0.0, 1.0)) * 2.0;
  acc += texture(uSrcTex, clamp(vUv + vec2(uHalfPixel.x * 2.0, 0.0), 0.0, 1.0));
  acc += texture(uSrcTex, clamp(vUv + vec2(uHalfPixel.x, -uHalfPixel.y), 0.0, 1.0)) * 2.0;
  acc += texture(uSrcTex, clamp(vUv + vec2(0.0, -uHalfPixel.y * 2.0), 0.0, 1.0));
  acc += texture(uSrcTex, clamp(vUv + vec2(-uHalfPixel.x, -uHalfPixel.y), 0.0, 1.0)) * 2.0;
  fragColor = acc / 12.0;
}
`

export const FINAL_COMPOSITE_GLSL = `#version 300 es
precision highp float;
precision highp int;

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uFullLinearTex;
uniform sampler2D uAlphaHiTex;
uniform sampler2D uBgBlurredTex;
uniform sampler2D uBgImageTex;
uniform sampler2D uDeltaFgTex;
uniform int uEffectMode;
uniform float uEdgeWrapStrength;
uniform float uDitherEnabled;
uniform float uHasDeltaFg;
uniform float uHasBgImage;
uniform vec4 uCoverScaleOffset;

vec3 srgbToLinear(vec3 c) {
  vec3 lo = c / 12.92;
  vec3 hi = pow((c + vec3(0.055)) / 1.055, vec3(2.4));
  return mix(hi, lo, step(c, vec3(0.04045)));
}

vec3 linearToSrgb(vec3 c) {
  vec3 clamped = clamp(c, 0.0, 1.0);
  vec3 lo = clamped * 12.92;
  vec3 hi = 1.055 * pow(clamped, vec3(1.0 / 2.4)) - vec3(0.055);
  return mix(hi, lo, step(clamped, vec3(0.0031308)));
}

float interleavedGradientNoise(vec2 px) {
  return fract(52.9829189 * fract(dot(px, vec2(0.06711056, 0.00583715)))) - 0.5;
}

void main() {
  vec3 srcRgb = texture(uFullLinearTex, vUv).rgb;
  vec3 finalLinear = srcRgb;

  if (uEffectMode > 0) {
    float alphaHi = clamp(texture(uAlphaHiTex, vUv).r, 0.0, 1.0);
    vec4 blurredRaw = texture(uBgBlurredTex, vUv);
    vec3 bEst = blurredRaw.rgb / max(blurredRaw.a, 1e-4);

    vec3 bgLinear = bEst;
    if (uEffectMode == 2 && uHasBgImage > 0.5) {
      vec2 bgUv = vec2(vUv.x, 1.0 - vUv.y);
      vec2 coverUv = clamp(bgUv * uCoverScaleOffset.xy + uCoverScaleOffset.zw, 0.0, 1.0);
      bgLinear = srgbToLinear(texture(uBgImageTex, coverUv).rgb);
    }

    float edgeBand = smoothstep(0.02, 0.25, alphaHi) * (1.0 - smoothstep(0.75, 0.98, alphaHi));
    bool isVirtualBg = uEffectMode == 2;
    float deltaScale = isVirtualBg ? 1.0 : 0.55;
    vec3 fgLinear = srcRgb;

    if (uHasDeltaFg > 0.5) {
      vec3 deltaFg = texture(uDeltaFgTex, vUv).rgb;
      fgLinear = clamp(srcRgb + (1.0 - alphaHi) * deltaFg * edgeBand * deltaScale, 0.0, 1.0);
    } else {
      vec3 unmixed = clamp((srcRgb - (1.0 - alphaHi) * bEst) / max(alphaHi, 0.35), 0.0, 1.0);
      fgLinear = mix(srcRgb, unmixed, edgeBand * deltaScale);
    }

    float wrapMask = 4.0 * alphaHi * (1.0 - alphaHi) * uEdgeWrapStrength;
    fgLinear = mix(fgLinear, bgLinear, clamp(wrapMask, 0.0, 0.35));
    finalLinear = mix(bgLinear, fgLinear, alphaHi);
  }

  vec3 srgb = linearToSrgb(finalLinear);
  if (uDitherEnabled > 0.5) {
    float dither = interleavedGradientNoise(gl_FragCoord.xy) / 255.0;
    srgb = clamp(srgb + vec3(dither), 0.0, 1.0);
  }
  fragColor = vec4(srgb, 1.0);
}
`
