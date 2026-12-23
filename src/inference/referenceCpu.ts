import { extractTensorFloat32, type LoadedModelBundle } from './fp16'

export interface Tensor3D {
  readonly c: number
  readonly h: number
  readonly w: number
  readonly data: Float32Array
}

export interface MicroMatteState {
  r1: Tensor3D | null
  r2: Tensor3D | null
}

export interface MicroMatteForwardResult {
  readonly alphaLogit: Tensor3D
  readonly deltaF: Tensor3D
  readonly r1: Tensor3D
  readonly r2: Tensor3D
}

type ActivationKind = 'none' | 'relu' | 'relu6' | 'hardswish'

const IMAGENET_MEAN: readonly [number, number, number] = [0.485, 0.456, 0.406]
const IMAGENET_STD: readonly [number, number, number] = [0.229, 0.224, 0.225]

interface ConvWeights {
  readonly weight: Float32Array
  readonly bias: Float32Array
  readonly outC: number
  readonly inCPerGroup: number
  readonly kH: number
  readonly kW: number
  readonly groups: number
}

function makeTensor(c: number, h: number, w: number): Tensor3D {
  return { c, h, w, data: new Float32Array(c * h * w) }
}

function applyActivation(value: number, act: ActivationKind): number {
  if (act === 'relu') {
    return value <= 0 ? 0 : value
  }
  if (act === 'relu6') {
    if (value <= 0) return 0
    return value >= 6 ? 6 : value
  }
  if (act === 'hardswish') {
    if (value <= -3) return 0
    if (value >= 3) return value
    return (value * (value + 3)) / 6
  }
  return value
}

function normalizeImageNetV2(input: Tensor3D): Tensor3D {
  const hw = input.h * input.w
  const out = makeTensor(input.c, input.h, input.w)
  for (let c = 0; c < 3; c += 1) {
    const mean = IMAGENET_MEAN[c]
    const std = IMAGENET_STD[c]
    const base = c * hw
    for (let i = 0; i < hw; i += 1) {
      const x = input.data[base + i]
      out.data[base + i] = (Math.sqrt(x < 1e-6 ? 1e-6 : x) - mean) / std
    }
  }
  return out
}

function hardSigmoid(value: number): number {
  if (value <= -3) return 0
  if (value >= 3) return 1
  return (value + 3) / 6
}

function sigmoid(value: number): number {
  return 1 / (1 + Math.exp(-value))
}

function conv2d(
  input: Tensor3D,
  w: ConvWeights,
  stride: number,
  padding: number,
  act: ActivationKind,
  residual?: Tensor3D,
  dilation = 1,
): Tensor3D {
  const outH = Math.floor((input.h + 2 * padding - (w.kH - 1) * dilation - 1) / stride) + 1
  const outW = Math.floor((input.w + 2 * padding - (w.kW - 1) * dilation - 1) / stride) + 1
  const out = makeTensor(w.outC, outH, outW)
  const outPerGroup = w.outC / w.groups
  const inHW = input.h * input.w
  const outHW = outH * outW
  const kSize = w.kH * w.kW
  const wData = w.weight
  const bData = w.bias
  const inData = input.data
  const outData = out.data

  for (let oc = 0; oc < w.outC; oc += 1) {
    const group = Math.floor(oc / outPerGroup)
    const icStart = group * w.inCPerGroup
    const bias = bData[oc]
    const wOcBase = oc * w.inCPerGroup * kSize
    const outBase = oc * outHW

    for (let oy = 0; oy < outH; oy += 1) {
      const iyBase = oy * stride - padding
      for (let ox = 0; ox < outW; ox += 1) {
        const ixBase = ox * stride - padding
        let acc = bias

        for (let icg = 0; icg < w.inCPerGroup; icg += 1) {
          const inChBase = (icStart + icg) * inHW
          const wChBase = wOcBase + icg * kSize
          for (let ky = 0; ky < w.kH; ky += 1) {
            const iy = iyBase + ky * dilation
            if (iy < 0 || iy >= input.h) continue
            const inRowBase = inChBase + iy * input.w
            const wRowBase = wChBase + ky * w.kW
            for (let kx = 0; kx < w.kW; kx += 1) {
              const ix = ixBase + kx * dilation
              if (ix < 0 || ix >= input.w) continue
              acc += inData[inRowBase + ix] * wData[wRowBase + kx]
            }
          }
        }

        const outIdx = outBase + oy * outW + ox
        const activated = applyActivation(acc, act)
        outData[outIdx] = residual ? activated + residual.data[outIdx] : activated
      }
    }
  }

  return out
}

function seBlock(
  input: Tensor3D,
  fc1: ConvWeights,
  fc2: ConvWeights,
  act: ActivationKind = 'relu6',
): Tensor3D {
  const hw = input.h * input.w
  const pooled = makeTensor(input.c, 1, 1)
  for (let c = 0; c < input.c; c += 1) {
    const base = c * hw
    let sum = 0
    for (let i = 0; i < hw; i += 1) {
      sum += input.data[base + i]
    }
    pooled.data[c] = sum / hw
  }

  const mid = conv2d(pooled, fc1, 1, 0, act)
  const logits = conv2d(mid, fc2, 1, 0, 'none')

  const out = makeTensor(input.c, input.h, input.w)
  for (let c = 0; c < input.c; c += 1) {
    const scale = hardSigmoid(logits.data[c])
    const base = c * hw
    for (let i = 0; i < hw; i += 1) {
      out.data[base + i] = input.data[base + i] * scale
    }
  }
  return out
}

function mulTensors(a: Tensor3D, b: Tensor3D): Tensor3D {
  const out = makeTensor(a.c, a.h, a.w)
  for (let i = 0; i < a.data.length; i += 1) {
    out.data[i] = a.data[i] * b.data[i]
  }
  return out
}

function concatTensors(tensors: readonly Tensor3D[]): Tensor3D {
  const h = tensors[0].h
  const w = tensors[0].w
  let totalC = 0
  for (const t of tensors) totalC += t.c
  const out = makeTensor(totalC, h, w)
  let offset = 0
  for (const t of tensors) {
    out.data.set(t.data, offset)
    offset += t.data.length
  }
  return out
}

function sliceChannels(input: Tensor3D, startC: number, endC: number): Tensor3D {
  const hw = input.h * input.w
  const count = endC - startC
  const out = makeTensor(count, input.h, input.w)
  out.data.set(input.data.subarray(startC * hw, endC * hw))
  return out
}

function bilinearResizeAlignCornersFalse(input: Tensor3D, targetH: number, targetW: number): Tensor3D {
  if (input.h === targetH && input.w === targetW) {
    return { c: input.c, h: input.h, w: input.w, data: input.data.slice() }
  }
  const out = makeTensor(input.c, targetH, targetW)
  const scaleY = input.h / targetH
  const scaleX = input.w / targetW
  const inHW = input.h * input.w
  const outHW = targetH * targetW
  const maxY = input.h - 1
  const maxX = input.w - 1

  for (let oy = 0; oy < targetH; oy += 1) {
    const srcY = (oy + 0.5) * scaleY - 0.5
    const y0 = Math.floor(srcY)
    const wy = srcY - y0
    const cy0 = y0 < 0 ? 0 : y0 > maxY ? maxY : y0
    const cy1 = y0 + 1 < 0 ? 0 : y0 + 1 > maxY ? maxY : y0 + 1
    const y0Off = cy0 * input.w
    const y1Off = cy1 * input.w

    for (let ox = 0; ox < targetW; ox += 1) {
      const srcX = (ox + 0.5) * scaleX - 0.5
      const x0 = Math.floor(srcX)
      const wx = srcX - x0
      const cx0 = x0 < 0 ? 0 : x0 > maxX ? maxX : x0
      const cx1 = x0 + 1 < 0 ? 0 : x0 + 1 > maxX ? maxX : x0 + 1

      const w00 = (1 - wy) * (1 - wx)
      const w01 = (1 - wy) * wx
      const w10 = wy * (1 - wx)
      const w11 = wy * wx
      const outPixel = oy * targetW + ox

      for (let c = 0; c < input.c; c += 1) {
        const chBase = c * inHW
        const v00 = input.data[chBase + y0Off + cx0]
        const v01 = input.data[chBase + y0Off + cx1]
        const v10 = input.data[chBase + y1Off + cx0]
        const v11 = input.data[chBase + y1Off + cx1]
        out.data[c * outHW + outPixel] = w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11
      }
    }
  }

  return out
}

export class MicroMatteReferenceCpu {
  readonly bundle: LoadedModelBundle
  readonly r1Channels: number
  readonly r2Channels: number
  private readonly convCache = new Map<string, ConvWeights>()

  constructor(bundle: LoadedModelBundle) {
    this.bundle = bundle
    this.r1Channels = bundle.manifest.architecture.r1_channels
    this.r2Channels = bundle.manifest.architecture.r2_channels
  }

  private getConv(prefix: string): ConvWeights {
    const existing = this.convCache.get(prefix)
    if (existing) return existing

    const wName = `${prefix}.weight`
    const bName = `${prefix}.bias`
    const spec = this.bundle.tensorByName.get(wName)
    if (!spec || spec.shape.length !== 4) {
      throw new Error(`Invalid or missing conv weight tensor "${wName}"`)
    }
    const [outC, inCPerGroup, kH, kW] = spec.shape
    const groups = inCPerGroup === 1 && outC > 1 && prefix.includes('dw') ? outC : 1
    const weights: ConvWeights = {
      weight: extractTensorFloat32(this.bundle, wName),
      bias: extractTensorFloat32(this.bundle, bName),
      outC,
      inCPerGroup,
      kH,
      kW,
      groups,
    }
    this.convCache.set(prefix, weights)
    return weights
  }

  private runMbv3Ir(
    x: Tensor3D,
    prefix: string,
    stride: number,
    hasExpand: boolean,
    hasSe: boolean,
    act: ActivationKind,
    dilation = 1,
  ): Tensor3D {
    let h = x
    if (hasExpand) {
      h = conv2d(h, this.getConv(`${prefix}.expand.conv`), 1, 0, act)
    }
    const dwW = this.getConv(`${prefix}.dw.conv`)
    h = conv2d(h, dwW, stride, Math.floor(dwW.kH / 2) * dilation, act, undefined, dilation)
    if (hasSe) {
      h = seBlock(h, this.getConv(`${prefix}.se.fc1`), this.getConv(`${prefix}.se.fc2`), 'relu')
    }
    const projW = this.getConv(`${prefix}.proj.conv`)
    const useRes = stride === 1 && x.c === projW.outC
    return conv2d(h, projW, 1, 0, 'none', useRes ? x : undefined)
  }

  private runUib(
    x: Tensor3D,
    prefix: string,
    stride: number,
    se: boolean,
    act: ActivationKind,
  ): Tensor3D {
    const expW = this.getConv(`${prefix}.expand.conv`)
    const dwW = this.getConv(`${prefix}.dw.conv`)
    const projW = this.getConv(`${prefix}.proj.conv`)
    let h = conv2d(x, expW, 1, 0, act)
    h = conv2d(h, dwW, stride, Math.floor(dwW.kH / 2), act)
    if (se) {
      h = seBlock(h, this.getConv(`${prefix}.se.fc1`), this.getConv(`${prefix}.se.fc2`))
    }
    const useRes = stride === 1 && x.c === projW.outC
    return conv2d(h, projW, 1, 0, 'none', useRes ? x : undefined)
  }

  private runExtraDw(
    x: Tensor3D,
    prefix: string,
    stride: number,
    se: boolean,
    act: ActivationKind,
  ): Tensor3D {
    const dw1W = this.getConv(`${prefix}.dw1.conv`)
    const expW = this.getConv(`${prefix}.expand.conv`)
    const dw2W = this.getConv(`${prefix}.dw2.conv`)
    const projW = this.getConv(`${prefix}.proj.conv`)
    let h = conv2d(x, dw1W, 1, Math.floor(dw1W.kH / 2), act)
    h = conv2d(h, expW, 1, 0, act)
    h = conv2d(h, dw2W, stride, Math.floor(dw2W.kH / 2), act)
    if (se) {
      h = seBlock(h, this.getConv(`${prefix}.se.fc1`), this.getConv(`${prefix}.se.fc2`))
    }
    const useRes = stride === 1 && x.c === projW.outC
    return conv2d(h, projW, 1, 0, 'none', useRes ? x : undefined)
  }

  private runStarDw5(
    x: Tensor3D,
    prefix: string,
    se: boolean,
    act: ActivationKind,
  ): Tensor3D {
    const f1W = this.getConv(`${prefix}.f1.conv`)
    const f2W = this.getConv(`${prefix}.f2.conv`)
    const dwW = this.getConv(`${prefix}.dw.conv`)
    const projW = this.getConv(`${prefix}.proj.conv`)
    const a = conv2d(x, f1W, 1, 0, act)
    const b = conv2d(x, f2W, 1, 0, 'none')
    let h = mulTensors(a, b)
    h = conv2d(h, dwW, 1, Math.floor(dwW.kH / 2), act)
    if (se) {
      h = seBlock(h, this.getConv(`${prefix}.se.fc1`), this.getConv(`${prefix}.se.fc2`))
    }
    const useRes = x.c === projW.outC
    return conv2d(h, projW, 1, 0, 'none', useRes ? x : undefined)
  }

  private runLraspp(x: Tensor3D): Tensor3D {
    const localW = this.getConv('lraspp.local_branch.conv')
    const globalW = this.getConv('lraspp.global_conv')
    const local = conv2d(x, localW, 1, 0, 'relu6')

    const hw = x.h * x.w
    const pooled = makeTensor(x.c, 1, 1)
    for (let c = 0; c < x.c; c += 1) {
      const base = c * hw
      let sum = 0
      for (let i = 0; i < hw; i += 1) {
        sum += x.data[base + i]
      }
      pooled.data[c] = sum / hw
    }
    const ctxLogits = conv2d(pooled, globalW, 1, 0, 'none')
    const out = makeTensor(local.c, local.h, local.w)
    for (let c = 0; c < local.c; c += 1) {
      const gate = hardSigmoid(ctxLogits.data[c])
      const base = c * hw
      for (let i = 0; i < hw; i += 1) {
        out.data[base + i] = local.data[base + i] * gate
      }
    }
    return out
  }

  private runLrasppContext(x: Tensor3D): Tensor3D {
    const localPwW = this.getConv('lraspp.local_pw.conv')
    const ctxDwW = this.getConv('lraspp.ctx_dw.conv')
    const ctxPwW = this.getConv('lraspp.ctx_pw.conv')
    const globalW = this.getConv('lraspp.global_conv')
    const localPw = conv2d(x, localPwW, 1, 0, 'relu6')
    const ctxDw = conv2d(x, ctxDwW, 1, Math.floor(ctxDwW.kH / 2) * 2, 'relu6', undefined, 2)
    const local = conv2d(ctxDw, ctxPwW, 1, 0, 'relu6', localPw)

    const hw = x.h * x.w
    const pooled = makeTensor(x.c, 1, 1)
    for (let c = 0; c < x.c; c += 1) {
      const base = c * hw
      let sum = 0
      for (let i = 0; i < hw; i += 1) {
        sum += x.data[base + i]
      }
      pooled.data[c] = sum / hw
    }
    const ctxLogits = conv2d(pooled, globalW, 1, 0, 'none')
    const out = makeTensor(local.c, local.h, local.w)
    for (let c = 0; c < local.c; c += 1) {
      const gate = hardSigmoid(ctxLogits.data[c])
      const base = c * hw
      for (let i = 0; i < hw; i += 1) {
        out.data[base + i] = local.data[base + i] * gate
      }
    }
    return out
  }

  private runGru(
    x: Tensor3D,
    hPrev: Tensor3D | null,
    prefix: string,
    hiddenC: number,
  ): { out: Tensor3D; nextH: Tensor3D } {
    const splitMode = hiddenC < x.c
    const xRec = splitMode ? sliceChannels(x, 0, hiddenC) : x
    const xPass = splitMode ? sliceChannels(x, hiddenC, x.c) : null
    const h = hPrev ?? makeTensor(hiddenC, x.h, x.w)

    const gatesDw = this.getConv(`${prefix}.gates_dw.conv`)
    const gatesPw = this.getConv(`${prefix}.gates_pw`)
    const candDw = this.getConv(`${prefix}.cand_dw.conv`)
    const candPw = this.getConv(`${prefix}.cand_pw`)

    const xh = concatTensors([xRec, h])
    const gates = conv2d(conv2d(xh, gatesDw, 1, 1, 'none'), gatesPw, 1, 0, 'none')
    const hw = x.h * x.w
    const hiddenLen = hiddenC * hw
    const r = new Float32Array(hiddenLen)
    const z = new Float32Array(hiddenLen)
    for (let i = 0; i < hiddenLen; i += 1) {
      r[i] = sigmoid(gates.data[i])
      z[i] = sigmoid(gates.data[hiddenLen + i])
    }

    const rh = makeTensor(hiddenC, x.h, x.w)
    for (let i = 0; i < hiddenLen; i += 1) {
      rh.data[i] = r[i] * h.data[i]
    }
    const xrh = concatTensors([xRec, rh])
    const cand = conv2d(conv2d(xrh, candDw, 1, 1, 'none'), candPw, 1, 0, 'none')

    const nextH = makeTensor(hiddenC, x.h, x.w)
    for (let i = 0; i < hiddenLen; i += 1) {
      const hTilde = Math.tanh(cand.data[i])
      nextH.data[i] = (1 - z[i]) * h.data[i] + z[i] * hTilde
    }

    const out = xPass ? concatTensors([nextH, xPass]) : nextH
    return { out, nextH }
  }

  forward(input: Tensor3D, state: MicroMatteState | null = null): MicroMatteForwardResult {
    if (input.c !== 3 || input.h % 16 !== 0 || input.w % 16 !== 0) {
      throw new Error(
        `Invalid MicroMatte input shape (${input.c}, ${input.h}, ${input.w}); expected (3, H%16==0, W%16==0)`,
      )
    }

    const variant = this.bundle.manifest.variant
    if (variant === 'v2' || variant === 'v25' || variant === 'v3') {
      let e0: Tensor3D
      let e1: Tensor3D
      let e2: Tensor3D
      let e3: Tensor3D

      if (variant === 'v3') {
        e0 = conv2d(normalizeImageNetV2(input), this.getConv('enc0.0.conv'), 2, 1, 'hardswish')
        e0 = this.runMbv3Ir(e0, 'enc0.1', 1, false, false, 'relu')

        e1 = this.runMbv3Ir(e0, 'enc1.0', 2, true, false, 'relu')
        e1 = this.runMbv3Ir(e1, 'enc1.1', 1, true, false, 'relu')

        e2 = this.runMbv3Ir(e1, 'enc2.0', 2, true, true, 'relu')
        e2 = this.runMbv3Ir(e2, 'enc2.1', 1, true, true, 'relu')
        e2 = this.runMbv3Ir(e2, 'enc2.2', 1, true, true, 'relu')

        e3 = this.runMbv3Ir(e2, 'enc3.0', 2, true, false, 'hardswish')
        e3 = this.runMbv3Ir(e3, 'enc3.1', 1, true, false, 'hardswish')
        e3 = this.runMbv3Ir(e3, 'enc3.2', 1, true, false, 'hardswish')
        e3 = this.runMbv3Ir(e3, 'enc3.3', 1, true, false, 'hardswish')
        e3 = this.runMbv3Ir(e3, 'enc3.4', 1, true, true, 'hardswish')
        e3 = this.runMbv3Ir(e3, 'enc3.5', 1, true, true, 'hardswish')
        e3 = this.runMbv3Ir(e3, 'enc3.6', 1, true, true, 'hardswish', 2)
      } else {
        e0 = conv2d(normalizeImageNetV2(input), this.getConv('enc0.conv'), 2, 1, 'hardswish')

        e1 = this.runMbv3Ir(e0, 'enc1.0', 2, false, true, 'relu')

        e2 = this.runMbv3Ir(e1, 'enc2.0', 2, true, false, 'relu')
        e2 = this.runMbv3Ir(e2, 'enc2.1', 1, true, false, 'relu')

        e3 = this.runMbv3Ir(e2, 'enc3.0', 2, true, true, 'hardswish')
        e3 = this.runMbv3Ir(e3, 'enc3.1', 1, true, true, 'hardswish')
        e3 = this.runMbv3Ir(e3, 'enc3.2', 1, true, true, 'hardswish')
        e3 = this.runMbv3Ir(e3, 'enc3.3', 1, true, true, 'hardswish')
        e3 = this.runMbv3Ir(e3, 'enc3.4', 1, true, true, 'hardswish')
        if (variant === 'v25') {
          e3 = this.runMbv3Ir(e3, 'enc3.5', 1, true, true, 'hardswish', 2)
        }
      }

      const ctx = variant === 'v25' || variant === 'v3' ? this.runLrasppContext(e3) : this.runLraspp(e3)
      const g1 = this.runGru(ctx, state?.r1 ?? null, 'gru1', this.r1Channels)

      const u1Up = bilinearResizeAlignCornersFalse(g1.out, e2.h, e2.w)
      let u1 = conv2d(concatTensors([u1Up, e2]), this.getConv('dec1.fuse_pw.conv'), 1, 0, 'relu6')
      u1 = conv2d(u1, this.getConv('dec1.refine.fused_conv'), 1, 1, 'relu6')

      const g2 = this.runGru(u1, state?.r2 ?? null, 'gru2', this.r2Channels)

      const u2Up = bilinearResizeAlignCornersFalse(g2.out, e1.h, e1.w)
      let u2 = conv2d(concatTensors([u2Up, e1]), this.getConv('dec2.fuse_pw.conv'), 1, 0, 'relu6')
      u2 = conv2d(u2, this.getConv('dec2.refine_dw.conv'), 1, 1, 'relu6')
      u2 = conv2d(u2, this.getConv('dec2.refine_pw.conv'), 1, 0, 'relu6')

      const u3Up = bilinearResizeAlignCornersFalse(u2, e0.h, e0.w)
      const rgbHalf = bilinearResizeAlignCornersFalse(input, e0.h, e0.w)
      let u3 = conv2d(
        concatTensors([u3Up, e0, rgbHalf]),
        this.getConv('dec3.fuse_pw.conv'),
        1,
        0,
        'relu6',
      )
      u3 = conv2d(u3, this.getConv('dec3.refine_dw.conv'), 1, 1, 'relu6')
      u3 = conv2d(u3, this.getConv('dec3.refine_pw.conv'), 1, 0, 'relu6')

      const u4Up = bilinearResizeAlignCornersFalse(u3, input.h, input.w)
      let u4 = conv2d(concatTensors([u4Up, input]), this.getConv('dec4.fuse_pw.conv'), 1, 0, 'relu6')
      u4 = conv2d(u4, this.getConv('dec4.refine_dw.conv'), 1, 1, 'relu6')
      u4 = conv2d(u4, this.getConv('dec4.refine_pw.conv'), 1, 0, 'relu6')

      const headOut = conv2d(u4, this.getConv('head.proj'), 1, 0, 'none')
      const hw = headOut.h * headOut.w
      const alphaLogit = makeTensor(1, headOut.h, headOut.w)
      const deltaF = makeTensor(3, headOut.h, headOut.w)
      alphaLogit.data.set(headOut.data.subarray(0, hw))
      for (let i = 0; i < 3 * hw; i += 1) {
        deltaF.data[i] = Math.tanh(headOut.data[hw + i])
      }

      return { alphaLogit, deltaF, r1: g1.nextH, r2: g2.nextH }
    }

    const s0 = conv2d(input, this.getConv('stem.fused_conv'), 2, 1, 'hardswish')

    let e1 = this.runUib(s0, 'enc1.0', 2, false, 'hardswish')
    e1 = this.runExtraDw(e1, 'enc1.1', 1, true, 'hardswish')

    let e2 = this.runUib(e1, 'enc2.0', 2, false, 'hardswish')
    e2 = this.runExtraDw(e2, 'enc2.1', 1, true, 'hardswish')
    e2 = this.runStarDw5(e2, 'enc2.2', false, 'relu6')

    let e3 = this.runUib(e2, 'enc3.0', 2, false, 'hardswish')
    e3 = this.runStarDw5(e3, 'enc3.1', true, 'relu6')
    e3 = this.runStarDw5(e3, 'enc3.2', false, 'relu6')

    const ctx = this.runLraspp(e3)
    const g1 = this.runGru(ctx, state?.r1 ?? null, 'gru1', this.r1Channels)

    const u1Up = bilinearResizeAlignCornersFalse(g1.out, e2.h, e2.w)
    let u1 = conv2d(concatTensors([u1Up, e2]), this.getConv('dec1.fuse_pw.conv'), 1, 0, 'relu6')
    u1 = conv2d(u1, this.getConv('dec1.refine.fused_conv'), 1, 1, 'relu6')

    const g2 = this.runGru(u1, state?.r2 ?? null, 'gru2', this.r2Channels)

    const u2Up = bilinearResizeAlignCornersFalse(g2.out, e1.h, e1.w)
    let u2 = conv2d(concatTensors([u2Up, e1]), this.getConv('dec2.fuse_pw.conv'), 1, 0, 'relu6')
    u2 = conv2d(u2, this.getConv('dec2.refine_dw.conv'), 1, 1, 'relu6')
    u2 = conv2d(u2, this.getConv('dec2.refine_pw.conv'), 1, 0, 'relu6')

    const u3Up = bilinearResizeAlignCornersFalse(u2, s0.h, s0.w)
    const rgbHalf = bilinearResizeAlignCornersFalse(input, s0.h, s0.w)
    let u3 = conv2d(
      concatTensors([u3Up, s0, rgbHalf]),
      this.getConv('dec3.fuse_pw.conv'),
      1,
      0,
      'relu6',
    )
    u3 = conv2d(u3, this.getConv('dec3.refine_dw.conv'), 1, 1, 'relu6')
    u3 = conv2d(u3, this.getConv('dec3.refine_pw.conv'), 1, 0, 'relu6')

    const headOut = conv2d(u3, this.getConv('head.proj'), 1, 0, 'none')
    const hw = headOut.h * headOut.w
    const alphaLogit = makeTensor(1, headOut.h, headOut.w)
    const deltaF = makeTensor(3, headOut.h, headOut.w)
    alphaLogit.data.set(headOut.data.subarray(0, hw))
    for (let i = 0; i < 3 * hw; i += 1) {
      deltaF.data[i] = Math.tanh(headOut.data[hw + i])
    }

    return { alphaLogit, deltaF, r1: g1.nextH, r2: g2.nextH }
  }
}
