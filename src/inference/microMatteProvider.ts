import { getDefaultModelUrls } from '../defaultModel'
import type {
  GpuBindGroup,
  GpuBuffer,
  GpuCommandEncoder,
  GpuComputePipeline,
  GpuDevice,
  GpuTexture,
  MatteBackend,
  MatteOutputWebGL2,
  MatteOutputWebGPU,
  MatteProvider,
  ModelSource,
} from '../types'
import { extractTensorFloat32, loadMicroMatteBundle, type LoadedModelBundle } from './fp16'
import {
  INFER_CHANNEL_GATE_GLSL,
  INFER_CONV2D_GLSL,
  INFER_FULLSCREEN_VERT_GLSL,
  INFER_GAP_GLSL,
  INFER_GRU_COMBINE_GLSL,
  INFER_GRU_PREP_GLSL,
  INFER_HEAD_OUT_GLSL,
  INFER_INGEST_RGB_GLSL,
  INFER_MUL_GLSL,
  INFER_UPSAMPLE_CONCAT_GLSL,
} from './kernelsGlsl'
import {
  CONV2D_WGSL,
  DS_CONV_GRU_COMBINE_WGSL,
  DS_CONV_GRU_PREP_WGSL,
  HEAD_TO_TEXTURES_WGSL,
  LRASPP_GATE_WGSL,
  SE_GATE_WGSL,
  STAR_MUL_WGSL,
  TEX_TO_CHW_AND_HALF_RGB_WGSL,
  UPSAMPLE_CONCAT_WGSL,
} from './kernelsWgsl'

const GPU_TEXTURE_USAGE_TEXTURE_BINDING = 0x04
const GPU_TEXTURE_USAGE_STORAGE_BINDING = 0x08

const GPU_BUFFER_USAGE_COPY_DST = 0x0008
const GPU_BUFFER_USAGE_UNIFORM = 0x0040
const GPU_BUFFER_USAGE_STORAGE = 0x0080

type ActivationCode = 0 | 1 | 2 | 3

type ActivationName = 'none' | 'relu' | 'relu6' | 'hardswish'

interface ConvMeta {
  readonly prefix: string
  readonly outC: number
  readonly inCPerGroup: number
  readonly kSize: number
  readonly groups: number
}

interface ArchDims {
  readonly c0: number
  readonly c1: number
  readonly c2: number
  readonly c3: number
  readonly d0: number
  readonly d1: number
  readonly d2: number
  readonly d3: number
  readonly dec3Out: number
  readonly dec4Out: number
  readonly r1: number
  readonly r2: number
}

interface WebGpuPipelines {
  ingest: GpuComputePipeline
  conv2d: GpuComputePipeline
  seGate: GpuComputePipeline
  starMul: GpuComputePipeline
  lrasppGate: GpuComputePipeline
  gruPrep: GpuComputePipeline
  gruCombine: GpuComputePipeline
  upsampleConcat: GpuComputePipeline
  headOut: GpuComputePipeline
}

interface WebGpuDispatch {
  readonly pipeline: GpuComputePipeline
  readonly bindGroup: GpuBindGroup
  readonly x: number
  readonly y: number
  readonly z: number
}

interface WebGpuStep {
  readonly normal: WebGpuDispatch
  readonly reset: WebGpuDispatch
}

interface WebGpuGraph {
  readonly width: number
  readonly height: number
  readonly outW: number
  readonly outH: number
  readonly alphaTexture: GpuTexture
  readonly deltaFgTexture: GpuTexture
  readonly scratchBuffers: GpuBuffer[]
  readonly uniformBuffers: GpuBuffer[]
  readonly stateR1: [GpuBuffer, GpuBuffer]
  readonly stateR2: [GpuBuffer, GpuBuffer]
  readonly stepsByParity: readonly [readonly WebGpuStep[], readonly WebGpuStep[]]
}

interface GlProgramBundle {
  readonly program: WebGLProgram
  readonly uniforms: Map<string, WebGLUniformLocation | null>
}

interface GlPrograms {
  ingest: GlProgramBundle
  conv2d: GlProgramBundle
  gap: GlProgramBundle
  channelGate: GlProgramBundle
  mul: GlProgramBundle
  gruPrep: GlProgramBundle
  gruCombine: GlProgramBundle
  upsampleConcat: GlProgramBundle
  headOut: GlProgramBundle
}

interface GlWeightTex {
  readonly texture: WebGLTexture
  readonly width: number
  readonly height: number
}

interface GlTarget {
  readonly texture: WebGLTexture
  readonly fbo: WebGLFramebuffer
  readonly width: number
  readonly height: number
  readonly channels: number
  readonly spatialH: number
  readonly spatialW: number
}

interface GlScratchSet {
  readonly width: number
  readonly height: number
  readonly halfW: number
  readonly halfH: number
  readonly outW: number
  readonly outH: number
  readonly rgbFull: GlTarget
  readonly rgbHalf: GlTarget
  readonly rgbNorm: GlTarget | null
  readonly stem: GlTarget
  readonly enc1: GlTarget
  readonly enc2: GlTarget
  readonly enc3: GlTarget
  readonly tmpA: GlTarget
  readonly tmpB: GlTarget
  readonly tmpC: GlTarget
  readonly tmpD: GlTarget
  readonly tmpE: GlTarget
  readonly enc16A: GlTarget | null
  readonly enc16B: GlTarget | null
  readonly dec4Cat: GlTarget | null
  readonly dec4A: GlTarget | null
  readonly dec4B: GlTarget | null
  readonly gapTex: GlTarget
  readonly gateTex: GlTarget
  readonly headTex: GlTarget
  readonly alphaOut: GlTarget
  readonly deltaFgOut: GlTarget
  readonly stateR1: [GlTarget, GlTarget]
  readonly stateR2: [GlTarget, GlTarget]
  readonly allTargets: GlTarget[]
}

export interface MicroMatteProviderOptions {
  modelBaseUrl?: string
  modelSource?: ModelSource
  bundle?: LoadedModelBundle
}

function isWebGl2Context(value: GpuDevice | WebGL2RenderingContext): value is WebGL2RenderingContext {
  return 'createVertexArray' in value && 'texStorage2D' in value
}

function ceilDiv(n: number, d: number): number {
  return Math.max(1, Math.ceil(n / d))
}

function alignTo4(n: number): number {
  return Math.max(4, Math.ceil(n / 4) * 4)
}

function channelGroups(channels: number): number {
  return Math.max(1, Math.ceil(channels / 4))
}

function extractConvMeta(bundle: LoadedModelBundle, prefix: string): ConvMeta {
  const spec = bundle.tensorByName.get(`${prefix}.weight`)
  if (!spec || spec.shape.length !== 4) {
    throw new Error(`Missing or invalid weight tensor "${prefix}.weight"`)
  }
  const [outC, inCPerGroup, kH, kW] = spec.shape
  if (kH !== kW) {
    throw new Error(`Non-square kernel (${kH}x${kW}) unsupported for "${prefix}"`)
  }
  const groups = inCPerGroup === 1 && outC > 1 && prefix.includes('dw') ? outC : 1
  return { prefix, outC, inCPerGroup, kSize: kH, groups }
}

function getConvDilation(bundle: LoadedModelBundle, prefix: string): number {
  const ops = bundle.manifest.ops
  if (!ops) return 1
  for (let i = 0; i < ops.length; i += 1) {
    if (ops[i].name === prefix) {
      return ops[i].dilation ?? 1
    }
  }
  return 1
}

function readArchDims(bundle: LoadedModelBundle): ArchDims {
  const arch = bundle.manifest.architecture
  const d0 = arch.dec_channels[0]
  const d1 = arch.dec_channels[1]
  const d2 = arch.dec_channels[2]
  const d3 = arch.dec_channels[3] ?? 0
  const variant = bundle.manifest.variant
  const isFullRes = variant === 'v2' || variant === 'v25' || variant === 'v3'
  const dec3Out = bundle.tensorByName.has('dec3.refine_pw.conv.weight')
    ? extractConvMeta(bundle, 'dec3.refine_pw.conv').outC
    : d2
  const dec4Out =
    isFullRes && bundle.tensorByName.has('dec4.refine_pw.conv.weight')
      ? extractConvMeta(bundle, 'dec4.refine_pw.conv').outC
      : d3
  return {
    c0: arch.enc_channels[0],
    c1: arch.enc_channels[1],
    c2: arch.enc_channels[2],
    c3: arch.enc_channels[3],
    d0,
    d1,
    d2,
    d3,
    dec3Out,
    dec4Out,
    r1: arch.r1_channels,
    r2: arch.r2_channels,
  }
}

function getActivationCode(name: ActivationName): ActivationCode {
  if (name === 'relu6') return 1
  if (name === 'hardswish') return 2
  if (name === 'relu') return 3
  return 0
}

export class MicroMatteProvider implements MatteProvider {
  private readonly modelSource: ModelSource
  private bundle: LoadedModelBundle | null
  private pendingReset = true
  private stateParity: 0 | 1 = 0
  private lastInputTexture: GpuTexture | null = null

  private gpuDevice: GpuDevice | null = null
  private gpuPipelines: WebGpuPipelines | null = null
  private gpuWeights = new Map<string, GpuBuffer>()
  private gpuDummyBuffer: GpuBuffer | null = null
  private gpuGraph: WebGpuGraph | null = null

  private gl: WebGL2RenderingContext | null = null
  private glVao: WebGLVertexArrayObject | null = null
  private glPrograms: GlPrograms | null = null
  private glWeights = new Map<string, GlWeightTex>()
  private glDummyTex: WebGLTexture | null = null
  private glScratch: GlScratchSet | null = null

  constructor(options: MicroMatteProviderOptions = {}) {
    this.modelSource = options.modelSource ?? options.modelBaseUrl ?? getDefaultModelUrls()
    this.bundle = options.bundle ?? null
  }

  async init(backend: MatteBackend, deviceOrGl: GpuDevice | WebGL2RenderingContext): Promise<void> {
    this.dispose()
    if (!this.bundle) {
      this.bundle = await loadMicroMatteBundle(this.modelSource)
    }
    this.pendingReset = true
    this.stateParity = 0

    if (backend === 'webgpu' && !isWebGl2Context(deviceOrGl)) {
      this.initWebGPU(deviceOrGl, this.bundle)
      return
    }
    if (backend === 'webgl2' && isWebGl2Context(deviceOrGl)) {
      this.initWebGL2(deviceOrGl, this.bundle)
    }
  }

  private initWebGPU(device: GpuDevice, bundle: LoadedModelBundle): void {
    const makePipeline = (code: string, label: string): GpuComputePipeline =>
      device.createComputePipeline({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code, label }), entryPoint: 'main' },
        label,
      })

    this.gpuPipelines = {
      ingest: makePipeline(TEX_TO_CHW_AND_HALF_RGB_WGSL, 'mm-ingest'),
      conv2d: makePipeline(CONV2D_WGSL, 'mm-conv2d'),
      seGate: makePipeline(SE_GATE_WGSL, 'mm-se-gate'),
      starMul: makePipeline(STAR_MUL_WGSL, 'mm-star-mul'),
      lrasppGate: makePipeline(LRASPP_GATE_WGSL, 'mm-lraspp-gate'),
      gruPrep: makePipeline(DS_CONV_GRU_PREP_WGSL, 'mm-gru-prep'),
      gruCombine: makePipeline(DS_CONV_GRU_COMBINE_WGSL, 'mm-gru-combine'),
      upsampleConcat: makePipeline(UPSAMPLE_CONCAT_WGSL, 'mm-upsample-concat'),
      headOut: makePipeline(HEAD_TO_TEXTURES_WGSL, 'mm-head-out'),
    }

    const dummy = device.createBuffer({
      size: 16,
      usage: GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST,
      label: 'mm-dummy',
    })
    device.queue.writeBuffer(dummy, 0, new Float32Array(4))
    this.gpuDummyBuffer = dummy

    for (const spec of bundle.manifest.tensors) {
      const f32 = extractTensorFloat32(bundle, spec.name)
      const buf = device.createBuffer({
        size: Math.max(16, alignTo4(f32.byteLength)),
        usage: GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST,
        label: `mm-w-${spec.name}`,
      })
      device.queue.writeBuffer(buf, 0, f32)
      this.gpuWeights.set(spec.name, buf)
    }

    this.gpuDevice = device
  }

  private getGpuWeight(name: string): GpuBuffer {
    const buf = this.gpuWeights.get(name)
    if (!buf) {
      throw new Error(`Missing GPU weight buffer "${name}"`)
    }
    return buf
  }

  private makeUniformBuffer(device: GpuDevice, values: Uint32Array, uniformBuffers: GpuBuffer[]): GpuBuffer {
    const byteSize = Math.max(16, Math.ceil(values.byteLength / 16) * 16)
    const padded = values.byteLength === byteSize ? values : new Uint32Array(byteSize / 4)
    if (padded !== values) padded.set(values)
    const buf = device.createBuffer({
      size: byteSize,
      usage: GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_COPY_DST,
      label: 'mm-uniform',
    })
    device.queue.writeBuffer(buf, 0, padded)
    uniformBuffers.push(buf)
    return buf
  }

  private makeStorageBuffer(device: GpuDevice, floats: number, scratchBuffers: GpuBuffer[]): GpuBuffer {
    const buf = device.createBuffer({
      size: Math.max(16, floats * 4),
      usage: GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST,
      label: 'mm-act',
    })
    scratchBuffers.push(buf)
    return buf
  }

  private buildWebGpuGraph(inputTexture: GpuTexture): WebGpuGraph {
    const device = this.gpuDevice!
    const pipelines = this.gpuPipelines!
    const bundle = this.bundle!
    const dummy = this.gpuDummyBuffer!
    const dims = readArchDims(bundle)

    const width = inputTexture.width
    const height = inputTexture.height
    if (width % 16 !== 0 || height % 16 !== 0) {
      throw new Error(`MicroMatte input dimensions must be divisible by 16, got ${width}x${height}`)
    }

    this.destroyWebGpuGraph()
    const variant = bundle.manifest.variant
    const isV3 = variant === 'v3'
    const isV25 = variant === 'v25'
    const hasLrasppContext = isV25 || isV3
    const isV2 = variant === 'v2' || hasLrasppContext
    const w2 = width / 2
    const h2 = height / 2
    const w4 = width / 4
    const h4 = height / 4
    const w8 = width / 8
    const h8 = height / 8
    const w16 = width / 16
    const h16 = height / 16
    const outW = isV2 ? width : w2
    const outH = isV2 ? height : h2

    const scratchBuffers: GpuBuffer[] = []
    const uniformBuffers: GpuBuffer[] = []

    const texUsage = GPU_TEXTURE_USAGE_TEXTURE_BINDING | GPU_TEXTURE_USAGE_STORAGE_BINDING
    const alphaTexture = device.createTexture({
      size: { width: outW, height: outH },
      format: 'rgba16float',
      usage: texUsage,
      label: 'mm-alpha',
    })
    const deltaFgTexture = device.createTexture({
      size: { width: outW, height: outH },
      format: 'rgba16float',
      usage: texUsage,
      label: 'mm-delta-fg',
    })

    const rgbFull = this.makeStorageBuffer(device, 3 * height * width, scratchBuffers)
    const rgbHalf = this.makeStorageBuffer(device, 3 * h2 * w2, scratchBuffers)
    const rgbNorm = isV2 ? this.makeStorageBuffer(device, 3 * height * width, scratchBuffers) : null
    const stem = this.makeStorageBuffer(device, dims.c0 * h2 * w2, scratchBuffers)
    const enc1 = this.makeStorageBuffer(device, dims.c1 * h4 * w4, scratchBuffers)
    const enc2 = this.makeStorageBuffer(device, dims.c2 * h8 * w8, scratchBuffers)
    const enc3 = this.makeStorageBuffer(device, dims.c3 * h16 * w16, scratchBuffers)

    let maxSeInC = 0
    for (const spec of bundle.manifest.tensors) {
      if (spec.name.endsWith('.se.fc1.weight') && spec.shape.length === 4) {
        if (spec.shape[1] > maxSeInC) maxSeInC = spec.shape[1]
      }
    }
    const maxTmp = Math.max(
      dims.c0 * 2 * h2 * w2,
      dims.c1 * 2 * h4 * w4,
      dims.c2 * 2 * h8 * w8,
      dims.c3 * 2 * h16 * w16,
      (dims.d2 + dims.c0 + 3) * h2 * w2,
      (dims.d1 + dims.c1) * h4 * w4,
      (dims.d0 + dims.c2) * h8 * w8,
      isV2 ? (dims.dec3Out + 3) * height * width : 0,
      isV3 ? 64 * h2 * w2 : 0,
      isV2 ? 72 * h4 * w4 : 0,
      isV2 ? (isV3 ? 240 : 96) * h8 * w8 : 0,
      isV2 ? Math.max(isV3 ? 672 : 240, maxSeInC) * h16 * w16 : 0,
    )
    const tmpA = this.makeStorageBuffer(device, maxTmp, scratchBuffers)
    const tmpB = this.makeStorageBuffer(device, maxTmp, scratchBuffers)
    const tmpC = this.makeStorageBuffer(device, maxTmp, scratchBuffers)
    const tmpD = this.makeStorageBuffer(device, maxTmp, scratchBuffers)
    const tmpE = this.makeStorageBuffer(device, maxTmp, scratchBuffers)
    const headBuf = this.makeStorageBuffer(device, 4 * outH * outW, scratchBuffers)

    const stateR1: [GpuBuffer, GpuBuffer] = [
      this.makeStorageBuffer(device, dims.r1 * h16 * w16, scratchBuffers),
      this.makeStorageBuffer(device, dims.r1 * h16 * w16, scratchBuffers),
    ]
    const stateR2: [GpuBuffer, GpuBuffer] = [
      this.makeStorageBuffer(device, dims.r2 * h8 * w8, scratchBuffers),
      this.makeStorageBuffer(device, dims.r2 * h8 * w8, scratchBuffers),
    ]

    const makeStep = (dispatch: WebGpuDispatch, resetDispatch?: WebGpuDispatch): WebGpuStep => ({
      normal: dispatch,
      reset: resetDispatch ?? dispatch,
    })

    const encodeConv = (
      prefix: string,
      inp: GpuBuffer,
      out: GpuBuffer,
      inC: number,
      inH: number,
      inW: number,
      stride: number,
      act: ActivationName,
      residual?: GpuBuffer,
      dilation?: number,
    ): WebGpuStep => {
      const meta = extractConvMeta(bundle, prefix)
      const d = dilation ?? getConvDilation(bundle, prefix)
      const padding = Math.floor(meta.kSize / 2) * d
      const outH = Math.floor((inH + 2 * padding - (meta.kSize - 1) * d - 1) / stride) + 1
      const outW = Math.floor((inW + 2 * padding - (meta.kSize - 1) * d - 1) / stride) + 1
      const uBuf = this.makeUniformBuffer(
        device,
        new Uint32Array([
          inC,
          inH,
          inW,
          meta.outC,
          outH,
          outW,
          meta.kSize,
          stride,
          padding,
          meta.groups,
          getActivationCode(act),
          residual ? 1 : 0,
          d,
          0,
          0,
          0,
        ]),
        uniformBuffers,
      )
      const bg = device.createBindGroup({
        layout: pipelines.conv2d.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: inp } },
          { binding: 2, resource: { buffer: this.getGpuWeight(`${prefix}.weight`) } },
          { binding: 3, resource: { buffer: this.getGpuWeight(`${prefix}.bias`) } },
          { binding: 4, resource: { buffer: residual ?? dummy } },
          { binding: 5, resource: { buffer: out } },
        ],
      })
      return makeStep({
        pipeline: pipelines.conv2d,
        bindGroup: bg,
        x: ceilDiv(outW, 8),
        y: ceilDiv(outH, 8),
        z: meta.outC,
      })
    }

    const encodeSe = (
      prefix: string,
      inp: GpuBuffer,
      out: GpuBuffer,
      ch: number,
      h: number,
      w: number,
      seAct: ActivationName = 'relu6',
    ): WebGpuStep => {
      const fc1Meta = extractConvMeta(bundle, `${prefix}.se.fc1`)
      const uBuf = this.makeUniformBuffer(
        device,
        new Uint32Array([ch, fc1Meta.outC, h, w, getActivationCode(seAct), 0, 0, 0]),
        uniformBuffers,
      )
      const bg = device.createBindGroup({
        layout: pipelines.seGate.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: inp } },
          { binding: 2, resource: { buffer: this.getGpuWeight(`${prefix}.se.fc1.weight`) } },
          { binding: 3, resource: { buffer: this.getGpuWeight(`${prefix}.se.fc1.bias`) } },
          { binding: 4, resource: { buffer: this.getGpuWeight(`${prefix}.se.fc2.weight`) } },
          { binding: 5, resource: { buffer: this.getGpuWeight(`${prefix}.se.fc2.bias`) } },
          { binding: 6, resource: { buffer: out } },
        ],
      })
      return makeStep({ pipeline: pipelines.seGate, bindGroup: bg, x: 1, y: 1, z: 1 })
    }

    const encodeMul = (a: GpuBuffer, b: GpuBuffer, out: GpuBuffer, count: number): WebGpuStep => {
      const uBuf = this.makeUniformBuffer(device, new Uint32Array([count, 0, 0, 0]), uniformBuffers)
      const bg = device.createBindGroup({
        layout: pipelines.starMul.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: a } },
          { binding: 2, resource: { buffer: b } },
          { binding: 3, resource: { buffer: out } },
        ],
      })
      return makeStep({ pipeline: pipelines.starMul, bindGroup: bg, x: ceilDiv(count, 64), y: 1, z: 1 })
    }

    const encodeUpsampleConcat = (
      low: GpuBuffer,
      lowC: number,
      lowH: number,
      lowW: number,
      skip: GpuBuffer,
      skipC: number,
      extra: GpuBuffer | null,
      extraC: number,
      out: GpuBuffer,
      outH: number,
      outW: number,
    ): WebGpuStep => {
      const uBuf = this.makeUniformBuffer(
        device,
        new Uint32Array([lowC, lowH, lowW, skipC, extraC, outH, outW, 0]),
        uniformBuffers,
      )
      const bg = device.createBindGroup({
        layout: pipelines.upsampleConcat.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: low } },
          { binding: 2, resource: { buffer: skip } },
          { binding: 3, resource: { buffer: extra ?? dummy } },
          { binding: 4, resource: { buffer: out } },
        ],
      })
      return makeStep({
        pipeline: pipelines.upsampleConcat,
        bindGroup: bg,
        x: ceilDiv(outW, 8),
        y: ceilDiv(outH, 8),
        z: lowC + skipC + extraC,
      })
    }

    const encodeGru = (
      prefix: string,
      inp: GpuBuffer,
      inC: number,
      hiddenC: number,
      h: number,
      w: number,
      hPrev: GpuBuffer,
      hNext: GpuBuffer,
      out: GpuBuffer,
      catBuf: GpuBuffer,
      dwBuf: GpuBuffer,
      gatesBuf: GpuBuffer,
      candBuf: GpuBuffer,
    ): WebGpuStep[] => {
      const hiddenLen = hiddenC * h * w
      const totalLen = inC * h * w
      const catC = hiddenC * 2

      const prep0NormalU = this.makeUniformBuffer(
        device,
        new Uint32Array([hiddenC, h, w, 0, 0, 0, 0, 0]),
        uniformBuffers,
      )
      const prep0ResetU = this.makeUniformBuffer(
        device,
        new Uint32Array([hiddenC, h, w, 0, 1, 0, 0, 0]),
        uniformBuffers,
      )
      const prep1NormalU = this.makeUniformBuffer(
        device,
        new Uint32Array([hiddenC, h, w, 1, 0, 0, 0, 0]),
        uniformBuffers,
      )
      const prep1ResetU = this.makeUniformBuffer(
        device,
        new Uint32Array([hiddenC, h, w, 1, 1, 0, 0, 0]),
        uniformBuffers,
      )
      const combineNormalU = this.makeUniformBuffer(
        device,
        new Uint32Array([inC, hiddenC, h, w, 0, 0, 0, 0]),
        uniformBuffers,
      )
      const combineResetU = this.makeUniformBuffer(
        device,
        new Uint32Array([inC, hiddenC, h, w, 1, 0, 0, 0]),
        uniformBuffers,
      )

      const makePrepBg = (uBuf: GpuBuffer, gBuf: GpuBuffer): GpuBindGroup =>
        device.createBindGroup({
          layout: pipelines.gruPrep.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: { buffer: inp } },
            { binding: 2, resource: { buffer: hPrev } },
            { binding: 3, resource: { buffer: gBuf } },
            { binding: 4, resource: { buffer: catBuf } },
          ],
        })

      const makeCombineBg = (uBuf: GpuBuffer): GpuBindGroup =>
        device.createBindGroup({
          layout: pipelines.gruCombine.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: { buffer: inp } },
            { binding: 2, resource: { buffer: hPrev } },
            { binding: 3, resource: { buffer: gatesBuf } },
            { binding: 4, resource: { buffer: candBuf } },
            { binding: 5, resource: { buffer: hNext } },
            { binding: 6, resource: { buffer: out } },
          ],
        })

      return [
        makeStep(
          { pipeline: pipelines.gruPrep, bindGroup: makePrepBg(prep0NormalU, dummy), x: ceilDiv(hiddenLen, 64), y: 1, z: 1 },
          { pipeline: pipelines.gruPrep, bindGroup: makePrepBg(prep0ResetU, dummy), x: ceilDiv(hiddenLen, 64), y: 1, z: 1 },
        ),
        encodeConv(`${prefix}.gates_dw.conv`, catBuf, dwBuf, catC, h, w, 1, 'none'),
        encodeConv(`${prefix}.gates_pw`, dwBuf, gatesBuf, catC, h, w, 1, 'none'),
        makeStep(
          { pipeline: pipelines.gruPrep, bindGroup: makePrepBg(prep1NormalU, gatesBuf), x: ceilDiv(hiddenLen, 64), y: 1, z: 1 },
          { pipeline: pipelines.gruPrep, bindGroup: makePrepBg(prep1ResetU, gatesBuf), x: ceilDiv(hiddenLen, 64), y: 1, z: 1 },
        ),
        encodeConv(`${prefix}.cand_dw.conv`, catBuf, dwBuf, catC, h, w, 1, 'none'),
        encodeConv(`${prefix}.cand_pw`, dwBuf, candBuf, catC, h, w, 1, 'none'),
        makeStep(
          { pipeline: pipelines.gruCombine, bindGroup: makeCombineBg(combineNormalU), x: ceilDiv(totalLen, 64), y: 1, z: 1 },
          { pipeline: pipelines.gruCombine, bindGroup: makeCombineBg(combineResetU), x: ceilDiv(totalLen, 64), y: 1, z: 1 },
        ),
      ]
    }

    const encodeMbv3Ir = (
      prefix: string,
      inp: GpuBuffer,
      out: GpuBuffer,
      inC: number,
      inH: number,
      inW: number,
      stride: number,
      hasExpand: boolean,
      hasSe: boolean,
      act: ActivationName,
      dilation?: number,
    ): WebGpuStep[] => {
      const steps: WebGpuStep[] = []
      const dwMeta = extractConvMeta(bundle, `${prefix}.dw.conv`)
      const d = dilation ?? getConvDilation(bundle, `${prefix}.dw.conv`)
      const dwPad = Math.floor(dwMeta.kSize / 2) * d
      const projMeta = extractConvMeta(bundle, `${prefix}.proj.conv`)
      const dwOutH = Math.floor((inH + 2 * dwPad - (dwMeta.kSize - 1) * d - 1) / stride) + 1
      const dwOutW = Math.floor((inW + 2 * dwPad - (dwMeta.kSize - 1) * d - 1) / stride) + 1
      let cur = tmpA
      let other = tmpB
      if (hasExpand) {
        steps.push(encodeConv(`${prefix}.expand.conv`, inp, cur, inC, inH, inW, 1, act))
        steps.push(encodeConv(`${prefix}.dw.conv`, cur, other, dwMeta.outC, inH, inW, stride, act, undefined, d))
        cur = tmpB
        other = tmpA
      } else {
        steps.push(encodeConv(`${prefix}.dw.conv`, inp, cur, dwMeta.outC, inH, inW, stride, act, undefined, d))
      }
      if (hasSe) {
        steps.push(encodeSe(prefix, cur, other, dwMeta.outC, dwOutH, dwOutW, 'relu'))
        const swap = cur
        cur = other
        other = swap
      }
      const useRes = stride === 1 && inC === projMeta.outC
      steps.push(
        encodeConv(
          `${prefix}.proj.conv`,
          cur,
          out,
          dwMeta.outC,
          dwOutH,
          dwOutW,
          1,
          'none',
          useRes ? inp : undefined,
        ),
      )
      return steps
    }

    const ingestU = this.makeUniformBuffer(
      device,
      new Uint32Array([width, height, w2, h2, isV2 ? 1 : 0, 0, 0, 0]),
      uniformBuffers,
    )
    const ingestBg = device.createBindGroup({
      layout: pipelines.ingest.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: ingestU } },
        { binding: 1, resource: inputTexture.createView() },
        { binding: 2, resource: { buffer: rgbFull } },
        { binding: 3, resource: { buffer: rgbHalf } },
        { binding: 4, resource: { buffer: rgbNorm ?? dummy } },
      ],
    })

    const lrasppU = this.makeUniformBuffer(
      device,
      new Uint32Array([dims.c3, dims.d0, h16, w16]),
      uniformBuffers,
    )
    const lrasppBg = device.createBindGroup({
      layout: pipelines.lrasppGate.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: lrasppU } },
        { binding: 1, resource: { buffer: enc3 } },
        { binding: 2, resource: { buffer: hasLrasppContext ? tmpC : tmpA } },
        { binding: 3, resource: { buffer: this.getGpuWeight('lraspp.global_conv.weight') } },
        { binding: 4, resource: { buffer: this.getGpuWeight('lraspp.global_conv.bias') } },
        { binding: 5, resource: { buffer: tmpB } },
      ],
    })

    const headU = this.makeUniformBuffer(device, new Uint32Array([outW, outH, 0, 0]), uniformBuffers)
    const headBg = device.createBindGroup({
      layout: pipelines.headOut.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: headU } },
        { binding: 1, resource: { buffer: headBuf } },
        { binding: 2, resource: alphaTexture.createView() },
        { binding: 3, resource: deltaFgTexture.createView() },
      ],
    })

    const buildForParity = (parity: 0 | 1): WebGpuStep[] => {
      const steps: WebGpuStep[] = []
      steps.push(makeStep({ pipeline: pipelines.ingest, bindGroup: ingestBg, x: ceilDiv(width, 8), y: ceilDiv(height, 8), z: 1 }))

      if (isV3) {
        steps.push(encodeConv('enc0.0.conv', rgbNorm!, tmpC, 3, height, width, 2, 'hardswish'))
        steps.push(...encodeMbv3Ir('enc0.1', tmpC, stem, 16, h2, w2, 1, false, false, 'relu'))
        steps.push(...encodeMbv3Ir('enc1.0', stem, tmpC, 16, h2, w2, 2, true, false, 'relu'))
        steps.push(...encodeMbv3Ir('enc1.1', tmpC, enc1, 24, h4, w4, 1, true, false, 'relu'))
        steps.push(...encodeMbv3Ir('enc2.0', enc1, tmpC, 24, h4, w4, 2, true, true, 'relu'))
        steps.push(...encodeMbv3Ir('enc2.1', tmpC, tmpD, 40, h8, w8, 1, true, true, 'relu'))
        steps.push(...encodeMbv3Ir('enc2.2', tmpD, enc2, 40, h8, w8, 1, true, true, 'relu'))
        steps.push(...encodeMbv3Ir('enc3.0', enc2, tmpC, 40, h8, w8, 2, true, false, 'hardswish'))
        steps.push(...encodeMbv3Ir('enc3.1', tmpC, tmpD, 80, h16, w16, 1, true, false, 'hardswish'))
        steps.push(...encodeMbv3Ir('enc3.2', tmpD, tmpC, 80, h16, w16, 1, true, false, 'hardswish'))
        steps.push(...encodeMbv3Ir('enc3.3', tmpC, tmpD, 80, h16, w16, 1, true, false, 'hardswish'))
        steps.push(...encodeMbv3Ir('enc3.4', tmpD, tmpC, 80, h16, w16, 1, true, true, 'hardswish'))
        steps.push(...encodeMbv3Ir('enc3.5', tmpC, tmpD, 112, h16, w16, 1, true, true, 'hardswish'))
        steps.push(...encodeMbv3Ir('enc3.6', tmpD, enc3, 112, h16, w16, 1, true, true, 'hardswish', 2))
      } else if (isV2) {
        steps.push(encodeConv('enc0.conv', rgbNorm!, stem, 3, height, width, 2, 'hardswish'))
        steps.push(...encodeMbv3Ir('enc1.0', stem, enc1, dims.c0, h2, w2, 2, false, true, 'relu'))
        steps.push(...encodeMbv3Ir('enc2.0', enc1, tmpC, dims.c1, h4, w4, 2, true, false, 'relu'))
        steps.push(...encodeMbv3Ir('enc2.1', tmpC, enc2, dims.c2, h8, w8, 1, true, false, 'relu'))
        steps.push(...encodeMbv3Ir('enc3.0', enc2, tmpC, dims.c2, h8, w8, 2, true, true, 'hardswish'))
        steps.push(...encodeMbv3Ir('enc3.1', tmpC, tmpD, 40, h16, w16, 1, true, true, 'hardswish'))
        steps.push(...encodeMbv3Ir('enc3.2', tmpD, tmpC, 40, h16, w16, 1, true, true, 'hardswish'))
        steps.push(...encodeMbv3Ir('enc3.3', tmpC, tmpD, 40, h16, w16, 1, true, true, 'hardswish'))
        if (isV25) {
          steps.push(...encodeMbv3Ir('enc3.4', tmpD, tmpC, 48, h16, w16, 1, true, true, 'hardswish'))
          steps.push(...encodeMbv3Ir('enc3.5', tmpC, enc3, 48, h16, w16, 1, true, true, 'hardswish', 2))
        } else {
          steps.push(...encodeMbv3Ir('enc3.4', tmpD, enc3, dims.c3, h16, w16, 1, true, true, 'hardswish'))
        }
      } else {
        const mid10 = extractConvMeta(bundle, 'enc1.0.expand.conv').outC
        const mid11 = extractConvMeta(bundle, 'enc1.1.expand.conv').outC
        const mid20 = extractConvMeta(bundle, 'enc2.0.expand.conv').outC
        const mid21 = extractConvMeta(bundle, 'enc2.1.expand.conv').outC
        const mid22 = extractConvMeta(bundle, 'enc2.2.f1.conv').outC
        const mid30 = extractConvMeta(bundle, 'enc3.0.expand.conv').outC
        const mid31 = extractConvMeta(bundle, 'enc3.1.f1.conv').outC
        const mid32 = extractConvMeta(bundle, 'enc3.2.f1.conv').outC

        steps.push(encodeConv('stem.fused_conv', rgbFull, stem, 3, height, width, 2, 'hardswish'))

        steps.push(encodeConv('enc1.0.expand.conv', stem, tmpA, dims.c0, h2, w2, 1, 'hardswish'))
        steps.push(encodeConv('enc1.0.dw.conv', tmpA, tmpB, mid10, h2, w2, 2, 'hardswish'))
        steps.push(encodeConv('enc1.0.proj.conv', tmpB, tmpC, mid10, h4, w4, 1, 'none'))
        steps.push(encodeConv('enc1.1.dw1.conv', tmpC, tmpA, dims.c1, h4, w4, 1, 'hardswish'))
        steps.push(encodeConv('enc1.1.expand.conv', tmpA, tmpB, dims.c1, h4, w4, 1, 'hardswish'))
        steps.push(encodeConv('enc1.1.dw2.conv', tmpB, tmpA, mid11, h4, w4, 1, 'hardswish'))
        steps.push(encodeSe('enc1.1', tmpA, tmpB, mid11, h4, w4))
        steps.push(encodeConv('enc1.1.proj.conv', tmpB, enc1, mid11, h4, w4, 1, 'none', tmpC))

        steps.push(encodeConv('enc2.0.expand.conv', enc1, tmpA, dims.c1, h4, w4, 1, 'hardswish'))
        steps.push(encodeConv('enc2.0.dw.conv', tmpA, tmpB, mid20, h4, w4, 2, 'hardswish'))
        steps.push(encodeConv('enc2.0.proj.conv', tmpB, tmpC, mid20, h8, w8, 1, 'none'))
        steps.push(encodeConv('enc2.1.dw1.conv', tmpC, tmpA, dims.c2, h8, w8, 1, 'hardswish'))
        steps.push(encodeConv('enc2.1.expand.conv', tmpA, tmpB, dims.c2, h8, w8, 1, 'hardswish'))
        steps.push(encodeConv('enc2.1.dw2.conv', tmpB, tmpA, mid21, h8, w8, 1, 'hardswish'))
        steps.push(encodeSe('enc2.1', tmpA, tmpB, mid21, h8, w8))
        steps.push(encodeConv('enc2.1.proj.conv', tmpB, tmpD, mid21, h8, w8, 1, 'none', tmpC))
        steps.push(encodeConv('enc2.2.f1.conv', tmpD, tmpA, dims.c2, h8, w8, 1, 'relu6'))
        steps.push(encodeConv('enc2.2.f2.conv', tmpD, tmpB, dims.c2, h8, w8, 1, 'none'))
        steps.push(encodeMul(tmpA, tmpB, tmpC, mid22 * h8 * w8))
        steps.push(encodeConv('enc2.2.dw.conv', tmpC, tmpA, mid22, h8, w8, 1, 'relu6'))
        steps.push(encodeConv('enc2.2.proj.conv', tmpA, enc2, mid22, h8, w8, 1, 'none', tmpD))

        steps.push(encodeConv('enc3.0.expand.conv', enc2, tmpA, dims.c2, h8, w8, 1, 'hardswish'))
        steps.push(encodeConv('enc3.0.dw.conv', tmpA, tmpB, mid30, h8, w8, 2, 'hardswish'))
        steps.push(encodeConv('enc3.0.proj.conv', tmpB, tmpC, mid30, h16, w16, 1, 'none'))
        steps.push(encodeConv('enc3.1.f1.conv', tmpC, tmpA, dims.c3, h16, w16, 1, 'relu6'))
        steps.push(encodeConv('enc3.1.f2.conv', tmpC, tmpB, dims.c3, h16, w16, 1, 'none'))
        steps.push(encodeMul(tmpA, tmpB, tmpD, mid31 * h16 * w16))
        steps.push(encodeConv('enc3.1.dw.conv', tmpD, tmpA, mid31, h16, w16, 1, 'relu6'))
        steps.push(encodeSe('enc3.1', tmpA, tmpB, mid31, h16, w16))
        steps.push(encodeConv('enc3.1.proj.conv', tmpB, tmpD, mid31, h16, w16, 1, 'none', tmpC))
        steps.push(encodeConv('enc3.2.f1.conv', tmpD, tmpA, dims.c3, h16, w16, 1, 'relu6'))
        steps.push(encodeConv('enc3.2.f2.conv', tmpD, tmpB, dims.c3, h16, w16, 1, 'none'))
        steps.push(encodeMul(tmpA, tmpB, tmpC, mid32 * h16 * w16))
        steps.push(encodeConv('enc3.2.dw.conv', tmpC, tmpA, mid32, h16, w16, 1, 'relu6'))
        steps.push(encodeConv('enc3.2.proj.conv', tmpA, enc3, mid32, h16, w16, 1, 'none', tmpD))
      }

      if (hasLrasppContext) {
        steps.push(encodeConv('lraspp.local_pw.conv', enc3, tmpA, dims.c3, h16, w16, 1, 'relu6'))
        steps.push(encodeConv('lraspp.ctx_dw.conv', enc3, tmpB, dims.c3, h16, w16, 1, 'relu6', undefined, 2))
        steps.push(encodeConv('lraspp.ctx_pw.conv', tmpB, tmpC, dims.c3, h16, w16, 1, 'relu6', tmpA))
      } else {
        steps.push(encodeConv('lraspp.local_branch.conv', enc3, tmpA, dims.c3, h16, w16, 1, 'relu6'))
      }
      steps.push(makeStep({ pipeline: pipelines.lrasppGate, bindGroup: lrasppBg, x: 1, y: 1, z: 1 }))
      steps.push(
        ...encodeGru(
          'gru1',
          tmpB,
          dims.d0,
          dims.r1,
          h16,
          w16,
          stateR1[parity],
          stateR1[1 - parity],
          tmpA,
          tmpC,
          tmpD,
          tmpE,
          tmpC,
        ),
      )

      steps.push(encodeUpsampleConcat(tmpA, dims.d0, h16, w16, enc2, dims.c2, null, 0, tmpB, h8, w8))
      steps.push(encodeConv('dec1.fuse_pw.conv', tmpB, tmpC, dims.d0 + dims.c2, h8, w8, 1, 'relu6'))
      steps.push(encodeConv('dec1.refine.fused_conv', tmpC, tmpA, dims.d1, h8, w8, 1, 'relu6'))
      steps.push(
        ...encodeGru(
          'gru2',
          tmpA,
          dims.d1,
          dims.r2,
          h8,
          w8,
          stateR2[parity],
          stateR2[1 - parity],
          tmpE,
          tmpB,
          tmpC,
          tmpD,
          tmpB,
        ),
      )

      steps.push(encodeUpsampleConcat(tmpE, dims.d1, h8, w8, enc1, dims.c1, null, 0, tmpB, h4, w4))
      steps.push(encodeConv('dec2.fuse_pw.conv', tmpB, tmpC, dims.d1 + dims.c1, h4, w4, 1, 'relu6'))
      steps.push(encodeConv('dec2.refine_dw.conv', tmpC, tmpB, dims.d2, h4, w4, 1, 'relu6'))
      steps.push(encodeConv('dec2.refine_pw.conv', tmpB, tmpA, dims.d2, h4, w4, 1, 'relu6'))

      steps.push(encodeUpsampleConcat(tmpA, dims.d2, h4, w4, stem, dims.c0, rgbHalf, 3, tmpB, h2, w2))
      steps.push(encodeConv('dec3.fuse_pw.conv', tmpB, tmpC, dims.d2 + dims.c0 + 3, h2, w2, 1, 'relu6'))
      steps.push(encodeConv('dec3.refine_dw.conv', tmpC, tmpB, dims.dec3Out, h2, w2, 1, 'relu6'))
      steps.push(encodeConv('dec3.refine_pw.conv', tmpB, tmpA, dims.dec3Out, h2, w2, 1, 'relu6'))

      if (isV2) {
        steps.push(encodeUpsampleConcat(tmpA, dims.dec3Out, h2, w2, rgbFull, 3, null, 0, tmpB, height, width))
        steps.push(encodeConv('dec4.fuse_pw.conv', tmpB, tmpC, dims.dec3Out + 3, height, width, 1, 'relu6'))
        steps.push(encodeConv('dec4.refine_dw.conv', tmpC, tmpB, dims.dec4Out, height, width, 1, 'relu6'))
        steps.push(encodeConv('dec4.refine_pw.conv', tmpB, tmpA, dims.dec4Out, height, width, 1, 'relu6'))
        steps.push(encodeConv('head.proj', tmpA, headBuf, dims.dec4Out, height, width, 1, 'none'))
      } else {
        steps.push(encodeConv('head.proj', tmpA, headBuf, dims.dec3Out, h2, w2, 1, 'none'))
      }
      steps.push(makeStep({ pipeline: pipelines.headOut, bindGroup: headBg, x: ceilDiv(outW, 8), y: ceilDiv(outH, 8), z: 1 }))
      return steps
    }

    this.gpuGraph = {
      width,
      height,
      outW,
      outH,
      alphaTexture,
      deltaFgTexture,
      scratchBuffers,
      uniformBuffers,
      stateR1,
      stateR2,
      stepsByParity: [buildForParity(0), buildForParity(1)],
    }
    this.lastInputTexture = inputTexture
    this.pendingReset = true
    this.stateParity = 0
    return this.gpuGraph
  }

  inferWebGPU(
    encoder: GpuCommandEncoder,
    inputTexture: GpuTexture,
    resetState: boolean,
  ): MatteOutputWebGPU | null {
    if (!this.gpuDevice || !this.gpuPipelines || !this.bundle) return null
    if (
      !this.gpuGraph ||
      this.gpuGraph.width !== inputTexture.width ||
      this.gpuGraph.height !== inputTexture.height ||
      this.lastInputTexture !== inputTexture
    ) {
      this.buildWebGpuGraph(inputTexture)
    }
    const graph = this.gpuGraph!
    const shouldReset = resetState || this.pendingReset
    this.pendingReset = false

    const steps = graph.stepsByParity[this.stateParity]
    const pass = encoder.beginComputePass()
    for (let i = 0; i < steps.length; i += 1) {
      const dispatch = shouldReset ? steps[i].reset : steps[i].normal
      pass.setPipeline(dispatch.pipeline)
      pass.setBindGroup(0, dispatch.bindGroup)
      pass.dispatchWorkgroups(dispatch.x, dispatch.y, dispatch.z)
    }
    pass.end()

    this.stateParity = this.stateParity === 0 ? 1 : 0
    return {
      alphaTexture: graph.alphaTexture,
      deltaFgTexture: graph.deltaFgTexture,
      width: graph.outW,
      height: graph.outH,
    }
  }

  private compileGlShader(gl: WebGL2RenderingContext, kind: number, source: string): WebGLShader {
    const shader = gl.createShader(kind)
    if (!shader) throw new Error('Failed to create WebGL2 shader')
    gl.shaderSource(shader, source)
    gl.compileShader(shader)
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(shader) ?? 'unknown'
      gl.deleteShader(shader)
      throw new Error(`MicroMatte GLSL compile error: ${log}`)
    }
    return shader
  }

  private linkGlProgram(
    gl: WebGL2RenderingContext,
    vert: WebGLShader,
    fragSource: string,
    uniformNames: readonly string[],
  ): GlProgramBundle {
    const frag = this.compileGlShader(gl, gl.FRAGMENT_SHADER, fragSource)
    const program = gl.createProgram()
    if (!program) {
      gl.deleteShader(frag)
      throw new Error('Failed to create WebGL2 program')
    }
    gl.attachShader(program, vert)
    gl.attachShader(program, frag)
    gl.linkProgram(program)
    gl.deleteShader(frag)
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(program) ?? 'unknown'
      gl.deleteProgram(program)
      throw new Error(`MicroMatte GLSL link error: ${log}`)
    }
    const uniforms = new Map<string, WebGLUniformLocation | null>()
    for (const name of uniformNames) {
      uniforms.set(name, gl.getUniformLocation(program, name))
    }
    return { program, uniforms }
  }

  private initWebGL2(gl: WebGL2RenderingContext, bundle: LoadedModelBundle): void {
    gl.getExtension('EXT_color_buffer_float')
    gl.getExtension('EXT_color_buffer_half_float')

    const vert = this.compileGlShader(gl, gl.VERTEX_SHADER, INFER_FULLSCREEN_VERT_GLSL)
    try {
      this.glPrograms = {
        ingest: this.linkGlProgram(gl, vert, INFER_INGEST_RGB_GLSL, ['uInputTex', 'uOutSize', 'uNormalize']),
        conv2d: this.linkGlProgram(gl, vert, INFER_CONV2D_GLSL, [
          'uInputTex',
          'uWeightTex',
          'uBiasTex',
          'uResidualTex',
          'uWeightTexWidth',
          'uBiasTexWidth',
          'uInC',
          'uInH',
          'uInW',
          'uOutC',
          'uOutH',
          'uOutW',
          'uKernelSize',
          'uStride',
          'uPadding',
          'uDilation',
          'uGroups',
          'uActivation',
          'uAddResidual',
        ]),
        gap: this.linkGlProgram(gl, vert, INFER_GAP_GLSL, ['uInputTex', 'uInC', 'uInH', 'uInW']),
        channelGate: this.linkGlProgram(gl, vert, INFER_CHANNEL_GATE_GLSL, [
          'uFeatureTex',
          'uGateTex',
          'uOutC',
          'uH',
          'uW',
          'uHardSigmoid',
        ]),
        mul: this.linkGlProgram(gl, vert, INFER_MUL_GLSL, ['uTexA', 'uTexB']),
        gruPrep: this.linkGlProgram(gl, vert, INFER_GRU_PREP_GLSL, [
          'uInputTex',
          'uHPrevTex',
          'uGatesTex',
          'uHiddenC',
          'uH',
          'uW',
          'uMode',
          'uResetState',
        ]),
        gruCombine: this.linkGlProgram(gl, vert, INFER_GRU_COMBINE_GLSL, [
          'uInputTex',
          'uHPrevTex',
          'uGatesTex',
          'uCandTex',
          'uInC',
          'uHiddenC',
          'uH',
          'uW',
          'uWriteStateOnly',
          'uResetState',
        ]),
        upsampleConcat: this.linkGlProgram(gl, vert, INFER_UPSAMPLE_CONCAT_GLSL, [
          'uLowTex',
          'uSkipTex',
          'uExtraTex',
          'uLowC',
          'uLowH',
          'uLowW',
          'uSkipC',
          'uExtraC',
          'uOutH',
          'uOutW',
        ]),
        headOut: this.linkGlProgram(gl, vert, INFER_HEAD_OUT_GLSL, ['uHeadTex', 'uMode']),
      }
    } finally {
      gl.deleteShader(vert)
    }

    const dummy = gl.createTexture()
    if (!dummy) throw new Error('Failed to create WebGL2 dummy texture')
    gl.bindTexture(gl.TEXTURE_2D, dummy)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, 1, 1, 0, gl.RGBA, gl.HALF_FLOAT, null)
    this.glDummyTex = dummy

    for (const spec of bundle.manifest.tensors) {
      const f32 = extractTensorFloat32(bundle, spec.name)
      const texW = Math.min(256, Math.max(1, f32.length))
      const texH = Math.ceil(f32.length / texW)
      const padded = new Float32Array(texW * texH)
      padded.set(f32)
      const tex = gl.createTexture()
      if (!tex) throw new Error(`Failed to allocate WebGL2 weight texture for "${spec.name}"`)
      gl.bindTexture(gl.TEXTURE_2D, tex)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4)
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, texW, texH, 0, gl.RED, gl.FLOAT, padded)
      this.glWeights.set(spec.name, { texture: tex, width: texW, height: texH })
    }

    this.glVao = gl.createVertexArray()
    this.gl = gl
  }

  private createGlTargetWithHeight(
    gl: WebGL2RenderingContext,
    channels: number,
    spatialH: number,
    spatialW: number,
    texH: number,
    allTargets: GlTarget[],
    linearFilter = false,
  ): GlTarget {
    const texture = gl.createTexture()
    if (!texture) throw new Error('Failed to create WebGL2 feature texture')
    gl.bindTexture(gl.TEXTURE_2D, texture)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
    const filter = linearFilter ? gl.LINEAR : gl.NEAREST
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, spatialW, texH, 0, gl.RGBA, gl.HALF_FLOAT, null)

    const fbo = gl.createFramebuffer()
    if (!fbo) {
      gl.deleteTexture(texture)
      throw new Error('Failed to create WebGL2 feature FBO')
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0)
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)

    const target: GlTarget = { texture, fbo, width: spatialW, height: texH, channels, spatialH, spatialW }
    allTargets.push(target)
    return target
  }

  private createGlTarget(
    gl: WebGL2RenderingContext,
    channels: number,
    spatialH: number,
    spatialW: number,
    allTargets: GlTarget[],
    linearFilter = false,
  ): GlTarget {
    const texH = channelGroups(channels) * spatialH
    return this.createGlTargetWithHeight(gl, channels, spatialH, spatialW, texH, allTargets, linearFilter)
  }

  private ensureGlScratch(width: number, height: number): GlScratchSet {
    if (this.glScratch && this.glScratch.width === width && this.glScratch.height === height) {
      return this.glScratch
    }
    this.destroyGlScratch()
    const gl = this.gl!
    const bundle = this.bundle!
    const isV3 = bundle.manifest.variant === 'v3'
    const isV2 =
      bundle.manifest.variant === 'v2' ||
      bundle.manifest.variant === 'v25' ||
      isV3
    const dims = readArchDims(bundle)
    const w2 = width / 2
    const h2 = height / 2
    const w4 = width / 4
    const h4 = height / 4
    const w8 = width / 8
    const h8 = height / 8
    const w16 = width / 16
    const h16 = height / 16
    const outW = isV2 ? width : w2
    const outH = isV2 ? height : h2

    const allTargets: GlTarget[] = []
    const scratchMaxC = Math.max(dims.c3 * 2, dims.d2 + dims.c0 + 3, dims.d1 + dims.c1, dims.d0 + dims.c2)
    const tmpTexH = Math.max(
      channelGroups(Math.max(dims.c0 * 4, dims.d2 + dims.c0 + 3, isV3 ? 64 : 0)) * h2,
      channelGroups(Math.max(dims.c1 * 4, dims.d1 + dims.c1, isV2 ? 72 : 0)) * h4,
      channelGroups(Math.max(dims.c2 * 6, dims.d0 + dims.c2, isV3 ? 240 : isV2 ? 96 : 0)) * h8,
      channelGroups(dims.c3 * 2) * h16,
    )
    let gapMaxC = dims.c3 * 2
    for (const spec of bundle.manifest.tensors) {
      if (spec.name.endsWith('.se.fc1.weight') && spec.shape.length === 4) {
        if (spec.shape[1] > gapMaxC) gapMaxC = spec.shape[1]
      }
    }

    this.glScratch = {
      width,
      height,
      halfW: w2,
      halfH: h2,
      outW,
      outH,
      rgbFull: this.createGlTarget(gl, 3, height, width, allTargets),
      rgbHalf: this.createGlTarget(gl, 3, h2, w2, allTargets),
      rgbNorm: isV2 ? this.createGlTarget(gl, 3, height, width, allTargets) : null,
      stem: this.createGlTarget(gl, dims.c0, h2, w2, allTargets),
      enc1: this.createGlTarget(gl, dims.c1, h4, w4, allTargets),
      enc2: this.createGlTarget(gl, dims.c2, h8, w8, allTargets),
      enc3: this.createGlTarget(gl, dims.c3, h16, w16, allTargets),
      tmpA: this.createGlTargetWithHeight(gl, scratchMaxC, h2, w2, tmpTexH, allTargets),
      tmpB: this.createGlTargetWithHeight(gl, scratchMaxC, h2, w2, tmpTexH, allTargets),
      tmpC: this.createGlTargetWithHeight(gl, scratchMaxC, h2, w2, tmpTexH, allTargets),
      tmpD: this.createGlTargetWithHeight(gl, scratchMaxC, h2, w2, tmpTexH, allTargets),
      tmpE: this.createGlTargetWithHeight(gl, scratchMaxC, h2, w2, tmpTexH, allTargets),
      enc16A: isV2 ? this.createGlTarget(gl, Math.max(dims.c3 * 2, gapMaxC), h16, w16, allTargets) : null,
      enc16B: isV2 ? this.createGlTarget(gl, Math.max(dims.c3 * 2, gapMaxC), h16, w16, allTargets) : null,
      dec4Cat: isV2 ? this.createGlTarget(gl, dims.dec3Out + 3, height, width, allTargets) : null,
      dec4A: isV2 ? this.createGlTarget(gl, dims.dec4Out, height, width, allTargets) : null,
      dec4B: isV2 ? this.createGlTarget(gl, dims.dec4Out, height, width, allTargets) : null,
      gapTex: this.createGlTarget(gl, gapMaxC, 1, 1, allTargets),
      gateTex: this.createGlTarget(gl, gapMaxC, 1, 1, allTargets),
      headTex: this.createGlTarget(gl, 4, outH, outW, allTargets),
      alphaOut: this.createGlTarget(gl, 4, outH, outW, allTargets, true),
      deltaFgOut: this.createGlTarget(gl, 4, outH, outW, allTargets, true),
      stateR1: [
        this.createGlTarget(gl, dims.r1, h16, w16, allTargets),
        this.createGlTarget(gl, dims.r1, h16, w16, allTargets),
      ],
      stateR2: [
        this.createGlTarget(gl, dims.r2, h8, w8, allTargets),
        this.createGlTarget(gl, dims.r2, h8, w8, allTargets),
      ],
      allTargets,
    }
    this.pendingReset = true
    this.stateParity = 0
    return this.glScratch
  }

  private bindTex(gl: WebGL2RenderingContext, unit: number, tex: WebGLTexture): void {
    gl.activeTexture(gl.TEXTURE0 + unit)
    gl.bindTexture(gl.TEXTURE_2D, tex)
  }

  private drawGlTarget(gl: WebGL2RenderingContext, target: GlTarget, vpW: number, vpH: number): void {
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo)
    gl.viewport(0, 0, vpW, vpH)
    gl.drawArrays(gl.TRIANGLES, 0, 3)
  }

  inferWebGL2(
    gl: WebGL2RenderingContext,
    inputTexture: WebGLTexture,
    resetState: boolean,
    targetWidth?: number,
    targetHeight?: number,
  ): MatteOutputWebGL2 | null {
    if (!this.gl || !this.glPrograms || !this.glDummyTex || !this.bundle) return null
    const bundle = this.bundle
    const arch = bundle.manifest.architecture
    const width =
      typeof targetWidth === 'number' && targetWidth > 0 && targetWidth % 16 === 0
        ? targetWidth
        : arch.input_width
    const height =
      typeof targetHeight === 'number' && targetHeight > 0 && targetHeight % 16 === 0
        ? targetHeight
        : arch.input_height
    const s = this.ensureGlScratch(width, height)
    const p = this.glPrograms
    const dims = readArchDims(bundle)
    const shouldReset = resetState || this.pendingReset
    this.pendingReset = false

    const w2 = s.halfW
    const h2 = s.halfH
    const w4 = width / 4
    const h4 = height / 4
    const w8 = width / 8
    const h8 = height / 8
    const w16 = width / 16
    const h16 = height / 16
    const parity = this.stateParity
    const nextParity: 0 | 1 = parity === 0 ? 1 : 0

    const variant = bundle.manifest.variant
    const isV3 = variant === 'v3'
    const isV25 = variant === 'v25'
    const hasLrasppContext = isV25 || isV3
    const isV2 = variant === 'v2' || hasLrasppContext
    const runConv = (
      prefix: string,
      inp: GlTarget,
      out: GlTarget,
      inC: number,
      inH: number,
      inW: number,
      stride: number,
      act: ActivationName,
      residual?: GlTarget,
      dilation?: number,
    ): void => {
      const meta = extractConvMeta(bundle, prefix)
      const d = dilation ?? getConvDilation(bundle, prefix)
      const wTex = this.glWeights.get(`${prefix}.weight`)!
      const bTex = this.glWeights.get(`${prefix}.bias`)!
      const pad = Math.floor(meta.kSize / 2) * d
      const outH = Math.floor((inH + 2 * pad - (meta.kSize - 1) * d - 1) / stride) + 1
      const outW = Math.floor((inW + 2 * pad - (meta.kSize - 1) * d - 1) / stride) + 1
      const actNum = getActivationCode(act)

      gl.useProgram(p.conv2d.program)
      this.bindTex(gl, 0, inp.texture)
      this.bindTex(gl, 1, wTex.texture)
      this.bindTex(gl, 2, bTex.texture)
      this.bindTex(gl, 3, residual ? residual.texture : this.glDummyTex!)
      gl.uniform1i(p.conv2d.uniforms.get('uInputTex') ?? null, 0)
      gl.uniform1i(p.conv2d.uniforms.get('uWeightTex') ?? null, 1)
      gl.uniform1i(p.conv2d.uniforms.get('uBiasTex') ?? null, 2)
      gl.uniform1i(p.conv2d.uniforms.get('uResidualTex') ?? null, 3)
      gl.uniform1i(p.conv2d.uniforms.get('uWeightTexWidth') ?? null, wTex.width)
      gl.uniform1i(p.conv2d.uniforms.get('uBiasTexWidth') ?? null, bTex.width)
      gl.uniform1i(p.conv2d.uniforms.get('uInC') ?? null, inC)
      gl.uniform1i(p.conv2d.uniforms.get('uInH') ?? null, inH)
      gl.uniform1i(p.conv2d.uniforms.get('uInW') ?? null, inW)
      gl.uniform1i(p.conv2d.uniforms.get('uOutC') ?? null, meta.outC)
      gl.uniform1i(p.conv2d.uniforms.get('uOutH') ?? null, outH)
      gl.uniform1i(p.conv2d.uniforms.get('uOutW') ?? null, outW)
      gl.uniform1i(p.conv2d.uniforms.get('uKernelSize') ?? null, meta.kSize)
      gl.uniform1i(p.conv2d.uniforms.get('uStride') ?? null, stride)
      gl.uniform1i(p.conv2d.uniforms.get('uPadding') ?? null, pad)
      gl.uniform1i(p.conv2d.uniforms.get('uDilation') ?? null, d)
      gl.uniform1i(p.conv2d.uniforms.get('uGroups') ?? null, meta.groups)
      gl.uniform1i(p.conv2d.uniforms.get('uActivation') ?? null, actNum)
      gl.uniform1i(p.conv2d.uniforms.get('uAddResidual') ?? null, residual ? 1 : 0)
      this.drawGlTarget(gl, out, outW, channelGroups(meta.outC) * outH)
    }

    const runGap = (inp: GlTarget, inC: number, h: number, w: number): void => {
      gl.useProgram(p.gap.program)
      this.bindTex(gl, 0, inp.texture)
      gl.uniform1i(p.gap.uniforms.get('uInputTex') ?? null, 0)
      gl.uniform1i(p.gap.uniforms.get('uInC') ?? null, inC)
      gl.uniform1i(p.gap.uniforms.get('uInH') ?? null, h)
      gl.uniform1i(p.gap.uniforms.get('uInW') ?? null, w)
      this.drawGlTarget(gl, s.gapTex, 1, channelGroups(inC))
    }

    const runGate = (feat: GlTarget, gate: GlTarget, out: GlTarget, c: number, h: number, w: number): void => {
      gl.useProgram(p.channelGate.program)
      this.bindTex(gl, 0, feat.texture)
      this.bindTex(gl, 1, gate.texture)
      gl.uniform1i(p.channelGate.uniforms.get('uFeatureTex') ?? null, 0)
      gl.uniform1i(p.channelGate.uniforms.get('uGateTex') ?? null, 1)
      gl.uniform1i(p.channelGate.uniforms.get('uOutC') ?? null, c)
      gl.uniform1i(p.channelGate.uniforms.get('uH') ?? null, h)
      gl.uniform1i(p.channelGate.uniforms.get('uW') ?? null, w)
      gl.uniform1i(p.channelGate.uniforms.get('uHardSigmoid') ?? null, 1)
      this.drawGlTarget(gl, out, w, channelGroups(c) * h)
    }

    const runSe = (
      prefix: string,
      inp: GlTarget,
      out: GlTarget,
      c: number,
      h: number,
      w: number,
      seAct: ActivationName = 'relu6',
    ): void => {
      const mid = extractConvMeta(bundle, `${prefix}.se.fc1`).outC
      runGap(inp, c, h, w)
      runConv(`${prefix}.se.fc1`, s.gapTex, s.gateTex, c, 1, 1, 1, seAct)
      runConv(`${prefix}.se.fc2`, s.gateTex, s.gapTex, mid, 1, 1, 1, 'none')
      runGate(inp, s.gapTex, out, c, h, w)
    }

    const runMbv3Ir = (
      prefix: string,
      inp: GlTarget,
      out: GlTarget,
      inC: number,
      inH: number,
      inW: number,
      stride: number,
      hasExpand: boolean,
      hasSe: boolean,
      act: ActivationName,
      dilation?: number,
      scratchA: GlTarget = s.tmpA,
      scratchB: GlTarget = s.tmpB,
    ): void => {
      const dwMeta = extractConvMeta(bundle, `${prefix}.dw.conv`)
      const d = dilation ?? getConvDilation(bundle, `${prefix}.dw.conv`)
      const dwPad = Math.floor(dwMeta.kSize / 2) * d
      const projMeta = extractConvMeta(bundle, `${prefix}.proj.conv`)
      const dwOutH = Math.floor((inH + 2 * dwPad - (dwMeta.kSize - 1) * d - 1) / stride) + 1
      const dwOutW = Math.floor((inW + 2 * dwPad - (dwMeta.kSize - 1) * d - 1) / stride) + 1
      let cur = scratchA
      let other = scratchB
      if (hasExpand) {
        runConv(`${prefix}.expand.conv`, inp, cur, inC, inH, inW, 1, act)
        runConv(`${prefix}.dw.conv`, cur, other, dwMeta.outC, inH, inW, stride, act, undefined, d)
        cur = scratchB
        other = scratchA
      } else {
        runConv(`${prefix}.dw.conv`, inp, cur, dwMeta.outC, inH, inW, stride, act, undefined, d)
      }
      if (hasSe) {
        runSe(prefix, cur, other, dwMeta.outC, dwOutH, dwOutW, 'relu')
        const swap = cur
        cur = other
        other = swap
      }
      const useRes = stride === 1 && inC === projMeta.outC
      runConv(
        `${prefix}.proj.conv`,
        cur,
        out,
        dwMeta.outC,
        dwOutH,
        dwOutW,
        1,
        'none',
        useRes ? inp : undefined,
      )
    }

    const runMul = (a: GlTarget, b: GlTarget, out: GlTarget, c: number, h: number, w: number): void => {
      gl.useProgram(p.mul.program)
      this.bindTex(gl, 0, a.texture)
      this.bindTex(gl, 1, b.texture)
      gl.uniform1i(p.mul.uniforms.get('uTexA') ?? null, 0)
      gl.uniform1i(p.mul.uniforms.get('uTexB') ?? null, 1)
      this.drawGlTarget(gl, out, w, channelGroups(c) * h)
    }

    const runUpsampleConcat = (
      low: GlTarget,
      lowC: number,
      lowH: number,
      lowW: number,
      skip: GlTarget,
      skipC: number,
      extra: GlTarget | null,
      extraC: number,
      out: GlTarget,
      outH: number,
      outW: number,
    ): void => {
      gl.useProgram(p.upsampleConcat.program)
      this.bindTex(gl, 0, low.texture)
      this.bindTex(gl, 1, skip.texture)
      this.bindTex(gl, 2, extra ? extra.texture : this.glDummyTex!)
      gl.uniform1i(p.upsampleConcat.uniforms.get('uLowTex') ?? null, 0)
      gl.uniform1i(p.upsampleConcat.uniforms.get('uSkipTex') ?? null, 1)
      gl.uniform1i(p.upsampleConcat.uniforms.get('uExtraTex') ?? null, 2)
      gl.uniform1i(p.upsampleConcat.uniforms.get('uLowC') ?? null, lowC)
      gl.uniform1i(p.upsampleConcat.uniforms.get('uLowH') ?? null, lowH)
      gl.uniform1i(p.upsampleConcat.uniforms.get('uLowW') ?? null, lowW)
      gl.uniform1i(p.upsampleConcat.uniforms.get('uSkipC') ?? null, skipC)
      gl.uniform1i(p.upsampleConcat.uniforms.get('uExtraC') ?? null, extraC)
      gl.uniform1i(p.upsampleConcat.uniforms.get('uOutH') ?? null, outH)
      gl.uniform1i(p.upsampleConcat.uniforms.get('uOutW') ?? null, outW)
      this.drawGlTarget(gl, out, outW, channelGroups(lowC + skipC + extraC) * outH)
    }

    const runGru = (
      prefix: string,
      inp: GlTarget,
      inC: number,
      hiddenC: number,
      h: number,
      w: number,
      hPrev: GlTarget,
      hNext: GlTarget,
      out: GlTarget,
      catBuf: GlTarget,
      dwBuf: GlTarget,
      gatesBuf: GlTarget,
      candBuf: GlTarget,
    ): void => {
      const catC = hiddenC * 2
      const catH = channelGroups(catC) * h
      const resetInt = shouldReset ? 1 : 0

      gl.useProgram(p.gruPrep.program)
      this.bindTex(gl, 0, inp.texture)
      this.bindTex(gl, 1, hPrev.texture)
      this.bindTex(gl, 2, this.glDummyTex!)
      gl.uniform1i(p.gruPrep.uniforms.get('uInputTex') ?? null, 0)
      gl.uniform1i(p.gruPrep.uniforms.get('uHPrevTex') ?? null, 1)
      gl.uniform1i(p.gruPrep.uniforms.get('uGatesTex') ?? null, 2)
      gl.uniform1i(p.gruPrep.uniforms.get('uHiddenC') ?? null, hiddenC)
      gl.uniform1i(p.gruPrep.uniforms.get('uH') ?? null, h)
      gl.uniform1i(p.gruPrep.uniforms.get('uW') ?? null, w)
      gl.uniform1i(p.gruPrep.uniforms.get('uMode') ?? null, 0)
      gl.uniform1i(p.gruPrep.uniforms.get('uResetState') ?? null, resetInt)
      this.drawGlTarget(gl, catBuf, w, catH)

      runConv(`${prefix}.gates_dw.conv`, catBuf, dwBuf, catC, h, w, 1, 'none')
      runConv(`${prefix}.gates_pw`, dwBuf, gatesBuf, catC, h, w, 1, 'none')

      gl.useProgram(p.gruPrep.program)
      this.bindTex(gl, 0, inp.texture)
      this.bindTex(gl, 1, hPrev.texture)
      this.bindTex(gl, 2, gatesBuf.texture)
      gl.uniform1i(p.gruPrep.uniforms.get('uMode') ?? null, 1)
      this.drawGlTarget(gl, catBuf, w, catH)

      runConv(`${prefix}.cand_dw.conv`, catBuf, dwBuf, catC, h, w, 1, 'none')
      runConv(`${prefix}.cand_pw`, dwBuf, candBuf, catC, h, w, 1, 'none')

      gl.useProgram(p.gruCombine.program)
      this.bindTex(gl, 0, inp.texture)
      this.bindTex(gl, 1, hPrev.texture)
      this.bindTex(gl, 2, gatesBuf.texture)
      this.bindTex(gl, 3, candBuf.texture)
      gl.uniform1i(p.gruCombine.uniforms.get('uInputTex') ?? null, 0)
      gl.uniform1i(p.gruCombine.uniforms.get('uHPrevTex') ?? null, 1)
      gl.uniform1i(p.gruCombine.uniforms.get('uGatesTex') ?? null, 2)
      gl.uniform1i(p.gruCombine.uniforms.get('uCandTex') ?? null, 3)
      gl.uniform1i(p.gruCombine.uniforms.get('uInC') ?? null, inC)
      gl.uniform1i(p.gruCombine.uniforms.get('uHiddenC') ?? null, hiddenC)
      gl.uniform1i(p.gruCombine.uniforms.get('uH') ?? null, h)
      gl.uniform1i(p.gruCombine.uniforms.get('uW') ?? null, w)
      gl.uniform1i(p.gruCombine.uniforms.get('uResetState') ?? null, resetInt)
      gl.uniform1i(p.gruCombine.uniforms.get('uWriteStateOnly') ?? null, 1)
      this.drawGlTarget(gl, hNext, w, channelGroups(hiddenC) * h)

      gl.uniform1i(p.gruCombine.uniforms.get('uWriteStateOnly') ?? null, 0)
      this.drawGlTarget(gl, out, w, channelGroups(inC) * h)
    }

    gl.bindVertexArray(this.glVao)

    gl.useProgram(p.ingest.program)
    this.bindTex(gl, 0, inputTexture)
    gl.uniform1i(p.ingest.uniforms.get('uInputTex') ?? null, 0)
    gl.uniform1i(p.ingest.uniforms.get('uNormalize') ?? null, 0)
    gl.uniform2i(p.ingest.uniforms.get('uOutSize') ?? null, width, height)
    this.drawGlTarget(gl, s.rgbFull, width, height)
    gl.uniform2i(p.ingest.uniforms.get('uOutSize') ?? null, w2, h2)
    this.drawGlTarget(gl, s.rgbHalf, w2, h2)
    if (s.rgbNorm) {
      gl.uniform1i(p.ingest.uniforms.get('uNormalize') ?? null, 1)
      gl.uniform2i(p.ingest.uniforms.get('uOutSize') ?? null, width, height)
      this.drawGlTarget(gl, s.rgbNorm, width, height)
    }

    if (isV3) {
      runConv('enc0.0.conv', s.rgbNorm!, s.tmpC, 3, height, width, 2, 'hardswish')
      runMbv3Ir('enc0.1', s.tmpC, s.stem, 16, h2, w2, 1, false, false, 'relu')
      runMbv3Ir('enc1.0', s.stem, s.tmpC, 16, h2, w2, 2, true, false, 'relu')
      runMbv3Ir('enc1.1', s.tmpC, s.enc1, 24, h4, w4, 1, true, false, 'relu')
      runMbv3Ir('enc2.0', s.enc1, s.tmpC, 24, h4, w4, 2, true, true, 'relu')
      runMbv3Ir('enc2.1', s.tmpC, s.tmpD, 40, h8, w8, 1, true, true, 'relu')
      runMbv3Ir('enc2.2', s.tmpD, s.enc2, 40, h8, w8, 1, true, true, 'relu')
      runMbv3Ir('enc3.0', s.enc2, s.tmpC, 40, h8, w8, 2, true, false, 'hardswish')
      runMbv3Ir('enc3.1', s.tmpC, s.tmpD, 80, h16, w16, 1, true, false, 'hardswish', 1, s.enc16A!, s.enc16B!)
      runMbv3Ir('enc3.2', s.tmpD, s.tmpC, 80, h16, w16, 1, true, false, 'hardswish', 1, s.enc16A!, s.enc16B!)
      runMbv3Ir('enc3.3', s.tmpC, s.tmpD, 80, h16, w16, 1, true, false, 'hardswish', 1, s.enc16A!, s.enc16B!)
      runMbv3Ir('enc3.4', s.tmpD, s.tmpC, 80, h16, w16, 1, true, true, 'hardswish', 1, s.enc16A!, s.enc16B!)
      runMbv3Ir('enc3.5', s.tmpC, s.tmpD, 112, h16, w16, 1, true, true, 'hardswish', 1, s.enc16A!, s.enc16B!)
      runMbv3Ir('enc3.6', s.tmpD, s.enc3, 112, h16, w16, 1, true, true, 'hardswish', 2, s.enc16A!, s.enc16B!)
    } else if (isV2) {
      runConv('enc0.conv', s.rgbNorm!, s.stem, 3, height, width, 2, 'hardswish')
      runMbv3Ir('enc1.0', s.stem, s.enc1, dims.c0, h2, w2, 2, false, true, 'relu')
      runMbv3Ir('enc2.0', s.enc1, s.tmpC, dims.c1, h4, w4, 2, true, false, 'relu')
      runMbv3Ir('enc2.1', s.tmpC, s.enc2, dims.c2, h8, w8, 1, true, false, 'relu')
      runMbv3Ir('enc3.0', s.enc2, s.tmpC, dims.c2, h8, w8, 2, true, true, 'hardswish')
      runMbv3Ir('enc3.1', s.tmpC, s.tmpD, 40, h16, w16, 1, true, true, 'hardswish', 1, s.enc16A!, s.enc16B!)
      runMbv3Ir('enc3.2', s.tmpD, s.tmpC, 40, h16, w16, 1, true, true, 'hardswish', 1, s.enc16A!, s.enc16B!)
      runMbv3Ir('enc3.3', s.tmpC, s.tmpD, 40, h16, w16, 1, true, true, 'hardswish', 1, s.enc16A!, s.enc16B!)
      if (isV25) {
        runMbv3Ir('enc3.4', s.tmpD, s.tmpC, 48, h16, w16, 1, true, true, 'hardswish', 1, s.enc16A!, s.enc16B!)
        runMbv3Ir('enc3.5', s.tmpC, s.enc3, 48, h16, w16, 1, true, true, 'hardswish', 2, s.enc16A!, s.enc16B!)
      } else {
        runMbv3Ir('enc3.4', s.tmpD, s.enc3, dims.c3, h16, w16, 1, true, true, 'hardswish', 1, s.enc16A!, s.enc16B!)
      }
    } else {
      runConv('stem.fused_conv', s.rgbFull, s.stem, 3, height, width, 2, 'hardswish')

      const mid10 = extractConvMeta(bundle, 'enc1.0.expand.conv').outC
      const mid11 = extractConvMeta(bundle, 'enc1.1.expand.conv').outC
      runConv('enc1.0.expand.conv', s.stem, s.tmpA, dims.c0, h2, w2, 1, 'hardswish')
      runConv('enc1.0.dw.conv', s.tmpA, s.tmpB, mid10, h2, w2, 2, 'hardswish')
      runConv('enc1.0.proj.conv', s.tmpB, s.tmpC, mid10, h4, w4, 1, 'none')
      runConv('enc1.1.dw1.conv', s.tmpC, s.tmpA, dims.c1, h4, w4, 1, 'hardswish')
      runConv('enc1.1.expand.conv', s.tmpA, s.tmpB, dims.c1, h4, w4, 1, 'hardswish')
      runConv('enc1.1.dw2.conv', s.tmpB, s.tmpA, mid11, h4, w4, 1, 'hardswish')
      runSe('enc1.1', s.tmpA, s.tmpB, mid11, h4, w4)
      runConv('enc1.1.proj.conv', s.tmpB, s.enc1, mid11, h4, w4, 1, 'none', s.tmpC)

      const mid20 = extractConvMeta(bundle, 'enc2.0.expand.conv').outC
      const mid21 = extractConvMeta(bundle, 'enc2.1.expand.conv').outC
      const mid22 = extractConvMeta(bundle, 'enc2.2.f1.conv').outC
      runConv('enc2.0.expand.conv', s.enc1, s.tmpA, dims.c1, h4, w4, 1, 'hardswish')
      runConv('enc2.0.dw.conv', s.tmpA, s.tmpB, mid20, h4, w4, 2, 'hardswish')
      runConv('enc2.0.proj.conv', s.tmpB, s.tmpC, mid20, h8, w8, 1, 'none')
      runConv('enc2.1.dw1.conv', s.tmpC, s.tmpA, dims.c2, h8, w8, 1, 'hardswish')
      runConv('enc2.1.expand.conv', s.tmpA, s.tmpB, dims.c2, h8, w8, 1, 'hardswish')
      runConv('enc2.1.dw2.conv', s.tmpB, s.tmpA, mid21, h8, w8, 1, 'hardswish')
      runSe('enc2.1', s.tmpA, s.tmpB, mid21, h8, w8)
      runConv('enc2.1.proj.conv', s.tmpB, s.tmpD, mid21, h8, w8, 1, 'none', s.tmpC)
      runConv('enc2.2.f1.conv', s.tmpD, s.tmpA, dims.c2, h8, w8, 1, 'relu6')
      runConv('enc2.2.f2.conv', s.tmpD, s.tmpB, dims.c2, h8, w8, 1, 'none')
      runMul(s.tmpA, s.tmpB, s.tmpC, mid22, h8, w8)
      runConv('enc2.2.dw.conv', s.tmpC, s.tmpA, mid22, h8, w8, 1, 'relu6')
      runConv('enc2.2.proj.conv', s.tmpA, s.enc2, mid22, h8, w8, 1, 'none', s.tmpD)

      const mid30 = extractConvMeta(bundle, 'enc3.0.expand.conv').outC
      const mid31 = extractConvMeta(bundle, 'enc3.1.f1.conv').outC
      const mid32 = extractConvMeta(bundle, 'enc3.2.f1.conv').outC
      runConv('enc3.0.expand.conv', s.enc2, s.tmpA, dims.c2, h8, w8, 1, 'hardswish')
      runConv('enc3.0.dw.conv', s.tmpA, s.tmpB, mid30, h8, w8, 2, 'hardswish')
      runConv('enc3.0.proj.conv', s.tmpB, s.tmpC, mid30, h16, w16, 1, 'none')
      runConv('enc3.1.f1.conv', s.tmpC, s.tmpA, dims.c3, h16, w16, 1, 'relu6')
      runConv('enc3.1.f2.conv', s.tmpC, s.tmpB, dims.c3, h16, w16, 1, 'none')
      runMul(s.tmpA, s.tmpB, s.tmpD, mid31, h16, w16)
      runConv('enc3.1.dw.conv', s.tmpD, s.tmpA, mid31, h16, w16, 1, 'relu6')
      runSe('enc3.1', s.tmpA, s.tmpB, mid31, h16, w16)
      runConv('enc3.1.proj.conv', s.tmpB, s.tmpD, mid31, h16, w16, 1, 'none', s.tmpC)
      runConv('enc3.2.f1.conv', s.tmpD, s.tmpA, dims.c3, h16, w16, 1, 'relu6')
      runConv('enc3.2.f2.conv', s.tmpD, s.tmpB, dims.c3, h16, w16, 1, 'none')
      runMul(s.tmpA, s.tmpB, s.tmpC, mid32, h16, w16)
      runConv('enc3.2.dw.conv', s.tmpC, s.tmpA, mid32, h16, w16, 1, 'relu6')
      runConv('enc3.2.proj.conv', s.tmpA, s.enc3, mid32, h16, w16, 1, 'none', s.tmpD)
    }

    if (hasLrasppContext) {
      runConv('lraspp.local_pw.conv', s.enc3, s.tmpA, dims.c3, h16, w16, 1, 'relu6')
      runConv('lraspp.ctx_dw.conv', s.enc3, s.tmpB, dims.c3, h16, w16, 1, 'relu6', undefined, 2)
      runConv('lraspp.ctx_pw.conv', s.tmpB, s.tmpC, dims.c3, h16, w16, 1, 'relu6', s.tmpA)
      runGap(s.enc3, dims.c3, h16, w16)
      runConv('lraspp.global_conv', s.gapTex, s.gateTex, dims.c3, 1, 1, 1, 'none')
      runGate(s.tmpC, s.gateTex, s.tmpB, dims.d0, h16, w16)
    } else {
      runConv('lraspp.local_branch.conv', s.enc3, s.tmpA, dims.c3, h16, w16, 1, 'relu6')
      runGap(s.enc3, dims.c3, h16, w16)
      runConv('lraspp.global_conv', s.gapTex, s.gateTex, dims.c3, 1, 1, 1, 'none')
      runGate(s.tmpA, s.gateTex, s.tmpB, dims.d0, h16, w16)
    }
    runGru('gru1', s.tmpB, dims.d0, dims.r1, h16, w16, s.stateR1[parity], s.stateR1[nextParity], s.tmpA, s.tmpC, s.tmpD, s.tmpE, s.tmpC)

    runUpsampleConcat(s.tmpA, dims.d0, h16, w16, s.enc2, dims.c2, null, 0, s.tmpB, h8, w8)
    runConv('dec1.fuse_pw.conv', s.tmpB, s.tmpC, dims.d0 + dims.c2, h8, w8, 1, 'relu6')
    runConv('dec1.refine.fused_conv', s.tmpC, s.tmpA, dims.d1, h8, w8, 1, 'relu6')
    runGru('gru2', s.tmpA, dims.d1, dims.r2, h8, w8, s.stateR2[parity], s.stateR2[nextParity], s.tmpE, s.tmpB, s.tmpC, s.tmpD, s.tmpB)

    runUpsampleConcat(s.tmpE, dims.d1, h8, w8, s.enc1, dims.c1, null, 0, s.tmpB, h4, w4)
    runConv('dec2.fuse_pw.conv', s.tmpB, s.tmpC, dims.d1 + dims.c1, h4, w4, 1, 'relu6')
    runConv('dec2.refine_dw.conv', s.tmpC, s.tmpB, dims.d2, h4, w4, 1, 'relu6')
    runConv('dec2.refine_pw.conv', s.tmpB, s.tmpA, dims.d2, h4, w4, 1, 'relu6')

    runUpsampleConcat(s.tmpA, dims.d2, h4, w4, s.stem, dims.c0, s.rgbHalf, 3, s.tmpB, h2, w2)
    runConv('dec3.fuse_pw.conv', s.tmpB, s.tmpC, dims.d2 + dims.c0 + 3, h2, w2, 1, 'relu6')
    runConv('dec3.refine_dw.conv', s.tmpC, s.tmpB, dims.dec3Out, h2, w2, 1, 'relu6')
    runConv('dec3.refine_pw.conv', s.tmpB, s.tmpA, dims.dec3Out, h2, w2, 1, 'relu6')
    if (isV2) {
      runUpsampleConcat(s.tmpA, dims.dec3Out, h2, w2, s.rgbFull, 3, null, 0, s.dec4Cat!, height, width)
      runConv('dec4.fuse_pw.conv', s.dec4Cat!, s.dec4A!, dims.dec3Out + 3, height, width, 1, 'relu6')
      runConv('dec4.refine_dw.conv', s.dec4A!, s.dec4B!, dims.dec4Out, height, width, 1, 'relu6')
      runConv('dec4.refine_pw.conv', s.dec4B!, s.dec4A!, dims.dec4Out, height, width, 1, 'relu6')
      runConv('head.proj', s.dec4A!, s.headTex, dims.dec4Out, height, width, 1, 'none')
    } else {
      runConv('head.proj', s.tmpA, s.headTex, dims.dec3Out, h2, w2, 1, 'none')
    }

    gl.useProgram(p.headOut.program)
    this.bindTex(gl, 0, s.headTex.texture)
    gl.uniform1i(p.headOut.uniforms.get('uHeadTex') ?? null, 0)
    gl.uniform1i(p.headOut.uniforms.get('uMode') ?? null, 0)
    this.drawGlTarget(gl, s.alphaOut, s.outW, s.outH)
    gl.uniform1i(p.headOut.uniforms.get('uMode') ?? null, 1)
    this.drawGlTarget(gl, s.deltaFgOut, s.outW, s.outH)

    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    gl.bindVertexArray(null)
    this.stateParity = nextParity

    return {
      alphaTexture: s.alphaOut.texture,
      deltaFgTexture: s.deltaFgOut.texture,
      width: s.outW,
      height: s.outH,
    }
  }

  resetState(): void {
    this.pendingReset = true
  }

  private destroyWebGpuGraph(): void {
    const g = this.gpuGraph
    if (!g) return
    g.alphaTexture.destroy()
    g.deltaFgTexture.destroy()
    for (const buf of g.scratchBuffers) buf.destroy()
    for (const buf of g.uniformBuffers) buf.destroy()
    this.gpuGraph = null
    this.lastInputTexture = null
  }

  private destroyGlScratch(): void {
    const gl = this.gl
    const s = this.glScratch
    if (!gl || !s) return
    for (const target of s.allTargets) {
      gl.deleteFramebuffer(target.fbo)
      gl.deleteTexture(target.texture)
    }
    this.glScratch = null
  }

  dispose(): void {
    this.destroyWebGpuGraph()
    for (const buf of this.gpuWeights.values()) buf.destroy()
    this.gpuWeights.clear()
    this.gpuDummyBuffer?.destroy()
    this.gpuDummyBuffer = null
    this.gpuPipelines = null
    this.gpuDevice = null

    this.destroyGlScratch()
    if (this.gl) {
      for (const entry of this.glWeights.values()) {
        this.gl.deleteTexture(entry.texture)
      }
      this.glWeights.clear()
      if (this.glDummyTex) this.gl.deleteTexture(this.glDummyTex)
      if (this.glVao) this.gl.deleteVertexArray(this.glVao)
      if (this.glPrograms) {
        this.gl.deleteProgram(this.glPrograms.ingest.program)
        this.gl.deleteProgram(this.glPrograms.conv2d.program)
        this.gl.deleteProgram(this.glPrograms.gap.program)
        this.gl.deleteProgram(this.glPrograms.channelGate.program)
        this.gl.deleteProgram(this.glPrograms.mul.program)
        this.gl.deleteProgram(this.glPrograms.gruPrep.program)
        this.gl.deleteProgram(this.glPrograms.gruCombine.program)
        this.gl.deleteProgram(this.glPrograms.upsampleConcat.program)
        this.gl.deleteProgram(this.glPrograms.headOut.program)
      }
    }
    this.glDummyTex = null
    this.glVao = null
    this.glPrograms = null
    this.gl = null
    this.pendingReset = true
    this.stateParity = 0
  }
}
