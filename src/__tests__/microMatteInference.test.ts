import { execFileSync } from 'node:child_process'
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterAll, describe, expect, it } from 'vitest'

import {
  createLoadedModelBundle,
  decodeFloat16Array,
  encodeFloat16Array,
  float16BitsToFloat32,
  float32ToFloat16Bits,
  parseModelManifest,
  verifySha256,
} from '../inference/fp16'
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
} from '../inference/kernelsGlsl'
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
} from '../inference/kernelsWgsl'
import { MicroMatteProvider } from '../inference/microMatteProvider'
import { MicroMatteReferenceCpu, type Tensor3D } from '../inference/referenceCpu'
import type {
  GpuBindGroup,
  GpuBindGroupEntry,
  GpuBindGroupLayout,
  GpuBuffer,
  GpuCommandBuffer,
  GpuCommandEncoder,
  GpuComputePassEncoder,
  GpuComputePipeline,
  GpuDevice,
  GpuDeviceLostInfoLike,
  GpuQueue,
  GpuRenderPipeline,
  GpuSampler,
  GpuShaderModule,
  GpuTexture,
  GpuTextureView,
} from '../types'

const TEST_DIR = path.dirname(fileURLToPath(import.meta.url))
const REPO_ROOT = path.resolve(TEST_DIR, '../..')
const MICROMATTE_ROOT = path.join(REPO_ROOT, 'training')
const PYTHON_BIN = path.join(MICROMATTE_ROOT, '.venv/bin/python')
const HAS_PYTHON_TOOLCHAIN = existsSync(PYTHON_BIN)

interface GoldenVectorEntry {
  readonly name: string
  readonly shape: readonly number[]
  readonly dtype: string
  readonly offsetBytes: number
  readonly byteLength: number
}

interface GoldenManifest {
  readonly variant: 's' | 'm' | 'v2' | 'v25'
  readonly input_height: number
  readonly input_width: number
  readonly vectors_file: string
  readonly sha256: string
  readonly vectors: readonly GoldenVectorEntry[]
}

function hasBalancedBraces(source: string): boolean {
  let depth = 0
  for (let i = 0; i < source.length; i += 1) {
    const ch = source[i]
    if (ch === '{') depth += 1
    else if (ch === '}') {
      depth -= 1
      if (depth < 0) return false
    }
  }
  return depth === 0
}

function readProp(obj: object, key: string): unknown {
  if (!Object.prototype.hasOwnProperty.call(obj, key)) return undefined
  const desc = Object.getOwnPropertyDescriptor(obj, key)
  return desc ? desc.value : undefined
}

function parseGoldenManifest(raw: unknown): GoldenManifest {
  if (typeof raw !== 'object' || raw === null) {
    throw new Error('golden_manifest.json must be an object')
  }
  const variant = readProp(raw, 'variant')
  const inputHeight = readProp(raw, 'input_height')
  const inputWidth = readProp(raw, 'input_width')
  const vectorsFile = readProp(raw, 'vectors_file')
  const sha256 = readProp(raw, 'sha256')
  const vectorsRaw = readProp(raw, 'vectors')
  if (
    (variant !== 's' && variant !== 'm' && variant !== 'v2' && variant !== 'v25') ||
    typeof inputHeight !== 'number' ||
    typeof inputWidth !== 'number' ||
    typeof vectorsFile !== 'string' ||
    typeof sha256 !== 'string' ||
    !Array.isArray(vectorsRaw)
  ) {
    throw new Error('Invalid golden_manifest.json schema')
  }
  const vectors: GoldenVectorEntry[] = vectorsRaw.map((entry) => {
    if (typeof entry !== 'object' || entry === null) {
      throw new Error('Invalid golden vector entry')
    }
    const name = readProp(entry, 'name')
    const shape = readProp(entry, 'shape')
    const dtype = readProp(entry, 'dtype')
    const offsetBytes = readProp(entry, 'offsetBytes')
    const byteLength = readProp(entry, 'byteLength')
    if (
      typeof name !== 'string' ||
      !Array.isArray(shape) ||
      typeof dtype !== 'string' ||
      typeof offsetBytes !== 'number' ||
      typeof byteLength !== 'number'
    ) {
      throw new Error('Invalid golden vector entry fields')
    }
    return { name, shape: shape.map(Number), dtype, offsetBytes, byteLength }
  })
  return {
    variant,
    input_height: inputHeight,
    input_width: inputWidth,
    vectors_file: vectorsFile,
    sha256,
    vectors,
  }
}

function toArrayBuffer(bytes: Buffer): ArrayBuffer {
  const copy = new Uint8Array(bytes.byteLength)
  copy.set(bytes)
  return copy.buffer
}

function readGoldenTensor(
  manifest: GoldenManifest,
  buf: ArrayBuffer,
  name: string,
): Tensor3D {
  const entry = manifest.vectors.find((v) => v.name === name)
  if (!entry) throw new Error(`Missing golden vector "${name}"`)
  const raw = new Uint16Array(buf.slice(entry.offsetBytes, entry.offsetBytes + entry.byteLength))
  const data = decodeFloat16Array(raw)
  const [, c, h, w] = entry.shape
  return { c, h, w, data }
}

function maxAbsDiff(actual: Float32Array, expected: Float32Array): number {
  expect(actual.length).toBe(expected.length)
  let maxDiff = 0
  for (let i = 0; i < actual.length; i += 1) {
    const diff = Math.abs(actual[i] - expected[i])
    if (diff > maxDiff) maxDiff = diff
  }
  return maxDiff
}

function roundTripFp16(tensor: Tensor3D): Tensor3D {
  const encoded = encodeFloat16Array(tensor.data)
  return { c: tensor.c, h: tensor.h, w: tensor.w, data: decodeFloat16Array(encoded) }
}

const tempDirs: string[] = []

function exportVariantBundle(variant: 's' | 'm' | 'v2' | 'v25'): string {
  const dir = mkdtempSync(path.join(tmpdir(), `micromatte-${variant}-`))
  tempDirs.push(dir)
  const seed = variant === 's' ? 7 : variant === 'm' ? 13 : variant === 'v2' ? 23 : 31
  const script = `
import sys
import torch
sys.path.insert(0, ${JSON.stringify(MICROMATTE_ROOT)})
from micromatte.model import MicroMatte
from micromatte.export import export_fp16_bundle
torch.manual_seed(${seed})
model = MicroMatte(variant=${JSON.stringify(variant)}).eval()
export_fp16_bundle(model, ${JSON.stringify(dir)}, input_height=64, input_width=96, generate_golden=True)
`
  execFileSync(PYTHON_BIN, ['-c', script], { stdio: 'pipe' })
  return dir
}

interface TrackedBuffer {
  readonly buffer: GpuBuffer
  readonly size: number
  readonly usage: number
  readonly label?: string
  destroyed: boolean
}

interface TrackedTexture {
  readonly texture: GpuTexture
  destroyed: boolean
}

interface RecordedBindGroup {
  readonly layoutLabel: string
  readonly entries: readonly GpuBindGroupEntry[]
}

interface RecordedDispatch {
  readonly pipelineLabel: string
  readonly bindGroup: RecordedBindGroup
  readonly x: number
  readonly y: number
  readonly z: number
}

function getWriteBindings(pipelineLabel: string): readonly number[] {
  if (pipelineLabel === 'mm-ingest') return [2, 3, 4]
  if (pipelineLabel === 'mm-conv2d') return [5]
  if (pipelineLabel === 'mm-se-gate') return [6]
  if (pipelineLabel === 'mm-star-mul') return [3]
  if (pipelineLabel === 'mm-lraspp-gate') return [5]
  if (pipelineLabel === 'mm-gru-prep') return [4]
  if (pipelineLabel === 'mm-gru-combine') return [5, 6]
  if (pipelineLabel === 'mm-upsample-concat') return [4]
  if (pipelineLabel === 'mm-head-out') return []
  throw new Error(`Unknown pipeline label "${pipelineLabel}"`)
}

function createMockGpuDevice() {
  const buffers: TrackedBuffer[] = []
  const textures: TrackedTexture[] = []
  const dispatches: RecordedDispatch[] = []
  const bindGroupMap = new Map<GpuBindGroup, RecordedBindGroup>()
  const bufferDataMap = new Map<GpuBuffer, Uint32Array>()
  const pipelineMap = new Map<GpuComputePipeline, string>()
  let submitCount = 0
  let bufferAllocCount = 0
  let textureAllocCount = 0
  let bindGroupAllocCount = 0

  const queue: GpuQueue = {
    submit(_commandBuffers: readonly GpuCommandBuffer[]) {
      submitCount += 1
    },
    writeBuffer(buffer: GpuBuffer, _offset: number, data: BufferSource) {
      if (data instanceof Uint32Array) {
        bufferDataMap.set(buffer, data.slice())
      }
    },
    writeTexture() {},
    copyExternalImageToTexture() {},
  }

  const createTexture = (descriptor: {
    size: { width: number; height: number }
    format: string
    usage: number
    label?: string
  }): GpuTexture => {
    textureAllocCount += 1
    const tracked: TrackedTexture = {
      destroyed: false,
      texture: {
        width: descriptor.size.width,
        height: descriptor.size.height,
        createView(): GpuTextureView {
          return { label: descriptor.label }
        },
        destroy() {
          tracked.destroyed = true
        },
      },
    }
    textures.push(tracked)
    return tracked.texture
  }

  const device: GpuDevice = {
    queue,
    lost: new Promise<GpuDeviceLostInfoLike>(() => {}),
    createShaderModule(descriptor: { code: string; label?: string }): GpuShaderModule {
      return { label: descriptor.label }
    },
    createTexture,
    createBuffer(descriptor: { size: number; usage: number; label?: string }): GpuBuffer {
      bufferAllocCount += 1
      const tracked: TrackedBuffer = {
        size: descriptor.size,
        usage: descriptor.usage,
        label: descriptor.label,
        destroyed: false,
        buffer: {
          size: descriptor.size,
          mapState: 'unmapped',
          async mapAsync() {},
          getMappedRange() {
            return new ArrayBuffer(descriptor.size)
          },
          unmap() {},
          destroy() {
            tracked.destroyed = true
          },
        },
      }
      buffers.push(tracked)
      return tracked.buffer
    },
    createSampler(): GpuSampler {
      return {}
    },
    createBindGroup(descriptor: {
      layout: GpuBindGroupLayout
      entries: readonly GpuBindGroupEntry[]
      label?: string
    }): GpuBindGroup {
      bindGroupAllocCount += 1
      const bg: GpuBindGroup = { label: descriptor.label }
      bindGroupMap.set(bg, { layoutLabel: descriptor.layout.label ?? '', entries: descriptor.entries })
      return bg
    },
    createComputePipeline(descriptor: {
      layout: 'auto' | { readonly label?: string }
      compute: { module: GpuShaderModule; entryPoint: string }
      label?: string
    }): GpuComputePipeline {
      const label = descriptor.label ?? descriptor.compute.module.label ?? ''
      const pipeline: GpuComputePipeline = {
        getBindGroupLayout(_index: number): GpuBindGroupLayout {
          return { label }
        },
      }
      pipelineMap.set(pipeline, label)
      return pipeline
    },
    createRenderPipeline(): GpuRenderPipeline {
      throw new Error('Unexpected render pipeline creation')
    },
    createCommandEncoder(): GpuCommandEncoder {
      return {
        beginComputePass(): GpuComputePassEncoder {
          let currentPipelineLabel = ''
          let currentBindGroup: RecordedBindGroup | null = null
          return {
            setPipeline(pipeline: GpuComputePipeline) {
              currentPipelineLabel = pipelineMap.get(pipeline) ?? ''
            },
            setBindGroup(_index: number, bindGroup: GpuBindGroup) {
              currentBindGroup = bindGroupMap.get(bindGroup) ?? null
            },
            dispatchWorkgroups(x: number, y = 1, z = 1) {
              if (!currentBindGroup) {
                throw new Error(`Dispatch on "${currentPipelineLabel}" missing bind group`)
              }
              dispatches.push({
                pipelineLabel: currentPipelineLabel,
                bindGroup: currentBindGroup,
                x,
                y,
                z,
              })
            },
            end() {},
          }
        },
        beginRenderPass() {
          throw new Error('Unexpected render pass')
        },
        copyBufferToBuffer() {},
        clearBuffer() {},
        finish(): GpuCommandBuffer {
          return {}
        },
      }
    },
    importExternalTexture() {
      throw new Error('Unexpected external texture')
    },
    destroy() {},
  }

  return {
    device,
    buffers,
    textures,
    dispatches,
    bufferDataMap,
    getSubmitCount: () => submitCount,
    getAllocCounts: () => ({ bufferAllocCount, textureAllocCount, bindGroupAllocCount }),
  }
}

interface MockGlConvCall {
  readonly outC: number
  readonly inC: number
  readonly kernelSize: number
  readonly padding: number
  readonly dilation: number
  readonly groups: number
}

function createMockGl2Context() {
  const textures = new Set<object>()
  const deletedTextures = new Set<object>()
  const fbos = new Set<object>()
  const deletedFbos = new Set<object>()
  const programs = new Set<object>()
  const deletedPrograms = new Set<object>()
  const vaos = new Set<object>()
  const deletedVaos = new Set<object>()
  const shaders = new Set<object>()
  const deletedShaders = new Set<object>()
  const fboToTexture = new Map<object, object>()
  const texDims = new Map<object, { width: number; height: number }>()
  const requestedExtensions: string[] = []
  const unitToTexture = new Map<number, object>()
  const uniformValues = new Map<string, number>()
  const programSamplerUnits = new Map<object, Set<number>>()
  const locationNames = new Map<object, string>()
  const convCalls: MockGlConvCall[] = []
  const programNames = new Map<object, string>()

  let currentProgram: object | null = null
  let currentFbo: object | null = null
  let activeUnit = 0
  let viewportW = 0
  let viewportH = 0
  let textureAllocCount = 0
  let fboAllocCount = 0
  let shaderCounter = 0
  let lastShaderSource = ''
  let conv2dProgram: object | null = null

  const glObj = {
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    TEXTURE_2D: 0x0de1,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    CLAMP_TO_EDGE: 0x812f,
    NEAREST: 0x2600,
    LINEAR: 0x2601,
    RGBA16F: 0x881a,
    RGBA: 0x1908,
    HALF_FLOAT: 0x140b,
    R32F: 0x822e,
    RED: 0x1903,
    FLOAT: 0x1406,
    UNPACK_ALIGNMENT: 0x0cf5,
    FRAMEBUFFER: 0x8d40,
    COLOR_ATTACHMENT0: 0x8ce0,
    TEXTURE0: 0x84c0,
    TRIANGLES: 0x0004,
    createShader(kind: number) {
      shaderCounter += 1
      const s = { id: shaderCounter, kind }
      shaders.add(s)
      return s
    },
    shaderSource(_s: object, src: string) {
      lastShaderSource = src
    },
    compileShader() {},
    getShaderParameter() {
      return true
    },
    getShaderInfoLog() {
      return ''
    },
    deleteShader(s: object) {
      deletedShaders.add(s)
    },
    createProgram() {
      const prog = { id: programs.size + 1 }
      programs.add(prog)
      return prog
    },
    attachShader() {
      if (lastShaderSource.includes('uniform int uDilation;')) {
        programNames.set(currentPendingProgram(programs), 'conv2d')
      }
    },
    linkProgram(prog: object) {
      if (programNames.get(prog) === 'conv2d') {
        conv2dProgram = prog
      }
    },
    getProgramParameter() {
      return true
    },
    getProgramInfoLog() {
      return ''
    },
    deleteProgram(prog: object) {
      deletedPrograms.add(prog)
    },
    getUniformLocation(_prog: object, name: string) {
      const loc = { name }
      locationNames.set(loc, name)
      return loc
    },
    useProgram(prog: object | null) {
      currentProgram = prog
    },
    createTexture() {
      textureAllocCount += 1
      const tex = { id: textureAllocCount }
      textures.add(tex)
      return tex
    },
    deleteTexture(tex: object) {
      deletedTextures.add(tex)
    },
    bindTexture(_target: number, tex: object | null) {
      if (tex) unitToTexture.set(activeUnit, tex)
    },
    texParameteri() {},
    texStorage2D() {},
    pixelStorei() {},
    getExtension(name: string) {
      requestedExtensions.push(name)
      return {}
    },
    texImage2D(_target: number, _level: number, _internalFmt: number, w: number, h: number) {
      const bound = unitToTexture.get(activeUnit)
      if (bound) texDims.set(bound, { width: w, height: h })
    },
    activeTexture(unit: number) {
      activeUnit = unit - 0x84c0
    },
    createFramebuffer() {
      fboAllocCount += 1
      const fbo = { id: fboAllocCount }
      fbos.add(fbo)
      return fbo
    },
    deleteFramebuffer(fbo: object) {
      deletedFbos.add(fbo)
    },
    bindFramebuffer(_target: number, fbo: object | null) {
      currentFbo = fbo
    },
    framebufferTexture2D(_target: number, _attachment: number, _texTarget: number, tex: object | null) {
      if (currentFbo && tex) fboToTexture.set(currentFbo, tex)
    },
    createVertexArray() {
      const vao = { id: vaos.size + 1 }
      vaos.add(vao)
      return vao
    },
    deleteVertexArray(vao: object) {
      deletedVaos.add(vao)
    },
    bindVertexArray() {},
    viewport(_x: number, _y: number, w: number, h: number) {
      viewportW = w
      viewportH = h
    },
    uniform1i(loc: object | null, val: number) {
      if (!loc) return
      const name = locationNames.get(loc)
      if (!name) return
      uniformValues.set(name, val)
      if (currentProgram && name.endsWith('Tex')) {
        let units = programSamplerUnits.get(currentProgram)
        if (!units) {
          units = new Set<number>()
          programSamplerUnits.set(currentProgram, units)
        }
        units.add(val)
      }
    },
    uniform2i() {},
    drawArrays() {
      if (currentFbo) {
        const dstTex = fboToTexture.get(currentFbo)
        if (dstTex) {
          const dims = texDims.get(dstTex)
          if (dims && (viewportW > dims.width || viewportH > dims.height)) {
            throw new Error(
              `WebGL2 viewport ${viewportW}x${viewportH} exceeds FBO texture ${dims.width}x${dims.height}`,
            )
          }
        }
        if (currentProgram) {
          const units = programSamplerUnits.get(currentProgram)
          if (dstTex && units) {
            for (const unit of units) {
              if (unitToTexture.get(unit) === dstTex) {
                throw new Error(`WebGL2 feedback loop detected on unit ${unit}`)
              }
            }
          }
        }
      }
      if (currentProgram !== null && currentProgram === conv2dProgram) {
        convCalls.push({
          outC: uniformValues.get('uOutC') ?? 0,
          inC: uniformValues.get('uInC') ?? 0,
          kernelSize: uniformValues.get('uKernelSize') ?? 0,
          padding: uniformValues.get('uPadding') ?? 0,
          dilation: uniformValues.get('uDilation') ?? 0,
          groups: uniformValues.get('uGroups') ?? 0,
        })
      }
    },
  }

  return {
    gl: glObj as unknown as WebGL2RenderingContext,
    textures,
    texDims,
    requestedExtensions,
    deletedTextures,
    fbos,
    deletedFbos,
    programs,
    deletedPrograms,
    vaos,
    deletedVaos,
    shaders,
    deletedShaders,
    convCalls,
    getAllocCounts: () => ({ textureAllocCount, fboAllocCount }),
  }
}

function currentPendingProgram(programs: Set<object>): object {
  let last: object = {}
  for (const prog of programs) last = prog
  return last
}

afterAll(() => {
  for (const dir of tempDirs) {
    rmSync(dir, { recursive: true, force: true })
  }
})

describe('fp16 codec and integrity verification', () => {
  it('handles zeros, normals, subnormals, infinities, NaN, and roundtrip accuracy', () => {
    expect(float16BitsToFloat32(0x0000)).toBe(0)
    expect(Object.is(float16BitsToFloat32(0x8000), -0)).toBe(true)
    expect(float16BitsToFloat32(float32ToFloat16Bits(1.0))).toBe(1.0)
    expect(float16BitsToFloat32(float32ToFloat16Bits(-2.5))).toBe(-2.5)
    expect(float16BitsToFloat32(0x0001)).toBeCloseTo(2 ** -24, 12)
    expect(float16BitsToFloat32(0x03ff)).toBeCloseTo((2 ** -14) * (1023 / 1024), 10)
    expect(float16BitsToFloat32(0x7c00)).toBe(Number.POSITIVE_INFINITY)
    expect(float16BitsToFloat32(0xfc00)).toBe(Number.NEGATIVE_INFINITY)
    expect(Number.isNaN(float16BitsToFloat32(0x7e00))).toBe(true)

    const samples = new Float32Array([0, -0, 1e-6, 0.0005, 0.1234, -1.75, 3.5, 42.25, -512.0, 65504.0])
    const decoded = decodeFloat16Array(encodeFloat16Array(samples))
    for (let i = 0; i < samples.length; i += 1) {
      const tol = Math.max(1e-6, Math.abs(samples[i]) * 1e-3)
      expect(Math.abs(decoded[i] - samples[i])).toBeLessThanOrEqual(tol)
    }
  })

  it('rejects malformed manifests and tampered weight buffers', async () => {
    expect(() => parseModelManifest(null)).toThrow()
    expect(() => parseModelManifest({ version: 2 })).toThrow()
    const payload = new TextEncoder().encode('micromatte-weights').buffer
    const digest = await globalThis.crypto.subtle.digest('SHA-256', payload)
    const hex = Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('')
    expect(await verifySha256(payload, hex)).toBe(true)

    const tampered = new Uint8Array(payload.slice(0))
    tampered[0] ^= 0xff
    expect(await verifySha256(tampered.buffer, hex)).toBe(false)
  })

  it.runIf(HAS_PYTHON_TOOLCHAIN)('parses v25 variant and optional op dilation field', async () => {
    const bundleDir = exportVariantBundle('v25')
    const rawManifest: unknown = JSON.parse(readFileSync(path.join(bundleDir, 'manifest.json'), 'utf8'))
    const manifest = parseModelManifest(rawManifest)
    expect(manifest.variant).toBe('v25')
    const dilatedOps = (manifest.ops ?? []).filter((op) => (op.dilation ?? 1) > 1)
    expect(dilatedOps.map((op) => ({ name: op.name, dilation: op.dilation }))).toEqual([
      { name: 'enc3.5.dw.conv', dilation: 2 },
      { name: 'lraspp.ctx_dw.conv', dilation: 2 },
    ])

    const weightsBuf = toArrayBuffer(readFileSync(path.join(bundleDir, manifest.weights_file)))
    expect(await verifySha256(weightsBuf, manifest.sha256)).toBe(true)

    const rawCopy = JSON.parse(readFileSync(path.join(bundleDir, 'manifest.json'), 'utf8')) as {
      ops: { dilation?: unknown }[]
    }
    delete rawCopy.ops[0].dilation
    expect(parseModelManifest(rawCopy).ops?.[0].dilation).toBe(1)

    rawCopy.ops[0].dilation = 0
    expect(() => parseModelManifest(rawCopy)).toThrow()
  })
})

describe('MicroMatte shader integrity', () => {
  it('contains valid balanced WGSL compute kernels', () => {
    const wgslShaders = [
      TEX_TO_CHW_AND_HALF_RGB_WGSL,
      CONV2D_WGSL,
      SE_GATE_WGSL,
      STAR_MUL_WGSL,
      LRASPP_GATE_WGSL,
      DS_CONV_GRU_PREP_WGSL,
      DS_CONV_GRU_COMBINE_WGSL,
      UPSAMPLE_CONCAT_WGSL,
      HEAD_TO_TEXTURES_WGSL,
    ]
    for (const source of wgslShaders) {
      expect(source).toContain('@compute')
      expect(source).toContain('fn main(')
      expect(hasBalancedBraces(source)).toBe(true)
    }
  })

  it('contains valid balanced GLSL ES 3.00 shaders', () => {
    const glslShaders = [
      INFER_FULLSCREEN_VERT_GLSL,
      INFER_INGEST_RGB_GLSL,
      INFER_CONV2D_GLSL,
      INFER_GAP_GLSL,
      INFER_CHANNEL_GATE_GLSL,
      INFER_MUL_GLSL,
      INFER_GRU_PREP_GLSL,
      INFER_GRU_COMBINE_GLSL,
      INFER_UPSAMPLE_CONCAT_GLSL,
      INFER_HEAD_OUT_GLSL,
    ]
    for (const source of glslShaders) {
      expect(source.startsWith('#version 300 es')).toBe(true)
      expect(source).toContain('precision highp float;')
      expect(source).toContain('precision highp int;')
      expect(source).toContain('void main()')
      expect(hasBalancedBraces(source)).toBe(true)
    }
    expect(CONV2D_WGSL).toContain('dilation: u32')
    expect(SE_GATE_WGSL).toContain('array<f32, 704>')
    expect(SE_GATE_WGSL).toContain('array<f32, 192>')
    expect(INFER_CONV2D_GLSL).toContain('uniform int uDilation;')
    expect(INFER_CONV2D_GLSL).toContain('icg < 704')
  })
})

describe.runIf(HAS_PYTHON_TOOLCHAIN).each(['s', 'm', 'v2', 'v25'] as const)(
  'MicroMatte-%s PyTorch golden-tensor parity',
  (variant) => {
  it('matches PyTorch FP16-simulated outputs on frame0 and recurrent frame1', async () => {
    const bundleDir = exportVariantBundle(variant)
    const rawManifest: unknown = JSON.parse(readFileSync(path.join(bundleDir, 'manifest.json'), 'utf8'))
    const manifest = parseModelManifest(rawManifest)
    expect(manifest.variant).toBe(variant)
    const expectedScale = variant === 'v2' || variant === 'v25' ? 1 : 2
    expect(manifest.architecture.output_scale).toBe(expectedScale)

    const weightsBuf = toArrayBuffer(readFileSync(path.join(bundleDir, manifest.weights_file)))
    expect(await verifySha256(weightsBuf, manifest.sha256)).toBe(true)

    const bundle = createLoadedModelBundle(manifest, weightsBuf)
    const goldenRaw: unknown = JSON.parse(readFileSync(path.join(bundleDir, 'golden_manifest.json'), 'utf8'))
    const golden = parseGoldenManifest(goldenRaw)
    const goldenBuf = toArrayBuffer(readFileSync(path.join(bundleDir, golden.vectors_file)))
    expect(await verifySha256(goldenBuf, golden.sha256)).toBe(true)

    const cpu = new MicroMatteReferenceCpu(bundle)
    const expectedOutH = golden.input_height / expectedScale
    const expectedOutW = golden.input_width / expectedScale

    const f0In = readGoldenTensor(golden, goldenBuf, 'frame0_input')
    const f0 = cpu.forward(f0In, null)
    expect(f0.alphaLogit.h).toBe(expectedOutH)
    expect(f0.alphaLogit.w).toBe(expectedOutW)
    expect(f0.deltaF.h).toBe(expectedOutH)
    expect(f0.deltaF.w).toBe(expectedOutW)
    const f0AlphaDiff = maxAbsDiff(f0.alphaLogit.data, readGoldenTensor(golden, goldenBuf, 'frame0_alpha_logit').data)
    const f0DeltaDiff = maxAbsDiff(f0.deltaF.data, readGoldenTensor(golden, goldenBuf, 'frame0_delta_f').data)
    const f0R1Diff = maxAbsDiff(f0.r1.data, readGoldenTensor(golden, goldenBuf, 'frame0_r1').data)
    const f0R2Diff = maxAbsDiff(f0.r2.data, readGoldenTensor(golden, goldenBuf, 'frame0_r2').data)

    const f1In = readGoldenTensor(golden, goldenBuf, 'frame1_input')
    const f1 = cpu.forward(f1In, { r1: roundTripFp16(f0.r1), r2: roundTripFp16(f0.r2) })
    const f1AlphaDiff = maxAbsDiff(f1.alphaLogit.data, readGoldenTensor(golden, goldenBuf, 'frame1_alpha_logit').data)
    const f1DeltaDiff = maxAbsDiff(f1.deltaF.data, readGoldenTensor(golden, goldenBuf, 'frame1_delta_f').data)
    const f1R1Diff = maxAbsDiff(f1.r1.data, readGoldenTensor(golden, goldenBuf, 'frame1_r1').data)
    const f1R2Diff = maxAbsDiff(f1.r2.data, readGoldenTensor(golden, goldenBuf, 'frame1_r2').data)

    console.info(
      `[MicroMatte-${variant}] maxAbsDiff ` +
        `f0=(alpha:${f0AlphaDiff.toExponential(3)}, delta:${f0DeltaDiff.toExponential(3)}, r1:${f0R1Diff.toExponential(3)}, r2:${f0R2Diff.toExponential(3)}) ` +
        `f1=(alpha:${f1AlphaDiff.toExponential(3)}, delta:${f1DeltaDiff.toExponential(3)}, r1:${f1R1Diff.toExponential(3)}, r2:${f1R2Diff.toExponential(3)})`,
    )

    expect(f0AlphaDiff).toBeLessThan(2e-3)
    expect(f0DeltaDiff).toBeLessThan(2e-3)
    expect(f0R1Diff).toBeLessThan(2e-3)
    expect(f0R2Diff).toBeLessThan(2e-3)
    expect(f1AlphaDiff).toBeLessThan(2e-3)
    expect(f1DeltaDiff).toBeLessThan(2e-3)
    expect(f1R1Diff).toBeLessThan(2e-3)
    expect(f1R2Diff).toBeLessThan(2e-3)
  })
})

describe.runIf(HAS_PYTHON_TOOLCHAIN)('MicroMatte-v2 WebGPU graph safety', () => {
  it('encodes full-res v2 graph with zero aliasing, zero extra submits, zero steady-state allocs, and full disposal', async () => {
    const bundleDir = exportVariantBundle('v2')
    const rawManifest: unknown = JSON.parse(readFileSync(path.join(bundleDir, 'manifest.json'), 'utf8'))
    const manifest = parseModelManifest(rawManifest)
    const weightsBuf = toArrayBuffer(readFileSync(path.join(bundleDir, manifest.weights_file)))
    const bundle = createLoadedModelBundle(manifest, weightsBuf)

    const mock = createMockGpuDevice()
    const provider = new MicroMatteProvider({ bundle })
    await provider.init('webgpu', mock.device)

    const inputTex = mock.device.createTexture({
      size: { width: 96, height: 64 },
      format: 'rgba16float',
      usage: 0x04,
      label: 'input',
    })

    const enc0 = mock.device.createCommandEncoder()
    const out0 = provider.inferWebGPU(enc0, inputTex, true)
    expect(out0).not.toBeNull()
    expect(out0!.width).toBe(96)
    expect(out0!.height).toBe(64)
    expect(mock.getSubmitCount()).toBe(0)

    const allocAfterFrame0 = mock.getAllocCounts()
    const dispatchesFrame0 = mock.dispatches.length
    expect(dispatchesFrame0).toBeGreaterThan(40)

    const enc1 = mock.device.createCommandEncoder()
    const out1 = provider.inferWebGPU(enc1, inputTex, false)
    expect(out1).not.toBeNull()
    expect(out1!.width).toBe(96)
    expect(out1!.height).toBe(64)
    expect(mock.getSubmitCount()).toBe(0)
    expect(mock.getAllocCounts()).toEqual(allocAfterFrame0)
    expect(mock.dispatches.length).toBe(dispatchesFrame0 * 2)

    for (const d of mock.dispatches) {
      const writeSet = new Set(getWriteBindings(d.pipelineLabel))
      const writtenBuffers = new Set<GpuBuffer>()
      const readBuffers = new Set<GpuBuffer>()
      for (const entry of d.bindGroup.entries) {
        if (typeof entry.resource === 'object' && 'buffer' in entry.resource) {
          if (writeSet.has(entry.binding)) {
            expect(writtenBuffers.has(entry.resource.buffer)).toBe(false)
            writtenBuffers.add(entry.resource.buffer)
          } else {
            readBuffers.add(entry.resource.buffer)
          }
        }
      }
      for (const wb of writtenBuffers) {
        expect(readBuffers.has(wb)).toBe(false)
      }
    }

    provider.dispose()
    for (const b of mock.buffers) {
      expect(b.destroyed).toBe(true)
    }
    const providerTextures = mock.textures.filter((t) => t.texture !== inputTex)
    expect(providerTextures.length).toBe(2)
    for (const t of providerTextures) {
      expect(t.destroyed).toBe(true)
    }
  })
})

describe.runIf(HAS_PYTHON_TOOLCHAIN)('MicroMatte-v25 WebGPU and WebGL2 graph safety', () => {
  it('encodes v25 WebGPU graph with dilation=2, zero aliasing, zero extra submits, zero steady-state allocs, and full disposal', async () => {
    const bundleDir = exportVariantBundle('v25')
    const rawManifest: unknown = JSON.parse(readFileSync(path.join(bundleDir, 'manifest.json'), 'utf8'))
    const manifest = parseModelManifest(rawManifest)
    const weightsBuf = toArrayBuffer(readFileSync(path.join(bundleDir, manifest.weights_file)))
    const bundle = createLoadedModelBundle(manifest, weightsBuf)

    const mock = createMockGpuDevice()
    const provider = new MicroMatteProvider({ bundle })
    await provider.init('webgpu', mock.device)

    const inputTex = mock.device.createTexture({
      size: { width: 96, height: 64 },
      format: 'rgba16float',
      usage: 0x04,
      label: 'input',
    })

    const enc0 = mock.device.createCommandEncoder()
    const out0 = provider.inferWebGPU(enc0, inputTex, true)
    expect(out0).not.toBeNull()
    expect(out0!.width).toBe(96)
    expect(out0!.height).toBe(64)
    expect(mock.getSubmitCount()).toBe(0)

    const allocAfterFrame0 = mock.getAllocCounts()
    const dispatchesFrame0 = mock.dispatches.length
    expect(dispatchesFrame0).toBeGreaterThan(45)

    const dilatedDispatches: { inC: number; outC: number; kSize: number; pad: number; dilation: number }[] = []
    for (const d of mock.dispatches) {
      if (d.pipelineLabel !== 'mm-conv2d') continue
      const uEntry = d.bindGroup.entries.find((e) => e.binding === 0)
      if (!uEntry || typeof uEntry.resource !== 'object' || !('buffer' in uEntry.resource)) continue
      const uData = mock.bufferDataMap.get(uEntry.resource.buffer)
      if (!uData || uData[12] <= 1) continue
      dilatedDispatches.push({
        inC: uData[0],
        outC: uData[3],
        kSize: uData[6],
        pad: uData[8],
        dilation: uData[12],
      })
    }
    expect(dilatedDispatches).toEqual([
      { inC: 288, outC: 288, kSize: 5, pad: 4, dilation: 2 },
      { inC: 96, outC: 96, kSize: 3, pad: 2, dilation: 2 },
    ])

    const enc1 = mock.device.createCommandEncoder()
    const out1 = provider.inferWebGPU(enc1, inputTex, false)
    expect(out1).not.toBeNull()
    expect(out1!.width).toBe(96)
    expect(out1!.height).toBe(64)
    expect(mock.getSubmitCount()).toBe(0)
    expect(mock.getAllocCounts()).toEqual(allocAfterFrame0)
    expect(mock.dispatches.length).toBe(dispatchesFrame0 * 2)

    for (const d of mock.dispatches) {
      const writeSet = new Set(getWriteBindings(d.pipelineLabel))
      const writtenBuffers = new Set<GpuBuffer>()
      const readBuffers = new Set<GpuBuffer>()
      for (const entry of d.bindGroup.entries) {
        if (typeof entry.resource === 'object' && 'buffer' in entry.resource) {
          if (writeSet.has(entry.binding)) {
            expect(writtenBuffers.has(entry.resource.buffer)).toBe(false)
            writtenBuffers.add(entry.resource.buffer)
          } else {
            readBuffers.add(entry.resource.buffer)
          }
        }
      }
      for (const wb of writtenBuffers) {
        expect(readBuffers.has(wb)).toBe(false)
      }
    }

    provider.dispose()
    for (const b of mock.buffers) {
      expect(b.destroyed).toBe(true)
    }
    const providerTextures = mock.textures.filter((t) => t.texture !== inputTex)
    expect(providerTextures.length).toBe(2)
    for (const t of providerTextures) {
      expect(t.destroyed).toBe(true)
    }
  })

  it('runs v25 WebGL2 graph with uDilation=2, zero steady-state allocs, and full disposal', async () => {
    const bundleDir = exportVariantBundle('v25')
    const rawManifest: unknown = JSON.parse(readFileSync(path.join(bundleDir, 'manifest.json'), 'utf8'))
    const manifest = parseModelManifest(rawManifest)
    const weightsBuf = toArrayBuffer(readFileSync(path.join(bundleDir, manifest.weights_file)))
    const bundle = createLoadedModelBundle(manifest, weightsBuf)

    const mock = createMockGl2Context()
    const provider = new MicroMatteProvider({ bundle })
    await provider.init('webgl2', mock.gl)

    const inputTex = mock.gl.createTexture() as WebGLTexture
    const out0 = provider.inferWebGL2(mock.gl, inputTex, true)
    expect(out0).not.toBeNull()
    expect(out0!.width).toBe(96)
    expect(out0!.height).toBe(64)

    const allocAfterFrame0 = mock.getAllocCounts()
    const convsFrame0 = mock.convCalls.slice()
    const dilatedConvs = convsFrame0.filter((c) => c.dilation > 1)
    expect(dilatedConvs).toEqual([
      { outC: 288, inC: 288, kernelSize: 5, padding: 4, dilation: 2, groups: 288 },
      { outC: 96, inC: 96, kernelSize: 3, padding: 2, dilation: 2, groups: 96 },
    ])

    const out1 = provider.inferWebGL2(mock.gl, inputTex, false)
    expect(out1).not.toBeNull()
    expect(out1!.width).toBe(96)
    expect(out1!.height).toBe(64)
    expect(mock.getAllocCounts()).toEqual(allocAfterFrame0)
    expect(mock.convCalls.length).toBe(convsFrame0.length * 2)

    provider.dispose()
    for (const tex of mock.textures) {
      if (tex !== inputTex) {
        expect(mock.deletedTextures.has(tex)).toBe(true)
      }
    }
    for (const fbo of mock.fbos) {
      expect(mock.deletedFbos.has(fbo)).toBe(true)
    }
    for (const prog of mock.programs) {
      expect(mock.deletedPrograms.has(prog)).toBe(true)
    }
    for (const vao of mock.vaos) {
      expect(mock.deletedVaos.has(vao)).toBe(true)
    }
    for (const shader of mock.shaders) {
      expect(mock.deletedShaders.has(shader)).toBe(true)
    }
  })
})

function buildSyntheticV3Bundle(inputHeight = 64, inputWidth = 96) {
  let seed = 1337
  const nextRand = (): number => {
    seed = (seed * 1664525 + 1013904223) >>> 0
    return (seed / 0xffffffff) * 2 - 1
  }

  const tensorSpecs: {
    name: string
    dtype: 'float16'
    shape: number[]
    offsetBytes: number
    byteLength: number
  }[] = []
  const chunks: Uint8Array[] = []
  let offset = 0

  const addTensor = (name: string, shape: readonly number[], scale = 0.02): void => {
    let count = 1
    for (const dim of shape) count *= dim
    const f32 = new Float32Array(count)
    for (let i = 0; i < count; i += 1) {
      f32[i] = nextRand() * scale
    }
    const u16 = encodeFloat16Array(f32)
    const bytes = new Uint8Array(u16.buffer.slice(0))
    const aligned = Math.ceil(bytes.byteLength / 4) * 4
    chunks.push(bytes)
    if (aligned > bytes.byteLength) {
      chunks.push(new Uint8Array(aligned - bytes.byteLength))
    }
    tensorSpecs.push({
      name,
      dtype: 'float16',
      shape: [...shape],
      offsetBytes: offset,
      byteLength: bytes.byteLength,
    })
    offset += aligned
  }

  const addConv = (prefix: string, outC: number, inCPerGroup: number, k: number): void => {
    addTensor(`${prefix}.weight`, [outC, inCPerGroup, k, k], 0.05)
    addTensor(`${prefix}.bias`, [outC], 0.01)
  }

  const addMbv3Ir = (
    prefix: string,
    inC: number,
    expC: number,
    outC: number,
    k: number,
    seMidC: number | null,
  ): void => {
    if (expC !== inC) {
      addConv(`${prefix}.expand.conv`, expC, inC, 1)
    }
    addConv(`${prefix}.dw.conv`, expC, 1, k)
    if (seMidC !== null) {
      addConv(`${prefix}.se.fc1`, seMidC, expC, 1)
      addConv(`${prefix}.se.fc2`, expC, seMidC, 1)
    }
    addConv(`${prefix}.proj.conv`, outC, expC, 1)
  }

  addConv('enc0.0.conv', 16, 3, 3)
  addMbv3Ir('enc0.1', 16, 16, 16, 3, null)
  addMbv3Ir('enc1.0', 16, 64, 24, 3, null)
  addMbv3Ir('enc1.1', 24, 72, 24, 3, null)
  addMbv3Ir('enc2.0', 24, 72, 40, 5, 24)
  addMbv3Ir('enc2.1', 40, 120, 40, 5, 32)
  addMbv3Ir('enc2.2', 40, 120, 40, 5, 32)
  addMbv3Ir('enc3.0', 40, 240, 80, 3, null)
  addMbv3Ir('enc3.1', 80, 200, 80, 3, null)
  addMbv3Ir('enc3.2', 80, 184, 80, 3, null)
  addMbv3Ir('enc3.3', 80, 184, 80, 3, null)
  addMbv3Ir('enc3.4', 80, 480, 112, 3, 120)
  addMbv3Ir('enc3.5', 112, 672, 112, 3, 168)
  addMbv3Ir('enc3.6', 112, 672, 160, 5, 168)

  addConv('lraspp.local_pw.conv', 64, 160, 1)
  addConv('lraspp.ctx_dw.conv', 160, 1, 3)
  addConv('lraspp.ctx_pw.conv', 64, 160, 1)
  addConv('lraspp.global_conv', 64, 160, 1)

  addConv('gru1.gates_dw.conv', 128, 1, 3)
  addConv('gru1.gates_pw', 128, 128, 1)
  addConv('gru1.cand_dw.conv', 128, 1, 3)
  addConv('gru1.cand_pw', 64, 128, 1)

  addConv('dec1.fuse_pw.conv', 40, 104, 1)
  addConv('dec1.refine.fused_conv', 40, 40, 3)

  addConv('gru2.gates_dw.conv', 40, 1, 3)
  addConv('gru2.gates_pw', 40, 40, 1)
  addConv('gru2.cand_dw.conv', 40, 1, 3)
  addConv('gru2.cand_pw', 20, 40, 1)

  addConv('dec2.fuse_pw.conv', 24, 64, 1)
  addConv('dec2.refine_dw.conv', 24, 1, 3)
  addConv('dec2.refine_pw.conv', 24, 24, 1)

  addConv('dec3.fuse_pw.conv', 20, 43, 1)
  addConv('dec3.refine_dw.conv', 20, 1, 3)
  addConv('dec3.refine_pw.conv', 20, 20, 1)

  addConv('dec4.fuse_pw.conv', 16, 23, 1)
  addConv('dec4.refine_dw.conv', 16, 1, 3)
  addConv('dec4.refine_pw.conv', 16, 16, 1)

  addConv('head.proj', 4, 16, 1)

  const weightsBytes = new Uint8Array(offset)
  let writePos = 0
  for (const chunk of chunks) {
    weightsBytes.set(chunk, writePos)
    writePos += chunk.byteLength
  }

  const rawManifest = {
    version: 1,
    model: 'micromatte',
    variant: 'v3',
    architecture: {
      enc_channels: [16, 24, 40, 160],
      dec_channels: [64, 40, 24, 20, 16],
      r1_channels: 64,
      r2_channels: 20,
      output_scale: 1,
      input_height: inputHeight,
      input_width: inputWidth,
      alignment_bytes: 4,
    },
    weights_file: 'micromatte-v3.fp16.bin',
    sha256: '0'.repeat(64),
    byte_length: weightsBytes.byteLength,
    tensors: tensorSpecs,
    ops: [
      {
        name: 'enc3.6.dw.conv',
        op: 'conv2d',
        inShape: [1, 672, inputHeight / 16, inputWidth / 16],
        outShape: [1, 672, inputHeight / 16, inputWidth / 16],
        inChannels: 672,
        outChannels: 672,
        kernelSize: [5, 5],
        stride: [1, 1],
        padding: [4, 4],
        dilation: 2,
        groups: 672,
        activation: 'hardswish',
        weight: 'enc3.6.dw.conv.weight',
        bias: 'enc3.6.dw.conv.bias',
      },
      {
        name: 'lraspp.ctx_dw.conv',
        op: 'conv2d',
        inShape: [1, 160, inputHeight / 16, inputWidth / 16],
        outShape: [1, 160, inputHeight / 16, inputWidth / 16],
        inChannels: 160,
        outChannels: 160,
        kernelSize: [3, 3],
        stride: [1, 1],
        padding: [2, 2],
        dilation: 2,
        groups: 160,
        activation: 'relu6',
        weight: 'lraspp.ctx_dw.conv.weight',
        bias: 'lraspp.ctx_dw.conv.bias',
      },
    ],
  }

  return { rawManifest, weightsBuf: weightsBytes.buffer }
}

describe('MicroMatte-v3 manifest, reference CPU, WebGPU, and WebGL2 safety', () => {
  it('parses v3 manifest with output_scale=1 and dilation=2 ops', async () => {
    const { rawManifest, weightsBuf } = buildSyntheticV3Bundle(64, 96)
    const digest = await globalThis.crypto.subtle.digest('SHA-256', weightsBuf)
    rawManifest.sha256 = Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('')

    const manifest = parseModelManifest(rawManifest)
    expect(manifest.variant).toBe('v3')
    expect(manifest.architecture.output_scale).toBe(1)
    expect(await verifySha256(weightsBuf, manifest.sha256)).toBe(true)
    const dilatedOps = (manifest.ops ?? []).filter((op) => (op.dilation ?? 1) > 1)
    expect(dilatedOps.map((op) => ({ name: op.name, dilation: op.dilation }))).toEqual([
      { name: 'enc3.6.dw.conv', dilation: 2 },
      { name: 'lraspp.ctx_dw.conv', dilation: 2 },
    ])
  })

  it('runs v3 CPU reference forward pass across frame0 and recurrent frame1', () => {
    const { rawManifest, weightsBuf } = buildSyntheticV3Bundle(64, 96)
    const bundle = createLoadedModelBundle(parseModelManifest(rawManifest), weightsBuf)
    const cpu = new MicroMatteReferenceCpu(bundle)

    const inputData = new Float32Array(3 * 64 * 96)
    for (let i = 0; i < inputData.length; i += 1) {
      inputData[i] = ((i * 37) % 256) / 255
    }
    const input: Tensor3D = { c: 3, h: 64, w: 96, data: inputData }

    const f0 = cpu.forward(input, null)
    expect([f0.alphaLogit.c, f0.alphaLogit.h, f0.alphaLogit.w]).toEqual([1, 64, 96])
    expect([f0.deltaF.c, f0.deltaF.h, f0.deltaF.w]).toEqual([3, 64, 96])
    expect([f0.r1.c, f0.r1.h, f0.r1.w]).toEqual([64, 4, 6])
    expect([f0.r2.c, f0.r2.h, f0.r2.w]).toEqual([20, 8, 12])
    for (const t of [f0.alphaLogit, f0.deltaF, f0.r1, f0.r2]) {
      for (let i = 0; i < t.data.length; i += 1) {
        expect(Number.isFinite(t.data[i])).toBe(true)
      }
    }
    for (let i = 0; i < f0.deltaF.data.length; i += 1) {
      expect(Math.abs(f0.deltaF.data[i])).toBeLessThanOrEqual(1)
    }

    const f1Recurrent = cpu.forward(input, { r1: f0.r1, r2: f0.r2 })
    expect(maxAbsDiff(f1Recurrent.r1.data, f0.r1.data)).toBeGreaterThan(0)
    expect(maxAbsDiff(f1Recurrent.r2.data, f0.r2.data)).toBeGreaterThan(0)
  })

  it('encodes v3 WebGPU graph with 672ch SE, dilation=2, zero aliasing, zero overflows, zero steady-state allocs, and full disposal', async () => {
    const { rawManifest, weightsBuf } = buildSyntheticV3Bundle(64, 96)
    const bundle = createLoadedModelBundle(parseModelManifest(rawManifest), weightsBuf)

    const mock = createMockGpuDevice()
    const provider = new MicroMatteProvider({ bundle })
    await provider.init('webgpu', mock.device)

    const inputTex = mock.device.createTexture({
      size: { width: 96, height: 64 },
      format: 'rgba16float',
      usage: 0x04,
      label: 'input',
    })

    const enc0 = mock.device.createCommandEncoder()
    const out0 = provider.inferWebGPU(enc0, inputTex, true)
    expect(out0).not.toBeNull()
    expect(out0!.width).toBe(96)
    expect(out0!.height).toBe(64)
    expect(mock.getSubmitCount()).toBe(0)

    const allocAfterFrame0 = mock.getAllocCounts()
    const dispatchesFrame0 = mock.dispatches.length
    expect(dispatchesFrame0).toBeGreaterThan(60)

    const dilatedDispatches: { inC: number; outC: number; kSize: number; pad: number; dilation: number }[] = []
    const se672Dispatches: { ch: number; mid: number; act: number }[] = []
    for (const d of mock.dispatches) {
      const uEntry = d.bindGroup.entries.find((e) => e.binding === 0)
      if (!uEntry || typeof uEntry.resource !== 'object' || !('buffer' in uEntry.resource)) continue
      const uData = mock.bufferDataMap.get(uEntry.resource.buffer)
      if (!uData) continue
      if (d.pipelineLabel === 'mm-conv2d') {
        const outEntry = d.bindGroup.entries.find((e) => e.binding === 5)
        if (outEntry && typeof outEntry.resource === 'object' && 'buffer' in outEntry.resource) {
          const requiredBytes = uData[3] * uData[4] * uData[5] * 4
          expect(outEntry.resource.buffer.size).toBeGreaterThanOrEqual(requiredBytes)
        }
        if (uData[12] > 1) {
          dilatedDispatches.push({
            inC: uData[0],
            outC: uData[3],
            kSize: uData[6],
            pad: uData[8],
            dilation: uData[12],
          })
        }
      }
      if (d.pipelineLabel === 'mm-se-gate' && uData[0] === 672) {
        se672Dispatches.push({ ch: uData[0], mid: uData[1], act: uData[4] })
      }
    }
    expect(dilatedDispatches).toEqual([
      { inC: 672, outC: 672, kSize: 5, pad: 4, dilation: 2 },
      { inC: 160, outC: 160, kSize: 3, pad: 2, dilation: 2 },
    ])
    expect(se672Dispatches).toEqual([
      { ch: 672, mid: 168, act: 3 },
      { ch: 672, mid: 168, act: 3 },
    ])

    const enc1 = mock.device.createCommandEncoder()
    const out1 = provider.inferWebGPU(enc1, inputTex, false)
    expect(out1).not.toBeNull()
    expect(out1!.width).toBe(96)
    expect(out1!.height).toBe(64)
    expect(mock.getSubmitCount()).toBe(0)
    expect(mock.getAllocCounts()).toEqual(allocAfterFrame0)
    expect(mock.dispatches.length).toBe(dispatchesFrame0 * 2)

    for (const d of mock.dispatches) {
      const writeSet = new Set(getWriteBindings(d.pipelineLabel))
      const writtenBuffers = new Set<GpuBuffer>()
      const readBuffers = new Set<GpuBuffer>()
      for (const entry of d.bindGroup.entries) {
        if (typeof entry.resource === 'object' && 'buffer' in entry.resource) {
          if (writeSet.has(entry.binding)) {
            expect(writtenBuffers.has(entry.resource.buffer)).toBe(false)
            writtenBuffers.add(entry.resource.buffer)
          } else {
            readBuffers.add(entry.resource.buffer)
          }
        }
      }
      for (const wb of writtenBuffers) {
        expect(readBuffers.has(wb)).toBe(false)
      }
    }

    provider.dispose()
    for (const b of mock.buffers) {
      expect(b.destroyed).toBe(true)
    }
    const providerTextures = mock.textures.filter((t) => t.texture !== inputTex)
    expect(providerTextures.length).toBe(2)
    for (const t of providerTextures) {
      expect(t.destroyed).toBe(true)
    }
  })

  it('runs v3 WebGL2 graph with 672ch projections, 168ch SE, uDilation=2, zero feedback loops, zero steady-state allocs, and full disposal', async () => {
    const { rawManifest, weightsBuf } = buildSyntheticV3Bundle(64, 96)
    const bundle = createLoadedModelBundle(parseModelManifest(rawManifest), weightsBuf)

    const mock = createMockGl2Context()
    const provider = new MicroMatteProvider({ bundle })
    await provider.init('webgl2', mock.gl)

    const inputTex = mock.gl.createTexture() as WebGLTexture
    const out0 = provider.inferWebGL2(mock.gl, inputTex, true)
    expect(out0).not.toBeNull()
    expect(out0!.width).toBe(96)
    expect(out0!.height).toBe(64)

    const allocAfterFrame0 = mock.getAllocCounts()
    const convsFrame0 = mock.convCalls.slice()
    const dilatedConvs = convsFrame0.filter((c) => c.dilation > 1)
    expect(dilatedConvs).toEqual([
      { outC: 672, inC: 672, kernelSize: 5, padding: 4, dilation: 2, groups: 672 },
      { outC: 160, inC: 160, kernelSize: 3, padding: 2, dilation: 2, groups: 160 },
    ])
    const se672Fc1 = convsFrame0.filter((c) => c.inC === 672 && c.outC === 168)
    const se672Fc2 = convsFrame0.filter((c) => c.inC === 168 && c.outC === 672)
    expect(se672Fc1.length).toBe(2)
    expect(se672Fc2.length).toBe(2)

    const out1 = provider.inferWebGL2(mock.gl, inputTex, false)
    expect(out1).not.toBeNull()
    expect(out1!.width).toBe(96)
    expect(out1!.height).toBe(64)
    expect(mock.getAllocCounts()).toEqual(allocAfterFrame0)
    expect(mock.convCalls.length).toBe(convsFrame0.length * 2)

    provider.dispose()
    for (const tex of mock.textures) {
      if (tex !== inputTex) {
        expect(mock.deletedTextures.has(tex)).toBe(true)
      }
    }
    for (const fbo of mock.fbos) {
      expect(mock.deletedFbos.has(fbo)).toBe(true)
    }
    for (const prog of mock.programs) {
      expect(mock.deletedPrograms.has(prog)).toBe(true)
    }
    for (const vao of mock.vaos) {
      expect(mock.deletedVaos.has(vao)).toBe(true)
    }
    for (const shader of mock.shaders) {
      expect(mock.deletedShaders.has(shader)).toBe(true)
    }
  })

  it('keeps all v3 WebGL2 portrait textures within 4096px mobile GPU limit', async () => {
    const { rawManifest, weightsBuf } = buildSyntheticV3Bundle(192, 320)
    const bundle = createLoadedModelBundle(parseModelManifest(rawManifest), weightsBuf)

    const mock = createMockGl2Context()
    const provider = new MicroMatteProvider({ bundle })
    await provider.init('webgl2', mock.gl)
    expect(mock.requestedExtensions).toContain('EXT_color_buffer_float')
    expect(mock.requestedExtensions).toContain('EXT_color_buffer_half_float')

    const inputTex = mock.gl.createTexture() as WebGLTexture
    for (const [targetW, targetH] of [
      [144, 256],
      [192, 320],
    ] as const) {
      const out = provider.inferWebGL2(mock.gl, inputTex, true, targetW, targetH)
      expect(out).not.toBeNull()
      expect(out!.width).toBe(targetW)
      expect(out!.height).toBe(targetH)
      for (const dims of mock.texDims.values()) {
        expect(dims.width).toBeLessThanOrEqual(4096)
        expect(dims.height).toBeLessThanOrEqual(4096)
      }
    }

    provider.dispose()
  })
})
