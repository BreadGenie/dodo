import {
  computeCoverTransform,
  orientTierConfig,
  resolveBlurRadiusPx,
  TIER_CONFIGS,
} from './adaptive'
import {
  BG_PREPASS_GLSL,
  DUAL_KAWASE_DOWN_GLSL,
  DUAL_KAWASE_UP_GLSL,
  FGF_APPLY_GLSL,
  FGF_BOX4_H_GLSL,
  FGF_BOX4_V_GLSL,
  FGF_BOX_H_GLSL,
  FGF_BOX_V_GLSL,
  FGF_SOLVE_AB_GLSL,
  FGF_STATS_GLSL,
  FINAL_COMPOSITE_GLSL,
  FULLSCREEN_VERT_GLSL,
  INGEST_LINEAR_GLSL,
  ISLAND_GROW_GLSL,
  ISLAND_SEED_GLSL,
  TEMPORAL_STABILIZE_GLSL,
} from './shaders/compositorGlsl'
import {
  BG_PREPASS_WGSL,
  DUAL_KAWASE_DOWN_WGSL,
  DUAL_KAWASE_UP_WGSL,
  FGF_APPLY_WGSL,
  FGF_BOX4_H_WGSL,
  FGF_BOX4_V_WGSL,
  FGF_BOX_H_WGSL,
  FGF_BOX_V_WGSL,
  FGF_SOLVE_AB_WGSL,
  FGF_STATS_WGSL,
  FINAL_COMPOSITE_WGSL,
  INGEST_LINEAR_WGSL,
  ISLAND_GROW_WGSL,
  ISLAND_SEED_WGSL,
  TEMPORAL_STABILIZE_WGSL,
  VOGEL_BOKEH_UPSAMPLE_WGSL,
  VOGEL_BOKEH_WGSL,
} from './shaders/compositorWgsl'
import type {
  CompositorEffectConfig,
  GpuBindGroup,
  GpuBuffer,
  GpuCanvasContext,
  GpuCommandEncoder,
  GpuComputePipeline,
  GpuDevice,
  GpuLike,
  GpuRenderPipeline,
  GpuSampler,
  GpuTexture,
  MatteBackend,
  MatteOutputWebGL2,
  MatteOutputWebGPU,
  MatteProvider,
  PipelineBackend,
  TierConfig,
} from './types'

const GPU_TEXTURE_USAGE_COPY_DST = 0x02
const GPU_TEXTURE_USAGE_TEXTURE_BINDING = 0x04
const GPU_TEXTURE_USAGE_STORAGE_BINDING = 0x08
const GPU_TEXTURE_USAGE_RENDER_ATTACHMENT = 0x10

const GPU_BUFFER_USAGE_MAP_READ = 0x0001
const GPU_BUFFER_USAGE_COPY_SRC = 0x0004
const GPU_BUFFER_USAGE_COPY_DST = 0x0008
const GPU_BUFFER_USAGE_UNIFORM = 0x0040
const GPU_BUFFER_USAGE_STORAGE = 0x0080

const GPU_MAP_MODE_READ = 0x0001

const WORKGROUP_SIZE = 8
const KAWASE_LEVELS = 3
const DEFAULT_FGF_EPS = 2e-3
const DEFAULT_FGF_RADIUS = 2
const ISLAND_W = 84
const ISLAND_H = 48
const ISLAND_GROW_ITERS = 28

function dispatchCount(size: number): number {
  return Math.max(1, Math.ceil(size / WORKGROUP_SIZE))
}

function getNavigatorGpu(): GpuLike | null {
  if (typeof navigator === 'undefined') return null
  const candidate = navigator as Navigator & { gpu?: GpuLike } // SAFETY: W3C WebGPU navigator.gpu is absent from standard TS dom lib
  return candidate.gpu ?? null
}

function isGpuCanvasContext(
  value: GpuCanvasContext | RenderingContext | OffscreenRenderingContext | null,
): value is GpuCanvasContext {
  return value !== null && 'configure' in value && 'getCurrentTexture' in value
}

interface WebGpuContextGetter {
  getContext(contextId: 'webgpu'): GpuCanvasContext | null
}

function getWebGpuCanvasContext(
  canvas: HTMLCanvasElement | OffscreenCanvas,
): GpuCanvasContext | null {
  const getter = canvas as WebGpuContextGetter // SAFETY: W3C WebGPU getContext('webgpu') overload is absent from standard TS dom lib
  const ctx = getter.getContext('webgpu')
  return isGpuCanvasContext(ctx) ? ctx : null
}

function isWebGl2Context(value: GpuDevice | WebGL2RenderingContext): value is WebGL2RenderingContext {
  return 'createVertexArray' in value && 'texStorage2D' in value
}

function getWebGl2Context(
  canvas: HTMLCanvasElement | OffscreenCanvas,
): WebGL2RenderingContext | null {
  const ctx = canvas.getContext('webgl2', {
    alpha: false,
    antialias: false,
    depth: false,
    stencil: false,
    preserveDrawingBuffer: false,
    powerPreference: 'default',
  })
  if (ctx !== null && 'createVertexArray' in ctx && 'texStorage2D' in ctx) {
    return ctx
  }
  return null
}

export interface CompositorInitOptions {
  preferredBackend?: MatteBackend
  initialTier?: TierConfig
}

interface WebGpuTargets {
  width: number
  height: number
  quarterW: number
  quarterH: number
  inferW: number
  inferH: number
  fgfW: number
  fgfH: number
  islandW: number
  islandH: number
  fullLinearPair: [GpuTexture, GpuTexture]
  inferTex: GpuTexture
  fgfGuide: GpuTexture
  lumaPair: [GpuTexture, GpuTexture]
  fgfStatsA: [GpuTexture, GpuTexture, GpuTexture, GpuTexture]
  fgfStatsB: [GpuTexture, GpuTexture, GpuTexture, GpuTexture]
  fgfAb: GpuTexture
  fgfMeanAbH: GpuTexture
  fgfMeanAb: GpuTexture
  alphaHi: GpuTexture
  islandA: GpuTexture
  islandB: GpuTexture
  alphaStablePair: [GpuTexture, GpuTexture]
  bgWeighted: GpuTexture
  bokehQuarter: GpuTexture
  kawaseDown: GpuTexture[]
  kawaseUp: GpuTexture[]
  bgBlurredFull: GpuTexture
  fgfBox4HBindGroup: GpuBindGroup
  fgfBox4VBindGroup: GpuBindGroup
  fgfSolveAbBindGroup: GpuBindGroup
  fgfBoxHBindGroup: GpuBindGroup
  fgfBoxVBindGroup: GpuBindGroup
  fgfApplyBindGroups: [GpuBindGroup, GpuBindGroup]
  islandSeedBindGroup: GpuBindGroup
  islandGrowABBindGroup: GpuBindGroup
  islandGrowBABindGroup: GpuBindGroup
  temporalBindGroups: [GpuBindGroup, GpuBindGroup]
  cachedMatteAlphaTex: GpuTexture | null
  cachedFgfStatsBindGroup: GpuBindGroup | null
  bgPrepassBindGroups: [GpuBindGroup, GpuBindGroup]
  vogelBindGroup: GpuBindGroup
  vogelUpBindGroup: GpuBindGroup
  kawaseDownBindGroups: GpuBindGroup[]
  kawaseUpBindGroups: GpuBindGroup[]
}

interface WebGpuPipelines {
  ingest: GpuComputePipeline
  fgfStats: GpuComputePipeline
  fgfBox4H: GpuComputePipeline
  fgfBox4V: GpuComputePipeline
  fgfBoxH: GpuComputePipeline
  fgfBoxV: GpuComputePipeline
  fgfSolveAb: GpuComputePipeline
  fgfApply: GpuComputePipeline
  islandSeed: GpuComputePipeline
  islandGrow: GpuComputePipeline
  temporalStabilize: GpuComputePipeline
  bgPrepass: GpuComputePipeline
  vogelBokeh: GpuComputePipeline
  vogelUpsample: GpuComputePipeline
  kawaseDown: GpuComputePipeline
  kawaseUp: GpuComputePipeline
  composite: GpuRenderPipeline
}

interface WebGpuBuffers {
  fgfBoxParams: GpuBuffer
  fgfSolveParams: GpuBuffer
  temporalParams: GpuBuffer
  bokehParams: GpuBuffer
  kawaseParams: GpuBuffer
  compositeParams: GpuBuffer
  motionAccum: GpuBuffer
  motionStaging: GpuBuffer
}

interface GlProgramBundle {
  program: WebGLProgram
  uniforms: Map<string, WebGLUniformLocation | null>
}

interface GlFboTarget {
  texture: WebGLTexture
  fbo: WebGLFramebuffer
  width: number
  height: number
}

interface GlMrtFboTarget {
  textures: [WebGLTexture, WebGLTexture, WebGLTexture, WebGLTexture]
  fbo: WebGLFramebuffer
  width: number
  height: number
  complete: boolean
}

interface WebGlTargets {
  width: number
  height: number
  inferW: number
  inferH: number
  fgfW: number
  fgfH: number
  islandW: number
  islandH: number
  fullLinearPair: [GlFboTarget, GlFboTarget]
  fgfStatsA: GlMrtFboTarget
  fgfStatsB: GlMrtFboTarget
  fgfMrtComplete: boolean
  fgfAb: GlFboTarget
  fgfMeanAbH: GlFboTarget
  fgfMeanAb: GlFboTarget
  alphaHi: GlFboTarget
  islandA: GlFboTarget
  islandB: GlFboTarget
  alphaStablePair: [GlFboTarget, GlFboTarget]
  bgWeighted: GlFboTarget
  kawaseDown: GlFboTarget[]
  kawaseUp: GlFboTarget[]
}

interface WebGlPrograms {
  ingest: GlProgramBundle
  fgfStats: GlProgramBundle
  fgfBox4H: GlProgramBundle
  fgfBox4V: GlProgramBundle
  fgfBoxH: GlProgramBundle
  fgfBoxV: GlProgramBundle
  fgfSolveAb: GlProgramBundle
  fgfApply: GlProgramBundle
  islandSeed: GlProgramBundle
  islandGrow: GlProgramBundle
  temporalStabilize: GlProgramBundle
  bgPrepass: GlProgramBundle
  kawaseDown: GlProgramBundle
  kawaseUp: GlProgramBundle
  composite: GlProgramBundle
}

export class PassthroughMatteProvider implements MatteProvider {
  async init(_backend: MatteBackend, _deviceOrGl: GpuDevice | WebGL2RenderingContext): Promise<void> {}

  inferWebGPU(
    _encoder: GpuCommandEncoder,
    _inputTexture: GpuTexture,
    _resetState: boolean,
  ): MatteOutputWebGPU | null {
    return null
  }

  inferWebGL2(
    _gl: WebGL2RenderingContext,
    _inputTexture: WebGLTexture,
    _resetState: boolean,
  ): MatteOutputWebGL2 | null {
    return null
  }

  resetState(): void {}

  dispose(): void {}
}

export class SyntheticMaskProvider implements MatteProvider {
  private readonly maskWidth: number
  private readonly maskHeight: number
  private gpuTexture: GpuTexture | null = null
  private gl: WebGL2RenderingContext | null = null
  private glTexture: WebGLTexture | null = null

  constructor(width = 160, height = 96) {
    this.maskWidth = Math.max(8, width)
    this.maskHeight = Math.max(8, height)
  }

  private buildMaskRgba8(): Uint8Array {
    const data = new Uint8Array(this.maskWidth * this.maskHeight * 4)
    for (let y = 0; y < this.maskHeight; y += 1) {
      const ny = (y + 0.5) / this.maskHeight - 0.54
      for (let x = 0; x < this.maskWidth; x += 1) {
        const nx = (x + 0.5) / this.maskWidth - 0.5
        const headDist = Math.hypot(nx / 0.14, (ny + 0.2) / 0.2)
        const torsoDist = Math.hypot(nx / 0.28, (ny - 0.28) / 0.4)
        const d = Math.min(headDist, torsoDist)
        const alpha = Math.max(0, Math.min(1, 1 - (d - 0.85) / 0.25))
        const byte = Math.round(alpha * 255)
        const idx = (y * this.maskWidth + x) * 4
        data[idx] = byte
        data[idx + 1] = byte
        data[idx + 2] = byte
        data[idx + 3] = 255
      }
    }
    return data
  }

  async init(backend: MatteBackend, deviceOrGl: GpuDevice | WebGL2RenderingContext): Promise<void> {
    this.dispose()
    const pixels = this.buildMaskRgba8()
    if (backend === 'webgpu' && !isWebGl2Context(deviceOrGl)) {
      const tex = deviceOrGl.createTexture({
        size: { width: this.maskWidth, height: this.maskHeight },
        format: 'rgba8unorm',
        usage: GPU_TEXTURE_USAGE_TEXTURE_BINDING | GPU_TEXTURE_USAGE_COPY_DST,
        label: 'synthetic-matte-mask',
      })
      deviceOrGl.queue.writeTexture(
        { texture: tex },
        pixels,
        { bytesPerRow: this.maskWidth * 4, rowsPerImage: this.maskHeight },
        { width: this.maskWidth, height: this.maskHeight },
      )
      this.gpuTexture = tex
      return
    }

    if (!isWebGl2Context(deviceOrGl)) return
    const gl = deviceOrGl
    const tex = gl.createTexture()
    if (!tex) return
    gl.bindTexture(gl.TEXTURE_2D, tex)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      this.maskWidth,
      this.maskHeight,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      pixels,
    )
    this.gl = gl
    this.glTexture = tex
  }

  inferWebGPU(
    _encoder: GpuCommandEncoder,
    _inputTexture: GpuTexture,
    _resetState: boolean,
  ): MatteOutputWebGPU | null {
    if (!this.gpuTexture) return null
    return {
      alphaTexture: this.gpuTexture,
      width: this.maskWidth,
      height: this.maskHeight,
    }
  }

  inferWebGL2(
    _gl: WebGL2RenderingContext,
    _inputTexture: WebGLTexture,
    _resetState: boolean,
  ): MatteOutputWebGL2 | null {
    if (!this.glTexture) return null
    return {
      alphaTexture: this.glTexture,
      width: this.maskWidth,
      height: this.maskHeight,
    }
  }

  resetState(): void {}

  dispose(): void {
    this.gpuTexture?.destroy()
    this.gpuTexture = null
    if (this.gl && this.glTexture) {
      this.gl.deleteTexture(this.glTexture)
    }
    this.gl = null
    this.glTexture = null
  }
}

export class AppleStyleCompositor {
  private activeBackend: PipelineBackend = 'passthrough'
  private tierConfig: TierConfig = TIER_CONFIGS.high
  private canvas: HTMLCanvasElement | OffscreenCanvas | null = null
  private disposed = false
  private contextLost = false
  private lastMotionDelta = 0
  private readonly contextLostListeners = new Set<() => void>()

  private gpuDevice: GpuDevice | null = null
  private gpuContext: GpuCanvasContext | null = null
  private gpuSampler: GpuSampler | null = null
  private gpuPipelines: WebGpuPipelines | null = null
  private gpuBuffers: WebGpuBuffers | null = null
  private gpuTargets: WebGpuTargets | null = null
  private gpuDummyTex: GpuTexture | null = null
  private gpuBgImageTex: GpuTexture | null = null
  private gpuBgImageSize = { width: 0, height: 0 }
  private lumaIndex = 0
  private temporalParity: 0 | 1 = 0
  private hasTemporalHistory = false
  private motionReadbackPending = false

  private gl: WebGL2RenderingContext | null = null
  private glVao: WebGLVertexArrayObject | null = null
  private glPrograms: WebGlPrograms | null = null
  private glTargets: WebGlTargets | null = null
  private glSourceTex: WebGLTexture | null = null
  private glDummyTex: WebGLTexture | null = null
  private glBgImageTex: WebGLTexture | null = null
  private glBgImageSize = { width: 0, height: 0 }
  private glFloatRenderable = false
  private glBoundLostHandler: ((event: Event) => void) | null = null

  private readonly compositeUniformScratch = new Float32Array(12)
  private readonly fgfBoxScratch = new Int32Array([DEFAULT_FGF_RADIUS, 0, 0, 0])
  private readonly fgfSolveScratch = new Float32Array([DEFAULT_FGF_EPS, 0, 0, 0])
  private readonly temporalScratch = new Uint32Array([1, 0, 0, 0])
  private readonly bokehScratch = new Float32Array([10, 0.8, 0, 0])
  private readonly kawaseScratch = new Float32Array([1.5, 0, 0, 0])

  get backend(): PipelineBackend {
    return this.activeBackend
  }

  getDeviceOrGl(): GpuDevice | WebGL2RenderingContext | null {
    if (this.activeBackend === 'webgpu') return this.gpuDevice
    if (this.activeBackend === 'webgl2') return this.gl
    return null
  }

  getLastMotionDelta(): number {
    return this.lastMotionDelta
  }

  isContextLost(): boolean {
    return this.contextLost
  }

  onContextLost(listener: () => void): () => void {
    this.contextLostListeners.add(listener)
    return () => {
      this.contextLostListeners.delete(listener)
    }
  }

  private emitContextLost(): void {
    if (this.contextLost) return
    this.contextLost = true
    for (const listener of this.contextLostListeners) {
      listener()
    }
  }

  async init(
    canvas: HTMLCanvasElement | OffscreenCanvas,
    options: CompositorInitOptions = {},
  ): Promise<PipelineBackend> {
    this.dispose()
    this.disposed = false
    this.contextLost = false
    this.canvas = canvas
    if (options.initialTier) {
      this.tierConfig = options.initialTier
    }

    if (options.preferredBackend !== 'webgl2') {
      const webGpuOk = await this.initWebGPU(canvas)
      if (webGpuOk) {
        this.activeBackend = 'webgpu'
        return 'webgpu'
      }
    }

    const webGlOk = this.initWebGL2(canvas)
    if (webGlOk) {
      this.activeBackend = 'webgl2'
      return 'webgl2'
    }

    this.activeBackend = 'passthrough'
    return 'passthrough'
  }

  setTierConfig(config: TierConfig): void {
    const changed =
      this.tierConfig.inferWidth !== config.inferWidth ||
      this.tierConfig.inferHeight !== config.inferHeight ||
      this.tierConfig.fgfWidth !== config.fgfWidth ||
      this.tierConfig.fgfHeight !== config.fgfHeight
    this.tierConfig = config
    if (!changed) return

    if (this.activeBackend === 'webgpu' && this.gpuTargets) {
      this.destroyWebGpuTargets()
    } else if (this.activeBackend === 'webgl2' && this.glTargets) {
      this.destroyWebGlTargets()
    }
  }

  setBackgroundImage(bitmap: ImageBitmap | null): void {
    if (!bitmap) {
      this.gpuBgImageTex?.destroy()
      this.gpuBgImageTex = null
      this.gpuBgImageSize = { width: 0, height: 0 }
      if (this.gl && this.glBgImageTex) {
        this.gl.deleteTexture(this.glBgImageTex)
      }
      this.glBgImageTex = null
      this.glBgImageSize = { width: 0, height: 0 }
      return
    }

    if (this.activeBackend === 'webgpu' && this.gpuDevice) {
      this.gpuBgImageTex?.destroy()
      const tex = this.gpuDevice.createTexture({
        size: { width: bitmap.width, height: bitmap.height },
        format: 'rgba8unorm',
        usage:
          GPU_TEXTURE_USAGE_TEXTURE_BINDING |
          GPU_TEXTURE_USAGE_COPY_DST |
          GPU_TEXTURE_USAGE_RENDER_ATTACHMENT,
        label: 'virtual-bg-image',
      })
      this.gpuDevice.queue.copyExternalImageToTexture(
        { source: bitmap },
        { texture: tex },
        { width: bitmap.width, height: bitmap.height },
      )
      this.gpuBgImageTex = tex
      this.gpuBgImageSize = { width: bitmap.width, height: bitmap.height }
      return
    }

    if (this.activeBackend === 'webgl2' && this.gl) {
      const gl = this.gl
      if (!this.glBgImageTex) {
        this.glBgImageTex = this.createGlLinearTexture(gl)
      }
      gl.bindTexture(gl.TEXTURE_2D, this.glBgImageTex)
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bitmap)
      this.glBgImageSize = { width: bitmap.width, height: bitmap.height }
    }
  }

  processFrame(
    frame: VideoFrame,
    effect: CompositorEffectConfig,
    matteProvider: MatteProvider,
    resetState = false,
  ): boolean {
    if (this.activeBackend === 'webgpu') {
      return this.processWebGPUFrame(frame, effect, matteProvider, resetState)
    }
    if (this.activeBackend === 'webgl2') {
      return this.processWebGL2Frame(frame, effect, matteProvider, resetState)
    }
    return false
  }

  private async initWebGPU(canvas: HTMLCanvasElement | OffscreenCanvas): Promise<boolean> {
    const gpu = getNavigatorGpu()
    if (!gpu) return false

    const context = getWebGpuCanvasContext(canvas)
    if (!context) return false

    try {
      const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' })
      if (!adapter) return false
      const device = await adapter.requestDevice()
      const format = gpu.getPreferredCanvasFormat()
      context.configure({ device, format, alphaMode: 'opaque' })

      void device.lost.then(() => {
        if (!this.disposed) {
          this.emitContextLost()
        }
      })

      const sampler = device.createSampler({
        magFilter: 'linear',
        minFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
      })

      const dummyTex = device.createTexture({
        size: { width: 1, height: 1 },
        format: 'rgba8unorm',
        usage: GPU_TEXTURE_USAGE_TEXTURE_BINDING | GPU_TEXTURE_USAGE_COPY_DST,
        label: 'dummy-1x1',
      })
      device.queue.writeTexture(
        { texture: dummyTex },
        new Uint8Array([0, 0, 0, 255]),
        { bytesPerRow: 4, rowsPerImage: 1 },
        { width: 1, height: 1 },
      )

      const makeCompute = (code: string, label: string): GpuComputePipeline =>
        device.createComputePipeline({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code, label }), entryPoint: 'main' },
          label,
        })

      const compositeModule = device.createShaderModule({
        code: FINAL_COMPOSITE_WGSL,
        label: 'final-composite',
      })

      this.gpuPipelines = {
        ingest: makeCompute(INGEST_LINEAR_WGSL, 'ingest-linear'),
        fgfStats: makeCompute(FGF_STATS_WGSL, 'fgf-stats'),
        fgfBox4H: makeCompute(FGF_BOX4_H_WGSL, 'fgf-box4-h'),
        fgfBox4V: makeCompute(FGF_BOX4_V_WGSL, 'fgf-box4-v'),
        fgfBoxH: makeCompute(FGF_BOX_H_WGSL, 'fgf-box-h'),
        fgfBoxV: makeCompute(FGF_BOX_V_WGSL, 'fgf-box-v'),
        fgfSolveAb: makeCompute(FGF_SOLVE_AB_WGSL, 'fgf-solve-ab'),
        fgfApply: makeCompute(FGF_APPLY_WGSL, 'fgf-apply'),
        islandSeed: makeCompute(ISLAND_SEED_WGSL, 'island-seed'),
        islandGrow: makeCompute(ISLAND_GROW_WGSL, 'island-grow'),
        temporalStabilize: makeCompute(TEMPORAL_STABILIZE_WGSL, 'temporal-stabilize'),
        bgPrepass: makeCompute(BG_PREPASS_WGSL, 'bg-prepass'),
        vogelBokeh: makeCompute(VOGEL_BOKEH_WGSL, 'vogel-bokeh'),
        vogelUpsample: makeCompute(VOGEL_BOKEH_UPSAMPLE_WGSL, 'vogel-upsample'),
        kawaseDown: makeCompute(DUAL_KAWASE_DOWN_WGSL, 'kawase-down'),
        kawaseUp: makeCompute(DUAL_KAWASE_UP_WGSL, 'kawase-up'),
        composite: device.createRenderPipeline({
          layout: 'auto',
          vertex: { module: compositeModule, entryPoint: 'vs_main' },
          fragment: { module: compositeModule, entryPoint: 'fs_main', targets: [{ format }] },
          primitive: { topology: 'triangle-list' },
          label: 'final-composite',
        }),
      }

      const makeUniform = (bytes: number, label: string): GpuBuffer =>
        device.createBuffer({
          size: bytes,
          usage: GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_COPY_DST,
          label,
        })

      this.gpuBuffers = {
        fgfBoxParams: makeUniform(16, 'fgf-box-params'),
        fgfSolveParams: makeUniform(16, 'fgf-solve-params'),
        temporalParams: makeUniform(16, 'temporal-params'),
        bokehParams: makeUniform(16, 'bokeh-params'),
        kawaseParams: makeUniform(16, 'kawase-params'),
        compositeParams: makeUniform(48, 'composite-params'),
        motionAccum: device.createBuffer({
          size: 8,
          usage: GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST,
          label: 'motion-accum',
        }),
        motionStaging: device.createBuffer({
          size: 8,
          usage: GPU_BUFFER_USAGE_MAP_READ | GPU_BUFFER_USAGE_COPY_DST,
          label: 'motion-staging',
        }),
      }

      device.queue.writeBuffer(this.gpuBuffers.fgfBoxParams, 0, this.fgfBoxScratch)
      device.queue.writeBuffer(this.gpuBuffers.fgfSolveParams, 0, this.fgfSolveScratch)
      device.queue.writeBuffer(this.gpuBuffers.temporalParams, 0, this.temporalScratch)

      this.gpuDevice = device
      this.gpuContext = context
      this.gpuSampler = sampler
      this.gpuDummyTex = dummyTex
      this.motionReadbackPending = false
      return true
    } catch {
      return false
    }
  }

  private ensureWebGpuTargets(width: number, height: number): WebGpuTargets | null {
    if (!this.gpuDevice || !this.gpuPipelines || !this.gpuSampler || !this.gpuBuffers) {
      return null
    }
    const { inferWidth, inferHeight, fgfWidth, fgfHeight } = orientTierConfig(
      this.tierConfig,
      width,
      height,
    )
    const islandW = height > width ? ISLAND_H : ISLAND_W
    const islandH = height > width ? ISLAND_W : ISLAND_H
    if (
      this.gpuTargets &&
      this.gpuTargets.width === width &&
      this.gpuTargets.height === height &&
      this.gpuTargets.inferW === inferWidth &&
      this.gpuTargets.inferH === inferHeight &&
      this.gpuTargets.fgfW === fgfWidth &&
      this.gpuTargets.fgfH === fgfHeight &&
      this.gpuTargets.islandW === islandW &&
      this.gpuTargets.islandH === islandH
    ) {
      return this.gpuTargets
    }

    this.destroyWebGpuTargets()
    const device = this.gpuDevice
    const sampler = this.gpuSampler
    const pipelines = this.gpuPipelines
    const usage =
      GPU_TEXTURE_USAGE_TEXTURE_BINDING |
      GPU_TEXTURE_USAGE_STORAGE_BINDING |
      GPU_TEXTURE_USAGE_COPY_DST

    const makeTex = (w: number, h: number, label: string): GpuTexture =>
      device.createTexture({
        size: { width: Math.max(1, w), height: Math.max(1, h) },
        format: 'rgba16float',
        usage,
        label,
      })

    const quarterW = Math.max(1, Math.ceil(width / 4))
    const quarterH = Math.max(1, Math.ceil(height / 4))

    const fullLinearPair: [GpuTexture, GpuTexture] = [
      makeTex(width, height, 'full-linear-0'),
      makeTex(width, height, 'full-linear-1'),
    ]
    const inferTex = makeTex(inferWidth, inferHeight, 'infer-input')
    const fgfGuide = makeTex(fgfWidth, fgfHeight, 'fgf-guide')
    const lumaPair: [GpuTexture, GpuTexture] = [
      makeTex(inferWidth, inferHeight, 'luma-0'),
      makeTex(inferWidth, inferHeight, 'luma-1'),
    ]
    const fgfStatsA: [GpuTexture, GpuTexture, GpuTexture, GpuTexture] = [
      makeTex(fgfWidth, fgfHeight, 'fgf-stats-a-0'),
      makeTex(fgfWidth, fgfHeight, 'fgf-stats-a-1'),
      makeTex(fgfWidth, fgfHeight, 'fgf-stats-a-2'),
      makeTex(fgfWidth, fgfHeight, 'fgf-stats-a-3'),
    ]
    const fgfStatsB: [GpuTexture, GpuTexture, GpuTexture, GpuTexture] = [
      makeTex(fgfWidth, fgfHeight, 'fgf-stats-b-0'),
      makeTex(fgfWidth, fgfHeight, 'fgf-stats-b-1'),
      makeTex(fgfWidth, fgfHeight, 'fgf-stats-b-2'),
      makeTex(fgfWidth, fgfHeight, 'fgf-stats-b-3'),
    ]
    const fgfAb = makeTex(fgfWidth, fgfHeight, 'fgf-ab')
    const fgfMeanAbH = makeTex(fgfWidth, fgfHeight, 'fgf-mean-ab-h')
    const fgfMeanAb = makeTex(fgfWidth, fgfHeight, 'fgf-mean-ab')
    const alphaHi = makeTex(width, height, 'alpha-hi')
    const islandA = makeTex(islandW, islandH, 'island-a')
    const islandB = makeTex(islandW, islandH, 'island-b')
    const alphaStablePair: [GpuTexture, GpuTexture] = [
      makeTex(width, height, 'alpha-stable-0'),
      makeTex(width, height, 'alpha-stable-1'),
    ]
    const bgWeighted = makeTex(width, height, 'bg-weighted')
    const bokehQuarter = makeTex(quarterW, quarterH, 'bokeh-quarter')
    const bgBlurredFull = makeTex(width, height, 'bg-blurred-full')

    const kawaseDown: GpuTexture[] = []
    const kawaseUp: GpuTexture[] = []
    for (let i = 0; i < KAWASE_LEVELS; i += 1) {
      const scale = 1 << (i + 1)
      kawaseDown.push(makeTex(Math.max(1, Math.ceil(width / scale)), Math.max(1, Math.ceil(height / scale)), `kawase-d-${i}`))
    }
    for (let i = 0; i < KAWASE_LEVELS - 1; i += 1) {
      const scale = 1 << (KAWASE_LEVELS - 1 - i)
      kawaseUp.push(makeTex(Math.max(1, Math.ceil(width / scale)), Math.max(1, Math.ceil(height / scale)), `kawase-u-${i}`))
    }

    const fgfBox4HBindGroup = device.createBindGroup({
      layout: pipelines.fgfBox4H.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.gpuBuffers.fgfBoxParams } },
        { binding: 1, resource: fgfStatsA[0].createView() },
        { binding: 2, resource: fgfStatsA[1].createView() },
        { binding: 3, resource: fgfStatsA[2].createView() },
        { binding: 4, resource: fgfStatsA[3].createView() },
        { binding: 5, resource: fgfStatsB[0].createView() },
        { binding: 6, resource: fgfStatsB[1].createView() },
        { binding: 7, resource: fgfStatsB[2].createView() },
        { binding: 8, resource: fgfStatsB[3].createView() },
      ],
    })

    const fgfBox4VBindGroup = device.createBindGroup({
      layout: pipelines.fgfBox4V.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.gpuBuffers.fgfBoxParams } },
        { binding: 1, resource: fgfStatsB[0].createView() },
        { binding: 2, resource: fgfStatsB[1].createView() },
        { binding: 3, resource: fgfStatsB[2].createView() },
        { binding: 4, resource: fgfStatsB[3].createView() },
        { binding: 5, resource: fgfStatsA[0].createView() },
        { binding: 6, resource: fgfStatsA[1].createView() },
        { binding: 7, resource: fgfStatsA[2].createView() },
        { binding: 8, resource: fgfStatsA[3].createView() },
      ],
    })

    const fgfSolveAbBindGroup = device.createBindGroup({
      layout: pipelines.fgfSolveAb.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.gpuBuffers.fgfSolveParams } },
        { binding: 1, resource: fgfStatsA[0].createView() },
        { binding: 2, resource: fgfStatsA[1].createView() },
        { binding: 3, resource: fgfStatsA[2].createView() },
        { binding: 4, resource: fgfStatsA[3].createView() },
        { binding: 5, resource: fgfAb.createView() },
      ],
    })

    const fgfBoxHBindGroup = device.createBindGroup({
      layout: pipelines.fgfBoxH.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.gpuBuffers.fgfBoxParams } },
        { binding: 1, resource: fgfAb.createView() },
        { binding: 2, resource: fgfMeanAbH.createView() },
      ],
    })

    const fgfBoxVBindGroup = device.createBindGroup({
      layout: pipelines.fgfBoxV.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.gpuBuffers.fgfBoxParams } },
        { binding: 1, resource: fgfMeanAbH.createView() },
        { binding: 2, resource: fgfMeanAb.createView() },
      ],
    })

    const fgfApplyBindGroups: [GpuBindGroup, GpuBindGroup] = [0, 1].map((p) =>
      device.createBindGroup({
        layout: pipelines.fgfApply.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: fullLinearPair[p].createView() },
          { binding: 1, resource: fgfMeanAb.createView() },
          { binding: 2, resource: sampler },
          { binding: 3, resource: alphaHi.createView() },
        ],
      }),
    ) as [GpuBindGroup, GpuBindGroup]

    const islandSeedBindGroup = device.createBindGroup({
      layout: pipelines.islandSeed.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: alphaHi.createView() },
        { binding: 1, resource: sampler },
        { binding: 2, resource: islandA.createView() },
      ],
    })

    const islandGrowABBindGroup = device.createBindGroup({
      layout: pipelines.islandGrow.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: islandA.createView() },
        { binding: 1, resource: islandB.createView() },
      ],
    })

    const islandGrowBABindGroup = device.createBindGroup({
      layout: pipelines.islandGrow.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: islandB.createView() },
        { binding: 1, resource: islandA.createView() },
      ],
    })

    const temporalBindGroups: [GpuBindGroup, GpuBindGroup] = [0, 1].map((p) => {
      const prev = p === 0 ? 1 : 0
      return device.createBindGroup({
        layout: pipelines.temporalStabilize.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.gpuBuffers!.temporalParams } },
          { binding: 1, resource: alphaHi.createView() },
          { binding: 2, resource: islandA.createView() },
          { binding: 3, resource: sampler },
          { binding: 4, resource: fullLinearPair[p].createView() },
          { binding: 5, resource: fullLinearPair[prev].createView() },
          { binding: 6, resource: alphaStablePair[prev].createView() },
          { binding: 7, resource: alphaStablePair[p].createView() },
        ],
      })
    }) as [GpuBindGroup, GpuBindGroup]

    const bgPrepassBindGroups: [GpuBindGroup, GpuBindGroup] = [0, 1].map((p) =>
      device.createBindGroup({
        layout: pipelines.bgPrepass.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: fullLinearPair[p].createView() },
          { binding: 1, resource: alphaStablePair[p].createView() },
          { binding: 2, resource: sampler },
          { binding: 3, resource: bgWeighted.createView() },
        ],
      }),
    ) as [GpuBindGroup, GpuBindGroup]

    const vogelBindGroup = device.createBindGroup({
      layout: pipelines.vogelBokeh.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.gpuBuffers.bokehParams } },
        { binding: 1, resource: bgWeighted.createView() },
        { binding: 2, resource: sampler },
        { binding: 3, resource: bokehQuarter.createView() },
      ],
    })

    const vogelUpBindGroup = device.createBindGroup({
      layout: pipelines.vogelUpsample.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: bokehQuarter.createView() },
        { binding: 1, resource: sampler },
        { binding: 2, resource: bgBlurredFull.createView() },
      ],
    })

    const kawaseDownBindGroups: GpuBindGroup[] = kawaseDown.map((dst, i) => {
      const src = i === 0 ? bgWeighted : kawaseDown[i - 1]
      return device.createBindGroup({
        layout: pipelines.kawaseDown.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.gpuBuffers!.kawaseParams } },
          { binding: 1, resource: src.createView() },
          { binding: 2, resource: sampler },
          { binding: 3, resource: dst.createView() },
        ],
      })
    })

    const kawaseUpBindGroups: GpuBindGroup[] = []
    for (let i = 0; i < KAWASE_LEVELS; i += 1) {
      const src = i === 0 ? kawaseDown[KAWASE_LEVELS - 1] : kawaseUp[i - 1]
      const dst = i === KAWASE_LEVELS - 1 ? bgBlurredFull : kawaseUp[i]
      kawaseUpBindGroups.push(
        device.createBindGroup({
          layout: pipelines.kawaseUp.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.gpuBuffers.kawaseParams } },
            { binding: 1, resource: src.createView() },
            { binding: 2, resource: sampler },
            { binding: 3, resource: dst.createView() },
          ],
        }),
      )
    }

    this.gpuTargets = {
      width,
      height,
      quarterW,
      quarterH,
      inferW: inferWidth,
      inferH: inferHeight,
      fgfW: fgfWidth,
      fgfH: fgfHeight,
      islandW,
      islandH,
      fullLinearPair,
      inferTex,
      fgfGuide,
      lumaPair,
      fgfStatsA,
      fgfStatsB,
      fgfAb,
      fgfMeanAbH,
      fgfMeanAb,
      alphaHi,
      islandA,
      islandB,
      alphaStablePair,
      bgWeighted,
      bokehQuarter,
      kawaseDown,
      kawaseUp,
      bgBlurredFull,
      fgfBox4HBindGroup,
      fgfBox4VBindGroup,
      fgfSolveAbBindGroup,
      fgfBoxHBindGroup,
      fgfBoxVBindGroup,
      fgfApplyBindGroups,
      islandSeedBindGroup,
      islandGrowABBindGroup,
      islandGrowBABindGroup,
      temporalBindGroups,
      cachedMatteAlphaTex: null,
      cachedFgfStatsBindGroup: null,
      bgPrepassBindGroups,
      vogelBindGroup,
      vogelUpBindGroup,
      kawaseDownBindGroups,
      kawaseUpBindGroups,
    }
    return this.gpuTargets
  }

  processWebGPUFrame(
    videoFrame: VideoFrame,
    effect: CompositorEffectConfig,
    matteProvider: MatteProvider,
    resetState = false,
  ): boolean {
    if (
      this.disposed ||
      this.contextLost ||
      !this.gpuDevice ||
      !this.gpuContext ||
      !this.gpuPipelines ||
      !this.gpuBuffers ||
      !this.gpuSampler ||
      !this.gpuDummyTex ||
      !this.canvas
    ) {
      return false
    }

    const width = videoFrame.displayWidth || videoFrame.codedWidth
    const height = videoFrame.displayHeight || videoFrame.codedHeight
    if (width <= 0 || height <= 0) return false

    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width
      this.canvas.height = height
    }

    const targets = this.ensureWebGpuTargets(width, height)
    if (!targets) return false

    const parity: 0 | 1 = this.temporalParity
    const prevParity: 0 | 1 = parity === 0 ? 1 : 0
    if (resetState || effect.mode === 'none') {
      this.hasTemporalHistory = false
    }
    const resetHistory = resetState || !this.hasTemporalHistory

    const device = this.gpuDevice
    const pipelines = this.gpuPipelines
    const buffers = this.gpuBuffers
    const sampler = this.gpuSampler
    const encoder = device.createCommandEncoder({ label: 'meet-compositor' })

    encoder.clearBuffer(buffers.motionAccum, 0, 8)

    const prevLuma = targets.lumaPair[this.lumaIndex]
    const currLuma = targets.lumaPair[1 - this.lumaIndex]
    this.lumaIndex = 1 - this.lumaIndex

    const externalTex = device.importExternalTexture({ source: videoFrame })
    const ingestBindGroup = device.createBindGroup({
      layout: pipelines.ingest.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: externalTex },
        { binding: 1, resource: sampler },
        { binding: 2, resource: targets.fullLinearPair[parity].createView() },
        { binding: 3, resource: targets.inferTex.createView() },
        { binding: 4, resource: targets.fgfGuide.createView() },
        { binding: 5, resource: prevLuma.createView() },
        { binding: 6, resource: currLuma.createView() },
        { binding: 7, resource: { buffer: buffers.motionAccum } },
      ],
    })

    const ingestPass = encoder.beginComputePass()
    ingestPass.setPipeline(pipelines.ingest)
    ingestPass.setBindGroup(0, ingestBindGroup)
    ingestPass.dispatchWorkgroups(
      dispatchCount(Math.max(width, targets.fgfW, targets.inferW)),
      dispatchCount(Math.max(height, targets.fgfH, targets.inferH)),
    )
    ingestPass.end()

    const matte =
      effect.mode === 'none'
        ? null
        : matteProvider.inferWebGPU(encoder, targets.inferTex, resetState)

    if (matte && effect.mode !== 'none') {
      if (
        targets.cachedMatteAlphaTex !== matte.alphaTexture ||
        targets.cachedFgfStatsBindGroup === null
      ) {
        targets.cachedMatteAlphaTex = matte.alphaTexture
        targets.cachedFgfStatsBindGroup = device.createBindGroup({
          layout: pipelines.fgfStats.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: targets.fgfGuide.createView() },
            { binding: 1, resource: matte.alphaTexture.createView() },
            { binding: 2, resource: sampler },
            { binding: 3, resource: targets.fgfStatsA[0].createView() },
            { binding: 4, resource: targets.fgfStatsA[1].createView() },
            { binding: 5, resource: targets.fgfStatsA[2].createView() },
            { binding: 6, resource: targets.fgfStatsA[3].createView() },
          ],
        })
      }

      const fgfPass = encoder.beginComputePass()
      fgfPass.setPipeline(pipelines.fgfStats)
      fgfPass.setBindGroup(0, targets.cachedFgfStatsBindGroup)
      fgfPass.dispatchWorkgroups(dispatchCount(targets.fgfW), dispatchCount(targets.fgfH))

      fgfPass.setPipeline(pipelines.fgfBox4H)
      fgfPass.setBindGroup(0, targets.fgfBox4HBindGroup)
      fgfPass.dispatchWorkgroups(dispatchCount(targets.fgfW), dispatchCount(targets.fgfH))

      fgfPass.setPipeline(pipelines.fgfBox4V)
      fgfPass.setBindGroup(0, targets.fgfBox4VBindGroup)
      fgfPass.dispatchWorkgroups(dispatchCount(targets.fgfW), dispatchCount(targets.fgfH))

      fgfPass.setPipeline(pipelines.fgfSolveAb)
      fgfPass.setBindGroup(0, targets.fgfSolveAbBindGroup)
      fgfPass.dispatchWorkgroups(dispatchCount(targets.fgfW), dispatchCount(targets.fgfH))

      fgfPass.setPipeline(pipelines.fgfBoxH)
      fgfPass.setBindGroup(0, targets.fgfBoxHBindGroup)
      fgfPass.dispatchWorkgroups(dispatchCount(targets.fgfW), dispatchCount(targets.fgfH))

      fgfPass.setPipeline(pipelines.fgfBoxV)
      fgfPass.setBindGroup(0, targets.fgfBoxVBindGroup)
      fgfPass.dispatchWorkgroups(dispatchCount(targets.fgfW), dispatchCount(targets.fgfH))

      fgfPass.setPipeline(pipelines.fgfApply)
      fgfPass.setBindGroup(0, targets.fgfApplyBindGroups[parity])
      fgfPass.dispatchWorkgroups(dispatchCount(width), dispatchCount(height))

      this.temporalScratch[0] = resetHistory ? 1 : 0
      device.queue.writeBuffer(buffers.temporalParams, 0, this.temporalScratch)

      fgfPass.setPipeline(pipelines.islandSeed)
      fgfPass.setBindGroup(0, targets.islandSeedBindGroup)
      fgfPass.dispatchWorkgroups(dispatchCount(targets.islandW), dispatchCount(targets.islandH))

      fgfPass.setPipeline(pipelines.islandGrow)
      for (let i = 0; i < ISLAND_GROW_ITERS; i += 1) {
        fgfPass.setBindGroup(
          0,
          i % 2 === 0 ? targets.islandGrowABBindGroup : targets.islandGrowBABindGroup,
        )
        fgfPass.dispatchWorkgroups(dispatchCount(targets.islandW), dispatchCount(targets.islandH))
      }

      fgfPass.setPipeline(pipelines.temporalStabilize)
      fgfPass.setBindGroup(0, targets.temporalBindGroups[parity])
      fgfPass.dispatchWorkgroups(dispatchCount(width), dispatchCount(height))

      fgfPass.setPipeline(pipelines.bgPrepass)
      fgfPass.setBindGroup(0, targets.bgPrepassBindGroups[parity])
      fgfPass.dispatchWorkgroups(dispatchCount(width), dispatchCount(height))
      fgfPass.end()

      const radiusPx = resolveBlurRadiusPx(effect)
      const blurPass = encoder.beginComputePass()
      if (this.tierConfig.blurMode === 'vogel-bokeh') {
        this.bokehScratch[0] = Math.max(2, radiusPx * 0.5)
        this.bokehScratch[1] = effect.bokehHighlightBoost
        device.queue.writeBuffer(buffers.bokehParams, 0, this.bokehScratch)

        blurPass.setPipeline(pipelines.vogelBokeh)
        blurPass.setBindGroup(0, targets.vogelBindGroup)
        blurPass.dispatchWorkgroups(dispatchCount(targets.quarterW), dispatchCount(targets.quarterH))

        blurPass.setPipeline(pipelines.vogelUpsample)
        blurPass.setBindGroup(0, targets.vogelUpBindGroup)
        blurPass.dispatchWorkgroups(dispatchCount(width), dispatchCount(height))
      } else {
        this.kawaseScratch[0] = Math.max(0.75, radiusPx * 0.15)
        device.queue.writeBuffer(buffers.kawaseParams, 0, this.kawaseScratch)

        blurPass.setPipeline(pipelines.kawaseDown)
        for (let i = 0; i < targets.kawaseDown.length; i += 1) {
          blurPass.setBindGroup(0, targets.kawaseDownBindGroups[i])
          blurPass.dispatchWorkgroups(
            dispatchCount(targets.kawaseDown[i].width),
            dispatchCount(targets.kawaseDown[i].height),
          )
        }
        blurPass.setPipeline(pipelines.kawaseUp)
        for (let i = 0; i < targets.kawaseUpBindGroups.length; i += 1) {
          const dstW =
            i === targets.kawaseUpBindGroups.length - 1 ? width : targets.kawaseUp[i].width
          const dstH =
            i === targets.kawaseUpBindGroups.length - 1 ? height : targets.kawaseUp[i].height
          blurPass.setBindGroup(0, targets.kawaseUpBindGroups[i])
          blurPass.dispatchWorkgroups(dispatchCount(dstW), dispatchCount(dstH))
        }
      }
      blurPass.end()
    }

    const modeCode = !matte || effect.mode === 'none' ? 0 : effect.mode === 'blur' ? 1 : 2
    const hasBgImage = this.gpuBgImageTex !== null && modeCode === 2
    const cover = hasBgImage
      ? computeCoverTransform(this.gpuBgImageSize.width, this.gpuBgImageSize.height, width, height)
      : { scaleX: 1, scaleY: 1, offsetX: 0, offsetY: 0 }

    this.compositeUniformScratch[0] = modeCode
    this.compositeUniformScratch[1] = effect.edgeWrapStrength
    this.compositeUniformScratch[2] = effect.ditherEnabled ? 1 : 0
    this.compositeUniformScratch[3] = matte?.deltaFgTexture ? 1 : 0
    this.compositeUniformScratch[4] = cover.scaleX
    this.compositeUniformScratch[5] = cover.scaleY
    this.compositeUniformScratch[6] = cover.offsetX
    this.compositeUniformScratch[7] = cover.offsetY
    this.compositeUniformScratch[8] = hasBgImage ? 1 : 0
    this.compositeUniformScratch[9] = 0
    this.compositeUniformScratch[10] = 0
    this.compositeUniformScratch[11] = 0
    device.queue.writeBuffer(buffers.compositeParams, 0, this.compositeUniformScratch)

    const compositeBindGroup = device.createBindGroup({
      layout: pipelines.composite.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: buffers.compositeParams } },
        { binding: 1, resource: targets.fullLinearPair[parity].createView() },
        { binding: 2, resource: targets.alphaStablePair[parity].createView() },
        { binding: 3, resource: targets.bgBlurredFull.createView() },
        { binding: 4, resource: (this.gpuBgImageTex ?? this.gpuDummyTex).createView() },
        { binding: 5, resource: (matte?.deltaFgTexture ?? this.gpuDummyTex).createView() },
        { binding: 6, resource: sampler },
      ],
    })

    const renderPass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.gpuContext.getCurrentTexture().createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
      ],
    })
    renderPass.setPipeline(pipelines.composite)
    renderPass.setBindGroup(0, compositeBindGroup)
    renderPass.draw(3)
    renderPass.end()

    const shouldReadMotion = !this.motionReadbackPending && buffers.motionStaging.mapState === 'unmapped'
    if (shouldReadMotion) {
      encoder.copyBufferToBuffer(buffers.motionAccum, 0, buffers.motionStaging, 0, 8)
    }

    device.queue.submit([encoder.finish()])

    if (shouldReadMotion) {
      this.motionReadbackPending = true
      const staging = buffers.motionStaging
      void staging
        .mapAsync(GPU_MAP_MODE_READ)
        .then(() => {
          if (this.disposed || staging.mapState !== 'mapped') return
          const values = new Uint32Array(staging.getMappedRange(0, 8))
          const sumQ = values[0]
          const count = values[1]
          staging.unmap()
          if (count > 0) {
            this.lastMotionDelta = sumQ / (count * 1024)
          }
        })
        .catch(() => {
          if (staging.mapState === 'mapped') {
            staging.unmap()
          }
        })
        .finally(() => {
          this.motionReadbackPending = false
        })
    }

    if (matte && effect.mode !== 'none') {
      this.temporalParity = prevParity
      this.hasTemporalHistory = true
    } else {
      this.hasTemporalHistory = false
    }

    return true
  }

  private compileGlShader(gl: WebGL2RenderingContext, kind: number, source: string): WebGLShader | null {
    const shader = gl.createShader(kind)
    if (!shader) return null
    gl.shaderSource(shader, source)
    gl.compileShader(shader)
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      console.error('AppleStyleCompositor GLSL compile error:', gl.getShaderInfoLog(shader))
      gl.deleteShader(shader)
      return null
    }
    return shader
  }

  private linkGlProgram(
    gl: WebGL2RenderingContext,
    vertShader: WebGLShader,
    fragSource: string,
    uniformNames: readonly string[],
  ): GlProgramBundle | null {
    const fragShader = this.compileGlShader(gl, gl.FRAGMENT_SHADER, fragSource)
    if (!fragShader) return null
    const program = gl.createProgram()
    if (!program) {
      gl.deleteShader(fragShader)
      return null
    }
    gl.attachShader(program, vertShader)
    gl.attachShader(program, fragShader)
    gl.linkProgram(program)
    gl.deleteShader(fragShader)
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      console.error('AppleStyleCompositor GLSL link error:', gl.getProgramInfoLog(program))
      gl.deleteProgram(program)
      return null
    }
    const uniforms = new Map<string, WebGLUniformLocation | null>()
    for (const name of uniformNames) {
      uniforms.set(name, gl.getUniformLocation(program, name))
    }
    return { program, uniforms }
  }

  private createGlLinearTexture(gl: WebGL2RenderingContext): WebGLTexture {
    const tex = gl.createTexture()
    if (!tex) {
      throw new Error('Failed to allocate WebGL2 texture')
    }
    gl.bindTexture(gl.TEXTURE_2D, tex)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
    return tex
  }

  private createGlFboTarget(gl: WebGL2RenderingContext, width: number, height: number): GlFboTarget {
    const safeW = Math.max(1, width)
    const safeH = Math.max(1, height)
    const texture = this.createGlLinearTexture(gl)
    if (this.glFloatRenderable) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, safeW, safeH, 0, gl.RGBA, gl.HALF_FLOAT, null)
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, safeW, safeH, 0, gl.RGBA, gl.UNSIGNED_BYTE, null)
    }
    const fbo = gl.createFramebuffer()
    if (!fbo) {
      gl.deleteTexture(texture)
      throw new Error('Failed to allocate WebGL2 framebuffer')
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0)
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    return { texture, fbo, width: safeW, height: safeH }
  }

  private createGlMrtFboTarget(
    gl: WebGL2RenderingContext,
    width: number,
    height: number,
  ): GlMrtFboTarget {
    const safeW = Math.max(1, width)
    const safeH = Math.max(1, height)
    const fbo = gl.createFramebuffer()
    if (!fbo) {
      throw new Error('Failed to allocate WebGL2 MRT framebuffer')
    }
    const attachments = [
      gl.COLOR_ATTACHMENT0,
      gl.COLOR_ATTACHMENT1,
      gl.COLOR_ATTACHMENT2,
      gl.COLOR_ATTACHMENT3,
    ]
    const created: WebGLTexture[] = []
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo)
    try {
      for (let i = 0; i < 4; i += 1) {
        const texture = this.createGlLinearTexture(gl)
        created.push(texture)
        if (this.glFloatRenderable) {
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, safeW, safeH, 0, gl.RGBA, gl.HALF_FLOAT, null)
        } else {
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, safeW, safeH, 0, gl.RGBA, gl.UNSIGNED_BYTE, null)
        }
        gl.framebufferTexture2D(gl.FRAMEBUFFER, attachments[i], gl.TEXTURE_2D, texture, 0)
      }
      gl.drawBuffers(attachments)
      const complete =
        typeof gl.checkFramebufferStatus === 'function'
          ? gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE
          : true
      gl.bindFramebuffer(gl.FRAMEBUFFER, null)
      return {
        textures: [created[0], created[1], created[2], created[3]],
        fbo,
        width: safeW,
        height: safeH,
        complete,
      }
    } catch (error) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null)
      for (const tex of created) {
        gl.deleteTexture(tex)
      }
      gl.deleteFramebuffer(fbo)
      throw error
    }
  }

  private initWebGL2(canvas: HTMLCanvasElement | OffscreenCanvas): boolean {
    const gl = getWebGl2Context(canvas)
    if (!gl) return false

    const lostHandler = (event: Event): void => {
      event.preventDefault()
      this.emitContextLost()
    }
    canvas.addEventListener('webglcontextlost', lostHandler)
    this.glBoundLostHandler = lostHandler

    const hasFloatBuf = gl.getExtension('EXT_color_buffer_float') !== null
    const hasHalfFloatBuf = gl.getExtension('EXT_color_buffer_half_float') !== null
    this.glFloatRenderable = hasFloatBuf || hasHalfFloatBuf

    const vertShader = this.compileGlShader(gl, gl.VERTEX_SHADER, FULLSCREEN_VERT_GLSL)
    if (!vertShader) return false

    const ingest = this.linkGlProgram(gl, vertShader, INGEST_LINEAR_GLSL, ['uSourceTex', 'uFlipY'])
    const fgfStats = this.linkGlProgram(gl, vertShader, FGF_STATS_GLSL, [
      'uGuideTex',
      'uCoarseAlphaTex',
    ])
    const fgfBox4H = this.linkGlProgram(gl, vertShader, FGF_BOX4_H_GLSL, [
      'uSrc0Tex',
      'uSrc1Tex',
      'uSrc2Tex',
      'uSrc3Tex',
      'uRadius',
    ])
    const fgfBox4V = this.linkGlProgram(gl, vertShader, FGF_BOX4_V_GLSL, [
      'uSrc0Tex',
      'uSrc1Tex',
      'uSrc2Tex',
      'uSrc3Tex',
      'uRadius',
    ])
    const fgfBoxH = this.linkGlProgram(gl, vertShader, FGF_BOX_H_GLSL, ['uSrcTex', 'uRadius'])
    const fgfBoxV = this.linkGlProgram(gl, vertShader, FGF_BOX_V_GLSL, ['uSrcTex', 'uRadius'])
    const fgfSolveAb = this.linkGlProgram(gl, vertShader, FGF_SOLVE_AB_GLSL, [
      'uMeanIpTex',
      'uMeanIProdTex',
      'uMeanIIaTex',
      'uMeanIIbTex',
      'uEps',
    ])
    const fgfApply = this.linkGlProgram(gl, vertShader, FGF_APPLY_GLSL, [
      'uFullLinearTex',
      'uMeanAbTex',
    ])
    const islandSeed = this.linkGlProgram(gl, vertShader, ISLAND_SEED_GLSL, [
      'uAlphaHiTex',
      'uGridDims',
    ])
    const islandGrow = this.linkGlProgram(gl, vertShader, ISLAND_GROW_GLSL, ['uSrcTex'])
    const temporalStabilize = this.linkGlProgram(gl, vertShader, TEMPORAL_STABILIZE_GLSL, [
      'uAlphaHiTex',
      'uIslandTex',
      'uCurrLinearTex',
      'uPrevLinearTex',
      'uPrevAlphaStableTex',
      'uResetHistory',
    ])
    const bgPrepass = this.linkGlProgram(gl, vertShader, BG_PREPASS_GLSL, [
      'uFullLinearTex',
      'uAlphaHiTex',
    ])
    const kawaseDown = this.linkGlProgram(gl, vertShader, DUAL_KAWASE_DOWN_GLSL, [
      'uSrcTex',
      'uHalfPixel',
    ])
    const kawaseUp = this.linkGlProgram(gl, vertShader, DUAL_KAWASE_UP_GLSL, [
      'uSrcTex',
      'uHalfPixel',
    ])
    const composite = this.linkGlProgram(gl, vertShader, FINAL_COMPOSITE_GLSL, [
      'uFullLinearTex',
      'uAlphaHiTex',
      'uBgBlurredTex',
      'uBgImageTex',
      'uDeltaFgTex',
      'uEffectMode',
      'uEdgeWrapStrength',
      'uDitherEnabled',
      'uHasDeltaFg',
      'uHasBgImage',
      'uCoverScaleOffset',
    ])

    gl.deleteShader(vertShader)
    if (
      !ingest ||
      !fgfStats ||
      !fgfBox4H ||
      !fgfBox4V ||
      !fgfBoxH ||
      !fgfBoxV ||
      !fgfSolveAb ||
      !fgfApply ||
      !islandSeed ||
      !islandGrow ||
      !temporalStabilize ||
      !bgPrepass ||
      !kawaseDown ||
      !kawaseUp ||
      !composite
    ) {
      return false
    }

    const dummyTex = this.createGlLinearTexture(gl)
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      1,
      1,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      new Uint8Array([0, 0, 0, 255]),
    )

    this.gl = gl
    this.glVao = gl.createVertexArray()
    this.glSourceTex = this.createGlLinearTexture(gl)
    this.glDummyTex = dummyTex
    this.glPrograms = {
      ingest,
      fgfStats,
      fgfBox4H,
      fgfBox4V,
      fgfBoxH,
      fgfBoxV,
      fgfSolveAb,
      fgfApply,
      islandSeed,
      islandGrow,
      temporalStabilize,
      bgPrepass,
      kawaseDown,
      kawaseUp,
      composite,
    }
    return true
  }

  private ensureWebGlTargets(width: number, height: number): WebGlTargets | null {
    if (!this.gl) return null
    const { inferWidth, inferHeight, fgfWidth, fgfHeight } = orientTierConfig(
      this.tierConfig,
      width,
      height,
    )
    const islandW = height > width ? ISLAND_H : ISLAND_W
    const islandH = height > width ? ISLAND_W : ISLAND_H
    if (
      this.glTargets &&
      this.glTargets.width === width &&
      this.glTargets.height === height &&
      this.glTargets.inferW === inferWidth &&
      this.glTargets.inferH === inferHeight &&
      this.glTargets.fgfW === fgfWidth &&
      this.glTargets.fgfH === fgfHeight &&
      this.glTargets.islandW === islandW &&
      this.glTargets.islandH === islandH
    ) {
      return this.glTargets
    }

    this.destroyWebGlTargets()
    const gl = this.gl
    const kawaseDown: GlFboTarget[] = []
    const kawaseUp: GlFboTarget[] = []
    for (let i = 0; i < KAWASE_LEVELS; i += 1) {
      const scale = 1 << (i + 1)
      kawaseDown.push(this.createGlFboTarget(gl, Math.ceil(width / scale), Math.ceil(height / scale)))
    }
    for (let i = 0; i < KAWASE_LEVELS; i += 1) {
      const scale = i === KAWASE_LEVELS - 1 ? 1 : 1 << (KAWASE_LEVELS - 1 - i)
      kawaseUp.push(this.createGlFboTarget(gl, Math.ceil(width / scale), Math.ceil(height / scale)))
    }

    const fgfStatsA = this.createGlMrtFboTarget(gl, fgfWidth, fgfHeight)
    const fgfStatsB = this.createGlMrtFboTarget(gl, fgfWidth, fgfHeight)

    this.glTargets = {
      width,
      height,
      inferW: inferWidth,
      inferH: inferHeight,
      fgfW: fgfWidth,
      fgfH: fgfHeight,
      islandW,
      islandH,
      fullLinearPair: [this.createGlFboTarget(gl, width, height), this.createGlFboTarget(gl, width, height)],
      fgfStatsA,
      fgfStatsB,
      fgfMrtComplete: fgfStatsA.complete && fgfStatsB.complete,
      fgfAb: this.createGlFboTarget(gl, fgfWidth, fgfHeight),
      fgfMeanAbH: this.createGlFboTarget(gl, fgfWidth, fgfHeight),
      fgfMeanAb: this.createGlFboTarget(gl, fgfWidth, fgfHeight),
      alphaHi: this.createGlFboTarget(gl, width, height),
      islandA: this.createGlFboTarget(gl, islandW, islandH),
      islandB: this.createGlFboTarget(gl, islandW, islandH),
      alphaStablePair: [this.createGlFboTarget(gl, width, height), this.createGlFboTarget(gl, width, height)],
      bgWeighted: this.createGlFboTarget(gl, width, height),
      kawaseDown,
      kawaseUp,
    }
    return this.glTargets
  }

  private bindGlTexture(gl: WebGL2RenderingContext, unit: number, texture: WebGLTexture): void {
    gl.activeTexture(gl.TEXTURE0 + unit)
    gl.bindTexture(gl.TEXTURE_2D, texture)
  }

  private drawGlPass(
    gl: WebGL2RenderingContext,
    target: GlFboTarget | GlMrtFboTarget | null,
    viewportW: number,
    viewportH: number,
  ): void {
    gl.bindFramebuffer(gl.FRAMEBUFFER, target ? target.fbo : null)
    gl.viewport(0, 0, viewportW, viewportH)
    gl.drawArrays(gl.TRIANGLES, 0, 3)
  }

  processWebGL2Frame(
    source: TexImageSource | VideoFrame,
    effect: CompositorEffectConfig,
    matteProvider: MatteProvider,
    resetState = false,
  ): boolean {
    if (
      this.disposed ||
      this.contextLost ||
      !this.gl ||
      !this.glPrograms ||
      !this.glSourceTex ||
      !this.glDummyTex ||
      !this.canvas
    ) {
      return false
    }

    const width =
      source instanceof VideoFrame
        ? source.displayWidth || source.codedWidth
        : 'videoWidth' in source && Number(source.videoWidth) > 0
          ? Number(source.videoWidth)
          : 'width' in source
            ? Number(source.width)
            : 0
    const height =
      source instanceof VideoFrame
        ? source.displayHeight || source.codedHeight
        : 'videoHeight' in source && Number(source.videoHeight) > 0
          ? Number(source.videoHeight)
          : 'height' in source
            ? Number(source.height)
            : 0
    if (width <= 0 || height <= 0) return false

    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width
      this.canvas.height = height
    }

    const targets = this.ensureWebGlTargets(width, height)
    if (!targets) return false

    const parity: 0 | 1 = this.temporalParity
    const prevParity: 0 | 1 = parity === 0 ? 1 : 0
    if (resetState || effect.mode === 'none') {
      this.hasTemporalHistory = false
    }
    const resetHistory = resetState || !this.hasTemporalHistory

    const gl = this.gl
    const p = this.glPrograms
    gl.bindVertexArray(this.glVao)

    this.bindGlTexture(gl, 0, this.glSourceTex)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source)

    gl.useProgram(p.ingest.program)
    gl.uniform1i(p.ingest.uniforms.get('uSourceTex') ?? null, 0)
    gl.uniform1f(p.ingest.uniforms.get('uFlipY') ?? null, 1.0)
    this.drawGlPass(gl, targets.fullLinearPair[parity], width, height)

    const matte =
      effect.mode === 'none'
        ? null
        : matteProvider.inferWebGL2(
            gl,
            targets.fullLinearPair[parity].texture,
            resetState,
            targets.inferW,
            targets.inferH,
          )
    gl.bindVertexArray(this.glVao)

    let alphaHiTex: WebGLTexture = targets.alphaHi.texture
    if (matte && effect.mode !== 'none') {
      if (this.glFloatRenderable && targets.fgfMrtComplete) {
        gl.useProgram(p.fgfStats.program)
        this.bindGlTexture(gl, 0, targets.fullLinearPair[parity].texture)
        this.bindGlTexture(gl, 1, matte.alphaTexture)
        gl.uniform1i(p.fgfStats.uniforms.get('uGuideTex') ?? null, 0)
        gl.uniform1i(p.fgfStats.uniforms.get('uCoarseAlphaTex') ?? null, 1)
        this.drawGlPass(gl, targets.fgfStatsA, targets.fgfW, targets.fgfH)

        gl.useProgram(p.fgfBox4H.program)
        this.bindGlTexture(gl, 0, targets.fgfStatsA.textures[0])
        this.bindGlTexture(gl, 1, targets.fgfStatsA.textures[1])
        this.bindGlTexture(gl, 2, targets.fgfStatsA.textures[2])
        this.bindGlTexture(gl, 3, targets.fgfStatsA.textures[3])
        gl.uniform1i(p.fgfBox4H.uniforms.get('uSrc0Tex') ?? null, 0)
        gl.uniform1i(p.fgfBox4H.uniforms.get('uSrc1Tex') ?? null, 1)
        gl.uniform1i(p.fgfBox4H.uniforms.get('uSrc2Tex') ?? null, 2)
        gl.uniform1i(p.fgfBox4H.uniforms.get('uSrc3Tex') ?? null, 3)
        gl.uniform1i(p.fgfBox4H.uniforms.get('uRadius') ?? null, DEFAULT_FGF_RADIUS)
        this.drawGlPass(gl, targets.fgfStatsB, targets.fgfW, targets.fgfH)

        gl.useProgram(p.fgfBox4V.program)
        this.bindGlTexture(gl, 0, targets.fgfStatsB.textures[0])
        this.bindGlTexture(gl, 1, targets.fgfStatsB.textures[1])
        this.bindGlTexture(gl, 2, targets.fgfStatsB.textures[2])
        this.bindGlTexture(gl, 3, targets.fgfStatsB.textures[3])
        gl.uniform1i(p.fgfBox4V.uniforms.get('uSrc0Tex') ?? null, 0)
        gl.uniform1i(p.fgfBox4V.uniforms.get('uSrc1Tex') ?? null, 1)
        gl.uniform1i(p.fgfBox4V.uniforms.get('uSrc2Tex') ?? null, 2)
        gl.uniform1i(p.fgfBox4V.uniforms.get('uSrc3Tex') ?? null, 3)
        gl.uniform1i(p.fgfBox4V.uniforms.get('uRadius') ?? null, DEFAULT_FGF_RADIUS)
        this.drawGlPass(gl, targets.fgfStatsA, targets.fgfW, targets.fgfH)

        gl.useProgram(p.fgfSolveAb.program)
        this.bindGlTexture(gl, 0, targets.fgfStatsA.textures[0])
        this.bindGlTexture(gl, 1, targets.fgfStatsA.textures[1])
        this.bindGlTexture(gl, 2, targets.fgfStatsA.textures[2])
        this.bindGlTexture(gl, 3, targets.fgfStatsA.textures[3])
        gl.uniform1i(p.fgfSolveAb.uniforms.get('uMeanIpTex') ?? null, 0)
        gl.uniform1i(p.fgfSolveAb.uniforms.get('uMeanIProdTex') ?? null, 1)
        gl.uniform1i(p.fgfSolveAb.uniforms.get('uMeanIIaTex') ?? null, 2)
        gl.uniform1i(p.fgfSolveAb.uniforms.get('uMeanIIbTex') ?? null, 3)
        gl.uniform1f(p.fgfSolveAb.uniforms.get('uEps') ?? null, DEFAULT_FGF_EPS)
        this.drawGlPass(gl, targets.fgfAb, targets.fgfW, targets.fgfH)

        gl.useProgram(p.fgfBoxH.program)
        this.bindGlTexture(gl, 0, targets.fgfAb.texture)
        gl.uniform1i(p.fgfBoxH.uniforms.get('uSrcTex') ?? null, 0)
        gl.uniform1i(p.fgfBoxH.uniforms.get('uRadius') ?? null, DEFAULT_FGF_RADIUS)
        this.drawGlPass(gl, targets.fgfMeanAbH, targets.fgfW, targets.fgfH)

        gl.useProgram(p.fgfBoxV.program)
        this.bindGlTexture(gl, 0, targets.fgfMeanAbH.texture)
        gl.uniform1i(p.fgfBoxV.uniforms.get('uSrcTex') ?? null, 0)
        gl.uniform1i(p.fgfBoxV.uniforms.get('uRadius') ?? null, DEFAULT_FGF_RADIUS)
        this.drawGlPass(gl, targets.fgfMeanAb, targets.fgfW, targets.fgfH)

        gl.useProgram(p.fgfApply.program)
        this.bindGlTexture(gl, 0, targets.fullLinearPair[parity].texture)
        this.bindGlTexture(gl, 1, targets.fgfMeanAb.texture)
        gl.uniform1i(p.fgfApply.uniforms.get('uFullLinearTex') ?? null, 0)
        gl.uniform1i(p.fgfApply.uniforms.get('uMeanAbTex') ?? null, 1)
        this.drawGlPass(gl, targets.alphaHi, width, height)
      } else {
        alphaHiTex = matte.alphaTexture
      }

      gl.useProgram(p.islandSeed.program)
      this.bindGlTexture(gl, 0, alphaHiTex)
      gl.uniform1i(p.islandSeed.uniforms.get('uAlphaHiTex') ?? null, 0)
      gl.uniform2f(p.islandSeed.uniforms.get('uGridDims') ?? null, targets.islandW, targets.islandH)
      this.drawGlPass(gl, targets.islandA, targets.islandW, targets.islandH)

      gl.useProgram(p.islandGrow.program)
      gl.uniform1i(p.islandGrow.uniforms.get('uSrcTex') ?? null, 0)
      for (let i = 0; i < ISLAND_GROW_ITERS; i += 1) {
        const src = i % 2 === 0 ? targets.islandA : targets.islandB
        const dst = i % 2 === 0 ? targets.islandB : targets.islandA
        this.bindGlTexture(gl, 0, src.texture)
        this.drawGlPass(gl, dst, targets.islandW, targets.islandH)
      }

      gl.useProgram(p.temporalStabilize.program)
      this.bindGlTexture(gl, 0, alphaHiTex)
      this.bindGlTexture(gl, 1, targets.islandA.texture)
      this.bindGlTexture(gl, 2, targets.fullLinearPair[parity].texture)
      this.bindGlTexture(gl, 3, targets.fullLinearPair[prevParity].texture)
      this.bindGlTexture(gl, 4, targets.alphaStablePair[prevParity].texture)
      gl.uniform1i(p.temporalStabilize.uniforms.get('uAlphaHiTex') ?? null, 0)
      gl.uniform1i(p.temporalStabilize.uniforms.get('uIslandTex') ?? null, 1)
      gl.uniform1i(p.temporalStabilize.uniforms.get('uCurrLinearTex') ?? null, 2)
      gl.uniform1i(p.temporalStabilize.uniforms.get('uPrevLinearTex') ?? null, 3)
      gl.uniform1i(p.temporalStabilize.uniforms.get('uPrevAlphaStableTex') ?? null, 4)
      gl.uniform1i(p.temporalStabilize.uniforms.get('uResetHistory') ?? null, resetHistory ? 1 : 0)
      this.drawGlPass(gl, targets.alphaStablePair[parity], width, height)

      gl.useProgram(p.bgPrepass.program)
      this.bindGlTexture(gl, 0, targets.fullLinearPair[parity].texture)
      this.bindGlTexture(gl, 1, targets.alphaStablePair[parity].texture)
      gl.uniform1i(p.bgPrepass.uniforms.get('uFullLinearTex') ?? null, 0)
      gl.uniform1i(p.bgPrepass.uniforms.get('uAlphaHiTex') ?? null, 1)
      this.drawGlPass(gl, targets.bgWeighted, width, height)

      const radiusScale = Math.max(0.75, resolveBlurRadiusPx(effect) * 0.15)
      gl.useProgram(p.kawaseDown.program)
      gl.uniform1i(p.kawaseDown.uniforms.get('uSrcTex') ?? null, 0)
      for (let i = 0; i < targets.kawaseDown.length; i += 1) {
        const src = i === 0 ? targets.bgWeighted : targets.kawaseDown[i - 1]
        const dst = targets.kawaseDown[i]
        this.bindGlTexture(gl, 0, src.texture)
        gl.uniform2f(
          p.kawaseDown.uniforms.get('uHalfPixel') ?? null,
          (0.5 / src.width) * radiusScale,
          (0.5 / src.height) * radiusScale,
        )
        this.drawGlPass(gl, dst, dst.width, dst.height)
      }

      gl.useProgram(p.kawaseUp.program)
      gl.uniform1i(p.kawaseUp.uniforms.get('uSrcTex') ?? null, 0)
      for (let i = 0; i < targets.kawaseUp.length; i += 1) {
        const src = i === 0 ? targets.kawaseDown[targets.kawaseDown.length - 1] : targets.kawaseUp[i - 1]
        const dst = targets.kawaseUp[i]
        this.bindGlTexture(gl, 0, src.texture)
        gl.uniform2f(
          p.kawaseUp.uniforms.get('uHalfPixel') ?? null,
          (0.5 / src.width) * radiusScale,
          (0.5 / src.height) * radiusScale,
        )
        this.drawGlPass(gl, dst, dst.width, dst.height)
      }
    }

    const modeCode = !matte || effect.mode === 'none' ? 0 : effect.mode === 'blur' ? 1 : 2
    const hasBgImage = this.glBgImageTex !== null && modeCode === 2
    const cover = hasBgImage
      ? computeCoverTransform(this.glBgImageSize.width, this.glBgImageSize.height, width, height)
      : { scaleX: 1, scaleY: 1, offsetX: 0, offsetY: 0 }

    gl.useProgram(p.composite.program)
    this.bindGlTexture(gl, 0, targets.fullLinearPair[parity].texture)
    this.bindGlTexture(gl, 1, targets.alphaStablePair[parity].texture)
    this.bindGlTexture(gl, 2, targets.kawaseUp[targets.kawaseUp.length - 1].texture)
    this.bindGlTexture(gl, 3, this.glBgImageTex ?? this.glDummyTex)
    this.bindGlTexture(gl, 4, matte?.deltaFgTexture ?? this.glDummyTex)
    gl.uniform1i(p.composite.uniforms.get('uFullLinearTex') ?? null, 0)
    gl.uniform1i(p.composite.uniforms.get('uAlphaHiTex') ?? null, 1)
    gl.uniform1i(p.composite.uniforms.get('uBgBlurredTex') ?? null, 2)
    gl.uniform1i(p.composite.uniforms.get('uBgImageTex') ?? null, 3)
    gl.uniform1i(p.composite.uniforms.get('uDeltaFgTex') ?? null, 4)
    gl.uniform1i(p.composite.uniforms.get('uEffectMode') ?? null, modeCode)
    gl.uniform1f(p.composite.uniforms.get('uEdgeWrapStrength') ?? null, effect.edgeWrapStrength)
    gl.uniform1f(p.composite.uniforms.get('uDitherEnabled') ?? null, effect.ditherEnabled ? 1 : 0)
    gl.uniform1f(p.composite.uniforms.get('uHasDeltaFg') ?? null, matte?.deltaFgTexture ? 1 : 0)
    gl.uniform1f(p.composite.uniforms.get('uHasBgImage') ?? null, hasBgImage ? 1 : 0)
    gl.uniform4f(
      p.composite.uniforms.get('uCoverScaleOffset') ?? null,
      cover.scaleX,
      cover.scaleY,
      cover.offsetX,
      cover.offsetY,
    )
    this.drawGlPass(gl, null, width, height)
    gl.bindVertexArray(null)

    if (matte && effect.mode !== 'none') {
      this.temporalParity = prevParity
      this.hasTemporalHistory = true
    } else {
      this.hasTemporalHistory = false
    }
    return true
  }

  private destroyWebGpuTargets(): void {
    const t = this.gpuTargets
    if (!t) return
    t.fullLinearPair[0].destroy()
    t.fullLinearPair[1].destroy()
    t.inferTex.destroy()
    t.fgfGuide.destroy()
    t.lumaPair[0].destroy()
    t.lumaPair[1].destroy()
    for (const tex of t.fgfStatsA) tex.destroy()
    for (const tex of t.fgfStatsB) tex.destroy()
    t.fgfAb.destroy()
    t.fgfMeanAbH.destroy()
    t.fgfMeanAb.destroy()
    t.alphaHi.destroy()
    t.islandA.destroy()
    t.islandB.destroy()
    t.alphaStablePair[0].destroy()
    t.alphaStablePair[1].destroy()
    t.bgWeighted.destroy()
    t.bokehQuarter.destroy()
    t.bgBlurredFull.destroy()
    for (const tex of t.kawaseDown) tex.destroy()
    for (const tex of t.kawaseUp) tex.destroy()
    t.cachedMatteAlphaTex = null
    t.cachedFgfStatsBindGroup = null
    this.gpuTargets = null
    this.temporalParity = 0
    this.hasTemporalHistory = false
  }

  private destroyWebGlTargets(): void {
    const gl = this.gl
    const t = this.glTargets
    if (!gl || !t) return
    const drop = (target: GlFboTarget): void => {
      gl.deleteFramebuffer(target.fbo)
      gl.deleteTexture(target.texture)
    }
    const dropMrt = (target: GlMrtFboTarget): void => {
      gl.deleteFramebuffer(target.fbo)
      for (const tex of target.textures) {
        gl.deleteTexture(tex)
      }
    }
    drop(t.fullLinearPair[0])
    drop(t.fullLinearPair[1])
    dropMrt(t.fgfStatsA)
    dropMrt(t.fgfStatsB)
    drop(t.fgfAb)
    drop(t.fgfMeanAbH)
    drop(t.fgfMeanAb)
    drop(t.alphaHi)
    drop(t.islandA)
    drop(t.islandB)
    drop(t.alphaStablePair[0])
    drop(t.alphaStablePair[1])
    drop(t.bgWeighted)
    for (const target of t.kawaseDown) drop(target)
    for (const target of t.kawaseUp) drop(target)
    this.glTargets = null
    this.temporalParity = 0
    this.hasTemporalHistory = false
  }

  dispose(): void {
    this.disposed = true
    this.destroyWebGpuTargets()
    this.gpuBgImageTex?.destroy()
    this.gpuBgImageTex = null
    this.gpuDummyTex?.destroy()
    this.gpuDummyTex = null
    if (this.gpuBuffers) {
      this.gpuBuffers.fgfBoxParams.destroy()
      this.gpuBuffers.fgfSolveParams.destroy()
      this.gpuBuffers.temporalParams.destroy()
      this.gpuBuffers.bokehParams.destroy()
      this.gpuBuffers.kawaseParams.destroy()
      this.gpuBuffers.compositeParams.destroy()
      this.gpuBuffers.motionAccum.destroy()
      this.gpuBuffers.motionStaging.destroy()
      this.gpuBuffers = null
    }
    this.gpuContext?.unconfigure()
    this.gpuContext = null
    this.gpuDevice?.destroy()
    this.gpuDevice = null
    this.gpuPipelines = null
    this.gpuSampler = null

    if (this.canvas && this.glBoundLostHandler) {
      this.canvas.removeEventListener('webglcontextlost', this.glBoundLostHandler)
    }
    this.glBoundLostHandler = null

    this.destroyWebGlTargets()
    if (this.gl) {
      if (this.glSourceTex) this.gl.deleteTexture(this.glSourceTex)
      if (this.glDummyTex) this.gl.deleteTexture(this.glDummyTex)
      if (this.glBgImageTex) this.gl.deleteTexture(this.glBgImageTex)
      if (this.glVao) this.gl.deleteVertexArray(this.glVao)
      if (this.glPrograms) {
        this.gl.deleteProgram(this.glPrograms.ingest.program)
        this.gl.deleteProgram(this.glPrograms.fgfStats.program)
        this.gl.deleteProgram(this.glPrograms.fgfBox4H.program)
        this.gl.deleteProgram(this.glPrograms.fgfBox4V.program)
        this.gl.deleteProgram(this.glPrograms.fgfBoxH.program)
        this.gl.deleteProgram(this.glPrograms.fgfBoxV.program)
        this.gl.deleteProgram(this.glPrograms.fgfSolveAb.program)
        this.gl.deleteProgram(this.glPrograms.fgfApply.program)
        this.gl.deleteProgram(this.glPrograms.islandSeed.program)
        this.gl.deleteProgram(this.glPrograms.islandGrow.program)
        this.gl.deleteProgram(this.glPrograms.temporalStabilize.program)
        this.gl.deleteProgram(this.glPrograms.bgPrepass.program)
        this.gl.deleteProgram(this.glPrograms.kawaseDown.program)
        this.gl.deleteProgram(this.glPrograms.kawaseUp.program)
        this.gl.deleteProgram(this.glPrograms.composite.program)
      }
    }
    this.gl = null
    this.glVao = null
    this.glSourceTex = null
    this.glDummyTex = null
    this.glBgImageTex = null
    this.glPrograms = null
    this.canvas = null
    this.activeBackend = 'passthrough'
    this.temporalParity = 0
    this.hasTemporalHistory = false
  }
}
