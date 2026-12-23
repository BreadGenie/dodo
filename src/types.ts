export type EffectMode = 'none' | 'blur' | 'image'

export type BlurPreset = 'slight' | 'high'

export type PerformanceTier = 'high' | 'balanced' | 'eco'

export type BlurMode = 'vogel-bokeh' | 'dual-kawase'

export type PipelineBackend = 'webgpu' | 'webgl2' | 'passthrough'

export type MatteBackend = 'webgpu' | 'webgl2'

export type TransportKind = 'worker-breakout' | 'rvfc-canvas'

export interface TierConfig {
  tier: PerformanceTier
  inferWidth: number
  inferHeight: number
  fgfWidth: number
  fgfHeight: number
  blurMode: BlurMode
  baseInferFps: 15 | 30
}

export interface CompositorEffectConfig {
  mode: EffectMode
  blurIntensity: BlurPreset | number
  blurRadius?: number
  backgroundImageUrl: string | null
  edgeWrapStrength: number
  bokehHighlightBoost: number
  ditherEnabled: boolean
}

export interface CoverTransform {
  scaleX: number
  scaleY: number
  offsetX: number
  offsetY: number
}

export interface ModelUrls {
  readonly manifestUrl: string
  readonly weightsUrl: string
}

export type ModelSource = string | ModelUrls

export interface ModelTensorSpec {
  name: string
  dtype: 'float16' | 'float32' | 'int8' | 'uint8'
  shape: readonly number[]
  offsetBytes: number
  byteLength: number
}

export interface ModelArchitectureSpec {
  enc_channels: readonly number[]
  dec_channels: readonly number[]
  r1_channels: number
  r2_channels: number
  output_scale?: number
  input_height: number
  input_width: number
  alignment_bytes: number
}

export interface ModelOpSpec {
  name: string
  op: 'conv2d'
  inShape: readonly number[]
  outShape: readonly number[]
  inChannels: number
  outChannels: number
  kernelSize: readonly [number, number]
  stride: readonly [number, number]
  padding: readonly [number, number]
  dilation?: number
  groups: number
  activation: 'none' | 'relu' | 'relu6' | 'hardswish'
  weight: string
  bias: string | null
}

export interface ModelManifest {
  version: 1
  model: 'micromatte'
  variant: 's' | 'm' | 'v2' | 'v25' | 'v3'
  architecture: ModelArchitectureSpec
  weights_file: string
  sha256: string
  byte_length: number
  fuse_max_abs_diff?: number
  tensors: readonly ModelTensorSpec[]
  ops?: readonly ModelOpSpec[]
}

export interface GpuErrorLike {
  message: string
}

export interface GpuDeviceLostInfoLike {
  reason: string
  message: string
}

export interface GpuTextureView {
  readonly label?: string
}

export interface GpuExternalTexture {
  readonly label?: string
}

export interface GpuTexture {
  readonly width: number
  readonly height: number
  createView(): GpuTextureView
  destroy(): void
}

export interface GpuBuffer {
  readonly size: number
  readonly mapState: 'unmapped' | 'pending' | 'mapped'
  mapAsync(mode: number): Promise<void>
  getMappedRange(offset?: number, size?: number): ArrayBuffer
  unmap(): void
  destroy(): void
}

export interface GpuSampler {
  readonly label?: string
}

export interface GpuShaderModule {
  readonly label?: string
}

export interface GpuBindGroupLayout {
  readonly label?: string
}

export interface GpuBindGroup {
  readonly label?: string
}

export interface GpuPipelineLayout {
  readonly label?: string
}

export interface GpuComputePipeline {
  getBindGroupLayout(index: number): GpuBindGroupLayout
}

export interface GpuRenderPipeline {
  getBindGroupLayout(index: number): GpuBindGroupLayout
}

export interface GpuCommandBuffer {
  readonly label?: string
}

export interface GpuComputePassEncoder {
  setPipeline(pipeline: GpuComputePipeline): void
  setBindGroup(index: number, bindGroup: GpuBindGroup): void
  dispatchWorkgroups(workgroupCountX: number, workgroupCountY?: number, workgroupCountZ?: number): void
  end(): void
}

export interface GpuRenderPassColorAttachment {
  view: GpuTextureView
  clearValue?: { r: number; g: number; b: number; a: number }
  loadOp: 'load' | 'clear'
  storeOp: 'store' | 'discard'
}

export interface GpuRenderPassEncoder {
  setPipeline(pipeline: GpuRenderPipeline): void
  setBindGroup(index: number, bindGroup: GpuBindGroup): void
  draw(vertexCount: number, instanceCount?: number, firstVertex?: number, firstInstance?: number): void
  end(): void
}

export interface GpuCommandEncoder {
  beginComputePass(): GpuComputePassEncoder
  beginRenderPass(descriptor: { colorAttachments: readonly GpuRenderPassColorAttachment[] }): GpuRenderPassEncoder
  copyBufferToBuffer(
    source: GpuBuffer,
    sourceOffset: number,
    destination: GpuBuffer,
    destinationOffset: number,
    size: number,
  ): void
  clearBuffer(buffer: GpuBuffer, offset?: number, size?: number): void
  finish(): GpuCommandBuffer
}

export interface GpuQueue {
  submit(commandBuffers: readonly GpuCommandBuffer[]): void
  writeBuffer(buffer: GpuBuffer, bufferOffset: number, data: ArrayBuffer | ArrayBufferView): void
  writeTexture(
    destination: { texture: GpuTexture },
    data: ArrayBuffer | ArrayBufferView,
    dataLayout: { bytesPerRow: number; rowsPerImage?: number },
    size: { width: number; height: number },
  ): void
  copyExternalImageToTexture(
    source: { source: ImageBitmap | HTMLCanvasElement | OffscreenCanvas | VideoFrame },
    destination: { texture: GpuTexture },
    copySize: { width: number; height: number },
  ): void
}

export interface GpuBindGroupEntry {
  binding: number
  resource: GpuSampler | GpuTextureView | GpuExternalTexture | { buffer: GpuBuffer }
}

export interface GpuDevice {
  readonly queue: GpuQueue
  readonly lost: Promise<GpuDeviceLostInfoLike>
  createShaderModule(descriptor: { code: string; label?: string }): GpuShaderModule
  createTexture(descriptor: {
    size: { width: number; height: number }
    format: string
    usage: number
    label?: string
  }): GpuTexture
  createBuffer(descriptor: { size: number; usage: number; label?: string }): GpuBuffer
  createSampler(descriptor?: {
    magFilter?: 'nearest' | 'linear'
    minFilter?: 'nearest' | 'linear'
    addressModeU?: 'clamp-to-edge' | 'repeat' | 'mirror-repeat'
    addressModeV?: 'clamp-to-edge' | 'repeat' | 'mirror-repeat'
  }): GpuSampler
  createBindGroup(descriptor: {
    layout: GpuBindGroupLayout
    entries: readonly GpuBindGroupEntry[]
    label?: string
  }): GpuBindGroup
  createComputePipeline(descriptor: {
    layout: 'auto' | GpuPipelineLayout
    compute: { module: GpuShaderModule; entryPoint: string }
    label?: string
  }): GpuComputePipeline
  createRenderPipeline(descriptor: {
    layout: 'auto' | GpuPipelineLayout
    vertex: { module: GpuShaderModule; entryPoint: string }
    fragment: {
      module: GpuShaderModule
      entryPoint: string
      targets: readonly { format: string }[]
    }
    primitive?: { topology?: 'triangle-list' | 'triangle-strip' }
    label?: string
  }): GpuRenderPipeline
  createCommandEncoder(descriptor?: { label?: string }): GpuCommandEncoder
  importExternalTexture(descriptor: { source: VideoFrame }): GpuExternalTexture
  destroy(): void
}

export interface GpuAdapter {
  requestDevice(): Promise<GpuDevice>
}

export interface GpuLike {
  requestAdapter(options?: { powerPreference?: 'low-power' | 'high-performance' }): Promise<GpuAdapter | null>
  getPreferredCanvasFormat(): string
}

export interface GpuCanvasContext {
  configure(configuration: { device: GpuDevice; format: string; alphaMode?: 'opaque' | 'premultiplied' }): void
  getCurrentTexture(): GpuTexture
  unconfigure(): void
}

export interface MatteOutputWebGPU {
  alphaTexture: GpuTexture
  deltaFgTexture?: GpuTexture
  width: number
  height: number
}

export interface MatteOutputWebGL2 {
  alphaTexture: WebGLTexture
  deltaFgTexture?: WebGLTexture
  width: number
  height: number
}

export interface MatteProvider {
  init(backend: MatteBackend, deviceOrGl: GpuDevice | WebGL2RenderingContext): Promise<void>
  inferWebGPU(
    encoder: GpuCommandEncoder,
    inputTexture: GpuTexture,
    resetState: boolean,
  ): MatteOutputWebGPU | null
  inferWebGL2(
    gl: WebGL2RenderingContext,
    inputTexture: WebGLTexture,
    resetState: boolean,
    targetWidth?: number,
    targetHeight?: number,
  ): MatteOutputWebGL2 | null
  resetState(): void
  dispose(): void
}

export interface PipelineTelemetry {
  backend: PipelineBackend
  transport: TransportKind
  tier: PerformanceTier
  fps: number
  inferFps: number
  frameTimeMsP50: number
  frameTimeMsP95: number
  droppedFrames: number
  inferSkips: number
  motionPromotions: number
}

export interface WebRTCVideoStats {
  framesPerSecond: number | null
  framesEncoded: number
  totalEncodeTime: number
  qualityLimitationReason: string
}

export type WorkerInboundMessage =
  | {
      type: 'init'
      canvas: OffscreenCanvas
      effect: CompositorEffectConfig
      initialTier?: PerformanceTier
      preferredBackend?: MatteBackend
      modelBaseUrl?: string
      modelSource?: ModelSource
    }
  | {
      type: 'start'
      readable: ReadableStream<VideoFrame>
      writable: WritableStream<VideoFrame>
    }
  | { type: 'effect'; effect: CompositorEffectConfig }
  | { type: 'background'; bitmap: ImageBitmap | null }
  | { type: 'paused'; paused: boolean }
  | { type: 'reset-matte' }
  | { type: 'stop' }
  | { type: 'dispose' }

export type WorkerOutboundMessage =
  | { type: 'ready'; backend: PipelineBackend }
  | { type: 'telemetry'; telemetry: PipelineTelemetry }
  | { type: 'context-lost'; backend: PipelineBackend }
  | { type: 'error'; message: string }
