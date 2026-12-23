import { AppleStyleCompositor, PassthroughMatteProvider } from './compositor'
import { AdaptiveQualityController, detectDefaultTier } from './adaptive'
import { TelemetryTracker } from './benchmark'
import { getDefaultModelUrls } from './defaultModel'
import type {
  CompositorEffectConfig,
  MatteBackend,
  MatteProvider,
  ModelSource,
  PerformanceTier,
  PipelineBackend,
  PipelineTelemetry,
  TransportKind,
  WorkerInboundMessage,
  WorkerOutboundMessage,
} from './types'

export class FrameMailbox {
  private pending: VideoFrame | null = null
  private droppedCount = 0
  private closed = false

  push(frame: VideoFrame): boolean {
    if (this.closed) {
      frame.close()
      this.droppedCount += 1
      return true
    }
    if (this.pending !== null) {
      this.pending.close()
      this.pending = frame
      this.droppedCount += 1
      return true
    }
    this.pending = frame
    return false
  }

  take(): VideoFrame | null {
    const frame = this.pending
    this.pending = null
    return frame
  }

  hasPending(): boolean {
    return this.pending !== null
  }

  getDroppedCount(): number {
    return this.droppedCount
  }

  isClosed(): boolean {
    return this.closed
  }

  close(): void {
    this.closed = true
    if (this.pending !== null) {
      this.pending.close()
      this.pending = null
    }
  }
}

export type GeneratorApiKind = 'video-track-generator' | 'media-stream-track-generator' | 'none'

export interface TransportCapabilities {
  kind: TransportKind
  generatorApi: GeneratorApiKind
  hasProcessor: boolean
  hasOffscreenCanvas: boolean
  hasWorker: boolean
  hasWebGpu: boolean
  hasRvfc: boolean
}

interface TrackProcessorLike {
  readonly readable: ReadableStream<VideoFrame>
}

interface TrackProcessorConstructor {
  new (init: { track: MediaStreamTrack }): TrackProcessorLike
}

interface VideoTrackGeneratorLike extends MediaStreamTrack {
  readonly writable: WritableStream<VideoFrame>
}

interface VideoTrackGeneratorConstructor {
  new (init?: { kind?: 'video' }): VideoTrackGeneratorLike
}

interface MediaStreamTrackGeneratorConstructor {
  new (init: { kind: 'video' }): VideoTrackGeneratorLike
}

export interface BreakoutGlobals {
  MediaStreamTrackProcessor?: TrackProcessorConstructor
  VideoTrackGenerator?: VideoTrackGeneratorConstructor
  MediaStreamTrackGenerator?: MediaStreamTrackGeneratorConstructor
  OffscreenCanvas?: new (width: number, height: number) => OffscreenCanvas
  Worker?: new (scriptURL: string | URL, options?: WorkerOptions) => Worker
  navigator?: Navigator & { gpu?: { requestAdapter?: () => Promise<unknown> } }
  HTMLVideoElement?: (abstract new (...args: never[]) => unknown) & { prototype: object }
}

function readGlobalProp(name: string): unknown {
  const desc = Object.getOwnPropertyDescriptor(globalThis, name)
  return desc ? desc.value : undefined
}

function isConstructorLike<T>(value: unknown): value is T {
  return typeof value === 'function'
}

function getBreakoutGlobals(scope?: BreakoutGlobals): BreakoutGlobals {
  if (scope) return scope
  const processor = readGlobalProp('MediaStreamTrackProcessor')
  const videoGen = readGlobalProp('VideoTrackGenerator')
  const mstGen = readGlobalProp('MediaStreamTrackGenerator')
  const offscreen = readGlobalProp('OffscreenCanvas')
  const worker = readGlobalProp('Worker')
  const htmlVideo = readGlobalProp('HTMLVideoElement')
  return {
    MediaStreamTrackProcessor: isConstructorLike<TrackProcessorConstructor>(processor)
      ? processor
      : undefined,
    VideoTrackGenerator: isConstructorLike<VideoTrackGeneratorConstructor>(videoGen)
      ? videoGen
      : undefined,
    MediaStreamTrackGenerator: isConstructorLike<MediaStreamTrackGeneratorConstructor>(mstGen)
      ? mstGen
      : undefined,
    OffscreenCanvas: isConstructorLike<new (width: number, height: number) => OffscreenCanvas>(
      offscreen,
    )
      ? offscreen
      : undefined,
    Worker: isConstructorLike<new (scriptURL: string | URL, options?: WorkerOptions) => Worker>(
      worker,
    )
      ? worker
      : undefined,
    navigator: typeof navigator !== 'undefined' ? navigator : undefined,
    HTMLVideoElement: isConstructorLike<
      (abstract new (...args: never[]) => unknown) & { prototype: object }
    >(htmlVideo)
      ? htmlVideo
      : undefined,
  }
}

export function detectTransportSupport(scope?: BreakoutGlobals): TransportCapabilities {
  const g = getBreakoutGlobals(scope)
  const hasProcessor = typeof g.MediaStreamTrackProcessor === 'function'
  const hasVideoTrackGenerator = typeof g.VideoTrackGenerator === 'function'
  const hasMediaStreamTrackGenerator = typeof g.MediaStreamTrackGenerator === 'function'
  const generatorApi: GeneratorApiKind = hasVideoTrackGenerator
    ? 'video-track-generator'
    : hasMediaStreamTrackGenerator
      ? 'media-stream-track-generator'
      : 'none'
  const hasOffscreenCanvas = typeof g.OffscreenCanvas === 'function'
  const hasWorker = typeof g.Worker === 'function'
  const hasWebGpu = typeof g.navigator?.gpu?.requestAdapter === 'function'
  const hasRvfc =
    typeof g.HTMLVideoElement === 'function' &&
    'requestVideoFrameCallback' in g.HTMLVideoElement.prototype

  const canWorkerBreakout =
    hasProcessor && generatorApi !== 'none' && hasOffscreenCanvas && hasWorker

  return {
    kind: canWorkerBreakout ? 'worker-breakout' : 'rvfc-canvas',
    generatorApi,
    hasProcessor,
    hasOffscreenCanvas,
    hasWorker,
    hasWebGpu,
    hasRvfc,
  }
}

export interface VideoEffectsTransportOptions {
  initialEffect: CompositorEffectConfig
  initialTier?: PerformanceTier
  preferredBackend?: MatteBackend
  matteProvider?: MatteProvider
  modelBaseUrl?: string
  modelSource?: ModelSource
  workerUrl?: string | URL
  createWorker?: () => Worker
  onTelemetry?: (telemetry: PipelineTelemetry) => void
  onError?: (message: string) => void
  onContextLost?: (backend: PipelineBackend) => void
}

function createOutputTrackGenerator(
  generatorApi: GeneratorApiKind,
): VideoTrackGeneratorLike | null {
  const g = getBreakoutGlobals()
  if (generatorApi === 'video-track-generator' && g.VideoTrackGenerator) {
    return new g.VideoTrackGenerator({ kind: 'video' })
  }
  if (generatorApi === 'media-stream-track-generator' && g.MediaStreamTrackGenerator) {
    return new g.MediaStreamTrackGenerator({ kind: 'video' })
  }
  return null
}

function createTrackProcessor(track: MediaStreamTrack): TrackProcessorLike | null {
  const g = getBreakoutGlobals()
  if (!g.MediaStreamTrackProcessor) return null
  return new g.MediaStreamTrackProcessor({ track })
}

export class VideoEffectsTransport {
  private readonly capabilities: TransportCapabilities
  private readonly options: VideoEffectsTransportOptions
  private readonly telemetry = new TelemetryTracker()
  private readonly adaptive: AdaptiveQualityController
  private readonly managedObjectUrls = new Set<string>()

  private effect: CompositorEffectConfig
  private worker: Worker | null = null
  private outputStream: MediaStream | null = null
  private outputTrack: MediaStreamTrack | null = null
  private lastTelemetry: PipelineTelemetry

  private fallbackCanvas: HTMLCanvasElement | null = null
  private fallbackVideo: HTMLVideoElement | null = null
  private fallbackCompositor: AppleStyleCompositor | null = null
  private fallbackMatteProvider: MatteProvider | null = null
  private fallbackRvfcId: number | null = null
  private fallbackRafId: number | null = null
  private fallbackInputTrack: MediaStreamTrack | null = null
  private lastTelemetryEmitMs = 0
  private disposed = false

  constructor(options: VideoEffectsTransportOptions) {
    this.options = options
    this.effect = { ...options.initialEffect }
    this.capabilities = detectTransportSupport()
    this.adaptive = new AdaptiveQualityController({
      initialTier: options.initialTier ?? detectDefaultTier(),
    })
    this.telemetry.setTransport(this.capabilities.kind)
    this.telemetry.setTier(this.adaptive.getTier())
    this.lastTelemetry = this.telemetry.snapshot()
  }

  getTransportKind(): TransportKind {
    return this.capabilities.kind
  }

  getCapabilities(): TransportCapabilities {
    return this.capabilities
  }

  getTelemetry(): PipelineTelemetry {
    return this.lastTelemetry
  }

  registerObjectUrl(url: string): string {
    this.managedObjectUrls.add(url)
    return url
  }

  async start(inputStream: MediaStream): Promise<MediaStream> {
    this.stop()
    this.disposed = false
    const videoTrack = inputStream.getVideoTracks()[0]
    if (!videoTrack) {
      throw new Error('Input MediaStream has no video track')
    }

    if (this.capabilities.kind === 'worker-breakout') {
      try {
        const started = this.startWorkerBreakout(videoTrack)
        if (started) {
          return started
        }
      } catch {
        this.stop()
        this.disposed = false
      }
    }

    return this.startRvfcFallback(inputStream, videoTrack)
  }

  private startWorkerBreakout(inputTrack: MediaStreamTrack): MediaStream | null {
    const processor = createTrackProcessor(inputTrack)
    const generator = createOutputTrackGenerator(this.capabilities.generatorApi)
    if (!processor || !generator || typeof OffscreenCanvas !== 'function') {
      return null
    }

    const settings = inputTrack.getSettings()
    const width = settings.width && settings.width > 0 ? settings.width : 1280
    const height = settings.height && settings.height > 0 ? settings.height : 720
    const offscreen = new OffscreenCanvas(width, height)

    const worker = this.options.createWorker
      ? this.options.createWorker()
      : this.options.workerUrl !== undefined
        ? new Worker(this.options.workerUrl, { type: 'module' })
        : new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })

    worker.onmessage = (event: MessageEvent<WorkerOutboundMessage>) => {
      const msg = event.data
      if (msg.type === 'ready') {
        this.telemetry.setBackend(msg.backend)
        this.lastTelemetry = { ...this.lastTelemetry, backend: msg.backend }
      } else if (msg.type === 'telemetry') {
        this.lastTelemetry = msg.telemetry
        this.options.onTelemetry?.(msg.telemetry)
      } else if (msg.type === 'context-lost') {
        this.options.onContextLost?.(msg.backend)
      } else if (msg.type === 'error') {
        this.options.onError?.(msg.message)
      }
    }

    worker.onerror = (event: ErrorEvent) => {
      this.options.onError?.(event.message || 'Video effects worker error')
    }

    const resolvedModelSource =
      this.options.modelSource ?? this.options.modelBaseUrl ?? getDefaultModelUrls()
    const initMsg: WorkerInboundMessage = {
      type: 'init',
      canvas: offscreen,
      effect: this.effect,
      initialTier: this.adaptive.getTier(),
      preferredBackend: this.options.preferredBackend,
      modelBaseUrl: this.options.modelBaseUrl,
      modelSource: resolvedModelSource,
    }
    worker.postMessage(initMsg, [offscreen])

    const startMsg: WorkerInboundMessage = {
      type: 'start',
      readable: processor.readable,
      writable: generator.writable,
    }
    const transferables: Transferable[] = [processor.readable, generator.writable]
    worker.postMessage(startMsg, transferables)

    this.worker = worker
    this.outputTrack = generator
    this.outputStream = new MediaStream([generator])
    return this.outputStream
  }

  private async startRvfcFallback(
    inputStream: MediaStream,
    inputTrack: MediaStreamTrack,
  ): Promise<MediaStream> {
    this.telemetry.setTransport('rvfc-canvas')
    const settings = inputTrack.getSettings()
    const width = settings.width && settings.width > 0 ? settings.width : 1280
    const height = settings.height && settings.height > 0 ? settings.height : 720

    const canvas = document.createElement('canvas')
    canvas.width = width
    canvas.height = height

    const video = document.createElement('video')
    video.muted = true
    video.playsInline = true
    video.autoplay = true
    video.setAttribute('muted', '')
    video.setAttribute('playsinline', '')
    video.srcObject = inputStream
    await video.play().catch(() => undefined)

    const compositor = new AppleStyleCompositor()
    const backend = await compositor.init(canvas, {
      preferredBackend: 'webgl2',
      initialTier: this.adaptive.getConfig(),
    })
    this.telemetry.setBackend(backend)
    this.lastTelemetry = this.telemetry.snapshot()
    compositor.onContextLost(() => {
      this.options.onContextLost?.(backend)
    })

    const matteProvider = this.options.matteProvider ?? new PassthroughMatteProvider()
    const deviceOrGl = compositor.getDeviceOrGl()
    if (deviceOrGl && (backend === 'webgpu' || backend === 'webgl2')) {
      await matteProvider.init(backend, deviceOrGl)
    }

    this.fallbackCanvas = canvas
    this.fallbackVideo = video
    this.fallbackCompositor = compositor
    this.fallbackMatteProvider = matteProvider
    this.fallbackInputTrack = inputTrack
    this.outputStream = canvas.captureStream(30)
    this.outputTrack = this.outputStream.getVideoTracks()[0] ?? null

    this.scheduleFallbackTick()
    return this.outputStream
  }

  private scheduleFallbackTick(): void {
    if (this.disposed || !this.fallbackVideo) return
    const rvfcVideo = this.fallbackVideo as HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: (now: number) => void) => number
    } // SAFETY: requestVideoFrameCallback is checked dynamically below
    const tick = (nowMs: number): void => {
      if (this.disposed || !this.fallbackVideo || !this.fallbackCompositor || !this.fallbackCanvas) {
        return
      }
      const startMs = performance.now()
      const trackMuted = this.fallbackInputTrack?.muted || !this.fallbackInputTrack?.enabled
      const bypass = this.effect.mode === 'none' || Boolean(trackMuted)

      if (bypass) {
        if (
          this.fallbackMatteProvider &&
          this.fallbackVideo.videoWidth > 0 &&
          this.fallbackVideo.videoHeight > 0
        ) {
          this.fallbackCompositor.processWebGL2Frame(
            this.fallbackVideo,
            { ...this.effect, mode: 'none' },
            this.fallbackMatteProvider,
          )
        }
      } else if (
        this.fallbackMatteProvider &&
        this.fallbackVideo.videoWidth > 0 &&
        this.fallbackVideo.videoHeight > 0
      ) {
        const wasPromoted = this.adaptive.getEffectiveInferFps(nowMs) === 30
        const isPromoted = this.adaptive.recordMotion(
          this.fallbackCompositor.getLastMotionDelta(),
          nowMs,
        )
        const ranInference = this.adaptive.shouldRunInference(nowMs)
        this.fallbackCompositor.processWebGL2Frame(
          this.fallbackVideo,
          this.effect,
          this.fallbackMatteProvider,
        )
        const frameTimeMs = performance.now() - startMs
        if (this.adaptive.recordFrame(frameTimeMs)) {
          this.fallbackCompositor.setTierConfig(this.adaptive.getConfig())
          this.telemetry.recordTierShift(this.adaptive.getTier())
        }
        this.telemetry.recordFrame(frameTimeMs, {
          ranInference,
          skippedInference: !ranInference,
          motionPromoted: isPromoted && !wasPromoted,
          nowMs,
        })
      }

      if (nowMs - this.lastTelemetryEmitMs >= 1000) {
        this.lastTelemetryEmitMs = nowMs
        this.lastTelemetry = this.telemetry.snapshot()
        this.options.onTelemetry?.(this.lastTelemetry)
      }
      this.scheduleFallbackTick()
    }

    if (typeof rvfcVideo.requestVideoFrameCallback === 'function') {
      this.fallbackRvfcId = rvfcVideo.requestVideoFrameCallback(tick)
    } else {
      this.fallbackRafId = requestAnimationFrame(tick)
    }
  }

  updateEffect(effect: CompositorEffectConfig): void {
    this.effect = { ...effect }
    if (this.worker) {
      const msg: WorkerInboundMessage = { type: 'effect', effect: this.effect }
      this.worker.postMessage(msg)
    }
  }

  updateBackgroundBitmap(bitmap: ImageBitmap | null): void {
    if (this.worker) {
      const msg: WorkerInboundMessage = { type: 'background', bitmap }
      if (bitmap) {
        this.worker.postMessage(msg, [bitmap])
      } else {
        this.worker.postMessage(msg)
      }
      return
    }
    this.fallbackCompositor?.setBackgroundImage(bitmap)
  }

  setPaused(paused: boolean): void {
    if (this.worker) {
      const msg: WorkerInboundMessage = { type: 'paused', paused }
      this.worker.postMessage(msg)
    }
  }

  resetMatte(): void {
    this.fallbackMatteProvider?.resetState()
    if (this.worker) {
      const msg: WorkerInboundMessage = { type: 'reset-matte' }
      this.worker.postMessage(msg)
    }
  }

  stop(): void {
    this.disposed = true

    if (this.fallbackRvfcId !== null && this.fallbackVideo) {
      const rvfcVideo = this.fallbackVideo as HTMLVideoElement & {
        cancelVideoFrameCallback?: (id: number) => void
      } // SAFETY: cancelVideoFrameCallback matches requestVideoFrameCallback
      rvfcVideo.cancelVideoFrameCallback?.(this.fallbackRvfcId)
      this.fallbackRvfcId = null
    }
    if (this.fallbackRafId !== null) {
      cancelAnimationFrame(this.fallbackRafId)
      this.fallbackRafId = null
    }

    if (this.worker) {
      const stopMsg: WorkerInboundMessage = { type: 'stop' }
      this.worker.postMessage(stopMsg)
      const disposeMsg: WorkerInboundMessage = { type: 'dispose' }
      this.worker.postMessage(disposeMsg)
      this.worker.terminate()
      this.worker = null
    }

    this.fallbackMatteProvider?.dispose()
    this.fallbackMatteProvider = null
    this.fallbackCompositor?.dispose()
    this.fallbackCompositor = null
    if (this.fallbackVideo) {
      this.fallbackVideo.pause()
      this.fallbackVideo.srcObject = null
      this.fallbackVideo = null
    }
    this.fallbackCanvas = null
    this.fallbackInputTrack = null

    if (this.outputTrack) {
      this.outputTrack.stop()
      this.outputTrack = null
    }
    this.outputStream = null
  }

  dispose(): void {
    this.stop()
    for (const url of this.managedObjectUrls) {
      URL.revokeObjectURL(url)
    }
    this.managedObjectUrls.clear()
  }
}
