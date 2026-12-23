import { getDefaultModelUrls } from './defaultModel'
import { MicroMatteProvider } from './inference/microMatteProvider'
import { VideoEffectsTransport, type TransportCapabilities } from './transport'
import type {
  BlurPreset,
  CompositorEffectConfig,
  EffectMode,
  MatteBackend,
  MatteProvider,
  ModelSource,
  ModelUrls,
  PerformanceTier,
  PipelineBackend,
  PipelineTelemetry,
} from './types'

export type DodoBackgroundSource = string | ImageBitmap | HTMLImageElement | null

export interface DodoEffectOptions {
  mode: EffectMode
  blur?: BlurPreset | number
  blurRadius?: number
  background?: DodoBackgroundSource
  edgeWrapStrength?: number
  bokehHighlightBoost?: number
  ditherEnabled?: boolean
}

export interface DodoOptions extends Partial<DodoEffectOptions> {
  tier?: PerformanceTier
  backend?: MatteBackend
  modelBaseUrl?: string
  modelUrls?: ModelUrls
  matteProvider?: MatteProvider
  workerUrl?: string | URL
  createWorker?: () => Worker
  onTelemetry?: (telemetry: PipelineTelemetry) => void
  onError?: (message: string) => void
  onContextLost?: (backend: PipelineBackend) => void
}

export interface DodoSession {
  readonly stream: MediaStream
  readonly transport: VideoEffectsTransport
  getTelemetry(): PipelineTelemetry
  getCapabilities(): TransportCapabilities
  setEffect(patch: Partial<DodoEffectOptions>): Promise<void>
  setBackground(source: DodoBackgroundSource): Promise<void>
  setPaused(paused: boolean): void
  resetMatte(): void
  dispose(): void
}

function toCompositorEffect(options: DodoEffectOptions): CompositorEffectConfig {
  return {
    mode: options.mode,
    blurIntensity: options.blur ?? 'slight',
    blurRadius: options.blurRadius,
    backgroundImageUrl: typeof options.background === 'string' ? options.background : null,
    edgeWrapStrength: options.edgeWrapStrength ?? 0.12,
    bokehHighlightBoost: options.bokehHighlightBoost ?? 0.45,
    ditherEnabled: options.ditherEnabled ?? true,
  }
}

function loadImageElement(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.crossOrigin = 'anonymous'
    img.onload = () => resolve(img)
    img.onerror = () => reject(new Error(`Failed to load background image: ${url}`))
    img.src = url
  })
}

async function resolveBackgroundBitmap(source: DodoBackgroundSource): Promise<{
  bitmap: ImageBitmap | null
  owned: boolean
}> {
  if (source === null) {
    return { bitmap: null, owned: false }
  }
  if (typeof ImageBitmap !== 'undefined' && source instanceof ImageBitmap) {
    return { bitmap: source, owned: false }
  }
  if (typeof createImageBitmap !== 'function') {
    throw new Error('createImageBitmap is unavailable in this environment')
  }
  if (typeof source === 'string') {
    const img = await loadImageElement(source)
    const bitmap = await createImageBitmap(img)
    return { bitmap, owned: true }
  }
  const bitmap = await createImageBitmap(source)
  return { bitmap, owned: true }
}

function resolveInitialModelSource(options: DodoOptions): ModelSource {
  if (options.modelBaseUrl) return options.modelBaseUrl
  if (options.modelUrls) return options.modelUrls
  return getDefaultModelUrls()
}

export async function createDodo(
  inputStream: MediaStream,
  options: DodoOptions = {},
): Promise<DodoSession> {
  let state: DodoEffectOptions = {
    mode: options.mode ?? 'blur',
    blur: options.blur ?? 'slight',
    blurRadius: options.blurRadius,
    background: options.background ?? null,
    edgeWrapStrength: options.edgeWrapStrength ?? 0.12,
    bokehHighlightBoost: options.bokehHighlightBoost ?? 0.45,
    ditherEnabled: options.ditherEnabled ?? true,
  }

  const modelSource = resolveInitialModelSource(options)
  const matteProvider = options.matteProvider ?? new MicroMatteProvider({ modelSource })

  const transport = new VideoEffectsTransport({
    initialEffect: toCompositorEffect(state),
    initialTier: options.tier,
    preferredBackend: options.backend,
    matteProvider,
    modelBaseUrl: options.modelBaseUrl,
    modelSource,
    workerUrl: options.workerUrl,
    createWorker: options.createWorker,
    onTelemetry: options.onTelemetry,
    onError: options.onError,
    onContextLost: options.onContextLost,
  })

  let disposed = false
  let backgroundLoadGeneration = 0
  let activeBackgroundKey: DodoBackgroundSource = null

  const syncBackground = async (source: DodoBackgroundSource, mode: EffectMode): Promise<void> => {
    const generation = ++backgroundLoadGeneration
    if (mode !== 'image' || source === null) {
      if (activeBackgroundKey !== null) {
        activeBackgroundKey = null
        transport.updateBackgroundBitmap(null)
      }
      return
    }
    if (source === activeBackgroundKey) {
      return
    }
    const { bitmap, owned } = await resolveBackgroundBitmap(source)
    if (disposed || generation !== backgroundLoadGeneration) {
      if (owned) bitmap?.close()
      return
    }
    transport.updateBackgroundBitmap(bitmap)
    if (owned && bitmap && transport.getTransportKind() === 'rvfc-canvas') {
      bitmap.close()
    }
    activeBackgroundKey = source
  }

  let stream: MediaStream
  try {
    stream = await transport.start(inputStream)
    if (state.mode === 'image' && state.background) {
      await syncBackground(state.background, state.mode)
    }
  } catch (error) {
    disposed = true
    transport.dispose()
    throw error
  }

  return {
    stream,
    transport,
    getTelemetry(): PipelineTelemetry {
      return transport.getTelemetry()
    },
    getCapabilities(): TransportCapabilities {
      return transport.getCapabilities()
    },
    async setEffect(patch: Partial<DodoEffectOptions>): Promise<void> {
      if (disposed) return
      state = { ...state, ...patch }
      transport.updateEffect(toCompositorEffect(state))
      await syncBackground(state.background ?? null, state.mode)
    },
    async setBackground(source: DodoBackgroundSource): Promise<void> {
      if (disposed) return
      const nextMode: EffectMode =
        source !== null ? 'image' : state.mode === 'image' ? 'none' : state.mode
      state = { ...state, mode: nextMode, background: source }
      transport.updateEffect(toCompositorEffect(state))
      await syncBackground(source, nextMode)
    },
    setPaused(paused: boolean): void {
      if (disposed) return
      transport.setPaused(paused)
    },
    resetMatte(): void {
      if (disposed) return
      transport.resetMatte()
    },
    dispose(): void {
      if (disposed) return
      disposed = true
      backgroundLoadGeneration += 1
      activeBackgroundKey = null
      transport.dispose()
    },
  }
}
