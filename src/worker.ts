import { AdaptiveQualityController } from './adaptive'
import { TelemetryTracker } from './benchmark'
import { AppleStyleCompositor, PassthroughMatteProvider } from './compositor'
import { getDefaultModelUrls } from './defaultModel'
import { MicroMatteProvider } from './inference/microMatteProvider'
import { FrameMailbox } from './transport'
import type {
  CompositorEffectConfig,
  MatteProvider,
  WorkerInboundMessage,
  WorkerOutboundMessage,
} from './types'

let compositor: AppleStyleCompositor | null = null
let offscreenCanvas: OffscreenCanvas | null = null
let matteProvider: MatteProvider = new PassthroughMatteProvider()
let adaptive = new AdaptiveQualityController()
const telemetry = new TelemetryTracker()
const mailbox = new FrameMailbox()

let currentEffect: CompositorEffectConfig = {
  mode: 'none',
  blurIntensity: 'slight',
  backgroundImageUrl: null,
  edgeWrapStrength: 0.12,
  bokehHighlightBoost: 0.8,
  ditherEnabled: true,
}

let paused = false
let resetMatteNextFrame = false
let running = false
let pumping = false
let abortController: AbortController | null = null
let writer: WritableStreamDefaultWriter<VideoFrame> | null = null
let lastTelemetryPostMs = 0

function post(message: WorkerOutboundMessage): void {
  self.postMessage(message)
}

export function setWorkerMatteProvider(provider: MatteProvider): void {
  matteProvider.dispose()
  matteProvider = provider
}

async function pumpFrames(): Promise<void> {
  if (pumping || !running) return
  pumping = true

  try {
    while (running && writer) {
      const frame = mailbox.take()
      if (!frame) {
        break
      }

      const startMs = performance.now()
      let outputFrame: VideoFrame | null = null

      try {
        const activeCompositor = compositor
        const activeCanvas = offscreenCanvas
        if (paused || currentEffect.mode === 'none' || !activeCompositor || !activeCanvas) {
          await writer.write(frame)
          const elapsed = performance.now() - startMs
          telemetry.recordFrame(elapsed, { nowMs: startMs })
        } else {
          const prevPromoted = adaptive.getEffectiveInferFps(startMs) === 30
          const isPromoted = adaptive.recordMotion(activeCompositor.getLastMotionDelta(), startMs)
          const shouldInfer = adaptive.shouldRunInference(startMs, resetMatteNextFrame)
          const didReset = resetMatteNextFrame
          resetMatteNextFrame = false

          const rendered = activeCompositor.processFrame(
            frame,
            currentEffect,
            matteProvider,
            didReset,
          )
          if (rendered) {
            outputFrame = new VideoFrame(activeCanvas, {
              timestamp: frame.timestamp,
              duration: frame.duration ?? undefined,
            })
            await writer.write(outputFrame)
          } else {
            await writer.write(frame)
          }

          const frameTimeMs = performance.now() - startMs
          if (adaptive.recordFrame(frameTimeMs)) {
            activeCompositor.setTierConfig(adaptive.getConfig())
            telemetry.recordTierShift(adaptive.getTier())
          }
          telemetry.recordFrame(frameTimeMs, {
            ranInference: shouldInfer,
            skippedInference: !shouldInfer,
            motionPromoted: isPromoted && !prevPromoted,
            nowMs: startMs,
          })
        }
      } catch (error) {
        if (running) {
          const message = error instanceof Error ? error.message : 'Frame processing failed'
          post({ type: 'error', message })
        }
      } finally {
        outputFrame?.close()
        frame.close()
      }

      const nowMs = performance.now()
      if (nowMs - lastTelemetryPostMs >= 1000) {
        lastTelemetryPostMs = nowMs
        const snapshot = telemetry.snapshot()
        post({
          type: 'telemetry',
          telemetry: {
            ...snapshot,
            droppedFrames: mailbox.getDroppedCount(),
          },
        })
      }
    }
  } finally {
    pumping = false
  }
}

async function startStream(
  readable: ReadableStream<VideoFrame>,
  writable: WritableStream<VideoFrame>,
): Promise<void> {
  stopStream()
  running = true
  abortController = new AbortController()
  const signal = abortController.signal
  writer = writable.getWriter()
  const reader = readable.getReader()

  const onAbort = (): void => {
    void reader.cancel().catch(() => undefined)
  }
  signal.addEventListener('abort', onAbort, { once: true })

  try {
    while (running && !signal.aborted) {
      const { value, done } = await reader.read()
      if (done) break
      mailbox.push(value)
      if (!pumping) {
        void pumpFrames()
      }
    }
  } catch (error) {
    if (!signal.aborted) {
      const message = error instanceof Error ? error.message : 'Video stream read failed'
      post({ type: 'error', message })
    }
  } finally {
    signal.removeEventListener('abort', onAbort)
    reader.releaseLock()
    stopStream()
  }
}

function stopStream(): void {
  running = false
  if (abortController) {
    abortController.abort()
    abortController = null
  }
  if (writer) {
    const activeWriter = writer
    writer = null
    void activeWriter.close().catch(() => undefined)
  }
  const pending = mailbox.take()
  pending?.close()
}

function disposeWorker(): void {
  stopStream()
  mailbox.close()
  matteProvider.dispose()
  compositor?.dispose()
  compositor = null
  offscreenCanvas = null
}

async function handleMessage(event: MessageEvent<WorkerInboundMessage>): Promise<void> {
  const msg = event.data
  if (msg.type === 'init') {
    offscreenCanvas = msg.canvas
    currentEffect = { ...msg.effect }
    adaptive = new AdaptiveQualityController({ initialTier: msg.initialTier })
    telemetry.setTransport('worker-breakout')
    telemetry.setTier(adaptive.getTier())

    compositor?.dispose()
    compositor = new AppleStyleCompositor()
    const backend = await compositor.init(msg.canvas, {
      preferredBackend: msg.preferredBackend,
      initialTier: adaptive.getConfig(),
    })
    telemetry.setBackend(backend)

    compositor.onContextLost(() => {
      post({ type: 'context-lost', backend })
    })

    const deviceOrGl = compositor.getDeviceOrGl()
    if (deviceOrGl && (backend === 'webgpu' || backend === 'webgl2')) {
      const modelSource = msg.modelSource ?? msg.modelBaseUrl ?? getDefaultModelUrls()
      if (msg.modelSource || msg.modelBaseUrl || matteProvider instanceof PassthroughMatteProvider) {
        matteProvider.dispose()
        matteProvider = new MicroMatteProvider({ modelSource })
      }
      await matteProvider.init(backend, deviceOrGl)
    }

    post({ type: 'ready', backend })
    return
  }

  if (msg.type === 'start') {
    void startStream(msg.readable, msg.writable)
    return
  }

  if (msg.type === 'effect') {
    currentEffect = { ...msg.effect }
    return
  }

  if (msg.type === 'background') {
    compositor?.setBackgroundImage(msg.bitmap)
    return
  }

  if (msg.type === 'paused') {
    paused = msg.paused
    return
  }

  if (msg.type === 'reset-matte') {
    resetMatteNextFrame = true
    matteProvider.resetState()
    return
  }

  if (msg.type === 'stop') {
    stopStream()
    return
  }

  if (msg.type === 'dispose') {
    disposeWorker()
  }
}

let messageQueue: Promise<void> = Promise.resolve()

if (typeof self !== 'undefined' && typeof self.addEventListener === 'function') {
  self.addEventListener('message', (event: MessageEvent<WorkerInboundMessage>) => {
    messageQueue = messageQueue
      .then(() => handleMessage(event))
      .catch((error: unknown) => {
        const message =
          error instanceof Error ? error.stack || error.message : String(error)
        post({ type: 'error', message })
      })
  })
}
