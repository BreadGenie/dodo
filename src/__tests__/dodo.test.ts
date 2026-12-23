import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  clearMicroMatteBundleCache,
  createDodo,
  createLoadedModelBundle,
  getDefaultModelUrls,
  loadMicroMatteBundle,
  parseModelManifest,
  probeModelAvailability,
  resetModelAvailabilityCache,
  resolveModelSource,
  verifySha256,
  type WorkerInboundMessage,
} from '../index'

function toArrayBuffer(buf: Buffer): ArrayBuffer {
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength)
}

interface MockWorkerMessage {
  readonly message: WorkerInboundMessage
  readonly transfer: readonly Transferable[]
}

function createFakeWorkerEnv() {
  const posted: MockWorkerMessage[] = []
  let terminated = false

  class FakeOffscreenCanvas {
    readonly width: number
    readonly height: number
    constructor(width: number, height: number) {
      this.width = width
      this.height = height
    }
  }

  class FakeMediaStreamTrack {
    readonly kind = 'video'
    readonly id = 'fake-track'
    stopped = false
    getSettings() {
      return { width: 1280, height: 720 }
    }
    stop() {
      this.stopped = true
    }
  }

  class FakeVideoTrackGenerator extends FakeMediaStreamTrack {
    readonly writable = new WritableStream()
  }

  class FakeMediaStreamTrackProcessor {
    readonly readable = new ReadableStream()
    constructor(_init: { track: MediaStreamTrack }) {}
  }

  class FakeMediaStream {
    private readonly tracks: MediaStreamTrack[]
    constructor(tracks: MediaStreamTrack[] = []) {
      this.tracks = tracks
    }
    getVideoTracks() {
      return this.tracks
    }
  }

  class FakeWorker {
    onmessage: ((event: MessageEvent) => void) | null = null
    onerror: ((event: ErrorEvent) => void) | null = null
    postMessage(message: WorkerInboundMessage, transfer: Transferable[] = []) {
      posted.push({ message, transfer })
    }
    terminate() {
      terminated = true
    }
  }

  vi.stubGlobal('OffscreenCanvas', FakeOffscreenCanvas)
  vi.stubGlobal('MediaStream', FakeMediaStream)
  vi.stubGlobal('MediaStreamTrackProcessor', FakeMediaStreamTrackProcessor)
  vi.stubGlobal('VideoTrackGenerator', FakeVideoTrackGenerator)
  vi.stubGlobal('Worker', FakeWorker)

  const inputTrack = new FakeMediaStreamTrack() as unknown as MediaStreamTrack
  const inputStream = new FakeMediaStream([inputTrack]) as unknown as MediaStream

  return {
    posted,
    inputStream,
    isTerminated: () => terminated,
    createWorker: () => new FakeWorker() as unknown as Worker,
  }
}

describe('@frappe/dodo bundled model integrity', () => {
  it('resolves bundled v3 manifest and weights with valid SHA-256', async () => {
    const urls = getDefaultModelUrls()
    expect(urls.manifestUrl.endsWith('/models/manifest.json')).toBe(true)
    expect(urls.weightsUrl.endsWith('/models/micromatte-v3.fp16.bin')).toBe(true)

    const manifestPath = fileURLToPath(urls.manifestUrl)
    const weightsPath = fileURLToPath(urls.weightsUrl)
    const rawManifest: unknown = JSON.parse(readFileSync(manifestPath, 'utf8'))
    const manifest = parseModelManifest(rawManifest)
    expect(manifest.variant).toBe('v3')
    expect(manifest.weights_file).toBe('micromatte-v3.fp16.bin')

    const weightsBuf = toArrayBuffer(readFileSync(weightsPath))
    expect(weightsBuf.byteLength).toBe(manifest.byte_length)
    expect(await verifySha256(weightsBuf, manifest.sha256)).toBe(true)

    const bundle = createLoadedModelBundle(manifest, weightsBuf)
    expect(bundle.tensorByName.size).toBe(manifest.tensors.length)
  })

  it('resolves base URL strings and explicit manifest/weights URL pairs', () => {
    const fromBase = resolveModelSource('https://cdn.example.com/dodo/')
    expect(fromBase.manifestUrl).toBe('https://cdn.example.com/dodo/manifest.json')
    expect(fromBase.resolveWeightsUrl('micromatte-v3.fp16.bin')).toBe(
      'https://cdn.example.com/dodo/micromatte-v3.fp16.bin',
    )

    const fromUrls = resolveModelSource({
      manifestUrl: '/assets/manifest-abc.json',
      weightsUrl: '/assets/weights-def.bin',
    })
    expect(fromUrls.manifestUrl).toBe('/assets/manifest-abc.json')
    expect(fromUrls.resolveWeightsUrl('ignored.bin')).toBe('/assets/weights-def.bin')
  })
})

describe('loadMicroMatteBundle & probeModelAvailability', () => {
  afterEach(() => {
    resetModelAvailabilityCache()
    clearMicroMatteBundleCache()
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it('fetches manifest and weights using explicit ModelUrls and caches probes', async () => {
    const urls = getDefaultModelUrls()
    const manifestJson = readFileSync(fileURLToPath(urls.manifestUrl), 'utf8')
    const weightsBytes = toArrayBuffer(readFileSync(fileURLToPath(urls.weightsUrl)))

    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (input) => {
      const target = String(input)
      if (target === '/hashed/manifest-1.json') {
        return new Response(manifestJson, { status: 200 })
      }
      if (target === '/hashed/weights-1.bin') {
        return new Response(weightsBytes.slice(0), { status: 200 })
      }
      return new Response('Not found', { status: 404 })
    })
    vi.stubGlobal('fetch', fetchMock)

    const source = {
      manifestUrl: '/hashed/manifest-1.json',
      weightsUrl: '/hashed/weights-1.bin',
    }
    expect(await probeModelAvailability(source)).toBe(true)
    expect(await probeModelAvailability(source)).toBe(true)
    const bundle = await loadMicroMatteBundle(source)
    expect(bundle.manifest.variant).toBe('v3')
    expect(fetchMock).toHaveBeenCalledTimes(2)
  })
})

describe('createDodo high-level session', () => {
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it('starts worker breakout with bundled modelSource and supports effect/pause/reset/dispose', async () => {
    const env = createFakeWorkerEnv()
    const session = await createDodo(env.inputStream, {
      mode: 'blur',
      blur: 'high',
      tier: 'high',
      createWorker: env.createWorker,
    })

    expect(session.stream.getVideoTracks()).toHaveLength(1)
    expect(session.getCapabilities().kind).toBe('worker-breakout')
    expect(env.posted[0]?.message.type).toBe('init')
    const initMsg = env.posted[0]?.message
    if (initMsg?.type === 'init') {
      expect(initMsg.effect.mode).toBe('blur')
      expect(initMsg.effect.blurIntensity).toBe('high')
      expect(initMsg.initialTier).toBe('high')
      expect(initMsg.modelSource).toEqual(getDefaultModelUrls())
    }
    expect(env.posted[1]?.message.type).toBe('start')

    await session.setEffect({ blur: 'slight', bokehHighlightBoost: 0.7 })
    const effectMsg = env.posted[2]?.message
    expect(effectMsg?.type).toBe('effect')
    if (effectMsg?.type === 'effect') {
      expect(effectMsg.effect.blurIntensity).toBe('slight')
      expect(effectMsg.effect.bokehHighlightBoost).toBe(0.7)
    }

    session.setPaused(true)
    expect(env.posted[3]?.message).toEqual({ type: 'paused', paused: true })

    session.resetMatte()
    expect(env.posted[4]?.message).toEqual({ type: 'reset-matte' })

    const fakeBitmap = { close: vi.fn() } as unknown as ImageBitmap
    vi.stubGlobal('ImageBitmap', fakeBitmap.constructor)
    await session.setBackground(fakeBitmap)
    expect(env.posted[5]?.message.type).toBe('effect')
    if (env.posted[5]?.message.type === 'effect') {
      expect(env.posted[5].message.effect.mode).toBe('image')
    }
    expect(env.posted[6]?.message).toEqual({ type: 'background', bitmap: fakeBitmap })
    expect(env.posted[6]?.transfer).toEqual([fakeBitmap])

    await session.setBackground(null)
    expect(env.posted[7]?.message.type).toBe('effect')
    if (env.posted[7]?.message.type === 'effect') {
      expect(env.posted[7].message.effect.mode).toBe('none')
    }
    expect(env.posted[8]?.message).toEqual({ type: 'background', bitmap: null })

    session.dispose()
    expect(env.isTerminated()).toBe(true)
  })

  it('honors custom modelBaseUrl override', async () => {
    const env = createFakeWorkerEnv()
    const session = await createDodo(env.inputStream, {
      modelBaseUrl: 'https://assets.example.com/dodo-models',
      createWorker: env.createWorker,
    })

    const initMsg = env.posted[0]?.message
    expect(initMsg?.type).toBe('init')
    if (initMsg?.type === 'init') {
      expect(initMsg.modelBaseUrl).toBe('https://assets.example.com/dodo-models')
      expect(initMsg.modelSource).toBe('https://assets.example.com/dodo-models')
    }

    session.dispose()
  })
})
