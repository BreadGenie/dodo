import type {
  PerformanceTier,
  PipelineBackend,
  PipelineTelemetry,
  TransportKind,
  WebRTCVideoStats,
} from './types'

const DEFAULT_CAPACITY = 120

export interface RecordFrameOptions {
  ranInference?: boolean
  skippedInference?: boolean
  motionPromoted?: boolean
  nowMs?: number
}

export class TelemetryTracker {
  private readonly samples: Float64Array
  private readonly timestamps: Float64Array
  private readonly inferTimestamps: Float64Array
  private writeIndex = 0
  private count = 0
  private inferWriteIndex = 0
  private inferCount = 0
  private droppedFrames = 0
  private inferSkips = 0
  private motionPromotions = 0
  private tierShifts = 0
  private backend: PipelineBackend = 'passthrough'
  private transport: TransportKind = 'rvfc-canvas'
  private tier: PerformanceTier = 'high'
  private readonly scratch: Float64Array

  constructor(capacity = DEFAULT_CAPACITY) {
    const size = Math.max(1, Math.floor(capacity))
    this.samples = new Float64Array(size)
    this.timestamps = new Float64Array(size)
    this.inferTimestamps = new Float64Array(size)
    this.scratch = new Float64Array(size)
  }

  setBackend(backend: PipelineBackend): void {
    this.backend = backend
  }

  setTransport(transport: TransportKind): void {
    this.transport = transport
  }

  setTier(tier: PerformanceTier): void {
    this.tier = tier
  }

  recordTierShift(tier: PerformanceTier): void {
    if (this.tier !== tier) {
      this.tier = tier
      this.tierShifts += 1
    }
  }

  getTierShifts(): number {
    return this.tierShifts
  }

  recordDrop(count = 1): void {
    if (count > 0) {
      this.droppedFrames += count
    }
  }

  recordFrame(frameTimeMs: number, options: RecordFrameOptions = {}): void {
    const nowMs = options.nowMs ?? performance.now()
    const value = Number.isFinite(frameTimeMs) && frameTimeMs >= 0 ? frameTimeMs : 0
    this.samples[this.writeIndex] = value
    this.timestamps[this.writeIndex] = nowMs
    this.writeIndex = (this.writeIndex + 1) % this.samples.length
    if (this.count < this.samples.length) {
      this.count += 1
    }

    if (options.ranInference) {
      this.inferTimestamps[this.inferWriteIndex] = nowMs
      this.inferWriteIndex = (this.inferWriteIndex + 1) % this.inferTimestamps.length
      if (this.inferCount < this.inferTimestamps.length) {
        this.inferCount += 1
      }
    }
    if (options.skippedInference) {
      this.inferSkips += 1
    }
    if (options.motionPromoted) {
      this.motionPromotions += 1
    }
  }

  getSampleCount(): number {
    return this.count
  }

  getPercentile(percentile: number): number {
    if (this.count === 0) return 0
    for (let i = 0; i < this.count; i += 1) {
      this.scratch[i] = this.samples[i]
    }
    const view = this.scratch.subarray(0, this.count)
    view.sort()
    const clamped = Math.max(0, Math.min(100, percentile))
    const rank = Math.ceil((clamped / 100) * this.count) - 1
    const index = Math.max(0, Math.min(this.count - 1, rank))
    return view[index]
  }

  private computeWindowFps(buffer: Float64Array, writeIndex: number, count: number): number {
    if (count < 2) return 0
    const oldestIndex = (writeIndex - count + buffer.length) % buffer.length
    const newestIndex = (writeIndex - 1 + buffer.length) % buffer.length
    const spanMs = buffer[newestIndex] - buffer[oldestIndex]
    if (spanMs <= 0) return 0
    return ((count - 1) * 1000) / spanMs
  }

  snapshot(): PipelineTelemetry {
    return {
      backend: this.backend,
      transport: this.transport,
      tier: this.tier,
      fps: this.computeWindowFps(this.timestamps, this.writeIndex, this.count),
      inferFps: this.computeWindowFps(this.inferTimestamps, this.inferWriteIndex, this.inferCount),
      frameTimeMsP50: this.getPercentile(50),
      frameTimeMsP95: this.getPercentile(95),
      droppedFrames: this.droppedFrames,
      inferSkips: this.inferSkips,
      motionPromotions: this.motionPromotions,
    }
  }

  reset(): void {
    this.samples.fill(0)
    this.timestamps.fill(0)
    this.inferTimestamps.fill(0)
    this.writeIndex = 0
    this.count = 0
    this.inferWriteIndex = 0
    this.inferCount = 0
    this.droppedFrames = 0
    this.inferSkips = 0
    this.motionPromotions = 0
    this.tierShifts = 0
  }
}

interface OutboundVideoRtpReport {
  type?: string
  kind?: string
  mediaType?: string
  framesPerSecond?: number
  framesEncoded?: number
  totalEncodeTime?: number
  qualityLimitationReason?: string
}

function isOutboundVideoReport(value: OutboundVideoRtpReport): boolean {
  return value.type === 'outbound-rtp' && (value.kind === 'video' || value.mediaType === 'video')
}

export async function collectWebRTCVideoStats(
  pc: RTCPeerConnection,
): Promise<WebRTCVideoStats | null> {
  const stats = await pc.getStats()
  let result: WebRTCVideoStats | null = null
  stats.forEach((report: OutboundVideoRtpReport) => {
    if (result !== null || !isOutboundVideoReport(report)) return
    result = {
      framesPerSecond: typeof report.framesPerSecond === 'number' ? report.framesPerSecond : null,
      framesEncoded: typeof report.framesEncoded === 'number' ? report.framesEncoded : 0,
      totalEncodeTime: typeof report.totalEncodeTime === 'number' ? report.totalEncodeTime : 0,
      qualityLimitationReason:
        typeof report.qualityLimitationReason === 'string'
          ? report.qualityLimitationReason
          : 'none',
    }
  })
  return result
}
