import { fromPartial } from '@total-typescript/shoehorn'
import { describe, expect, it, vi } from 'vitest'

import {
  AdaptiveQualityController,
  computeCoverTransform,
  detectDefaultTier,
  orientTierConfig,
  resolveBlurRadiusPx,
  TIER_CONFIGS,
} from '../adaptive'
import { collectWebRTCVideoStats, TelemetryTracker } from '../benchmark'
import { AppleStyleCompositor } from '../compositor'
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
} from '../shaders/compositorGlsl'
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
} from '../shaders/compositorWgsl'
import { detectTransportSupport, FrameMailbox } from '../transport'
import type {
  GpuBuffer,
  GpuCommandEncoder,
  GpuDevice,
  GpuTexture,
  MatteProvider,
} from '../types'

const DEFAULT_EFFECT = {
  mode: 'blur' as const,
  blurIntensity: 'slight' as const,
  backgroundImageUrl: null,
  edgeWrapStrength: 0.1,
  bokehHighlightBoost: 0.8,
  ditherEnabled: true,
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

function makeFakeVideoFrame(id: number): { frame: VideoFrame; close: ReturnType<typeof vi.fn> } {
  const close = vi.fn()
  const frame = fromPartial<VideoFrame>({ timestamp: id * 1000, close })
  return { frame, close }
}

describe('AdaptiveQualityController', () => {
  it('defines expected tier resolutions and blur modes', () => {
    expect(TIER_CONFIGS.high).toEqual({
      tier: 'high',
      inferWidth: 320,
      inferHeight: 192,
      fgfWidth: 640,
      fgfHeight: 360,
      blurMode: 'vogel-bokeh',
      baseInferFps: 15,
    })
    expect(TIER_CONFIGS.balanced).toEqual({
      tier: 'balanced',
      inferWidth: 256,
      inferHeight: 144,
      fgfWidth: 480,
      fgfHeight: 270,
      blurMode: 'dual-kawase',
      baseInferFps: 15,
    })
    expect(TIER_CONFIGS.eco).toEqual({
      tier: 'eco',
      inferWidth: 192,
      inferHeight: 112,
      fgfWidth: 320,
      fgfHeight: 180,
      blurMode: 'dual-kawase',
      baseInferFps: 15,
    })
  })

  it('ignores isolated spikes and steps down only after sustained >22ms for 2s', () => {
    const controller = new AdaptiveQualityController({ initialTier: 'high' })

    expect(controller.recordFrame(30, 500)).toBe(false)
    expect(controller.getTier()).toBe('high')

    expect(controller.recordFrame(30, 1000)).toBe(false)
    expect(controller.getTier()).toBe('high')

    expect(controller.recordFrame(30, 499)).toBe(false)
    expect(controller.getTier()).toBe('high')

    expect(controller.recordFrame(30, 1)).toBe(true)
    expect(controller.getTier()).toBe('balanced')

    expect(controller.recordFrame(30, 1999)).toBe(false)
    expect(controller.getTier()).toBe('balanced')
    expect(controller.recordFrame(30, 1)).toBe(true)
    expect(controller.getTier()).toBe('eco')

    expect(controller.recordFrame(30, 3000)).toBe(false)
    expect(controller.getTier()).toBe('eco')
    expect(controller.getTierShifts()).toBe(2)
  })

  it('requires sustained <12ms for 5s to step up and holds inside 12-22ms deadband', () => {
    const controller = new AdaptiveQualityController({ initialTier: 'eco' })

    expect(controller.recordFrame(16, 10000)).toBe(false)
    expect(controller.getTier()).toBe('eco')

    expect(controller.recordFrame(8, 3000)).toBe(false)
    expect(controller.getTier()).toBe('eco')

    expect(controller.recordFrame(15, 2000)).toBe(false)
    expect(controller.getTier()).toBe('eco')

    for (let i = 0; i < 40; i += 1) {
      controller.recordFrame(6, 100)
    }
    expect(controller.getTier()).toBe('eco')

    let steppedUp = false
    for (let i = 0; i < 30; i += 1) {
      if (controller.recordFrame(6, 100)) {
        steppedUp = true
        break
      }
    }
    expect(steppedUp).toBe(true)
    expect(controller.getTier()).toBe('balanced')
  })

  it('promotes 15fps to 30fps for 500ms on high motion then returns to 15fps', () => {
    const controller = new AdaptiveQualityController({ initialTier: 'high' })

    expect(controller.getEffectiveInferFps(0)).toBe(15)
    expect(controller.shouldRunInference(0)).toBe(true)
    expect(controller.shouldRunInference(34)).toBe(false)
    expect(controller.shouldRunInference(67)).toBe(true)

    expect(controller.recordMotion(0.08, 100)).toBe(true)
    expect(controller.getMotionPromotions()).toBe(1)
    expect(controller.getEffectiveInferFps(100)).toBe(30)
    expect(controller.getEffectiveInferFps(599)).toBe(30)

    expect(controller.shouldRunInference(100.5)).toBe(true)
    expect(controller.shouldRunInference(134)).toBe(true)

    expect(controller.recordMotion(0.09, 250)).toBe(true)
    expect(controller.getMotionPromotions()).toBe(1)

    expect(controller.getEffectiveInferFps(749)).toBe(30)
    expect(controller.getEffectiveInferFps(750)).toBe(15)
    expect(controller.shouldRunInference(784)).toBe(true)
    expect(controller.shouldRunInference(818)).toBe(false)
  })
  it('swaps infer and fgf dimensions for portrait frames while keeping landscape unchanged', () => {
    const portraitHigh = orientTierConfig(TIER_CONFIGS.high, 720, 1280)
    expect(portraitHigh.inferWidth).toBe(192)
    expect(portraitHigh.inferHeight).toBe(320)
    expect(portraitHigh.fgfWidth).toBe(360)
    expect(portraitHigh.fgfHeight).toBe(640)

    const landscapeHigh = orientTierConfig(TIER_CONFIGS.high, 1280, 720)
    expect(landscapeHigh).toBe(TIER_CONFIGS.high)

    const squareHigh = orientTierConfig(TIER_CONFIGS.high, 720, 720)
    expect(squareHigh).toBe(TIER_CONFIGS.high)
  })

  it('defaults mobile environments to balanced tier and desktop to high tier', () => {
    expect(detectDefaultTier({ mobile: true })).toBe('balanced')
    expect(detectDefaultTier({ coarsePointer: true })).toBe('balanced')
    expect(
      detectDefaultTier({
        userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15',
      }),
    ).toBe('balanced')
    expect(
      detectDefaultTier({
        mobile: false,
        coarsePointer: false,
        userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
      }),
    ).toBe('high')
  })
})

describe('computeCoverTransform', () => {
  it('fills height and crops width centered for landscape source in portrait viewport', () => {
    const t = computeCoverTransform(1600, 900, 900, 1600)
    expect(t.scaleY).toBeCloseTo(1, 6)
    expect(t.offsetY).toBeCloseTo(0, 6)
    expect(t.scaleX).toBeCloseTo(81 / 256, 6)
    expect(t.offsetX).toBeCloseTo((1 - 81 / 256) * 0.5, 6)
    expect(t.offsetX + t.scaleX).toBeLessThanOrEqual(1)
    expect(t.offsetX).toBeGreaterThanOrEqual(0)
  })

  it('fills width and crops height centered for portrait source in landscape viewport', () => {
    const t = computeCoverTransform(900, 1600, 1600, 900)
    expect(t.scaleX).toBeCloseTo(1, 6)
    expect(t.offsetX).toBeCloseTo(0, 6)
    expect(t.scaleY).toBeCloseTo(81 / 256, 6)
    expect(t.offsetY).toBeCloseTo((1 - 81 / 256) * 0.5, 6)
    expect(t.offsetY + t.scaleY).toBeLessThanOrEqual(1)
    expect(t.offsetY).toBeGreaterThanOrEqual(0)
  })

  it('returns identity for matching aspect ratios and invalid sizes', () => {
    expect(computeCoverTransform(1280, 720, 640, 360)).toEqual({
      scaleX: 1,
      scaleY: 1,
      offsetX: 0,
      offsetY: 0,
    })
    expect(computeCoverTransform(0, 720, 1280, 720)).toEqual({
      scaleX: 1,
      scaleY: 1,
      offsetX: 0,
      offsetY: 0,
    })
    expect(computeCoverTransform(Number.NaN, 720, 1280, 720)).toEqual({
      scaleX: 1,
      scaleY: 1,
      offsetX: 0,
      offsetY: 0,
    })
  })
})

describe('resolveBlurRadiusPx', () => {
  it('maps presets, numeric intensity, and explicit radius', () => {
    const base = {
      mode: 'blur' as const,
      backgroundImageUrl: null,
      edgeWrapStrength: 0.1,
      bokehHighlightBoost: 0.8,
      ditherEnabled: true,
    }
    expect(resolveBlurRadiusPx({ ...base, blurIntensity: 'slight' })).toBe(8)
    expect(resolveBlurRadiusPx({ ...base, blurIntensity: 'high' })).toBe(18)
    expect(resolveBlurRadiusPx({ ...base, blurIntensity: 0.5 })).toBe(12)
    expect(resolveBlurRadiusPx({ ...base, blurIntensity: 'slight', blurRadius: 32 })).toBe(32)
  })
})

describe('FrameMailbox', () => {
  it('closes the superseded unread frame immediately and retains the newest', () => {
    const mailbox = new FrameMailbox()
    const first = makeFakeVideoFrame(1)
    const second = makeFakeVideoFrame(2)

    expect(mailbox.push(first.frame)).toBe(false)
    expect(first.close).not.toHaveBeenCalled()
    expect(mailbox.hasPending()).toBe(true)

    expect(mailbox.push(second.frame)).toBe(true)
    expect(first.close).toHaveBeenCalledTimes(1)
    expect(second.close).not.toHaveBeenCalled()
    expect(mailbox.getDroppedCount()).toBe(1)

    expect(mailbox.take()).toBe(second.frame)
    expect(mailbox.hasPending()).toBe(false)
    expect(mailbox.take()).toBeNull()
  })

  it('closes pending and future frames after close()', () => {
    const mailbox = new FrameMailbox()
    const pending = makeFakeVideoFrame(1)
    const late = makeFakeVideoFrame(2)

    mailbox.push(pending.frame)
    mailbox.close()
    expect(pending.close).toHaveBeenCalledTimes(1)
    expect(mailbox.hasPending()).toBe(false)

    expect(mailbox.push(late.frame)).toBe(true)
    expect(late.close).toHaveBeenCalledTimes(1)
    expect(mailbox.getDroppedCount()).toBe(1)
  })
})

describe('detectTransportSupport', () => {
  it('prefers W3C VideoTrackGenerator when available', () => {
    const fakeProcessor = class {
      readonly readable = new ReadableStream<VideoFrame>()
    }
    const fakeGenerator = class extends EventTarget {
      readonly writable = new WritableStream<VideoFrame>()
    }
    const support = detectTransportSupport(
      fromPartial({
        MediaStreamTrackProcessor: fakeProcessor,
        VideoTrackGenerator: fakeGenerator,
        MediaStreamTrackGenerator: fakeGenerator,
        OffscreenCanvas: class {},
        Worker: class {},
      }),
    )
    expect(support.kind).toBe('worker-breakout')
    expect(support.generatorApi).toBe('video-track-generator')
  })

  it('uses MediaStreamTrackGenerator when VideoTrackGenerator is absent', () => {
    const fakeProcessor = class {
      readonly readable = new ReadableStream<VideoFrame>()
    }
    const fakeGenerator = class extends EventTarget {
      readonly writable = new WritableStream<VideoFrame>()
    }
    const support = detectTransportSupport(
      fromPartial({
        MediaStreamTrackProcessor: fakeProcessor,
        MediaStreamTrackGenerator: fakeGenerator,
        OffscreenCanvas: class {},
        Worker: class {},
      }),
    )
    expect(support.kind).toBe('worker-breakout')
    expect(support.generatorApi).toBe('media-stream-track-generator')
  })

  it('falls back to rvfc-canvas when breakout-box APIs are missing', () => {
    const support = detectTransportSupport({})
    expect(support.kind).toBe('rvfc-canvas')
    expect(support.generatorApi).toBe('none')
  })
})

describe('TelemetryTracker', () => {
  it('computes p50 and p95 percentiles accurately including ring buffer wraparound', () => {
    const tracker = new TelemetryTracker(20)
    tracker.setBackend('webgpu')
    tracker.setTransport('worker-breakout')
    tracker.setTier('high')

    for (let i = 1; i <= 20; i += 1) {
      const value = 21 - i
      tracker.recordFrame(value, {
        nowMs: i * 33,
        ranInference: i % 2 === 0,
        skippedInference: i % 2 === 1,
        motionPromoted: i === 10,
      })
    }

    const firstSnap = tracker.snapshot()
    expect(firstSnap.frameTimeMsP50).toBe(10)
    expect(firstSnap.frameTimeMsP95).toBe(19)
    expect(firstSnap.fps).toBeGreaterThan(29)
    expect(firstSnap.fps).toBeLessThan(31)
    expect(firstSnap.inferFps).toBeGreaterThan(14)
    expect(firstSnap.inferFps).toBeLessThan(16)
    expect(firstSnap.inferSkips).toBe(10)
    expect(firstSnap.motionPromotions).toBe(1)

    for (let i = 1; i <= 20; i += 1) {
      tracker.recordFrame(100 + i, { nowMs: 1000 + i * 33 })
    }
    const wrappedSnap = tracker.snapshot()
    expect(wrappedSnap.frameTimeMsP50).toBe(110)
    expect(wrappedSnap.frameTimeMsP95).toBe(119)
    expect(tracker.getSampleCount()).toBe(20)
  })
})

describe('collectWebRTCVideoStats', () => {
  it('extracts outbound video RTP stats and ignores unrelated reports', async () => {
    const reports = new Map<string, object>([
      [
        'audio-out',
        { type: 'outbound-rtp', kind: 'audio', framesEncoded: 999, totalEncodeTime: 99 },
      ],
      ['video-in', { type: 'inbound-rtp', kind: 'video', framesPerSecond: 12 }],
      [
        'video-out',
        {
          type: 'outbound-rtp',
          kind: 'video',
          framesPerSecond: 29.5,
          framesEncoded: 420,
          totalEncodeTime: 3.25,
          qualityLimitationReason: 'cpu',
        },
      ],
    ])
    const pc = fromPartial<RTCPeerConnection>({
      getStats: vi.fn(async () => fromPartial<RTCStatsReport>(reports)),
    })

    const stats = await collectWebRTCVideoStats(pc)
    expect(stats).toEqual({
      framesPerSecond: 29.5,
      framesEncoded: 420,
      totalEncodeTime: 3.25,
      qualityLimitationReason: 'cpu',
    })
  })

  it('returns null when no outbound video report exists', async () => {
    const reports = new Map<string, object>([['audio-out', { type: 'outbound-rtp', kind: 'audio' }]])
    const pc = fromPartial<RTCPeerConnection>({
      getStats: vi.fn(async () => fromPartial<RTCStatsReport>(reports)),
    })
    expect(await collectWebRTCVideoStats(pc)).toBeNull()
  })
})

describe('shader source integrity', () => {
  it('exports valid WGSL compute and render shaders with expected entry points', () => {
    const computeShaders = [
      INGEST_LINEAR_WGSL,
      FGF_STATS_WGSL,
      FGF_BOX4_H_WGSL,
      FGF_BOX4_V_WGSL,
      FGF_BOX_H_WGSL,
      FGF_BOX_V_WGSL,
      FGF_SOLVE_AB_WGSL,
      FGF_APPLY_WGSL,
      ISLAND_SEED_WGSL,
      ISLAND_GROW_WGSL,
      TEMPORAL_STABILIZE_WGSL,
      BG_PREPASS_WGSL,
      VOGEL_BOKEH_WGSL,
      VOGEL_BOKEH_UPSAMPLE_WGSL,
      DUAL_KAWASE_DOWN_WGSL,
      DUAL_KAWASE_UP_WGSL,
    ]
    for (const source of computeShaders) {
      expect(source).toContain('@compute')
      expect(source).toContain('fn main(')
      expect(hasBalancedBraces(source)).toBe(true)
    }

    expect(FGF_STATS_WGSL).toContain('sqrt(max(guideRgb, vec3f(1e-6)))')
    expect(FGF_STATS_WGSL).toContain('vec4f(g * g, g.r * g.g)')
    expect(FGF_STATS_WGSL).toContain('vec4f(g.r * g.b, g.g * g.b, 0.0, 0.0)')
    expect(FGF_SOLVE_AB_WGSL).toContain('max(params.eps, 1e-6)')
    expect(FGF_SOLVE_AB_WGSL).toContain('cRr')
    expect(FGF_SOLVE_AB_WGSL).toContain('det')
    expect(FGF_SOLVE_AB_WGSL).toContain('invDet')
    expect(FGF_SOLVE_AB_WGSL).toContain('1e-12')
    expect(FGF_APPLY_WGSL).toContain('sqrt(max(rgb, vec3f(1e-6)))')
    expect(FGF_APPLY_WGSL).toContain('dot(ab.rgb, g) + ab.a')
    expect(ISLAND_SEED_WGSL).toContain('min5')
    expect(ISLAND_SEED_WGSL).toContain('0.70')
    expect(ISLAND_SEED_WGSL).toContain('centerA')
    expect(ISLAND_SEED_WGSL).toContain('0.88')
    expect(ISLAND_SEED_WGSL).toContain('yNorm')
    expect(ISLAND_SEED_WGSL).toContain('(f32(coord.y) + 0.5) / f32(dims.y)')
    expect(ISLAND_GROW_WGSL).toContain('best * center.g')
    expect(TEMPORAL_STABILIZE_WGSL).toContain('darkBoost')
    expect(TEMPORAL_STABILIZE_WGSL).toContain('0.010')
    expect(TEMPORAL_STABILIZE_WGSL).toContain('0.038')
    expect(TEMPORAL_STABILIZE_WGSL).toContain('0.18')
    expect(TEMPORAL_STABILIZE_WGSL).toContain('0.98')
    expect(TEMPORAL_STABILIZE_WGSL).not.toContain('jumpW')

    expect(FINAL_COMPOSITE_WGSL).toContain('@vertex')
    expect(FINAL_COMPOSITE_WGSL).toContain('fn vs_main(')
    expect(FINAL_COMPOSITE_WGSL).toContain('@fragment')
    expect(FINAL_COMPOSITE_WGSL).toContain('fn fs_main(')
    expect(hasBalancedBraces(FINAL_COMPOSITE_WGSL)).toBe(true)
  })

  it('exports GLSL ES 3.00 shaders with #version 300 es headers and balanced braces', () => {
    const glslShaders = [
      FULLSCREEN_VERT_GLSL,
      INGEST_LINEAR_GLSL,
      FGF_STATS_GLSL,
      FGF_BOX4_H_GLSL,
      FGF_BOX4_V_GLSL,
      FGF_BOX_H_GLSL,
      FGF_BOX_V_GLSL,
      FGF_SOLVE_AB_GLSL,
      FGF_APPLY_GLSL,
      ISLAND_SEED_GLSL,
      ISLAND_GROW_GLSL,
      TEMPORAL_STABILIZE_GLSL,
      BG_PREPASS_GLSL,
      DUAL_KAWASE_DOWN_GLSL,
      DUAL_KAWASE_UP_GLSL,
      FINAL_COMPOSITE_GLSL,
    ]
    for (const source of glslShaders) {
      expect(source.startsWith('#version 300 es')).toBe(true)
      expect(source).toContain('precision highp float;')
      expect(source).toContain('precision highp int;')
      expect(source).toContain('void main()')
      expect(hasBalancedBraces(source)).toBe(true)
    }

    expect(FGF_STATS_GLSL).toContain('sqrt(max(texture(uGuideTex, vUv).rgb, vec3(1e-6)))')
    expect(FGF_STATS_GLSL).toContain('vec4(g * g, g.r * g.g)')
    expect(FGF_STATS_GLSL).toContain('vec4(g.r * g.b, g.g * g.b, 0.0, 0.0)')
    expect(FGF_SOLVE_AB_GLSL).toContain('max(uEps, 1e-6)')
    expect(FGF_SOLVE_AB_GLSL).toContain('cRr')
    expect(FGF_SOLVE_AB_GLSL).toContain('det')
    expect(FGF_SOLVE_AB_GLSL).toContain('invDet')
    expect(FGF_SOLVE_AB_GLSL).toContain('1e-12')
    expect(FGF_APPLY_GLSL).toContain('sqrt(max(rgb, vec3(1e-6)))')
    expect(FGF_APPLY_GLSL).toContain('dot(ab.rgb, g) + ab.a')
    expect(ISLAND_SEED_GLSL).toContain('min5')
    expect(ISLAND_SEED_GLSL).toContain('0.70')
    expect(ISLAND_SEED_GLSL).toContain('centerA')
    expect(ISLAND_SEED_GLSL).toContain('0.88')
    expect(ISLAND_SEED_GLSL).toContain('yNorm')
    expect(ISLAND_SEED_GLSL).toContain('1.0 - (float(coord.y) + 0.5) / float(dims.y)')
    expect(ISLAND_GROW_GLSL).toContain('best * center.g')
    expect(TEMPORAL_STABILIZE_GLSL).toContain('darkBoost')
    expect(TEMPORAL_STABILIZE_GLSL).toContain('0.010')
    expect(TEMPORAL_STABILIZE_GLSL).toContain('0.038')
    expect(TEMPORAL_STABILIZE_GLSL).toContain('0.18')
    expect(TEMPORAL_STABILIZE_GLSL).toContain('0.98')
    expect(TEMPORAL_STABILIZE_GLSL).not.toContain('jumpW')
  })
})

describe('AppleStyleCompositor FGF configuration', () => {
  it('uploads default eps 2e-3 for WebGPU and handles half-res and full-res mattes', async () => {
    const bufferWrites: Array<{
      label: string | undefined
      data: Float32Array | Int32Array | Uint32Array
    }> = []
    const bufferLabels = new WeakMap<GpuBuffer, string | undefined>()
    let allocatedTextures = 0
    let destroyedTextures = 0
    let allocatedBuffers = 0
    let destroyedBuffers = 0
    const createdTextureLabels: Array<string | undefined> = []
    const fakeBuffer = (size: number, label?: string): GpuBuffer => {
      allocatedBuffers += 1
      const buf = fromPartial<GpuBuffer>({
        size,
        mapState: 'unmapped',
        mapAsync: async () => {},
        getMappedRange: () => new ArrayBuffer(size),
        unmap: () => {},
        destroy: () => {
          destroyedBuffers += 1
        },
      })
      bufferLabels.set(buf, label)
      return buf
    }
    const fakeTexture = (width: number, height: number, label?: string, track = true): GpuTexture => {
      if (track) {
        allocatedTextures += 1
        createdTextureLabels.push(label)
      }
      return fromPartial<GpuTexture>({
        width,
        height,
        createView: () => ({}),
        destroy: () => {
          if (track) destroyedTextures += 1
        },
      })
    }
    const fakePass = {
      setPipeline: () => {},
      setBindGroup: () => {},
      dispatchWorkgroups: () => {},
      draw: () => {},
      end: () => {},
    }
    const fakeEncoder = fromPartial<GpuCommandEncoder>({
      clearBuffer: () => {},
      beginComputePass: () => fakePass,
      beginRenderPass: () => fakePass,
      copyBufferToBuffer: () => {},
      finish: () => ({}),
    })
    const fakeDevice = fromPartial<GpuDevice>({
      lost: new Promise(() => {}),
      createShaderModule: () => ({}),
      createSampler: () => ({}),
      createTexture: ({ size, label }) => fakeTexture(size.width, size.height, label, true),
      createBuffer: ({ size, label }) => fakeBuffer(size, label),
      createBindGroup: () => ({}),
      createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
      createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
      createCommandEncoder: () => fakeEncoder,
      importExternalTexture: () => ({}),
      destroy: () => {},
      queue: {
        submit: () => {},
        writeTexture: () => {},
        copyExternalImageToTexture: () => {},
        writeBuffer: (buffer, _offset, data) => {
          if (
            data instanceof Float32Array ||
            data instanceof Int32Array ||
            data instanceof Uint32Array
          ) {
            bufferWrites.push({ label: bufferLabels.get(buffer), data: data.slice() })
          }
        },
      },
    })
    const fakeContext = {
      configure: () => {},
      getCurrentTexture: () => fakeTexture(640, 360, 'swapchain', false),
      unconfigure: () => {},
    }
    const fakeCanvas = fromPartial<OffscreenCanvas>({
      width: 640,
      height: 360,
      getContext: (id: string) => (id === 'webgpu' ? fakeContext : null),
    })

    const originalNavigatorDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'navigator')
    Object.defineProperty(globalThis, 'navigator', {
      configurable: true,
      value: {
        gpu: {
          getPreferredCanvasFormat: () => 'bgra8unorm',
          requestAdapter: async () => ({ requestDevice: async () => fakeDevice }),
        },
      },
    })
    try {
      const compositor = new AppleStyleCompositor()
      const backend = await compositor.init(fakeCanvas, { preferredBackend: 'webgpu' })
      expect(backend).toBe('webgpu')

      const boxWrite = bufferWrites.find((entry) => entry.label === 'fgf-box-params')
      expect(boxWrite).toBeDefined()
      expect(boxWrite?.data[0]).toBe(2)

      const solveWrite = bufferWrites.find((entry) => entry.label === 'fgf-solve-params')
      expect(solveWrite).toBeDefined()
      expect(solveWrite?.data[0]).toBeCloseTo(2e-3, 8)

      const frame = fromPartial<VideoFrame>({ displayWidth: 640, displayHeight: 360, close: () => {} })
      for (const size of [
        { width: 320, height: 180 },
        { width: 640, height: 360 },
      ]) {
        const provider = fromPartial<MatteProvider>({
          inferWebGPU: () => ({
            alphaTexture: fakeTexture(size.width, size.height, 'matte', false),
            width: size.width,
            height: size.height,
          }),
        })
        expect(compositor.processFrame(frame, DEFAULT_EFFECT, provider)).toBe(true)
      }

      const provider = fromPartial<MatteProvider>({
        inferWebGPU: () => ({
          alphaTexture: fakeTexture(320, 180, 'matte', false),
          width: 320,
          height: 180,
        }),
      })
      expect(compositor.processFrame(frame, DEFAULT_EFFECT, provider, true)).toBe(true)
      expect(compositor.processFrame(frame, { ...DEFAULT_EFFECT, mode: 'none' }, provider)).toBe(true)
      expect(compositor.processFrame(frame, DEFAULT_EFFECT, provider)).toBe(true)

      const temporalWrites = bufferWrites
        .filter((entry) => entry.label === 'temporal-params')
        .map((entry) => entry.data[0])
      expect(temporalWrites).toEqual([1, 1, 0, 1, 1])

      expect(createdTextureLabels).toContain('full-linear-0')
      expect(createdTextureLabels).toContain('full-linear-1')
      expect(createdTextureLabels).toContain('island-a')
      expect(createdTextureLabels).toContain('island-b')
      expect(createdTextureLabels).toContain('alpha-stable-0')
      expect(createdTextureLabels).toContain('alpha-stable-1')

      compositor.dispose()
      expect(destroyedTextures).toBe(allocatedTextures)
      expect(destroyedBuffers).toBe(allocatedBuffers)
    } finally {
      if (originalNavigatorDescriptor) {
        Object.defineProperty(globalThis, 'navigator', originalNavigatorDescriptor)
      } else {
        Reflect.deleteProperty(globalThis, 'navigator')
      }
    }
  })

  it('uploads default radius 2 and uEps 2e-3 for WebGL2 and handles half-res and full-res mattes', async () => {
    const uniform1fCalls: Array<{ name: string; value: number }> = []
    const uniform1iCalls: Array<{ name: string; value: number }> = []
    const locationNames = new WeakMap<WebGLUniformLocation, string>()
    const drawBuffersCalls: number[][] = []
    let allocatedTextures = 0
    let deletedTextures = 0
    let allocatedFbos = 0
    let deletedFbos = 0
    let allocatedPrograms = 0
    let deletedPrograms = 0
    const viewportCalls: Array<[number, number]> = []

    const fakeGl = fromPartial<WebGL2RenderingContext>({
      VERTEX_SHADER: 0x8b31,
      FRAGMENT_SHADER: 0x8b30,
      COMPILE_STATUS: 0x8b81,
      LINK_STATUS: 0x8b82,
      TEXTURE_2D: 0x0de1,
      TEXTURE0: 0x84c0,
      TEXTURE_WRAP_S: 0x2802,
      TEXTURE_WRAP_T: 0x2803,
      TEXTURE_MIN_FILTER: 0x2801,
      TEXTURE_MAG_FILTER: 0x2800,
      CLAMP_TO_EDGE: 0x812f,
      LINEAR: 0x2601,
      RGBA: 0x1908,
      RGBA8: 0x8058,
      RGBA16F: 0x881a,
      HALF_FLOAT: 0x140b,
      UNSIGNED_BYTE: 0x1401,
      FRAMEBUFFER: 0x8d40,
      FRAMEBUFFER_COMPLETE: 0x8cd5,
      COLOR_ATTACHMENT0: 0x8ce0,
      COLOR_ATTACHMENT1: 0x8ce1,
      COLOR_ATTACHMENT2: 0x8ce2,
      COLOR_ATTACHMENT3: 0x8ce3,
      TRIANGLES: 0x0004,
      getExtension: () => ({}),
      createVertexArray: () => ({}),
      texStorage2D: () => {},
      createShader: () => ({}),
      shaderSource: () => {},
      compileShader: () => {},
      getShaderParameter: () => true,
      deleteShader: () => {},
      createProgram: () => {
        allocatedPrograms += 1
        return {}
      },
      attachShader: () => {},
      linkProgram: () => {},
      getProgramParameter: () => true,
      deleteProgram: () => {
        deletedPrograms += 1
      },
      getUniformLocation: (_program, name) => {
        const loc: WebGLUniformLocation = {}
        locationNames.set(loc, name)
        return loc
      },
      createTexture: () => {
        allocatedTextures += 1
        return {}
      },
      deleteTexture: () => {
        deletedTextures += 1
      },
      bindTexture: () => {},
      activeTexture: () => {},
      texParameteri: () => {},
      texImage2D: () => {},
      createFramebuffer: () => {
        allocatedFbos += 1
        return {}
      },
      deleteFramebuffer: () => {
        deletedFbos += 1
      },
      bindFramebuffer: () => {},
      framebufferTexture2D: () => {},
      drawBuffers: (buffers) => {
        drawBuffersCalls.push(Array.from(buffers))
      },
      checkFramebufferStatus: () => 0x8cd5,
      bindVertexArray: () => {},
      deleteVertexArray: () => {},
      useProgram: () => {},
      uniform1i: (location, value) => {
        if (location) {
          uniform1iCalls.push({ name: locationNames.get(location) ?? 'unknown', value })
        }
      },
      uniform2f: () => {},
      uniform4f: () => {},
      uniform1f: (location, value) => {
        if (location) {
          uniform1fCalls.push({ name: locationNames.get(location) ?? 'unknown', value })
        }
      },
      viewport: (_x, _y, width, height) => {
        viewportCalls.push([width, height])
      },
      drawArrays: () => {},
    })
    const fakeCanvas = fromPartial<OffscreenCanvas>({
      width: 640,
      height: 360,
      addEventListener: () => {},
      removeEventListener: () => {},
      getContext: (id: string) => (id === 'webgl2' ? fakeGl : null),
    })

    const compositor = new AppleStyleCompositor()
    const backend = await compositor.init(fakeCanvas, { preferredBackend: 'webgl2' })
    expect(backend).toBe('webgl2')

    const originalVideoFrame = globalThis.VideoFrame
    class FakeVideoFrame {
      displayWidth = 640
      displayHeight = 360
      codedWidth = 640
      codedHeight = 360
      close(): void {}
    }
    Object.defineProperty(globalThis, 'VideoFrame', {
      configurable: true,
      value: FakeVideoFrame,
    })
    try {
      const frame = fromPartial<VideoFrame>({
        displayWidth: 640,
        displayHeight: 360,
        codedWidth: 640,
        codedHeight: 360,
        close: () => {},
      })
      Object.setPrototypeOf(frame, FakeVideoFrame.prototype)
      for (const size of [
        { width: 320, height: 180 },
        { width: 640, height: 360 },
      ]) {
        const provider = fromPartial<MatteProvider>({
          inferWebGL2: () => ({
            alphaTexture: {},
            width: size.width,
            height: size.height,
          }),
        })
        expect(compositor.processFrame(frame, DEFAULT_EFFECT, provider)).toBe(true)
      }
      expect(drawBuffersCalls).toHaveLength(2)
      expect(drawBuffersCalls[0]).toEqual([0x8ce0, 0x8ce1, 0x8ce2, 0x8ce3])
      const radiusCalls = uniform1iCalls.filter((call) => call.name === 'uRadius')
      expect(radiusCalls).toHaveLength(8)
      for (const call of radiusCalls) {
        expect(call.value).toBe(2)
      }
      const epsCalls = uniform1fCalls.filter((call) => call.name === 'uEps')
      expect(epsCalls).toHaveLength(2)
      for (const call of epsCalls) {
        expect(call.value).toBeCloseTo(2e-3, 8)
      }
      const islandViewports = viewportCalls.filter(([w, h]) => w === 84 && h === 48)
      expect(islandViewports).toHaveLength(58)

      const resetCallsBefore = uniform1iCalls
        .filter((call) => call.name === 'uResetHistory')
        .map((call) => call.value)
      expect(resetCallsBefore).toEqual([1, 0])

      const resetProvider = fromPartial<MatteProvider>({
        inferWebGL2: () => ({
          alphaTexture: {},
          width: 320,
          height: 180,
        }),
      })
      expect(compositor.processFrame(frame, DEFAULT_EFFECT, resetProvider, true)).toBe(true)
      expect(compositor.processFrame(frame, { ...DEFAULT_EFFECT, mode: 'none' }, resetProvider)).toBe(true)
      expect(compositor.processFrame(frame, DEFAULT_EFFECT, resetProvider)).toBe(true)
      expect(compositor.processFrame(frame, DEFAULT_EFFECT, resetProvider)).toBe(true)

      const resetCallsAfter = uniform1iCalls
        .filter((call) => call.name === 'uResetHistory')
        .map((call) => call.value)
      expect(resetCallsAfter).toEqual([1, 0, 1, 1, 0])

      compositor.dispose()
      expect(deletedTextures).toBe(allocatedTextures)
      expect(deletedFbos).toBe(allocatedFbos)
      expect(deletedPrograms).toBe(allocatedPrograms)
    } finally {
      Object.defineProperty(globalThis, 'VideoFrame', {
        configurable: true,
        value: originalVideoFrame,
      })
    }
  })

  it('degrades gracefully on WebGL2 when RGBA16F extensions are unavailable', async () => {
    const uniform1fCalls: Array<{ name: string; value: number }> = []
    const uniform1iCalls: Array<{ name: string; value: number }> = []
    const locationNames = new WeakMap<WebGLUniformLocation, string>()
    let allocatedTextures = 0
    let deletedTextures = 0
    let allocatedFbos = 0
    let deletedFbos = 0
    let allocatedPrograms = 0
    let deletedPrograms = 0

    const fakeGl = fromPartial<WebGL2RenderingContext>({
      VERTEX_SHADER: 0x8b31,
      FRAGMENT_SHADER: 0x8b30,
      COMPILE_STATUS: 0x8b81,
      LINK_STATUS: 0x8b82,
      TEXTURE_2D: 0x0de1,
      TEXTURE0: 0x84c0,
      TEXTURE_WRAP_S: 0x2802,
      TEXTURE_WRAP_T: 0x2803,
      TEXTURE_MIN_FILTER: 0x2801,
      TEXTURE_MAG_FILTER: 0x2800,
      CLAMP_TO_EDGE: 0x812f,
      LINEAR: 0x2601,
      RGBA: 0x1908,
      RGBA8: 0x8058,
      RGBA16F: 0x881a,
      HALF_FLOAT: 0x140b,
      UNSIGNED_BYTE: 0x1401,
      FRAMEBUFFER: 0x8d40,
      FRAMEBUFFER_COMPLETE: 0x8cd5,
      COLOR_ATTACHMENT0: 0x8ce0,
      COLOR_ATTACHMENT1: 0x8ce1,
      COLOR_ATTACHMENT2: 0x8ce2,
      COLOR_ATTACHMENT3: 0x8ce3,
      TRIANGLES: 0x0004,
      getExtension: () => null,
      createVertexArray: () => ({}),
      texStorage2D: () => {},
      createShader: () => ({}),
      shaderSource: () => {},
      compileShader: () => {},
      getShaderParameter: () => true,
      deleteShader: () => {},
      createProgram: () => {
        allocatedPrograms += 1
        return {}
      },
      attachShader: () => {},
      linkProgram: () => {},
      getProgramParameter: () => true,
      deleteProgram: () => {
        deletedPrograms += 1
      },
      getUniformLocation: (_program, name) => {
        const loc: WebGLUniformLocation = {}
        locationNames.set(loc, name)
        return loc
      },
      createTexture: () => {
        allocatedTextures += 1
        return {}
      },
      deleteTexture: () => {
        deletedTextures += 1
      },
      bindTexture: () => {},
      activeTexture: () => {},
      texParameteri: () => {},
      texImage2D: () => {},
      createFramebuffer: () => {
        allocatedFbos += 1
        return {}
      },
      deleteFramebuffer: () => {
        deletedFbos += 1
      },
      bindFramebuffer: () => {},
      framebufferTexture2D: () => {},
      drawBuffers: () => {},
      checkFramebufferStatus: () => 0x8cd5,
      bindVertexArray: () => {},
      deleteVertexArray: () => {},
      useProgram: () => {},
      uniform1i: (location, value) => {
        if (location) {
          uniform1iCalls.push({ name: locationNames.get(location) ?? 'unknown', value })
        }
      },
      uniform2f: () => {},
      uniform4f: () => {},
      uniform1f: (location, value) => {
        if (location) {
          uniform1fCalls.push({ name: locationNames.get(location) ?? 'unknown', value })
        }
      },
      viewport: () => {},
      drawArrays: () => {},
    })
    const fakeCanvas = fromPartial<OffscreenCanvas>({
      width: 640,
      height: 360,
      addEventListener: () => {},
      removeEventListener: () => {},
      getContext: (id: string) => (id === 'webgl2' ? fakeGl : null),
    })

    const compositor = new AppleStyleCompositor()
    const backend = await compositor.init(fakeCanvas, { preferredBackend: 'webgl2' })
    expect(backend).toBe('webgl2')

    const originalVideoFrame = globalThis.VideoFrame
    class FakeVideoFrame {
      displayWidth = 640
      displayHeight = 360
      codedWidth = 640
      codedHeight = 360
      close(): void {}
    }
    Object.defineProperty(globalThis, 'VideoFrame', {
      configurable: true,
      value: FakeVideoFrame,
    })
    try {
      const frame = fromPartial<VideoFrame>({
        displayWidth: 640,
        displayHeight: 360,
        codedWidth: 640,
        codedHeight: 360,
        close: () => {},
      })
      Object.setPrototypeOf(frame, FakeVideoFrame.prototype)
      const provider = fromPartial<MatteProvider>({
        inferWebGL2: () => ({ alphaTexture: {}, width: 320, height: 180 }),
      })
      expect(compositor.processFrame(frame, DEFAULT_EFFECT, provider)).toBe(true)
      expect(compositor.processFrame(frame, DEFAULT_EFFECT, provider)).toBe(true)
      expect(uniform1fCalls.filter((call) => call.name === 'uEps')).toHaveLength(0)
      expect(
        uniform1iCalls.filter((call) => call.name === 'uResetHistory').map((call) => call.value),
      ).toEqual([1, 0])
      compositor.dispose()
      expect(deletedTextures).toBe(allocatedTextures)
      expect(deletedFbos).toBe(allocatedFbos)
      expect(deletedPrograms).toBe(allocatedPrograms)
    } finally {
      Object.defineProperty(globalThis, 'VideoFrame', {
        configurable: true,
        value: originalVideoFrame,
      })
    }
  })
})
