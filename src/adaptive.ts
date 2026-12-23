import type { CompositorEffectConfig, CoverTransform, PerformanceTier, TierConfig } from './types'

export const FRAME_BUDGET_MS = 33.3
export const STEP_DOWN_THRESHOLD_MS = 22
export const STEP_DOWN_HOLD_MS = 2000
export const STEP_UP_THRESHOLD_MS = 12
export const STEP_UP_HOLD_MS = 5000
export const EMA_TAU_MS = 1000
export const MOTION_HOLD_MS = 500
export const DEFAULT_MOTION_THRESHOLD = 0.010

const TIER_ORDER: readonly PerformanceTier[] = ['high', 'balanced', 'eco']

export const TIER_CONFIGS: Readonly<Record<PerformanceTier, TierConfig>> = {
  high: {
    tier: 'high',
    inferWidth: 320,
    inferHeight: 192,
    fgfWidth: 640,
    fgfHeight: 360,
    blurMode: 'vogel-bokeh',
    baseInferFps: 15,
  },
  balanced: {
    tier: 'balanced',
    inferWidth: 256,
    inferHeight: 144,
    fgfWidth: 480,
    fgfHeight: 270,
    blurMode: 'dual-kawase',
    baseInferFps: 15,
  },
  eco: {
    tier: 'eco',
    inferWidth: 192,
    inferHeight: 112,
    fgfWidth: 320,
    fgfHeight: 180,
    blurMode: 'dual-kawase',
    baseInferFps: 15,
  },
}

export interface AdaptiveQualityOptions {
  initialTier?: PerformanceTier
  motionThreshold?: number
  motionHoldMs?: number
  stepDownThresholdMs?: number
  stepDownHoldMs?: number
  stepUpThresholdMs?: number
  stepUpHoldMs?: number
  emaTauMs?: number
}

export class AdaptiveQualityController {
  private tierIndex: number
  private emaFrameTimeMs = 0
  private hasSample = false
  private overBudgetMs = 0
  private underBudgetMs = 0
  private lastInferTimestampMs = -Infinity
  private motionHoldUntilMs = -Infinity
  private motionPromotions = 0
  private tierShifts = 0

  private readonly motionThreshold: number
  private readonly motionHoldMs: number
  private readonly stepDownThresholdMs: number
  private readonly stepDownHoldMs: number
  private readonly stepUpThresholdMs: number
  private readonly stepUpHoldMs: number
  private readonly emaTauMs: number

  constructor(options: AdaptiveQualityOptions = {}) {
    const initialTier = options.initialTier ?? 'high'
    const index = TIER_ORDER.indexOf(initialTier)
    this.tierIndex = index === -1 ? 0 : index
    this.motionThreshold = options.motionThreshold ?? DEFAULT_MOTION_THRESHOLD
    this.motionHoldMs = options.motionHoldMs ?? MOTION_HOLD_MS
    this.stepDownThresholdMs = options.stepDownThresholdMs ?? STEP_DOWN_THRESHOLD_MS
    this.stepDownHoldMs = options.stepDownHoldMs ?? STEP_DOWN_HOLD_MS
    this.stepUpThresholdMs = options.stepUpThresholdMs ?? STEP_UP_THRESHOLD_MS
    this.stepUpHoldMs = options.stepUpHoldMs ?? STEP_UP_HOLD_MS
    this.emaTauMs = options.emaTauMs ?? EMA_TAU_MS
  }

  getTier(): PerformanceTier {
    return TIER_ORDER[this.tierIndex]
  }

  getConfig(): TierConfig {
    return TIER_CONFIGS[this.getTier()]
  }

  getEmaFrameTimeMs(): number {
    return this.emaFrameTimeMs
  }

  getMotionPromotions(): number {
    return this.motionPromotions
  }

  getTierShifts(): number {
    return this.tierShifts
  }

  recordFrame(frameTimeMs: number, elapsedMs = FRAME_BUDGET_MS): boolean {
    const safeFrameMs = Number.isFinite(frameTimeMs) && frameTimeMs >= 0 ? frameTimeMs : 0
    const safeElapsedMs = Number.isFinite(elapsedMs) && elapsedMs > 0 ? elapsedMs : FRAME_BUDGET_MS

    if (!this.hasSample) {
      this.emaFrameTimeMs = safeFrameMs
      this.hasSample = true
    } else {
      const alpha = 1 - Math.exp(-safeElapsedMs / this.emaTauMs)
      this.emaFrameTimeMs += (safeFrameMs - this.emaFrameTimeMs) * alpha
    }

    if (this.emaFrameTimeMs > this.stepDownThresholdMs) {
      this.underBudgetMs = 0
      this.overBudgetMs += safeElapsedMs
      if (this.overBudgetMs >= this.stepDownHoldMs && this.tierIndex < TIER_ORDER.length - 1) {
        this.tierIndex += 1
        this.tierShifts += 1
        this.overBudgetMs = 0
        return true
      }
      return false
    }

    if (this.emaFrameTimeMs < this.stepUpThresholdMs) {
      this.overBudgetMs = 0
      this.underBudgetMs += safeElapsedMs
      if (this.underBudgetMs >= this.stepUpHoldMs && this.tierIndex > 0) {
        this.tierIndex -= 1
        this.tierShifts += 1
        this.underBudgetMs = 0
        return true
      }
      return false
    }

    this.overBudgetMs = 0
    this.underBudgetMs = 0
    return false
  }

  recordMotion(dLuma: number, nowMs: number): boolean {
    const wasPromoted = nowMs < this.motionHoldUntilMs
    if (Number.isFinite(dLuma) && dLuma > this.motionThreshold) {
      this.motionHoldUntilMs = nowMs + this.motionHoldMs
      if (!wasPromoted && this.getConfig().baseInferFps === 15) {
        this.motionPromotions += 1
      }
      return true
    }
    return nowMs < this.motionHoldUntilMs
  }

  getEffectiveInferFps(nowMs: number): 15 | 30 {
    const base = this.getConfig().baseInferFps
    if (base === 30) return 30
    return nowMs < this.motionHoldUntilMs ? 30 : 15
  }

  shouldRunInference(nowMs: number, force = false): boolean {
    if (force) {
      this.lastInferTimestampMs = nowMs
      return true
    }
    const targetFps = this.getEffectiveInferFps(nowMs)
    const minIntervalMs = 1000 / targetFps
    if (nowMs - this.lastInferTimestampMs >= minIntervalMs) {
      this.lastInferTimestampMs = nowMs
      return true
    }
    return false
  }

  reset(tier?: PerformanceTier): void {
    if (tier !== undefined) {
      const index = TIER_ORDER.indexOf(tier)
      this.tierIndex = index === -1 ? 0 : index
    }
    this.emaFrameTimeMs = 0
    this.hasSample = false
    this.overBudgetMs = 0
    this.underBudgetMs = 0
    this.lastInferTimestampMs = -Infinity
    this.motionHoldUntilMs = -Infinity
    this.motionPromotions = 0
    this.tierShifts = 0
  }
}

export function orientTierConfig(
  config: TierConfig,
  sourceWidth: number,
  sourceHeight: number,
): TierConfig {
  if (
    Number.isFinite(sourceWidth) &&
    Number.isFinite(sourceHeight) &&
    sourceHeight > sourceWidth &&
    config.inferWidth > config.inferHeight
  ) {
    return {
      ...config,
      inferWidth: config.inferHeight,
      inferHeight: config.inferWidth,
      fgfWidth: config.fgfHeight,
      fgfHeight: config.fgfWidth,
    }
  }
  return config
}

export interface DefaultTierEnv {
  mobile?: boolean
  coarsePointer?: boolean
  userAgent?: string
}

interface NavigatorWithUaData {
  userAgent?: string
  userAgentData?: { mobile?: boolean }
}

export function detectDefaultTier(env?: DefaultTierEnv): PerformanceTier {
  if (env) {
    if (env.mobile === true || env.coarsePointer === true) {
      return 'balanced'
    }
    if (env.userAgent && /Android|iPhone|iPad|iPod|Mobile/i.test(env.userAgent)) {
      return 'balanced'
    }
    return 'high'
  }

  const nav: NavigatorWithUaData | null = typeof navigator !== 'undefined' ? navigator : null
  if (nav?.userAgentData?.mobile === true) {
    return 'balanced'
  }
  if (typeof globalThis.matchMedia === 'function') {
    try {
      if (globalThis.matchMedia('(pointer: coarse)').matches) {
        return 'balanced'
      }
    } catch {
      return 'high'
    }
  }
  if (nav?.userAgent && /Android|iPhone|iPad|iPod|Mobile/i.test(nav.userAgent)) {
    return 'balanced'
  }
  return 'high'
}

export function computeCoverTransform(
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
): CoverTransform {
  if (
    !Number.isFinite(srcW) ||
    !Number.isFinite(srcH) ||
    !Number.isFinite(dstW) ||
    !Number.isFinite(dstH) ||
    srcW <= 0 ||
    srcH <= 0 ||
    dstW <= 0 ||
    dstH <= 0
  ) {
    return { scaleX: 1, scaleY: 1, offsetX: 0, offsetY: 0 }
  }

  const srcAspect = srcW / srcH
  const dstAspect = dstW / dstH

  if (dstAspect > srcAspect) {
    const scaleY = srcAspect / dstAspect
    return { scaleX: 1, scaleY, offsetX: 0, offsetY: (1 - scaleY) * 0.5 }
  }

  if (dstAspect < srcAspect) {
    const scaleX = dstAspect / srcAspect
    return { scaleX, scaleY: 1, offsetX: (1 - scaleX) * 0.5, offsetY: 0 }
  }

  return { scaleX: 1, scaleY: 1, offsetX: 0, offsetY: 0 }
}

export function resolveBlurRadiusPx(effect: CompositorEffectConfig): number {
  if (effect.blurRadius !== undefined && Number.isFinite(effect.blurRadius)) {
    return Math.max(0, Math.min(48, effect.blurRadius))
  }
  if (effect.blurIntensity === 'slight') return 8
  if (effect.blurIntensity === 'high') return 18
  if (Number.isFinite(effect.blurIntensity)) {
    const clamped = Math.max(0, Math.min(1, effect.blurIntensity))
    return clamped * 24
  }
  return 12
}
