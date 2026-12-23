import type { ModelSource, ModelUrls } from './types'

export function getDefaultModelUrls(): ModelUrls {
  return {
    manifestUrl: new URL('../models/manifest.json', import.meta.url).href,
    weightsUrl: new URL('../models/micromatte-v3.fp16.bin', import.meta.url).href,
  }
}

export interface ResolvedModelSource {
  readonly cacheKey: string
  readonly manifestUrl: string
  readonly resolveWeightsUrl: (weightsFile: string) => string
}

export function resolveModelSource(source?: ModelSource): ResolvedModelSource {
  if (!source) {
    const defaults = getDefaultModelUrls()
    return {
      cacheKey: `${defaults.manifestUrl}|${defaults.weightsUrl}`,
      manifestUrl: defaults.manifestUrl,
      resolveWeightsUrl: () => defaults.weightsUrl,
    }
  }
  if (typeof source === 'string') {
    const normalizedBase = source.replace(/\/+$/, '')
    return {
      cacheKey: normalizedBase,
      manifestUrl: `${normalizedBase}/manifest.json`,
      resolveWeightsUrl: (weightsFile: string) => `${normalizedBase}/${weightsFile}`,
    }
  }
  return {
    cacheKey: `${source.manifestUrl}|${source.weightsUrl}`,
    manifestUrl: source.manifestUrl,
    resolveWeightsUrl: () => source.weightsUrl,
  }
}
