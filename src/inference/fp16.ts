import { resolveModelSource } from '../defaultModel'
import type {
  ModelArchitectureSpec,
  ModelManifest,
  ModelOpSpec,
  ModelSource,
  ModelTensorSpec,
} from '../types'

export interface LoadedModelBundle {
  readonly manifest: ModelManifest
  readonly weightsBuffer: ArrayBuffer
  readonly tensorByName: ReadonlyMap<string, ModelTensorSpec>
}

const F32_BUF = new ArrayBuffer(4)
const F32_VIEW = new Float32Array(F32_BUF)
const U32_VIEW = new Uint32Array(F32_BUF)

const bundleCache = new Map<string, Promise<LoadedModelBundle>>()
const availabilityCache = new Map<string, Promise<boolean>>()

export function float16BitsToFloat32(bits: number): number {
  const h = bits & 0xffff
  const sign = (h >>> 15) & 1
  const exp = (h >>> 10) & 0x1f
  const frac = h & 0x03ff

  if (exp === 0) {
    if (frac === 0) {
      return sign === 1 ? -0 : 0
    }
    let e = -14
    let m = frac
    while ((m & 0x0400) === 0) {
      m <<= 1
      e -= 1
    }
    m &= 0x03ff
    U32_VIEW[0] = (sign << 31) | ((e + 127) << 23) | (m << 13)
    return F32_VIEW[0]
  }

  if (exp === 0x1f) {
    if (frac === 0) {
      return sign === 1 ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY
    }
    U32_VIEW[0] = (sign << 31) | 0x7fc00000 | (frac << 13)
    return F32_VIEW[0]
  }

  U32_VIEW[0] = (sign << 31) | ((exp - 15 + 127) << 23) | (frac << 13)
  return F32_VIEW[0]
}

export function float32ToFloat16Bits(value: number): number {
  F32_VIEW[0] = value
  const bits = U32_VIEW[0]
  const sign = (bits >>> 16) & 0x8000
  const exp = (bits >>> 23) & 0xff
  const frac = bits & 0x7fffff

  if (exp === 0xff) {
    if (frac === 0) return sign | 0x7c00
    return sign | 0x7e00 | (frac >>> 13)
  }

  const halfExp = exp - 127 + 15
  if (halfExp >= 31) {
    return sign | 0x7c00
  }

  if (halfExp <= 0) {
    if (halfExp < -10) return sign
    const mantissa = (frac | 0x800000) >>> (1 - halfExp)
    const rounded = (mantissa + 0x1000) >>> 13
    return sign | rounded
  }

  const rounded = frac + 0x1000
  if ((rounded & 0x800000) !== 0) {
    if (halfExp + 1 >= 31) return sign | 0x7c00
    return sign | ((halfExp + 1) << 10)
  }
  return sign | (halfExp << 10) | (rounded >>> 13)
}

export function decodeFloat16Array(src: Uint16Array): Float32Array {
  const out = new Float32Array(src.length)
  for (let i = 0; i < src.length; i += 1) {
    out[i] = float16BitsToFloat32(src[i])
  }
  return out
}

export function encodeFloat16Array(src: Float32Array): Uint16Array {
  const out = new Uint16Array(src.length)
  for (let i = 0; i < src.length; i += 1) {
    out[i] = float32ToFloat16Bits(src[i])
  }
  return out
}

function readProp(obj: object, key: string): unknown {
  if (!Object.prototype.hasOwnProperty.call(obj, key)) return undefined
  const desc = Object.getOwnPropertyDescriptor(obj, key)
  return desc ? desc.value : undefined
}

function isPlainObject(value: unknown): value is object {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function requireFiniteInt(obj: object, key: string, min = 0): number {
  const value = readProp(obj, key)
  if (typeof value !== 'number' || !Number.isInteger(value) || value < min) {
    throw new Error(`Invalid manifest integer field "${key}"`)
  }
  return value
}

function requireString(obj: object, key: string): string {
  const value = readProp(obj, key)
  if (typeof value !== 'string' || value.length === 0) {
    throw new Error(`Invalid manifest string field "${key}"`)
  }
  return value
}

function requireIntArray(obj: object, key: string, minLength: number): readonly number[] {
  const value = readProp(obj, key)
  if (!Array.isArray(value) || value.length < minLength) {
    throw new Error(`Invalid manifest integer array field "${key}"`)
  }
  const result: number[] = []
  for (let i = 0; i < value.length; i += 1) {
    const entry: unknown = value[i]
    if (typeof entry !== 'number' || !Number.isInteger(entry) || entry < 0) {
      throw new Error(`Invalid element at ${key}[${i}]`)
    }
    result.push(entry)
  }
  return result
}

function requirePair(obj: object, key: string): readonly [number, number] {
  const arr = requireIntArray(obj, key, 2)
  if (arr.length !== 2) {
    throw new Error(`Manifest field "${key}" must have exactly 2 integers`)
  }
  return [arr[0], arr[1]]
}

function parseTensorSpec(raw: unknown, index: number): ModelTensorSpec {
  if (!isPlainObject(raw)) {
    throw new Error(`Invalid tensor entry at index ${index}`)
  }
  const name = requireString(raw, 'name')
  const dtypeRaw = readProp(raw, 'dtype')
  if (
    dtypeRaw !== 'float16' &&
    dtypeRaw !== 'float32' &&
    dtypeRaw !== 'int8' &&
    dtypeRaw !== 'uint8'
  ) {
    throw new Error(`Unsupported tensor dtype for "${name}"`)
  }
  const shape = requireIntArray(raw, 'shape', 1)
  const offsetBytes = requireFiniteInt(raw, 'offsetBytes', 0)
  const byteLength = requireFiniteInt(raw, 'byteLength', 0)
  return { name, dtype: dtypeRaw, shape, offsetBytes, byteLength }
}

function parseOpSpec(raw: unknown, index: number): ModelOpSpec {
  if (!isPlainObject(raw)) {
    throw new Error(`Invalid op entry at index ${index}`)
  }
  const name = requireString(raw, 'name')
  const op = readProp(raw, 'op')
  if (op !== 'conv2d') {
    throw new Error(`Unsupported op kind for "${name}"`)
  }
  const actRaw = readProp(raw, 'activation')
  if (actRaw !== 'none' && actRaw !== 'relu' && actRaw !== 'relu6' && actRaw !== 'hardswish') {
    throw new Error(`Unsupported activation for "${name}"`)
  }
  const biasRaw = readProp(raw, 'bias')
  if (biasRaw !== null && typeof biasRaw !== 'string') {
    throw new Error(`Invalid bias field for "${name}"`)
  }
  const dilationRaw = readProp(raw, 'dilation')
  let dilation = 1
  if (dilationRaw !== undefined) {
    if (typeof dilationRaw !== 'number' || !Number.isInteger(dilationRaw) || dilationRaw < 1) {
      throw new Error(`Invalid manifest integer field "dilation" for "${name}"`)
    }
    dilation = dilationRaw
  }
  return {
    name,
    op: 'conv2d',
    inShape: requireIntArray(raw, 'inShape', 1),
    outShape: requireIntArray(raw, 'outShape', 1),
    inChannels: requireFiniteInt(raw, 'inChannels', 1),
    outChannels: requireFiniteInt(raw, 'outChannels', 1),
    kernelSize: requirePair(raw, 'kernelSize'),
    stride: requirePair(raw, 'stride'),
    padding: requirePair(raw, 'padding'),
    dilation,
    groups: requireFiniteInt(raw, 'groups', 1),
    activation: actRaw,
    weight: requireString(raw, 'weight'),
    bias: biasRaw,
  }
}

export function parseModelManifest(raw: unknown): ModelManifest {
  if (!isPlainObject(raw)) {
    throw new Error('Model manifest must be an object')
  }
  if (readProp(raw, 'version') !== 1) {
    throw new Error('Unsupported model manifest version')
  }
  if (readProp(raw, 'model') !== 'micromatte') {
    throw new Error('Unexpected model identifier in manifest')
  }
  const variant = readProp(raw, 'variant')
  if (variant !== 's' && variant !== 'm' && variant !== 'v2' && variant !== 'v25' && variant !== 'v3') {
    throw new Error('Unsupported MicroMatte variant in manifest')
  }

  const archRaw = readProp(raw, 'architecture')
  if (!isPlainObject(archRaw)) {
    throw new Error('Model manifest missing architecture spec')
  }
  const outputScaleRaw = readProp(archRaw, 'output_scale')
  let outputScale: number | undefined
  if (outputScaleRaw !== undefined) {
    if (typeof outputScaleRaw !== 'number' || !Number.isInteger(outputScaleRaw) || outputScaleRaw < 1) {
      throw new Error('Invalid manifest integer field "output_scale"')
    }
    outputScale = outputScaleRaw
  }
  const architecture: ModelArchitectureSpec = {
    enc_channels: requireIntArray(archRaw, 'enc_channels', 4),
    dec_channels: requireIntArray(archRaw, 'dec_channels', 3),
    r1_channels: requireFiniteInt(archRaw, 'r1_channels', 1),
    r2_channels: requireFiniteInt(archRaw, 'r2_channels', 1),
    ...(outputScale !== undefined ? { output_scale: outputScale } : {}),
    input_height: requireFiniteInt(archRaw, 'input_height', 16),
    input_width: requireFiniteInt(archRaw, 'input_width', 16),
    alignment_bytes: requireFiniteInt(archRaw, 'alignment_bytes', 1),
  }

  const weightsFile = requireString(raw, 'weights_file')
  const sha256 = requireString(raw, 'sha256').toLowerCase()
  if (!/^[0-9a-f]{64}$/.test(sha256)) {
    throw new Error('Model manifest sha256 must be a 64-char hex digest')
  }
  const byteLength = requireFiniteInt(raw, 'byte_length', 1)

  const tensorsRaw = readProp(raw, 'tensors')
  if (!Array.isArray(tensorsRaw) || tensorsRaw.length === 0) {
    throw new Error('Model manifest missing tensors list')
  }
  const tensors: ModelTensorSpec[] = tensorsRaw.map((entry, idx) => parseTensorSpec(entry, idx))

  const opsRaw = readProp(raw, 'ops')
  let ops: readonly ModelOpSpec[] | undefined
  if (opsRaw !== undefined) {
    if (!Array.isArray(opsRaw)) {
      throw new Error('Model manifest ops must be an array')
    }
    ops = opsRaw.map((entry, idx) => parseOpSpec(entry, idx))
  }

  const fuseDiffRaw = readProp(raw, 'fuse_max_abs_diff')
  const fuseMaxAbsDiff =
    typeof fuseDiffRaw === 'number' && Number.isFinite(fuseDiffRaw) ? fuseDiffRaw : undefined

  return {
    version: 1,
    model: 'micromatte',
    variant,
    architecture,
    weights_file: weightsFile,
    sha256,
    byte_length: byteLength,
    fuse_max_abs_diff: fuseMaxAbsDiff,
    tensors,
    ops,
  }
}

export async function verifySha256(buffer: ArrayBuffer, expectedHex: string): Promise<boolean> {
  const subtle = globalThis.crypto?.subtle
  if (!subtle) {
    throw new Error('WebCrypto subtle.digest is unavailable')
  }
  const digest = await subtle.digest('SHA-256', buffer)
  const bytes = new Uint8Array(digest)
  let actual = ''
  for (let i = 0; i < bytes.length; i += 1) {
    actual += bytes[i].toString(16).padStart(2, '0')
  }
  return actual === expectedHex.toLowerCase()
}

export function createLoadedModelBundle(
  manifest: ModelManifest,
  weightsBuffer: ArrayBuffer,
): LoadedModelBundle {
  if (weightsBuffer.byteLength !== manifest.byte_length) {
    throw new Error(
      `Weights byte length mismatch: expected ${manifest.byte_length}, got ${weightsBuffer.byteLength}`,
    )
  }
  const tensorByName = new Map<string, ModelTensorSpec>()
  for (const spec of manifest.tensors) {
    if (spec.offsetBytes + spec.byteLength > weightsBuffer.byteLength) {
      throw new Error(`Tensor "${spec.name}" exceeds weights buffer bounds`)
    }
    tensorByName.set(spec.name, spec)
  }
  return { manifest, weightsBuffer, tensorByName }
}

export function extractTensorUint16(bundle: LoadedModelBundle, tensorName: string): Uint16Array {
  const spec = bundle.tensorByName.get(tensorName)
  if (!spec) {
    throw new Error(`Missing tensor "${tensorName}" in MicroMatte bundle`)
  }
  if (spec.dtype !== 'float16') {
    throw new Error(`Tensor "${tensorName}" is not float16 (got ${spec.dtype})`)
  }
  if (spec.byteLength % 2 !== 0) {
    throw new Error(`Tensor "${tensorName}" byteLength is not even`)
  }
  const slice = bundle.weightsBuffer.slice(spec.offsetBytes, spec.offsetBytes + spec.byteLength)
  return new Uint16Array(slice)
}

export function extractTensorFloat32(bundle: LoadedModelBundle, tensorName: string): Float32Array {
  const spec = bundle.tensorByName.get(tensorName)
  if (!spec) {
    throw new Error(`Missing tensor "${tensorName}" in MicroMatte bundle`)
  }
  if (spec.dtype === 'float32') {
    const slice = bundle.weightsBuffer.slice(spec.offsetBytes, spec.offsetBytes + spec.byteLength)
    return new Float32Array(slice)
  }
  if (spec.dtype === 'float16') {
    const u16 = extractTensorUint16(bundle, tensorName)
    return decodeFloat16Array(u16)
  }
  throw new Error(`Unsupported float extraction dtype "${spec.dtype}" for "${tensorName}"`)
}

export function clearMicroMatteBundleCache(): void {
  bundleCache.clear()
}

export function resetModelAvailabilityCache(): void {
  availabilityCache.clear()
  bundleCache.clear()
}

export function probeModelAvailability(source?: ModelSource): Promise<boolean> {
  const { cacheKey } = resolveModelSource(source)
  const cached = availabilityCache.get(cacheKey)
  if (cached) return cached

  const probePromise = loadMicroMatteBundle(source).then(
    () => true,
    () => false,
  )
  availabilityCache.set(cacheKey, probePromise)
  return probePromise
}

export async function loadMicroMatteBundle(source?: ModelSource): Promise<LoadedModelBundle> {
  const resolved = resolveModelSource(source)
  const cached = bundleCache.get(resolved.cacheKey)
  if (cached) return cached

  const loadPromise = (async (): Promise<LoadedModelBundle> => {
    const manifestRes = await fetch(resolved.manifestUrl)
    if (!manifestRes.ok) {
      throw new Error(`Failed to fetch MicroMatte manifest: HTTP ${manifestRes.status}`)
    }
    const rawManifest: unknown = await manifestRes.json()
    const manifest = parseModelManifest(rawManifest)

    const weightsRes = await fetch(resolved.resolveWeightsUrl(manifest.weights_file))
    if (!weightsRes.ok) {
      throw new Error(`Failed to fetch MicroMatte weights: HTTP ${weightsRes.status}`)
    }
    const weightsBuffer = await weightsRes.arrayBuffer()
    const valid = await verifySha256(weightsBuffer, manifest.sha256)
    if (!valid) {
      throw new Error(`SHA-256 verification failed for ${manifest.weights_file}`)
    }

    return createLoadedModelBundle(manifest, weightsBuffer)
  })()

  bundleCache.set(resolved.cacheKey, loadPromise)
  try {
    return await loadPromise
  } catch (error) {
    bundleCache.delete(resolved.cacheKey)
    throw error
  }
}
