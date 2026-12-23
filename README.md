# @frappe/dodo

> Make your messy background extinct.

Zero-dependency browser **WebGPU & WebGL2** portrait matting, Apple-Portrait-Mode-style bokeh blur, and virtual backgrounds — powered by a **2.6 MB FP16** recurrent neural model (`MicroMatte-v3`).

- **Zero runtime dependencies** — no ONNX Runtime, no TensorFlow.js, no MediaPipe WASM. Pure WGSL compute shaders + GLSL ES 3.00 fallback.
- **2.6 MB bundled weights** — works out of the box with Vite, Webpack 5, Next.js, Rspack, and native ESM CDNs, with optional `modelBaseUrl` override.
- **Apple-style GPU compositor** — linear-light RGB Gamma Fast Guided Filter (RGB-FGF), Vogel-spiral bokeh blur (or Dual-Kawase on lighter tiers), edge light-wrap, background island suppression, and motion-aware temporal alpha stabilization.
- **Adaptive quality & mobile-ready** — automatic `high` / `balanced` / `eco` tier switching with hysteresis, `15 ↔ 30 fps` motion-adaptive inference cadence, and automatic portrait orientation swap for vertical phone cameras.
- **Off-main-thread Worker transport** — uses `MediaStreamTrackProcessor` + `VideoTrackGenerator` + `OffscreenCanvas` when available, with automatic `requestVideoFrameCallback` + WebGL2 fallback.

## Install

```bash
npm install @frappe/dodo
# or
pnpm add @frappe/dodo
```

## Quick Start

```ts
import { createDodo } from '@frappe/dodo'

const rawStream = await navigator.mediaDevices.getUserMedia({ video: true })

const dodo = await createDodo(rawStream, {
  mode: 'blur',
  blur: 'high', // 'slight' | 'high' | number (0..1)
})

videoElement.srcObject = dodo.stream

// Switch to a virtual background image
await dodo.setBackground('/backgrounds/studio.jpg')

// Adjust blur dynamically
await dodo.setEffect({ mode: 'blur', blur: 'slight' })

// Clean up GPU & worker resources
dodo.dispose()
```

## API

### `createDodo(inputStream, options?)`

Creates a managed real-time video effects session returning a `DodoSession`.

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `mode` | `'blur' \| 'image' \| 'none'` | `'blur'` | Active background effect mode |
| `blur` | `'slight' \| 'high' \| number` | `'slight'` | Bokeh blur preset or normalized strength (`0..1`) |
| `blurRadius` | `number` | — | Explicit blur radius in pixels (`0..48`) |
| `background` | `string \| ImageBitmap \| HTMLImageElement \| null` | `null` | Virtual background source when `mode === 'image'` |
| `edgeWrapStrength` | `number` | `0.12` | Subtle background light bleed around silhouette edges |
| `bokehHighlightBoost` | `number` | `0.45` | Highlight pop for optical bokeh circles |
| `ditherEnabled` | `boolean` | `true` | Interleaved gradient noise dither to prevent 8-bit banding |
| `tier` | `'high' \| 'balanced' \| 'eco'` | auto | Starting quality tier (`balanced` on mobile/touch, `high` on desktop) |
| `backend` | `'webgpu' \| 'webgl2'` | auto | Preferred GPU backend |
| `modelBaseUrl` | `string` | bundled | Base URL hosting `manifest.json` + `micromatte-v3.fp16.bin` |
| `modelUrls` | `{ manifestUrl: string; weightsUrl: string }` | bundled | Explicit asset URLs (e.g. hashed CDN assets) |
| `workerUrl` | `string \| URL` | bundled | Custom Worker script URL for strict CSP setups |
| `onTelemetry` | `(t: PipelineTelemetry) => void` | — | 1 Hz FPS, latency, tier, and backend telemetry callback |
| `onError` | `(message: string) => void` | — | Runtime / worker error callback |
| `onContextLost` | `(backend: PipelineBackend) => void` | — | WebGPU device loss / WebGL2 context loss callback |

### `DodoSession`

- `stream: MediaStream` — processed output stream (pass to `<video>` or `RTCPeerConnection`).
- `setEffect(patch)` — update `mode`, `blur`, `blurRadius`, `background`, `edgeWrapStrength`, `bokehHighlightBoost`, or `ditherEnabled` live.
- `setBackground(source)` — set a virtual background (`string | ImageBitmap | HTMLImageElement`) and switch to `'image'` mode, or pass `null` to clear.
- `setPaused(paused)` — bypass processing while keeping the stream alive.
- `resetMatte()` — clear recurrent neural state & temporal history (e.g. after camera switch).
- `getTelemetry()` / `getCapabilities()` — inspect active backend (`webgpu` / `webgl2`), transport, FPS, p50/p95 frame time, and quality tier.
- `dispose()` — stop processing and release all GPU textures, buffers, and workers.

### Low-Level Exports

For custom pipelines, canvas rendering, or custom matte providers:

- `AppleStyleCompositor` — standalone WebGPU / WebGL2 compositor (RGB Gamma-FGF, island suppression, temporal stabilizer, Vogel bokeh / Dual-Kawase blur).
- `MicroMatteProvider` — standalone WebGPU / WebGL2 recurrent neural matte provider.
- `VideoEffectsTransport` — Web Worker breakout-box / `rVFC` transport layer.
- `AdaptiveQualityController`, `TIER_CONFIGS`, `orientTierConfig`, `detectDefaultTier`, `computeCoverTransform`, `resolveBlurRadiusPx`.
- `loadMicroMatteBundle`, `probeModelAvailability`, `getDefaultModelUrls`, `clearMicroMatteBundleCache`.

## Adaptive Quality Tiers

| Tier | Inference | RGB-FGF Guide | Blur Kernel | Base Infer FPS |
| --- | --- | --- | --- | --- |
| `high` | `320×192` | `640×360` | 24-tap Vogel bokeh | `15` (`30` on motion) |
| `balanced` | `256×144` | `480×270` | Dual-Kawase | `15` (`30` on motion) |
| `eco` | `192×112` | `320×180` | Dual-Kawase | `15` (`30` on motion) |

Portrait cameras (`height > width`) automatically swap inference, FGF, and island-suppression dimensions (e.g. `320×192 → 192×320`).

## Self-Hosting Weights or Worker (Optional)

By default, `@frappe/dodo` resolves its bundled `models/manifest.json`, `models/micromatte-v3.fp16.bin`, and `dist/worker.js` via static `new URL(..., import.meta.url)` references. Vite, Webpack 5, and ESM CDNs handle these automatically.

For strict CSP or custom CDNs, copy `node_modules/@frappe/dodo/models/*` and `node_modules/@frappe/dodo/dist/worker.js` to your static host and pass:

```ts
const dodo = await createDodo(rawStream, {
  modelBaseUrl: '/static/dodo-models',
  workerUrl: '/static/dodo-worker.js',
})
```

## Model Training & Export

PyTorch architecture, dataset prep, distillation/training scripts, and FP16 exporter live under [`training/`](./training/README.md) (excluded from the published npm tarball).

## Development

```bash
pnpm install
pnpm run build
pnpm run typecheck
pnpm run test
```

## License

MIT © Frappe Technologies Pvt. Ltd.
