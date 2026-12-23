<div align="center" markdown="1">

<h1>Dodo (<code>@frappe/dodo</code>)</h1>

**Make your messy background extinct**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/BreadGenie/dodo/ci.yml?branch=main&label=CI)](https://github.com/BreadGenie/dodo/actions/workflows/ci.yml)

[Live Demo](https://breadgenie.github.io/dodo/) · [Quickstart](#quickstart) · [API](#api) · [Architecture](#architecture) · [Training](training/README.md)

</div>

## Dodo

Dodo runs real-time portrait matting, Apple-Portrait-Mode-style bokeh blur, and virtual backgrounds directly in the browser with zero runtime dependencies, zero external ML runtimes (no ONNX Runtime, TensorFlow.js, or MediaPipe WASM), and automatic WebGPU → WebGL2 fallback.

## Headline Metrics

| Metric | Value |
| --- | --- |
| Package tarball (gzip) | **2.7 MB** (`2.60 MB` FP16 weights + runtime + worker) |
| Model weights (`micromatte-v3.fp16.bin`) | `2,602,368` bytes (`1,301,156` params, `75` fused ops, `150` FP16 tensors) |
| Compute (`high` / `balanced` / `eco`) | `349M` / `210M` / `123M` MACs per inferred frame |
| Recurrent state (FP16) | `69.1 KB` (`high`) / `41.5 KB` (`balanced`) / `24.2 KB` (`eco`) |
| Runtime dependencies | **0** (handwritten WGSL compute + GLSL ES 3.00 shaders) |
| GPU backends | WebGPU (preferred) with automatic WebGL2 fallback |

## Live Demo

Try the hosted browser demo at [`https://breadgenie.github.io/dodo/`](https://breadgenie.github.io/dodo/), or run it locally with zero extra dependencies:

```bash
pnpm build
pnpm demo
```

Then open `http://127.0.0.1:4173/demo/` to test blur, virtual backdrops, live split-screen compare, or drop in a local video clip.

## Quickstart

Install the package:

```bash
npm install @frappe/dodo
```

### One-line `MediaStream` API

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

// Release GPU textures, buffers, and worker
dodo.dispose()
```

### Self-Hosting Weights or Worker (Optional)

By default, `@frappe/dodo` resolves its bundled `models/manifest.json`, `models/micromatte-v3.fp16.bin`, and `dist/worker.js` via static `new URL(..., import.meta.url)` references, which Vite, Webpack 5, Next.js, Rspack, and ESM CDNs handle automatically.

For strict CSP or custom CDNs, copy `node_modules/@frappe/dodo/models/*` and `node_modules/@frappe/dodo/dist/worker.js` to a static directory and pass explicit URLs:

```ts
const dodo = await createDodo(rawStream, {
  modelBaseUrl: '/dodo-models',
  workerUrl: '/dodo-worker.js',
})
```

## API

### `createDodo(inputStream, options?)`

Returns a `Promise<DodoSession>`.

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `mode` | `'blur' \| 'image' \| 'none'` | `'blur'` | Active background effect mode |
| `blur` | `'slight' \| 'high' \| number` | `'slight'` | Bokeh blur preset or normalized strength (`0..1`) |
| `blurRadius` | `number` | — | Explicit blur radius in pixels (`0..48`) |
| `background` | `string \| ImageBitmap \| HTMLImageElement \| null` | `null` | Virtual background source when `mode === 'image'` |
| `edgeWrapStrength` | `number` | `0.12` | Subtle background light bleed around silhouette edges |
| `bokehHighlightBoost` | `number` | `0.45` | Specular highlight pop for optical bokeh circles |
| `ditherEnabled` | `boolean` | `true` | Interleaved gradient noise dither to prevent 8-bit banding |
| `tier` | `'high' \| 'balanced' \| 'eco'` | auto | Starting tier (`balanced` on mobile/touch, `high` on desktop) |
| `backend` | `'webgpu' \| 'webgl2'` | auto | Preferred GPU backend |
| `modelBaseUrl` | `string` | bundled | Base URL hosting `manifest.json` + `micromatte-v3.fp16.bin` |
| `modelUrls` | `{ manifestUrl: string; weightsUrl: string }` | bundled | Explicit asset URLs (e.g. content-hashed assets) |
| `workerUrl` | `string \| URL` | bundled | Custom Worker script URL for strict CSP setups |
| `onTelemetry` | `(t: PipelineTelemetry) => void` | — | 1 Hz FPS, latency, tier, and backend telemetry callback |
| `onError` | `(message: string) => void` | — | Runtime / worker error callback |
| `onContextLost` | `(backend: PipelineBackend) => void` | — | WebGPU device loss / WebGL2 context loss callback |

### `DodoSession`

- `stream: MediaStream` — processed output stream for `<video>` or `RTCPeerConnection`
- `setEffect(patch)` — update `mode`, `blur`, `blurRadius`, `background`, `edgeWrapStrength`, `bokehHighlightBoost`, or `ditherEnabled` live
- `setBackground(source)` — set a virtual background (`string | ImageBitmap | HTMLImageElement`) and switch to `'image'` mode, or pass `null` to clear
- `setPaused(paused)` — bypass processing while keeping the stream alive
- `resetMatte()` — clear recurrent neural state and temporal history (e.g. after switching cameras)
- `getTelemetry()` / `getCapabilities()` — inspect active backend, transport, FPS, p50/p95 frame time, and quality tier
- `dispose()` — stop processing and destroy all GPU textures, buffers, and workers

### Low-Level Exports

- `AppleStyleCompositor` — standalone WebGPU / WebGL2 compositor (RGB Gamma-FGF, island suppression, temporal stabilizer, bokeh / Dual-Kawase blur)
- `MicroMatteProvider` — standalone WebGPU / WebGL2 recurrent neural matte provider
- `VideoEffectsTransport` — off-main-thread Worker breakout-box / `rVFC` transport layer
- `AdaptiveQualityController`, `TIER_CONFIGS`, `orientTierConfig`, `detectDefaultTier`, `computeCoverTransform`, `resolveBlurRadiusPx`
- `loadMicroMatteBundle`, `probeModelAvailability`, `getDefaultModelUrls`, `clearMicroMatteBundleCache`

## Architecture

- **Backbone (`MicroMatte-v3`)**: Pretrained `MobileNetV3-Large` (`features[0..13]`, dilated stride-16 context) + `LRASPPContext` + dual `DSConvGRU` temporal recurrence (`r1 = 64`, `r2 = 20`) outputting full-resolution alpha + foreground residual (`1,301,156` fused FP16 params, SHA-256 verified on load).
- **RGB Gamma-FGF**: Linear-light 3-channel RGB Fast Guided Filter (`radius = 2`, `eps = 1e-4`) refining hair and shoulder silhouettes at guide resolution.
- **Temporal & Spatial Stabilization**: `84×48` connected-component island suppression (removes detached background false positives) paired with motion-aware perceptual temporal alpha smoothing.
- **Optical Compositor**: 24-tap Vogel-spiral bokeh (`high`) or Dual-Kawase blur (`balanced` / `eco`), edge light-wrap, and interleaved gradient noise dithering.
- **Transport**: Dedicated Web Worker using `MediaStreamTrackProcessor` + `VideoTrackGenerator` + `OffscreenCanvas` where available, falling back seamlessly to `requestVideoFrameCallback` + WebGL2.

### Adaptive Quality Tiers

| Tier | Inference | RGB-FGF Guide | Blur Kernel | Base Infer FPS |
| --- | --- | --- | --- | --- |
| `high` | `320×192` | `640×360` | 24-tap Vogel bokeh | `15` (`30` on motion) |
| `balanced` | `256×144` | `480×270` | Dual-Kawase | `15` (`30` on motion) |
| `eco` | `192×112` | `320×180` | Dual-Kawase | `15` (`30` on motion) |

Steps down when 1 s EMA frame time stays `> 22 ms` for `2 s`, steps back up below `12 ms` for `5 s`, and automatically swaps dimensions for portrait phone cameras (`height > width`).

## Building From Source

```bash
pnpm install
pnpm run build
pnpm run typecheck
pnpm run test
```

PyTorch model training, dataset preparation, distillation, and FP16 export scripts live in [`training/`](training/README.md) (excluded from the published npm tarball).

## License & Attribution

Code and SDK are licensed under the [MIT License](LICENSE).

The shipped `models/micromatte-v3.fp16.bin` weights initialize their encoder from torchvision's ImageNet-1K `MobileNetV3-Large` (BSD 3-Clause). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full notices and license texts.

<br />
<br />
<div align="center">
	<a href="https://frappe.io" target="_blank">
		<picture>
			<source media="(prefers-color-scheme: light)" srcset="https://frappe.io/files/Frappe-black.png">
			<source media="(prefers-color-scheme: dark)" srcset="https://frappe.io/files/Frappe-white.png">
			<img src="https://frappe.io/files/Frappe-black.png" alt="Frappe Technologies" height="28" />
		</picture>
	</a>
</div>
