import { createDodo } from '../dist/index.js'

const stage = document.getElementById('stage')
const rawVideo = document.getElementById('rawVideo')
const dodoVideo = document.getElementById('dodoVideo')
const stageEmpty = document.getElementById('stageEmpty')
const stagePills = document.getElementById('stagePills')
const splitHandle = document.getElementById('splitHandle')
const startHeroBtn = document.getElementById('startHeroBtn')
const cameraBtn = document.getElementById('cameraBtn')
const cameraIcon = document.getElementById('cameraIcon')
const cameraLabel = document.getElementById('cameraLabel')
const splitBtn = document.getElementById('splitBtn')
const mirrorBtn = document.getElementById('mirrorBtn')
const snapshotBtn = document.getElementById('snapshotBtn')
const effectTabs = document.getElementById('effectTabs')
const tierTabs = document.getElementById('tierTabs')
const blurRow = document.getElementById('blurRow')
const blurRadiusInput = document.getElementById('blurRadius')
const blurValueEl = document.getElementById('blurValue')
const backdropRow = document.getElementById('backdropRow')
const backdropSwatches = document.getElementById('backdropSwatches')
const uploadBgBtn = document.getElementById('uploadBgBtn')
const bgFileInput = document.getElementById('bgFileInput')
const readoutLeft = document.getElementById('readoutLeft')
const readoutRight = document.getElementById('readoutRight')
const errorEl = document.getElementById('error')
const dropBtn = document.getElementById('drop')
const dropText = document.getElementById('dropText')
const fileInput = document.getElementById('fileInput')
const themeToggle = document.getElementById('themeToggle')

let activeSession = null
let activeRawStream = null
let activeSourceVideo = null
let activeSourceObjectUrl = null
let activeCustomBgUrl = null
let currentEffect = 'high'
let currentBlurRadius = 18
let currentPreset = 'studio'
let currentTier = 'auto'
let splitEnabled = false
let splitPercent = 50
let mirrored = true
let starting = false

const presetDataUrls = new Map()

function setError(message) {
  if (!message) {
    errorEl.hidden = true
    errorEl.textContent = ''
    return
  }
  errorEl.textContent = message
  errorEl.hidden = false
}

function setTheme(theme) {
  document.documentElement.dataset.theme = theme
  const isDark = theme === 'dark'
  themeToggle.setAttribute('aria-label', isDark ? 'Use light theme' : 'Use dark theme')
  themeToggle.querySelector('use').setAttribute('href', isDark ? '#icon-sun' : '#icon-moon')
  try {
    localStorage.setItem('dodo-demo-theme', theme)
  } catch {
    return
  }
}

function initTheme() {
  let saved = null
  try {
    saved = localStorage.getItem('dodo-demo-theme')
  } catch {
    saved = null
  }
  const prefersDark = window.matchMedia?.('(prefers-color-scheme: dark)').matches
  setTheme(saved || (prefersDark ? 'dark' : 'light'))
}

function generatePresetBackdrop(name) {
  const cached = presetDataUrls.get(name)
  if (cached) return cached

  const canvas = document.createElement('canvas')
  canvas.width = 1280
  canvas.height = 720
  const ctx = canvas.getContext('2d')

  const palettes = {
    studio: {
      bg: ['#f5e7d5', '#d9b596', '#7b5f52'],
      orbs: [
        [260, 180, 320, 'rgba(255, 246, 229, 0.72)'],
        [980, 220, 290, 'rgba(241, 183, 134, 0.45)'],
        [680, 620, 360, 'rgba(101, 74, 62, 0.45)'],
      ],
      shelf: 'rgba(65, 48, 40, 0.14)',
    },
    twilight: {
      bg: ['#1b2038', '#333f70', '#6d4f8c'],
      orbs: [
        [240, 160, 260, 'rgba(130, 165, 255, 0.35)'],
        [1020, 210, 310, 'rgba(232, 138, 198, 0.32)'],
        [640, 560, 340, 'rgba(20, 24, 48, 0.55)'],
      ],
      shelf: 'rgba(255, 255, 255, 0.06)',
    },
    sage: {
      bg: ['#dce6d8', '#89a68f', '#2f4539'],
      orbs: [
        [290, 170, 300, 'rgba(242, 248, 236, 0.65)'],
        [960, 250, 280, 'rgba(147, 192, 152, 0.4)'],
        [620, 610, 350, 'rgba(34, 54, 44, 0.45)'],
      ],
      shelf: 'rgba(35, 55, 45, 0.12)',
    },
    slate: {
      bg: ['#334155', '#1e293b', '#0f172a'],
      orbs: [
        [240, 180, 280, 'rgba(148, 163, 184, 0.22)'],
        [1000, 200, 320, 'rgba(56, 189, 248, 0.16)'],
        [640, 600, 360, 'rgba(2, 6, 23, 0.55)'],
      ],
      shelf: 'rgba(255, 255, 255, 0.05)',
    },
  }

  const p = palettes[name] || palettes.studio
  const grad = ctx.createLinearGradient(0, 0, canvas.width, canvas.height)
  grad.addColorStop(0, p.bg[0])
  grad.addColorStop(0.55, p.bg[1])
  grad.addColorStop(1, p.bg[2])
  ctx.fillStyle = grad
  ctx.fillRect(0, 0, canvas.width, canvas.height)

  for (const [x, y, r, color] of p.orbs) {
    const radial = ctx.createRadialGradient(x, y, 0, x, y, r)
    radial.addColorStop(0, color)
    radial.addColorStop(1, 'rgba(0, 0, 0, 0)')
    ctx.fillStyle = radial
    ctx.fillRect(0, 0, canvas.width, canvas.height)
  }

  ctx.fillStyle = p.shelf
  ctx.fillRect(0, 520, canvas.width, 200)
  ctx.fillRect(120, 110, 260, 340)
  ctx.fillRect(920, 150, 220, 270)

  const url = canvas.toDataURL('image/jpeg', 0.92)
  presetDataUrls.set(name, url)
  return url
}

function getSelectedBackgroundUrl() {
  if (currentPreset === 'custom' && activeCustomBgUrl) {
    return activeCustomBgUrl
  }
  return generatePresetBackdrop(currentPreset)
}

function buildDodoEffectOptions() {
  if (currentEffect === 'none') {
    return { mode: 'none' }
  }
  if (currentEffect === 'image') {
    return {
      mode: 'image',
      background: getSelectedBackgroundUrl(),
    }
  }
  return {
    mode: 'blur',
    blur: currentEffect === 'slight' ? 'slight' : 'high',
    blurRadius: currentBlurRadius,
  }
}

function syncSubcontrolsVisibility() {
  const isBlur = currentEffect === 'slight' || currentEffect === 'high'
  blurRow.hidden = !isBlur
  backdropRow.hidden = currentEffect !== 'image'
  blurRadiusInput.value = String(currentBlurRadius)
  blurValueEl.textContent = `${currentBlurRadius} px`
}

function syncSwatches() {
  for (const btn of backdropSwatches.querySelectorAll('.swatch')) {
    const preset = btn.dataset.preset || 'custom'
    btn.setAttribute('aria-checked', String(preset === currentPreset))
  }
}

function syncMirror() {
  stage.classList.toggle('mirrored', mirrored)
  mirrorBtn.setAttribute('aria-pressed', String(mirrored))
}

function syncSplit() {
  const canSplit = Boolean(activeSession) && splitEnabled
  stage.dataset.split = String(canSplit)
  stage.style.setProperty('--split', `${splitPercent}%`)
  splitBtn.setAttribute('aria-pressed', String(splitEnabled))
  stagePills.hidden = !canSplit
  splitHandle.hidden = !canSplit
  splitHandle.setAttribute('aria-valuenow', String(Math.round(splitPercent)))
}

function syncActiveUi() {
  const running = Boolean(activeSession)
  stageEmpty.hidden = running
  splitBtn.disabled = !running
  snapshotBtn.disabled = !running
  cameraLabel.textContent = running ? 'Stop' : 'Start camera'
  cameraIcon.querySelector('use').setAttribute('href', running ? '#icon-stop' : '#icon-camera')
  syncSplit()
}

function updateTelemetry(t) {
  if (!t) return
  readoutLeft.textContent = `${t.backend} · ${t.transport} · ${t.tier}`
  readoutRight.textContent = `${t.fps.toFixed(0)} fps · infer ${t.inferFps.toFixed(0)} fps · p50 ${t.frameTimeMsP50.toFixed(1)} ms · p95 ${t.frameTimeMsP95.toFixed(1)} ms`
}

function stopSourceMedia() {
  if (activeRawStream) {
    for (const track of activeRawStream.getTracks()) {
      track.stop()
    }
    activeRawStream = null
  }
  if (activeSourceVideo) {
    activeSourceVideo.pause()
    activeSourceVideo.src = ''
    activeSourceVideo = null
  }
  if (activeSourceObjectUrl) {
    URL.revokeObjectURL(activeSourceObjectUrl)
    activeSourceObjectUrl = null
  }
}

function stopSession(keepSource = false) {
  if (activeSession) {
    activeSession.dispose()
    activeSession = null
  }
  dodoVideo.srcObject = null
  if (!keepSource) {
    rawVideo.srcObject = null
    stopSourceMedia()
    readoutLeft.textContent = 'Ready — click Start camera or drop a video'
    readoutRight.textContent = ''
  }
  syncActiveUi()
}

async function startDodoOnStream(stream) {
  if (starting) return
  starting = true
  setError('')
  readoutLeft.textContent = 'Loading MicroMatte-v3 (2.6 MB)...'
  readoutRight.textContent = ''

  try {
    if (activeSession) {
      activeSession.dispose()
      activeSession = null
    }
    rawVideo.srcObject = stream
    await rawVideo.play().catch(() => undefined)

    const session = await createDodo(stream, {
      ...buildDodoEffectOptions(),
      tier: currentTier === 'auto' ? undefined : currentTier,
      onTelemetry: updateTelemetry,
      onError: (msg) => setError(`Worker error: ${msg}`),
      onContextLost: (backend) => setError(`GPU context lost (${backend}). Restart camera to recover.`),
    })

    activeSession = session
    dodoVideo.srcObject = session.stream
    await dodoVideo.play().catch(() => undefined)
    updateTelemetry(session.getTelemetry())
    syncActiveUi()
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err)
    setError(`Could not start Dodo: ${message}`)
    stopSession(false)
  } finally {
    starting = false
  }
}

async function startCamera() {
  setError('')
  if (!navigator.mediaDevices?.getUserMedia) {
    setError('Camera capture requires HTTPS or localhost in a modern browser.')
    return
  }
  stopSession(false)
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
      audio: false,
    })
    activeRawStream = stream
    await startDodoOnStream(stream)
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err)
    setError(`Camera permission failed: ${message}`)
  }
}

async function startVideoFile(file) {
  setError('')
  stopSession(false)
  const url = URL.createObjectURL(file)
  activeSourceObjectUrl = url

  const srcVideo = document.createElement('video')
  srcVideo.src = url
  srcVideo.muted = true
  srcVideo.loop = true
  srcVideo.playsInline = true
  activeSourceVideo = srcVideo

  try {
    await new Promise((resolve, reject) => {
      srcVideo.onloadedmetadata = () => resolve()
      srcVideo.onerror = () => reject(new Error('Unsupported video format'))
    })
    await srcVideo.play()
    const capture = srcVideo.captureStream || srcVideo.mozCaptureStream
    if (typeof capture !== 'function') {
      throw new Error('captureStream() is not supported on <video> in this browser')
    }
    const stream = capture.call(srcVideo)
    activeRawStream = stream
    dropText.textContent = `Testing video: ${file.name}`
    await startDodoOnStream(stream)
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err)
    setError(`Could not play video file: ${message}`)
    stopSession(false)
  }
}

async function applyCustomBackgroundFile(file) {
  setError('')
  if (activeCustomBgUrl) {
    URL.revokeObjectURL(activeCustomBgUrl)
  }
  activeCustomBgUrl = URL.createObjectURL(file)
  currentPreset = 'custom'
  currentEffect = 'image'
  const radio = effectTabs.querySelector('input[value="image"]')
  if (radio) radio.checked = true
  syncSubcontrolsVisibility()
  syncSwatches()
  dropText.textContent = `Backdrop loaded: ${file.name}`
  if (activeSession) {
    await activeSession.setBackground(activeCustomBgUrl)
  }
}

async function applyCurrentEffect() {
  if (!activeSession) return
  try {
    await activeSession.setEffect(buildDodoEffectOptions())
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err)
    setError(`Failed to update effect: ${message}`)
  }
}

function downloadSnapshot() {
  if (!activeSession || dodoVideo.videoWidth === 0) return
  const canvas = document.createElement('canvas')
  canvas.width = dodoVideo.videoWidth
  canvas.height = dodoVideo.videoHeight
  const ctx = canvas.getContext('2d')
  if (mirrored) {
    ctx.translate(canvas.width, 0)
    ctx.scale(-1, 1)
  }
  ctx.drawImage(dodoVideo, 0, 0, canvas.width, canvas.height)
  const link = document.createElement('a')
  link.download = `dodo-snapshot-${Date.now()}.png`
  link.href = canvas.toDataURL('image/png')
  link.click()
}

function updateSplitFromClientX(clientX) {
  const rect = stage.getBoundingClientRect()
  if (rect.width <= 0) return
  const pct = ((clientX - rect.left) / rect.width) * 100
  splitPercent = Math.max(0, Math.min(100, pct))
  syncSplit()
}

cameraBtn.addEventListener('click', () => {
  if (activeSession) {
    stopSession(false)
  } else {
    void startCamera()
  }
})

startHeroBtn.addEventListener('click', () => {
  void startCamera()
})

effectTabs.addEventListener('change', (event) => {
  const target = event.target
  if (!(target instanceof HTMLInputElement)) return
  currentEffect = target.value
  if (currentEffect === 'slight') currentBlurRadius = 8
  if (currentEffect === 'high') currentBlurRadius = 18
  syncSubcontrolsVisibility()
  void applyCurrentEffect()
})

blurRadiusInput.addEventListener('input', () => {
  currentBlurRadius = Number(blurRadiusInput.value)
  blurValueEl.textContent = `${currentBlurRadius} px`
  void applyCurrentEffect()
})

backdropSwatches.addEventListener('click', (event) => {
  const btn = event.target.closest('.swatch')
  if (!btn) return
  if (btn === uploadBgBtn) {
    bgFileInput.click()
    return
  }
  currentPreset = btn.dataset.preset || 'studio'
  syncSwatches()
  void applyCurrentEffect()
})

bgFileInput.addEventListener('change', () => {
  const file = bgFileInput.files?.[0]
  bgFileInput.value = ''
  if (file) void applyCustomBackgroundFile(file)
})

tierTabs.addEventListener('change', (event) => {
  const target = event.target
  if (!(target instanceof HTMLInputElement)) return
  currentTier = target.value
  if (activeSession && activeRawStream) {
    void startDodoOnStream(activeRawStream)
  }
})

splitBtn.addEventListener('click', () => {
  splitEnabled = !splitEnabled
  syncSplit()
})

mirrorBtn.addEventListener('click', () => {
  mirrored = !mirrored
  syncMirror()
})

snapshotBtn.addEventListener('click', downloadSnapshot)

splitHandle.addEventListener('pointerdown', (event) => {
  splitHandle.setPointerCapture(event.pointerId)
  updateSplitFromClientX(event.clientX)
})

splitHandle.addEventListener('pointermove', (event) => {
  if (!splitHandle.hasPointerCapture(event.pointerId)) return
  updateSplitFromClientX(event.clientX)
})

splitHandle.addEventListener('keydown', (event) => {
  if (event.key === 'ArrowLeft') {
    splitPercent = Math.max(0, splitPercent - 5)
    syncSplit()
  } else if (event.key === 'ArrowRight') {
    splitPercent = Math.min(100, splitPercent + 5)
    syncSplit()
  }
})

dropBtn.addEventListener('click', () => fileInput.click())
dropBtn.addEventListener('dragover', (event) => {
  event.preventDefault()
  dropBtn.classList.add('dragging')
})
dropBtn.addEventListener('dragleave', () => dropBtn.classList.remove('dragging'))
dropBtn.addEventListener('drop', (event) => {
  event.preventDefault()
  dropBtn.classList.remove('dragging')
  const file = event.dataTransfer?.files?.[0]
  if (!file) return
  if (file.type.startsWith('image/')) {
    void applyCustomBackgroundFile(file)
  } else if (file.type.startsWith('video/')) {
    void startVideoFile(file)
  } else {
    setError('Please drop a video (.mp4 / .webm) or image file.')
  }
})

fileInput.addEventListener('change', () => {
  const file = fileInput.files?.[0]
  fileInput.value = ''
  if (!file) return
  if (file.type.startsWith('image/')) {
    void applyCustomBackgroundFile(file)
  } else {
    void startVideoFile(file)
  }
})

themeToggle.addEventListener('click', () => {
  const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'
  setTheme(next)
})

window.addEventListener('beforeunload', () => {
  stopSession(false)
  if (activeCustomBgUrl) URL.revokeObjectURL(activeCustomBgUrl)
})

initTheme()
syncMirror()
syncSubcontrolsVisibility()
syncSwatches()
syncActiveUi()
