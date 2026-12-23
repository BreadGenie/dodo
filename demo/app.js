import { createDodo } from '../dist/index.js'

const stage = document.getElementById('stage')
const rawVideo = document.getElementById('rawVideo')
const dodoVideo = document.getElementById('dodoVideo')
const stageEmpty = document.getElementById('stageEmpty')
const stagePills = document.getElementById('stagePills')
const splitHandle = document.getElementById('splitHandle')
const startHeroBtn = document.getElementById('startHeroBtn')
const stopBtn = document.getElementById('stopBtn')
const splitBtn = document.getElementById('splitBtn')
const mirrorBtn = document.getElementById('mirrorBtn')
const snapshotBtn = document.getElementById('snapshotBtn')
const effectTabs = document.getElementById('effectTabs')
const tierTabs = document.getElementById('tierTabs')
const blurRow = document.getElementById('blurRow')
const blurRadiusInput = document.getElementById('blurRadius')
const blurValueEl = document.getElementById('blurValue')
const readoutLeft = document.getElementById('readoutLeft')
const readoutRight = document.getElementById('readoutRight')
const errorEl = document.getElementById('error')
const themeToggle = document.getElementById('themeToggle')

let activeSession = null
let activeRawStream = null
let currentEffect = 'high'
let currentBlurRadius = 18
let currentTier = 'auto'
let splitEnabled = false
let splitPercent = 50
let mirrored = true
let starting = false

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

function buildDodoEffectOptions() {
  if (currentEffect === 'none') {
    return { mode: 'none' }
  }
  return {
    mode: 'blur',
    blur: currentEffect === 'slight' ? 'slight' : 'high',
    blurRadius: currentBlurRadius,
  }
}

function syncSubcontrolsVisibility() {
  blurRow.hidden = currentEffect === 'none'
  blurRadiusInput.value = String(currentBlurRadius)
  blurValueEl.textContent = `${currentBlurRadius} px`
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
  stopBtn.hidden = !running
  splitBtn.disabled = !running
  snapshotBtn.disabled = !running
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
    stage.style.removeProperty('--stage-aspect')
    readoutLeft.textContent = ''
    readoutRight.textContent = ''
  }
  syncActiveUi()
}

function syncStageAspect() {
  const w = rawVideo.videoWidth
  const h = rawVideo.videoHeight
  if (w > 0 && h > 0) {
    stage.style.setProperty('--stage-aspect', `${w} / ${h}`)
  }
}

async function startDodoOnStream(stream) {
  if (starting) return
  starting = true
  setError('')
  readoutLeft.textContent = 'Loading model...'
  readoutRight.textContent = ''

  try {
    if (activeSession) {
      activeSession.dispose()
      activeSession = null
    }
    rawVideo.srcObject = stream
    await rawVideo.play().catch(() => undefined)
    syncStageAspect()

    const session = await createDodo(stream, {
      ...buildDodoEffectOptions(),
      tier: currentTier === 'auto' ? undefined : currentTier,
      onTelemetry: updateTelemetry,
      onError: (msg) => setError(`Worker error: ${msg}`),
      onContextLost: (backend) => setError(`GPU context lost (${backend}).`),
    })

    activeSession = session
    dodoVideo.srcObject = session.stream
    await dodoVideo.play().catch(() => undefined)
    syncStageAspect()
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

startHeroBtn.addEventListener('click', () => {
  void startCamera()
})

stopBtn.addEventListener('click', () => {
  stopSession(false)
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

rawVideo.addEventListener('resize', syncStageAspect)

themeToggle.addEventListener('click', () => {
  const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'
  setTheme(next)
})

window.addEventListener('beforeunload', () => {
  stopSession(false)
})

initTheme()
syncMirror()
syncSubcontrolsVisibility()
syncActiveUi()
