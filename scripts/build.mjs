import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { rolldown } from 'rolldown'

const packageRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const distDir = path.join(packageRoot, 'dist')

function resolveTscBin() {
  const candidate = path.join(packageRoot, 'node_modules/.bin/tsc')
  if (fs.existsSync(candidate)) return candidate
  throw new Error('Could not locate tsc binary in node_modules/.bin')
}

fs.rmSync(distDir, { recursive: true, force: true })
fs.mkdirSync(distDir, { recursive: true })

const indexBundle = await rolldown({
  input: path.join(packageRoot, 'src/index.ts'),
  platform: 'browser',
})
await indexBundle.write({
  file: path.join(distDir, 'index.js'),
  format: 'es',
  sourcemap: true,
})
await indexBundle.close()

const workerBundle = await rolldown({
  input: path.join(packageRoot, 'src/worker.ts'),
  platform: 'browser',
})
await workerBundle.write({
  file: path.join(distDir, 'worker.js'),
  format: 'es',
  sourcemap: true,
})
await workerBundle.close()

execFileSync(resolveTscBin(), ['-p', path.join(packageRoot, 'tsconfig.json')], {
  cwd: packageRoot,
  stdio: 'inherit',
})

const indexCode = fs.readFileSync(path.join(distDir, 'index.js'), 'utf8')
const requiredSnippets = [
  '../models/manifest.json',
  '../models/micromatte-v3.fp16.bin',
  './worker.js',
]
for (const snippet of requiredSnippets) {
  if (!indexCode.includes(snippet)) {
    throw new Error(`Built dist/index.js is missing expected asset URL reference: ${snippet}`)
  }
}

for (const rel of [
  'dist/index.js',
  'dist/worker.js',
  'dist/index.d.ts',
  'dist/worker.d.ts',
  'models/manifest.json',
  'models/micromatte-v3.fp16.bin',
]) {
  const full = path.join(packageRoot, rel)
  if (!fs.existsSync(full)) {
    throw new Error(`Expected package artifact missing: ${rel}`)
  }
}
