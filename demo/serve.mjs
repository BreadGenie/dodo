import { createReadStream, existsSync, statSync } from 'node:fs'
import { createServer } from 'node:http'
import { dirname, extname, join, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const HOST = '127.0.0.1'
const PORT = Number(process.env.PORT) || 4173

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.map': 'application/json; charset=utf-8',
  '.bin': 'application/octet-stream',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.mp4': 'video/mp4',
  '.webm': 'video/webm',
}

function resolveRequestPath(rawUrl) {
  const pathname = decodeURIComponent((rawUrl || '/').split('?')[0])
  if (pathname === '/') return { redirect: '/demo/' }
  const relative = pathname.replace(/^\/+/, '')
  let target = resolve(ROOT, relative)
  if (target !== ROOT && !target.startsWith(ROOT + sep)) {
    return { status: 403 }
  }
  if (existsSync(target) && statSync(target).isDirectory()) {
    if (!pathname.endsWith('/')) {
      return { redirect: `${pathname}/` }
    }
    target = join(target, 'index.html')
  }
  if (!existsSync(target) || !statSync(target).isFile()) {
    return { status: 404 }
  }
  return { filePath: target }
}

const server = createServer((req, res) => {
  if (req.method !== 'GET' && req.method !== 'HEAD') {
    res.writeHead(405, { 'Content-Type': 'text/plain; charset=utf-8' })
    res.end('Method Not Allowed')
    return
  }

  let resolved
  try {
    resolved = resolveRequestPath(req.url)
  } catch {
    res.writeHead(400, { 'Content-Type': 'text/plain; charset=utf-8' })
    res.end('Bad Request')
    return
  }

  if (resolved.redirect) {
    res.writeHead(302, { Location: resolved.redirect })
    res.end()
    return
  }

  if (resolved.status) {
    res.writeHead(resolved.status, { 'Content-Type': 'text/plain; charset=utf-8' })
    res.end(resolved.status === 403 ? 'Forbidden' : 'Not Found')
    return
  }

  const { filePath } = resolved
  const ext = extname(filePath).toLowerCase()
  const contentType = MIME_TYPES[ext] || 'application/octet-stream'
  const size = statSync(filePath).size

  res.writeHead(200, {
    'Content-Type': contentType,
    'Content-Length': size,
    'Cache-Control': 'no-store',
  })

  if (req.method === 'HEAD') {
    res.end()
    return
  }

  createReadStream(filePath).pipe(res)
})

server.listen(PORT, HOST, () => {
  process.stdout.write(`Dodo demo server running at http://${HOST}:${PORT}/demo/\n`)
})
