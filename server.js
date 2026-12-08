import http from 'node:http'
import fs from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import * as local_mgr from './local/manager.mjs'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const public_dir = path.join(__dirname, 'public')
const port = process.env.PORT || 3000

const mime_types = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.bin': 'application/octet-stream',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.webp': 'image/webp'
}

function read_json_body(req) {
  return new Promise((resolve, reject) => {
    let raw = ''
    req.on('data', (chunk) => {
      raw += chunk
      if (raw.length > 100_000) reject(new Error('body too large'))
    })
    req.on('end', () => {
      try {
        resolve(raw ? JSON.parse(raw) : {})
      } catch (err) {
        reject(err)
      }
    })
    req.on('error', reject)
  })
}

async function start() {
  await local_mgr.load_local_cache()

  const server = http.createServer(async (req, res) => {
    const url_path = (req.url || '/').split('?')[0]

    if (url_path === '/api/health') {
      res.writeHead(200, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ ok: true, game: 'wormge' }))
      return
    }

    // -------------------- local llm and pixelsprite routes
    if (url_path === '/api/local/status' && req.method === 'GET') {
      res.writeHead(200, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify(await local_mgr.get_status()))
      return
    }

    if (url_path === '/api/local/clear' && req.method === 'POST') {
      res.writeHead(200, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify(await local_mgr.clear_all()))
      return
    }

    if (url_path === '/api/local/download' && req.method === 'POST') {
      const body = await read_json_body(req)
      res.writeHead(200, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify(local_mgr.start_download(String(body.target || ''))))
      return
    }

    if (url_path === '/api/local/start' && req.method === 'POST') {
      try {
        const body = await read_json_body(req)
        const out = await local_mgr.start_workers(body)
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify(out))
      } catch (err) {
        res.writeHead(500, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: err?.message || 'failed to start local workers' }))
      }
      return
    }

    if (url_path === '/api/local/word' && req.method === 'POST') {
      try {
        const body = await read_json_body(req)
        const a = String(body.a || '').trim().toLowerCase()
        const b = String(body.b || '').trim().toLowerCase()
        const op = body.op === 'sub' ? 'sub' : 'add'
        const skip_cache = Boolean(body.skip_cache)
        if (!a || !b) {
          res.writeHead(400, { 'Content-Type': 'application/json' })
          res.end(JSON.stringify({ error: 'both word a and word b are required' }))
          return
        }
        const out = await local_mgr.run_local_word(a, b, op, skip_cache)
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify(out))
      } catch (err) {
        res.writeHead(err?.status || 500, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: err?.message || 'local word failed' }))
      }
      return
    }

    if (url_path === '/api/local/icon' && req.method === 'POST') {
      try {
        const body = await read_json_body(req)
        const word = String(body.word || '').trim().toLowerCase()
        const size = Number(body.size || 16)
        const fast = Boolean(body.fast)
        const skip_cache = Boolean(body.skip_cache)
        if (!word) {
          res.writeHead(400, { 'Content-Type': 'application/json' })
          res.end(JSON.stringify({ error: 'word is required' }))
          return
        }
        const out = await local_mgr.run_local_icon(word, size, fast, skip_cache)
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify(out))
      } catch (err) {
        res.writeHead(500, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: err?.message || 'local icon failed' }))
      }
      return
    }

    const req_path = url_path === '/' ? '/local-test.html' : url_path
    const safe_path = path.normalize(req_path).replace(/^(\.\.[/\\])+/, '')
    const file_path = path.join(public_dir, safe_path)

    if (!file_path.startsWith(public_dir)) {
      res.writeHead(403)
      res.end('forbidden')
      return
    }

    try {
      const data = await fs.readFile(file_path)
      const ext = path.extname(file_path).toLowerCase()
      res.writeHead(200, {
        'Content-Type': mime_types[ext] || 'application/octet-stream',
        'Cache-Control': 'no-cache'
      })
      res.end(data)
    } catch {
      res.writeHead(404)
      res.end('not found')
    }
  })

  server.listen(port, () => {
    console.log(`wormge local playground running at http://localhost:${port}`)
    local_mgr.get_status().then((s) => {
      if (!s.llama_ready && s.models.find((m) => m.id === s.config.active_model)?.downloaded) {
        local_mgr.start_workers().catch((err) => console.log('[autostart]', err?.message))
      }
    }).catch(() => {})
  })

  const shutdown = async () => {
    await local_mgr.stop_workers()
    server.close(() => process.exit(0))
  }
  process.on('SIGINT', shutdown)
  process.on('SIGTERM', shutdown)
}

start()
