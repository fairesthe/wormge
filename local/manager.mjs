import fs from 'node:fs/promises'
import fs_sync from 'node:fs'
import path from 'node:path'
import { spawn } from 'node:child_process'
import { fileURLToPath } from 'node:url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const root_dir = path.resolve(__dirname, '..')
const cfg_path = path.join(__dirname, 'config.json')
const sample_cfg_path = path.join(root_dir, 'resources', 'config.sample.json')
const cache_path = path.join(__dirname, 'cache', 'local-cache.json')
const bench_log_path = path.join(__dirname, 'bench-log.jsonl')

let llama_proc = null
let icon_proc = null
let active_downloads = new Map()
let local_cache = {}
let cached_cfg = null
let save_timer = null
let save_running = false
let save_dirty = false
const inflight_words = new Map()
const inflight_icons = new Map()

// -------------------- bounded parallel queue with max depth safeguard so burst traffic never ooms
function create_queue(get_limit, max_queue = 64) {
  let active = 0
  const waiters = []

  const run = async (fn) => {
    const limit = Math.max(1, Number(get_limit()) || 1)
    if (active >= limit) {
      if (waiters.length >= max_queue) {
        const err = new Error('server busy: merge queue full, retry shortly')
        err.status = 503
        throw err
      }
      await new Promise((resolve) => waiters.push(resolve))
    }
    active++
    try {
      return await fn()
    } finally {
      active--
      if (waiters.length > 0 && active < Math.max(1, Number(get_limit()) || 1)) {
        const next = waiters.shift()
        next()
      }
    }
  }

  return {
    run,
    stats: () => ({ active, queued: waiters.length, max_queue })
  }
}

let cached_np = 4
const word_queue = create_queue(() => cached_np, 64)
const icon_queue = create_queue(() => 1, 64)

export async function stop_workers() {
  if (save_timer) {
    clearTimeout(save_timer)
    save_timer = null
  }
  await flush_cache_save()
  if (llama_proc) {
    llama_proc.kill()
    llama_proc = null
  }
  if (icon_proc) {
    icon_proc.kill()
    icon_proc = null
  }
}

export async function load_config() {
  if (cached_cfg) return cached_cfg
  if (!fs_sync.existsSync(cfg_path)) {
    await fs.copyFile(sample_cfg_path, cfg_path)
  }
  const cfg = JSON.parse(await fs.readFile(cfg_path, 'utf8'))
  cached_cfg = cfg
  cached_np = Number(cfg.n_parallel || 4)
  return cfg
}

export async function save_config(cfg) {
  cached_cfg = cfg
  cached_np = Number(cfg.n_parallel || 4)
  await fs.writeFile(cfg_path, JSON.stringify(cfg, null, 2))
}

export async function load_local_cache() {
  try {
    local_cache = JSON.parse(await fs.readFile(cache_path, 'utf8'))
  } catch {
    local_cache = {}
  }
}

function schedule_cache_save() {
  save_dirty = true
  if (save_timer || save_running) return
  save_timer = setTimeout(flush_cache_save, 500)
}

async function flush_cache_save() {
  save_timer = null
  if (!save_dirty || save_running) return
  save_running = true
  save_dirty = false
  try {
    await fs.mkdir(path.dirname(cache_path), { recursive: true })
    await fs.writeFile(cache_path, JSON.stringify(local_cache))
  } finally {
    save_running = false
    if (save_dirty) schedule_cache_save()
  }
}

export async function append_bench_log(entry) {
  const row = { ts: new Date().toISOString(), ...entry }
  await fs.appendFile(bench_log_path, JSON.stringify(row) + '\n')
  return row
}

export async function read_bench_logs(limit = 40) {
  try {
    const raw = await fs.readFile(bench_log_path, 'utf8')
    const lines = raw.trim().split(/\r?\n/).filter(Boolean)
    return lines.slice(-limit).reverse().map((l) => JSON.parse(l))
  } catch {
    return []
  }
}

export async function clear_all() {
  local_cache = {}
  await fs.rm(cache_path, { force: true })
  await fs.rm(bench_log_path, { force: true })
  return { ok: true }
}

function is_downloaded(cfg, id) {
  if (id === 'pixelsprite') {
    return (
      fs_sync.existsSync(path.join(__dirname, 'models', 'pixelsprite', 'onnx', 'decoder_static.onnx')) &&
      fs_sync.existsSync(path.join(__dirname, 'models', 'minilm', 'onnx', 'model_quantized.onnx'))
    )
  }
  const m = cfg.models.find((x) => x.id === id)
  if (!m) return false
  return fs_sync.existsSync(path.join(__dirname, 'models', 'llm', m.file))
}

async function ping_json(url) {
  try {
    const res = await fetch(url, { signal: AbortSignal.timeout(1200) })
    if (!res.ok) return { ok: false }
    return { ok: true, data: await res.json() }
  } catch {
    return { ok: false }
  }
}

function is_local_host(host) {
  return !host || host === '127.0.0.1' || host === 'localhost'
}

export async function get_status() {
  const cfg = await load_config()
  const llama_host = cfg.llama_host || '127.0.0.1'
  const icon_host = cfg.icon_host || '127.0.0.1'
  const llama_health = await ping_json(`http://${llama_host}:${cfg.llama_port}/health`)
  const icon_health = await ping_json(`http://${icon_host}:${cfg.icon_port}/health`)

  return {
    config: cfg,
    pixelsprite_downloaded: is_downloaded(cfg, 'pixelsprite'),
    models: cfg.models.map((m) => ({
      ...m,
      downloaded: is_downloaded(cfg, m.id),
      downloading: active_downloads.has(m.id)
    })),
    pixelsprite_downloading: active_downloads.has('pixelsprite'),
    llama_ready: llama_health.ok,
    icon_ready: Boolean(icon_health.ok && icon_health.data?.loaded),
    icon_provider_active: icon_health.data?.provider || 'offline',
    word_queue: word_queue.stats(),
    icon_queue: icon_queue.stats(),
    logs: await read_bench_logs(40)
  }
}

export function start_download(target) {
  if (active_downloads.has(target)) return { started: false, already_running: true }

  const proc = spawn('python', [path.join(__dirname, 'download_models.py'), target], {
    cwd: root_dir,
    stdio: ['ignore', 'pipe', 'pipe']
  })

  const state = { proc, log: [] }
  active_downloads.set(target, state)

  const on_data = (buf) => {
    const lines = buf.toString().split(/\r?\n/).filter(Boolean)
    for (const l of lines) {
      state.log.push(l)
      console.log(`[download:${target}] ${l}`)
    }
  }
  proc.stdout.on('data', on_data)
  proc.stderr.on('data', on_data)
  proc.on('close', (code) => {
    console.log(`[download:${target}] exited with code ${code}`)
    active_downloads.delete(target)
  })

  return { started: true }
}

async function wait_until_ready(url, timeout_ms = 30000) {
  const deadline = Date.now() + timeout_ms
  while (Date.now() < deadline) {
    const h = await ping_json(url)
    if (h.ok) return true
    await new Promise((r) => setTimeout(r, 400))
  }
  return false
}

export async function start_workers(overrides = {}) {
  const cfg = await load_config()
  if (overrides.model_id) cfg.active_model = overrides.model_id
  if (overrides.n_parallel !== undefined) cfg.n_parallel = Number(overrides.n_parallel)
  if (overrides.gpu_layers !== undefined) cfg.gpu_layers = Number(overrides.gpu_layers)
  if (overrides.ctx_size !== undefined) cfg.ctx_size = Number(overrides.ctx_size)
  if (overrides.icon_provider) cfg.icon_provider = overrides.icon_provider
  await save_config(cfg)

  const llama_host = cfg.llama_host || '127.0.0.1'
  const icon_host = cfg.icon_host || '127.0.0.1'
  let llama_ok = true

  if (is_local_host(llama_host)) {
    const model_entry = cfg.models.find((m) => m.id === cfg.active_model)
    if (!model_entry) throw new Error(`unknown model ${cfg.active_model}`)
    const gguf_path = path.join(__dirname, 'models', 'llm', model_entry.file)
    if (!fs_sync.existsSync(gguf_path)) {
      throw new Error(`${model_entry.id} is not downloaded yet`)
    }

    // restart llama-server with selected model and slot settings
    if (llama_proc) {
      llama_proc.kill()
      llama_proc = null
      await new Promise((r) => setTimeout(r, 300))
    }

    const bin_path = path.isAbsolute(cfg.llama_server_bin)
      ? cfg.llama_server_bin
      : path.join(root_dir, cfg.llama_server_bin)
    const fallback_bin = process.platform === 'win32' ? 'llama-server.exe' : 'llama-server'
    const llama_bin = fs_sync.existsSync(bin_path) ? bin_path : fallback_bin

    const args = [
      '-m', gguf_path,
      '--host', String(cfg.bind_host || '127.0.0.1'),
      '--port', String(cfg.llama_port),
      '-ngl', String(cfg.gpu_layers),
      '-np', String(cfg.n_parallel),
      '-c', String(cfg.ctx_size),
      '--reasoning-budget', '0'
    ]

    const llama_env = { ...process.env }
    if (process.platform !== 'win32') {
      const lib_dir = path.dirname(llama_bin)
      llama_env.LD_LIBRARY_PATH = llama_env.LD_LIBRARY_PATH
        ? `${lib_dir}:${llama_env.LD_LIBRARY_PATH}`
        : lib_dir
    }

    llama_proc = spawn(llama_bin, args, { cwd: root_dir, env: llama_env, stdio: ['ignore', 'pipe', 'pipe'] })
    llama_proc.stderr.on('data', (b) => {
      const s = b.toString().trim()
      if (s) console.log(`[llama] ${s.split(/\r?\n/).slice(-1)[0]}`)
    })
    llama_proc.on('close', () => {
      llama_proc = null
    })
    llama_ok = await wait_until_ready(`http://${llama_host}:${cfg.llama_port}/health`, 30000)
  } else {
    llama_ok = (await ping_json(`http://${llama_host}:${cfg.llama_port}/health`)).ok
  }

  // start or restart local icon_worker only when icon_host is local
  if (is_local_host(icon_host)) {
    const icon_h = await ping_json(`http://${icon_host}:${cfg.icon_port}/health`)
    if (!icon_h.ok || overrides.icon_provider) {
      if (icon_proc) {
        icon_proc.kill()
        icon_proc = null
        await new Promise((r) => setTimeout(r, 250))
      } else if (icon_h.ok) {
        await fetch(`http://${icon_host}:${cfg.icon_port}/shutdown`, { method: 'POST' }).catch(() => {})
        await new Promise((r) => setTimeout(r, 300))
      }
      icon_proc = spawn('python', [path.join(__dirname, 'icon_worker.py')], {
        cwd: root_dir,
        stdio: ['ignore', 'pipe', 'pipe']
      })
      icon_proc.stdout.on('data', (b) => console.log(`[icon_worker] ${b.toString().trim()}`))
      icon_proc.stderr.on('data', (b) => console.log(`[icon_worker] ${b.toString().trim()}`))
      icon_proc.on('close', () => {
        icon_proc = null
      })
    }
    await wait_until_ready(`http://${icon_host}:${cfg.icon_port}/health`, 15000)
  }

  return { ok: llama_ok, config: cfg }
}

function extract_json(text) {
  const start = text.indexOf('{')
  const end = text.lastIndexOf('}')
  if (start === -1 || end === -1) throw new Error(`model did not return json: ${text.slice(0, 80)}`)
  return JSON.parse(text.slice(start, end + 1))
}

export async function run_local_word(a, b, op = 'add', skip_cache = false) {
  const cfg = await load_config()
  const pair = op === 'sub' ? `${a}-${b}` : [a, b].sort().join('+')
  const cache_key = `word::${cfg.active_model}::${op}::${pair}`
  const t0 = performance.now()

  if (!skip_cache && local_cache[cache_key]) {
    const ms = Math.round(performance.now() - t0)
    const hit = { ...local_cache[cache_key], cached: true, ms, tok_s: 0 }
    await append_bench_log({ type: 'word', op, pair: `${a} ${op === 'sub' ? '-' : '+'} ${b}`, result: hit.word, model: cfg.active_model, ms, tok_s: 0, cached: true })
    return hit
  }

  // coalesce identical concurrent uncached requests onto one gpu slot
  if (!skip_cache && inflight_words.has(cache_key)) {
    return inflight_words.get(cache_key)
  }

  const job = word_queue.run(async () => {
    const llama_host = cfg.llama_host || '127.0.0.1'
    const h = await ping_json(`http://${llama_host}:${cfg.llama_port}/health`)
    if (!h.ok) {
      if (!is_local_host(llama_host)) {
        throw new Error(`remote llama-server at ${llama_host}:${cfg.llama_port} is unreachable`)
      }
      if (!is_downloaded(cfg, cfg.active_model)) {
        throw new Error(`${cfg.active_model} is not downloaded — click download model first`)
      }
      await start_workers()
    }
    const ask_llama = async (temp, extra_rule = '') => {
      const prompt = op === 'sub'
        ? `What literally remains if you remove or strip "${b}" away from "${a}"? First write a 3-6 word physical/logical reason in "why", then output the smaller core noun/concept in "word" (1-2 words, lowercase, NEVER "${a}", "${b}", or a synonym of them), and its hex "color".${extra_rule}
Examples:
"steam" - "fire" -> {"why":"cooling vapor turns back liquid","word":"water","color":"#3b82f6"}
"cyborg" - "robot" -> {"why":"organic person without machine parts","word":"human","color":"#f59e0b"}
"ocean" - "water" -> {"why":"empty deep seafloor left behind","word":"trench","color":"#475569"}
"brick" - "fire" -> {"why":"unbaked wet earth before kiln","word":"clay","color":"#b45309"}

Now solve:
"${a}" - "${b}" ->`
        : `What literally happens when "${a}" and "${b}" physically interact, react, or combine into something bigger or new? First write a 3-6 word cause-and-effect in "why", then output the resulting noun/concept in "word" (1-2 words, lowercase, NEVER "${a}", "${b}", or a synonym like fire->flame), and its hex "color".${extra_rule}
Examples:
"water" + "fire" -> {"why":"heat boils water into vapor","word":"steam","color":"#cbd5e1"}
"mud" + "sand" -> {"why":"mixed earth hardens into block","word":"brick","color":"#b91c1c"}
"tree" + "tree" -> {"why":"many trees form dense woods","word":"forest","color":"#15803d"}
"robot" + "brain" -> {"why":"machine fused with living mind","word":"cyborg","color":"#38bdf8"}

Now solve:
"${a}" + "${b}" ->`

      const res = await fetch(`http://${llama_host}:${cfg.llama_port}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: AbortSignal.timeout(15000),
        body: JSON.stringify({
          messages: [
            { role: 'system', content: 'You are a causal physics and crafting engine. Reply ONLY with compact JSON {"why":"...","word":"...","color":"#rrggbb"}. Never output a synonym of either input. No markdown.' },
            { role: 'user', content: prompt }
          ],
          temperature: temp,
          max_tokens: 72
        })
      })

      const data = await res.json()
      if (!res.ok) throw new Error(data.error?.message || `llama-server error ${res.status}`)

      const content = data.choices?.[0]?.message?.content || ''
      const parsed = extract_json(content)
      return {
        why: String(parsed.why || '').trim(),
        word: String(parsed.word || '').trim().toLowerCase(),
        color: /^#[0-9a-f]{6}$/i.test(String(parsed.color || '').trim())
          ? String(parsed.color).trim()
          : '#4ade80',
        tok_s: Number((data.timings?.predicted_per_second || 0).toFixed(1))
      }
    }

    let picked = await ask_llama(0.3)
    if (picked.word === a || picked.word === b) {
      picked = await ask_llama(0.6, `\nIMPORTANT: Your answer must NOT be "${a}" or "${b}".`)
    }

    const { why, word, color, tok_s } = picked
    const ms = Math.round(performance.now() - t0)

    const out = { word, why, color, model: cfg.active_model }
    local_cache[cache_key] = out
    schedule_cache_save()

    await append_bench_log({
      type: 'word',
      op,
      pair: `${a} ${op === 'sub' ? '-' : '+'} ${b}`,
      result: word,
      why,
      model: cfg.active_model,
      ms,
      tok_s,
      cached: false
    })

    return { ...out, cached: false, ms, tok_s }
  })

  if (!skip_cache) inflight_words.set(cache_key, job)
  try {
    return await job
  } finally {
    inflight_words.delete(cache_key)
  }
}

export async function run_local_icon(word, size = 16, fast = false, skip_cache = false) {
  const cfg = await load_config()
  const cache_key = `icon::${size}::${fast ? 'fast' : 'cfg'}::${word}`
  const t0 = performance.now()

  if (!skip_cache && local_cache[cache_key]) {
    const ms = Math.round(performance.now() - t0)
    await append_bench_log({ type: 'icon', word, size, fast, model: 'pixelsprite-v2', ms, cached: true })
    return { ...local_cache[cache_key], cached: true, ms }
  }

  if (!skip_cache && inflight_icons.has(cache_key)) {
    return inflight_icons.get(cache_key)
  }

  const job = icon_queue.run(async () => {
    const icon_host = cfg.icon_host || '127.0.0.1'
    const res = await fetch(`http://${icon_host}:${cfg.icon_port}/icon`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: AbortSignal.timeout(20000),
      body: JSON.stringify({ word, size, fast })
    })
    const data = await res.json()
    if (!res.ok) throw new Error(data.detail || `icon_worker error ${res.status}`)

    const ms = Math.round(performance.now() - t0)
    const out = {
      word,
      size: data.size,
      fast: data.fast,
      provider: data.provider,
      encode_ms: data.encode_ms,
      gen_ms: data.gen_ms,
      png_base64: data.png_base64
    }
    local_cache[cache_key] = out
    schedule_cache_save()

    await append_bench_log({
      type: 'icon',
      word,
      size: data.size,
      fast: data.fast,
      provider: data.provider,
      model: 'pixelsprite-v2',
      ms,
      encode_ms: data.encode_ms,
      gen_ms: data.gen_ms,
      cached: false
    })

    return { ...out, cached: false, ms }
  })

  if (!skip_cache) inflight_icons.set(cache_key, job)
  try {
    return await job
  } finally {
    inflight_icons.delete(cache_key)
  }
}
