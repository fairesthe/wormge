const el = {
  llama_pill: document.getElementById('llama-pill'),
  icon_pill: document.getElementById('icon-pill'),
  timing_pill: document.getElementById('timing-pill'),
  model_select: document.getElementById('model-select'),
  dl_model_btn: document.getElementById('dl-model-btn'),
  dl_ps_btn: document.getElementById('dl-ps-btn'),
  np_select: document.getElementById('np-select'),
  ngl_select: document.getElementById('ngl-select'),
  icon_dev_select: document.getElementById('icon-dev-select'),
  icon_size_select: document.getElementById('icon-size-select'),
  fast_icon: document.getElementById('fast-icon'),
  start_btn: document.getElementById('start-btn'),
  setup_msg: document.getElementById('setup-msg'),
  add_form: document.getElementById('add-form'),
  add_a: document.getElementById('add-a'),
  add_b: document.getElementById('add-b'),
  add_btn: document.getElementById('add-btn'),
  add_reroll_btn: document.getElementById('add-reroll-btn'),
  sub_form: document.getElementById('sub-form'),
  sub_a: document.getElementById('sub-a'),
  sub_b: document.getElementById('sub-b'),
  sub_btn: document.getElementById('sub-btn'),
  sub_reroll_btn: document.getElementById('sub-reroll-btn'),
  sprite_img: document.getElementById('sprite-img'),
  result_word: document.getElementById('result-word'),
  result_why: document.getElementById('result-why'),
  result_meta: document.getElementById('result-meta'),
  cache_badge: document.getElementById('cache-badge'),
  clear_all_btn: document.getElementById('clear-all-btn'),
  refresh_log_btn: document.getElementById('refresh-log-btn'),
  log_tbody: document.getElementById('log-tbody')
}

let busy = false

function hex_to_orb_filter(hex) {
  const m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex || '')
  if (!m) return ''
  const r = parseInt(m[1], 16) / 255
  const g = parseInt(m[2], 16) / 255
  const b = parseInt(m[3], 16) / 255
  const max = Math.max(r, g, b)
  const min = Math.min(r, g, b)
  const l = (max + min) / 2
  const d = max - min
  let h = 0
  let s = 0
  if (d > 0) {
    s = d / (1 - Math.abs(2 * l - 1))
    if (max === r) h = ((g - b) / d) % 6
    else if (max === g) h = (b - r) / d + 2
    else h = (r - g) / d + 4
    h = Math.round(h * 60)
    if (h < 0) h += 360
  }
  return `hue-rotate(${h}deg) saturate(${Math.round(s * 115)}%) brightness(${Math.round(75 + l * 65)}%)`
}

async function refresh_status() {
  const res = await fetch('/api/local/status')
  const s = await res.json()

  el.llama_pill.textContent = s.llama_ready ? `llama-server: ready (${s.config.active_model})` : 'llama-server: offline'
  el.icon_pill.textContent = s.icon_ready ? `pixelsprite: ready (${s.icon_provider_active})` : 'pixelsprite: offline'

  const prev_val = el.model_select.value || s.config.active_model
  el.model_select.innerHTML = ''
  for (const m of s.models) {
    const opt = document.createElement('option')
    opt.value = m.id
    const tag = m.downloading ? ' [downloading...]' : m.downloaded ? ' [downloaded]' : ' [not downloaded]'
    opt.textContent = m.label + tag
    el.model_select.appendChild(opt)
  }
  el.model_select.value = prev_val

  el.np_select.value = String(s.config.n_parallel)
  el.ngl_select.value = String(s.config.gpu_layers)
  el.icon_dev_select.value = s.config.icon_provider
  el.dl_ps_btn.textContent = s.pixelsprite_downloading
    ? 'downloading pixelsprite...'
    : s.pixelsprite_downloaded
      ? 'pixelsprite ready'
      : 'download pixelsprite'

  render_logs(s.logs || [])
}

function render_logs(logs) {
  el.log_tbody.innerHTML = ''
  for (const row of logs) {
    const tr = document.createElement('tr')
    const input_txt = row.type === 'word' ? row.pair : row.word
    const out_txt = row.type === 'word'
      ? (row.why ? `${row.result} (${row.why})` : row.result)
      : `${row.size}x${row.size}${row.fast ? ' fast' : ''}`
    const speed_txt = row.type === 'word'
      ? (row.tok_s ? `${row.tok_s} tok/s` : '--')
      : (row.gen_ms ? `enc ${row.encode_ms}ms / gen ${row.gen_ms}ms` : '--')

    tr.innerHTML = `
      <td>${row.type}</td>
      <td>${row.model || ''}</td>
      <td>${input_txt || ''}</td>
      <td>${out_txt}</td>
      <td>${row.ms}ms</td>
      <td>${speed_txt}</td>
      <td>${row.cached ? 'hit' : 'live'}</td>
    `
    el.log_tbody.appendChild(tr)
  }
}

async function trigger_download(target) {
  el.setup_msg.textContent = `starting download for ${target} (check terminal for progress)...`
  await fetch('/api/local/download', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ target })
  })
  await refresh_status()
}

async function start_workers() {
  el.start_btn.disabled = true
  el.setup_msg.textContent = `starting llama-server (${el.model_select.value}) and pixelsprite worker...`
  try {
    const res = await fetch('/api/local/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model_id: el.model_select.value,
        n_parallel: Number(el.np_select.value),
        gpu_layers: Number(el.ngl_select.value),
        icon_provider: el.icon_dev_select.value
      })
    })
    const data = await res.json()
    if (!res.ok) throw new Error(data.error || `http ${res.status}`)
    el.setup_msg.textContent = data.ok ? 'local workers online!' : 'workers still booting...'
  } catch (err) {
    el.setup_msg.textContent = `error: ${err?.message || err}`
  } finally {
    el.start_btn.disabled = false
    await refresh_status()
  }
}

async function run_op(op, skip_cache = false) {
  if (busy) return
  const a = (op === 'sub' ? el.sub_a.value : el.add_a.value).trim().toLowerCase()
  const b = (op === 'sub' ? el.sub_b.value : el.add_b.value).trim().toLowerCase()
  if (!a || !b) return

  busy = true
  el.add_btn.disabled = true
  el.add_reroll_btn.disabled = true
  el.sub_btn.disabled = true
  el.sub_reroll_btn.disabled = true
  el.result_word.textContent = '...'
  el.result_why.textContent = ''
  el.result_meta.textContent = 'generating word...'
  el.cache_badge.textContent = 'running'

  try {
    const w_res = await fetch('/api/local/word', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ a, b, op, skip_cache })
    })
    const w = await w_res.json()
    if (!w_res.ok) throw new Error(w.error || `http ${w_res.status}`)

    el.result_word.textContent = w.word
    el.result_why.textContent = w.why ? `why: ${w.why}` : ''
    el.sprite_img.src = '/assets/vortex.webp'
    el.sprite_img.style.filter = hex_to_orb_filter(w.color)
    el.timing_pill.textContent = `word: ${w.ms}ms (${w.tok_s || 0} tok/s) | icon: drawing...`
    el.result_meta.textContent = `${w.model} | drawing ${el.icon_size_select.value}x${el.icon_size_select.value} icon...`

    const i_res = await fetch('/api/local/icon', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        word: w.word,
        size: Number(el.icon_size_select.value),
        fast: el.fast_icon.checked,
        skip_cache
      })
    })
    const ic = await i_res.json()
    if (!i_res.ok) throw new Error(ic.error || `http ${i_res.status}`)

    el.sprite_img.style.filter = ''
    el.sprite_img.src = `data:image/png;base64,${ic.png_base64}`
    el.timing_pill.textContent = `word: ${w.ms}ms (${w.tok_s || 0} tok/s) | icon: ${ic.ms}ms`
    el.result_meta.textContent = `word ${w.ms}ms | icon enc ${ic.encode_ms}ms + gen ${ic.gen_ms}ms (${ic.provider})`
    el.cache_badge.textContent = `w:${w.cached ? 'hit' : 'live'} i:${ic.cached ? 'hit' : 'live'}`
  } catch (err) {
    el.result_meta.textContent = `error: ${err?.message || err}`
    el.cache_badge.textContent = 'error'
  } finally {
    busy = false
    el.add_btn.disabled = false
    el.add_reroll_btn.disabled = false
    el.sub_btn.disabled = false
    el.sub_reroll_btn.disabled = false
    await refresh_status()
  }
}

el.dl_model_btn.addEventListener('click', () => trigger_download(el.model_select.value))
el.dl_ps_btn.addEventListener('click', () => trigger_download('pixelsprite'))
el.start_btn.addEventListener('click', start_workers)
el.refresh_log_btn.addEventListener('click', refresh_status)
el.clear_all_btn.addEventListener('click', async () => {
  await fetch('/api/local/clear', { method: 'POST' })
  el.result_word.textContent = '---'
  el.result_why.textContent = ''
  el.result_meta.textContent = ''
  el.cache_badge.textContent = 'idle'
  el.timing_pill.textContent = 'word: -- | icon: --'
  el.sprite_img.style.filter = ''
  el.sprite_img.src = '/assets/vortex.webp'
  await refresh_status()
})

el.add_form.addEventListener('submit', (e) => {
  e.preventDefault()
  run_op('add', false)
})
el.add_reroll_btn.addEventListener('click', () => run_op('add', true))

el.sub_form.addEventListener('submit', (e) => {
  e.preventDefault()
  run_op('sub', false)
})
el.sub_reroll_btn.addEventListener('click', () => run_op('sub', true))

for (const btn of document.querySelectorAll('.preset-btn')) {
  btn.addEventListener('click', () => {
    const op = btn.dataset.op || 'add'
    if (op === 'sub') {
      el.sub_a.value = btn.dataset.a
      el.sub_b.value = btn.dataset.b
    } else {
      el.add_a.value = btn.dataset.a
      el.add_b.value = btn.dataset.b
    }
    run_op(op, false)
  })
}

refresh_status()
setInterval(refresh_status, 5000)
