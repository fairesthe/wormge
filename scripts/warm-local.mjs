// -------------------- pre-warm layer 1 and layer 2 merges + icons for 4 starter words
const base_url = process.env.WORMGE_URL || 'http://127.0.0.1:3000'
const starters = process.argv.slice(2)
const words = starters.length >= 2 ? starters : ['fire', 'water', 'star', 'music']

async function warm_pair(a, b, op = 'add') {
  const res = await fetch(`${base_url}/api/local/word`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ a, b, op })
  })
  const data = await res.json()
  if (!res.ok) throw new Error(data.error || `word failed: ${a} ${op} ${b}`)
  return data.word
}

async function warm_icon(word) {
  await fetch(`${base_url}/api/local/icon`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ word, size: 16, fast: true })
  })
}

async function main() {
  console.log(`warming starters: ${words.join(', ')}`)
  const discovered = new Set(words)

  // layer 1: all unique starter pairs (4 choose 2 = 6 pairs)
  const layer1_jobs = []
  for (let i = 0; i < words.length; i++) {
    for (let j = i + 1; j < words.length; j++) {
      layer1_jobs.push(warm_pair(words[i], words[j], 'add'))
    }
  }
  const layer1_words = await Promise.all(layer1_jobs)
  for (const w of layer1_words) discovered.add(w)

  // layer 2: combine each layer 1 word back with starters
  const layer2_jobs = []
  for (const w1 of layer1_words) {
    for (const s of words) {
      if (w1 !== s) layer2_jobs.push(warm_pair(w1, s, 'add'))
    }
  }
  const layer2_words = await Promise.all(layer2_jobs)
  for (const w of layer2_words) discovered.add(w)

  // warm icons for all discovered words
  for (const w of discovered) {
    await warm_icon(w)
  }

  console.log(`warmed ${discovered.size} words and icons`)
}

main().catch((err) => {
  console.error(err)
  process.exit(1)
})
