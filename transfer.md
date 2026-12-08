# Transferring Wormge to the ASUS TUF FX705DU (Arch Linux + GTX 1650 Mobile 4 GB)

This guide moves the Wormge Node server, `llama.cpp` word-merge worker, and `pixelsprite-canvas-v2` icon worker from your Windows dev laptop to your headless Arch Linux laptop.

---

## 1. What to Copy vs. Re-Download
Copy the project folder (e.g., via `scp` / `rsync` / `git`):
- **Copy**: `server.js`, `package.json`, `public/`, `scripts/`, `data/word-list.txt`, `local/manager.mjs`, `local/icon_worker.py`, `local/pixelsprite_torch.py`, `local/download_models.py`, `local/config.arch-1650.example.json` (and `.env` if using Gemini Search grounding for daily puzzles).
- **Skip** (Windows-only or huge): `node_modules/`, `local/bin/`, `local/models/`.

On the Arch laptop (`timehuge`), clone your repo:
```bash
git clone <your-repo-url> ~/wormge
cd ~/wormge
cp local/config.arch-1650.example.json local/config.json
```

---

## 2. Setup Arch and Caddy

### A. System Packages (NVIDIA, CUDA, Node, Python, Caddy)
```bash
sudo pacman -Syu
sudo pacman -S --needed base-devel cmake git nvidia-dkms nvidia-utils cuda cudnn \
  nodejs npm python python-pip caddy
```
*(Note: If you use `linux-lts`, install `linux-lts-headers` alongside `nvidia-dkms`.)*

Install the Python dependencies for `local/icon_worker.py` (in `fish`, use `activate.fish`):
```bash
python -m venv local/venv
source local/venv/bin/activate.fish
pip install onnxruntime-gpu fastapi uvicorn huggingface_hub tokenizers pillow safetensors
pip install torch --index-url https://download.pytorch.org/whl/cu130
```
*(If `server.js` invokes `python`, either put `local/venv/bin` first in `systemd`'s `PATH` or install globally with `--break-system-packages`.)*

### B. Build `llama-server` for GTX 1650 Mobile (Turing `sm_75`)
```bash
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cd ~/llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_CURL=OFF
cmake --build build --config Release --target llama-server -j4
sudo cp build/bin/llama-server /usr/local/bin/llama-server
```

### C. Pre-Download Models
```bash
cd ~/wormge
python local/download_models.py pixelsprite gemma-4-e2b qwen3-1.7b
```

### D. Headless Laptop Server Tuning (VRAM, Lid, Battery)
1. **Boot headless** so the desktop compositor uses **0 MB** of the 1660 Ti's 6 GB VRAM:
   ```bash
   sudo systemctl set-default multi-user.target
   ```
2. **Ignore lid close** so closing the laptop doesn't sleep (`/etc/systemd/logind.conf`):
   ```ini
   HandleLidSwitch=ignore
   HandleLidSwitchExternalPower=ignore
   ```
   Then `sudo systemctl restart systemd-logind`.
3. **Cap battery charge at 60%** (supported by `asus-nb-wmi` on FX705DU) via `/etc/tmpfiles.d/asus-battery.conf`:
   ```conf
   w /sys/class/power_supply/BAT0/charge_control_end_threshold - - - - 60
   ```
   Apply immediately: `sudo systemd-tmpfiles --create`.

### E. Systemd Service (`/etc/systemd/system/wormge.service`)
```ini
[Unit]
Description=Wormge Server + Local AI Workers
After=network-online.target

[Service]
Type=simple
User=fisheater
WorkingDirectory=/home/fisheater/wormge
Environment=PATH=/home/fisheater/wormge/local/venv/bin:/usr/local/bin:/usr/bin:/bin
Environment=PORT=3000
ExecStart=/usr/bin/node /home/fisheater/wormge/server.js
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
```
Enable and start:
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now wormge
```

### F. Caddy Reverse Proxy (`/etc/caddy/Caddyfile`)
Replace `wormge.yourdomain.com` with your domain (pointed at your home IP or Cloudflare):
```caddy
wormge.yourdomain.com {
    encode zstd gzip
    reverse_proxy 127.0.0.1:3000
}
```
Enable Caddy:
```bash
sudo systemctl enable --now caddy
```
Caddy automatically handles HTTPS/TLS certificates and compresses `vocab.bin` / `words.json` / static assets.

---

## 3. Max GPU Performance Options (GTX 1650 Mobile 4 GB)

Edit `local/config.json` on the Arch laptop to fit both the LLM and `pixelsprite` inside **4 GB VRAM** without spilling into system RAM:

| Option | Windows 3050 Ti (4 GB) | Arch 1650 Mobile (4 GB Max Perf) | Why |
| :--- | :--- | :--- | :--- |
| `llama_server_bin` | `local/bin/llama-server.exe` | `llama-server` | Uses `/usr/local/bin/llama-server` built for `sm_75` |
| `active_model` | `qwen3-1.7b` | `gemma-4-e2b` or `qwen3-1.7b` | ~1.2–1.6 GB weights leave room for `pixelsprite` + 4 slots in 4 GB |
| `n_parallel` | `4` | `4` (or `6` with `qwen3-1.7b`) | Concurrent uncached merges without OOMing 4 GB VRAM |
| `ctx_size` | `2048` | `2048` | ~512 tokens/slot across 4 parallel slots |
| `gpu_layers` | `99` | `99` | Keeps 100% of LLM layers in GPU VRAM |
| `icon_provider` | `cuda` | `cuda` | `pixelsprite-canvas-v2` (~0.35 GB) runs under ~1s via CUDA Graphs |
| `icon_size` | `16` | `16` | `16x16` is 4x faster than `32x32` (256 vs 1,024 steps) |

### Extra Speed Tips for Production
- **Keep `fast: true` (no CFG)** on `pixelsprite` for live players — cuts icon generation time roughly in half (~0.7–1.2s on 1650 CUDA), and runs async behind the colored vortex orb.
- **Keep `n_parallel` at `4`** (or `6` if using `qwen3-1.7b`): `local/manager.mjs` enforces `n_parallel` via `word_queue`, deduplicates identical in-flight `(A, B)` pairs, keeps config in memory, and debounces cache writes every `500ms`.
- **Monitor VRAM**: Run `nvidia-smi` after starting `wormge` to verify ~0.5 GB free VRAM headroom under peak slots. *(If you ever want to run a 4B LLM on the 1650, set `icon_provider: "cpu"` so `pixelsprite` runs on the Ryzen 3750H instead.)*

---

## 4. Pre-Warm Daily Starters at Midnight
Run [scripts/warm-local.mjs](file:///c:/Users/fisheater/Projects/wormge/scripts/warm-local.mjs) after each daily puzzle rollover so the first wave of players hits `0ms` cached merges and icons:
```bash
node /home/fisheater/wormge/scripts/warm-local.mjs fire water star music
```
---

## 5. Using `timehuge` as a Remote GPU Backend While Developing on Windows
1. On `timehuge`, set `"bind_host": "0.0.0.0"` (or its Tailscale IP `100.124.190.15`) in `local/config.json` and restart `wormge`.
2. On your Windows laptop, set `"llama_host": "100.124.190.15"` and `"icon_host": "100.124.190.15"` in `local/config.json` and run `node server.js`.
   - Your Windows `server.js` will automatically skip spawning local GPU workers and route all merge/icon requests to `timehuge` over Tailscale.
