# Wormge

## by fairesthe

A daily word-merging and pixel-icon game powered by local LLM inference (`llama.cpp`) and `pixelsprite-canvas-v2` (PyTorch `fp16` + CUDA Graphs), served by a zero-dependency Node.js server.

## Quick Start

1. **Pre-download models** (writes to `local/models/`):
   ```bash
   python local/download_models.py pixelsprite qwen3-1.7b
   ```
   Optional models in `local/config.json`: `gemma-4-e2b`, `qwen3-4b`, `gemma-4-e4b`.

2. **Start the server**:
   ```bash
   node server.js
   ```
   Open **http://localhost:3000** to access the local AI playground (model switcher, `+`/`-` merge tester, pixel icon preview, and speed benchmark log).

## Architecture
- **`server.js`**: Zero-dependency Node.js HTTP server serving `public/` and `/api/local/*`.
- **`local/manager.mjs`**: Manages `llama-server` and `local/icon_worker.py`, enforces bounded parallel slots (`n_parallel`) + FIFO overflow queue (`max_queue = 64`), coalesces duplicate in-flight requests, and debounces cache writes to `local/cache/local-cache.json`.
- **`local/icon_worker.py` & `local/pixelsprite_torch.py`**: Runs `pixelsprite-canvas-v2` in `fp16` with `torch.cuda.CUDAGraph` on CUDA (with ONNX Runtime CPU fallback).
- **`scripts/warm-local.mjs`**: Pre-warms Layer 1 & Layer 2 merges + icons for 4 starter words:
  ```bash
  node scripts/warm-local.mjs fire water star music
  ```
- **`scripts/make_vortex.py`**: Generates the 16x16 animated loading orb (`public/assets/vortex.webp`).

## Deployment (Arch Linux + Caddy)
See [transfer.md](transfer.md) for setting up Arch Linux, NVIDIA/CUDA/cuDNN, building `llama-server`, `systemd`, Caddy HTTPS, and 4 GB GTX 1650 Mobile tuning (`resources/config.arch-1650.sample.json`). *(Starting the server auto-generates `local/config.json` from `resources/config.sample.json` if missing.)*
