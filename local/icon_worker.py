import base64
import io
import json
import math
import os
import site
import time
from pathlib import Path
import numpy as np

# -------------------- register pip nvidia cuda and cudnn dlls on windows
if hasattr(os, "add_dll_directory"):
    _dll_dirs = {Path(__file__).resolve().parent / "bin"}
    for _sp in site.getsitepackages():
        _nv = Path(_sp) / "nvidia"
        if _nv.exists():
            _dll_dirs.update(p.parent for p in _nv.rglob("*.dll"))
    for _d in _dll_dirs:
        if _d.exists():
            os.add_dll_directory(str(_d))
            os.environ["PATH"] = str(_d) + os.pathsep + os.environ.get("PATH", "")

import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel
from tokenizers import Tokenizer
import uvicorn

try:
    import torch
    from pixelsprite_torch import TorchSpriteRunner
except Exception:
    torch = None
    TorchSpriteRunner = None

local_dir = Path(__file__).resolve().parent
cfg_path = local_dir / "config.json"
sample_cfg_path = local_dir.parent / "resources" / "config.sample.json"
if not cfg_path.exists() and sample_cfg_path.exists():
    cfg_path.write_text(sample_cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
ps_dir = local_dir / "models" / "pixelsprite"
enc_dir = local_dir / "models" / "minilm"

app = FastAPI()

state = {
    "ready": False,
    "provider": "cpu",
    "torch_runner": None,
    "enc_sess": None,
    "tokenizer": None,
    "dec_sess": None,
    "info": None,
    "tables": {},
    "palette": None,
    "text_cache": {},
}


class IconReq(BaseModel):
    word: str
    size: int = 16
    fast: bool = False
    seed: int = 0


def load_models():
    if not (enc_dir / "onnx" / "model_quantized.onnx").exists():
        raise RuntimeError("minilm text encoder not downloaded yet")

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = int(cfg.get("icon_threads", 4))
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    enc_sess = ort.InferenceSession(str(enc_dir / "onnx" / "model_quantized.onnx"), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    tok = Tokenizer.from_file(str(enc_dir / "tokenizer.json"))
    tok.enable_truncation(max_length=128)

    want_cuda = cfg.get("icon_provider", "cpu") == "cuda"
    if want_cuda and TorchSpriteRunner is not None and torch is not None and torch.cuda.is_available() and (ps_dir / "model.safetensors").exists():
        runner = TorchSpriteRunner(ps_dir)
        state.update({
            "ready": True,
            "provider": "cuda-torch-graph",
            "torch_runner": runner,
            "enc_sess": enc_sess,
            "tokenizer": tok,
        })
        return

    if not (ps_dir / "onnx" / "decoder_static.onnx").exists():
        raise RuntimeError("pixelsprite model not downloaded yet")

    # -------------------- expand decoder.f16 once to decoder.data for onnxruntime
    f16_path = ps_dir / "onnx" / "decoder.f16"
    data_path = ps_dir / "onnx" / "decoder.data"
    if not data_path.exists():
        raw_f16 = np.fromfile(f16_path, dtype=np.float16)
        raw_f16.astype(np.float32).tofile(data_path)

    info = json.loads((ps_dir / "onnx" / "embeddings.json").read_text(encoding="utf-8"))
    pal = json.loads((ps_dir / "palette.json").read_text(encoding="utf-8"))["colors"]
    emb_bytes = (ps_dir / "onnx" / "embeddings.bin").read_bytes()

    tables = {}
    for name, meta in info["tables"].items():
        count = int(np.prod(meta["shape"]))
        arr = np.frombuffer(emb_bytes, dtype=np.float32, count=count, offset=meta["offset"])
        tables[name] = arr.reshape(meta["shape"]).copy()

    avail = ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if (want_cuda and "CUDAExecutionProvider" in avail) else ["CPUExecutionProvider"]

    dec_path = ps_dir / "onnx" / "decoder_static.onnx"
    if not dec_path.exists():
        dec_path = ps_dir / "onnx" / "decoder.onnx"
    dec_sess = ort.InferenceSession(str(dec_path), sess_options=sess_opts, providers=providers)
    used_ep = dec_sess.get_providers()[0]

    state.update({
        "ready": True,
        "provider": "cuda" if "CUDA" in used_ep else "cpu",
        "torch_runner": None,
        "enc_sess": enc_sess,
        "tokenizer": tok,
        "dec_sess": dec_sess,
        "info": info,
        "tables": tables,
        "palette": np.array(pal, dtype=np.uint8),
    })


def encode_text(text):
    clean = text.strip().lower()
    if clean in state["text_cache"]:
        return state["text_cache"][clean], 0.0
    t0 = time.perf_counter()
    enc = state["tokenizer"].encode(clean)
    ids = np.array([enc.ids], dtype=np.int64)
    mask = np.ones_like(ids, dtype=np.int64)
    feeds = {"input_ids": ids, "attention_mask": mask}
    in_names = {i.name for i in state["enc_sess"].get_inputs()}
    if "token_type_ids" in in_names:
        feeds["token_type_ids"] = np.zeros_like(ids, dtype=np.int64)
    out = state["enc_sess"].run(None, feeds)[0]
    vec = out[0].mean(axis=0).astype(np.float32)
    norm = float(np.linalg.norm(vec)) or 1.0
    vec /= norm
    state["text_cache"][clean] = vec
    return vec, (time.perf_counter() - t0) * 1000.0


def sample_pixel(logits_c, logits_u, k_colors, g_shape, g_colour, rng):
    v = k_colors + 1
    e = k_colors

    def empty_log_odds(l):
        m = np.max(l[:v])
        lse = m + math.log(float(np.sum(np.exp(l[:v] - m))))
        lp = float(l[e]) - lse
        p_emp = min(math.exp(lp), 1.0 - 1e-6)
        return lp - math.log1p(-p_emp)

    if logits_u is not None:
        sc = empty_log_odds(logits_c)
        su = empty_log_odds(logits_u)
        s = su + g_shape * (sc - su)

        mc = np.max(logits_c[:k_colors])
        lsc = mc + math.log(float(np.sum(np.exp(logits_c[:k_colors] - mc))))
        mu = np.max(logits_u[:k_colors])
        lsu = mu + math.log(float(np.sum(np.exp(logits_u[:k_colors] - mu))))
        col = (logits_u[:k_colors] - lsu) + g_colour * ((logits_c[:k_colors] - lsc) - (logits_u[:k_colors] - lsu))
    else:
        s = empty_log_odds(logits_c)
        col = logits_c[:k_colors].copy()

    col -= np.max(col)
    probs = np.exp(col)
    probs /= np.sum(probs)

    p_empty = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, s))))
    if rng.random() < p_empty:
        return -1
    return int(rng.choice(k_colors, p=probs))


def generate_sprite(vec, size, fast, seed):
    if state["torch_runner"] is not None:
        rgba = state["torch_runner"].generate(vec, size, fast, seed)
        img = Image.fromarray(rgba, mode="RGBA")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    info = state["info"]
    t = state["tables"]
    d = info["d_model"]
    k_colors = info["n_colors"]
    n_layers = info["n_layers"]
    n_heads = info["n_heads"]
    hd = d // n_heads
    bos = info["bos"]
    empty_tok = info["empty"]
    kinds = info["kinds"]

    s_canvas = 32 if size == 24 else size
    w = size
    offset = (s_canvas - w) // 2
    n_pix = s_canvas * s_canvas

    cond_vec = t["cond_proj.weight"] @ vec + t["cond_proj.bias"]
    if fast:
        rows = [cond_vec]
    else:
        rows = [cond_vec, t["null_cond"]]
    b = len(rows)

    # -------------------- build 2 + s_canvas + 1 prefix tokens
    t0_len = 2 + s_canvas + 1
    x0 = np.zeros((b, t0_len, d), dtype=np.float32)
    size_idx = info["sizes"].index(s_canvas)
    for j in range(b):
        x0[j, 0] = rows[j] + t["kind"][kinds["text"]]
        x0[j, 1] = t["size_emb"][size_idx] + t["kind"][kinds["size"]]
        for r in range(s_canvas):
            x0[j, 2 + r] = t["mask_proj.bias"] + t["row"][r] + t["kind"][kinds["row_unknown"]]
        x0[j, t0_len - 1] = t["tok"][bos] + t["row"][0] + t["col"][0] + t["edge"][3] + t["kind"][kinds["pixel"]]

    sess = state["dec_sess"]
    is_static = any(i.name == "pos" for i in sess.get_inputs())

    if is_static:
        max_len = 2 + s_canvas + n_pix
        cache = [np.zeros((b, n_heads, max_len, hd), dtype=np.float32) for _ in range(2 * n_layers)]
        pos = 0

        def step(xt):
            nonlocal pos
            feeds = {
                "x": xt[:, None, :],
                "pos": np.array([pos], dtype=np.int64),
            }
            for i in range(n_layers):
                feeds[f"past_k_{i}"] = cache[2 * i]
                feeds[f"past_v_{i}"] = cache[2 * i + 1]
            outs = sess.run(None, feeds)
            pos += 1
            for i in range(2 * n_layers):
                cache[i] = outs[1 + i]
            return outs[0]

        logits = None
        for i in range(t0_len):
            logits = step(x0[:, i, :])
    else:
        # growing kv cache: process entire prefix in 1 call and attend only over past tokens
        cache = [np.zeros((b, n_heads, 0, hd), dtype=np.float32) for _ in range(2 * n_layers)]

        def run_seq(x_seq):
            feeds = {"x": x_seq}
            for i in range(n_layers):
                feeds[f"past_k_{i}"] = cache[2 * i]
                feeds[f"past_v_{i}"] = cache[2 * i + 1]
            outs = sess.run(None, feeds)
            for i in range(2 * n_layers):
                cache[i] = outs[1 + i]
            return outs[0]

        logits = run_seq(x0)

        def step(xt):
            return run_seq(xt[:, None, :])

    rng = np.random.default_rng(seed or int(time.time() * 1000) & 0xFFFFFFFF)
    out = np.full(n_pix, -1, dtype=np.int16)
    in_win = np.zeros(n_pix, dtype=bool)
    for yy in range(offset, offset + w):
        for xx in range(offset, offset + w):
            in_win[yy * s_canvas + xx] = True

    xt = np.zeros((b, d), dtype=np.float32)
    for p_idx in range(n_pix):
        if in_win[p_idx]:
            lc = logits[0, 0] if logits.ndim == 3 else logits[0]
            lu = (logits[1, 0] if logits.ndim == 3 else logits[1]) if not fast else None
            tok = sample_pixel(lc, lu, k_colors, 1.0, 2.0, rng)
            out[p_idx] = tok
            prev_tok = empty_tok if tok < 0 else tok
        else:
            prev_tok = empty_tok

        if p_idx + 1 < n_pix:
            r = (p_idx + 1) // s_canvas
            c = (p_idx + 1) % s_canvas
            tok_vec = t["tok"][prev_tok] + t["row"][r] + t["col"][c] + t["edge"][3] + t["kind"][kinds["pixel"]]
            xt[:] = tok_vec
            logits = step(xt)

    if w != s_canvas:
        out = out.reshape(s_canvas, s_canvas)[offset:offset + w, offset:offset + w].reshape(-1)

    rgba = np.zeros((w * w, 4), dtype=np.uint8)
    mask = out >= 0
    rgba[mask, :3] = state["palette"][out[mask]]
    rgba[mask, 3] = 255
    img = Image.fromarray(rgba.reshape(w, w, 4), mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@app.on_event("startup")
def on_startup():
    try:
        load_models()
    except Exception as exc:
        print(f"[icon_worker] waiting for model download: {exc}", flush=True)


@app.get("/health")
def health():
    return {"ok": state["ready"], "provider": state["provider"], "loaded": state["ready"]}


@app.post("/reload")
def reload_models():
    load_models()
    return {"ok": True, "provider": state["provider"]}


@app.post("/shutdown")
def shutdown():
    os._exit(0)


@app.post("/icon")
def make_icon(req: IconReq):
    if not state["ready"]:
        try:
            load_models()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc))
    if req.size not in (16, 24, 32):
        raise HTTPException(status_code=400, detail="size must be 16, 24, or 32")

    t0 = time.perf_counter()
    vec, enc_ms = encode_text(req.word)
    t1 = time.perf_counter()
    png_b64 = generate_sprite(vec, req.size, req.fast, req.seed)
    gen_ms = (time.perf_counter() - t1) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "word": req.word,
        "size": req.size,
        "fast": req.fast,
        "provider": state["provider"],
        "encode_ms": round(enc_ms, 1),
        "gen_ms": round(gen_ms, 1),
        "total_ms": round(total_ms, 1),
        "png_base64": png_b64,
    }


if __name__ == "__main__":
    uvicorn.run(app, host=str(cfg.get("bind_host", "127.0.0.1")), port=int(cfg.get("icon_port", 8081)), log_level="warning")
