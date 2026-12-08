import json
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download

local_dir = Path(__file__).resolve().parent
cfg_path = local_dir / "config.json"
sample_cfg_path = local_dir.parent / "resources" / "config.sample.json"
if not cfg_path.exists() and sample_cfg_path.exists():
    cfg_path.write_text(sample_cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
models_dir = local_dir / "models"
ps_dir = models_dir / "pixelsprite"
enc_dir = models_dir / "minilm"


def download_pixelsprite():
    ps_files = [
        "model.safetensors",
        "onnx/decoder_static.onnx",
        "onnx/decoder.f16",
        "onnx/embeddings.json",
        "onnx/embeddings.bin",
        "palette.json",
        "config.json",
    ]
    for f in ps_files:
        print(f"[pixelsprite] downloading {f}...", flush=True)
        hf_hub_download(
            repo_id="ihor-umanets/pixelsprite-canvas-v2",
            revision="0a29494e9fc020a26feb6f97ec2047fc207ce898",
            filename=f,
            local_dir=str(ps_dir),
        )

    enc_files = [
        "onnx/model_quantized.onnx",
        "tokenizer.json",
        "tokenizer_config.json",
    ]
    for f in enc_files:
        print(f"[minilm] downloading {f}...", flush=True)
        hf_hub_download(
            repo_id="Xenova/paraphrase-multilingual-MiniLM-L12-v2",
            revision="2c4055b12046f11709e9df2c122e59ffbdc2f900",
            filename=f,
            local_dir=str(enc_dir),
        )
    print("[pixelsprite] ready", flush=True)


def download_llm(model_id):
    entry = next((m for m in cfg["models"] if m["id"] == model_id), None)
    if not entry:
        raise ValueError(f"unknown model id: {model_id}")
    print(f"[{model_id}] downloading {entry['repo']} / {entry['file']}...", flush=True)
    hf_hub_download(
        repo_id=entry["repo"],
        filename=entry["file"],
        local_dir=str(models_dir / "llm"),
    )
    print(f"[{model_id}] ready", flush=True)


if __name__ == "__main__":
    targets = sys.argv[1:] or ["pixelsprite", cfg["active_model"]]
    for t in targets:
        if t == "pixelsprite":
            download_pixelsprite()
        else:
            download_llm(t)
