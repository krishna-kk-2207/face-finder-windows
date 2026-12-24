"""One-time build step: turns the downloaded CLIP model (OpenAI CLIP ViT-B/32, MIT licence,
ONNX copy from huggingface.co/Xenova/clip-vit-base-patch32) into the small OpenVINO files the app ships.

Weights are stored as 8-bit numbers (a quarter of the original size); the maths still runs in 16/32-bit.
Needs the build-only tool "nncf" (pip install nncf); the app itself never uses it.

    .venv\\Scripts\\python.exe build_assets\\convert_clip.py
"""
import os
import shutil

import openvino as ov
import nncf

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "clip_download")
OUT = os.path.join(os.path.dirname(HERE), "models")

for name, out in (("vision_model", "clip_image"), ("text_model", "clip_text")):
    m = ov.convert_model(os.path.join(SRC, "onnx", name + ".onnx"))
    m = nncf.compress_weights(m, mode=nncf.CompressWeightsMode.INT8_ASYM)
    ov.save_model(m, os.path.join(OUT, out + ".xml"), compress_to_fp16=True)
    print(out, os.path.getsize(os.path.join(OUT, out + ".bin")) // 1024 // 1024, "MB")

# the word list the text side needs (vocab + merges), kept small: one gzipped json
import gzip, json
with open(os.path.join(SRC, "vocab.json"), encoding="utf-8") as f:
    vocab = json.load(f)
with open(os.path.join(SRC, "merges.txt"), encoding="utf-8") as f:
    merges = [ln.rstrip("\n") for ln in f if ln.strip() and not ln.startswith("#version")]
with gzip.open(os.path.join(OUT, "clip_words.json.gz"), "wt", encoding="utf-8") as f:
    json.dump({"vocab": vocab, "merges": merges}, f, ensure_ascii=False, separators=(",", ":"))
print("clip_words.json.gz", os.path.getsize(os.path.join(OUT, "clip_words.json.gz")) // 1024, "KB")
