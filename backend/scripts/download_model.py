"""Download the quantized ONNX sentiment model into models/sentiment so inference runs fully offline."""

import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import config  # noqa: E402

FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "onnx/model_quantized.onnx"]

for name in FILES:
    dest = config.sentiment_model_dir / config.sentiment_model / name
    if dest.exists() and dest.stat().st_size > 0:
        print(f"✓ {name} (cached)")
        continue
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{config.sentiment_model}/resolve/main/{name}"
    print(f"↓ {name} … ", end="", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as res, open(tmp, "wb") as out:
        shutil.copyfileobj(res, out)
    tmp.rename(dest)
    print(f"{dest.stat().st_size / 1e6:.1f} MB")
print(f"Model ready in {config.sentiment_model_dir / config.sentiment_model}")
