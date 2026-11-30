"""Download both local models so inference runs fully offline:
- sentiment: Horizon-Labs/multilingual-sentiment-small (quantized ONNX) → models/sentiment/
- emotion:   the project's fine-tuned e5-small (EMOTION_MODEL_REPO on Hugging Face) → models/emotion/e5-small-emotion/

Run with `npm run model:download` (also part of `npm run setup`). Already-downloaded files are skipped.
"""

import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import config  # noqa: E402

DOWNLOADS = [
    (config.sentiment_model, config.sentiment_model_dir / config.sentiment_model,
     ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "onnx/model_quantized.onnx"]),
    (config.emotion_model_repo, config.emotion_model_dir, ["config.json", "tokenizer.json", "model_int8.onnx"]),
]


def fetch(repo: str, dest_dir: Path, files: list[str]) -> bool:
    for name in files:
        dest = dest_dir / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"✓ {repo}/{name} (cached)")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{repo}/resolve/main/{name}"
        print(f"↓ {repo}/{name} … ", end="", flush=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            with urllib.request.urlopen(url) as res, open(tmp, "wb") as out:
                shutil.copyfileobj(res, out)
        except urllib.error.HTTPError as err:
            tmp.unlink(missing_ok=True)
            print(f"failed ({err.code})")
            return False
        tmp.rename(dest)
        print(f"{dest.stat().st_size / 1e6:.1f} MB")
    return True


ok = True
for repo, dest_dir, files in DOWNLOADS:
    if fetch(repo, dest_dir, files):
        print(f"Model ready in {dest_dir}")
    else:
        ok = False
        print(f"Could not download {repo}. The app still runs; this model's signals will show as unavailable.")
sys.exit(0)  # never fail setup: the app runs without a model, it just reports it as unavailable
