"""Publish the installed emotion model to Hugging Face (public), so `npm run model:download` can fetch it.

    backend/.venv/bin/hf auth login                 # once: paste a Hugging Face token with write access
    npm run emotion:publish                          # uploads config.json, model_int8.onnx, tokenizer.json + model card

Repo: EMOTION_MODEL_REPO (default sahil281203/priyu-emotion-e5-small). Re-run after retraining to publish
a new version; Hugging Face keeps every previous version in the repo history.
"""

import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from app.config import config  # noqa: E402

FILES = ["config.json", "model_int8.onnx", "tokenizer.json"]


def main() -> None:
    src = config.emotion_model_dir
    missing = [f for f in FILES if not (src / f).exists() or (src / f).stat().st_size < 1000 and f != "config.json"]
    if missing:
        sys.exit(f"Model files missing or incomplete in {src}: {missing}. Train it first (npm run emotion:train).")
    api = HfApi()
    user = api.whoami()["name"]
    repo = config.emotion_model_repo
    print(f"Logged in to Hugging Face as {user}; publishing {src} → {repo} (public)")
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for f in FILES:
            shutil.copy2(src / f, Path(tmp) / f)
        shutil.copy2(BACKEND / "training" / "MODEL_CARD.md", Path(tmp) / "README.md")
        api.upload_folder(folder_path=tmp, repo_id=repo, repo_type="model", commit_message="Publish emotion model")
    print(f"Published: https://huggingface.co/{repo}")


if __name__ == "__main__":
    main()
