"""Download public emotion datasets and map them to our 8 signals (offline; not used at runtime).

    npm run emotion:public

- GoEmotions (Apache 2.0, Reddit comments): mapped training subset → data/public/goemotions.json
- BRIGHTER Hindi (CC-BY-4.0): test-only Hindi anger check → data/public/brighter_hin.json

data/public/ is git-ignored; this script recreates it. train_emotion.py uses goemotions.json when present (--no-goemotions to leave it out).
"""

import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

OUT = Path(__file__).resolve().parent / "data" / "public"
GO_NAMES = ["admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity", "desire",
            "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief", "joy",
            "love", "nervousness", "optimism", "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral"]
# Only these GoEmotions labels have a clear counterpart; neutral teaches "no signal".
GO_MAP = {"anger": "anger", "annoyance": "frustration", "confusion": "confusion", "gratitude": "satisfaction", "relief": "satisfaction", "neutral": None}
PER_LABEL = {"anger": 1200, "annoyance": 1200, "confusion": 1200, "gratitude": 1000, "relief": 200, "neutral": 1400}


def parquet(repo: str, path: str) -> list[dict]:
    return pq.read_table(hf_hub_download(repo, path, repo_type="dataset")).to_pylist()


def goemotions() -> list[dict]:
    rows = parquet("google-research-datasets/go_emotions", "simplified/train-00000-of-00001.parquet")
    rng = random.Random(0)
    rng.shuffle(rows)
    taken = {k: 0 for k in PER_LABEL}
    out = []
    for r in rows:
        names = [GO_NAMES[i] for i in r["labels"]]
        # Keep a comment only if every one of its emotions maps cleanly (a "sadness + anger" comment is left out).
        if not names or any(n not in GO_MAP for n in names) or ("neutral" in names and len(names) > 1):
            continue
        key = names[0]
        if taken[key] >= PER_LABEL[key]:
            continue
        taken[key] += 1
        out.append({"text": r["text"], "labels": sorted({GO_MAP[n] for n in names if GO_MAP[n]})})
    print(f"GoEmotions: {len(out)} examples {taken}")
    return out


def brighter_hindi() -> list[dict]:
    rows = []
    for split in ("train", "dev", "test"):
        rows += parquet("brighter-dataset/BRIGHTER-emotion-categories", f"hin/{split}-00000-of-00001.parquet")
    out = [{"text": r["text"], "anger": bool(r["anger"])} for r in rows]
    print(f"BRIGHTER Hindi: {len(out)} messages, {sum(r['anger'] for r in out)} with anger")
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "goemotions.json").write_text(json.dumps(goemotions(), ensure_ascii=False, indent=0))
    (OUT / "brighter_hin.json").write_text(json.dumps(brighter_hindi(), ensure_ascii=False, indent=0))
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
