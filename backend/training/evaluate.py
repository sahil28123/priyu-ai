"""Score an emotion model on the held-out test set (training/data/test_set.py).

    backend/.venv/bin/python backend/training/evaluate.py [model_dir]

Prints exact match, macro-F1, per-signal F1, human-request precision/recall and latency.
Also used by tests/test_emotion_model.py as a regression guard.
"""

import asyncio
import sys
import time
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "training" / "data"))

from app.config import config  # noqa: E402
from app.sentiment.emotion import EmotionClassifier  # noqa: E402
from test_set import TEST  # noqa: E402

SIGNALS = ["human_request", "anger", "frustration", "urgency", "escalation", "confusion", "sarcasm", "satisfaction"]


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    f1 = {}
    for j, s in enumerate(SIGNALS):
        tp = int(((y_pred[:, j] == 1) & (y_true[:, j] == 1)).sum())
        p = tp / max(1, int(y_pred[:, j].sum()))
        r = tp / max(1, int(y_true[:, j].sum()))
        f1[s] = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    h = SIGNALS.index("human_request")
    tp = int(((y_pred[:, h] == 1) & (y_true[:, h] == 1)).sum())
    none = y_true.sum(1) == 0
    return {
        "exact_match": float(np.mean((y_true == y_pred).all(1))),
        "macro_f1": float(np.mean(list(f1.values()))),
        "per_signal_f1": f1,
        "human_precision": tp / max(1, int(y_pred[:, h].sum())),
        "human_recall": tp / max(1, int(y_true[:, h].sum())),
        "ordinary_left_alone": float(np.mean(y_pred[none].sum(1) == 0)),
    }


async def evaluate(model_dir: Path) -> dict:
    clf = EmotionClassifier(model_dir, timeout_s=30)
    clf.warmup()
    if not clf.status["ready"]:
        raise RuntimeError(f"emotion model not available: {clf.status['error']}")
    y_true = np.array([[s in labels for s in SIGNALS] for _, labels in TEST], dtype=int)
    rows, latencies = [], []
    for text, _ in TEST:
        r = await clf.classify(text)
        rows.append([s in r["detected"] for s in SIGNALS])
        latencies.append(r["latencyMs"])
    m = metrics(y_true, np.array(rows, dtype=int))
    m["latency_ms_p50"] = float(np.median(latencies))
    return m


if __name__ == "__main__":
    model_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else config.emotion_model_dir
    t0 = time.perf_counter()
    m = asyncio.run(evaluate(model_dir))
    print(f"{len(TEST)} held-out messages ({time.perf_counter() - t0:.1f}s)")
    print(f"exact match {m['exact_match']:.0%} | macro-F1 {m['macro_f1']:.2f} | human P {m['human_precision']:.0%} R {m['human_recall']:.0%} "
          f"| ordinary left alone {m['ordinary_left_alone']:.0%} | {m['latency_ms_p50']:.1f} ms/msg")
    print("per-signal F1: " + ", ".join(f"{s} {v:.2f}" for s, v in m["per_signal_f1"].items()))
