"""Score an emotion model on the held-out test sets.

    backend/.venv/bin/python backend/training/evaluate.py [model_dir]

Two test sets, never trained on:
- hand-written: training/data/test_set.py (143 messages, in the repo)
- real: data/private/*/test_labeled.jsonl (real customer messages, git-ignored; only on machines that have them)

Prints exact match, macro-F1, per-signal F1, human-request precision/recall and latency.
Also used by tests/test_emotion_model.py as a regression guard (hand-written set).
"""

import asyncio
import json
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
PRIVATE = BACKEND / "training" / "data" / "private"
PUBLIC = BACKEND / "training" / "data" / "public"


def real_test_set() -> list[tuple[str, set[str]]]:
    """Real labelled customer messages held out for testing (empty if this machine has none)."""
    rows = [json.loads(line) for f in sorted(PRIVATE.glob("*/test_labeled.jsonl")) for line in f.open()]
    return [(r["text"], set(r["labels"])) for r in rows]


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    f1 = {}
    for j, s in enumerate(SIGNALS):
        if not y_true[:, j].any():  # absent from this test set: false alarms still count in exact match / ordinary
            continue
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


async def evaluate(model_dir: Path, cases: list[tuple[str, set[str]]] = TEST) -> dict:
    clf = EmotionClassifier(model_dir, timeout_s=30)
    clf.warmup()
    if not clf.status["ready"]:
        raise RuntimeError(f"emotion model not available: {clf.status['error']}")
    y_true = np.array([[s in labels for s in SIGNALS] for _, labels in cases], dtype=int)
    rows, latencies = [], []
    for text, _ in cases:
        r = await clf.classify(text)
        rows.append([s in r["detected"] for s in SIGNALS])
        latencies.append(r["latencyMs"])
    m = metrics(y_true, np.array(rows, dtype=int))
    m["latency_ms_p50"] = float(np.median(latencies))
    return m


async def hindi_anger_check(model_dir: Path) -> dict | None:
    """Anger precision/recall on BRIGHTER Hindi (npm run emotion:public). Informational only: BRIGHTER's anger is
    often about news or politics, while ours is anger at the assistant or service, so low recall is expected."""
    path = PUBLIC / "brighter_hin.json"
    if not path.exists():
        return None
    rows = json.loads(path.read_text())
    clf = EmotionClassifier(model_dir, timeout_s=30)
    clf.warmup()
    pred = [("anger" in (await clf.classify(r["text"]))["detected"]) for r in rows]
    tp = sum(p and r["anger"] for p, r in zip(pred, rows))
    return {"messages": len(rows), "precision": tp / max(1, sum(pred)), "recall": tp / max(1, sum(r["anger"] for r in rows))}


if __name__ == "__main__":
    model_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else config.emotion_model_dir
    for name, cases in (("hand-written", TEST), ("real", real_test_set())):
        if not cases:
            continue
        t0 = time.perf_counter()
        m = asyncio.run(evaluate(model_dir, cases))
        print(f"{name}: {len(cases)} held-out messages ({time.perf_counter() - t0:.1f}s)")
        print(f"  exact match {m['exact_match']:.0%} | macro-F1 {m['macro_f1']:.2f} | human P {m['human_precision']:.0%} R {m['human_recall']:.0%} "
              f"| ordinary left alone {m['ordinary_left_alone']:.0%} | {m['latency_ms_p50']:.1f} ms/msg")
        print("  per-signal F1: " + ", ".join(f"{s} {v:.2f}" for s, v in m["per_signal_f1"].items()))
    h = asyncio.run(hindi_anger_check(model_dir))
    if h:
        print(f"Hindi anger check (BRIGHTER, {h['messages']} messages): precision {h['precision']:.0%}, recall {h['recall']:.0%}")
