"""Regression guard: the installed emotion model must keep its accuracy on the held-out test set.
Skipped if the model isn't installed (see backend/training/train_emotion.py)."""

import sys
from pathlib import Path

import pytest

from app.config import config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

pytestmark = pytest.mark.skipif(not (config.emotion_model_dir / "model_int8.onnx").exists(), reason="emotion model not installed")


async def test_emotion_model_accuracy_on_held_out_set():
    from evaluate import evaluate

    m = await evaluate(config.emotion_model_dir)
    assert m["macro_f1"] >= 0.75, m
    assert m["human_recall"] >= 0.85, m
    assert m["human_precision"] >= 0.75, m  # flags only prompt the LLM to confirm; they never lock the chat
    assert m["latency_ms_p50"] < 50, m
