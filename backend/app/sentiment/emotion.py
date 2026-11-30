"""Emotion signals from a fine-tuned multilingual-e5-small (int8 ONNX, ~118 MB, ~3 ms/message).

Detects 8 signals by meaning, not keywords: human_request, anger, frustration, urgency,
escalation, confusion, sarcasm, satisfaction. Works for English, Hindi and Hinglish.

The model lives in models/emotion/e5-small-emotion (config.json holds labels, per-signal
thresholds and held-out metrics). To improve detection, add examples to
backend/training/data/ and retrain with backend/training/train_emotion.py — never add word lists.
"""

import asyncio
import json
import threading
import time
from pathlib import Path

import numpy as np


class EmotionClassifier:
    def __init__(self, model_dir: Path, timeout_s: float = 2.0):
        self.path = Path(model_dir)
        self.timeout_s = timeout_s
        self._session = None
        self._tokenizer = None
        self._config: dict = {}
        self._error: str | None = None
        self._lock = threading.Lock()

    @property
    def labels(self) -> list[str]:
        return self._config.get("labels", [])

    @property
    def status(self) -> dict:
        return {"ready": self._session is not None, "error": self._error, "model": self.path.name,
                "metrics": self._config.get("held_out_metrics")}

    def _load(self) -> None:
        with self._lock:
            if self._session is not None or self._error is not None:
                return
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer

                self._config = json.loads((self.path / "config.json").read_text())
                tok = Tokenizer.from_file(str(self.path / "tokenizer.json"))
                tok.enable_truncation(max_length=self._config.get("max_length", 48))
                opts = ort.SessionOptions()
                opts.log_severity_level = 3
                self._session = ort.InferenceSession(str(self.path / "model_int8.onnx"), opts, providers=["CPUExecutionProvider"])
                self._tokenizer = tok
            except Exception as err:
                self._error = str(err)

    def warmup(self) -> None:
        self._load()
        if self._session is not None:
            self._infer("warmup")

    def _infer(self, text: str) -> dict:
        enc = self._tokenizer.encode(self._config.get("prefix", "") + text[:2000])
        feed = {"input_ids": np.array([enc.ids], dtype=np.int64), "attention_mask": np.array([enc.attention_mask], dtype=np.int64)}
        logits = self._session.run(None, feed)[0][0]
        probs = 1 / (1 + np.exp(-logits))
        scores = {label: round(float(p), 4) for label, p in zip(self.labels, probs)}
        thresholds = self._config["thresholds"]
        detected = sorted((l for l, p in scores.items() if p >= thresholds[l]), key=lambda l: -scores[l])
        return {"scores": scores, "detected": detected, "source": "onnx"}

    async def classify(self, text: str) -> dict:
        """Returns {scores, detected, latencyMs, source[, error]}. Never raises: if the model is
        unavailable, no signals are detected (conversation signals and sentiment still work)."""
        started = time.perf_counter()
        try:
            self._load()
            if self._session is None:
                raise RuntimeError(self._error or "emotion model not loaded")
            result = await asyncio.wait_for(asyncio.to_thread(self._infer, text), self.timeout_s)
        except Exception as err:
            result = {"scores": {}, "detected": [], "source": "unavailable", "error": str(err) or type(err).__name__}
        result["latencyMs"] = (time.perf_counter() - started) * 1000
        return result
