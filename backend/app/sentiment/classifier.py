"""Local sentiment inference: Horizon Labs multilingual-sentiment-small, quantized ONNX, on onnxruntime.

Download the model once with `python backend/scripts/download_model.py` (or `npm run model:download`).
If the model can't load, messages are treated as neutral and the dashboard shows the model as unavailable.
"""

import asyncio
import threading
import time
from pathlib import Path

import numpy as np


LABELS = ["negative", "neutral", "positive"]
MAX_TOKENS = 512


class SentimentClassifier:
    def __init__(self, model: str, model_dir: Path, timeout_s: float = 2.0):
        self.model = model
        self.path = Path(model_dir) / model
        self.timeout_s = timeout_s
        self._session = None
        self._tokenizer = None
        self._error: str | None = None
        self._lock = threading.Lock()

    @property
    def status(self) -> dict:
        return {"ready": self._session is not None, "error": self._error, "model": self.model}

    def _load(self) -> None:
        with self._lock:
            if self._session is not None or self._error is not None:
                return
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer

                tok = Tokenizer.from_file(str(self.path / "tokenizer.json"))
                tok.enable_truncation(max_length=MAX_TOKENS)
                opts = ort.SessionOptions()
                opts.log_severity_level = 3
                self._session = ort.InferenceSession(
                    str(self.path / "onnx" / "model_quantized.onnx"), opts, providers=["CPUExecutionProvider"]
                )
                self._tokenizer = tok
            except Exception as err:  # missing files, bad model, missing runtime
                self._error = str(err)

    def warmup(self) -> None:
        """Load the model and run one inference so the first real message isn't slow."""
        self._load()
        if self._session is not None:
            self._infer("warmup")

    def _infer(self, text: str) -> dict:
        enc = self._tokenizer.encode(text[:2000])
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        (logits,) = self._session.run(["logits"], {"input_ids": ids, "attention_mask": mask})
        z = logits[0] - logits[0].max()
        probs = np.exp(z) / np.exp(z).sum()
        scores = {label: float(p) for label, p in zip(LABELS, probs)}
        label = max(scores, key=scores.get)
        return {"label": label, "scores": scores, "confidence": scores[label], "source": "onnx"}

    async def classify(self, text: str) -> dict:
        """Returns {label, scores, confidence, latencyMs, source[, error]}. Never raises."""
        started = time.perf_counter()
        try:
            self._load()
            if self._session is None:
                raise RuntimeError(self._error or "model not loaded")
            result = await asyncio.wait_for(asyncio.to_thread(self._infer, text), self.timeout_s)
        except Exception as err:
            result = {**unavailable_sentiment(), "error": str(err) or type(err).__name__}
        result["latencyMs"] = (time.perf_counter() - started) * 1000
        return result


def unavailable_sentiment() -> dict:
    """Used only when the ONNX model can't run: neutral, so frustration relies on the other signals."""
    scores = {"negative": 0.0, "neutral": 1.0, "positive": 0.0}
    return {"label": "neutral", "scores": scores, "confidence": 0.0, "source": "fallback"}
