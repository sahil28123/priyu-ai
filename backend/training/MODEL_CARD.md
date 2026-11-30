---
language:
- en
- hi
- multilingual
license: mit
base_model: intfloat/multilingual-e5-small
pipeline_tag: text-classification
tags:
- emotion
- multi-label
- hinglish
- onnx
- customer-support
---

# priyu-emotion-e5-small

A small, fast, multi-label **emotion and intent classifier for chat messages** in English, Hindi (Devanagari) and Hinglish (romanised Hindi). It's fine-tuned from [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) and exported as int8 ONNX: **118 MB, about 3 ms per message on a laptop CPU**.

It's built for the open-source [priyu-ai](https://github.com/sahil28123/priyu-ai) adaptive agent, which changes how it responds when a user is frustrated, angry or confused.

## Signals

Each message gets an independent 0–1 score per signal. A signal counts as "detected" when its score is at or above its threshold in `config.json`.

| Signal | Meaning |
|---|---|
| `human_request` | asks to talk to a real person, customer care, a manager |
| `anger` | hostile or insulting toward the assistant or service |
| `frustration` | things keep failing, or the user had to repeat themselves |
| `urgency` | needs it now, under time pressure |
| `escalation` | refund or cancellation demand, complaint, review or legal threat |
| `confusion` | doesn't understand the answer or the steps |
| `sarcasm` | positive-sounding but means the opposite |
| `satisfaction` | thankful, it worked, problem solved |

## Accuracy

Measured on a **hand-written held-out set of 143 messages** (English, Hindi, Hinglish, including 41 ordinary messages and traps like "I'm human too, you know"), scored one message at a time:

| Metric | Value |
|---|---|
| Macro-F1 (8 signals) | 0.79 |
| Exact match (all labels right) | 74% |
| Human request: recall / precision | 95% / 78% |
| Ordinary messages with no false signal | 83% |

For comparison, a keyword-list baseline scored macro-F1 0.56, with human-request recall of 37%.

**Limitations:**
- Trained on synthetic data, so it's weaker on very short Hinglish urgency ("fatafat batao") and on confusion.
- Treat `human_request` as a *suggestion* to confirm with the user, not as an automatic action.

## Usage

```python
import json, numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

cfg = json.load(open("config.json"))
tok = Tokenizer.from_file("tokenizer.json"); tok.enable_truncation(cfg["max_length"])
sess = ort.InferenceSession("model_int8.onnx")

enc = tok.encode(cfg["prefix"] + "yaar kitni baar bolu, abhi tak nahi hua")
logits = sess.run(None, {"input_ids": np.array([enc.ids]), "attention_mask": np.array([enc.attention_mask])})[0][0]
scores = dict(zip(cfg["labels"], (1 / (1 + np.exp(-logits))).round(3)))
detected = [l for l, p in scores.items() if p >= cfg["thresholds"][l]]
print(detected, scores)
```

Score messages one at a time. The int8 model quantizes activations per call, so batching shifts scores slightly.

## Training

- **Data:** about 3,500 labelled chat messages, generated once with Gemini. They cover many domains (travel, shopping, banking, tech support…), lengths and texting styles, messages with two signals, and hard negatives. The data and the held-out test set are in the [GitHub repo](https://github.com/sahil28123/priyu-ai/tree/main/backend/training).
- **Method:** multi-label fine-tuning (BCE loss) with the vocabulary embeddings frozen. 6 epochs; the best epoch is chosen by validation macro-F1, with one threshold per signal tuned on validation. Then int8 dynamic quantization.
- **Reproduce:** `npm run setup:train && npm run emotion:train` in the GitHub repo (about 3 minutes on Apple silicon).
