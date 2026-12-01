---
language:
- en
- hi
- multilingual
license: mit
base_model: intfloat/multilingual-e5-small
pipeline_tag: text-classification
library_name: onnx
tags:
- emotion
- intent
- multi-label
- hinglish
- hindi
- onnx
- int8
- customer-support
- chatbot
metrics:
- f1
---

# priyu-emotion-e5-small

A small, fast, multi-label **emotion and intent classifier for chat messages** in **English, Hindi (Devanagari) and Hinglish** (romanised Hindi mixed with English).

| | |
|---|---|
| Base model | [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) (118M params) |
| Format | ONNX, int8 dynamic quantization |
| Size | 118 MB model + 17 MB tokenizer |
| Speed | **~3 ms per message** on a laptop CPU (Apple M-series, onnxruntime) |
| Output | 8 independent scores (0–1), one per signal, with a tuned threshold per signal |
| Held-out macro-F1 | **0.79** (8 signals, 143 hand-written messages) |

## What it's for

This model is the emotional-intelligence part of **[priyu-ai](https://github.com/sahil28123/priyu-ai)**, an open-source, single-conversation AI agent. The agent researches the web, drives a real browser, and **changes how it behaves depending on the user's state of mind**.

Every incoming user message is scored by two small local models in parallel, with no API calls and no keyword lists:
1. a sentiment model (negative / neutral / positive): [Horizon-Labs/multilingual-sentiment-small](https://huggingface.co/Horizon-Labs/multilingual-sentiment-small);
2. **this model**, which says *what kind* of emotion or intent is present.

The agent combines these scores with conversation signals (repeated questions, failed tool calls, shouting in caps) into a smoothed **frustration score**. That score drives five behaviour modes: normal → concerned → frustrated → angry → human takeover. Each mode changes the agent's tone, verbosity, whether it asks questions, and whether it offers a human. When `human_request` fires, the agent asks the user (or calls a handover tool if the request is clear); the model alone never locks the conversation.

## Signals

| Signal | Meaning | Example |
|---|---|---|
| `human_request` | asks to talk to a real person, customer care, a manager | "koi insaan available hai?" |
| `anger` | hostile or insulting toward the assistant or service | "ekdum ghatiya jawab" |
| `frustration` | things keep failing, or the user had to repeat themselves | "baar baar wahi error aa raha hai" |
| `urgency` | needs it now, under time pressure | "my train is in 20 minutes, which platform?" |
| `escalation` | refund or cancellation demand, complaint, review or legal threat | "consumer forum mein complaint daal dunga" |
| `confusion` | doesn't understand the answer, a term or the steps | "मुझे समझ नहीं आ रहा क्या करूँ" |
| `sarcasm` | positive-sounding but means the opposite | "wah, kya kamaal ka jawab hai, ekdum galat" |
| `satisfaction` | thankful, it worked, problem solved | "badhiya, ho gaya kaam" |

Signals are independent, so a message can have several ("refund do jaldi, bahut ho gaya" → escalation + urgency + frustration) or none (most ordinary messages).

## Results

### Evaluation set

- **143 messages written by hand before any training data was generated, and never used for training.**
  - 102 carry at least one signal, 11 carry two or three, and 41 are ordinary messages.
  - The ordinary messages include deliberate traps: "I'm human too, you know", "what's the difference between a manager and a supervisor", "how do refunds usually work on airline tickets?".
- **Language mix:** 101 English, 27 Hinglish, 15 Hindi. It's English-heavy; see the limitations below.
- **Leakage guard:** any training message whose embedding is more than 0.92 cosine-similar to a test message was removed before training (158 removed).
- **Scoring:** messages are scored **one at a time**, as in production. Thresholds were tuned on a validation split, never on this test set.

### Overall

| Metric | Value |
|---|---|
| Macro-F1 over 8 signals | **0.79** |
| Exact match (every label of the message right) | 74% |
| `human_request`: recall / precision | **95%** / 78% |
| Ordinary messages with no false signal | 83% |
| Median latency | 2.6 ms |

### Per signal

| Signal | Precision | Recall | F1 | Test messages |
|---|---|---|---|---|
| human_request | 0.78 | 0.95 | 0.86 | 19 |
| anger | 1.00 | 0.50 | 0.67 | 14 |
| frustration | 0.87 | 0.65 | 0.74 | 20 |
| urgency | 1.00 | 0.75 | 0.86 | 16 |
| escalation | 0.75 | 1.00 | 0.86 | 12 |
| confusion | 0.57 | 0.92 | 0.71 | 13 |
| sarcasm | 0.69 | 1.00 | 0.82 | 9 |
| satisfaction | 0.89 | 0.73 | 0.80 | 11 |

### Compared with other approaches (same 143-message test set)

| Approach | Macro-F1 | Human-request recall | Size | Speed |
|---|---|---|---|---|
| Keyword / regex lists (EN + HI + Hinglish) | 0.56 | 37% | — | <1 ms |
| Frozen e5-small + logistic regression | 0.65 | 89% | 118 MB | 2 ms |
| Frozen e5-base + logistic regression | 0.74 | 89% | 280 MB | 5 ms |
| Frozen gte-multilingual-base + logistic regression | 0.73 | 95% | 340 MB | 5 ms |
| **This model (fine-tuned e5-small, int8)** | **0.79** | **95%** | **118 MB** | **3 ms** |

### Example mistakes (from the test set)

| Message | Expected | Predicted |
|---|---|---|
| "tum kisi kaam ke nahi ho" | anger | human_request |
| "who built this garbage" | anger | — |
| "you're going in circles" | frustration | — |
| "fatafat batao" | urgency | confusion |
| "great, now it's even worse, thanks a lot" | sarcasm, frustration | sarcasm, satisfaction |
| "perfect, booking confirmed" | satisfaction | sarcasm |
| "I'm human too, you know" | — | human_request |
| "explain how chargebacks work" | — | confusion |

## Training data

**3,691 labelled chat messages** (3,533 after the leakage guard), generated once, offline, with Google Gemini (`gemini-3.5-flash-lite`). Gemini wrote the training examples only; the model runs fully locally. The data is in the GitHub repo: [`backend/training/data/train.json`](https://github.com/sahil28123/priyu-ai/blob/main/backend/training/data/train.json).

| Label | Examples |
|---|---|
| frustration | 598 |
| escalation | 490 |
| urgency | 487 |
| human_request | 460 |
| confusion | 435 |
| anger | 414 |
| sarcasm | 350 |
| satisfaction | 296 |
| *no signal (ordinary + hard negatives)* | 630 |
| messages with 2 signals | 469 |

- **Languages** (approximate): 1,312 English, 1,427 Hinglish, 952 Hindi in Devanagari.
- **Length:** 12 words on average, from 1-word texts to 30-word messages with context.

**How it was generated:**
1. **Per signal:** a short definition, about ten everyday domains (travel, shopping, phones and apps, food, banking, studies, jobs, trains and flights, health appointments, events), and six writing styles: very short texting, medium, long with context, messy WhatsApp style with typos, formal, and mixed.
2. **Very short Hinglish and Hindi texting:** 1–5 words with slang ("yaar", "bhai", "arre"), added after the first version missed short messages.
3. **Two-signal messages,** e.g. human_request + anger, frustration + urgency, escalation + urgency, sarcasm + frustration.
4. **Hard negatives:** ordinary messages that mention trigger topics without the emotion, e.g. refund policies, "my manager asked me…", "urgent care", movie reviews calling something "terrible", and calm imperatives like "send the link again".
5. **Deduplication:** case-insensitive.

## Training procedure

| | |
|---|---|
| Architecture | e5-small encoder → mean pooling → dropout 0.1 → linear layer (384 → 8) |
| Input | `"query: " + message`, max 48 tokens |
| Loss | binary cross-entropy per signal, positive weights clipped to 1–6 |
| Frozen | word-embedding table (250k-token vocabulary); 21.4M of 117.7M parameters trained |
| Optimiser | AdamW (weight decay 0.01), one-cycle LR: 4e-5 encoder, 1e-3 head |
| Schedule | 6 epochs, batch 32, best epoch by validation macro-F1 (10% split) |
| Thresholds | one per signal, chosen on validation (accuracy + ½·F1) |
| Hardware / time | MacBook Air (Apple silicon, MPS), about 3 minutes |
| Validation macro-F1 | 0.83 (versus 0.79 on the hand-written test set) |

**Quantization:** dynamic int8 (118 MB, 3 ms) was compared with weight-only int8 (409 MB, 15 ms). Their accuracy was similar, so dynamic int8 was chosen.

## Files

| File | |
|---|---|
| `model_int8.onnx` | the classifier. Inputs `input_ids`, `attention_mask` (int64); output `logits` [batch, 8] |
| `tokenizer.json` | XLM-R SentencePiece tokenizer (from e5-small) |
| `config.json` | labels, input prefix, max length, per-signal thresholds, held-out metrics |

## Usage

```python
import json, numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

cfg = json.load(open("config.json"))
tok = Tokenizer.from_file("tokenizer.json"); tok.enable_truncation(cfg["max_length"])
sess = ort.InferenceSession("model_int8.onnx")

def emotions(text: str) -> dict:
    enc = tok.encode(cfg["prefix"] + text)
    logits = sess.run(None, {"input_ids": np.array([enc.ids]), "attention_mask": np.array([enc.attention_mask])})[0][0]
    scores = dict(zip(cfg["labels"], (1 / (1 + np.exp(-logits))).round(3)))
    return {"detected": [l for l, p in scores.items() if p >= cfg["thresholds"][l]], "scores": scores}

print(emotions("yaar kitni baar bolu, abhi tak nahi hua"))   # → frustration
print(emotions("koi insaan hai kya wahan"))                   # → human_request
```

Download with `huggingface_hub` (`hf download sahil281203/priyu-emotion-e5-small`) or the plain `resolve/main/<file>` URLs. Score messages **one at a time**: the int8 model quantizes activations per call, so batching shifts scores slightly.

## Intended use and limitations

**Intended for:** adapting a chatbot or support assistant's tone and next step; routing or prioritising conversations; dashboards of customer emotion in English, Hindi or Hinglish chat.

**Not intended for:** clinical, mental-health or safety-critical judgements; decisions about people (hiring, credit, moderation bans); automatic actions without confirmation. In particular, treat `human_request` as a prompt to confirm with the user.

**Known limitations:**
- **Synthetic training data.** It was written by an LLM, which is cleaner and more explicit than real chat. The model partly learns that style: validation macro-F1 is 0.83 against 0.79 on human-written messages. Real, corrected user messages are the best next step.
- **Anger recall is low (0.50).** Insults without explicit hostility ("who built this garbage") are often missed, though when it does flag anger it is reliable (precision 1.00).
- **Confusion over-fires** on neutral "how does X work / explain Y" questions.
- **Sarcasm and satisfaction can swap** on short positive-sounding messages ("perfect, booking confirmed").
- **Very short Hinglish** remains harder ("fatafat batao" → confusion instead of urgency).
- **The test set is English-heavy** (101 of 143), so the Hindi and Hinglish numbers rest on fewer examples.
- Each message is scored in isolation. Conversation context (repeated questions, failed actions) is handled by the agent, not the model.

## Reproduce or improve

```bash
git clone https://github.com/sahil28123/priyu-ai && cd priyu-ai
npm run setup && npm run setup:train   # app + PyTorch for training
npm run emotion:data                   # optional: generate more examples (needs GEMINI_API_KEY)
npm run emotion:train                  # ~3 min; installs only if it beats the current model
npm run emotion:eval                   # score on the held-out test set
```

## License and acknowledgements

- MIT, like the base model [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small).
- Training examples were generated with Google Gemini.
- Built for [priyu-ai](https://github.com/sahil28123/priyu-ai).
