"""Fine-tune multilingual-e5-small as the 8-signal emotion classifier and export it as int8 ONNX.

    backend/.venv/bin/pip install -r backend/requirements-train.txt     # once (PyTorch etc.)
    backend/.venv/bin/python backend/training/train_emotion.py         # ~3 min on an Apple-silicon Mac

Data: data/train.json (synthetic, in the repo) + data/private/*/train_labeled.jsonl (real customer messages labelled
by label_real.py, git-ignored; rows marked uncertain are skipped) + data/public/goemotions.json (GoEmotions subset from
prepare_public.py, used if present; --no-goemotions leaves it out).

Steps: drop training messages that nearly duplicate held-out test messages → fine-tune (vocabulary
frozen, ~21M trainable params, 6 epochs, best epoch by validation macro-F1) → tune one threshold per
signal on validation → export int8 ONNX → score on the held-out test sets → install into
models/emotion/e5-small-emotion only if it is at least as good as the current model (or --force).

Memory: needs ~2 GB free RAM. Close heavy apps on an 8 GB machine.
"""

import argparse
import asyncio
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "training"))
sys.path.insert(0, str(BACKEND / "training" / "data"))
from app.config import config  # noqa: E402
from evaluate import PRIVATE, PUBLIC, SIGNALS, evaluate, hindi_anger_check, real_test_set  # noqa: E402
from test_set import TEST  # noqa: E402

BASE_MODEL = "intfloat/multilingual-e5-small"
PREFIX, MAX_LEN, EPOCHS, BATCH = "query: ", 48, 6, 32


class Classifier(torch.nn.Module):
    def __init__(self, base: str):
        super().__init__()
        self.enc = AutoModel.from_pretrained(base)
        self.drop = torch.nn.Dropout(0.1)
        self.head = torch.nn.Linear(self.enc.config.hidden_size, len(SIGNALS))

    def pooled(self, input_ids, attention_mask):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).float()
        return (h * m).sum(1) / m.sum(1)

    def forward(self, input_ids, attention_mask):
        return self.head(self.drop(self.pooled(input_ids, attention_mask)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE_MODEL, help="HF id or local path of the base model")
    ap.add_argument("--out", default=str(config.emotion_model_dir))
    ap.add_argument("--force", action="store_true", help="install even if it scores lower than the current model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-goemotions", action="store_true", help="leave out data/public/goemotions.json (used by default if present)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

    data = json.loads((BACKEND / "training" / "data" / "train.json").read_text())
    real = [json.loads(line) for f in sorted(PRIVATE.glob("*/train_labeled.jsonl")) for line in f.open()]
    data += [r for r in real if not r["uncertain"]]
    go_path = PUBLIC / "goemotions.json"
    public = json.loads(go_path.read_text()) if go_path.exists() and not args.no_goemotions else []
    data += public
    real_test = real_test_set()
    print(f"{len(data)} examples ({sum(not r['uncertain'] for r in real)} real, {len(public)} GoEmotions); "
          f"test sets: {len(TEST)} hand-written, {len(real_test)} real", flush=True)
    texts = [d["text"] for d in data]
    Y = np.array([[s in d["labels"] for s in SIGNALS] for d in data], dtype=np.float32)
    tok = AutoTokenizer.from_pretrained(args.base)
    model = Classifier(args.base).to(dev)

    def encode(batch):
        enc = tok([PREFIX + t for t in batch], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        return enc["input_ids"].to(dev), enc["attention_mask"].to(dev)

    # Leakage guard: drop training messages that are near-duplicates of held-out test messages.
    with torch.no_grad():
        def embed(batch_texts):
            out = []
            for i in range(0, len(batch_texts), 64):
                v = model.pooled(*encode(batch_texts[i:i + 64]))
                out.append(torch.nn.functional.normalize(v, dim=-1).cpu().numpy())
            return np.vstack(out)
        keep = (embed(texts) @ embed([t for t, _ in TEST + real_test]).T).max(1) < 0.92
    texts = [t for t, k in zip(texts, keep) if k]
    Y = Y[keep]
    idx = rng.permutation(len(texts))
    val_i, fit_i = idx[: len(idx) // 10], idx[len(idx) // 10:]
    print(f"{len(texts)} training examples ({int((~keep).sum())} near-duplicates of test messages removed), device {dev}", flush=True)

    for p in model.enc.embeddings.parameters():  # freeze the 250k-token vocabulary table: 4x less memory
        p.requires_grad = False
    pos = Y[fit_i].mean(0)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(np.clip((1 - pos) / pos, 1, 6), dtype=torch.float32).to(dev))
    opt = torch.optim.AdamW([{"params": [p for p in model.enc.parameters() if p.requires_grad], "lr": 4e-5},
                             {"params": model.head.parameters(), "lr": 1e-3}], weight_decay=0.01)
    steps = EPOCHS * (len(fit_i) // BATCH + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[4e-5, 1e-3], total_steps=steps, pct_start=0.1)

    def predict(batch_texts):
        model.eval()
        with torch.no_grad():
            return np.vstack([torch.sigmoid(model(*encode(batch_texts[i:i + 64]))).cpu().numpy() for i in range(0, len(batch_texts), 64)])

    def tune_thresholds(P, Yv):
        grid = np.arange(0.1, 0.95, 0.025)
        def score(j, t):
            pred = P[:, j] >= t
            f1 = 2 * (pred & (Yv[:, j] == 1)).sum() / max(1, pred.sum() + Yv[:, j].sum())
            return (pred == Yv[:, j]).mean() + 0.5 * f1
        return np.array([grid[int(np.argmax([score(j, t) for t in grid]))] for j in range(Yv.shape[1])])

    val_texts, Yval = [texts[i] for i in val_i], Y[val_i].astype(int)
    best = (-1.0, None, None)
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        order = rng.permutation(fit_i)
        for i in range(0, len(order), BATCH):
            b = order[i:i + BATCH]
            loss = loss_fn(model(*encode([texts[j] for j in b])), torch.tensor(Y[b]).to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        P = predict(val_texts)
        thr = tune_thresholds(P, Yval)
        f1 = np.mean([2 * ((P[:, j] >= thr[j]) & (Yval[:, j] == 1)).sum() / max(1, (P[:, j] >= thr[j]).sum() + Yval[:, j].sum()) for j in range(len(SIGNALS))])
        print(f"epoch {ep + 1}/{EPOCHS} ({time.time() - t0:.0f}s): validation macro-F1 {f1:.3f}", flush=True)
        if f1 > best[0]:
            best = (f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, thr)
    model.load_state_dict(best[1])

    # Export: fp32 ONNX → int8 dynamic quantization, plus tokenizer and config with thresholds.
    from onnxruntime.quantization import QuantType, quantize_dynamic

    staging = Path(tempfile.mkdtemp(prefix="emotion-"))
    model.to("cpu").eval()
    dummy = tok([PREFIX + "hello"], return_tensors="pt")
    torch.onnx.export(model, (dummy["input_ids"], dummy["attention_mask"]), staging / "model_fp32.onnx",
                      input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"}}, opset_version=17, dynamo=False)
    tok.save_pretrained(staging)
    cfg = {"base_model": BASE_MODEL, "prefix": PREFIX, "max_length": MAX_LEN, "labels": SIGNALS,
           "thresholds": {s: round(float(t), 3) for s, t in zip(SIGNALS, best[2])}}
    (staging / "config.json").write_text(json.dumps(cfg, indent=2))

    # Two int8 variants, both ~120 MB. Dynamic quantization also quantizes activations per call, which
    # shifts scores slightly; weight-only (MatMulNBits/GatherBlockQuantized) keeps activations float.
    # Keep whichever scores better on the held-out set, one message at a time (as the app runs it).
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    candidates = {}
    quantize_dynamic(staging / "model_fp32.onnx", staging / "dynamic.onnx", weight_type=QuantType.QInt8)
    candidates["dynamic int8"] = staging / "dynamic.onnx"
    try:
        q = MatMulNBitsQuantizer(onnx.load(staging / "model_fp32.onnx"), bits=8, block_size=32, is_symmetric=True,
                                 op_types_to_quantize=("MatMul", "Gather"), quant_axes=(("MatMul", 0), ("Gather", 1)))
        q.process()
        q.model.save_model_to_file(str(staging / "weight_only.onnx"), False)  # weights inside the file, not a side file
        candidates["weight-only int8"] = staging / "weight_only.onnx"
    except Exception as err:
        print(f"weight-only quantization unavailable: {err}")
    (staging / "model_fp32.onnx").unlink()
    scored = {}
    for name, path in candidates.items():
        shutil.copy2(path, staging / "model_int8.onnx")
        scored[name] = asyncio.run(evaluate(staging))
        print(f"  {name}: {path.stat().st_size / 1e6:.0f} MB, macro-F1 {scored[name]['macro_f1']:.3f}, "
              f"human R {scored[name]['human_recall']:.0%}, {scored[name]['latency_ms_p50']:.1f} ms", flush=True)
    # Speed and precision matter as much as F1: drop anything slower than 10 ms/message, prefer the fast
    # dynamic model unless weight-only is clearly better (+0.02 macro-F1) without losing human-request precision.
    fast = {n: m for n, m in scored.items() if m["latency_ms_p50"] <= 10} or scored
    chosen = "dynamic int8" if "dynamic int8" in fast else next(iter(fast))
    alt = fast.get("weight-only int8")
    if alt and chosen == "dynamic int8" and alt["macro_f1"] >= fast[chosen]["macro_f1"] + 0.02 and alt["human_precision"] >= fast[chosen]["human_precision"]:
        chosen = "weight-only int8"
    print(f"  chosen: {chosen}", flush=True)
    shutil.copy2(candidates[chosen], staging / "model_int8.onnx")
    for path in candidates.values():
        path.unlink()
    for extra in staging.glob("*.onnx.data"):
        extra.unlink()
    cfg["quantization"] = chosen
    (staging / "config.json").write_text(json.dumps(cfg, indent=2))

    new = scored[chosen]
    print(f"held-out: exact {new['exact_match']:.0%} | macro-F1 {new['macro_f1']:.2f} | human P {new['human_precision']:.0%} "
          f"R {new['human_recall']:.0%} | ordinary {new['ordinary_left_alone']:.0%} | {new['latency_ms_p50']:.1f} ms", flush=True)

    new_real = asyncio.run(evaluate(staging, real_test)) if real_test else None
    if new_real:
        print(f"real:      exact {new_real['exact_match']:.0%} | macro-F1 {new_real['macro_f1']:.2f} | human P {new_real['human_precision']:.0%} "
              f"R {new_real['human_recall']:.0%} | ordinary {new_real['ordinary_left_alone']:.0%}", flush=True)
    hindi = asyncio.run(hindi_anger_check(staging))
    if hindi:
        print(f"hindi anger (BRIGHTER, informational): precision {hindi['precision']:.0%}, recall {hindi['recall']:.0%}", flush=True)

    # Install only if better on average over both test sets, and still above the regression test's floor.
    out = Path(args.out)
    if (out / "config.json").exists() and not args.force:
        current = asyncio.run(evaluate(out))
        current_real = asyncio.run(evaluate(out, real_test)) if real_test else None
        def overall(m, mr):
            return (m["macro_f1"] + mr["macro_f1"]) / 2 if mr else m["macro_f1"]
        why = None
        if overall(new, new_real) < overall(current, current_real):
            why = f"current model scores higher (macro-F1 {overall(current, current_real):.3f} vs {overall(new, new_real):.3f})"
        elif new["macro_f1"] < 0.75 or new["human_recall"] < 0.85:
            why = "below the regression floor on the hand-written set (macro-F1 0.75, human recall 85%)"
        if why:
            print(f"NOT installed: {why}. Use --force to install anyway. New model left in {staging}")
            return
    cfg["held_out_metrics"] = {"test_messages": len(TEST), "exact_match": round(new["exact_match"], 3), "macro_f1": round(new["macro_f1"], 3),
                               "human_precision": round(new["human_precision"], 3), "human_recall": round(new["human_recall"], 3),
                               "ordinary_left_alone": round(new["ordinary_left_alone"], 3), "latency_ms": round(new["latency_ms_p50"], 1)}
    if new_real:
        cfg["real_test_metrics"] = {"test_messages": len(real_test), "exact_match": round(new_real["exact_match"], 3),
                                    "macro_f1": round(new_real["macro_f1"], 3), "human_precision": round(new_real["human_precision"], 3),
                                    "human_recall": round(new_real["human_recall"], 3), "ordinary_left_alone": round(new_real["ordinary_left_alone"], 3)}
    cfg["trained"] = f"{time.strftime('%Y-%m-%d')}, {len(texts)} examples, {EPOCHS} epochs, vocabulary frozen, int8"
    (staging / "config.json").write_text(json.dumps(cfg, indent=2))
    out.mkdir(parents=True, exist_ok=True)
    for name in ("model_int8.onnx", "tokenizer.json", "config.json"):
        shutil.copy2(staging / name, out / name)
    print(f"installed into {out}")


if __name__ == "__main__":
    main()
