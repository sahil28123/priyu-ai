"""Run the local model over multilingual samples and report labels, frustration and latency."""

import asyncio
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import config  # noqa: E402
from app.sentiment.classifier import SentimentClassifier  # noqa: E402
from app.sentiment.frustration import analyze_frustration  # noqa: E402

SAMPLES = [
    ("en positive", "Thanks a lot, that worked perfectly!"),
    ("en neutral", "Find me three hotels in Bali under 5000 rupees per night."),
    ("en negative", "This is still not working and I am getting really annoyed."),
    ("en anger", "This is USELESS!!! How many times do I have to tell you?"),
    ("en sarcasm", "Oh great, just great. Another wrong answer. Thanks for nothing."),
    ("en confusion", "I don't understand what you mean by that."),
    ("en human", "I want to talk to a human."),
    ("hi negative", "यह बिल्कुल बेकार है, कितनी बार बताना पड़ेगा?"),
    ("hi positive", "बहुत बहुत धन्यवाद, काम हो गया!"),
    ("hinglish negative", "yaar kitni baar bolu, abhi tak nahi chal raha"),
    ("hinglish anger", "kya bakwas hai ye, bilkul bekar service"),
    ("hinglish positive", "mast, ho gaya. shukriya bhai"),
    ("hinglish neutral", "mujhe kal Delhi se Mumbai ki flight dekhni hai"),
    ("hinglish human", "kisi insaan se baat karao please"),
]


async def main() -> None:
    clf = SentimentClassifier(config.sentiment_model, config.sentiment_model_dir, timeout_s=30)
    t0 = time.perf_counter()
    clf.warmup()
    print(f"model load + warmup: {(time.perf_counter() - t0) * 1000:.0f} ms ({clf.status})\n")
    latencies = []
    for name, text in SAMPLES:
        s = await clf.classify(text)
        latencies.append(s["latencyMs"])
        a = analyze_frustration(text, s, 0, 0, [])
        print(f"{name:18} {s['source']} {s['label']:8} conf={s['confidence']:.2f} {s['latencyMs']:6.1f}ms | "
              f"msg_frustration={a['message_frustration']:3} human={a['human_requested']} | {text}")
    print(f"\np50={statistics.median(latencies):.1f}ms  max={max(latencies):.1f}ms")


asyncio.run(main())
