"""Label real customer messages with Gemini, for training and a real test set (offline; not used at runtime).

    npm run emotion:label            # labels every data/private/<export>/{train,test}_to_label.jsonl

Writes <name>_labeled.jsonl next to each input: {id, text, labels, uncertain, note, model}. Resumable: ids already
labelled are skipped, so re-run after an interruption. data/private/ is git-ignored: real messages never get committed.
Use a paid-tier GEMINI_API_KEY: on the free tier Google may use prompts to improve its products.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import SIGNALS  # noqa: E402

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)))
MODELS = ["gemini-3.5-flash", "gemini-3.5-flash-lite"]
PRIVATE = Path(__file__).resolve().parent / "data" / "private"
BATCH = 50
SEM = asyncio.Semaphore(8)

PROMPT = """You are labelling customer messages to train an emotion classifier for a travel-booking support chatbot
(flights, trains, refunds, check-in) used in India. Messages are English, Hinglish, Hindi, sometimes Bengali.
For each message choose zero or more labels. Label only what the CUSTOMER's message itself expresses; "context" is
the agent's previous message and only helps you understand it.

- human_request: asks to talk to a real person, agent, customer care, executive, manager, or asks for a call/callback
  from staff. NOT: mentioning their own manager, asking if they offer agent bookings, or "send me in text".
- anger: hostile, insulting or contemptuous toward the assistant, company or service. NOT: calm complaints.
- frustration: things keep failing, are delayed or slow, or they've had to repeat themselves ("still", "again",
  "baar baar", "it's been 7 days", "how many times").
- urgency: real time pressure or needs it now ("flight in 2 hours", "jaldi", "asap", "urgent"). NOT: just giving a
  travel date, even a near one, or asking for a flight.
- escalation: demands a refund or cancellation, or threatens a complaint, review, chargeback, consumer forum or legal
  action. NOT: neutral questions about refund status or policy ("what's my refund status"), giving booking details.
- confusion: doesn't understand the answer, a term or the steps ("samajh nahi aaya", "what does this mean", "which
  one should I click"). NOT: ordinary questions (prices, seat number, status, timings).
- sarcasm: positive words meaning the opposite ("wah great service, 3rd day waiting").
- satisfaction: thanks, it worked, happy with the result, problem solved. NOT: sarcastic thanks, plain "ok".

Rules:
- Most messages have NO label: routes and dates ("Bangalore to indore 26 dec"), flight searches, passenger details,
  yes/no/ok, prices, greetings, booking info, forwarded ads or spam. Use [] for these.
- Use several labels only when each is clearly present. If a label is borderline, leave it out, set
  "uncertain": true and say why in a few words in "note".
- Ignore text in square brackets: it is not a signal.

Return one object per message, same ids, same order."""

SCHEMA = {"type": "array", "items": {"type": "object", "properties": {
    "id": {"type": "string"},
    "labels": {"type": "array", "items": {"type": "string", "enum": SIGNALS}},
    "uncertain": {"type": "boolean"},
    "note": {"type": "string"},
}, "required": ["id", "labels", "uncertain", "note"]}}


async def label(batch: list[dict]) -> tuple[list[dict], str] | None:
    items = [{"id": r["id"], "context": (r.get("context") or "")[:400], "text": r["text"][:1500]} for r in batch]
    contents = PROMPT + "\n\nMessages:\n" + json.dumps(items, ensure_ascii=False)
    async with SEM:
        for model in MODELS:
            for attempt in range(2):
                try:
                    res = await asyncio.wait_for(client.aio.models.generate_content(model=model, contents=contents, config=types.GenerateContentConfig(
                        response_mime_type="application/json", response_json_schema=SCHEMA, temperature=0)), 120)
                    out = json.loads(res.text)
                    if {o["id"] for o in out} >= {r["id"] for r in batch}:
                        return out, model
                    raise ValueError("missing ids in the answer")
                except Exception as err:
                    print(f"  {model} failed ({str(err)[:70]})", flush=True)
                    await asyncio.sleep(2 * (attempt + 1))
    return None


async def label_file(src: Path) -> None:
    dst = src.with_name(src.name.replace("_to_label", "_labeled"))
    rows = [json.loads(line) for line in src.open()]
    done = {json.loads(line)["id"] for line in dst.open()} if dst.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    print(f"{src.parent.name}/{src.name}: {len(rows)} messages, {len(done)} already labelled, {len(todo)} to go", flush=True)
    by_id = {r["id"]: r for r in todo}
    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    finished = failed = 0
    with dst.open("a") as f:
        for coro in asyncio.as_completed([label(b) for b in batches]):
            result = await coro
            if result is None:
                failed += 1
                continue
            out, model = result
            for o in out:
                if o["id"] in by_id:
                    f.write(json.dumps({"id": o["id"], "text": by_id[o["id"]]["text"], "labels": sorted(set(o["labels"])),
                                        "uncertain": o["uncertain"], "note": o["note"], "model": model}, ensure_ascii=False) + "\n")
            f.flush()
            finished += 1
            if finished % 20 == 0:
                print(f"  {finished}/{len(batches)} batches", flush=True)
    print(f"  done: {finished} batches labelled, {failed} failed (re-run to retry)", flush=True)


async def main() -> None:
    files = sorted(PRIVATE.glob("*/test_to_label.jsonl")) + sorted(PRIVATE.glob("*/train_to_label.jsonl"))
    if not files:
        sys.exit(f"No *_to_label.jsonl files under {PRIVATE}")
    for src in files:
        await label_file(src)


if __name__ == "__main__":
    asyncio.run(main())
