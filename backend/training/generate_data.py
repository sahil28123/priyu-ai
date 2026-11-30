"""Generate labelled EN/Hindi/Hinglish training messages with Gemini (one-off, offline; not used at runtime).

    backend/.venv/bin/python backend/training/generate_data.py

Adds new examples to data/train.json (deduplicated). Gemini only writes training examples here; the
running app never calls Gemini for emotion detection. Real, corrected user messages are even better.
"""

import asyncio
import json
import os
import random
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)))
MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-flash-lite-latest"]
SEM = asyncio.Semaphore(6)

DEF = {
    "human_request": "explicitly asks to talk to / be transferred to a human, real person, staff, customer care, support team, manager, supervisor or live agent instead of the AI",
    "anger": "is openly angry, insulting or contemptuous toward the assistant or the service",
    "frustration": "is frustrated that something still doesn't work, keeps failing, is slow, or that they had to repeat themselves or correct the assistant",
    "urgency": "needs something immediately or is under real time pressure",
    "escalation": "demands a refund or cancellation, or threatens a complaint, chargeback, bad review, social-media post, legal or consumer-forum action",
    "confusion": "does not understand the assistant's answer, a term, or the steps, and asks for clarification",
    "sarcasm": "is sarcastic: says something positive-sounding but clearly means the opposite, mocking the assistant",
    "satisfaction": "is happy, thankful, or says it worked / problem solved / great result",
}
DOMAINS = ["travel and hotels", "online shopping and deliveries", "phones, laptops and apps", "food and restaurants", "banking and payments",
           "studies and homework", "jobs and resumes", "flights and trains", "health appointments", "movies, music and events"]
STYLES = ["very short (1-6 words), casual texting", "medium length (7-15 words)", "longer (15-30 words) with context about what happened",
          "messy WhatsApp style with typos, no punctuation, lowercase", "polite and formal", "mixed, a bit of everything"]
LANG = "Language mix: about one third English, one third Hinglish (Hindi in Latin script mixed with English, as Indians text), one third Hindi in Devanagari."
SHORT = ("very short chat messages (1 to 5 words) as Indians actually text: mostly Hinglish in Latin script and Hindi in Devanagari, some English; "
         "casual, lowercase, typos, no punctuation, slang like yaar, bhai, abe, arre")


def jobs() -> list[tuple[list[str], str]]:
    out: list[tuple[list[str], str]] = []
    # 1. Each signal across domains and styles, plus very short texting.
    for label, d in DEF.items():
        for style in STYLES:
            out.append(([label], f"Generate 40 different messages a user sends to an AI assistant, about {', '.join(random.sample(DOMAINS, 3))}, "
                                 f"where the user {d}. Style: {style}. {LANG} Each message must clearly show this. No numbering, no duplicates."))
        out.append(([label], f"Generate 60 {SHORT}, where the user {d}. Each must clearly show this. No numbering, no duplicates."))
    # 2. Messages carrying two signals at once.
    combos = [("human_request", "anger"), ("human_request", "frustration"), ("human_request", "urgency"), ("frustration", "urgency"),
              ("escalation", "urgency"), ("anger", "escalation"), ("confusion", "urgency"), ("sarcasm", "frustration"),
              ("escalation", "frustration"), ("anger", "frustration"), ("confusion", "frustration")]
    for a, b in combos:
        out.append(([a, b], f"Generate 30 different messages a user sends to an AI assistant where the user BOTH {DEF[a]} AND {DEF[b]}. "
                            f"Mixed domains and lengths, including very short texting. {LANG} No numbering, no duplicates."))
    # 3. Ordinary messages and hard negatives (mention trigger topics without the signal).
    for p in [
        "ordinary, neutral requests and questions (search, booking, recommendations, how-to, facts). No emotion at all.",
        f"{SHORT}, that are calm neutral requests or replies with NO emotion and NO hurry (next, ok theek hai, dusra wala, link bhejo, details do, haan, hmm).",
        "calm everyday requests in imperative form that are NOT urgent (tell me the museum timings, send the link again, show more options, book it for Saturday).",
        "calm follow-ups that refer to an earlier option or modify it without annoyance (the first one was fine, give its details; change the date to Friday).",
        "neutral messages that mention human, person, insaan, manager, team, staff, customer care or agent but are NOT asking to talk to one.",
        "neutral questions about refunds, complaints, cancellations, reviews, chargebacks or legal topics that just ask how things work.",
        "neutral messages that mention urgent, emergency, deadline, quick or ASAP as topics, without the user being in a hurry.",
        "neutral messages that mention angry, terrible, worst, confused, stupid or hate as content (reviews, writing tasks), not aimed at the assistant.",
        "friendly small talk and fun requests (jokes, trivia, ideas, poems) without thanking or complaining.",
    ]:
        out.append(([], f"Generate 50 different chat messages a user sends to an AI assistant: {p} {LANG} No numbering, no duplicates."))
    return out


async def run(labels: list[str], prompt: str) -> list[tuple[str, list[str]]]:
    async with SEM:
        for model in MODELS:
            try:
                res = await client.aio.models.generate_content(model=model, contents=prompt, config=types.GenerateContentConfig(
                    response_mime_type="application/json", response_json_schema={"type": "array", "items": {"type": "string"}}, temperature=1.0))
                return [(s.strip(), labels) for s in json.loads(res.text) if isinstance(s, str) and s.strip()]
            except Exception as err:
                print(f"  {model} failed ({str(err)[:60]}), trying next", flush=True)
                await asyncio.sleep(1)
        return []


async def main() -> None:
    js = jobs()
    results = await asyncio.gather(*(run(labels, prompt) for labels, prompt in js))
    path = Path(__file__).resolve().parent / "data" / "train.json"
    data = json.loads(path.read_text())
    seen = {d["text"].strip().lower() for d in data}
    added = 0
    for batch in results:
        for text, labels in batch:
            if text.lower() not in seen:
                seen.add(text.lower())
                data.append({"text": text, "labels": sorted(labels)})
                added += 1
    path.write_text(json.dumps(data, ensure_ascii=False, indent=0))
    print(f"{len(js)} requests -> {added} new examples; {len(data)} total in {path}")


if __name__ == "__main__":
    asyncio.run(main())
