<div align="center">

# priyu-ai

### The AI agent that can tell when you're losing your patience.

It researches the web, does jobs on real websites,<br/>
and changes how it talks the moment you get frustrated, in English, Hindi or Hinglish.

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-3776AB?logo=python&logoColor=white)](backend/)
[![Next.js](https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs&logoColor=white)](frontend/)
[![Gemini](https://img.shields.io/badge/LLM-Gemini-4285F4?logo=googlegemini&logoColor=white)](https://ai.google.dev)
[![Emotion model on Hugging Face](https://img.shields.io/badge/🤗%20model-priyu--emotion--e5--small-FFD21E)](https://huggingface.co/sahil281203/priyu-emotion-e5-small)

<a href="#quick-start"><b>Quick start</b></a> ·
<a href="#examples">Examples</a> ·
<a href="#how-it-works">How it works</a> ·
<a href="#the-emotion-model">Emotion model</a> ·
<a href="#the-developer-panel">Developer panel</a>

<br/>

![A Hinglish complaint detected as 99% frustration: the mode moves to Concerned and the agent changes its approach](docs/screenshot.png)

<sub><i>"yaar ye bahut generic hai… last time bhi same bola tha": 99% frustration, mode → Concerned, and the agent drops the tourist list and tries something different.</i></sub>

</div>

---

## Why

Most chatbots answer your fifth angry message exactly like your first: same cheerful tone, same follow-up question, same wall of text. People don't work like that, so this agent doesn't either.

```
 🟢 normal ──30──▶ 🟡 concerned ──50──▶ 🟠 frustrated ──70──▶ 🔴 angry ──90──▶ 🧑 human takeover
  friendly,          acknowledges it,     short, focused,       calm, solves it,    hands over to a
  may ask            changes approach     no more questions     offers a human      person, with a summary
```

- **Small local models, not keyword lists.** Two ONNX models score every message on your own machine in about 10 ms.
- **Steady, not jumpy.** The score rises fast and falls slowly, so one calm "ok" doesn't reset it.
- **Safe.** It never buys, books, pays or deletes anything without asking you first.

---

## What it does

| | |
|---|---|
| 🔎 **Researches** | Searches and reads the live web with [Firecrawl](https://www.firecrawl.dev), and cites its sources. |
| 🌐 **Acts on websites** | Gemini turns your request into a step-by-step plan, then OpenAI's computer-use agent (CUA) on [Hyperbrowser](https://hyperbrowser.ai) carries it out on real sites. If it needs a detail you didn't give, it pauses, asks you, and carries on in the same browser. You can watch it live. |
| 💬 **Reads the room** | Two small local models score every message for sentiment and 8 signals: frustration, anger, urgency, escalation, confusion, sarcasm, satisfaction and requests for a human. They take about 10 ms, with no API calls and no keyword lists. |
| 🎚️ **Adapts** | A frustration score moves the agent through 5 behaviour modes, from *normal* to *human takeover*, each changing its tone, length and next step. |
| 🛡️ **Asks before risky actions** | Buying, booking, paying, signing up, deleting or entering credentials always waits for your approval. |
| 🧠 **Remembers** | Keeps facts you've given ("I fly from Mumbai") and never asks for them again. |
| 📊 **Shows its work** | A developer panel shows the live emotional state, mode changes, every tool call, the browser's steps, tokens and cost. |

## Examples

### 1. A job on real websites

> **You:** find the cheapest morning flight delhi to goa next friday, 2 people, under 6k each

**What happens:**
1. **Gemini plans the job.** It turns your words into a brief for the browser agent:
   ```
   GOAL: Find the cheapest morning one-way flight from Delhi to Goa for 2 people on Friday 11 December 2026, under 6000 INR each.
   START AT: https://www.google.com/travel/flights
   STEPS:
   1. Type 'Delhi' as departure and 'Goa' as arrival.
   2. Select Friday, 11 December 2026.  3. Set 2 adults.  4. One-way.
   5. Filter morning departures.  6. Sort by price.
   RULES: under 6000 INR per person · never invent data · do NOT book or pay
   RETURN: airline, departure time, price per person
   ```
2. **OpenAI CUA runs it on Hyperbrowser.** Each step appears in the Timeline with a live-view link, so you can watch the browser.
3. **The agent checks the result**, then replies with a short table of options and links.

If you then say "book the first one", it stops and asks for approval in the chat. It never pays on its own.

**It asks when something's missing, then carries on.** The browser agent can't guess your dates, so it pauses, asks, and picks up in the same browser once you answer:

<p align="center">
  <img src="docs/browser-task.png" width="760" alt="The browser agent opens Zostel Delhi, asks for check-in and check-out dates, then returns every room type with its nightly price" />
</p>

<p align="center"><sub><i>Asked for the dates after 20 s. After "24th dec to 29th" it continued on the same page and came back with every room and its nightly price in 92 s.</i></sub></p>

### 2. Research with sources

> **You:** what's IndiGo's cabin baggage limit?

The agent can use `map_site` to find IndiGo's baggage pages, scrapes the right one, and answers with a link to the source. That's faster and cheaper than opening a browser.

### 3. Adapting to frustration

A typical run:


| Message | Detected | Mode | How the agent replies |
|---|---|---|---|
| "Find me cheap flights from Delhi to Goa" | nothing | 🟢 normal | friendly, may ask a question |
| "these are not cheap, try again" | frustration | 🟡 concerned | acknowledges it, tries a different approach |
| "I ALREADY SAID CHEAP!! why is this so hard" | frustration, shouting | 🟠 frustrated | short and focused, no questions |
| "ekdum bekaar, kuch kaam ka nahi" | anger | 🔴 angry | a few calm sentences that solve the problem, offers a human |
| "mujhe kisi insaan se baat karni hai" | human request | 🧑 human takeover | hands the conversation to a person, with a summary |

It calms down slowly: one "ok thanks" lowers the score, but the mode steps down one level at a time.

### 4. It doesn't over-react

| Message | Detected |
|---|---|
| "what's the refund policy for flights?" | nothing: a neutral question about refunds |
| "my manager asked me to book this" | nothing: not a request for a human |
| "I'm human too, you know" | asks once whether you want a person; the chat stays open |
| "wah, kya kamaal ka jawab hai, ekdum galat" | sarcasm |

## How it works

```mermaid
flowchart LR
    U([Your message]) --> S[Sentiment + emotion models<br/>local ONNX, ~10 ms]
    S --> F[Frustration score<br/>0–100, smoothed]
    F --> B[Behaviour controller<br/>5 modes]
    B --> G[Gemini<br/>+ mode policy, facts, history]
    G -->|question| R[Firecrawl<br/>search · scrape · map]
    G -->|job on a website| P[Gemini planner<br/>writes the brief]
    P --> H[Hyperbrowser<br/>browser agent]
    G -->|wants a person| T[Human takeover]
    R --> G
    H --> G
    G --> A([Reply, streamed])
```

**One message, step by step** (`backend/app/agent/runtime.py`):
1. **Saved first.** Your message is stored before anything else, so retries are safe.
2. **Feelings.** The sentiment model and the emotion model run in parallel on your machine.
3. **Frustration score.** It combines the emotions, CAPS and "!!!", repeated requests, failed tools and unresolved issues. It rises fast and falls slowly.
4. **Behaviour mode.** normal → concerned (30) → frustrated (50) → angry (70) → human takeover (90, only from angry).
5. **Gemini replies**, following the mode's policy and using the tools. The reply streams to the chat.
6. **Memory.** A cheap model saves new facts and summarises older messages.

## The emotion model

The model that reads emotions is our own: [**sahil281203/priyu-emotion-e5-small**](https://huggingface.co/sahil281203/priyu-emotion-e5-small). It's a fine-tuned [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small), quantized to int8: 118 MB and about 2 ms per message on a laptop CPU.

**Trained on:** 16.5k real customer-support messages, 5.8k [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) comments and 3.7k synthetic examples, in English, Hindi and Hinglish.

| On 500 real support messages it never saw | v1 (synthetic data only) | **v3 (current)** |
|---|---|---|
| Messages with every label right | 57% | **95%** |
| Requests for a human caught | 25% | **100%** |
| Ordinary messages left alone | 59% | **97%** |

Before any model, keyword lists caught only 37% of requests for a human on our hand-written test set.

`npm run setup` downloads it automatically. The [model card](https://huggingface.co/sahil281203/priyu-emotion-e5-small) covers the training data, per-signal accuracy, known mistakes and how to retrain.

## Quick start

Requirements: **Python 3.11+**, **Node 20+**, and a free **[Gemini API key](https://aistudio.google.com/apikey)**.

```bash
git clone https://github.com/sahil28123/priyu-ai && cd priyu-ai
npm run setup          # installs everything and downloads both local models (~400 MB)
cp .env.example .env   # then paste your GEMINI_API_KEY into .env
npm run dev            # backend on :4000, frontend on :3000
```

Open **http://localhost:3000** and start chatting. It runs **without a database** by default (`STORAGE=memory`), so nothing is saved when you restart.

### Optional extras

| Want | Add to `.env` |
|---|---|
| Web research | `FIRECRAWL_API_KEY` from [firecrawl.dev](https://www.firecrawl.dev) |
| Jobs on websites | `HYPERBROWSER_API_KEY` from [hyperbrowser.ai](https://hyperbrowser.ai). Set `HYPERBROWSER_SOLVE_CAPTCHAS=true` only on a paid plan. |
| Saved history | Create a [Supabase](https://supabase.com) project, run `supabase/migrations/*.sql` in its SQL Editor, then set `STORAGE=supabase`, `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` |

Restart `npm run dev` after editing `.env`.

### Try these first

- `koi insaan hai kya wahan` in the dashboard's **Lab** tab: shows what the emotion model detects, without calling Gemini.
- `what's the latest iPhone price in India? give sources`: research.
- `find 3 hotels in Goa under ₹4000 a night for 20–22 Dec, with ratings and links`: a browser job (open the **Timeline** tab to watch).
- Three or four annoyed messages in a row: watch the mode change in **Overview**.

## The developer panel

| Tab | Shows |
|---|---|
| **Overview** | frustration and urgency, detected emotions, the frustration trend with mode thresholds, the current policy, the last Gemini call (tokens, cost, latency) |
| **Timeline** | every step of every turn: analysis, mode changes, tool calls, browser steps, memory updates |
| **Tools** | each tool call with its input, output, duration and status |
| **Lab** | test any sentence through both models, or replay a conversation, without Gemini |
| **Settings** | Gemini models, thinking level, mode thresholds, tool toggles, prices |

## Project layout

```
backend/                  Python · FastAPI · the agent
  app/agent/runtime.py    the turn pipeline: start reading here
  app/sentiment/          sentiment + emotion models, frustration score
  app/behaviour/          the 5 modes and what each one tells Gemini
  app/tools/              Firecrawl, Hyperbrowser, the Gemini task planner
  app/llm/gemini.py       streaming, retries, model fallback
  training/               emotion model: data, training, evaluation
  tests/                  pytest
frontend/                 Next.js · the chat + developer panel
supabase/migrations/      database schema
```

**[CLAUDE.md](CLAUDE.md)** has the file-by-file map, a "where do I change X" table, and a log of every design decision and why it was made.

## Scripts

| Command | |
|---|---|
| `npm run dev` | backend (auto-reload) + frontend |
| `npm test` | backend tests |
| `npm run typecheck` | frontend TypeScript |
| `npm run model:download` | download both local models again |
| `npm run emotion:eval` | emotion model accuracy on the held-out test sets |
| `npm run sentiment:bench` | sentiment model on English, Hindi and Hinglish samples, with latency |
| `npm run setup:train` → `npm run emotion:public` → `npm run emotion:train` | retrain the emotion model (about 3–20 min on a Mac) |

## Configuration

Most settings can be changed in the dashboard's **Settings** tab, and are stored in the database when Supabase is on:
- **Gemini:** main model (default `gemini-3.5-flash-lite`), memory model and thinking level. If a model is overloaded, the agent falls back to the next one in `LLM_FALLBACK_MODELS` and skips the failing model for 2 minutes.
- **Behaviour:** mode thresholds and hysteresis.
- **Tools:** toggles and the maximum number of tool rounds per reply.
- **Browser agent:** Hyperbrowser's OpenAI CUA. Pick its model with `HYPERBROWSER_AGENT_LLM` in `.env` (e.g. `computer-use-preview`); leave it empty for Hyperbrowser's default.

## Built with

[Gemini](https://ai.google.dev) · [Firecrawl](https://www.firecrawl.dev) · [Hyperbrowser](https://hyperbrowser.ai) · [FastAPI](https://fastapi.tiangolo.com) · [Next.js](https://nextjs.org) · [ONNX Runtime](https://onnxruntime.ai) · [Supabase](https://supabase.com) · [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) · [Horizon-Labs sentiment](https://huggingface.co/Horizon-Labs/multilingual-sentiment-small) · [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) · [BRIGHTER](https://huggingface.co/datasets/brighter-dataset/BRIGHTER-emotion-categories)

## License

[MIT](LICENSE), and the emotion model on Hugging Face is MIT too.
