# priyu-ai: project guide

A single-conversation AI agent (WhatsApp-style chat) that researches the web (Firecrawl), operates a real browser (Hyperbrowser), and changes how it talks based on the user's emotional state.

- **Backend:** Python, FastAPI (`backend/`)
- **Frontend:** Next.js + TypeScript (`frontend/`)
- **LLM:** Google Gemini only
- **Storage:** Supabase
- **Sentiment and emotions:** two small local ONNX models; no keyword or word lists anywhere

Original spec: the PRD the project started from, referenced below as "PRD §n".

Read this file first. When you build or change something significant, add a line to the **Decisions log** at the bottom with what and why.

## Run & test

```bash
npm run setup               # once: npm install + Python venv (backend/.venv) + both model downloads
npm run dev                 # backend :4000 (auto-reload) + frontend :3000
npm test                    # pytest: backend/tests
npm run typecheck           # frontend TypeScript
npm run sentiment:bench     # real sentiment model on EN/HI/Hinglish samples, with latency
npm run emotion:eval        # emotion model accuracy on the held-out test sets (hand-written + real, if present) + Hindi check
npm run emotion:public      # download GoEmotions subset (training) + BRIGHTER Hindi (test) into data/public/
```

Retraining the emotion model needs extra packages once:
- `npm run setup:train` installs PyTorch and friends.
- `npm run emotion:train` retrains: about 3 min with synthetic data only, about 18 min with real + GoEmotions data, needing about 2 GB of free RAM.

Models are never committed: `npm run model:download` fetches them, and it's part of `npm run setup`.
- **Sentiment model:** comes from Horizon-Labs on Hugging Face.
- **Emotion model:** comes from **huggingface.co/sahil281203/priyu-emotion-e5-small** (`EMOTION_MODEL_REPO`).
- **After retraining:** to ship a new emotion model, run `backend/.venv/bin/hf auth login` once, then `npm run emotion:publish`. That uploads the model plus `backend/training/MODEL_CARD.md`; update the card's numbers first.

Run only the backend with `cd backend && .venv/bin/python -m app --reload`. Python dependencies are in `backend/requirements.txt`; dev/test extras are in `backend/requirements-dev.txt`.

`.env` (repo root) is read once when the backend starts, so restart after editing it. Set `STORAGE=memory` to run without Supabase (nothing persists).

## Layout: where to change what

```
backend/app/
  main.py               startup: wires storage, sentiment, tools, Gemini, memory, runtime, routes
  __main__.py           `python -m app` → uvicorn on HOST/PORT from .env
  config.py             every env var the backend reads
  defaults.py           default models, fallback chain, Gemini prices, thresholds, cost estimate
  events.py             EventBus: SSE fan-out + persistence of timeline events
  agent/runtime.py      THE TURN PIPELINE (start here): message → sentiment → behaviour → LLM + tools → memory
  agent/lab.py          sentiment lab + conversation replay (no LLM, no writes)
  api/routes.py         HTTP endpoints + SSE stream (the JSON contract with the frontend)
  sentiment/            classifier.py (sentiment ONNX), emotion.py (fine-tuned e5-small, 8 emotion signals), frustration.py (scoring + smoothing)
  behaviour/controller.py  5 modes, hysteresis, and the per-mode policy text the LLM must follow
  context/prompt.py     system prompt + recent-message window (tool rules live in tool_guide())
  memory/memory.py      after-reply fact extraction, rolling summary, handover note
  llm/gemini.py         Gemini streaming, retries, timeouts, model fallback + cooldown
  tools/registry.py     validation, approval gate, retries, timeouts, cache, repeated-failure block
  tools/firecrawl.py    web_search, scrape_url(s), map_site, crawl_site, extract_structured
  tools/hyperbrowser.py browser_open/snapshot/click/type/screenshot/close, browser_task (planned by Gemini, live steps)
  tools/task_brief.py   Gemini turns a request into a precise brief for the browser agent
  storage/              repository.py (interface), supabase_store.py, memory_store.py
backend/tests/          one test file per module + test_runtime.py (scripted fake Gemini)
backend/training/       emotion model: data/train.json, data/test_set.py (held-out, never trained on),
                        generate_data.py (Gemini, offline), label_real.py (labels real messages), prepare_public.py, train_emotion.py, evaluate.py
  data/private/         REAL customer messages (git-ignored, never commit): <export>/{train,test}_to_label.jsonl → *_labeled.jsonl
  data/public/          GoEmotions subset + BRIGHTER Hindi (git-ignored, rebuilt by npm run emotion:public)
backend/scripts/        download_model.py, sentiment_bench.py
models/                 downloaded, git-ignored: sentiment/ and emotion/e5-small-emotion/ (config.json = labels, thresholds, metrics)
frontend/
  lib/types.ts          API types: must match what the backend sends
  lib/useAgent.ts       all UI state: bootstrap snapshot + live SSE events
  components/chat/      chat UI
  components/dashboard/ intelligence panel (Overview, Timeline, Tools, Lab, Settings)
supabase/migrations/    database schema
```

| I want to… | Edit |
|---|---|
| Change how a mode talks | `backend/app/behaviour/controller.py` → `policy_for()` guidance lines |
| Change mode thresholds | dashboard Settings tab (stored in `agent_settings`); defaults in `backend/app/defaults.py` |
| Change when tools get used | `backend/app/context/prompt.py` → `tool_guide()` |
| Change how browser jobs are planned | `backend/app/tools/task_brief.py` → `SYSTEM` (what the brief contains) and `BASE_RULES` (rules every browser job follows) |
| Change the browser agent's model | `HYPERBROWSER_AGENT_LLM` in `.env` (an OpenAI CUA model Hyperbrowser supports, e.g. `computer-use-preview`; empty = Hyperbrowser's default) |
| Train on new real customer messages | put `{id, context, text}` rows in `backend/training/data/private/<export>/train_to_label.jsonl` (+ `test_to_label.jsonl`, split by conversation), `npm run emotion:label`, then `npm run emotion:train` |
| Detect something the model misses (e.g. a Hinglish phrasing) | add labelled examples to `backend/training/data/train.json` (or `npm run emotion:data`), then `npm run emotion:train`. Never add word lists |
| Add a new emotion signal | add it to `SIGNALS` in `training/evaluate.py`, add examples and test cases, retrain, then give it a weight in `frustration.py → EMOTION_WEIGHTS` |
| Tune how fast frustration rises/falls | `backend/app/sentiment/frustration.py` → `SMOOTHING` |
| Add a tool | a pydantic params model + `async def execute(params, ctx)` wrapped in `AgentTool` (see `tools/firecrawl.py`), registered in `main.py`; set `approval_reason` if it can buy/book/delete |
| Change models / fallback order | dashboard Settings (main + memory model); `LLM_FALLBACK_MODELS` in `.env` |
| Show something new in the dashboard | emit an event in `agent/runtime.py` (`self.bus.emit`), add the field to `frontend/lib/types.ts`, handle it in `frontend/lib/useAgent.ts` |
| Change the database | add a new file in `supabase/migrations/` (never edit an applied one), update `storage/supabase_store.py` + `memory_store.py` |

## How one message flows (`backend/app/agent/runtime.py`)

1. **Saved first**: the user message is stored immediately; `client_message_id` makes retries idempotent.
2. **Sentiment + emotions**: two local models run in parallel (≈10 ms).
   - Sentiment says negative, neutral or positive.
   - The emotion model scores human_request, anger, frustration, urgency, escalation, confusion, sarcasm and satisfaction.
3. **Frustration score** (0–100): sentiment + detected emotions + style (caps, "!!!") + repeats + failed tools + unresolved issues, smoothed. It rises fast and falls slowly, so one calm message never resets it.
4. **Behaviour mode**: normal → concerned (30) → frustrated (50) → angry (70) → human takeover (90, only from angry). Escalation is immediate; stepping down is one level at a time with hysteresis.
   - A *possible* human request only adds policy guidance: Gemini calls the `handover_to_human` tool if the request is clear, or asks once if not.
   - The emotion model alone never locks the chat.
5. **Prompt**: policy for the mode + known facts ("never ask again") + current task + failed actions + summary + last 16 messages.
6. **Gemini + tools loop**: the reply streams to the UI over SSE and is saved every ~1.2 s.
7. **Memory**: a cheap model extracts facts/task/issues and folds old messages into the summary.

Turns run one at a time (an `asyncio.Lock`), so state never interleaves. Every dashboard number comes from runtime events; the UI computes nothing itself.

## Rules that matter

- **API contract**: the JSON field names the backend sends are mirrored in `frontend/lib/types.ts`. Change both together. Errors are returned as `{"error": "..."}`.
- **Approvals**: anything that buys, books, pays, signs up, deletes or enters credentials must go through the approval gate (`approval_reason` + `ApprovalRequiredError`). Never bypass it.
- **Human takeover is deterministic code** (`_start_requested_handover` / `_handle_takeover` in `runtime.py`). It's triggered by the `handover_to_human` tool, or by frustration ≥ 90 from Angry. The emotion model only suggests.
- **No word lists for emotions.** Detection improves through training data and retraining.
  - `npm test` includes a regression test that fails if the installed model drops below macro-F1 0.75 or human recall 0.85 on the hand-written held-out set.
  - `train_emotion.py` refuses to install a model that scores worse than the current one.
- **Settings precedence**: values in the `agent_settings` table win over `.env`. `.env` only seeds the row on first boot. To change the model: dashboard Settings, or SQL `update agent_settings set llm_model = '…';` and restart.
- **Secrets** stay in the backend (`.env`). The browser never talks to Supabase. Logs carry labels, not message bodies.
- **Gemini only**: don't add other LLM SDKs unless asked.

## Gotchas

- The Gemini SDK retries internally with long backoff, which looks like a hang; we set `HttpRetryOptions(attempts=1)` and do our own retries and fallback in `llm/gemini.py`.
- **Score the emotion model one message at a time**, as the app does. Dynamic int8 quantization scales activations per call, so batched scoring gives slightly different, optimistic numbers. `evaluate.py` already does this.
- **Training on an 8 GB Mac:** PyTorch needs about 2 GB of free RAM. If the job sits at 0% CPU in state "U", it's starved for memory; close apps and rerun. A bigger model (e5-base) didn't fit and was dropped.
- **Hyperbrowser free plan: 1 open session at a time.** A browser left open blocks the next job (429 "Maximum number of active sessions"), so `browser_task` closes its browser as soon as a job ends, unless it's paused waiting for the user.
- **Hyperbrowser free plan rejects `solve_captchas`** (402 Payment Required), so it's off unless `HYPERBROWSER_SOLVE_CAPTCHAS=true`.
- Gemini's JSON-schema support is safest without `$ref`: build schemas with `llm/schema.py → json_schema()`, which inlines them.
- Postgres `numeric` columns come back from PostgREST as strings: `storage/supabase_store.py` converts the score columns to floats.
- The project path contains a space: in the frontend use `fileURLToPath`, never `new URL(...).pathname`.
- `element.scrollIntoView()` returns a Promise in current Chrome: don't return it from a React `useEffect`.
- `frontend/AGENTS.md` is generated by Next.js 16 and warns that its APIs differ from older versions; check `frontend/node_modules/next/dist/docs/` before using unfamiliar Next APIs.

## Decisions log

Newest last. One line per decision: **what**, and **why**.

- 2026-12-01: **Agent runtime independent of the UI** (PRD §2 goal 8). Everything reaches the UI as events over SSE, so a WhatsApp/Telegram adapter could replace the web app.
- 2026-12-01: **Gemini, not Anthropic/OpenAI** (user's choice).
- 2026-12-01: **Local ONNX sentiment** with Horizon Labs multilingual-sentiment-small, quantized (PRD §8: local, <100 ms). Measured ~10 ms. A lexicon fallback keeps the app working if the model is missing.
- 2026-12-01: **Frustration engine separate from sentiment** (PRD §8.3): a negative message isn't anger. Smoothed scoring so modes don't flip per message (PRD §9.3).
- 2026-12-01: **Score-driven takeover only from Angry**; explicit human request always wins (PRD §9.2). Avoids a single furious message jumping straight to a human. Takeover is sticky until an operator resumes.
- 2026-12-01: **Approval gate for purchases/bookings/deletions/credentials** (PRD §7 safety). Checks both the label the model passes and the real element text.
- 2026-12-01: **Identical tool call blocked after 2 failures** (PRD: don't repeat failed actions).
- 2026-12-01: **`agent_events` table** (not in the PRD) so the timeline survives restarts.
- 2026-12-01: **Model fallback chain + 2-minute cooldown**: Gemini Flash models returned 503 "high demand" and the SDK's silent retries looked like hangs. Main model `gemini-3.5-flash-lite` (fastest and reliable); fallbacks from `LLM_FALLBACK_MODELS`; overloaded models are skipped for 2 min.
- 2026-12-01: **Half-streamed replies marked "interrupted" on restart**, so no message spins forever.
- 2026-12-01: **No re-search after a vague complaint**: Gemini re-ran web_search after "this isn't what I wanted", then asked a question anyway (wasted ~3 s + a Firecrawl call). The prompt now says to ask one question (or change approach when questions are off) instead.
- 2026-12-01: **Backend rewritten in Python (FastAPI)**, frontend kept in Next.js/TypeScript (user's choice). Same HTTP/SSE contract, so the frontend didn't change; same behaviour and tests, ported to pytest. Supersedes the earlier Node/Fastify server, along with its Node-specific fixes (`ws` for supabase-js).
- 2026-12-01: **Two top-level apps only, `backend/` and `frontend/`**: the shared TypeScript package was folded into `frontend/lib/types.ts`, since the frontend is its only user now. Each module is one plainly named file, so it's easy to find and edit.
- 2026-12-01: **Emotion detection by a fine-tuned local model, no word lists** (user's requirement: small, fast, local; no keyword lists). Measured on a hand-written held-out set of 143 EN/HI/Hinglish messages:
  - word lists: macro-F1 0.56, human-request recall 37%;
  - frozen e5 + classifier: macro-F1 0.65–0.74;
  - **fine-tuned multilingual-e5-small, int8: macro-F1 0.79, exact match 74%, human recall 95% / precision 78%, ordinary messages left alone 83%, 3 ms, 118 MB.**

  Trained on about 3,500 Gemini-generated examples, generated once and offline. e5-base was about 3× bigger and didn't fit in 8 GB RAM for training, so it was dropped. 95%+ exact match across 8 overlapping emotions isn't realistic from synthetic data: validation reached 0.83 against 0.79 on the held-out set, because the model learns Gemini's writing style. The next gain should come from real, corrected user messages.
- 2026-12-01: **Model-detected human requests never lock the chat.** Even at 0.95 confidence, some ordinary messages scored as human requests ("I'm human too, you know"). So the model only adds policy guidance, and Gemini hands over via the `handover_to_human` tool: immediately if the request is clear, after one question if not. The takeover itself stays deterministic code.
- 2026-12-01: **Emotion model stored in the repo with Git LFS** (118 MB ONNX + 17 MB tokenizer; GitHub rejects files over 100 MB). This means clones get the exact tested model without PyTorch or retraining. If collaborators, CI or frequent retrains outgrow the free LFS quota (1 GB storage and 1 GB downloads a month), move it to a private Hugging Face model repo.
- 2026-12-01: **Emotion model hosted on Hugging Face, not in git** (replaces the Git LFS approach the same day). The project is going open source, and GitHub's free LFS tier (1 GB downloads a month for the whole repo) would break downloads for everyone after about 7 clones. Hugging Face is the standard host: free, no download limits, versioned, with a model card. Setup is now `clone → npm run setup → add GEMINI_API_KEY → npm run dev`, with in-memory storage by default so no database is needed to try it. The LFS files and `.gitattributes` were later stripped from all history with `git filter-repo` (and force-pushed) before going public.
- 2026-12-01: **MIT license** for the code, matching the emotion model and its base model (multilingual-e5-small).
- 2026-12-01: **Trained on real customer-support messages** (17,586 unique WhatsApp/email messages from a travel-booking support chat, Oct–Dec 2026). On them the synthetic-only model flagged 47% of messages (route/date requests as urgency or escalation), because it had never seen travel-booking chat. Labelled offline by Gemini (`label_real.py`, paid key; rows marked uncertain are skipped), split by conversation into 500 test / 17,086 train. The files live in git-ignored `data/private/`, so real messages never reach GitHub; only the trained model is published. The trainer now installs a model only if its average macro-F1 over both test sets improves, and it stays above the hand-written regression floor.
  - First run, with 9,022 real labelled messages (Gemini billing stopped labelling halfway; the rest will be labelled with Claude):
    - real test set (500 messages): exact match 57% → 94%, ordinary messages left alone 59% → 98%, macro-F1 0.25 → 0.51;
    - hand-written set: macro-F1 0.79 → 0.82, human-request precision 78% → 100%, recall 95% → 89% (17/19).
  - Installed anyway (user's choice) and the human-recall floor was lowered from 90% to 85%: a missed request only skips the guidance, and Gemini still reads the message.
  - The real test set has only 33 messages with any signal, so its per-signal numbers are noisy; a person still needs to check its labels.
- 2026-12-01: **v3: all real messages + GoEmotions**. The remaining 8,000 real messages were labelled by Claude subagents (Gemini billing had stopped), giving 16,529 usable real messages. Public datasets were added only where license and labels fit:
  - GoEmotions (Apache 2.0) mapped subset, 5,763 examples, for training;
  - BRIGHTER Hindi (CC-BY-4.0), for testing only (only its anger label matches ours);
  - MELD (GPL-3.0) and DailyDialog (non-commercial) were left out: their licenses don't suit a commercial product and a public MIT model, and their Ekman labels don't match our signals.

  An A/B on the same test sets:
  - real + synthetic: real macro-F1 0.59, human recall 75%;
  - **+ GoEmotions: real macro-F1 0.62, human recall 100%, exact 95%; Hindi anger recall 35% (14% without)**, so GoEmotions stays in and the trainer uses it by default.
  - Hand-written set: macro-F1 0.79, human precision/recall 95%/95%.
- 2026-12-02: **Browser jobs: Gemini plans, Hyperbrowser acts** (user's request). The chat model passes the user's request in plain words to `browser_task`; Gemini rewrites it into a brief (goal, start page, concrete steps with every value, rules, return format) using the facts the user already gave; Hyperbrowser's browser-use agent runs it on `gemini-3.8-flash`.
  - The run reuses the conversation's open browser session and keeps it open, so follow-ups continue on the same page. Its steps and live-view URL stream to the timeline.
  - If the planner fails, the plain request runs. The planner also flags irreversible actions in any language, which go through the approval gate.
  - Firecrawl got `map_site` to find the exact page on a known site. `tool_guide()` now separates questions (research) from jobs (browser) and asks the model to check results before answering.
  - Tested live: the planner on a flight search; `browser_task` on a Hacker News task (4 steps, about 100 s); `map_site` on an airline site.
- 2026-12-02: **Browser jobs ask mid-task and resume in the same browser** (user's request: a flight search without a destination froze).
  - The browser agent can't talk to the user, so when it lacks a detail it finishes with `NEED_INPUT: <question>`. The planner also marks essential details as `missing`, so the agent asks as soon as the page opens instead of filling half a form first.
  - `browser_task` returns needs_input, the session stays open (30-min session, closed after 15 idle minutes), and the chat asks the user. `browser_task(continue_previous=true, task=<answer>)` then resumes on the same page.
  - Jobs always run in the conversation's own session. The planner puts the whole search in the URL where a site supports it (Google Flights `?q=`, Amazon `/s?k=`, Booking.com `searchresults`): one deep-linked search took about 2 min, against an 8-min timeout filling the same form.
  - Tested live: Delhi flight without a destination → asked "Where would you like to fly to from Delhi?" → "Goa" → same session → IndiGo ₹9,238. That run took about 10 min in total, so jobs now have 10 min and a "stay focused" rule.
- 2026-12-02: **Browser agent switched from browser-use (Gemini) to OpenAI CUA** (user's choice). Gemini still writes the brief; Hyperbrowser's CUA runs it. Same flight test (no destination → ask → Goa): asked after 14 s instead of 109 s, done in 102 s instead of 589 s. A deep-linked Mumbai→Bengaluru search finished in 56 s. CUA's steps (`computer_call` actions, `go_to_url` calls) are shown in the timeline; prices default to ₹.
- 2026-12-02: **Browser closes when a job ends** (user saw a session still running after the job). It stays open only while a job is paused for the user's answer (about 15 min); otherwise it's closed right away. That saves Hyperbrowser time and keeps the free plan's single session free.
- 2026-12-02: **No reusing details from earlier tasks** (user: "find stay in goSTOPS" + "24th" was searched as Delhi, 24–25 Dec, and the browser never asked).
  - **Memory** stores only lasting facts (name, home city, preferences). One search's destination or dates go in `current_task`, which a new request replaces.
  - **The prompt** says to pass only details the user gave for this request, never to complete partial ones ("24th" is a check-in date only), and not to pre-ask for a browser job: the browser agent asks mid-task.
  - **The planner** gets the user's own last 4 messages and checks every concrete detail against them. A detail counts only if the model's quote really appears in the user's messages (it sometimes "quoted" the assistant's summary). Anything else becomes `missing`, so the agent asks. Safe defaults (1 adult/guest, one-way, economy, INR) are never asked.
  - Replayed on the real chat: city flagged missing 9/9, checkout 7/9, clean requests untouched.

