# Adaptive Agent: project guide

A single-conversation AI agent (WhatsApp-style chat) that researches the web (Firecrawl), operates a real browser (Hyperbrowser), and changes how it talks based on the user's emotional state.

- **Backend:** Python, FastAPI (`backend/`)
- **Frontend:** Next.js + TypeScript (`frontend/`)
- **LLM:** Google Gemini only
- **Storage:** Supabase
- **Sentiment:** runs locally (ONNX)

Original spec: the PRD the project started from, referenced below as "PRD §n".

Read this file first. When you build or change something significant, add a line to the **Decisions log** at the bottom with what and why.

## Run & test

```bash
npm run setup               # once: npm install + Python venv (backend/.venv) + sentiment model download
npm run dev                 # backend :4000 (auto-reload) + frontend :3000
npm test                    # pytest: backend/tests
npm run typecheck           # frontend TypeScript
npm run sentiment:bench     # real model on EN/HI/Hinglish samples, with latency
```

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
  sentiment/            classifier.py (ONNX), patterns.py (EN/HI/Hinglish regexes), frustration.py (scoring + smoothing)
  behaviour/controller.py  5 modes, hysteresis, and the per-mode policy text the LLM must follow
  context/prompt.py     system prompt + recent-message window (tool rules live in tool_guide())
  memory/memory.py      after-reply fact extraction, rolling summary, handover note
  llm/gemini.py         Gemini streaming, retries, timeouts, model fallback + cooldown
  tools/registry.py     validation, approval gate, retries, timeouts, cache, repeated-failure block
  tools/firecrawl.py    web_search, scrape_url(s), crawl_site, extract_structured
  tools/hyperbrowser.py browser_open/snapshot/click/type/screenshot/close, browser_task
  storage/              repository.py (interface), supabase_store.py, memory_store.py
backend/tests/          one test file per module + test_runtime.py (scripted fake Gemini)
backend/scripts/        download_model.py, sentiment_bench.py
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
| Detect a new phrase (anger, human request, Hinglish…) | `backend/app/sentiment/patterns.py`, then add a case to `tests/test_frustration.py` |
| Tune how fast frustration rises/falls | `backend/app/sentiment/frustration.py` → `SMOOTHING` |
| Add a tool | a pydantic params model + `async def execute(params, ctx)` wrapped in `AgentTool` (see `tools/firecrawl.py`), registered in `main.py`; set `approval_reason` if it can buy/book/delete |
| Change models / fallback order | dashboard Settings (main + memory model); `LLM_FALLBACK_MODELS` in `.env` |
| Show something new in the dashboard | emit an event in `agent/runtime.py` (`self.bus.emit`), add the field to `frontend/lib/types.ts`, handle it in `frontend/lib/useAgent.ts` |
| Change the database | add a new file in `supabase/migrations/` (never edit an applied one), update `storage/supabase_store.py` + `memory_store.py` |

## How one message flows (`backend/app/agent/runtime.py`)

1. **Saved first**: the user message is stored immediately; `client_message_id` makes retries idempotent.
2. **Sentiment**: local ONNX model (≈10 ms), lexicon fallback if the model is missing.
3. **Frustration score** (0–100): classifier + phrase patterns + repeats + failed tools + unresolved issues, smoothed. It rises fast and falls slowly, so one calm message never resets it.
4. **Behaviour mode**: normal → concerned (30) → frustrated (50) → angry (70) → human takeover (90). Escalation is immediate; stepping down is one level at a time with hysteresis. An explicit "talk to a human" always means takeover.
5. **Prompt**: policy for the mode + known facts ("never ask again") + current task + failed actions + summary + last 16 messages.
6. **Gemini + tools loop**: the reply streams to the UI over SSE and is saved every ~1.2 s.
7. **Memory**: a cheap model extracts facts/task/issues and folds old messages into the summary.

Turns run one at a time (an `asyncio.Lock`), so state never interleaves. Every dashboard number comes from runtime events; the UI computes nothing itself.

## Rules that matter

- **API contract**: the JSON field names the backend sends are mirrored in `frontend/lib/types.ts`. Change both together. Errors are returned as `{"error": "..."}`.
- **Approvals**: anything that buys, books, pays, signs up, deletes or enters credentials must go through the approval gate (`approval_reason` + `ApprovalRequiredError`). Never bypass it.
- **Settings precedence**: values in the `agent_settings` table win over `.env`. `.env` only seeds the row on first boot. To change the model: dashboard Settings, or SQL `update agent_settings set llm_model = '…';` and restart.
- **Secrets** stay in the backend (`.env`). The browser never talks to Supabase. Logs carry labels, not message bodies.
- **Gemini only**: don't add other LLM SDKs unless asked.

## Gotchas

- The Gemini SDK retries internally with long backoff, which looks like a hang; we set `HttpRetryOptions(attempts=1)` and do our own retries and fallback in `llm/gemini.py`.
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
