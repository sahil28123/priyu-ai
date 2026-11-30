# Adaptive Agent

A locally running, single-conversation AI agent:
- **Research:** reads the live web with Firecrawl.
- **Action:** operates a real browser with Hyperbrowser.
- **Adaptation:** changes how it communicates based on the user's emotional state (local ONNX sentiment and emotion models → frustration engine → Behaviour Controller; no word lists).

| Part | Tech |
|---|---|
| Backend | Python 3.11+, FastAPI, google-genai (Gemini), onnxruntime, supabase-py |
| Frontend | Next.js 16, React 19, TypeScript, Tailwind |
| Database | Supabase (Postgres) |

## Quick start

Requirements: Python 3.11+, Node 20+, **Git LFS** (the trained emotion model is stored with it: `brew install git-lfs && git lfs install` before cloning), and a Supabase project (hosted, or local via the Supabase CLI with Docker).

```bash
npm run setup                   # npm install + backend/.venv + ~270 MB sentiment model
cp .env.example .env            # add GEMINI_API_KEY, FIRECRAWL_API_KEY, HYPERBROWSER_API_KEY,
                                # SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY
```

Apply the schema in `supabase/migrations/` using either option:
- paste it into the Supabase SQL Editor and run it, or
- run `supabase link --project-ref <ref>`, then `supabase db push`.

Then start everything:

```bash
npm run dev                     # backend on :4000, frontend on :3000
```

Open http://localhost:3000. To try it without a database, set `STORAGE=memory` in `.env`; nothing persists across restarts.

## Layout

```
backend/            Python API + the agent (start reading at app/agent/runtime.py)
  app/              sentiment/ behaviour/ context/ memory/ llm/ tools/ storage/ api/
  tests/            pytest
frontend/           Next.js chat (WhatsApp-style) + developer intelligence panel
supabase/           migrations
```

**CLAUDE.md** has the file-by-file map, a "where do I change X" table, the message flow, and the log of design decisions.

## Scripts

| Command | |
|---|---|
| `npm run dev` | backend (auto-reload) + frontend |
| `npm test` | backend tests (pytest) |
| `npm run typecheck` | frontend TypeScript |
| `npm run sentiment:bench` | multilingual samples through the real model, with latency |
| `npm run model:download` | fetch the sentiment ONNX model |
| `npm run emotion:eval` | emotion model accuracy on the held-out test set |
| `npm run setup:train` then `npm run emotion:train` | retrain the emotion model (~3 min; only when improving it) |

## Configuration

Settings live in the `agent_settings` table and are editable in the dashboard's **Settings** tab:
- Gemini main model (default `gemini-3.5-flash-lite`), memory model and thinking level.
- Behaviour thresholds.
- Tool toggles and max tool rounds.
- Per-model pricing for cost estimates.

The fallback model chain comes from `LLM_FALLBACK_MODELS` in `.env`.

## Docker

`docker compose up --build` builds `backend/` (with the sentiment model baked in) and `frontend/`. Supabase isn't included; use a hosted project, or `supabase start`.
