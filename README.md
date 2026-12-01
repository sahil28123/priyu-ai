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

Requirements: **Python 3.11+**, **Node 20+**, and a free **[Gemini API key](https://aistudio.google.com/apikey)**.

```bash
git clone https://github.com/sahil28123/priyu-ai && cd priyu-ai
npm run setup          # installs everything and downloads both local models (~400 MB)
cp .env.example .env   # then paste your GEMINI_API_KEY into .env
npm run dev            # backend on :4000, frontend on :3000
```

Open http://localhost:3000 and start chatting. By default it runs **without a database** (`STORAGE=memory`), so nothing persists across restarts.

### Optional extras

| Want | Do |
|---|---|
| Web research | add `FIRECRAWL_API_KEY` ([firecrawl.dev](https://www.firecrawl.dev)) |
| Real browser automation | add `HYPERBROWSER_API_KEY` ([hyperbrowser.ai](https://hyperbrowser.ai)) |
| Persistent history | create a [Supabase](https://supabase.com) project → run `supabase/migrations/*.sql` in its SQL Editor → set `STORAGE=supabase`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` |

Restart `npm run dev` after editing `.env`.

### Models

`npm run setup` downloads two small local models; no GPU is needed:
- **Sentiment:** [Horizon-Labs/multilingual-sentiment-small](https://huggingface.co/Horizon-Labs/multilingual-sentiment-small).
- **Emotion:** [sahil281203/priyu-emotion-e5-small](https://huggingface.co/sahil281203/priyu-emotion-e5-small), fine-tuned for this project. It detects frustration, anger, urgency, sarcasm, human requests and more, in English, Hindi and Hinglish.

If a download fails, the app still runs and shows that model as unavailable. Re-run `npm run model:download` to retry.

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
| `npm run model:download` | download both local models (sentiment + emotion) |
| `npm run emotion:eval` | emotion model accuracy on the held-out test set |
| `npm run setup:train` then `npm run emotion:train` | retrain the emotion model (~3 min; only when improving it) |
| `npm run emotion:publish` | maintainers: upload the emotion model to Hugging Face |

## Configuration

Settings live in the `agent_settings` table and are editable in the dashboard's **Settings** tab:
- Gemini main model (default `gemini-3.5-flash-lite`), memory model and thinking level.
- Behaviour thresholds.
- Tool toggles and max tool rounds.
- Per-model pricing for cost estimates.

The fallback model chain comes from `LLM_FALLBACK_MODELS` in `.env`.

## Docker

`docker compose up --build` builds `backend/` (with the sentiment model baked in) and `frontend/`. Supabase isn't included; use a hosted project, or `supabase start`.

## License

[MIT](LICENSE). The emotion model on Hugging Face is MIT too.
