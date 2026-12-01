"""FastAPI app: wires storage, sentiment, tools, Gemini, memory and the runtime together.

Run:  backend/.venv/bin/uvicorn app.main:app --app-dir backend --port 4000 --reload
(or `npm run dev` from the repo root, which starts this and the web app together)
"""

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from .agent.runtime import AgentRuntime
from .api.routes import build_router
from .config import config
from .events import EventBus
from .llm.gemini import GeminiProvider
from .memory.memory import MemoryManager
from .sentiment.classifier import SentimentClassifier
from .sentiment.emotion import EmotionClassifier
from .storage.supabase_store import create_store
from .tools.registry import ToolRegistry

logging.basicConfig(level=config.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("agent")
for noisy in ("httpx", "httpcore", "hpack", "google_genai"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

state = SimpleNamespace()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    store = await create_store(config)
    if store.kind == "memory":
        log.warning("STORAGE=memory: the conversation will NOT persist across restarts.")

    classifier = SentimentClassifier(config.sentiment_model, config.sentiment_model_dir)
    emotion = EmotionClassifier(config.emotion_model_dir)
    for name, model in (("Sentiment", classifier), ("Emotion", emotion)):
        started = time.perf_counter()
        warm = asyncio.create_task(asyncio.to_thread(model.warmup))
        warm.add_done_callback(lambda _t, name=name, model=model, started=started: log.info(
            "%s model %s (%.0f ms)", name, "ready" if model.status["ready"] else f"UNAVAILABLE: {model.status['error']}",
            (time.perf_counter() - started) * 1000))

    registry = ToolRegistry()
    browser_sessions = None
    if config.firecrawl_key:
        from .tools.firecrawl import create_firecrawl_tools

        for tool in create_firecrawl_tools(config.firecrawl_key, config.firecrawl_url):
            registry.register(tool)
    else:
        log.warning("FIRECRAWL_API_KEY not set: web research tools disabled")
    if config.hyperbrowser_key:
        from .tools.hyperbrowser import create_hyperbrowser_tools

        from .tools.task_brief import write_brief

        async def plan_browser_task(request: str, start_url: str | None, facts: dict, user_words: list[str]):
            if not provider:
                return None
            return await write_brief(lambda **kw: provider.generate(model=runtime.settings["llm_model"], fallback_models=config.fallback_models, **kw),
                                     request, start_url, facts, user_words)

        host = "localhost" if config.host in ("0.0.0.0", "::") else config.host
        tools, browser_sessions = create_hyperbrowser_tools(config.hyperbrowser_key, config.screenshot_dir, f"http://{host}:{config.port}/screenshots",
                                                            planner=plan_browser_task, agent_llm=config.hyperbrowser_agent_llm,
                                                            solve_captchas=config.hyperbrowser_solve_captchas)
        for tool in tools:
            registry.register(tool)
    else:
        log.warning("HYPERBROWSER_API_KEY not set: browser automation tools disabled")

    provider = GeminiProvider(config.gemini_key) if config.gemini_key else None
    if not provider:
        log.warning("GEMINI_API_KEY not set: the agent will answer with a configuration notice")

    runtime: AgentRuntime | None = None
    bus = EventBus(store, lambda: runtime.conversation_id)
    memory = MemoryManager(provider, lambda: runtime.settings["memory_model"], config.fallback_models) if provider else None

    async def on_reset(conversation_id: str) -> None:
        if browser_sessions:
            await browser_sessions.close(conversation_id)

    runtime = AgentRuntime(store=store, bus=bus, classifier=classifier, emotion=emotion, registry=registry, provider=provider, memory=memory,
                           fallback_models=config.fallback_models, on_reset=on_reset,
                           model_overrides={"llm": config.llm_model, "memory": config.memory_model})
    try:
        await runtime.init()
    except Exception:
        log.exception("Failed to initialise storage. Are the Supabase migrations applied?")
        raise

    state.__dict__.update(runtime=runtime, store=store, bus=bus, classifier=classifier, emotion=emotion, registry=registry, provider=provider, config=config)
    log.info("Conversation %s · storage=%s · model=%s · fallbacks=%s", runtime.conversation_id, store.kind,
             runtime.settings["llm_model"], ",".join(config.fallback_models) or "none")
    yield
    if browser_sessions:
        await browser_sessions.close_all()
    await bus.drain()


app = FastAPI(title="priyu-ai", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=config.web_origins, allow_methods=["GET", "POST", "PUT"], allow_headers=["*"])
config.screenshot_dir.mkdir(parents=True, exist_ok=True)
app.mount("/screenshots", StaticFiles(directory=config.screenshot_dir), name="screenshots")
app.include_router(build_router(state))


@app.middleware("http")
async def require_token(request: Request, call_next):
    if config.api_token and request.url.path.startswith("/api/") and request.url.path != "/api/health":
        token = request.headers.get("x-api-token") or request.query_params.get("token")
        if token != config.api_token:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
    return await call_next(request)


# The web app reads errors as {"error": "..."}.
@app.exception_handler(StarletteHTTPException)
async def http_error(_req: Request, exc: StarletteHTTPException):
    return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def validation_error(_req: Request, exc: RequestValidationError):
    msg = "; ".join(f"{'.'.join(str(p) for p in e['loc'][1:])}: {e['msg']}" for e in exc.errors())
    return JSONResponse({"error": msg}, status_code=400)
