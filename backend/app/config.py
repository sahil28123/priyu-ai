"""Every environment variable the backend reads. `.env` at the repo root is loaded once at startup."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from .defaults import DEFAULT_FALLBACK_MODELS, DEFAULT_SENTIMENT_MODEL

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def _list(value: str | None, default: list[str]) -> list[str]:
    if not value:
        return list(default)
    return [v.strip() for v in value.split(",") if v.strip()]


@dataclass(frozen=True)
class Config:
    port: int = int(os.getenv("PORT", "4000"))
    host: str = os.getenv("HOST", "127.0.0.1")
    web_origins: list[str] = field(default_factory=lambda: _list(os.getenv("WEB_ORIGIN"), ["http://localhost:3000"]))
    # Optional shared secret; when set the web app must send it (NEXT_PUBLIC_API_TOKEN).
    api_token: str | None = os.getenv("API_TOKEN") or None
    gemini_key: str | None = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None
    # Seed values for agent_settings on first boot; the database wins afterwards.
    llm_model: str | None = os.getenv("LLM_MODEL") or None
    memory_model: str | None = os.getenv("MEMORY_MODEL") or None
    # Tried in order when the main model is overloaded or unavailable.
    fallback_models: list[str] = field(default_factory=lambda: _list(os.getenv("LLM_FALLBACK_MODELS"), DEFAULT_FALLBACK_MODELS))
    firecrawl_key: str | None = os.getenv("FIRECRAWL_API_KEY") or None
    firecrawl_url: str | None = os.getenv("FIRECRAWL_API_URL") or None
    hyperbrowser_key: str | None = os.getenv("HYPERBROWSER_API_KEY") or None
    # Model for Hyperbrowser's OpenAI CUA browser agent (e.g. computer-use-preview, gpt-5.4); empty = Hyperbrowser's default.
    hyperbrowser_agent_llm: str | None = os.getenv("HYPERBROWSER_AGENT_LLM") or None
    # CAPTCHA solving needs a paid Hyperbrowser plan (the free plan rejects sessions that ask for it).
    hyperbrowser_solve_captchas: bool = os.getenv("HYPERBROWSER_SOLVE_CAPTCHAS", "false").lower() == "true"
    supabase_url: str | None = os.getenv("SUPABASE_URL") or None
    supabase_key: str | None = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or None
    storage: str = os.getenv("STORAGE", "supabase")
    sentiment_model: str = os.getenv("SENTIMENT_MODEL", DEFAULT_SENTIMENT_MODEL)
    sentiment_model_dir: Path = ROOT / os.getenv("SENTIMENT_MODEL_DIR", "models/sentiment")
    emotion_model_dir: Path = ROOT / os.getenv("EMOTION_MODEL_DIR", "models/emotion/e5-small-emotion")
    # Public Hugging Face repo the emotion model is downloaded from (npm run model:download).
    emotion_model_repo: str = os.getenv("EMOTION_MODEL_REPO", "sahil281203/priyu-emotion-e5-small")
    screenshot_dir: Path = ROOT / os.getenv("SCREENSHOT_DIR", "data/screenshots")
    log_level: str = os.getenv("LOG_LEVEL", "info")


config = Config()
