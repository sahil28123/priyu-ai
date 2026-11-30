"""HTTP API + Server-Sent Events. The JSON shapes here are the contract with the web app (packages/shared/src/types.ts)."""

import asyncio
import json
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from ..agent.lab import replay_conversation, test_sentiment
from ..agent.runtime import HttpError
from ..behaviour.controller import MODES, policy_for
from ..text import now_iso


class SendMessage(BaseModel):
    text: str = Field(min_length=1, max_length=8000)
    client_message_id: str = Field(min_length=8, max_length=100)


class Thresholds(BaseModel):
    concerned: float = Field(ge=0, le=100)
    frustrated: float = Field(ge=0, le=100)
    angry: float = Field(ge=0, le=100)
    takeover: float = Field(ge=0, le=100)
    hysteresis: float = Field(ge=0, le=50)
    min_messages_in_mode: int = Field(ge=0, le=10)

    @model_validator(mode="after")
    def increasing(self):
        if not (self.concerned < self.frustrated < self.angry < self.takeover):
            raise ValueError("Thresholds must increase")
        return self


class ProviderToggle(BaseModel):
    enabled: bool
    timeout_ms: int = Field(ge=5_000, le=600_000)


class ToolConfiguration(BaseModel):
    firecrawl: ProviderToggle
    hyperbrowser: ProviderToggle
    max_tool_steps: int = Field(ge=0, le=12)


class Price(BaseModel):
    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cached: float | None = Field(None, ge=0)


class SettingsPatch(BaseModel):
    llm_model: str | None = Field(None, min_length=3, max_length=80)
    memory_model: str | None = Field(None, min_length=3, max_length=80)
    thinking_level: Literal["minimal", "low", "medium", "high"] | None = None
    behaviour_thresholds: Thresholds | None = None
    tool_configuration: ToolConfiguration | None = None
    model_pricing: dict[str, Price] | None = None


class Prior(BaseModel):
    frustration: float = Field(0, ge=0, le=100)
    urgency: float = Field(0, ge=0, le=100)
    mode: Literal[tuple(MODES)] = "normal"  # type: ignore[valid-type]
    history: list[str] = Field(default_factory=list, max_length=10)


class LabSentiment(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    prior: Prior = Field(default_factory=Prior)


class Replay(BaseModel):
    texts: list[str] | None = Field(None, max_length=100)


class Decision(BaseModel):
    decision: Literal["approve", "reject"]


def build_router(app_state) -> APIRouter:
    """app_state has: runtime, store, bus, classifier, emotion, registry, provider, config."""
    s = app_state
    router = APIRouter(prefix="/api")

    def integrations() -> dict:
        rt = s.runtime
        tc = rt.settings["tool_configuration"]
        return {
            "storage": s.store.kind,
            "llm": {
                "provider": rt.settings["llm_provider"], "configured": s.provider is not None,
                "model": rt.settings["llm_model"], "memory_model": rt.settings["memory_model"],
                "fallback_models": s.config.fallback_models, "cooling": s.provider.health.snapshot() if s.provider else [],
            },
            "firecrawl": {"configured": bool(s.registry.select(lambda t: t.provider == "firecrawl")), "enabled": tc["firecrawl"]["enabled"]},
            "hyperbrowser": {"configured": bool(s.registry.select(lambda t: t.provider == "hyperbrowser")), "enabled": tc["hyperbrowser"]["enabled"]},
            "sentiment": s.classifier.status,
            "emotion": s.emotion.status,
        }

    @router.get("/health")
    async def health():
        return {"ok": True, **integrations()}

    @router.get("/bootstrap")
    async def bootstrap():
        rt, cid = s.runtime, s.runtime.conversation_id
        messages, state, events, sentiment, behaviour, tools = await asyncio.gather(
            s.store.list_messages(cid, 60), rt.get_state(), s.store.list_agent_events(cid, 300),
            s.store.list_sentiment_events(cid, 60), s.store.list_behaviour_events(cid, 40), s.store.list_tool_executions(cid, 40),
        )
        return {
            "conversation": rt.conversation, "messages": messages, "has_more": len(messages) == 60, "state": state,
            "policy": policy_for(state["current_mode"], rt.settings["tool_configuration"]["max_tool_steps"]),
            "settings": rt.settings, "status": rt.status, "active_tool": rt.active_tool, "last_metrics": rt.last_metrics,
            "events": events, "sentiment": sentiment, "behaviour": behaviour, "tools": tools,
            "tool_catalog": [{"name": t.name, "provider": t.provider} for t in s.registry.select()],
            "integrations": integrations(),
        }

    @router.get("/messages")
    async def older_messages(before: str | None = None, limit: int = Query(50, ge=1, le=100)):
        messages = await s.store.list_messages(s.runtime.conversation_id, limit, before)
        return {"messages": messages, "has_more": len(messages) == limit}

    @router.post("/messages")
    async def send_message(body: SendMessage):
        text = body.text.strip()
        if not text:
            raise HTTPException(400, "text is empty")
        message, duplicate = await s.runtime.submit_user_message(text, body.client_message_id)
        return JSONResponse({"message": message, "duplicate": duplicate}, status_code=200 if duplicate else 202)

    @router.get("/events")
    async def events(request: Request):
        queue = s.bus.subscribe()

        async def stream():
            try:
                yield "retry: 2000\n\n"
                yield f"data: {json.dumps({'type': 'hello', 'status': s.runtime.status, 'at': now_iso()})}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = await asyncio.wait_for(queue.get(), 15)
                        yield f"data: {json.dumps(event, default=str, ensure_ascii=False)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": ping\n\n"
            finally:
                s.bus.unsubscribe(queue)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"})

    @router.post("/actions/{action_id}")
    async def resolve_action(action_id: str, body: Decision):
        try:
            return {"action": await s.runtime.resolve_approval(action_id, body.decision == "approve")}
        except HttpError as err:
            raise HTTPException(err.status, str(err)) from err

    @router.post("/conversation/resume")
    async def resume():
        return {"state": await s.runtime.resume_from_takeover()}

    @router.post("/conversation/clear")
    async def clear():
        await s.runtime.clear_conversation()
        return {"ok": True}

    @router.get("/settings")
    async def get_settings():
        return s.runtime.settings

    @router.put("/settings")
    async def put_settings(patch: SettingsPatch):
        return await s.runtime.update_settings(patch.model_dump(exclude_none=True))

    @router.post("/lab/sentiment")
    async def lab_sentiment(body: LabSentiment):
        return await test_sentiment(s.classifier, s.emotion, body.text, body.prior.model_dump(), s.runtime.settings["behaviour_thresholds"])

    @router.post("/lab/replay")
    async def lab_replay(body: Replay | None = None):
        texts = body.texts if body else None
        return {"steps": await replay_conversation(s.store, s.classifier, s.emotion, s.runtime.conversation_id, s.runtime.settings["behaviour_thresholds"], texts)}

    return router
