"""End-to-end runtime tests with a scripted fake Gemini and the in-memory store."""

import asyncio

from pydantic import BaseModel

from app.agent.runtime import AgentRuntime
from app.events import EventBus
from app.storage.memory_store import MemoryStore
from app.tools.registry import AgentTool, ToolError, ToolRegistry, ToolResult

USAGE = {"input_tokens": 100, "output_tokens": 20, "thinking_tokens": 5, "cached_tokens": 0}


class FakeClassifier:
    """Sentiment stand-in: neutral unless the test text carries an explicit [neg] marker."""
    status = {"ready": True, "error": None, "model": "fake"}

    async def classify(self, text):
        label = "negative" if "[neg]" in text else "neutral"
        scores = {"negative": 0.9 if label == "negative" else 0.05, "neutral": 0.9 if label == "neutral" else 0.05, "positive": 0.05}
        return {"label": label, "scores": scores, "confidence": 0.9, "latencyMs": 1, "source": "onnx"}


class FakeEmotion:
    """Emotion stand-in: tests tag messages with [emotion] markers instead of running the real model."""
    status = {"ready": True, "error": None, "model": "fake"}

    async def classify(self, text):
        detected = [e for e in ("human_request", "anger", "frustration", "urgency", "escalation", "confusion", "sarcasm", "satisfaction") if f"[{e}]" in text]
        return {"scores": {e: 0.95 for e in detected}, "detected": detected, "latencyMs": 1, "source": "onnx"}


class FakeProvider:
    """script(turn_kwargs, step) -> {"stream": [...]} or {"tool_calls": [...]}"""

    id = "fake"

    def __init__(self, script):
        self.script = script
        self.requests: list[dict] = []
        self.tool_results: list[list] = []

    def start_turn(self, **kwargs):
        self.requests.append(kwargs)
        provider, step = self, {"n": 0}

        class Turn:
            async def step(self, on_text):
                s = provider.script(kwargs, step["n"])
                step["n"] += 1
                for chunk in s.get("stream", []):
                    await on_text(chunk)
                return {"text": "".join(s.get("stream", [])), "tool_calls": s.get("tool_calls", []), "finish_reason": "STOP",
                        "usage": USAGE, "model": kwargs["model"], "blocked_reason": None}

            def add_tool_results(self, results):
                provider.tool_results.append([r["output"] for r in results])

        return Turn()


def call(name, args):
    return {"id": f"{name}-id", "name": name, "args": args}


class Q(BaseModel):
    q: str


async def setup(provider, registry=None):
    store = MemoryStore()
    runtime: AgentRuntime | None = None
    bus = EventBus(store, lambda: runtime.conversation_id)
    events: list[dict] = []
    q = bus.subscribe()
    runtime = AgentRuntime(store=store, bus=bus, classifier=FakeClassifier(), emotion=FakeEmotion(), registry=registry or ToolRegistry(),
                           provider=provider, memory=None, fallback_models=[])
    await runtime.init()

    def drain():
        while not q.empty():
            events.append(q.get_nowait())
        return events

    return store, runtime, drain


async def send(runtime, text, cid):
    msg, dup = await runtime.submit_user_message(text, cid)
    await asyncio.gather(*list(runtime._tasks))
    return msg, dup


async def test_streams_persists_and_reports_metrics():
    provider = FakeProvider(lambda _k, _s: {"stream": ["Hello", " there"]})
    store, runtime, drain = await setup(provider)
    await send(runtime, "hi", "client-0001")
    msgs = await store.list_messages(runtime.conversation_id, 10)
    assert [(m["role"], m["content"]) for m in msgs] == [("user", "hi"), ("assistant", "Hello there")]
    assert msgs[1]["metadata"]["status"] == "complete"
    events = drain()
    assert len([e for e in events if e["type"] == "message.delta"]) == 2
    metrics = next(e["data"] for e in events if e["type"] == "llm.metrics" and not e["data"].get("partial"))
    assert metrics["usage"]["input_tokens"] == 100 and metrics["time_to_first_token_ms"] is not None
    assert 'mode "normal"' in provider.requests[0]["system"]


async def test_deduplicates_retries():
    store, runtime, _ = await setup(FakeProvider(lambda _k, _s: {"stream": ["ok"]}))
    a, _ = await send(runtime, "hi", "client-dup1")
    b, dup = await send(runtime, "hi", "client-dup1")
    assert dup and a["id"] == b["id"]
    assert len([m for m in await store.list_messages(runtime.conversation_id, 10) if m["role"] == "user"]) == 1


async def test_runs_tools_and_feeds_results_back():
    reg = ToolRegistry()

    async def search(p, _c):
        return ToolResult(f"results for {p.q}", sources=["https://example.com"])

    reg.register(AgentTool("web_search", "search", "firecrawl", Q, search))
    provider = FakeProvider(lambda _k, s: {"tool_calls": [call("web_search", {"q": "bali hotels"})]} if s == 0 else {"stream": ["Found some."]})
    store, runtime, _ = await setup(provider, reg)
    await send(runtime, "find hotels in bali", "client-tool1")
    assert provider.tool_results[0] == ["results for bali hotels"]
    (exec_,) = await store.list_tool_executions(runtime.conversation_id, 5)
    assert exec_["tool_name"] == "web_search" and exec_["status"] == "success"
    reply = (await store.list_messages(runtime.conversation_id, 5))[-1]
    assert reply["metadata"]["sources"] == ["https://example.com"]
    assert reply["metadata"]["tool_calls"][0]["status"] == "success"


async def test_approval_flow():
    reg = ToolRegistry()
    executed = {"n": 0}

    class Click(BaseModel):
        ref: int
        label: str

    async def click(_p, _c):
        executed["n"] += 1
        return ToolResult("booked")

    reg.register(AgentTool("browser_click", "click", "hyperbrowser", Click, click,
                           approval_reason=lambda p: "booking" if "book" in p.label.lower() else None))

    def script(k, s):
        approved = any("approved" in h["content"] for h in k["history"])
        if not approved and s == 0:
            return {"tool_calls": [call("browser_click", {"ref": 3, "label": "Book now"})]}
        return {"stream": ["Done, it is booked." if approved else "Waiting for your approval."]}

    store, runtime, _ = await setup(FakeProvider(script), reg)
    await send(runtime, "book the first hotel", "client-appr1")
    assert executed["n"] == 0
    pending = (await runtime.get_state())["pending_actions"][0]
    assert pending["tool"] == "browser_click" and pending["status"] == "pending"
    asking = (await store.list_messages(runtime.conversation_id, 5))[-1]
    assert asking["metadata"]["approval"]["action_id"] == pending["id"]

    await runtime.resolve_approval(pending["id"], True)
    assert executed["n"] == 1
    assert (await runtime.get_state())["pending_actions"][0]["status"] == "executed"
    msgs = await store.list_messages(runtime.conversation_id, 10)
    assert msgs[-1]["content"] == "Done, it is booked."
    assert next(m for m in msgs if m["id"] == asking["id"])["metadata"]["approval"]["status"] == "executed"


async def test_blocks_repeated_failing_action_across_turns():
    reg = ToolRegistry()
    calls = {"n": 0}

    async def scrape(_p, _c):
        calls["n"] += 1
        raise ToolError("site down")

    reg.register(AgentTool("scrape_url", "s", "firecrawl", Q, scrape))
    provider = FakeProvider(lambda _k, s: {"tool_calls": [call("scrape_url", {"q": "https://x.test"})]} if s == 0 else {"stream": ["sorry"]})
    _, runtime, _ = await setup(provider, reg)
    for i, text in enumerate(["read x.test", "try again", "once more"]):
        await send(runtime, text, f"client-fail{i}")
    assert calls["n"] == 2
    assert str(provider.tool_results[-1][0]).startswith("blocked")
    assert "Actions that already failed" in provider.requests[-1]["system"]


async def test_human_handover_via_tool_and_resume():
    def script(_k, step):
        if step == 0:
            return {"tool_calls": [call("handover_to_human", {"reason": "user asked for a person"})]}
        return {"stream": ["Connecting you to a teammate now."]}

    provider = FakeProvider(script)
    store, runtime, _ = await setup(provider)
    await send(runtime, "[human_request] I want to talk to a human", "client-human1")
    state = await runtime.get_state()
    assert state["human_takeover"] and state["current_mode"] == "human_takeover"
    assert "may be asking for a human" in provider.requests[0]["system"]

    await send(runtime, "hello?", "client-human2")
    assert len(provider.requests) == 1  # no autonomous reply during takeover
    await runtime.resume_from_takeover()
    assert (await runtime.get_state())["current_mode"] == "concerned"


async def test_possible_human_request_does_not_lock_without_handover():
    provider = FakeProvider(lambda _k, _s: {"stream": ["Do you want me to connect you to a human?"]})
    store, runtime, _ = await setup(provider)
    await send(runtime, "[human_request] I'm human too, you know", "client-human3")
    assert not (await runtime.get_state())["human_takeover"]
