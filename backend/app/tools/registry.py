"""Tool registry: every tool call goes through `ToolRegistry.execute`, which handles
argument validation, the approval gate, blocking of repeated failures, caching,
timeouts and retries with backoff, and reports start/finish for the dashboard.

To add a tool: define a pydantic `params` model and an async `execute(params, ctx)`,
wrap them in `AgentTool`, and register it in app/main.py. Set `approval_reason` if the
tool can buy, book, pay, sign up, delete or enter credentials.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from ..llm.schema import json_schema
from ..text import action_signature, new_id, now_iso


@dataclass
class ToolResult:
    content: str  # what the LLM sees; keep it compact
    data: Any = None  # structured output stored in tool_executions and shown in the dashboard
    sources: list[str] = field(default_factory=list)


@dataclass
class ToolContext:
    conversation_id: str
    approved: bool  # the user explicitly approved this call
    progress: Callable[[str], None]  # notes shown in the timeline
    facts: dict = field(default_factory=dict)  # details the user already gave (name, city, budget…), for tools that plan
    user_words: list[str] = field(default_factory=list)  # the user's latest messages, oldest first


@dataclass
class AgentTool:
    name: str
    description: str
    provider: str  # firecrawl | hyperbrowser
    params: type[BaseModel]
    execute: Callable[[Any, ToolContext], Awaitable[ToolResult]]
    timeout_s: float = 60
    retries: int = 0  # extra attempts for transient failures
    cache_ttl_s: float = 0  # identical successful calls within this window come from cache
    approval_reason: Callable[[Any], str | None] | None = None


class ToolError(Exception):
    def __init__(self, message: str, transient: bool = False):
        super().__init__(message)
        self.transient = transient


class ApprovalRequiredError(Exception):
    """Raised from execute() when a tool discovers mid-run that the action needs approval."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def is_transient(err: BaseException) -> bool:
    if isinstance(err, ToolError):
        return err.transient
    if isinstance(err, (asyncio.TimeoutError, TimeoutError)):
        return False
    if isinstance(err, httpx.TransportError):
        return True
    status = getattr(err, "status_code", None) or getattr(err, "status", None)
    return isinstance(status, int) and (status == 429 or status >= 500)


def record_outcome(failed: list[dict], outcome: dict) -> list[dict]:
    """Update the failed-actions list after a call: success clears the entry, failure counts up."""
    if outcome["status"] in ("success", "cached"):
        return [f for f in failed if f["signature"] != outcome["signature"]]
    if outcome["status"] not in ("error", "timeout"):
        return failed
    existing = next((f for f in failed if f["signature"] == outcome["signature"]), None)
    entry = {
        "signature": outcome["signature"],
        "tool": outcome["tool"],
        "input": outcome["input"],
        "error": outcome.get("error") or "unknown error",
        "count": (existing["count"] if existing else 0) + 1,
        "last_failed_at": now_iso(),
    }
    return ([f for f in failed if f["signature"] != outcome["signature"]] + [entry])[-20:]


class ToolRegistry:
    def __init__(self) -> None:
        self.tools: dict[str, AgentTool] = {}
        self._cache: dict[str, tuple[float, ToolResult]] = {}
        self.on_start: Callable[[dict], Awaitable[None]] | None = None
        self.on_finish: Callable[[dict], Awaitable[None]] | None = None

    def register(self, tool: AgentTool) -> None:
        if tool.name in self.tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self.tools[tool.name] = tool

    def select(self, predicate: Callable[[AgentTool], bool] | None = None) -> list[AgentTool]:
        return [t for t in self.tools.values() if predicate is None or predicate(t)]

    def specs(self, predicate: Callable[[AgentTool], bool] | None = None) -> list[dict]:
        """Tool definitions for the LLM."""
        return [{"name": t.name, "description": t.description, "parameters": json_schema(t.params)} for t in self.select(predicate)]

    def clear_cache(self) -> None:
        self._cache.clear()

    async def execute(self, name: str, raw_args: dict, *, conversation_id: str, progress: Callable[[str], None],
                      allow_autonomous: bool, failed_actions: list[dict], approved: bool = False,
                      max_identical_failures: int = 2, facts: dict | None = None, user_words: list[str] | None = None) -> dict:
        """Returns an outcome dict: {execution_id, tool, provider, input, signature, status, result, error,
        approval_reason, duration_ms, attempts}. Never raises for tool failures."""
        started = time.perf_counter()
        tool = self.tools.get(name)
        outcome = {
            "execution_id": new_id(), "tool": name, "provider": tool.provider if tool else "unknown",
            "input": raw_args, "signature": action_signature(name, raw_args), "status": "error",
            "result": None, "error": None, "approval_reason": None, "attempts": 0,
        }

        async def finish(**updates) -> dict:
            outcome.update(updates, duration_ms=round((time.perf_counter() - started) * 1000))
            if self.on_finish:
                await self.on_finish(outcome)
            return outcome

        if tool is None:
            return await finish(error=f'Unknown tool "{name}"')
        if self.on_start:
            await self.on_start(outcome)

        try:
            params = tool.params.model_validate(raw_args)
        except ValidationError as err:
            return await finish(error=f"Invalid arguments: {err.errors(include_url=False)[:3]}")

        prior = next((f for f in failed_actions if f["signature"] == outcome["signature"]), None)
        if prior and prior["count"] >= max_identical_failures:
            return await finish(status="blocked", error=(
                f"This exact {name} call already failed {prior['count']} times (last error: {prior['error']}). "
                "Do not repeat it; change the approach or tell the user."
            ))

        if not approved:
            reason = tool.approval_reason(params) if tool.approval_reason else None
            if reason:
                return await finish(status="approval_required", approval_reason=reason)
            if not allow_autonomous:
                return await finish(status="blocked", error="Autonomous tool use is paused by the current behaviour policy.")

        cached = self._cache.get(outcome["signature"])
        if cached and cached[0] > time.monotonic():
            return await finish(status="cached", result=cached[1])

        ctx = ToolContext(conversation_id=conversation_id, approved=approved, progress=progress, facts=facts or {},
                          user_words=user_words or [])
        last_err: BaseException | None = None
        for attempt in range(1, tool.retries + 2):
            outcome["attempts"] = attempt
            try:
                result = await asyncio.wait_for(tool.execute(params, ctx), tool.timeout_s)
                if tool.cache_ttl_s:
                    self._cache[outcome["signature"]] = (time.monotonic() + tool.cache_ttl_s, result)
                return await finish(status="success", result=result)
            except ApprovalRequiredError as err:
                return await finish(status="approval_required", approval_reason=err.reason)
            except asyncio.CancelledError:
                raise
            except (asyncio.TimeoutError, TimeoutError):
                return await finish(status="timeout", error=f"{name} timed out after {tool.timeout_s:.0f}s")
            except Exception as err:
                last_err = err
                if attempt <= tool.retries and is_transient(err):
                    progress(f"{name} attempt {attempt} failed ({err}); retrying")
                    await asyncio.sleep(2 ** (attempt - 1))
                    continue
                break
        return await finish(status="error", error=str(last_err) or type(last_err).__name__)
