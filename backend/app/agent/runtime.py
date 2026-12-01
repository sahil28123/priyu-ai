"""The agent runtime: the whole turn pipeline lives here (start reading at `_process_user_message`).

    user message → saved → sentiment → frustration score → behaviour mode/policy
                 → prompt (policy, facts, task, failed actions, summary, recent window)
                 → Gemini + tools loop (streamed to the UI) → saved → memory update

It is interface-independent: HTTP routes (or a future WhatsApp/Telegram adapter) call these
methods, and everything observable is published on the EventBus.
"""

import asyncio
import logging
import time

from pydantic import BaseModel, Field

from ..behaviour.controller import policy_for, transition
from ..context.prompt import RECENT_WINDOW, build_context
from ..defaults import add_usage, default_settings, empty_usage, estimate_cost
from ..sentiment.frustration import analyze_frustration
from ..storage.repository import initial_state
from ..text import new_id, now_iso, truncate
from ..tools.registry import AgentTool, ToolContext, ToolResult, record_outcome

log = logging.getLogger("agent")

TOOL_PROVIDER_LABEL = {"firecrawl": "Firecrawl", "hyperbrowser": "Hyperbrowser", "agent": "Agent"}


class HandoverParams(BaseModel):
    reason: str = Field(description="One sentence: why the user wants or needs a human")
PERSIST_EVERY_S = 1.2  # partial replies are saved this often, so a crash loses almost nothing
TOOL_OUTPUT_CHARS = 20_000
HANDOVER_REPLY = (
    "I'm bringing in a human teammate to help you from here. I've passed along a summary of everything so far, "
    "so you won't need to repeat yourself."
)


class HttpError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class AgentRuntime:
    def __init__(self, *, store, bus, classifier, emotion, registry, provider, memory, fallback_models: list[str],
                 model_overrides: dict | None = None, on_reset=None):
        self.store, self.bus, self.classifier, self.emotion, self.registry = store, bus, classifier, emotion, registry
        self.provider, self.memory = provider, memory
        self.fallback_models = fallback_models
        self._user_words: list[str] = []  # the user's latest messages, so tools can check what was actually said
        self.model_overrides = model_overrides or {}
        self.on_reset = on_reset
        self.conversation: dict = {}
        self.settings: dict = {}
        self.status = "idle"
        self.active_tool: str | None = None
        self.last_metrics: dict | None = None
        self._lock = asyncio.Lock()  # turns run one at a time so state updates never interleave
        self._tasks: set[asyncio.Task] = set()
        self._turn_task: asyncio.Task | None = None
        self._current_message_id: str | None = None
        self._started_tools: set[str] = set()
        self._handover_reason: str | None = None
        registry.on_start = self._on_tool_start
        registry.on_finish = self._on_tool_finish
        # The LLM calls this when the user wants a person; the takeover itself is deterministic code.
        registry.register(AgentTool(
            "handover_to_human",
            "Hand the conversation to a human teammate. Call this when the user asks to talk to a real person / customer care / "
            "a manager, or confirms they want one. After calling it, tell the user in one short sentence that a human will take over.",
            "agent", HandoverParams, self._handover_tool, timeout_s=10,
        ))

    async def _handover_tool(self, params: HandoverParams, _ctx: ToolContext) -> ToolResult:
        self._handover_reason = params.reason
        return ToolResult("Handover started. A human teammate will take over this conversation; autonomous replies stop after this message.")

    @property
    def conversation_id(self) -> str:
        return self.conversation["id"]

    async def init(self) -> None:
        self.conversation = await self.store.get_or_create_primary_conversation()
        stored = await self.store.get_settings()
        defaults = default_settings()
        if stored:
            self.settings = {**defaults, **stored, "model_pricing": {**defaults["model_pricing"], **(stored.get("model_pricing") or {})}}
        else:
            self.settings = await self.store.save_settings({
                **defaults,
                "llm_model": self.model_overrides.get("llm") or defaults["llm_model"],
                "memory_model": self.model_overrides.get("memory") or defaults["memory_model"],
                "id": new_id(),
            })
        if not await self.store.get_state(self.conversation_id):
            await self.store.save_state(initial_state(self.conversation_id))
        await self._recover_interrupted_replies()
        metrics = [e for e in await self.store.list_agent_events(self.conversation_id, 200) if e["type"] == "llm.metrics"]
        self.last_metrics = metrics[-1]["data"] if metrics else None

    async def _recover_interrupted_replies(self) -> None:
        """Replies left mid-stream by a crash or restart are marked interrupted; their partial text is kept."""
        for m in await self.store.list_messages(self.conversation_id, 30):
            if m["role"] == "assistant" and (m.get("metadata") or {}).get("status") == "streaming":
                await self.store.update_message(m["id"], {
                    "content": m["content"] or "_This reply was interrupted by a server restart._",
                    "metadata": {**m["metadata"], "status": "interrupted", "error": "server restarted during generation"},
                })

    async def get_state(self) -> dict:
        return await self.store.get_state(self.conversation_id) or initial_state(self.conversation_id)

    async def _save_state(self, state: dict, label: str | None = None) -> None:
        await self.store.save_state(state)
        self.bus.emit("state.updated", state, label=label)

    def _set_status(self, status: str, active_tool: str | None = None) -> None:
        self.status, self.active_tool = status, active_tool
        self.bus.emit("agent.status", {"status": status, "active_tool": active_tool})

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    # ------------------------------------------------------------------ user input

    async def submit_user_message(self, text: str, client_message_id: str) -> tuple[dict, bool]:
        """Saves the message and queues the turn. Returns (message, duplicate)."""
        existing = await self.store.find_message_by_client_id(self.conversation_id, client_message_id)
        if existing:
            return existing, True
        try:
            message = await self.store.insert_message({
                "conversation_id": self.conversation_id, "role": "user", "content": text, "metadata": {},
                "client_message_id": client_message_id,
            })
        except Exception:
            # unique index on client_message_id: a concurrent retry got there first
            raced = await self.store.find_message_by_client_id(self.conversation_id, client_message_id)
            if raced:
                return raced, True
            raise
        self.bus.emit("message.created", message, label="User message received")
        self._spawn(self._run_turn(message))
        return message, False

    async def _run_turn(self, message: dict) -> None:
        async with self._lock:
            self._turn_task = asyncio.current_task()
            try:
                await self._process_user_message(message)
            except asyncio.CancelledError:
                self._set_status("idle")
            except Exception as err:
                self._fail(err, "turn failed")
            finally:
                self._turn_task = None

    async def _process_user_message(self, message: dict) -> None:
        self._set_status("analyzing")
        state = await self.get_state()

        # 1. Sentiment + emotions (two local models, run in parallel) → frustration
        sentiment, emotions = await asyncio.gather(self.classifier.classify(message["content"]), self.emotion.classify(message["content"]))
        recent = await self.store.list_messages(self.conversation_id, 14)
        previous_user = [m for m in recent if m["role"] == "user" and m["id"] != message["id"]]
        self._user_words = [m["content"] for m in previous_user[-3:]] + [message["content"]]
        last_user_at = previous_user[-1]["created_at"] if previous_user else None
        tools = await self.store.list_tool_executions(self.conversation_id, 20)
        failed_since_last = sum(1 for t in tools if t["status"] in ("error", "timeout") and (not last_user_at or t["created_at"] > last_user_at))
        analysis = analyze_frustration(
            message["content"], sentiment, emotions, state["frustration_score"], state["urgency_score"],
            [m["content"] for m in previous_user], failed_since_last, len(state["unresolved_issues"]),
            self.settings["behaviour_thresholds"],
        )
        await self._record_sentiment(message["id"], sentiment, emotions, analysis)

        # 2. Behaviour controller
        policy = await self._apply_behaviour(state, analysis)

        # 3. Human takeover short-circuits autonomous handling
        if policy["human_takeover"]:
            await self._handle_takeover(await self.get_state(), policy)
            return

        await self._run_assistant_turn(policy)
        await self._update_memory(message)

    async def _record_sentiment(self, message_id: str, sentiment: dict, emotions: dict, analysis: dict) -> None:
        record = await self.store.insert_sentiment_event({
            "conversation_id": self.conversation_id, "message_id": message_id, "sentiment": analysis["sentiment"],
            "frustration_score": analysis["frustration_score"], "urgency_score": analysis["urgency_score"],
            "confidence": analysis["confidence"], "escalation_intent": analysis["escalation_intent"],
            "human_requested": analysis["human_requested"], "details": {**analysis, "classifier": sentiment, "emotion_model": emotions},
        })
        found = ", ".join(analysis["detected_emotions"]) or "no emotion signals"
        self.bus.emit(
            "sentiment.analyzed", record,
            label=f"Sentiment + emotion inference completed: {analysis['sentiment']}, {found} "
                  f"({sentiment['latencyMs']:.0f}ms + {emotions['latencyMs']:.0f}ms), frustration {analysis['frustration_score']}",
            level="warn" if sentiment["source"] == "fallback" or emotions["source"] != "onnx" else None,
            duration_ms=max(sentiment["latencyMs"], emotions["latencyMs"]),
        )

    async def _apply_behaviour(self, state: dict, analysis: dict) -> dict:
        r = transition(state["current_mode"], state["messages_in_mode"], state["human_takeover"], analysis, self.settings["behaviour_thresholds"])
        policy = {**r["policy"], "max_tool_steps": min(r["policy"]["max_tool_steps"], self.settings["tool_configuration"]["max_tool_steps"])}
        nxt = {
            **state,
            "frustration_score": analysis["frustration_score"], "urgency_score": analysis["urgency_score"],
            "current_mode": r["mode"], "messages_in_mode": r["messages_in_mode"], "human_takeover": r["mode"] == "human_takeover",
        }
        had_pending = any(p["status"] == "pending" for p in state["pending_actions"])
        if r["reassess_pending_actions"]:  # entering angry/takeover cancels queued approvals (PRD §9.1)
            nxt["pending_actions"] = [{**p, "status": "cancelled", "resolved_at": now_iso()} if p["status"] == "pending" else p
                                      for p in state["pending_actions"]]
        await self._save_state(nxt, "Conversation state updated")

        if r["changed"]:
            record = await self.store.insert_behaviour_event({
                "conversation_id": self.conversation_id, "previous_mode": r["previous"], "new_mode": r["mode"],
                "reason": r["reason"], "policy": policy,
            })
            self.bus.emit("behaviour.changed", record, label=f"Behaviour mode {r['previous']} → {r['mode']}: {r['reason']}",
                          level=None if r["mode"] in ("normal", "concerned") else "warn")
            if r["mode"] == "human_takeover":
                await self.store.update_conversation(self.conversation_id, {"status": "human_takeover"})
            if r["reassess_pending_actions"] and had_pending:
                self.bus.emit("approval.resolved", {"cancelled": True}, label="Pending autonomous actions cancelled after escalation", level="warn")
        self.bus.emit("behaviour.policy", {"policy": policy, "mode": r["mode"], "reason": r["reason"]}, label=f"Behaviour policy generated ({r['mode']})")
        return policy

    async def _start_requested_handover(self) -> None:
        """Deterministic takeover after the LLM called handover_to_human (its reply already told the user)."""
        reason, self._handover_reason = self._handover_reason, None
        state = await self.get_state()
        if state["human_takeover"]:
            return
        summary = f"Requested handover: {reason}"
        if self.memory:
            try:
                recent = await self.store.list_messages(self.conversation_id, RECENT_WINDOW)
                summary = await self.memory.handover_summary(recent, state, self.conversation.get("summary"))
            except Exception as err:
                summary = f"{summary} (summary generation failed: {err})"
        previous = state["current_mode"]
        await self._save_state({**state, "human_takeover": True, "current_mode": "human_takeover", "messages_in_mode": 0,
                                "handover_summary": summary}, "Handover summary prepared")
        await self.store.update_conversation(self.conversation_id, {"status": "human_takeover"})
        record = await self.store.insert_behaviour_event({"conversation_id": self.conversation_id, "previous_mode": previous,
                                                          "new_mode": "human_takeover", "reason": f"user asked for a human: {reason}",
                                                          "policy": policy_for("human_takeover")})
        self.bus.emit("behaviour.changed", record, label=f"Behaviour mode {previous} → human_takeover: user asked for a human", level="warn")
        self._set_status("handover")

    async def _handle_takeover(self, state: dict, policy: dict) -> None:
        self._set_status("handover")
        if state.get("handover_summary"):
            self.bus.emit("agent.status", {"status": "handover"}, label="Message stored for human operator (autonomous replies paused)")
            return
        summary = "Summary unavailable (LLM not configured)."
        if self.memory:
            try:
                recent = await self.store.list_messages(self.conversation_id, RECENT_WINDOW)
                summary = await self.memory.handover_summary(recent, state, self.conversation.get("summary"))
            except Exception as err:
                summary = f"Summary generation failed: {err}"
        await self._save_state({**state, "handover_summary": summary}, "Handover summary prepared")
        reply = await self.store.insert_message({
            "conversation_id": self.conversation_id, "role": "assistant", "content": HANDOVER_REPLY,
            "metadata": {"status": "complete", "kind": "handover", "mode": policy["mode"]},
        })
        self.bus.emit("message.created", reply, label="Human takeover: handover message delivered", level="warn")

    # -------------------------------------------------------------- assistant turn

    async def _run_assistant_turn(self, policy: dict) -> None:
        if not self.provider:
            msg = await self.store.insert_message({
                "conversation_id": self.conversation_id, "role": "assistant",
                "content": "The language model is not configured. Set `GEMINI_API_KEY` in `.env` and restart the server.",
                "metadata": {"status": "error", "kind": "notice"},
            })
            self.bus.emit("message.created", msg, label="LLM not configured", level="error")
            self._set_status("error")
            return

        self._set_status("planning")
        state = await self.get_state()
        recent = await self.store.list_messages(self.conversation_id, RECENT_WINDOW)
        tc = self.settings["tool_configuration"]
        enabled = {"firecrawl": tc["firecrawl"]["enabled"], "hyperbrowser": tc["hyperbrowser"]["enabled"]}
        specs = self.registry.specs(lambda t: policy["max_tool_steps"] > 0 and enabled.get(t.provider, True))
        ctx = build_context(policy, state, self.conversation.get("summary"), recent, [s["name"] for s in specs])
        stats = ctx["stats"]
        self.bus.emit("agent.status", {"status": "planning", "context": stats, "tools": [s["name"] for s in specs]},
                      label=f"Agent planning started ({stats['history_messages']} recent messages, {stats['facts']} known facts, {len(specs)} tools)")

        model = self.settings["llm_model"]
        message = await self.store.insert_message({
            "conversation_id": self.conversation_id, "role": "assistant", "content": "",
            "metadata": {"status": "streaming", "mode": policy["mode"], "model": model},
        })
        self._current_message_id = message["id"]
        self.bus.emit("message.created", message)

        started = time.perf_counter()
        ttft: float | None = None
        text = ""
        usage = empty_usage()
        cost: float | None = 0.0
        served = model
        llm_calls = 0
        summaries: list[dict] = []
        sources: list[str] = []
        approval: dict | None = None
        last_persist = 0.0
        working = state

        async def persist(force: bool = False) -> None:
            nonlocal last_persist
            now = time.monotonic()
            if not force and now - last_persist < PERSIST_EVERY_S:
                return
            last_persist = now
            try:
                await self.store.update_message(message["id"], {"content": text, "metadata": {**message["metadata"], "status": "streaming", "tool_calls": summaries}})
            except Exception as err:
                log.warning("partial persist failed: %s", err)

        async def on_text(delta: str) -> None:
            nonlocal text, ttft
            if ttft is None:
                ttft = (time.perf_counter() - started) * 1000
            text += delta
            self.bus.emit("message.delta", {"id": message["id"], "delta": delta})
            await persist()

        try:
            turn = self.provider.start_turn(
                model=model, system=ctx["system"], history=ctx["history"], tools=specs,
                thinking_level=self.settings["thinking_level"], fallback_models=self.fallback_models,
                on_notice=lambda note: self.bus.emit("llm.started", {"model": model, "notice": note}, label=note, level="warn"),
            )
            step = 0
            while True:
                self._set_status("generating")
                step_started = time.perf_counter()
                self.bus.emit("llm.started", {"model": served, "step": step},
                              label=f"LLM generation started ({served}{f', step {step + 1}' if step else ''})")
                if text and not text.endswith("\n"):
                    await on_text("\n\n")
                result = await turn.step(on_text)
                llm_calls += 1
                usage = add_usage(usage, result["usage"])
                served = result["model"]
                step_cost = estimate_cost(self.settings["model_pricing"], served, result["usage"])
                cost = None if cost is None or step_cost is None else cost + step_cost
                self.bus.emit("llm.metrics", {"partial": True, "step": step, "usage": result["usage"], "finish_reason": result["finish_reason"]},
                              duration_ms=(time.perf_counter() - step_started) * 1000)

                if result["blocked_reason"]:
                    text += ("\n\n" if text else "") + f"_I couldn't complete that response ({result['blocked_reason'].lower()})._"
                    break
                calls = result["tool_calls"]
                if not calls:
                    break

                self._set_status("tool", calls[0]["name"])
                if step >= policy["max_tool_steps"]:  # budget exhausted: tell the model to answer with what it has
                    turn.add_tool_results([{"call": c, "output": "Tool budget for this reply is exhausted. Do not call more tools; answer with what you have.",
                                            "is_error": True} for c in calls])
                    if step > policy["max_tool_steps"]:
                        break
                    step += 1
                    continue

                outcomes = await asyncio.gather(*(self._run_tool(c["name"], c["args"], policy, working) for c in calls))
                for o in outcomes:
                    working = {**working, "failed_actions": record_outcome(working["failed_actions"], o)}
                    summaries.append({"execution_id": o["execution_id"], "tool": o["tool"], "status": o["status"],
                                      "duration_ms": o["duration_ms"], "summary": o["error"] or o["approval_reason"]})
                    if o["result"]:
                        sources += [s for s in o["result"].sources if s not in sources]
                    if o["status"] == "approval_required":
                        action = {"id": new_id(), "tool": o["tool"], "input": o["input"], "reason": o["approval_reason"] or "Sensitive action",
                                  "status": "pending", "message_id": message["id"], "created_at": now_iso()}
                        working = {**working, "pending_actions": (working["pending_actions"] + [action])[-20:]}
                        approval = {"action_id": action["id"], "tool": action["tool"], "reason": action["reason"], "status": "pending"}
                        self.bus.emit("approval.requested", action, label=f"Approval required: {action['tool']}: {action['reason']}", level="warn")
                await self._save_state(working)
                await persist(force=True)
                turn.add_tool_results([self._tool_result_for_llm(c, o) for c, o in zip(calls, outcomes)])
                step += 1

            if not text.strip():
                text = "Sorry, I wasn't able to put together a reply. Could you try rephrasing?"
            metrics = {
                "provider": self.provider.id, "model": served, "usage": usage,
                "estimated_cost_usd": None if cost is None else round(cost, 6),
                "time_to_first_token_ms": None if ttft is None else round(ttft),
                "total_duration_ms": round((time.perf_counter() - started) * 1000),
                "llm_calls": llm_calls, "tool_calls": len(summaries),
            }
            self.last_metrics = metrics
            final_meta = {**message["metadata"], "model": served, "status": "complete", "tool_calls": summaries,
                          "sources": sources[:12], "usage": usage, "approval": approval, "metrics": metrics}
            await self.store.update_message(message["id"], {"content": text, "metadata": final_meta})
            self.bus.emit("message.updated", {**message, "content": text, "metadata": final_meta})
            cost_txt = f", ${metrics['estimated_cost_usd']:.5f}" if metrics["estimated_cost_usd"] is not None else ""
            self.bus.emit("llm.metrics", metrics, duration_ms=metrics["total_duration_ms"],
                          label=f"Response completed: {usage['input_tokens']} in / {usage['output_tokens'] + usage['thinking_tokens']} out tokens{cost_txt}")
            self._set_status("idle")
            if self._handover_reason:
                await self._start_requested_handover()
        except BaseException as err:
            cancelled = isinstance(err, asyncio.CancelledError)
            meta = {**message["metadata"], "status": "interrupted" if cancelled else "error", "tool_calls": summaries, "error": str(err) or type(err).__name__}
            content = text or ("_Reply cancelled._" if cancelled else "_Something went wrong while generating this reply. Please try again._")
            try:
                await asyncio.shield(self.store.update_message(message["id"], {"content": content, "metadata": meta}))
            except Exception:
                pass
            self.bus.emit("message.updated", {**message, "content": content, "metadata": meta})
            raise
        finally:
            self._current_message_id = None

    @staticmethod
    def _tool_result_for_llm(call: dict, o: dict) -> dict:
        if o["status"] in ("success", "cached"):
            return {"call": call, "output": truncate(o["result"].content, TOOL_OUTPUT_CHARS)}
        if o["status"] == "approval_required":
            return {"call": call, "is_error": True, "output": (
                f"approval_required: {o['approval_reason']}. The action has NOT been performed. It is queued and the user can approve it "
                "with the button shown in the chat. Tell the user briefly.")}
        return {"call": call, "is_error": True, "output": f"{o['status']}: {o['error']}"}

    async def _run_tool(self, name: str, args: dict, policy: dict, state: dict, approved: bool = False) -> dict:
        return await self.registry.execute(
            name, args, conversation_id=self.conversation_id, allow_autonomous=policy["allow_autonomous_tools"],
            failed_actions=state["failed_actions"], approved=approved, facts=state.get("previously_provided_info") or {},
            user_words=self._user_words,
            progress=lambda note: self.bus.emit("tool.progress", {"tool": name, "note": note}, label=note),
        )

    async def _on_tool_start(self, o: dict) -> None:
        self._started_tools.add(o["execution_id"])
        self.active_tool = o["tool"]
        try:
            await self.store.insert_tool_execution({
                "id": o["execution_id"], "conversation_id": self.conversation_id, "message_id": self._current_message_id,
                "tool_name": o["tool"], "input": o["input"], "output": None, "status": "running", "execution_duration_ms": None, "error": None,
            })
        except Exception as err:
            log.warning("tool record insert failed: %s", err)
        self.bus.emit("tool.started", {"execution_id": o["execution_id"], "tool": o["tool"], "provider": o["provider"], "input": o["input"]},
                      label=f"{TOOL_PROVIDER_LABEL.get(o['provider'], o['provider'])} invoked: {o['tool']}")

    async def _on_tool_finish(self, o: dict) -> None:
        r = o["result"]
        output = {"data": r.data, "sources": r.sources, "preview": truncate(r.content, 2000)} if r else None
        patch = {"output": output, "status": o["status"], "execution_duration_ms": o["duration_ms"], "error": o["error"] or o["approval_reason"]}
        try:
            if o["execution_id"] in self._started_tools:
                self._started_tools.discard(o["execution_id"])
                await self.store.update_tool_execution(o["execution_id"], patch)
            else:
                await self.store.insert_tool_execution({"id": o["execution_id"], "conversation_id": self.conversation_id,
                                                        "message_id": self._current_message_id, "tool_name": o["tool"], "input": o["input"], **patch})
        except Exception as err:
            log.warning("tool record update failed: %s", err)
        self.active_tool = None
        verb = {"success": "completed", "cached": "served from cache", "error": "failed", "timeout": "timed out", "blocked": "blocked",
                "approval_required": "awaiting approval"}.get(o["status"], o["status"])
        level = None if o["status"] in ("success", "cached") else "warn" if o["status"] == "approval_required" else "error"
        err_txt = f" ({truncate(o['error'], 120)})" if o["error"] else ""
        self.bus.emit("tool.finished", {"execution_id": o["execution_id"], "tool": o["tool"], "provider": o["provider"], "status": o["status"],
                                        "error": o["error"], "output": output, "attempts": o["attempts"]},
                      label=f"{TOOL_PROVIDER_LABEL.get(o['provider'], o['provider'])} {verb}: {o['tool']}{err_txt}", level=level, duration_ms=o["duration_ms"])

    # -------------------------------------------------------------------- memory

    async def _update_memory(self, trigger: dict) -> None:
        if not self.memory:
            return
        started = time.perf_counter()
        try:
            state = await self.get_state()
            msgs = await self.store.list_messages_since(self.conversation_id, self.conversation.get("summarized_until"), 200)
            leaving = msgs[: max(0, len(msgs) - RECENT_WINDOW)]
            latest = [m for m in msgs if m["created_at"] >= trigger["created_at"]]
            res = await self.memory.update(self.conversation.get("summary"), state, leaving, latest)
            if leaving:
                until = leaving[-1]["created_at"]
                await self.store.update_conversation(self.conversation_id, {"summary": res["summary"], "summarized_until": until})
                self.conversation = {**self.conversation, "summary": res["summary"], "summarized_until": until}
            fresh = await self.get_state()
            await self._save_state({**fresh, "previously_provided_info": res["facts"], "current_task": res["current_task"],
                                    "unresolved_issues": res["unresolved_issues"]})
            cost = estimate_cost(self.settings["model_pricing"], res["model"], res["usage"])
            folded = f", {len(leaving)} messages summarised" if leaving else ""
            self.bus.emit("memory.updated", {"added_facts": res["added_facts"], "folded": len(leaving), "usage": res["usage"], "cost_usd": cost},
                          label=f"Memory updated ({len(res['added_facts'])} new facts{folded})", duration_ms=(time.perf_counter() - started) * 1000)
        except Exception as err:
            self.bus.emit("error", {"scope": "memory", "error": str(err)}, label=f"Memory update failed: {err}", level="warn")

    # ------------------------------------------------------------------ approvals

    async def resolve_approval(self, action_id: str, approve: bool) -> dict:
        async with self._lock:
            state = await self.get_state()
            action = next((p for p in state["pending_actions"] if p["id"] == action_id), None)
            if not action:
                raise HttpError(404, "Unknown action")
            if action["status"] != "pending":
                raise HttpError(409, f"Action is already {action['status']}")
            if state["human_takeover"]:
                raise HttpError(409, "Conversation is in human takeover")

            async def set_status(status: str) -> dict:
                s = await self.get_state()
                updated = {**action, "status": status, "resolved_at": now_iso()}
                await self._save_state({**s, "pending_actions": [updated if p["id"] == action_id else p for p in s["pending_actions"]]})
                if action.get("message_id"):
                    await self._mark_approval(action["message_id"], status)
                self.bus.emit("approval.resolved", updated, label=f"Action {action['tool']} {status}")
                return updated

            policy = policy_for(state["current_mode"], self.settings["tool_configuration"]["max_tool_steps"])
            if not approve:
                updated = await set_status("rejected")
                await self._insert_system_note(f"The user declined the pending action ({action['tool']}: {action['reason']}). It was not performed.")
                await self._run_assistant_turn(policy)
                return updated

            await set_status("approved")
            self._set_status("tool", action["tool"])
            outcome = await self._run_tool(action["tool"], action["input"], policy, state, approved=True)
            s = await self.get_state()
            await self.store.save_state({**s, "failed_actions": record_outcome(s["failed_actions"], outcome)})
            ok = outcome["status"] in ("success", "cached")
            updated = await set_status("executed" if ok else "failed")
            await self._insert_system_note(
                f"The user approved {action['tool']} and it was executed. Result:\n{truncate(outcome['result'].content, 6000)}" if ok
                else f"The user approved {action['tool']}, but it failed: {outcome['error']}"
            )
            await self._run_assistant_turn(policy)
            return updated

    async def _mark_approval(self, message_id: str, status: str) -> None:
        msg = next((m for m in await self.store.list_messages(self.conversation_id, 60) if m["id"] == message_id), None)
        if not msg or not (msg.get("metadata") or {}).get("approval"):
            return
        metadata = {**msg["metadata"], "approval": {**msg["metadata"]["approval"], "status": status}}
        await self.store.update_message(message_id, {"metadata": metadata})
        self.bus.emit("message.updated", {**msg, "metadata": metadata})

    async def _insert_system_note(self, content: str) -> None:
        note = await self.store.insert_message({"conversation_id": self.conversation_id, "role": "system", "content": content,
                                                "metadata": {"kind": "approval_result"}})
        self.bus.emit("message.created", note)

    # ---------------------------------------------------------- operator / developer

    async def resume_from_takeover(self) -> dict:
        """Operator hands control back to the agent after a human takeover."""
        async with self._lock:
            state = await self.get_state()
            if not state["human_takeover"]:
                return state
            t = self.settings["behaviour_thresholds"]
            nxt = {**state, "human_takeover": False, "handover_summary": None, "current_mode": "concerned", "messages_in_mode": 0,
                   "frustration_score": min(state["frustration_score"], t["frustrated"] - 1)}
            await self._save_state(nxt, "Operator resumed autonomous handling")
            await self.store.update_conversation(self.conversation_id, {"status": "active"})
            record = await self.store.insert_behaviour_event({"conversation_id": self.conversation_id, "previous_mode": "human_takeover",
                                                              "new_mode": "concerned", "reason": "operator resumed the agent", "policy": policy_for("concerned")})
            self.bus.emit("behaviour.changed", record, label="Behaviour mode human_takeover → concerned: operator resumed the agent")
            self._set_status("idle")
            return nxt

    async def clear_conversation(self) -> None:
        if self._turn_task:
            self._turn_task.cancel()
        async with self._lock:
            await self.store.clear_conversation(self.conversation_id)
            await self.store.save_state(initial_state(self.conversation_id))
            self.conversation = {**self.conversation, "summary": None, "summarized_until": None, "status": "active"}
            self.registry.clear_cache()
            self.last_metrics = None
            if self.on_reset:
                try:
                    await self.on_reset(self.conversation_id)
                except Exception:
                    pass
            self.bus.emit("conversation.cleared", {"conversation_id": self.conversation_id}, label="Conversation cleared (developer reset)")
            self._set_status("idle")

    async def update_settings(self, patch: dict) -> dict:
        self.settings = await self.store.save_settings({**self.settings, **patch, "id": self.settings["id"]})
        self.bus.emit("settings.updated", self.settings, label="Agent settings updated")
        return self.settings

    def _fail(self, err: BaseException, scope: str) -> None:
        log.exception("%s: %s", scope, err)
        self._set_status("error")
        self.bus.emit("error", {"scope": scope, "error": str(err)}, label=f"Error: {err}", level="error")
