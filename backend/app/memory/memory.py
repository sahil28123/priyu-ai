"""Long-term memory (PRD §10): after each reply, a cheap model extracts facts the user gave, the current
task and unresolved issues, and folds messages leaving the recent window into a rolling summary."""

import json
import re

from pydantic import BaseModel, Field, ValidationError

from ..llm.schema import json_schema
from ..text import now_iso, truncate


class Fact(BaseModel):
    key: str = Field(description="short snake_case slug, e.g. budget_per_night")
    value: str


class MemoryUpdate(BaseModel):
    summary: str = Field(description="Updated rolling summary of the conversation before the recent window. Under 250 words.")
    new_facts: list[Fact] = Field(description="Lasting facts about the user stated in the latest exchange, not already known")
    current_task: str | None = Field(description="What the user currently wants done, with its specific details, or null")
    unresolved_issues: list[str] = Field(description="Problems the user raised that are still unresolved, as short phrases. Empty if none.")


SYSTEM = """You maintain the memory of an assistant's single long-running conversation with a user.
Return JSON only. Be faithful: record only what the user actually said; never invent facts.
- summary: fold the "messages leaving the window" into the existing summary. Keep decisions, results found, user preferences and open threads. If there is nothing to fold, return the existing summary unchanged.
- new_facts: lasting facts about the user from the latest exchange that will still matter for future requests: name, home city, language, family/travel companions, general preferences ("prefers nonstop flights", "vegetarian"). Do NOT store details of one search or booking (that trip's destination or dates, one hotel's name, one product's budget): those belong in current_task, and storing them as facts makes the assistant reuse them for unrelated requests. Reuse an existing key when updating a value.
- current_task: the task in progress after the latest exchange, with the specific details the user gave for it (e.g. "cheapest flight Goa → Delhi on 24 Dec 2026, 1 adult"); null when done or none. A new, different request replaces it.
- unresolved_issues: the complete current list. Drop issues the latest exchange resolved."""


def _render(messages: list[dict]) -> str:
    return "\n".join(f"{m['role'].upper()}: {truncate(m['content'], 1500)}" for m in messages if m["role"] != "tool")


class MemoryManager:
    def __init__(self, provider, model: callable, fallback_models: list[str]):
        self.provider = provider
        self.model = model  # callable so dashboard setting changes apply immediately
        self.fallback_models = fallback_models

    async def update(self, summary: str | None, state: dict, leaving_window: list[dict], latest_exchange: list[dict]) -> dict:
        """Returns {summary, facts, current_task, unresolved_issues, usage, model, added_facts}."""
        known = state.get("previously_provided_info") or {}
        prompt = "\n\n".join([
            f"EXISTING SUMMARY:\n{summary or '(none)'}",
            "KNOWN FACTS:\n" + ("\n".join(f"{k}: {v}" for k, v in known.items()) or "(none)"),
            f"CURRENT TASK: {state.get('current_task') or '(none)'}",
            "UNRESOLVED ISSUES:\n" + ("\n".join(f"- {i['description']}" for i in state.get("unresolved_issues") or []) or "(none)"),
            "MESSAGES LEAVING THE WINDOW:\n" + (_render(leaving_window) if leaving_window else "(none)"),
            f"LATEST EXCHANGE:\n{_render(latest_exchange)}",
        ])
        res = await self.provider.generate(model=self.model(), system=SYSTEM, prompt=prompt,
                                           fallback_models=self.fallback_models, json_schema=json_schema(MemoryUpdate))
        try:
            data = MemoryUpdate.model_validate_json(res["text"])
        except ValidationError as err:
            raise ValueError(f"memory model returned invalid JSON: {err.errors()[:2]}") from err

        facts, added = dict(known), []
        for f in data.new_facts:
            key = re.sub(r"[^a-z0-9_]+", "_", f.key.strip().lower())[:48]
            value = f.value.strip()
            if not key or not value:
                continue
            if facts.get(key) != value:
                added.append(key)
            facts[key] = value

        previous = {i["description"].lower(): i for i in state.get("unresolved_issues") or []}
        unresolved = [
            previous.get(d.strip().lower(), {"description": d.strip(), "first_seen_at": now_iso()})
            for d in data.unresolved_issues[:10]
            if d.strip()
        ]
        return {
            "summary": data.summary.strip() or summary,
            "facts": facts,
            "current_task": (data.current_task or "").strip() or None,
            "unresolved_issues": unresolved,
            "usage": res["usage"],
            "model": res["model"],
            "added_facts": added,
        }

    async def handover_summary(self, messages: list[dict], state: dict, summary: str | None) -> str:
        """Short problem statement for the human operator taking over."""
        prompt = "\n\n".join(filter(None, [
            f"EARLIER SUMMARY:\n{summary}" if summary else "",
            f"FACTS: {json.dumps(state.get('previously_provided_info') or {}, ensure_ascii=False)}",
            "FAILED ACTIONS: " + ("; ".join(f"{f['tool']}: {f['error']}" for f in state.get("failed_actions") or []) or "none"),
            f"FRUSTRATION: {state.get('frustration_score', 0)}/100",
            f"RECENT MESSAGES:\n{_render(messages)}",
        ]))
        res = await self.provider.generate(
            model=self.model(), fallback_models=self.fallback_models, prompt=prompt,
            system='Write a handover note for a human support agent taking over this conversation. Plain text, under 150 words, '
                   'with three labelled parts: "Problem", "What was tried", "User state". Be factual.',
        )
        return res["text"].strip()
