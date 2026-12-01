"""Turns a user's request into a precise brief for the autonomous browser agent (Gemini writes it).

Flow: user asks for something → the chat model calls browser_task with the request in plain words →
`write_brief` asks Gemini for a structured plan (goal, start page, steps, rules, what to return) →
`render_brief` turns it into the prompt Hyperbrowser's agent runs. If Gemini fails, the plain request
is used, so a planner outage never blocks the task.
"""

import json
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone

from pydantic import BaseModel, Field

from ..llm.schema import json_schema

# Always appended, so the browser agent behaves the same however the brief turns out.
BASE_RULES = [
    "Close cookie banners and pop-ups; when asked about cookies, reject non-essential ones.",
    "If something doesn't work (no results, an error, a blocked page), try one sensible alternative "
    "(the site's own search, a different filter, a nearby page) before giving up.",
    "Never invent data. Report only what you actually saw on the page, with the page URL.",
    "If the site needs a login, a CAPTCHA you cannot pass, or personal details the request doesn't contain, stop and say so.",
]
SAFETY_RULE = ("Do NOT complete any purchase, booking, payment, sign-up or deletion, and do not enter passwords or payment details. "
               "Go up to the final confirmation page if needed, then stop and report what is ready.")

SYSTEM = """You write task briefs for an autonomous web-browsing agent. The agent is literal: it does exactly what the brief
says, so be specific. Given the user's request (and details they already gave), produce:
- goal: one sentence describing the end result.
- start_url: the best website to start on (full https URL). Prefer the official or most suitable site for the request;
  use a search engine only when no site is obvious.
- steps: 3-8 short, concrete steps (what to search, which filters to set, which values to type, what to open).
  Put every concrete value in the steps: dates in full (with year), places, budget, number of people, sizes.
- rules: 0-4 extra constraints specific to this request (e.g. "only direct flights", "prices in INR").
- output: exactly what to return and in what format (e.g. "a list of 3 options: name, price, rating, link").
- needs_irreversible_action: true only if the request clearly asks to buy, book, pay, sign up, submit personal
  data or delete something.
Use only details from the request and the known details. Never invent names, accounts or personal data."""


class Brief(BaseModel):
    goal: str
    start_url: str | None = None
    steps: list[str] = Field(default_factory=list)
    rules: list[str] = Field(default_factory=list)
    output: str = ""
    needs_irreversible_action: bool = False


Generate = Callable[..., Awaitable[dict]]


async def write_brief(generate: Generate, request: str, start_url: str | None = None, facts: dict | None = None,
                      now: datetime | None = None) -> Brief | None:
    """Returns None if Gemini can't produce a usable brief; the caller then runs the plain request."""
    now = now or datetime.now(timezone.utc)
    known = "\n".join(f"- {k}: {v}" for k, v in (facts or {}).items()) or "(none)"
    prompt = (f"Today is {now.strftime('%A %d %B %Y')}.\n\nUser request:\n{request}\n\n"
              f"Preferred start page: {start_url or '(choose one)'}\n\nKnown details about the user:\n{known}")
    try:
        res = await generate(system=SYSTEM, prompt=prompt, json_schema=json_schema(Brief))
        brief = Brief.model_validate(json.loads(res["text"]))
    except Exception:
        return None
    if start_url:
        brief.start_url = start_url  # an explicit page from the chat model wins
    return brief if brief.goal and brief.steps else None


def render_brief(brief: Brief | None, request: str, start_url: str | None, approved: bool) -> str:
    """The prompt the browser agent runs."""
    rules = [*(brief.rules if brief else []), *BASE_RULES, *([] if approved else [SAFETY_RULE])]
    if brief is None:
        head = (f"Start at {start_url}.\n" if start_url else "") + request
        return head + "\n\nRules:\n" + "\n".join(f"- {r}" for r in rules)
    parts = [f"GOAL: {brief.goal}"]
    if brief.start_url:
        parts.append(f"START AT: {brief.start_url}")
    parts.append("STEPS:\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(brief.steps, 1)))
    parts.append("RULES:\n" + "\n".join(f"- {r}" for r in rules))
    parts.append(f"RETURN: {brief.output or 'a short summary of what you found, with the page URLs'}")
    parts.append(f"(Original request, for reference: {request})")
    return "\n\n".join(parts)
