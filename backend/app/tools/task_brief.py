"""Turns a user's request into a precise brief for the autonomous browser agent (Gemini writes it).

Flow: user asks for something → the chat model calls browser_task with the request in plain words →
`write_brief` asks Gemini for a structured plan (goal, start page, steps, rules, what to return) →
`render_brief` turns it into the prompt Hyperbrowser's agent runs. If Gemini fails, the plain request
is used, so a planner outage never blocks the task.

Asking mid-task: the agent can't talk to the user, so when it needs a detail it doesn't have (a destination,
which option to pick) it stops with "NEED_INPUT: <question>". The browser stays open, the chat model asks
the user, and `render_continuation` sends the answer back so the agent carries on from the same page.
"""

import json
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone

from pydantic import BaseModel, Field

from ..llm.schema import json_schema

# Always appended, so the browser agent behaves the same however the brief turns out.
BASE_RULES = [
    "Close cookie banners and pop-ups; when asked about cookies, reject non-essential ones.",
    "Where a site takes the search in its URL (Google Flights ?q=, Amazon /s?k=, Booking.com searchresults ?ss=&checkin=&checkout=), "
    "go straight to the results URL instead of filling the form field by field: it is much faster.",
    "If something doesn't work (no results, an error, a blocked page), try one sensible alternative "
    "(the site's own search, a different filter, a nearby page) before giving up.",
    "Stay focused and use as few steps as possible: don't open detail or booking pages, change settings, or "
    "re-check things the task doesn't ask for. Once you can see the answer, finish.",
    "Show prices in Indian rupees (₹) unless the task asks for another currency: add the site's currency setting to "
    "search URLs (Google Flights/Hotels &curr=INR, Booking.com &selected_currency=INR).",
    "Never invent data. Report only what you actually saw on the page, with the page URL.",
    "If the site needs a login or a CAPTCHA you cannot pass, stop and say so.",
    "If you need a detail the task doesn't give you (a destination, dates, number of people, which option to pick, a name), "
    "do not guess and do not wait: stop right away and end with a final answer that is exactly:\n"
    "NEED_INPUT: <one short question for the user>\nPROGRESS: <what you've done so far and which page you're on>",
]
NEED_INPUT = "NEED_INPUT:"
SAFETY_RULE = ("Do NOT complete any purchase, booking, payment, sign-up or deletion, and do not enter passwords or payment details. "
               "Go up to the final confirmation page if needed, then stop and report what is ready.")

SYSTEM = """You write task briefs for an autonomous web-browsing agent. The agent is literal: it does exactly what the brief
says, so be specific. Given the user's request (and details they already gave), produce:
- goal: one sentence describing the end result.
- start_url: the best website to start on (full https URL). Prefer the official or most suitable site for the request;
  use a search engine only when no site is obvious. When the site accepts the search in its URL, give the results URL
  with every known value filled in, so the agent starts on the results instead of filling forms (much faster). E.g.
    Google Flights: https://www.google.com/travel/flights?q=one%20way%20flights%20from%20DEL%20to%20GOI%20on%202026-12-20%20for%201%20adult&curr=INR
    Amazon India:   https://www.amazon.in/s?k=wireless+earbuds&rh=p_36%3A-200000   (price filter in paise)
    Booking.com:    https://www.booking.com/searchresults.html?ss=Goa&checkin=2026-12-20&checkout=2026-12-22&group_adults=2&selected_currency=INR
    Google Hotels:  https://www.google.com/travel/hotels?q=hotels%20in%20Goa%2020-22%20December%202026&curr=INR
  If an essential value is missing, give the site's home or search page instead.
- steps: 3-8 short, concrete steps (what to search, which filters to set, which values to type, what to open).
  Put every concrete value in the steps: dates in full (with year), places, budget, number of people, sizes.
- rules: 0-4 extra constraints specific to this request (e.g. "only direct flights", "prices in INR").
- output: exactly what to return and in what format (e.g. "a list of 3 options: name, price, rating, link").
- missing: details the job can't be done without that the request and known details don't give and that you
  can't safely assume (e.g. the destination of a flight search, the city of a hotel search). Leave it empty when
  everything essential is there; never list nice-to-haves.
- needs_irreversible_action: true only if the request clearly asks to buy, book, pay, sign up, submit personal
  data or delete something.
Use only details from the request and the known details. Never invent names, accounts or personal data."""


class Brief(BaseModel):
    goal: str
    start_url: str | None = None
    steps: list[str] = Field(default_factory=list)
    rules: list[str] = Field(default_factory=list)
    output: str = ""
    missing: list[str] = Field(default_factory=list)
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
    if brief.missing:  # ask early, from inside the session, instead of filling half a form first
        parts.append(f"MISSING: the request doesn't say {'; '.join(brief.missing)}. Open the start page, then stop right away "
                     f"and end with NEED_INPUT asking for it in one short question, before filling anything in.")
    parts.append("STEPS:\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(brief.steps, 1)))
    parts.append("RULES:\n" + "\n".join(f"- {r}" for r in rules))
    parts.append(f"RETURN: {brief.output or 'a short summary of what you found, with the page URLs'}")
    parts.append(f"(Original request, for reference: {request})")
    return "\n\n".join(parts)


def parse_need_input(final: str) -> tuple[str, str] | None:
    """(question, progress) if the agent stopped to ask the user something, else None."""
    if NEED_INPUT not in final:
        return None
    rest = final.split(NEED_INPUT, 1)[1]
    question, _, progress = rest.partition("PROGRESS:")
    return question.strip() or "The browser agent needs more details to continue.", progress.strip()


def render_continuation(paused: dict, answer: str, same_browser: bool, approved: bool) -> str:
    """Prompt that resumes a paused task with the user's answer."""
    where = ("You are continuing a task in this same browser. Do not start over: carry on from the page you're on."
             if same_browser else
             "The earlier browser was closed, so start this task again from the beginning, using the new information.")
    rules = [*BASE_RULES, *([] if approved else [SAFETY_RULE])]
    return "\n\n".join([
        where,
        f"THE TASK:\n{paused['task']}",
        f"YOU STOPPED TO ASK: {paused['question']}",
        f"THE USER ANSWERED: {answer}",
        *([f"YOUR PROGRESS SO FAR: {paused['progress']}"] if paused.get("progress") else []),
        "RULES:\n" + "\n".join(f"- {r}" for r in rules),
    ])

