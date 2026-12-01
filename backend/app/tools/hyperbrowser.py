"""Hyperbrowser tools: drive a real cloud browser (PRD §7).

Fine-grained actions (open / click / type / screenshot) run over Playwright CDP on a Hyperbrowser
session that stays open per conversation (closed after 5 idle minutes). `browser_task` hands a whole
multi-step job to Hyperbrowser's OpenAI CUA (computer-use agent): Gemini first rewrites the request into a precise
brief (tools/task_brief.py), CUA runs it in the conversation's browser session, and
its steps stream to the timeline. If the agent needs a detail it doesn't have, it pauses ("NEED_INPUT"), the
browser stays open, the chat asks the user, and browser_task(continue_previous=true) resumes on the same page.

Safety: purchases, bookings, payments, sign-ups, deletions and credential/payment fields need explicit
approval. Both the label the model passes and the real element text are checked.
"""

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from hyperbrowser import AsyncHyperbrowser
from hyperbrowser.models import CreateSessionParams, StartCuaTaskParams
from playwright.async_api import Browser, Page, async_playwright
from pydantic import BaseModel, Field, HttpUrl

from ..text import new_id, truncate
from .registry import AgentTool, ApprovalRequiredError, ToolContext, ToolError, ToolResult
from .task_brief import Brief, parse_need_input, render_brief, render_continuation

SENSITIVE_ACTION = re.compile(
    r"\b(?:buy|purchase|pay(?:ment)?|checkout|check out|place (?:the |my )?order|order now|book now|reserve now|"
    r"confirm (?:booking|order|payment|purchase|reservation)|complete (?:booking|purchase|order)|subscribe|delete|remove|erase|"
    r"cancel (?:account|subscription|order|booking)|transfer|send money|add (?:a )?card|sign ?up|register|unsubscribe|deactivate|close account)\b",
    re.IGNORECASE,
)
SENSITIVE_FIELD = re.compile(
    r"\b(?:password|passcode|otp|cvv|cvc|card ?number|credit ?card|debit ?card|iban|account number|ssn|aadhaar|pan number|upi pin)\b",
    re.IGNORECASE,
)

# Runs in the page: tags visible interactive elements with data-agent-ref so actions can target them by number.
SNAPSHOT_JS = """() => {
  document.querySelectorAll('[data-agent-ref]').forEach((e) => e.removeAttribute('data-agent-ref'));
  const nodes = Array.from(document.querySelectorAll('a[href],button,input:not([type=hidden]),select,textarea,[role=button],[role=link],[role=tab],[role=option],[contenteditable=true]'));
  const elements = [];
  for (const el of nodes) {
    const r = el.getBoundingClientRect(); const st = getComputedStyle(el);
    if (r.width === 0 || r.height === 0 || st.visibility === 'hidden' || st.display === 'none') continue;
    const ref = elements.length + 1;
    el.setAttribute('data-agent-ref', String(ref));
    const label = (el.innerText || el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.value || el.getAttribute('title') || el.getAttribute('name') || '').replace(/\\s+/g, ' ').trim().slice(0, 80);
    elements.push({ ref, tag: el.tagName.toLowerCase(), type: el.getAttribute('type') || undefined, label, href: (el.getAttribute('href') || '').slice(0, 120) || undefined });
    if (elements.length >= 80) break;
  }
  return { title: document.title, url: location.href, text: (document.body && document.body.innerText || '').slice(0, 8000), elements };
}"""


def _describe(snap: dict) -> str:
    els = "\n".join(
        f"[{e['ref']}] {e['tag']}{'(' + e['type'] + ')' if e.get('type') else ''} {e['label'] or '(no label)'}{' → ' + e['href'] if e.get('href') else ''}"
        for e in snap["elements"]
    )
    return f"Page: {snap['title']}\nURL: {snap['url']}\n\nVisible text:\n{truncate(snap['text'], 5000)}\n\nInteractive elements (use the [ref] number):\n{els}"


@dataclass
class BrowserSession:
    id: str
    browser: Browser
    page: Page
    live_url: str | None
    last_used: float


class HyperbrowserSessions:
    def __init__(self, client: AsyncHyperbrowser, session_options: dict, idle_s: float = 300):
        self.client, self.session_options, self.idle_s = client, session_options, idle_s
        self.sessions: dict[str, BrowserSession] = {}
        self._playwright = None
        self._sweeper: asyncio.Task | None = None

    def get(self, conversation_id: str) -> BrowserSession | None:
        return self.sessions.get(conversation_id)

    async def ensure(self, conversation_id: str, ctx: ToolContext) -> BrowserSession:
        s = self.sessions.get(conversation_id)
        if s and s.browser.is_connected():
            s.last_used = time.monotonic()
            return s
        ctx.progress("Starting Hyperbrowser session")
        detail = await self.client.sessions.create(CreateSessionParams(timeout_minutes=30, **self.session_options))
        try:
            if self._playwright is None:
                self._playwright = await async_playwright().start()
            browser = await self._playwright.chromium.connect_over_cdp(detail.ws_endpoint, timeout=30_000)
            context = browser.contexts[0] if browser.contexts else await browser.new_context()
            page = context.pages[0] if context.pages else await context.new_page()
        except Exception:
            await self.client.sessions.stop(detail.id)
            raise
        s = BrowserSession(detail.id, browser, page, detail.live_url, time.monotonic())
        self.sessions[conversation_id] = s
        ctx.progress(f"Browser session {detail.id} ready")
        if self._sweeper is None:
            self._sweeper = asyncio.create_task(self._sweep())
        return s

    async def close(self, conversation_id: str) -> bool:
        s = self.sessions.pop(conversation_id, None)
        if not s:
            return False
        for step in (s.browser.close(), self.client.sessions.stop(s.id)):
            try:
                await step
            except Exception:
                pass
        return True

    async def close_all(self) -> None:
        for key in list(self.sessions):
            await self.close(key)
        if self._sweeper:
            self._sweeper.cancel()
        if self._playwright:
            await self._playwright.stop()

    async def _sweep(self) -> None:
        while True:
            await asyncio.sleep(30)
            now = time.monotonic()
            for key, s in list(self.sessions.items()):
                if now - s.last_used > self.idle_s:
                    await self.close(key)


class OpenParams(BaseModel):
    url: HttpUrl


class EmptyParams(BaseModel):
    pass


class ClickParams(BaseModel):
    ref: int = Field(gt=0)
    label: str = Field(description="Visible label of the element, as shown in the snapshot")


class TypeParams(BaseModel):
    ref: int = Field(gt=0)
    text: str = Field(max_length=500)
    field_label: str = Field(description="Label/placeholder of the field as shown in the snapshot")
    submit: bool = False


class ScreenshotParams(BaseModel):
    full_page: bool = False


class TaskParams(BaseModel):
    task: str = Field(min_length=2, description="What the user wants done, in plain words, with every detail they gave "
                                                 "(dates, places, budget, people, preferences) and what to report back; or, "
                                                 "with continue_previous, the user's answer (e.g. \"Goa\")")
    start_url: HttpUrl | None = Field(None, description="Only if the user named a site or you already know the right page")
    max_steps: int = Field(25, ge=3, le=50)
    continue_previous: bool = Field(False, description="True when `task` is the user's answer to a question the browser agent "
                                                       "asked (needs_input): the paused task resumes in the same browser")


def _wrap(err: Exception) -> Exception:
    if isinstance(err, (ToolError, ApprovalRequiredError)):
        return err
    if "Maximum number of active sessions" in str(err):
        return ToolError("Hyperbrowser: another browser session is still open and this plan allows only one at a time. "
                         "Close it (browser_close, or wait for it to time out) and try again.")
    status = getattr(err, "status_code", None)
    transient = bool(getattr(err, "retryable", False)) or (isinstance(status, int) and (status == 429 or status >= 500))
    return ToolError(f"Hyperbrowser: {err}", transient=transient)


def _step_goal(step) -> str:
    """A one-line description of a CUA step: its text if it wrote any, else the computer actions it took."""
    if (getattr(step, "output_text", None) or "").strip():
        return step.output_text.strip()
    def as_dict(x) -> dict:
        if isinstance(x, dict):
            return x
        return x.model_dump() if hasattr(x, "model_dump") else dict(getattr(x, "__dict__", {}))

    def describe(action: dict) -> str:
        detail = action.get("text") or action.get("url") or " ".join(action.get("keys") or [])
        where = f" at ({action['x']}, {action['y']})" if not detail and "x" in action and "y" in action else ""
        return f"{action.get('type', 'action')} {detail}".strip() + where

    actions = []
    for item in map(as_dict, getattr(step, "output", None) or []):
        if item.get("type") == "computer_call":  # {"actions": [{"type": "click", "x": .., "y": ..}, ...]}
            raw = item.get("actions") or ([item["action"]] if item.get("action") else [])
            actions += [describe(as_dict(a)) for a in raw if as_dict(a).get("type") != "screenshot"]
        elif item.get("type") == "function_call":  # e.g. go_to_url {"url": ...}
            try:
                args = json.loads(item.get("arguments") or "{}")
            except ValueError:
                args = {}
            actions.append(f"{item.get('name', 'call')} {args.get('url', '')}".strip())
    return ", ".join(actions)


Planner = Callable[[str, str | None, dict, list[str]], Awaitable[Brief | None]]


def create_hyperbrowser_tools(api_key: str, screenshot_dir: Path, screenshot_url_prefix: str, task_timeout_s: float = 600,
                              planner: Planner | None = None, agent_llm: str | None = None, solve_captchas: bool = False):
    client = AsyncHyperbrowser(api_key=api_key)
    session_options = {"adblock": True, **({"solve_captchas": True} if solve_captchas else {})}
    sessions = HyperbrowserSessions(client, session_options)
    screenshot_dir.mkdir(parents=True, exist_ok=True)

    def session_data(s: BrowserSession) -> dict:
        return {"session_id": s.id, "live_url": s.live_url}

    def require(ctx: ToolContext) -> BrowserSession:
        s = sessions.get(ctx.conversation_id)
        if not s:
            raise ToolError("No browser session is open. Use browser_open first.")
        s.last_used = time.monotonic()
        return s

    async def locate(page: Page, ref: int):
        el = page.locator(f'[data-agent-ref="{ref}"]').first
        if await el.count() == 0:
            raise ToolError(f"Element [{ref}] is not on the current page. Call browser_snapshot to refresh element refs.")
        return el

    async def browser_open(p: OpenParams, ctx: ToolContext) -> ToolResult:
        try:
            s = await sessions.ensure(ctx.conversation_id, ctx)
            ctx.progress(f"Navigating to {p.url}")
            await s.page.goto(str(p.url), wait_until="domcontentloaded", timeout=60_000)
        except Exception as err:
            raise _wrap(err) from err
        try:
            await s.page.wait_for_load_state("networkidle", timeout=8_000)
        except Exception:
            pass
        snap = await s.page.evaluate(SNAPSHOT_JS)
        return ToolResult(_describe(snap), {**session_data(s), "url": snap["url"], "title": snap["title"], "elements": len(snap["elements"])}, [snap["url"]])

    async def browser_snapshot(_p: EmptyParams, ctx: ToolContext) -> ToolResult:
        s = require(ctx)
        snap = await s.page.evaluate(SNAPSHOT_JS)
        return ToolResult(_describe(snap), {**session_data(s), "url": snap["url"], "title": snap["title"]}, [snap["url"]])

    async def browser_click(p: ClickParams, ctx: ToolContext) -> ToolResult:
        s = require(ctx)
        el = await locate(s.page, p.ref)
        actual = ((await el.inner_text()) or (await el.get_attribute("aria-label")) or "").strip()
        if not ctx.approved and SENSITIVE_ACTION.search(actual):  # the model's label is only a hint
            raise ApprovalRequiredError(f"Clicking “{actual[:60]}” may purchase, submit or delete something.")
        ctx.progress(f"Clicking [{p.ref}] {actual[:60]}")
        try:
            await el.click(timeout=15_000)
        except Exception as err:
            raise _wrap(err) from err
        try:
            await s.page.wait_for_load_state("domcontentloaded", timeout=15_000)
        except Exception:
            pass
        await s.page.wait_for_timeout(800)
        snap = await s.page.evaluate(SNAPSHOT_JS)
        return ToolResult(f"Clicked [{p.ref}] {actual}.\n\n{_describe(snap)}", {**session_data(s), "clicked": actual, "url": snap["url"]}, [snap["url"]])

    async def browser_type(p: TypeParams, ctx: ToolContext) -> ToolResult:
        s = require(ctx)
        el = await locate(s.page, p.ref)
        attrs = " ".join(filter(None, [await el.get_attribute(a) for a in ("type", "name", "autocomplete", "placeholder")]))
        if not ctx.approved and (re.search(r"password|cc-", attrs) or SENSITIVE_FIELD.search(attrs)):
            raise ApprovalRequiredError(f"This field ({attrs}) looks like a credential or payment field.")
        ctx.progress(f"Typing into [{p.ref}]")
        try:
            await el.fill(p.text, timeout=15_000)
            if p.submit:
                await el.press("Enter")
        except Exception as err:
            raise _wrap(err) from err
        if p.submit:
            try:
                await s.page.wait_for_load_state("domcontentloaded", timeout=20_000)
            except Exception:
                pass
            await s.page.wait_for_timeout(1_200)
        snap = await s.page.evaluate(SNAPSHOT_JS)
        return ToolResult(f"Typed into [{p.ref}]{' and submitted' if p.submit else ''}.\n\n{_describe(snap)}", {**session_data(s), "url": snap["url"]}, [snap["url"]])

    async def browser_screenshot(p: ScreenshotParams, ctx: ToolContext) -> ToolResult:
        s = require(ctx)
        name = f"{new_id()}.jpg"
        await s.page.screenshot(path=str(screenshot_dir / name), type="jpeg", quality=60, full_page=p.full_page)
        url = f"{screenshot_url_prefix}/{name}"
        return ToolResult(f"Screenshot saved. Show it to the user with markdown: ![screenshot]({url})",
                          {**session_data(s), "screenshot_url": url, "page_url": s.page.url})

    async def browser_close(_p: EmptyParams, ctx: ToolContext) -> ToolResult:
        return ToolResult("Browser session closed." if await sessions.close(ctx.conversation_id) else "No browser session was open.")

    paused: dict[str, dict] = {}  # conversation → task waiting for the user's answer

    async def browser_task(p: TaskParams, ctx: ToolContext) -> ToolResult:
        start_url = str(p.start_url) if p.start_url else None
        waiting = paused.pop(ctx.conversation_id, None)
        brief = None
        if p.continue_previous and waiting:
            s = await sessions.ensure(ctx.conversation_id, ctx)
            same = s.id == waiting["session_id"]
            ctx.progress("Continuing the paused task with your answer" + ("" if same else " (the browser had closed, so starting it again)"))
            task = render_continuation(waiting, p.task, same, ctx.approved)
            base_task = waiting["task"]
        else:
            if planner:
                ctx.progress("Gemini is writing a step-by-step brief for the browser agent")
                brief = await planner(p.task, start_url, ctx.facts, ctx.user_words)
                # The planner reads intent in any language, so it also catches "ticket book kar do" that the regex gate misses.
                if brief and brief.needs_irreversible_action and not ctx.approved:
                    raise ApprovalRequiredError(f"This task may buy, book, pay or submit something: {brief.goal}")
                ctx.progress(f"Plan: {brief.goal} ({len(brief.steps)} steps)" if brief else "Planner unavailable; using the request as written")
            task = base_task = render_brief(brief, p.task, start_url, ctx.approved)
            s = await sessions.ensure(ctx.conversation_id, ctx)

        keep_open = False
        try:
            # The conversation's own browser. It stays open only while a job waits for the user's answer; otherwise it's
            # closed as soon as the job ends, so it doesn't use Hyperbrowser time or block the next session.
            params = StartCuaTaskParams(task=task, max_steps=p.max_steps, max_failures=3, llm=agent_llm,
                                        session_id=s.id, keep_browser_open=True)
            job = None
            try:
                job = await client.agents.cua.start(params)
                ctx.progress(f"Browser agent running, watch live: {job.live_url or s.live_url}")
                seen = 0
                while True:
                    await asyncio.sleep(3)
                    s.last_used = time.monotonic()
                    res = await client.agents.cua.get(job.job_id)
                    steps = (res.data.steps if res.data else None) or []
                    for i, step in enumerate(steps[seen:], seen + 1):
                        goal = _step_goal(step)
                        if goal:
                            ctx.progress(f"Step {i}: {truncate(goal, 140)}")
                    seen = len(steps)
                    if res.status in ("completed", "failed", "stopped"):
                        break
            except asyncio.CancelledError:  # timed out or the turn was cancelled: don't leave the agent running
                if job:
                    try:
                        await client.agents.cua.stop(job.job_id)
                    except Exception:
                        pass
                raise
            except Exception as err:
                raise _wrap(err) from err
            if res.status != "completed":
                raise ToolError(f"Browser agent {res.status} after {seen} steps: {res.error or 'no result'}. Nothing was found; tell the user it failed.")
            final = (res.data and res.data.final_result) or "The browser agent finished without a final result."
            data = {"job_id": job.job_id, "session_id": s.id, "status": res.status, "steps": seen, "live_url": job.live_url or s.live_url,
                    "brief": brief.model_dump() if brief else None, "agent_llm": agent_llm}

            need = parse_need_input(final)
            if need:
                question, progress = need
                keep_open = True
                s.last_used = time.monotonic() + 600  # paused: keep the browser ~15 min while the user answers
                paused[ctx.conversation_id] = {"task": base_task, "question": question, "progress": progress, "session_id": s.id}
                ctx.progress(f"Paused, needs your input: {question}")
                return ToolResult(
                    f"The browser agent paused and needs this from the user: {question}\n"
                    f"Progress so far: {progress or 'not stated'}\n\n"
                    "Ask the user exactly this, in one short message (this question is required even if questions are otherwise "
                    "discouraged). When they answer, call browser_task with continue_previous=true and their answer as `task`: "
                    "the same browser continues from where it stopped (it stays open for about 15 minutes).",
                    {**data, "status": "needs_input", "question": question},
                )
            return ToolResult(final, data)
        finally:
            if not keep_open:
                await asyncio.shield(asyncio.ensure_future(sessions.close(ctx.conversation_id)))
                ctx.progress("Browser closed")

    def click_reason(p: ClickParams) -> str | None:
        return f"Clicking “{p.label}” may purchase, submit or delete something." if SENSITIVE_ACTION.search(p.label) else None

    def type_reason(p: TypeParams) -> str | None:
        return f"Entering data into “{p.field_label}” (credentials or payment details)." if SENSITIVE_FIELD.search(p.field_label) else None

    def task_reason(p: TaskParams) -> str | None:
        return "This browser task may buy, book, submit or delete something." if SENSITIVE_ACTION.search(p.task) or SENSITIVE_FIELD.search(p.task) else None

    tools = [
        AgentTool("browser_open", "Open a URL in a real cloud browser (Hyperbrowser) and return the visible text plus numbered interactive "
                  "elements. Use for sites that need interaction (search forms, filters, multi-page flows) rather than just reading.",
                  "hyperbrowser", OpenParams, browser_open, timeout_s=90, retries=1),
        AgentTool("browser_snapshot", "Re-read the current browser page: visible text and refreshed element refs.",
                  "hyperbrowser", EmptyParams, browser_snapshot, timeout_s=30),
        AgentTool("browser_click", "Click an element on the current page by its [ref] number. Pass the element label you are clicking. "
                  "Purchases, bookings, payments, sign-ups and deletions require the user to approve first.",
                  "hyperbrowser", ClickParams, browser_click, timeout_s=45, approval_reason=click_reason),
        AgentTool("browser_type", "Type text into an input on the current page by [ref] number, optionally pressing Enter to submit. "
                  "Never enter passwords or payment details without explicit approval.",
                  "hyperbrowser", TypeParams, browser_type, timeout_s=45, approval_reason=type_reason),
        AgentTool("browser_screenshot", "Capture a screenshot of the current browser page so the user can see it. Returns an image URL to include in your reply.",
                  "hyperbrowser", ScreenshotParams, browser_screenshot, timeout_s=30),
        AgentTool("browser_close", "Close the browser session when browsing is finished.", "hyperbrowser", EmptyParams, browser_close, timeout_s=20),
        AgentTool("browser_task", "Do a multi-step job on real websites with an autonomous browser agent (searching with filters, "
                  "comparing options across pages, filling forms up to the final step). Pass the user's request in plain words with every "
                  "detail they gave; a planner turns it into precise browser steps. Takes 1-10 minutes. E.g. \"find 3 hotels in Ubud under "
                  "₹5000/night for 12-14 Jan 2027, report name, price, rating, link\". Must not purchase, book, pay or submit personal data "
                  "unless the user approved.",
                  "hyperbrowser", TaskParams, browser_task, timeout_s=task_timeout_s, approval_reason=task_reason),
    ]
    return tools, sessions
