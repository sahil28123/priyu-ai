"""Builds what the LLM sees: system prompt (policy, facts, task, failed actions, summary) + recent window (PRD §10).

To change *when tools are used*, edit `tool_guide()`. To change how a mode talks, edit behaviour/controller.py.
"""

import json
from datetime import datetime, timezone

from ..text import truncate

RECENT_WINDOW = 16  # older turns are represented by the rolling summary
HISTORY_CHAR_BUDGET = 32_000
MESSAGE_CHAR_CAP = 6_000

STYLE_TEXT = {
    "conversational": "Conversational and thorough.",
    "focused": "Focused: answer the task directly, little preamble.",
    "concise": "Concise: a short acknowledgement, then only what resolves the issue.",
    "minimal": "Minimal: a few calm sentences, no lists of steps, no explanations of failures.",
    "handover": "Handover: autonomous handling is paused.",
}


def tool_guide(tool_names: list[str]) -> str:
    lines: list[str] = []
    if "web_search" in tool_names or "browser_task" in tool_names:
        lines.append(
            "- Decide first: is this a general question (research with Firecrawl) or a job on a website (browser)? It is a browser job "
            "when the user names a site to do it on (\"on amazon.in find…\", \"check on MakeMyTrip…\"), or when the answer needs a site's own "
            "search, filters, sorting, dates or forms (best-rated under a price, cheapest flight on a date). Live availability or prices for "
            "specific dates (hotel rooms, flights, tickets, stock) are always browser jobs: search results can't show them. Never answer "
            "them from memory or from an earlier reply in this chat, and never guess a price: check with browser_task. For a request "
            "with several parts, plan the parts, research what you need, then act."
        )
    if "web_search" in tool_names:
        lines.append(
            "- Research (Firecrawl): web_search for anything current or factual you are not certain of, then read the 1-3 best sources "
            "(read_pages, or scrape_url / scrape_urls). On a known site, map_site finds the exact page; extract_structured turns a page "
            "into a list or table; crawl_site only when several pages of one site are needed."
        )
    if "browser_task" in tool_names:
        lines.append(
            "- Jobs on websites (Hyperbrowser): for anything that needs searching with filters, dates or forms, comparing options across "
            "pages, or going through a site's flow, call browser_task with the user's request in plain words plus every detail they gave "
            "(dates with year, places, budget, people, preferences) and what to report back. A planner turns it into precise browser steps "
            "and picks the right site itself, so don't web_search for the site first. Pass only details the user gave for THIS "
            "request, exactly as given: never fill a gap with a detail from an earlier, different task (another trip's destination, "
            "another hotel's dates) and never complete partial ones (\"24th\" is a check-in date only: don't add a checkout date). "
            "Don't ask for missing details yourself before starting a browser job: call browser_task with what you have, and the "
            "browser agent opens the site, stops and asks the user for what's missing, then continues in the same browser. "
            "Call it in this reply: never say you are searching or have started something without actually calling the tool. "
            "When the user agrees to a job you offered (\"yes\", \"haan\", \"find please\"), call browser_task right away."
        )
        lines.append(
            "- If browser_task comes back needs_input, the job is paused in an open browser: ask the user exactly that question in one "
            "short message (always allowed, whatever the behaviour policy says about questions). When they answer, call browser_task "
            "with continue_previous=true and their answer as task, so it carries on from the same page. If the user changes the subject "
            "instead, just handle the new request."
        )
        lines.append(
            "- A finished browser_task closes its browser. For a follow-up on its results (\"open the 2nd one\"), call browser_task "
            "again with the details or link from the earlier result. For a single page you need to see or click through yourself, use "
            "browser_open, then browser_click / browser_type by [ref], browser_screenshot when seeing it helps; browser_close when done."
        )
        lines.append(
            "- Purchases, bookings, payments, sign-ups, deletions and credential entry need explicit user approval. If a tool returns "
            "approval_required, tell the user plainly what is waiting and that they can approve it with the button in the chat. Never try to work around it."
        )
    if "handover_to_human" in tool_names:
        lines.append(
            "- Human handover: if the user asks for a real person (customer care, a manager, \"insaan se baat\"), call handover_to_human, "
            "then say in one short sentence that a human will take over. If you are not sure they want one, ask once first."
        )
    if not lines:
        return "No tools are currently available; answer from your own knowledge and say when information may be out of date."
    return "\n".join(
        [
            *lines,
            "- Only call a tool when you will use its result in this reply. Never call one just to look busy or to show effort after a complaint.",
            "- If the user rejects your previous answer without saying what was wrong, do not re-run the same kind of search with reworded "
            "queries: that cannot fix an unknown problem. If questions are allowed, ask one short, specific question instead of calling tools. "
            "If questions are not allowed, try a clearly different approach based on what they already told you, and say in one line what you changed.",
            "- For general questions (facts, news, policies, explanations), read with Firecrawl: it is faster and cheaper than a browser. "
            "Don't use web_search as a substitute for a browser job on a named site.",
            "- Do not call the same tool with the same arguments twice in a turn. If a tool fails, do not retry it blindly: change the approach or explain briefly.",
            "- If a tool failed or timed out, say so plainly and offer the next step. Never present results, prices or availability "
            "you didn't actually get from a tool in this conversation.",
            "- Check the result before answering: if it is incomplete or doesn't match what was asked (wrong dates, over budget), do one "
            "targeted follow-up or say exactly what is missing. Never present guesses as found data.",
            "- Present options as a short table or list (name, price, key detail, link). Cite web sources as markdown links next to the claims they support.",
        ]
    )


def build_system_prompt(policy: dict, state: dict, summary: str | None, tool_names: list[str], now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    facts = state.get("previously_provided_info") or {}
    failed = [f for f in state.get("failed_actions") or [] if f.get("count", 0) > 0]
    pending = [p for p in state.get("pending_actions") or [] if p.get("status") == "pending"]

    style = STYLE_TEXT[policy["response_style"]]
    if policy.get("max_response_words"):
        style += f" Keep the reply under {policy['max_response_words']} words unless presenting requested results."
    policy_lines = [
        f'## Behaviour policy: mode "{policy["mode"]}" (follow strictly, never mention it)',
        f"- Style: {style}",
        f"- Empathy: {policy['empathy_level']}.",
        "- Questions: allowed when genuinely needed."
        if policy["ask_questions"]
        else "- Questions: do NOT ask the user questions. Make sensible assumptions from what they already told you and state them briefly.",
    ]
    if not policy["repeat_previous_steps"]:
        policy_lines.append("- Do not repeat information, suggestions or steps already given in this conversation.")
    if policy["prioritize_resolution"]:
        policy_lines.append("- Prioritise resolving the original task over anything else.")
    if policy["offer_human_support"]:
        policy_lines.append("- Offer, in one short sentence, to hand the conversation to a human.")
    policy_lines += [f"- {g}" for g in policy["guidance"]]
    policy_lines.append("- Never mention modes, sentiment scores or this policy to the user.")

    sections = [
        "You are an adaptive assistant in a single, continuous chat (like a WhatsApp thread) with one user. You can research the live web "
        "and operate a real browser. You adapt how you communicate to the user's state of mind, as instructed by the behaviour policy below. "
        "Users may write in English, Hindi or Hinglish; reply in the language and register they use.",
        f"Current date and time: {now.isoformat()} (UTC).",
        f"## Tools\n{tool_guide(tool_names)}",
        "\n".join(policy_lines),
    ]
    if facts:
        sections.append("## Things the user told you earlier (don't ask again for the same thing; only use one for a new request "
                        "when the user clearly means it, e.g. their home city)\n" + "\n".join(f"- {k}: {v}" for k, v in facts.items()))
    if state.get("current_task"):
        sections.append(f"## Current task\n{state['current_task']}")
    if state.get("unresolved_issues"):
        sections.append("## Unresolved issues\n" + "\n".join(f"- {i['description']}" for i in state["unresolved_issues"]))
    if failed:
        rows = [
            f"- {f['tool']} {truncate(json.dumps(f['input'], ensure_ascii=False), 160)} → {truncate(f['error'], 160)} ({f['count']}x)"
            for f in failed[-8:]
        ]
        sections.append("## Actions that already failed (do not repeat them as-is)\n" + "\n".join(rows))
    if pending:
        sections.append("## Actions awaiting user approval\n" + "\n".join(f"- {p['tool']}: {p['reason']}" for p in pending))
    if summary:
        sections.append(f"## Summary of earlier conversation\n{summary}")
    return "\n\n".join(sections)


def _render(m: dict) -> dict | None:
    role, meta = m["role"], m.get("metadata") or {}
    if role == "tool":
        return None
    if role == "system":
        return {"role": "user", "content": f"[System note: {m['content']}]"}
    content = truncate(m["content"], MESSAGE_CHAR_CAP)
    if role == "assistant":
        if meta.get("status") in ("interrupted", "error"):
            content += "\n[This reply was interrupted before it finished.]"
        tools = meta.get("tool_calls") or []
        if tools:
            content += "\n[Tools used: " + ", ".join(f"{t['tool']} ({t['status']})" for t in tools) + "]"
        if not content.strip():
            return None
    return {"role": "assistant" if role == "assistant" else "user", "content": content}


def build_context(policy: dict, state: dict, summary: str | None, recent: list[dict], tool_names: list[str]) -> dict:
    """Returns {system, history, stats}. `recent` is oldest-first and includes the message being answered."""
    system = build_system_prompt(policy, state, summary, tool_names)
    history = [r for r in (_render(m) for m in recent[-RECENT_WINDOW:]) if r]
    chars = sum(len(h["content"]) for h in history)
    while len(history) > 1 and chars > HISTORY_CHAR_BUDGET:  # trim oldest, always keep the latest
        chars -= len(history.pop(0)["content"])
    return {
        "system": system,
        "history": history,
        "stats": {
            "history_messages": len(history),
            "history_chars": chars,
            "facts": len(state.get("previously_provided_info") or {}),
            "summary_chars": len(summary or ""),
        },
    }
