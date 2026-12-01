import asyncio
import json

from app.tools.task_brief import SAFETY_RULE, Brief, render_brief, write_brief


def run(coro):
    return asyncio.run(coro)


def fake_generate(payload=None, fail=False):
    calls = []

    async def generate(**kw):
        calls.append(kw)
        if fail:
            raise RuntimeError("Gemini unavailable")
        return {"text": json.dumps(payload)}

    return generate, calls


BRIEF = {"goal": "Find 3 hotels in Ubud under ₹5000/night for 12-14 Jan 2027", "start_url": "https://www.booking.com",
         "steps": ["Search Ubud, 12-14 Jan 2027, 2 adults", "Filter price up to ₹5000", "Sort by rating"],
         "rules": ["Prices in INR"], "output": "3 options: name, price, rating, link", "needs_irreversible_action": False}


def test_brief_uses_request_and_known_facts():
    generate, calls = fake_generate(BRIEF)
    brief = run(write_brief(generate, "hotels in ubud under 5k for my dates", facts={"dates": "12-14 Jan"}))
    assert brief and brief.goal.startswith("Find 3 hotels")
    assert "hotels in ubud" in calls[0]["prompt"] and "dates: 12-14 Jan" in calls[0]["prompt"]


def test_explicit_start_url_wins():
    generate, _ = fake_generate(BRIEF)
    brief = run(write_brief(generate, "hotels in ubud", start_url="https://www.agoda.com"))
    assert brief.start_url == "https://www.agoda.com"


def test_planner_failure_falls_back_to_plain_request():
    generate, _ = fake_generate(fail=True)
    assert run(write_brief(generate, "hotels in ubud")) is None
    prompt = render_brief(None, "hotels in ubud", "https://www.booking.com", approved=False)
    assert prompt.startswith("Start at https://www.booking.com.\nhotels in ubud") and SAFETY_RULE in prompt


def test_rendered_brief_has_steps_rules_and_return_format():
    prompt = render_brief(Brief(**BRIEF), "hotels in ubud", None, approved=False)
    assert "GOAL: Find 3 hotels" in prompt and "START AT: https://www.booking.com" in prompt
    assert "1. Search Ubud" in prompt and "- Prices in INR" in prompt and "RETURN: 3 options" in prompt
    assert SAFETY_RULE in prompt


def test_safety_rule_dropped_only_when_approved():
    assert SAFETY_RULE not in render_brief(Brief(**BRIEF), "book it", None, approved=True)
