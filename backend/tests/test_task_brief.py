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


from app.tools.task_brief import parse_need_input, render_continuation  # noqa: E402


def test_parse_need_input():
    assert parse_need_input("Here are 3 hotels: ...") is None
    q, progress = parse_need_input("NEED_INPUT: Which city should I search hotels in?\nPROGRESS: opened booking.com search page")
    assert q == "Which city should I search hotels in?" and progress == "opened booking.com search page"


def test_continuation_resumes_same_page_or_restarts():
    paused = {"task": "GOAL: find hotels", "question": "Which city?", "progress": "on the search page"}
    same = render_continuation(paused, "Goa", same_browser=True, approved=False)
    assert "Do not start over" in same and "THE USER ANSWERED: Goa" in same and "YOUR PROGRESS SO FAR: on the search page" in same
    assert SAFETY_RULE in same
    assert "start this task again from the beginning" in render_continuation(paused, "Goa", same_browser=False, approved=False)


def test_missing_detail_makes_the_agent_ask_right_away():
    brief = Brief(**{**BRIEF, "missing": ["the destination"]})
    prompt = render_brief(brief, "cheapest flight from Delhi on 20 Dec", None, approved=False)
    assert "MISSING: the request doesn't say the destination" in prompt and "NEED_INPUT" in prompt
    assert "MISSING" not in render_brief(Brief(**BRIEF), "hotels in ubud", None, approved=False)


def test_details_the_user_never_said_become_missing():
    # The chat model's summary added "Delhi" and a checkout date from an earlier task; the planner "quoted" them anyway.
    payload = {**BRIEF, "missing": [], "details": [
        {"detail": "city: Delhi", "user_words": "Delhi"},                  # quote not in the user's messages → missing
        {"detail": "check-in date: 24 Dec", "user_words": "24th"},          # really said → kept
        {"detail": "check-out date: 25 Dec", "user_words": ""},             # nobody said it → missing
        {"detail": "guests: 1 adult", "user_words": ""},                    # safe default → never asked
    ]}
    generate, _ = fake_generate(payload)
    brief = run(write_brief(generate, "goSTOPS availability in Delhi for 24-25 Dec", user_words=["find stay in gostops", "24th"]))
    assert brief.missing == ["city", "check-out date"]


def test_without_user_words_nothing_is_second_guessed():
    payload = {**BRIEF, "details": [{"detail": "city: Goa", "user_words": ""}]}
    generate, _ = fake_generate(payload)
    assert run(write_brief(generate, "hotels in Goa")).missing == []
