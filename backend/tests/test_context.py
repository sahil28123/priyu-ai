from app.behaviour.controller import policy_for
from app.context.prompt import RECENT_WINDOW, build_context
from app.storage.repository import initial_state


def msg(i, role=None, content=None):
    return {"id": str(i), "conversation_id": "c", "role": role or ("assistant" if i % 2 else "user"),
            "content": content or f"message {i}", "metadata": {}, "created_at": f"2026-01-01T00:00:{i:02d}Z"}


def ctx(policy="normal", state=None, summary=None, recent=None, tools=()):
    return build_context(policy_for(policy), state or initial_state("c"), summary, recent or [msg(0)], list(tools))


def test_known_facts_are_never_reasked():
    state = {**initial_state("c"), "previously_provided_info": {"city": "Ubud, Bali", "budget_per_night": "₹5,000"}}
    system = ctx(state=state)["system"]
    assert "don't ask again for the same thing" in system and "budget_per_night: ₹5,000" in system
    assert "only use one for a new request" in system


def test_embeds_behaviour_policy():
    system = ctx("frustrated")["system"]
    assert 'mode "frustrated"' in system and "do NOT ask the user questions" in system and "under 120 words" in system


def test_lists_failed_actions():
    state = {**initial_state("c"), "failed_actions": [{"signature": "s", "tool": "browser_open", "input": {"url": "https://x.test"},
                                                       "error": "timeout", "count": 2, "last_failed_at": ""}]}
    system = ctx(state=state)["system"]
    assert "Actions that already failed" in system and "browser_open" in system


def test_bounded_window_plus_summary():
    c = ctx(summary="Earlier: user planned a Bali trip.", recent=[msg(i) for i in range(40)])
    assert len(c["history"]) <= RECENT_WINDOW and c["history"][-1]["content"] == "message 39"
    assert "Earlier: user planned a Bali trip." in c["system"]


def test_system_notes_and_tool_rows():
    c = ctx(recent=[msg(0), msg(1, "tool", "raw"), msg(2, "system", "User approved browser_click")])
    assert [h["content"] for h in c["history"]] == ["message 0", "[System note: User approved browser_click]"]


def test_no_research_after_vague_complaint():
    system = ctx("concerned", tools=["web_search"])["system"]
    assert "Only call a tool when you will use its result" in system
    assert "rejects your previous answer without saying what was wrong" in system
    assert "ask one specific question before using any tools again" in system


def test_handover_tool_guidance():
    system = ctx(tools=["handover_to_human"])["system"]
    assert "call handover_to_human" in system


def test_named_site_jobs_go_to_the_browser():
    system = ctx(tools=["web_search", "browser_task", "browser_open"])["system"]
    assert "It is a browser job when the user names a site" in system
    assert "Live availability or prices for specific dates" in system and "don't web_search for the site first" in system


def test_no_routing_rules_without_tools():
    assert "Decide first" not in ctx()["system"]


def test_never_fakes_starting_a_job_or_guesses_live_prices():
    system = ctx(tools=["web_search", "browser_task", "browser_open"])["system"]
    assert "never say you are searching or have started something without actually calling the tool" in system
    assert "Never answer them from memory or from an earlier reply" in system


def test_old_task_details_are_not_reused_for_new_requests():
    system = ctx(tools=["web_search", "browser_task", "browser_open"])["system"]
    assert "never fill a gap with a detail from an earlier, different task" in system
