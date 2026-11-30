import pytest

from app.behaviour.controller import policy_for, transition
from app.defaults import DEFAULT_THRESHOLDS


def a(score, human=False):
    return {"frustration_score": score, "human_requested": human}  # human_requested comes from the emotion model


def mode(prev, score, dwell=5, human=False, takeover=False):
    return transition(prev, dwell, takeover, a(score, human))["mode"]


@pytest.mark.parametrize("score,expected", [(10, "normal"), (35, "concerned"), (55, "frustrated"), (75, "angry")])
def test_escalates_immediately(score, expected):
    assert mode("normal", score) == expected


def test_takeover_by_score_only_from_angry():
    assert mode("frustrated", 95) == "angry"
    assert mode("angry", 95) == "human_takeover"


def test_possible_human_request_offers_handover_without_locking():
    r = transition("normal", 5, False, a(0, human=True))
    assert r["mode"] == "normal" and not r["policy"]["human_takeover"]
    assert r["policy"]["offer_human_support"] and any("handover_to_human" in g for g in r["policy"]["guidance"])


def test_takeover_is_sticky():
    assert mode("human_takeover", 0, takeover=True) == "human_takeover"


def test_hysteresis():
    assert mode("frustrated", 45) == "frustrated"  # below entry (50) but not below exit (40)
    assert mode("frustrated", 39) == "concerned"


def test_steps_down_one_level():
    assert mode("angry", 0) == "frustrated"


def test_minimum_dwell():
    assert mode("frustrated", 10, dwell=0) == "frustrated"
    assert mode("frustrated", 10, dwell=DEFAULT_THRESHOLDS["min_messages_in_mode"]) == "concerned"


def test_reassess_pending_on_entering_angry():
    assert transition("frustrated", 5, False, a(75))["reassess_pending_actions"]
    assert not transition("normal", 5, False, a(55))["reassess_pending_actions"]


def test_policies_match_prd():
    assert policy_for("normal")["ask_questions"]
    f = policy_for("frustrated")
    assert f["response_style"] == "concise" and not f["ask_questions"] and not f["repeat_previous_steps"]
    assert policy_for("angry")["offer_human_support"]
    t = policy_for("human_takeover")
    assert t["human_takeover"] and not t["allow_autonomous_tools"] and t["max_tool_steps"] == 0
