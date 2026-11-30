"""Behaviour Controller (PRD §9).

Decides the mode from the frustration analysis with hysteresis:
- escalation is immediate;
- de-escalation is one level at a time, only once the score is `hysteresis` points under
  the current mode's entry threshold and the mode has held for `min_messages_in_mode` messages;
- score-driven takeover only from Angry; takeover is sticky until an operator resumes the agent;
- a possible request for a human (from the emotion model) never locks the chat by itself: the policy
  tells the LLM to hand over via the `handover_to_human` tool if the request is clear, or ask once if not.

`policy_for()` holds the per-mode instructions the LLM must follow. Edit those to change how a mode talks.
"""

from ..defaults import DEFAULT_THRESHOLDS

MODES = ["normal", "concerned", "frustrated", "angry", "human_takeover"]

HUMAN_REQUEST_GUIDANCE = (
    "The user may be asking for a human. If they clearly asked to talk to a person, call the handover_to_human tool now. "
    "If it is unclear, ask once, briefly, whether they want to be connected to a human."
)


def _rank(mode: str) -> int:
    return MODES.index(mode)


def entry_threshold(mode: str, t: dict) -> float:
    return {"normal": 0, "concerned": t["concerned"], "frustrated": t["frustrated"], "angry": t["angry"], "human_takeover": t["takeover"]}[mode]


def raw_mode(score: float, t: dict) -> str:
    """Mode implied by the score alone, without hysteresis."""
    for mode in reversed(MODES):
        if score >= entry_threshold(mode, t):
            return mode
    return "normal"


def transition(mode: str, messages_in_mode: int, human_takeover: bool, analysis: dict, thresholds: dict | None = None) -> dict:
    """Returns {previous, mode, changed, reason, messages_in_mode, policy, reassess_pending_actions}."""
    t = thresholds or DEFAULT_THRESHOLDS
    previous = mode
    score = analysis["frustration_score"]
    reason = f"score {score} holds {previous}"

    if human_takeover or previous == "human_takeover":
        mode = "human_takeover"
        reason = "human takeover remains active until an operator resumes the agent"
    else:
        target = raw_mode(score, t)
        if target == "human_takeover" and previous != "angry":
            target = "angry"  # escalation policy: takeover by score only from an already-angry conversation
        if _rank(target) > _rank(previous):
            mode = target
            reason = f"frustration {score} crossed {target} threshold ({entry_threshold(target, t)})"
        elif _rank(target) < _rank(previous):
            exit_below = entry_threshold(previous, t) - t["hysteresis"]
            held = messages_in_mode + 1 >= t["min_messages_in_mode"]
            if score < exit_below and held:
                mode = MODES[_rank(previous) - 1]
                reason = f"frustration {score} fell below {previous} exit threshold ({exit_below})"
            elif held:
                reason = f"score {score} not yet below {previous} exit threshold ({exit_below})"
            else:
                reason = f"holding {previous}: minimum dwell of {t['min_messages_in_mode']} messages"

    changed = mode != previous
    policy = policy_for(mode)
    if analysis.get("human_requested") and mode != "human_takeover":
        policy = {**policy, "offer_human_support": True, "guidance": policy["guidance"] + [HUMAN_REQUEST_GUIDANCE]}
        reason += "; possible request for a human"
    return {
        "previous": previous,
        "mode": mode,
        "changed": changed,
        "reason": reason,
        "messages_in_mode": 0 if changed else messages_in_mode + 1,
        "policy": policy,
        "reassess_pending_actions": changed and _rank(mode) >= _rank("angry"),
    }


def policy_for(mode: str, max_tool_steps: int = 6) -> dict:
    """The structured policy handed to the LLM (PRD §9.4)."""
    base = {
        "mode": mode,
        "repeat_previous_steps": False,
        "prioritize_resolution": True,
        "allow_autonomous_tools": True,
        "offer_human_support": False,
        "human_takeover": False,
    }
    if mode == "normal":
        return {
            **base,
            "response_style": "conversational",
            "empathy_level": "normal",
            "ask_questions": True,
            "repeat_previous_steps": True,
            "prioritize_resolution": False,
            "max_response_words": None,
            "max_tool_steps": max_tool_steps,
            "guidance": [
                "Be conversational and helpful; explain in useful detail.",
                "Ask a clarifying question when the request is genuinely ambiguous.",
                "Suggest alternatives when they would help.",
            ],
        }
    if mode == "concerned":
        return {
            **base,
            "response_style": "focused",
            "empathy_level": "elevated",
            "ask_questions": True,
            "max_response_words": 220,
            "max_tool_steps": max_tool_steps,
            "guidance": [
                "Show some warmth and acknowledge the difficulty briefly.",
                "Stay focused on the original task; skip tangents.",
                "Only ask a question if you cannot proceed without the answer.",
                "If the user says your last answer was wrong but not why, ask one specific question before using any tools again.",
            ],
        }
    if mode == "frustrated":
        return {
            **base,
            "response_style": "concise",
            "empathy_level": "high",
            "ask_questions": False,
            "max_response_words": 120,
            "max_tool_steps": min(max_tool_steps, 4),
            "guidance": [
                "Open with one short sentence acknowledging the inconvenience, then get to the answer.",
                "Keep it short. Do not repeat anything already said or any step that already failed.",
                "Do not ask questions; make a reasonable assumption from what the user already told you and state it.",
            ],
        }
    if mode == "angry":
        return {
            **base,
            "response_style": "minimal",
            "empathy_level": "very_high",
            "ask_questions": False,
            "offer_human_support": True,
            "max_response_words": 80,
            "max_tool_steps": min(max_tool_steps, 2),
            "guidance": [
                "Do not argue, justify yourself, or defend the AI.",
                "No troubleshooting lists and no explanations of why something failed unless asked.",
                "Give the single most useful next step or result.",
                "Offer to hand the conversation to a human in one short sentence.",
            ],
        }
    return {
        **base,
        "response_style": "handover",
        "empathy_level": "very_high",
        "ask_questions": False,
        "allow_autonomous_tools": False,
        "offer_human_support": True,
        "human_takeover": True,
        "max_response_words": 60,
        "max_tool_steps": 0,
        "guidance": ["Autonomous handling is paused. A human will take over."],
    }
