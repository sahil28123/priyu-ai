"""Frustration Detection Engine (PRD §8.3).

A negative message isn't necessarily anger. This combines:
- the sentiment model (negative / neutral / positive),
- the emotion model (anger, frustration, sarcasm, escalation, confusion, urgency, satisfaction, human request),
- message style (shouting in caps, "!!!"),
- conversation history (repeated requests, failed tools, unresolved issues),
into per-message evidence, then smooths it into a conversation-level score so a single
message can't whipsaw the behaviour mode. No word lists: meaning comes from the models.
"""

import re

from ..defaults import DEFAULT_THRESHOLDS
from ..text import clamp, content_tokens, similarity

# How much each detected emotion adds to the per-message frustration evidence (0-100 scale).
EMOTION_WEIGHTS = {"anger": 28, "frustration": 22, "sarcasm": 14, "escalation": 14, "confusion": 8}

# How the conversation score follows the per-message evidence.
SMOOTHING = {
    "rise": 0.6,  # fraction of the gap closed when a message is more frustrated than the score
    "fall": 0.25,  # fraction of the gap closed when a message is calmer
    "max_fall": 8,  # a calm message removes at most this much: one neutral message never resets frustration
    "max_resolution_fall": 22,  # cap when the user signals the problem is solved
    "urgency_carry": 0.5,
}
REPEAT_SIMILARITY = 0.5


def shouting_ratio(text: str) -> float:
    """Share of upper-case letters among Latin letters; 0 for short or non-Latin text."""
    letters = [c for c in text if "a" <= c.lower() <= "z"]
    if len(letters) < 8:
        return 0.0
    return sum(1 for c in letters if "A" <= c <= "Z") / len(letters)


def emphatic_punctuation(text: str) -> bool:
    return bool(re.search(r"[!?]{3,}|(?:!\s*){3,}", text))


def mode_for_score(score: float, t: dict = DEFAULT_THRESHOLDS) -> str:
    if score >= t["takeover"]:
        return "human_takeover"
    if score >= t["angry"]:
        return "angry"
    if score >= t["frustrated"]:
        return "frustrated"
    if score >= t["concerned"]:
        return "concerned"
    return "normal"


def analyze_frustration(
    text: str,
    sentiment: dict,
    emotions: dict,
    previous_frustration: float,
    previous_urgency: float,
    recent_user_messages: list[str],
    recent_failed_tools: int = 0,
    unresolved_issues: int = 0,
    thresholds: dict | None = None,
) -> dict:
    """`emotions` is EmotionClassifier output: {scores: {label: prob}, detected: [labels]}.
    Returns the FrustrationAnalysis dict shown in the dashboard and stored in sentiment_events."""
    thresholds = thresholds or DEFAULT_THRESHOLDS
    detected = set(emotions.get("detected", []))
    probs = emotions.get("scores", {})
    signals: list[str] = []
    scores = sentiment["scores"]

    score = 45 * scores["negative"] - 15 * scores["positive"]
    if sentiment["label"] == "negative":
        signals.append(f"negative sentiment ({scores['negative']:.2f})")
    for emotion, weight in EMOTION_WEIGHTS.items():
        if emotion in detected:
            score += weight
            signals.append(f"{emotion} ({probs.get(emotion, 0):.2f})")

    shouting = shouting_ratio(text) >= 0.6
    if shouting:
        score += 12
        signals.append("shouting (caps)")
    emphatic = emphatic_punctuation(text)
    if emphatic:
        score += 8
        signals.append("emphatic punctuation")

    repeated = len(content_tokens(text)) >= 2 and any(
        similarity(m, text) >= REPEAT_SIMILARITY for m in recent_user_messages[-5:]
    )
    if repeated:
        score += 20
        signals.append("user repeated an earlier request")
    if recent_failed_tools > 0:
        score += min(20, 8 * recent_failed_tools)
        signals.append(f"{recent_failed_tools} failed tool action(s) since last message")
    if unresolved_issues > 0 and (sentiment["label"] == "negative" or repeated):
        score += min(15, 5 * unresolved_issues)
        signals.append(f"{unresolved_issues} unresolved issue(s)")

    human_requested = "human_request" in detected
    if human_requested:
        signals.append(f"possible request for a human ({probs.get('human_request', 0):.2f})")

    resolution = "satisfaction" in detected and sentiment["label"] != "negative" and "sarcasm" not in detected
    if resolution:
        score -= 15
        signals.append(f"satisfaction ({probs.get('satisfaction', 0):.2f})")

    message_frustration = round(clamp(score))

    # Smooth into the conversation-level score: rise fast, fall slowly.
    prev = previous_frustration
    if message_frustration >= prev:
        frustration = prev + SMOOTHING["rise"] * (message_frustration - prev)
    else:
        gap = prev - message_frustration
        cap = SMOOTHING["max_resolution_fall"] if resolution else SMOOTHING["max_fall"]
        frustration = prev - min(cap, max(gap * SMOOTHING["fall"], gap * 0.5 if resolution else 0))
    frustration = clamp(round(frustration, 1))

    urgency_raw = 0.0
    if "urgency" in detected:
        urgency_raw += 55
        signals.append(f"urgency ({probs.get('urgency', 0):.2f})")
    if shouting or emphatic:
        urgency_raw += 15
    if human_requested or "escalation" in detected:
        urgency_raw += 15
    urgency_raw += 0.25 * message_frustration
    message_urgency = round(clamp(urgency_raw))
    carry = SMOOTHING["urgency_carry"]
    urgency = clamp(round(carry * previous_urgency + (1 - carry) * message_urgency, 1))

    return {
        "sentiment": sentiment["label"],
        "confidence": sentiment["confidence"],
        "frustration_score": frustration,
        "urgency_score": urgency,
        "message_frustration": message_frustration,
        "message_urgency": message_urgency,
        "repeated_issue": repeated,
        "escalation_intent": "escalation" in detected,
        "human_requested": human_requested,
        "resolution_signal": resolution,
        "confusion": "confusion" in detected,
        "emotions": probs,
        "detected_emotions": sorted(detected),
        "recommended_mode": mode_for_score(frustration, thresholds),
        "signals": signals,
    }
