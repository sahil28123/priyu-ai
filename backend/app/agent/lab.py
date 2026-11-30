"""Sentiment lab and conversation replay: run the sentiment → frustration → behaviour pipeline
without calling the LLM or writing anything, to test phrases and threshold changes."""

import asyncio

from ..behaviour.controller import transition
from ..sentiment.frustration import analyze_frustration
from ..storage.repository import initial_state


async def test_sentiment(classifier, emotion, text: str, prior: dict, thresholds: dict) -> dict:
    sentiment, emotions = await asyncio.gather(classifier.classify(text), emotion.classify(text))
    analysis = analyze_frustration(text, sentiment, emotions, prior["frustration"], prior["urgency"], prior["history"], thresholds=thresholds)
    behaviour = transition(prior["mode"], 99, False, analysis, thresholds)
    return {"classifier": sentiment, "emotions": emotions, "analysis": analysis, "behaviour": behaviour}


async def replay_conversation(store, classifier, emotion, conversation_id: str, thresholds: dict, texts: list[str] | None = None) -> list[dict]:
    """Re-runs every stored user message (or the given texts) from a clean state with the current model and thresholds."""
    if texts is not None:
        source = [{"id": f"input-{i}", "content": t, "created_at": ""} for i, t in enumerate(texts)]
    else:
        source = [m for m in await store.list_messages_since(conversation_id, None, 1000) if m["role"] == "user"]
    state = initial_state(conversation_id)
    history: list[str] = []
    steps = []
    for m in source:
        sentiment, emotions = await asyncio.gather(classifier.classify(m["content"]), emotion.classify(m["content"]))
        a = analyze_frustration(m["content"], sentiment, emotions, state["frustration_score"], state["urgency_score"], history[-6:], thresholds=thresholds)
        t = transition(state["current_mode"], state["messages_in_mode"], state["human_takeover"], a, thresholds)
        state.update(frustration_score=a["frustration_score"], urgency_score=a["urgency_score"], current_mode=t["mode"],
                     messages_in_mode=t["messages_in_mode"], human_takeover=t["mode"] == "human_takeover")
        history.append(m["content"])
        steps.append({
            "message_id": m["id"], "text": m["content"], "created_at": m["created_at"], "sentiment": sentiment["label"],
            "confidence": sentiment["confidence"], "message_frustration": a["message_frustration"], "frustration": a["frustration_score"],
            "urgency": a["urgency_score"], "emotions": a["detected_emotions"], "mode": t["mode"], "changed": t["changed"], "reason": t["reason"], "signals": a["signals"],
        })
    return steps
