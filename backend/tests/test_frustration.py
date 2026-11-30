"""Frustration engine logic, with sentiment and emotion model outputs supplied directly."""

from app.sentiment.frustration import analyze_frustration


def sentiment(label: str, p: float = 0.95) -> dict:
    rest = (1 - p) / 2
    return {"label": label, "scores": {k: (p if k == label else rest) for k in ("negative", "neutral", "positive")},
            "confidence": p, "latencyMs": 1, "source": "onnx"}


def emotions(*detected: str) -> dict:
    return {"scores": {d: 0.95 for d in detected}, "detected": list(detected), "source": "onnx"}


def run(label="neutral", *detected, text="message", prev=0, history=None, failed=0):
    return analyze_frustration(text, sentiment(label), emotions(*detected), prev, 0, history or [], failed, 0)


def test_neutral_request_stays_near_zero():
    a = run("neutral", text="Find me three hotels in Bali under ₹5,000 per night")
    assert a["frustration_score"] < 5 and a["recommended_mode"] == "normal"


def test_negative_sentiment_alone_is_not_anger():
    assert run("negative", text="The weather in Delhi is terrible today")["frustration_score"] < 50


def test_anger_and_frustration_score_high():
    assert run("negative", "anger", "frustration")["message_frustration"] >= 90


def test_each_emotion_adds_evidence():
    base = run("negative")["message_frustration"]
    for e in ("anger", "frustration", "sarcasm", "escalation", "confusion"):
        assert run("negative", e)["message_frustration"] > base, e


def test_human_request_is_flagged_but_does_not_force_takeover():
    a = run("neutral", "human_request", text="kisi insaan se baat karao please")
    assert a["human_requested"] and a["recommended_mode"] == "normal"


def test_style_signals_without_words():
    calm = run("negative", text="this is not good")["message_frustration"]
    loud = run("negative", text="THIS IS NOT GOOD AT ALL!!!")["message_frustration"]
    assert loud >= calm + 15


def test_detects_repeated_request():
    assert run(text="find hotels in Bali under 5000 per night", history=["Find me hotels in Bali under 5000 per night please"])["repeated_issue"]


def test_failed_tools_add_evidence():
    assert run("negative", failed=2)["message_frustration"] > run("negative")["message_frustration"]


def test_one_neutral_message_does_not_reset():
    assert run("neutral", prev=80)["frustration_score"] >= 70


def test_satisfaction_decays_faster_but_gradually():
    neutral, resolved = run("neutral", prev=80), run("positive", "satisfaction", prev=80)
    assert resolved["resolution_signal"]
    assert 40 < resolved["frustration_score"] < neutral["frustration_score"]


def test_sarcastic_thanks_is_not_resolution():
    a = run("negative", "sarcasm", "satisfaction", prev=40)
    assert not a["resolution_signal"] and a["frustration_score"] > 40


def test_urgency():
    assert run("neutral", "urgency")["message_urgency"] >= 50


def test_works_when_emotion_model_is_unavailable():
    a = analyze_frustration("anything", sentiment("negative"), {"scores": {}, "detected": [], "source": "unavailable"}, 0, 0, [])
    assert a["detected_emotions"] == [] and a["message_frustration"] > 0
