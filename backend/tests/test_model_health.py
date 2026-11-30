from app.llm import gemini
from app.llm.gemini import ModelHealth


def test_failed_models_move_back_until_cooldown_expires(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(gemini.time, "monotonic", lambda: now[0])
    h = ModelHealth()
    chain = ["main", "fb1", "fb2"]
    assert h.order(chain) == chain
    h.mark_bad("main", "503 overloaded")
    assert h.order(chain) == ["fb1", "fb2", "main"]
    assert h.snapshot()[0]["model"] == "main"
    now[0] += gemini.COOLDOWN_S + 1
    assert h.order(chain) == chain and h.snapshot() == []


def test_all_cooling_models_stay_reachable():
    h = ModelHealth()
    for m in ("a", "b"):
        h.mark_bad(m, "timeout")
    assert h.order(["a", "b"]) == ["a", "b"]
    h.mark_good("b")
    assert h.order(["a", "b"]) == ["b", "a"]
