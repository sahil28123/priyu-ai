"""browser_task pause/resume with a fake Hyperbrowser: no network, no credits."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import app.tools.hyperbrowser as hb
from app.tools.registry import ToolContext


class FakeAgent:
    def __init__(self, finals):
        self.finals, self.started = list(finals), []

    async def start(self, params):
        self.started.append(params)
        return SimpleNamespace(job_id=f"job{len(self.started)}", live_url="https://live")

    async def get(self, job_id):
        return SimpleNamespace(status="completed", error=None, data=SimpleNamespace(steps=[], final_result=self.finals.pop(0)))

    async def stop(self, job_id):
        pass


def make(monkeypatch, finals, tmp_path):
    agent = FakeAgent(finals)
    monkeypatch.setattr(hb, "AsyncHyperbrowser", lambda api_key: SimpleNamespace(agents=SimpleNamespace(cua=agent)))
    real_sleep = asyncio.sleep
    monkeypatch.setattr(hb.asyncio, "sleep", lambda _s: real_sleep(0))
    tools, sessions = hb.create_hyperbrowser_tools("key", Path(tmp_path), "http://x")
    session = SimpleNamespace(id="sess1", live_url="https://live", last_used=0)

    async def ensure(_cid, _ctx):
        return session

    closed = []

    async def close(cid):
        closed.append(cid)
        return True

    sessions.ensure, sessions.close = ensure, close
    agent.closed = closed
    return {t.name: t for t in tools}["browser_task"], agent, session


def ctx(notes):
    return ToolContext(conversation_id="c", approved=False, progress=notes.append)


def test_pauses_for_missing_detail_then_continues_in_same_browser(monkeypatch, tmp_path):
    task, agent, session = make(monkeypatch, [
        "NEED_INPUT: Which destination should I search?\nPROGRESS: on the flight search page",
        "Cheapest flight to Goa: IndiGo 6E-123, ₹4,200",
    ], tmp_path)
    notes = []
    first = asyncio.run(task.execute(hb.TaskParams(task="find the cheapest flight from Delhi on 20 Dec"), ctx(notes)))
    assert first.data["status"] == "needs_input" and first.data["question"] == "Which destination should I search?"
    assert "continue_previous=true" in first.content
    assert agent.started[0].session_id == "sess1" and agent.started[0].keep_browser_open
    assert agent.closed == []  # paused: the browser stays open for the answer

    second = asyncio.run(task.execute(hb.TaskParams(task="Goa", continue_previous=True), ctx(notes)))
    assert second.content.startswith("Cheapest flight to Goa")
    resumed = agent.started[1].task
    assert "Do not start over" in resumed and "THE USER ANSWERED: Goa" in resumed and "Which destination" in resumed
    assert agent.started[1].session_id == "sess1"
    assert agent.closed == ["c"]  # finished: closed straight away


def test_new_request_clears_a_paused_task(monkeypatch, tmp_path):
    task, agent, _ = make(monkeypatch, ["NEED_INPUT: Which city?\nPROGRESS: home page", "Done: 3 hotels", "Done again"], tmp_path)
    asyncio.run(task.execute(hb.TaskParams(task="find hotels for 20 Dec"), ctx([])))
    asyncio.run(task.execute(hb.TaskParams(task="top 3 Hacker News stories"), ctx([])))
    # continue_previous with nothing paused runs as a fresh task, not a continuation
    asyncio.run(task.execute(hb.TaskParams(task="Goa please", continue_previous=True), ctx([])))
    assert "THE USER ANSWERED" not in agent.started[2].task


def test_cua_steps_are_described_for_the_timeline():
    step = SimpleNamespace(output_text="", output=[
        {"type": "function_call", "name": "go_to_url", "arguments": '{"url": "https://news.ycombinator.com"}'},
        {"type": "computer_call", "actions": [{"type": "screenshot"}, {"type": "click", "x": 10, "y": 20}, {"type": "type", "text": "Goa"}]},
    ])
    assert hb._step_goal(step) == "go_to_url https://news.ycombinator.com, click at (10, 20), type Goa"
    assert hb._step_goal(SimpleNamespace(output_text="The top story is X", output=[])) == "The top story is X"
