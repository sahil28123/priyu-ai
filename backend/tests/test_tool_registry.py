import asyncio

from pydantic import BaseModel

from app.tools.registry import AgentTool, ApprovalRequiredError, ToolError, ToolRegistry, ToolResult, record_outcome


class Q(BaseModel):
    q: str


def tool(execute, **kw) -> AgentTool:
    return AgentTool(kw.pop("name", "t"), "test", "test", Q, execute, **kw)


async def ok(_p, _c):
    return ToolResult("ok")


def run(reg, args=None, name="t", **kw):
    opts = {"conversation_id": "c", "progress": lambda _n: None, "allow_autonomous": True, "failed_actions": [], **kw}
    return reg.execute(name, args or {"q": "x"}, **opts)


async def test_validates_arguments():
    reg = ToolRegistry()
    reg.register(tool(ok))
    o = await run(reg, {"q": 1})
    assert o["status"] == "error" and "Invalid arguments" in o["error"]


async def test_retries_transient_not_permanent(monkeypatch):
    async def no_sleep(_s):
        return None

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    calls = {"n": 0}

    async def flaky(_p, _c):
        calls["n"] += 1
        if calls["n"] < 3:
            raise ToolError("503", transient=True)
        return ToolResult("ok")

    reg = ToolRegistry()
    reg.register(tool(flaky, retries=2))
    o = await run(reg)
    assert o["status"] == "success" and o["attempts"] == 3

    perm = {"n": 0}

    async def bad(_p, _c):
        perm["n"] += 1
        raise ToolError("bad request")

    reg.register(tool(bad, name="p", retries=2))
    assert (await run(reg, name="p"))["status"] == "error"
    assert perm["n"] == 1


async def test_times_out():
    async def slow(_p, _c):
        await asyncio.sleep(10)

    reg = ToolRegistry()
    reg.register(tool(slow, timeout_s=0.05))
    assert (await run(reg))["status"] == "timeout"


async def test_blocks_repeated_identical_failures():
    calls = {"n": 0}

    async def fail(_p, _c):
        calls["n"] += 1
        raise ToolError("nope")

    reg = ToolRegistry()
    reg.register(tool(fail))
    failed = record_outcome([], await run(reg))
    failed = record_outcome(failed, await run(reg, failed_actions=failed))
    assert (await run(reg, failed_actions=failed))["status"] == "blocked"
    assert calls["n"] == 2
    assert (await run(reg, {"q": "y"}, failed_actions=failed))["status"] == "error"  # different input still allowed


async def test_approval_gate():
    calls = {"n": 0}

    async def buy(_p, _c):
        calls["n"] += 1
        return ToolResult("bought")

    reg = ToolRegistry()
    reg.register(tool(buy, approval_reason=lambda p: "purchase" if "buy" in p.q else None))
    assert (await run(reg, {"q": "buy it"}))["status"] == "approval_required" and calls["n"] == 0
    assert (await run(reg, {"q": "buy it"}, approved=True))["status"] == "success"


async def test_approval_required_mid_execution():
    async def pay(_p, _c):
        raise ApprovalRequiredError("real button says Pay")

    reg = ToolRegistry()
    reg.register(tool(pay))
    o = await run(reg)
    assert o["status"] == "approval_required" and "Pay" in o["approval_reason"]


async def test_policy_can_pause_autonomous_tools():
    reg = ToolRegistry()
    reg.register(tool(ok))
    assert (await run(reg, allow_autonomous=False))["status"] == "blocked"


async def test_caches_identical_success():
    calls = {"n": 0}

    async def counted(_p, _c):
        calls["n"] += 1
        return ToolResult("ok")

    reg = ToolRegistry()
    reg.register(tool(counted, cache_ttl_s=60))
    await run(reg)
    assert (await run(reg))["status"] == "cached" and calls["n"] == 1


async def test_start_and_finish_hooks():
    seen = []

    async def on_start(o):
        seen.append(("start", o["tool"]))

    async def on_finish(o):
        seen.append(("finish", o["status"]))

    reg = ToolRegistry()
    reg.on_start, reg.on_finish = on_start, on_finish
    reg.register(tool(ok))
    await run(reg)
    assert seen == [("start", "t"), ("finish", "success")]
