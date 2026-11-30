"""Gemini via google-genai: streaming, tool calls, timeouts, retries, model fallback with cooldown.

Why the custom retry logic: Gemini Flash models often return 503 "high demand", and the SDK's own
retry loop backs off for up to a minute per call, which looks like a hang. We disable it and instead
try each model once (the last one twice), skip models that failed recently, and report every
fallback through `on_notice` so it shows in the dashboard timeline.
"""

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable

import httpx
from google import genai
from google.genai import errors, types

FALLBACK_ATTEMPTS_LAST_MODEL = 2  # earlier models get one attempt so fallback is fast
COOLDOWN_S = 120  # a model that just failed is skipped this long
FIRST_CHUNK_TIMEOUT_S = 30
STEP_TIMEOUT_S = 120
CALL_TIMEOUT_S = 45  # non-streamed background calls (memory, handover summary)


class LlmError(Exception):
    pass


class ModelHealth:
    """Circuit breaker shared across turns: recently failed models go to the back of the chain."""

    def __init__(self) -> None:
        self._cooling: dict[str, tuple[float, str]] = {}

    def order(self, models: list[str]) -> list[str]:
        now = time.monotonic()
        healthy = [m for m in models if self._cooling.get(m, (0, ""))[0] <= now]
        return healthy + [m for m in models if m not in healthy]

    def mark_bad(self, model: str, reason: str) -> None:
        self._cooling[model] = (time.monotonic() + COOLDOWN_S, reason)

    def mark_good(self, model: str) -> None:
        self._cooling.pop(model, None)

    def snapshot(self) -> list[dict]:
        now, wall = time.monotonic(), time.time()
        out = []
        for model, (until, reason) in self._cooling.items():
            if until > now:
                cooling_until = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(wall + (until - now)))
                out.append({"model": model, "cooling_until": cooling_until, "reason": reason})
        return out


def _classify(err: BaseException) -> str:
    """'retry' (overload, rate limit, timeout, network), 'next-model' (missing model) or 'fatal'."""
    if isinstance(err, (asyncio.TimeoutError, TimeoutError, httpx.TransportError)):
        return "retry"
    if isinstance(err, errors.APIError):
        if err.code in (403, 404):
            return "next-model"
        if err.code == 429 or (err.code or 0) >= 500:
            return "retry"
    return "fatal"


def _describe(err: BaseException) -> str:
    if isinstance(err, (asyncio.TimeoutError, TimeoutError)):
        return "timed out"
    if isinstance(err, errors.APIError):
        return {503: "503 overloaded", 429: "429 rate limited"}.get(err.code, str(err.code))
    return str(err) or type(err).__name__


def _usage(res) -> dict:
    u = getattr(res, "usage_metadata", None)
    return {
        "input_tokens": (u and u.prompt_token_count) or 0,
        "output_tokens": (u and u.candidates_token_count) or 0,
        "thinking_tokens": (u and u.thoughts_token_count) or 0,
        "cached_tokens": (u and u.cached_content_token_count) or 0,
    }


def _thinking(model: str, level: str) -> types.ThinkingConfig | None:
    # thinking_level is only understood by Gemini 3+ models.
    if model.startswith(("gemini-3", "gemini-4")):
        return types.ThinkingConfig(thinking_level=level.upper())
    return None


def _to_contents(history: list[dict]) -> list[types.Content]:
    contents: list[types.Content] = []
    for m in history:
        role = "model" if m["role"] == "assistant" else "user"
        if contents and contents[-1].role == role:  # Gemini expects alternating turns
            contents[-1].parts.append(types.Part(text=m["content"]))
        else:
            contents.append(types.Content(role=role, parts=[types.Part(text=m["content"])]))
    if contents and contents[0].role == "model":
        contents.insert(0, types.Content(role="user", parts=[types.Part(text="(conversation continues)")]))
    return contents


class GeminiTurn:
    """One assistant turn. Keeps Gemini's own message list and only appends to it, so thought signatures survive the tool loop."""

    def __init__(self, client: genai.Client, health: ModelHealth, *, model: str, system: str, history: list[dict],
                 tools: list[dict], thinking_level: str, fallback_models: list[str],
                 on_notice: Callable[[str], None] | None = None):
        self.client, self.health = client, health
        self.system, self.tools, self.thinking_level = system, tools, thinking_level
        self.contents = _to_contents(history)
        self.models = [model] + [m for m in fallback_models if m != model]
        self.on_notice = on_notice or (lambda _msg: None)

    def _config(self, model: str) -> types.GenerateContentConfig:
        config = types.GenerateContentConfig(system_instruction=self.system, thinking_config=_thinking(model, self.thinking_level))
        if self.tools:
            config.tools = [types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t["name"], description=t["description"], parameters_json_schema=t["parameters"])
                for t in self.tools
            ])]
            config.tool_config = types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="AUTO"))
        return config

    async def _stream_once(self, model: str, on_text: Callable[[str], Awaitable[None]]) -> dict:
        parts: list[types.Part] = []
        text, last, finish, blocked = "", None, None, None
        emitted = False
        async with asyncio.timeout(STEP_TIMEOUT_S):
            stream = await self.client.aio.models.generate_content_stream(model=model, contents=self.contents, config=self._config(model))
            it = aiter(stream)
            first = True
            while True:
                try:
                    chunk = await (asyncio.wait_for(anext(it), FIRST_CHUNK_TIMEOUT_S) if first else anext(it))
                except StopAsyncIteration:
                    break
                first = False
                last = chunk
                if chunk.prompt_feedback and chunk.prompt_feedback.block_reason:
                    blocked = str(chunk.prompt_feedback.block_reason)
                cand = chunk.candidates[0] if chunk.candidates else None
                if cand and cand.finish_reason:
                    finish = str(cand.finish_reason)
                for part in (cand.content.parts if cand and cand.content and cand.content.parts else []):
                    parts.append(part)  # verbatim: thought signatures must round-trip
                    if part.text and not part.thought:
                        text += part.text
                        emitted = True
                        await on_text(part.text)
        return {"parts": parts, "text": text, "last": last, "finish": finish, "blocked": blocked, "emitted": emitted}

    async def step(self, on_text: Callable[[str], Awaitable[None]]) -> dict:
        """Returns {text, tool_calls, finish_reason, usage, model, blocked_reason}."""
        chain = self.health.order(self.models)
        if chain[0] != self.models[0]:
            self.on_notice(f"Gemini {self.models[0]} is cooling down after recent errors; using {chain[0]}")
        last_err: BaseException | None = None
        emitted_any = False

        async def tracked(delta: str) -> None:
            nonlocal emitted_any
            emitted_any = True
            await on_text(delta)

        for i, model in enumerate(chain):
            attempts = FALLBACK_ATTEMPTS_LAST_MODEL if i == len(chain) - 1 else 1
            for attempt in range(1, attempts + 1):
                try:
                    r = await self._stream_once(model, tracked)
                except asyncio.CancelledError:
                    raise
                except Exception as err:
                    if emitted_any:  # retrying after text reached the user would duplicate it
                        raise LlmError(f"Gemini {model} failed mid-reply: {_describe(err)}") from err
                    kind = _classify(err)
                    if kind == "fatal":
                        raise LlmError(f"Gemini {model}: {err}") from err
                    last_err = err
                    self.health.mark_bad(model, _describe(err))
                    if kind == "next-model" or attempt == attempts:
                        if i + 1 < len(chain):
                            self.on_notice(f"Gemini {model} unavailable ({_describe(err)}); falling back to {chain[i + 1]}")
                        break
                    self.on_notice(f"Gemini {model} {_describe(err)}; retrying (attempt {attempt + 1}/{attempts})")
                    await asyncio.sleep(0.8 * attempt)
                    continue

                tool_calls = []
                for p in r["parts"]:
                    fc = p.function_call
                    if fc and fc.name:
                        fc.id = fc.id or str(uuid.uuid4())  # mint missing ids so the response can reference them
                        tool_calls.append({"id": fc.id, "name": fc.name, "args": dict(fc.args or {})})
                if r["parts"]:
                    self.contents.append(types.Content(role="model", parts=r["parts"]))
                self.health.mark_good(model)
                if model != self.models[0]:  # later steps stay on the model that worked
                    self.models = [model] + [m for m in self.models if m != model]
                blocked = r["blocked"]
                if r["finish"] and any(k in r["finish"] for k in ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED")):
                    blocked = blocked or r["finish"]
                return {"text": r["text"], "tool_calls": tool_calls, "finish_reason": r["finish"], "usage": _usage(r["last"]),
                        "model": model, "blocked_reason": blocked}
        raise LlmError(f"Gemini unavailable (tried {', '.join(chain)}): {_describe(last_err) if last_err else 'no response'}")

    def add_tool_results(self, results: list[dict]) -> None:
        """results: [{call, output, is_error}]"""
        self.contents.append(types.Content(role="user", parts=[
            types.Part(function_response=types.FunctionResponse(
                id=r["call"]["id"], name=r["call"]["name"],
                response={"error": r["output"]} if r.get("is_error") else {"output": r["output"]},
            ))
            for r in results
        ]))


class GeminiProvider:
    id = "gemini"

    def __init__(self, api_key: str):
        # Our own retries replace the SDK's minute-long backoff loop.
        self.client = genai.Client(api_key=api_key, http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)))
        self.health = ModelHealth()

    def start_turn(self, **kwargs) -> GeminiTurn:
        return GeminiTurn(self.client, self.health, **kwargs)

    async def generate(self, *, model: str, system: str, prompt: str, fallback_models: list[str] | None = None,
                       json_schema: dict | None = None) -> dict:
        """Non-streamed call with the same fallback chain. Returns {text, usage, model}."""
        chain = self.health.order([model] + [m for m in (fallback_models or []) if m != model])
        last_err: BaseException | None = None
        for i, m in enumerate(chain):
            attempts = FALLBACK_ATTEMPTS_LAST_MODEL if i == len(chain) - 1 else 1
            for attempt in range(1, attempts + 1):
                config = types.GenerateContentConfig(system_instruction=system, thinking_config=_thinking(m, "minimal"))
                if json_schema:
                    config.response_mime_type = "application/json"
                    config.response_json_schema = json_schema
                try:
                    res = await asyncio.wait_for(self.client.aio.models.generate_content(model=m, contents=prompt, config=config), CALL_TIMEOUT_S)
                    self.health.mark_good(m)
                    return {"text": res.text or "", "usage": _usage(res), "model": m}
                except asyncio.CancelledError:
                    raise
                except Exception as err:
                    kind = _classify(err)
                    if kind == "fatal":
                        raise LlmError(f"Gemini {m}: {err}") from err
                    last_err = err
                    self.health.mark_bad(m, _describe(err))
                    if kind == "next-model":
                        break
                    if attempt < attempts:
                        await asyncio.sleep(0.8 * attempt)
        raise LlmError(f"Gemini unavailable (tried {', '.join(chain)}): {_describe(last_err) if last_err else 'no response'}")
