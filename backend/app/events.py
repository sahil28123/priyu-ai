"""EventBus: every runtime event goes to connected UI streams (SSE); timeline events are also persisted.

Event shape (same as the web app expects): {id, type, data, at, label?, level?, duration_ms?}.
Events with a `label` appear in the dashboard's execution timeline.
"""

import asyncio
import logging

from .text import new_id, now_iso

log = logging.getLogger("agent")

EPHEMERAL = {"message.delta"}  # streamed to the UI, never stored


class EventBus:
    def __init__(self, store, conversation_id) -> None:
        self.store = store
        self.conversation_id = conversation_id  # callable: the id can only be known after startup
        self._subscribers: set[asyncio.Queue] = set()
        self._pending: set[asyncio.Task] = set()

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=5000)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subscribers.discard(q)

    def emit(self, type: str, data, *, label: str | None = None, level: str | None = None, duration_ms: float | None = None) -> dict:
        event = {"id": new_id(), "type": type, "data": data, "at": now_iso()}
        if label:
            event["label"] = label
        if level:
            event["level"] = level
        if duration_ms is not None:
            event["duration_ms"] = round(duration_ms)
        for q in list(self._subscribers):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:  # a stuck client must not block the agent
                self._subscribers.discard(q)
        if type not in EPHEMERAL:
            task = asyncio.create_task(self._persist(event))
            self._pending.add(task)
            task.add_done_callback(self._pending.discard)
        if label:
            log.info(label)  # labels only: never log message bodies
        return event

    async def _persist(self, event: dict) -> None:
        try:
            await self.store.insert_agent_event(self.conversation_id(), event)
        except Exception as err:
            log.warning("failed to persist event %s: %s", event["type"], err)

    async def drain(self) -> None:
        """Wait for pending persistence writes (used by tests and shutdown)."""
        if self._pending:
            await asyncio.gather(*self._pending, return_exceptions=True)
