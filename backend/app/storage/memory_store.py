"""Non-persistent store for tests and `STORAGE=memory` dev runs. Mirrors SupabaseStore."""

import copy
from datetime import datetime, timedelta, timezone

from ..text import new_id


class MemoryStore:
    kind = "memory"

    def __init__(self) -> None:
        self.conversation: dict | None = None
        self.messages: list[dict] = []
        self.sentiment: list[dict] = []
        self.behaviour: list[dict] = []
        self.tools: list[dict] = []
        self.states: dict[str, dict] = {}
        self.settings: dict | None = None
        self.events: list[dict] = []
        self._clock = datetime.now(timezone.utc)

    def _stamp(self) -> str:
        """Strictly increasing timestamps keep ordering stable within a millisecond."""
        self._clock = max(self._clock + timedelta(milliseconds=1), datetime.now(timezone.utc))
        return self._clock.isoformat().replace("+00:00", "Z")

    async def get_or_create_primary_conversation(self) -> dict:
        if not self.conversation:
            at = self._stamp()
            self.conversation = {"id": new_id(), "title": "Conversation", "status": "active", "summary": None,
                                 "summarized_until": None, "created_at": at, "updated_at": at}
        return dict(self.conversation)

    async def update_conversation(self, conversation_id: str, patch: dict) -> None:
        if self.conversation and self.conversation["id"] == conversation_id:
            self.conversation.update(patch, updated_at=self._stamp())

    async def list_messages(self, conversation_id: str, limit: int, before: str | None = None) -> list[dict]:
        rows = [m for m in self.messages if m["conversation_id"] == conversation_id and (not before or m["created_at"] < before)]
        return copy.deepcopy(rows[-limit:])

    async def list_messages_since(self, conversation_id: str, since: str | None, limit: int) -> list[dict]:
        rows = [m for m in self.messages if m["conversation_id"] == conversation_id and (not since or m["created_at"] > since)]
        return copy.deepcopy(rows[:limit])

    async def find_message_by_client_id(self, conversation_id: str, client_message_id: str) -> dict | None:
        return next((copy.deepcopy(m) for m in self.messages
                     if m["conversation_id"] == conversation_id and m.get("client_message_id") == client_message_id), None)

    async def insert_message(self, message: dict) -> dict:
        row = {"client_message_id": None, "metadata": {}, **copy.deepcopy(message), "id": message.get("id") or new_id(), "created_at": self._stamp()}
        self.messages.append(row)
        return copy.deepcopy(row)

    async def update_message(self, message_id: str, patch: dict) -> None:
        for m in self.messages:
            if m["id"] == message_id:
                m.update(copy.deepcopy(patch))

    async def insert_sentiment_event(self, event: dict) -> dict:
        row = {**event, "id": new_id(), "created_at": self._stamp()}
        self.sentiment.append(row)
        return row

    async def list_sentiment_events(self, conversation_id: str, limit: int) -> list[dict]:
        return [e for e in self.sentiment if e["conversation_id"] == conversation_id][-limit:]

    async def insert_behaviour_event(self, event: dict) -> dict:
        row = {**event, "id": new_id(), "created_at": self._stamp()}
        self.behaviour.append(row)
        return row

    async def list_behaviour_events(self, conversation_id: str, limit: int) -> list[dict]:
        return [e for e in self.behaviour if e["conversation_id"] == conversation_id][-limit:]

    async def insert_tool_execution(self, record: dict) -> None:
        self.tools.append({**record, "created_at": self._stamp()})

    async def update_tool_execution(self, execution_id: str, patch: dict) -> None:
        for t in self.tools:
            if t["id"] == execution_id:
                t.update(patch)

    async def list_tool_executions(self, conversation_id: str, limit: int) -> list[dict]:
        return [t for t in self.tools if t["conversation_id"] == conversation_id][-limit:]

    async def get_state(self, conversation_id: str) -> dict | None:
        s = self.states.get(conversation_id)
        return copy.deepcopy(s) if s else None

    async def save_state(self, state: dict) -> None:
        self.states[state["conversation_id"]] = copy.deepcopy({**state, "updated_at": self._stamp()})

    async def get_settings(self) -> dict | None:
        return copy.deepcopy(self.settings)

    async def save_settings(self, settings: dict) -> dict:
        self.settings = copy.deepcopy({**settings, "updated_at": self._stamp()})
        return copy.deepcopy(self.settings)

    async def insert_agent_event(self, conversation_id: str, event: dict) -> None:
        self.events.append(event)
        del self.events[:-2000]

    async def list_agent_events(self, conversation_id: str, limit: int) -> list[dict]:
        return self.events[-limit:]

    async def clear_conversation(self, conversation_id: str) -> None:
        keep = lambda rows: [r for r in rows if r["conversation_id"] != conversation_id]  # noqa: E731
        self.messages, self.sentiment, self.behaviour, self.tools = keep(self.messages), keep(self.sentiment), keep(self.behaviour), keep(self.tools)
        self.events = []
        self.states.pop(conversation_id, None)
        await self.update_conversation(conversation_id, {"summary": None, "summarized_until": None, "status": "active"})
