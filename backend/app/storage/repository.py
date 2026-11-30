"""Persistence interface. Supabase is the real store; MemoryStore is for tests and `STORAGE=memory`.

Rows are plain dicts shaped exactly like the JSON the web app receives.
"""

from typing import Protocol

from ..text import now_iso


class Repository(Protocol):
    kind: str  # "supabase" | "memory"

    async def get_or_create_primary_conversation(self) -> dict: ...
    async def update_conversation(self, conversation_id: str, patch: dict) -> None: ...

    async def list_messages(self, conversation_id: str, limit: int, before: str | None = None) -> list[dict]:
        """Most recent `limit` messages, oldest first."""
    async def list_messages_since(self, conversation_id: str, since: str | None, limit: int) -> list[dict]:
        """Messages created after `since` (exclusive), oldest first."""
    async def find_message_by_client_id(self, conversation_id: str, client_message_id: str) -> dict | None: ...
    async def insert_message(self, message: dict) -> dict: ...
    async def update_message(self, message_id: str, patch: dict) -> None: ...

    async def insert_sentiment_event(self, event: dict) -> dict: ...
    async def list_sentiment_events(self, conversation_id: str, limit: int) -> list[dict]: ...
    async def insert_behaviour_event(self, event: dict) -> dict: ...
    async def list_behaviour_events(self, conversation_id: str, limit: int) -> list[dict]: ...

    async def insert_tool_execution(self, record: dict) -> None: ...
    async def update_tool_execution(self, execution_id: str, patch: dict) -> None: ...
    async def list_tool_executions(self, conversation_id: str, limit: int) -> list[dict]: ...

    async def get_state(self, conversation_id: str) -> dict | None: ...
    async def save_state(self, state: dict) -> None: ...

    async def get_settings(self) -> dict | None: ...
    async def save_settings(self, settings: dict) -> dict: ...

    async def insert_agent_event(self, conversation_id: str, event: dict) -> None: ...
    async def list_agent_events(self, conversation_id: str, limit: int) -> list[dict]: ...

    async def clear_conversation(self, conversation_id: str) -> None:
        """Developer reset: wipes history but keeps the same conversation id."""


def initial_state(conversation_id: str) -> dict:
    return {
        "conversation_id": conversation_id,
        "frustration_score": 0,
        "urgency_score": 0,
        "current_mode": "normal",
        "messages_in_mode": 0,
        "unresolved_issues": [],
        "previously_provided_info": {},
        "failed_actions": [],
        "pending_actions": [],
        "current_task": None,
        "human_takeover": False,
        "handover_summary": None,
        "updated_at": now_iso(),
    }
