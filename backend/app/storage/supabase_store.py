"""Supabase (PostgREST) store. Uses the service-role key, so it must only ever run server-side."""

from postgrest.exceptions import APIError
from supabase import AsyncClient, acreate_client

NUMERIC = {"frustration_score", "urgency_score", "confidence"}


def _num(row: dict | None) -> dict | None:
    """Postgres numeric columns come back as strings; the UI expects numbers."""
    if row is None:
        return None
    return {k: (float(v) if k in NUMERIC and v is not None else v) for k, v in row.items()}


def _event(row: dict) -> dict:
    out = {"id": row["id"], "type": row["type"], "level": row["level"], "data": row["data"], "at": row["created_at"]}
    if row.get("label"):
        out["label"] = row["label"]
    if row.get("duration_ms") is not None:
        out["duration_ms"] = row["duration_ms"]
    return out


class SupabaseStore:
    kind = "supabase"

    def __init__(self, client: AsyncClient):
        self.db = client

    @classmethod
    async def connect(cls, url: str, service_role_key: str) -> "SupabaseStore":
        return cls(await acreate_client(url, service_role_key))

    def _t(self, name: str):
        return self.db.table(name)

    async def _one(self, query) -> dict | None:
        res = await query.limit(1).execute()
        return res.data[0] if res.data else None

    async def get_or_create_primary_conversation(self) -> dict:
        found = await self._one(self._t("conversations").select("*").eq("is_primary", True))
        if found:
            return found
        try:
            res = await self._t("conversations").insert({"is_primary": True, "title": "Conversation"}).execute()
            return res.data[0]
        except APIError as err:
            if err.code == "23505":  # another process created it first
                return await self.get_or_create_primary_conversation()
            raise

    async def update_conversation(self, conversation_id: str, patch: dict) -> None:
        await self._t("conversations").update(patch).eq("id", conversation_id).execute()

    async def list_messages(self, conversation_id: str, limit: int, before: str | None = None) -> list[dict]:
        q = self._t("messages").select("*").eq("conversation_id", conversation_id).order("created_at", desc=True).limit(limit)
        if before:
            q = q.lt("created_at", before)
        return list(reversed((await q.execute()).data))

    async def list_messages_since(self, conversation_id: str, since: str | None, limit: int) -> list[dict]:
        q = self._t("messages").select("*").eq("conversation_id", conversation_id).order("created_at").limit(limit)
        if since:
            q = q.gt("created_at", since)
        return (await q.execute()).data

    async def find_message_by_client_id(self, conversation_id: str, client_message_id: str) -> dict | None:
        return await self._one(self._t("messages").select("*").eq("conversation_id", conversation_id).eq("client_message_id", client_message_id))

    async def insert_message(self, message: dict) -> dict:
        return (await self._t("messages").insert(message).execute()).data[0]

    async def update_message(self, message_id: str, patch: dict) -> None:
        await self._t("messages").update(patch).eq("id", message_id).execute()

    async def insert_sentiment_event(self, event: dict) -> dict:
        return _num((await self._t("sentiment_events").insert(event).execute()).data[0])

    async def list_sentiment_events(self, conversation_id: str, limit: int) -> list[dict]:
        q = self._t("sentiment_events").select("*").eq("conversation_id", conversation_id).order("created_at", desc=True).limit(limit)
        return [_num(r) for r in reversed((await q.execute()).data)]

    async def insert_behaviour_event(self, event: dict) -> dict:
        return (await self._t("behaviour_events").insert(event).execute()).data[0]

    async def list_behaviour_events(self, conversation_id: str, limit: int) -> list[dict]:
        q = self._t("behaviour_events").select("*").eq("conversation_id", conversation_id).order("created_at", desc=True).limit(limit)
        return list(reversed((await q.execute()).data))

    async def insert_tool_execution(self, record: dict) -> None:
        await self._t("tool_executions").insert(record).execute()

    async def update_tool_execution(self, execution_id: str, patch: dict) -> None:
        await self._t("tool_executions").update(patch).eq("id", execution_id).execute()

    async def list_tool_executions(self, conversation_id: str, limit: int) -> list[dict]:
        q = self._t("tool_executions").select("*").eq("conversation_id", conversation_id).order("created_at", desc=True).limit(limit)
        return list(reversed((await q.execute()).data))

    async def get_state(self, conversation_id: str) -> dict | None:
        return _num(await self._one(self._t("conversation_state").select("*").eq("conversation_id", conversation_id)))

    async def save_state(self, state: dict) -> None:
        row = {k: v for k, v in state.items() if k != "updated_at"}
        await self._t("conversation_state").upsert(row, on_conflict="conversation_id").execute()

    async def get_settings(self) -> dict | None:
        return await self._one(self._t("agent_settings").select("*").order("updated_at", desc=True))

    async def save_settings(self, settings: dict) -> dict:
        row = {k: v for k, v in settings.items() if k != "updated_at"}
        return (await self._t("agent_settings").upsert(row).execute()).data[0]

    async def insert_agent_event(self, conversation_id: str, event: dict) -> None:
        await self._t("agent_events").insert({
            "id": event["id"], "conversation_id": conversation_id, "type": event["type"], "label": event.get("label"),
            "level": event.get("level", "info"), "data": event.get("data") or {}, "duration_ms": event.get("duration_ms"),
            "created_at": event["at"],
        }).execute()

    async def list_agent_events(self, conversation_id: str, limit: int) -> list[dict]:
        q = self._t("agent_events").select("*").eq("conversation_id", conversation_id).order("created_at", desc=True).limit(limit)
        return [_event(r) for r in reversed((await q.execute()).data)]

    async def clear_conversation(self, conversation_id: str) -> None:
        for table in ("agent_events", "tool_executions", "behaviour_events", "sentiment_events", "messages", "conversation_state"):
            await self._t(table).delete().eq("conversation_id", conversation_id).execute()
        await self.update_conversation(conversation_id, {"summary": None, "summarized_until": None, "status": "active"})


async def create_store(cfg) -> "SupabaseStore | object":
    """Supabase when configured, the in-memory store when STORAGE=memory."""
    if cfg.storage == "memory":
        from .memory_store import MemoryStore

        return MemoryStore()
    if not (cfg.supabase_url and cfg.supabase_key):
        raise RuntimeError("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are required (or set STORAGE=memory for a non-persistent dev run).")
    return await SupabaseStore.connect(cfg.supabase_url, cfg.supabase_key)
