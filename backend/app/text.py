"""Small text helpers shared by the frustration engine, context builder and tool registry."""

import json
import re
import unicodedata
import uuid
from datetime import datetime, timezone

_STOPWORDS = set(
    "a an the is are was were be been to of in on for and or but it this that i me my you your we our with at by "
    "from as do does did not no yes please can could would should will just so what how why when where which who "
    "hai hain ka ki ke ko se me mein ye yeh wo woh kya kaise kyun aur bhi to toh na nahi".split()
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text.lower())
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def content_tokens(text: str) -> set[str]:
    return {t for t in normalize(text).split(" ") if len(t) > 1 and t not in _STOPWORDS}


def similarity(a: str, b: str) -> float:
    """Jaccard similarity of content words, 0..1."""
    ta, tb = content_tokens(a), content_tokens(b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    return inter / (len(ta) + len(tb) - inter)


def action_signature(tool: str, args: object) -> str:
    """Stable id for a tool call, used to spot repeated identical actions."""
    return f"{tool}:{json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)}"


def truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[:limit]}\n…[truncated {len(text) - limit} chars]"


def clamp(n: float, lo: float = 0, hi: float = 100) -> float:
    return max(lo, min(hi, n))


def new_id() -> str:
    return str(uuid.uuid4())


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
