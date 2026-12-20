"""
chatbot/memory.py - Thread-safe, per-user isolated conversation memory.

Stores chat conversations in a Python dictionary organized strictly by:
    owner_id (from Flask HTTP-only signed session cookie)
      -> session_id (UUID for each chat thread)
          -> session record (metadata + ordered message list)

Because every lookup requires BOTH owner_id and session_id, one user can never
read, continue, or clear another user's conversation even if they guess its ID.

Each message tracks an `in_memory` boolean:
- When Memory is ON: previous messages with `in_memory=True` are passed to
  ChatGroq as LangChain HumanMessage / AIMessage context.
- When Memory is OFF: zero previous messages are passed to ChatGroq, and the
  turn is marked `in_memory=False` so it stays visible in the UI transcript
  without leaking into future memory context if the user turns Memory back ON.
"""

from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


def _utc_now_iso() -> str:
    """Return current UTC time in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _make_title(first_message: str, max_length: int = 44) -> str:
    """Create a short, clean conversation title from the user's first question."""
    cleaned = " ".join((first_message or "").strip().split())
    if not cleaned:
        return "New Chat"
    if len(cleaned) <= max_length:
        return cleaned
    return cleaned[: max_length - 1].rstrip() + "…"


class ConversationMemoryManager:
    """In-memory session store with strict per-user isolation."""

    def __init__(
        self,
        max_context_messages: int = 20,
        max_sessions_per_owner: int = 50,
    ) -> None:
        self._lock = threading.RLock()
        self._store: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.max_context_messages = max(2, int(max_context_messages))
        self.max_sessions_per_owner = max(5, int(max_sessions_per_owner))

    def _get_owner_bucket(self, owner_id: str) -> Dict[str, Dict[str, Any]]:
        return self._store.setdefault(owner_id, {})

    def _evict_oldest_if_needed(self, bucket: Dict[str, Dict[str, Any]]) -> None:
        """Keep memory bounded by removing the oldest session if limit is exceeded."""
        while len(bucket) > self.max_sessions_per_owner:
            oldest_id = min(
                bucket.keys(),
                key=lambda sid: bucket[sid].get("updated_at", ""),
            )
            bucket.pop(oldest_id, None)

    def create_session(
        self,
        owner_id: str,
        user_type: str = "adult",
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create a brand-new isolated chat session for the given owner."""
        with self._lock:
            bucket = self._get_owner_bucket(owner_id)
            sid = session_id or str(uuid.uuid4())
            # Guarantee a unique ID inside this owner's bucket
            if sid in bucket:
                sid = str(uuid.uuid4())

            now = _utc_now_iso()
            record: Dict[str, Any] = {
                "session_id": sid,
                "owner_id": owner_id,
                "title": "New Chat",
                "user_type": user_type,
                "created_at": now,
                "updated_at": now,
                "messages": [],
            }
            bucket[sid] = record
            self._evict_oldest_if_needed(bucket)
            return self._public_summary(record)

    def ensure_session(
        self,
        owner_id: str,
        session_id: Optional[str],
        user_type: str = "adult",
    ) -> Dict[str, Any]:
        """
        Return the owner's existing session if found, otherwise create a new one.

        IMPORTANT: If session_id belongs to a DIFFERENT owner, we never access it
        and instead issue a fresh session under the current owner's namespace.
        """
        with self._lock:
            bucket = self._get_owner_bucket(owner_id)
            if session_id and session_id in bucket:
                record = bucket[session_id]
                record["user_type"] = user_type
                return record

            # Never reuse an ID that might belong to another owner anywhere
            safe_id = session_id if (session_id and not self._id_exists_other_owner(owner_id, session_id)) else str(uuid.uuid4())
            now = _utc_now_iso()
            record = {
                "session_id": safe_id,
                "owner_id": owner_id,
                "title": "New Chat",
                "user_type": user_type,
                "created_at": now,
                "updated_at": now,
                "messages": [],
            }
            bucket[safe_id] = record
            self._evict_oldest_if_needed(bucket)
            return record

    def _id_exists_other_owner(self, owner_id: str, session_id: str) -> bool:
        """Check whether session_id is already owned by another user."""
        for other_owner, bucket in self._store.items():
            if other_owner != owner_id and session_id in bucket:
                return True
        return False

    def session_belongs_to_other_owner(self, owner_id: str, session_id: str) -> bool:
        """Public helper for API validation to prevent cross-user access."""
        with self._lock:
            return self._id_exists_other_owner(owner_id, session_id)

    def get_session_messages(self, owner_id: str, session_id: str) -> Optional[Dict[str, Any]]:
        """Return full session details and message list if owned by owner_id."""
        with self._lock:
            bucket = self._store.get(owner_id)
            if not bucket or session_id not in bucket:
                return None
            record = bucket[session_id]
            return {
                **self._public_summary(record),
                "messages": [dict(msg) for msg in record["messages"]],
            }

    def list_sessions(self, owner_id: str) -> List[Dict[str, Any]]:
        """Return all sessions for this owner, sorted most-recently-updated first."""
        with self._lock:
            bucket = self._store.get(owner_id, {})
            # Only list conversations that have at least one message (or return all summaries)
            summaries = [
                self._public_summary(record)
                for record in bucket.values()
                if record["messages"]
            ]
            summaries.sort(key=lambda item: item["updated_at"], reverse=True)
            return summaries

    def get_langchain_history(
        self,
        owner_id: str,
        session_id: str,
    ) -> List[BaseMessage]:
        """
        Convert stored memory-enabled messages into LangChain message objects
        for ChatGroq contextual follow-ups.
        """
        with self._lock:
            bucket = self._store.get(owner_id)
            if not bucket or session_id not in bucket:
                return []

            memory_messages = [
                msg
                for msg in bucket[session_id]["messages"]
                if msg.get("in_memory", True)
            ]
            # Keep only the most recent window to stay fast and inside token limits
            recent = memory_messages[-self.max_context_messages :]

            lc_messages: List[BaseMessage] = []
            for msg in recent:
                if msg["role"] == "user":
                    lc_messages.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "assistant":
                    lc_messages.append(AIMessage(content=msg["content"]))
            return lc_messages

    def add_exchange(
        self,
        owner_id: str,
        session_id: str,
        user_message: str,
        assistant_message: str,
        user_type: str = "adult",
        include_in_memory: bool = True,
        safety_alert: Optional[Dict[str, Any]] = None,
        safety_note: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Save a completed user + assistant turn to the owner's session."""
        with self._lock:
            record = self.ensure_session(owner_id, session_id, user_type=user_type)
            now = _utc_now_iso()

            if record["title"] == "New Chat" and user_message.strip():
                record["title"] = _make_title(user_message)

            record["user_type"] = user_type
            record["updated_at"] = now

            record["messages"].append(
                {
                    "id": str(uuid.uuid4()),
                    "role": "user",
                    "content": user_message,
                    "user_type": user_type,
                    "timestamp": now,
                    "in_memory": bool(include_in_memory),
                }
            )
            record["messages"].append(
                {
                    "id": str(uuid.uuid4()),
                    "role": "assistant",
                    "content": assistant_message,
                    "user_type": user_type,
                    "timestamp": now,
                    "in_memory": bool(include_in_memory),
                    "safety_alert": safety_alert,
                    "safety_note": safety_note,
                }
            )

            return self._public_summary(record)

    def clear_session(
        self,
        owner_id: str,
        session_id: str,
        delete_record: bool = False,
    ) -> bool:
        """
        Clear conversation history for a single session owned by owner_id.
        Returns True if the session existed and was cleared; False otherwise.
        """
        with self._lock:
            bucket = self._store.get(owner_id)
            if not bucket or session_id not in bucket:
                return False

            if delete_record:
                bucket.pop(session_id, None)
            else:
                record = bucket[session_id]
                record["messages"] = []
                record["title"] = "New Chat"
                record["updated_at"] = _utc_now_iso()
            return True

    def get_active_memory_count(self, owner_id: str, session_id: str) -> int:
        """Return how many messages are currently eligible for LLM context."""
        with self._lock:
            bucket = self._store.get(owner_id)
            if not bucket or session_id not in bucket:
                return 0
            return sum(
                1 for msg in bucket[session_id]["messages"] if msg.get("in_memory", True)
            )

    @staticmethod
    def _public_summary(record: Dict[str, Any]) -> Dict[str, Any]:
        """Return session metadata safe to send to the browser (never leaks owner_id)."""
        return {
            "session_id": record["session_id"],
            "title": record["title"],
            "user_type": record["user_type"],
            "created_at": record["created_at"],
            "updated_at": record["updated_at"],
            "message_count": len(record["messages"]),
            "memory_message_count": sum(
                1 for msg in record["messages"] if msg.get("in_memory", True)
            ),
        }
