"""ShopMind V2 structured long-term memory."""
from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _string_list(values: Any) -> List[str]:
    if not isinstance(values, list):
        return []
    return list(dict.fromkeys(text for value in values if (text := str(value).strip())))


@dataclass
class UserProfile:
    """One fixed structured profile document for a user."""

    user_id: str
    preferred_name: str = ""
    communication_style: str = ""
    service_preferences: List[str] = field(default_factory=list)
    stable_facts: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        self.user_id = str(self.user_id).strip()
        if not self.user_id:
            raise ValueError("user_id must not be empty")
        self.preferred_name = str(self.preferred_name or "").strip()
        self.communication_style = str(self.communication_style or "").strip()
        self.service_preferences = _string_list(self.service_preferences)
        self.stable_facts = _string_list(self.stable_facts)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UserProfile":
        allowed = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in data.items() if key in allowed})


@dataclass
class ServiceEvent:
    """A user-specific business event remembered across conversations."""

    event_id: str
    user_id: str
    subject: str
    description: str
    status: str = "active"
    resolution: str = ""
    source_request_ids: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        self.event_id = str(self.event_id).strip()
        self.user_id = str(self.user_id).strip()
        self.subject = str(self.subject).strip()
        self.description = str(self.description).strip()
        self.status = str(self.status).strip().lower()
        self.resolution = str(self.resolution or "").strip()
        self.source_request_ids = _string_list(self.source_request_ids)
        if not self.event_id or not self.user_id:
            raise ValueError("event_id and user_id must not be empty")
        if not self.subject or not self.description:
            raise ValueError("subject and description must not be empty")
        if self.status not in {"active", "resolved"}:
            raise ValueError("status must be active or resolved")
        if self.status == "resolved" and not self.resolution:
            raise ValueError("resolved event must include a resolution")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ServiceEvent":
        allowed = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in data.items() if key in allowed})


class LongTermMemoryStore:
    """Chroma persistence boundary for V2 profiles and service events."""

    PROFILE_DOC_PREFIX = "user_profile_v2:"

    def __init__(self, profile_collection: Any, event_collection: Any):
        self._profiles = profile_collection
        self._events = event_collection

    @classmethod
    def profile_doc_id(cls, user_id: str) -> str:
        raw = json.dumps([cls.PROFILE_DOC_PREFIX, str(user_id)], ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    async def get_profile(self, user_id: str) -> Optional[UserProfile]:
        result = await asyncio.to_thread(self._profiles.get, ids=[self.profile_doc_id(user_id)])
        documents = result.get("documents") or []
        return UserProfile.from_dict(json.loads(documents[0])) if documents else None

    async def upsert_profile(self, profile: UserProfile) -> None:
        await asyncio.to_thread(
            self._profiles.upsert,
            ids=[self.profile_doc_id(profile.user_id)],
            documents=[json.dumps(profile.to_dict(), ensure_ascii=False)],
            metadatas=[{"user_id": profile.user_id, "updated_at": profile.updated_at}],
        )

    async def delete_profile(self, user_id: str) -> None:
        await asyncio.to_thread(self._profiles.delete, ids=[self.profile_doc_id(user_id)])

    async def get_event(self, event_id: str) -> Optional[ServiceEvent]:
        result = await asyncio.to_thread(self._events.get, ids=[event_id])
        documents = result.get("documents") or []
        return ServiceEvent.from_dict(json.loads(documents[0])) if documents else None

    async def upsert_event(self, event: ServiceEvent) -> None:
        await asyncio.to_thread(
            self._events.upsert,
            ids=[event.event_id],
            documents=[json.dumps(event.to_dict(), ensure_ascii=False)],
            metadatas=[{"user_id": event.user_id, "status": event.status, "updated_at": event.updated_at}],
        )

    async def delete_event(self, event_id: str) -> None:
        await asyncio.to_thread(self._events.delete, ids=[event_id])

    async def search_events(self, user_id: str, query: str, top_k: int = 5) -> List[ServiceEvent]:
        query = str(query).strip()
        if not query:
            return []
        result = await asyncio.to_thread(
            self._events.query,
            query_texts=[query], n_results=max(1, int(top_k)), where={"user_id": str(user_id)},
        )
        documents = result.get("documents") or []
        if documents and isinstance(documents[0], list):
            documents = documents[0]
        events: List[ServiceEvent] = []
        for document in documents:
            if not isinstance(document, str) or not document.strip():
                continue
            try:
                event = ServiceEvent.from_dict(json.loads(document))
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            if event.user_id == str(user_id):
                events.append(event)
        return events
