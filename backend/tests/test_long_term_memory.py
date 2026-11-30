import asyncio
import json

import pytest

from app.memory.long_term_memory import LongTermMemoryStore, ServiceEvent, UserProfile


class FakeCollection:
    def __init__(self):
        self.rows = {}
        self.last_query = None

    def upsert(self, ids, documents, metadatas):
        for row_id, document, metadata in zip(ids, documents, metadatas):
            self.rows[row_id] = {"document": document, "metadata": metadata}

    def get(self, ids):
        rows = [self.rows[row_id] for row_id in ids if row_id in self.rows]
        return {"documents": [row["document"] for row in rows]}

    def delete(self, ids):
        for row_id in ids:
            self.rows.pop(row_id, None)

    def query(self, **kwargs):
        self.last_query = kwargs
        user_id = kwargs["where"]["user_id"]
        documents = [
            row["document"]
            for row in self.rows.values()
            if row["metadata"]["user_id"] == user_id
        ][: kwargs["n_results"]]
        return {"documents": [documents]}


def test_user_profile_has_one_deterministic_document_per_user():
    profiles = FakeCollection()
    store = LongTermMemoryStore(profiles, FakeCollection())
    profile = UserProfile(
        user_id="user-1",
        preferred_name="小蔡",
        service_preferences=["短信联系", "短信联系"],
    )

    asyncio.run(store.upsert_profile(profile))
    loaded = asyncio.run(store.get_profile("user-1"))

    assert list(profiles.rows) == [store.profile_doc_id("user-1")]
    assert loaded == profile
    assert loaded.service_preferences == ["短信联系"]


def test_service_event_requires_resolution_when_resolved():
    with pytest.raises(ValueError, match="resolution"):
        ServiceEvent(
            event_id="event-1",
            user_id="user-1",
            subject="退款到账",
            description="退款仍未到账",
            status="resolved",
        )


def test_service_event_store_filters_by_user_id():
    events = FakeCollection()
    store = LongTermMemoryStore(FakeCollection(), events)
    own_event = ServiceEvent(
        event_id="event-1",
        user_id="user-1",
        subject="物流签收异议",
        description="包裹显示签收但没有收到",
        source_request_ids=["req-1"],
    )
    other_event = ServiceEvent(
        event_id="event-2",
        user_id="user-2",
        subject="退款到账",
        description="退款仍未到账",
    )
    asyncio.run(store.upsert_event(own_event))
    asyncio.run(store.upsert_event(other_event))

    loaded = asyncio.run(store.search_events("user-1", "包裹没收到", top_k=5))

    assert loaded == [own_event]
    assert events.last_query == {
        "query_texts": ["包裹没收到"],
        "n_results": 5,
        "where": {"user_id": "user-1"},
    }
    stored = json.loads(events.rows["event-1"]["document"])
    assert "conv_id" not in stored
    assert "type" not in stored
    assert "related_entities" not in stored
