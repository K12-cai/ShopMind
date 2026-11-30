import asyncio

from app.memory.long_term_memory import ServiceEvent, UserProfile
from app.memory.memory_processor import (
    EventCandidate,
    MemoryCandidateExtractor,
    MemoryCandidates,
    MemoryReconciler,
    ProfileCandidate,
)


class TextBlock:
    type = "text"

    def __init__(self, text):
        self.text = text


class FakeMessages:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return type("Response", (), {"content": [TextBlock(self.payload)]})()


class SequencedMessages:
    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        payload = self.payloads.pop(0)
        return type("Response", (), {"content": [TextBlock(payload)]})()


class FakeClient:
    def __init__(self, payload):
        self.messages = FakeMessages(payload)


class SequencedClient:
    def __init__(self, payloads):
        self.messages = SequencedMessages(payloads)


class FakeStore:
    def __init__(self, profile=None, events=None):
        self.profile = profile
        self.events = {event.event_id: event for event in events or []}
        self.search_calls = []
        self.deleted = []

    async def get_profile(self, user_id):
        return self.profile if self.profile and self.profile.user_id == user_id else None

    async def upsert_profile(self, profile):
        self.profile = profile

    async def get_event(self, event_id):
        return self.events.get(event_id)

    async def upsert_event(self, event):
        self.events[event.event_id] = event

    async def delete_event(self, event_id):
        self.deleted.append(event_id)
        self.events.pop(event_id, None)

    async def search_events(self, user_id, query, top_k=5):
        self.search_calls.append((user_id, query, top_k))
        return list(self.events.values())[:top_k]


def test_pure_social_message_skips_llm_but_short_resolution_does_not():
    client = FakeClient('{"profile_candidates": [], "event_candidates": []}')
    extractor = MemoryCandidateExtractor(client, "model")

    skipped = asyncio.run(extractor.extract("谢谢！", "不客气", []))

    assert skipped.empty
    assert client.messages.calls == []
    assert extractor.should_skip("找到了") is False
    assert extractor.should_skip("到账了") is False
    assert extractor.should_skip("能登录了") is False


def test_extraction_uses_only_last_five_history_messages_for_context():
    payload = """结果如下：```json
    {
      "profile_candidates": [],
      "event_candidates": [{
        "subject": "物流签收异议",
        "description": "此前未收到的包裹已在物业找到",
        "status": "resolved",
        "resolution": "包裹在物业找到",
        "evidence": "找到了，在物业"
      }]
    }
    ```"""
    client = FakeClient(payload)
    extractor = MemoryCandidateExtractor(client, "model")
    history = [
        {"role": "user", "content": f"历史消息{i}"}
        for i in range(7)
    ]

    result = asyncio.run(extractor.extract(
        "找到了，在物业",
        "太好了，包裹已经找到了。",
        history,
    ))

    assert len(result.event_candidates) == 1
    assert result.event_candidates[0].status == "resolved"
    prompt = client.messages.calls[0]["messages"][0]["content"]
    assert "历史消息0" not in prompt
    assert "历史消息1" not in prompt
    assert "历史消息2" in prompt
    assert "历史消息6" in prompt
    assert "当前用户消息" in prompt
    assert "当前Agent最终回复" in prompt
    assert "Redis摘要" not in prompt
    assert "意图实体" not in prompt


def test_invalid_candidates_are_removed_before_reconciliation():
    payload = """{
      "profile_candidates": [
        {"field": "unknown", "value": "不允许的字段"},
        {"field": "service_preferences", "value": "短信联系", "evidence": "以后发短信"}
      ],
      "event_candidates": [
        {"subject": "退款", "description": "退款到了", "status": "resolved", "resolution": ""},
        {"subject": "退款", "description": "退款仍未到账", "status": "active", "resolution": ""}
      ]
    }"""
    extractor = MemoryCandidateExtractor(FakeClient(payload), "model")

    result = asyncio.run(extractor.extract("以后发短信，退款还没到", "请耐心等待", []))

    assert [item.field for item in result.profile_candidates] == ["service_preferences"]
    assert [item.description for item in result.event_candidates] == ["退款仍未到账"]


def test_reconciler_uses_one_decision_call_and_adds_profile_and_event():
    decision = """{
      "profile_action": {
        "action": "ADD",
        "changes": {"service_preferences": ["短信联系"]},
        "delete_fields": []
      },
      "event_actions": [{
        "action": "ADD",
        "candidate_index": 0,
        "target_event_id": "",
        "event": {"status": "active"}
      }]
    }"""
    client = FakeClient(decision)
    store = FakeStore()
    reconciler = MemoryReconciler(client, "model", store)
    candidates = MemoryCandidates(
        profile_candidates=[ProfileCandidate("service_preferences", "短信联系")],
        event_candidates=[EventCandidate("物流签收异议", "包裹显示签收但未收到")],
    )

    result = asyncio.run(reconciler.reconcile("user-1", "req-1", candidates))

    assert result.decision_calls == 1
    assert result.applied == ["profile:ADD", "event:ADD"]
    assert len(client.messages.calls) == 1
    assert store.profile.user_id == "user-1"
    event = next(iter(store.events.values()))
    assert event.user_id == "user-1"
    assert event.source_request_ids == ["req-1"]
    assert store.search_calls == [
        ("user-1", "物流签收异议 包裹显示签收但未收到", 5)
    ]


def test_reconciler_rejects_cross_user_target_and_illegal_resolved_state():
    foreign = ServiceEvent(
        event_id="foreign-event",
        user_id="user-2",
        subject="退款",
        description="退款仍未到账",
    )
    decision = """{
      "profile_action": {"action": "IGNORE", "changes": {}, "delete_fields": []},
      "event_actions": [{
        "action": "UPDATE",
        "candidate_index": 0,
        "target_event_id": "foreign-event",
        "event": {"status": "resolved", "resolution": ""}
      }]
    }"""
    store = FakeStore(events=[foreign])
    reconciler = MemoryReconciler(FakeClient(decision), "model", store)
    candidates = MemoryCandidates(
        event_candidates=[EventCandidate("退款到账", "退款到账了吗")]
    )

    result = asyncio.run(reconciler.reconcile("user-1", "req-1", candidates))

    assert result.applied == []
    assert result.rejected == ["event:0:invalid_target"]
    assert store.events["foreign-event"].user_id == "user-2"


def test_event_update_preserves_system_fields_and_deduplicates_request_ids():
    existing = ServiceEvent(
        event_id="event-1",
        user_id="user-1",
        subject="物流签收异议",
        description="包裹显示签收但未收到",
        source_request_ids=["req-1"],
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )
    decision = """{
      "profile_action": {"action": "IGNORE", "changes": {}, "delete_fields": []},
      "event_actions": [{
        "action": "UPDATE",
        "candidate_index": 0,
        "target_event_id": "event-1",
        "event": {
          "event_id": "hacked",
          "user_id": "user-2",
          "status": "resolved",
          "resolution": "包裹在物业找到"
        }
      }]
    }"""
    store = FakeStore(events=[existing])
    reconciler = MemoryReconciler(FakeClient(decision), "model", store)
    candidates = MemoryCandidates(
        event_candidates=[
            EventCandidate(
                "物流签收异议",
                "包裹已经找到",
                status="resolved",
                resolution="包裹在物业找到",
            )
        ]
    )

    first = asyncio.run(reconciler.reconcile("user-1", "req-2", candidates))
    second = asyncio.run(reconciler.reconcile("user-1", "req-2", candidates))
    updated = store.events["event-1"]

    assert first.applied == ["event:UPDATE"]
    assert second.applied == ["event:UPDATE"]
    assert updated.event_id == "event-1"
    assert updated.user_id == "user-1"
    assert updated.created_at == "2026-01-01T00:00:00+00:00"
    assert updated.status == "resolved"
    assert updated.source_request_ids == ["req-1", "req-2"]


def test_profile_delete_clears_only_allowed_fields():
    existing = UserProfile(
        user_id="user-1",
        preferred_name="小蔡",
        service_preferences=["短信联系"],
        stable_facts=["常驻北京"],
    )
    decision = """{
      "profile_action": {
        "action": "DELETE",
        "changes": {"user_id": "user-2"},
        "delete_fields": ["preferred_name", "user_id"]
      },
      "event_actions": []
    }"""
    store = FakeStore(profile=existing)
    reconciler = MemoryReconciler(FakeClient(decision), "model", store)
    candidates = MemoryCandidates(
        profile_candidates=[ProfileCandidate("preferred_name", "不要再叫我小蔡")]
    )

    result = asyncio.run(reconciler.reconcile("user-1", "req-3", candidates))

    assert result.applied == ["profile:DELETE"]
    assert store.profile.user_id == "user-1"
    assert store.profile.preferred_name == ""
    assert store.profile.service_preferences == ["短信联系"]
    assert store.profile.stable_facts == ["常驻北京"]


def test_split_mode_uses_two_calls_only_when_both_memory_types_exist():
    profile_decision = """{
      "profile_action": {
        "action": "ADD",
        "changes": {"preferred_name": "小蔡"},
        "delete_fields": []
      },
      "event_actions": []
    }"""
    event_decision = """{
      "profile_action": {"action": "IGNORE", "changes": {}, "delete_fields": []},
      "event_actions": [{
        "action": "ADD",
        "candidate_index": 0,
        "target_event_id": "",
        "event": {"status": "active"}
      }]
    }"""
    client = SequencedClient([profile_decision, event_decision])
    store = FakeStore()
    reconciler = MemoryReconciler(client, "model", store, decision_mode="split")
    candidates = MemoryCandidates(
        profile_candidates=[ProfileCandidate("preferred_name", "小蔡")],
        event_candidates=[EventCandidate("退款到账", "退款仍未到账")],
    )

    result = asyncio.run(reconciler.reconcile("user-1", "req-4", candidates))

    assert result.decision_calls == 2
    assert result.applied == ["profile:ADD", "event:ADD"]
    assert len(client.messages.calls) == 2
    assert "只判断用户画像" in client.messages.calls[0]["messages"][0]["content"]
    assert "只判断业务事件" in client.messages.calls[1]["messages"][0]["content"]
