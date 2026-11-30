import asyncio
import os
import uuid
from urllib.parse import quote

import pytest


pytestmark = pytest.mark.skipif(
    os.getenv("ECHOMIND_RUN_INTEGRATION") != "1",
    reason="set ECHOMIND_RUN_INTEGRATION=1 with Redis and ChromaDB available",
)


def test_real_redis_chroma_memory_v2_and_legacy_isolation():
    import chromadb

    from app.memory.conversation_memory import MemoryManager, MsgRole
    from app.memory.long_term_memory import ServiceEvent, UserProfile

    class TextBlock:
        type = "text"

        def __init__(self, text):
            self.text = text

    class FakeMessages:
        async def create(self, **kwargs):
            return type("Response", (), {"content": [TextBlock("固定压缩摘要")]})()

    class FakeClient:
        messages = FakeMessages()

    async def scenario():
        marker = uuid.uuid4().hex
        user_id = f"integration-user-{marker}"
        other_user = f"integration-other-{marker}"
        conv_id = f"integration-conv-{marker}"
        event_id = f"integration-event-{marker}"
        other_event_id = f"integration-other-event-{marker}"
        redis_url = os.getenv("TEST_REDIS_URL")
        if not redis_url:
            redis_password = quote(os.environ["REDIS_PASSWORD"], safe="")
            redis_url = f"redis://:{redis_password}@redis:6379/0"
        chroma_host = os.getenv("TEST_CHROMA_HOST", "chromadb")
        chroma_port = int(os.getenv("TEST_CHROMA_PORT", "8000"))
        manager = MemoryManager(
            redis_url=redis_url,
            chroma_host=chroma_host,
            chroma_port=chroma_port,
            chroma_path="/tmp/shopmind-memory-integration",
            api_key="integration-test-placeholder",
            model="integration-test-model",
        )
        manager._client = FakeClient()
        chroma = chromadb.HttpClient(
            host=chroma_host,
            port=chroma_port,
            settings=chromadb.Settings(anonymized_telemetry=False),
        )
        legacy = chroma.get_or_create_collection("episodic")
        legacy_count_before = legacy.count()
        try:
            profile = UserProfile(
                user_id=user_id,
                preferred_name="集成测试用户",
                service_preferences=["短信联系"],
            )
            own_event = ServiceEvent(
                event_id=event_id,
                user_id=user_id,
                subject="物流签收异议",
                description="包裹显示签收但用户未收到",
                source_request_ids=["integration-request"],
            )
            other_event = ServiceEvent(
                event_id=other_event_id,
                user_id=other_user,
                subject="物流签收异议",
                description="另一位用户的包裹显示签收但未收到",
            )
            await manager._long_term.upsert_profile(profile)
            await manager._long_term.upsert_event(own_event)
            await manager._long_term.upsert_event(other_event)

            loaded_profile = await manager._long_term.get_profile(user_id)
            matches = await manager._long_term.search_events(
                user_id, "包裹显示签收但是没收到", top_k=5
            )
            assert loaded_profile == profile
            assert matches
            assert all(event.user_id == user_id for event in matches)
            assert any(event.event_id == event_id for event in matches)

            for index in range(15):
                role = MsgRole.USER if index % 2 == 0 else MsgRole.ASSISTANT
                await manager.add_message(user_id, conv_id, role, f"集成消息{index}")

            recent = await manager._get_working_memory(user_id, conv_id)
            summary_key = manager._summary_key(user_id, conv_id)
            summary = await manager._redis.get(summary_key)
            assert len(recent) == 5
            assert [message.content for message in recent] == [
                f"集成消息{index}" for index in range(10, 15)
            ]
            assert summary == "固定压缩摘要"
            assert 86000 <= await manager._redis.ttl(summary_key) <= 86400
            assert 86000 <= await manager._redis.ttl(
                manager._wm_key(user_id, conv_id)
            ) <= 86400
            assert legacy.count() == legacy_count_before
        finally:
            await manager._long_term.delete_profile(user_id)
            await manager._long_term.delete_event(event_id)
            await manager._long_term.delete_event(other_event_id)
            await manager._redis.delete(manager._wm_key(user_id, conv_id))
            await manager._redis.delete(manager._summary_key(user_id, conv_id))
            await manager.close()

    asyncio.run(scenario())


@pytest.mark.skipif(
    os.getenv("ECHOMIND_RUN_LIVE_MEMORY") != "1",
    reason="set ECHOMIND_RUN_LIVE_MEMORY=1 to call the configured LLM",
)
def test_live_extraction_reconciliation_and_chroma_update():
    from app.memory.conversation_memory import MemoryManager
    from app.memory.long_term_memory import ServiceEvent

    async def scenario():
        marker = uuid.uuid4().hex
        user_id = f"live-memory-user-{marker}"
        event_id = f"live-memory-event-{marker}"
        request_id = f"live-memory-request-{marker}"
        redis_password = quote(os.environ["REDIS_PASSWORD"], safe="")
        manager = MemoryManager(
            redis_url=f"redis://:{redis_password}@redis:6379/0",
            chroma_host="chromadb",
            chroma_port=8000,
            chroma_path="/tmp/shopmind-memory-live",
            api_key=os.environ["ANTHROPIC_API_KEY"],
            base_url=os.getenv("ANTHROPIC_BASE_URL") or None,
            model=os.environ["ANTHROPIC_MODEL"],
        )
        await manager._long_term.upsert_event(ServiceEvent(
            event_id=event_id,
            user_id=user_id,
            subject="物流签收异议",
            description="包裹显示签收但用户未收到",
            source_request_ids=["previous-request"],
        ))
        try:
            await manager.process_long_term_memory(
                user_id=user_id,
                request_id=request_id,
                user_message="找到了，在物业",
                assistant_response="太好了，确认包裹已经在物业找到。",
                previous_messages=[
                    {"role": "user", "content": "快递显示签收了，但我没收到"},
                    {"role": "assistant", "content": "建议先联系物业和代收点核实。"},
                ],
            )
            updated = await manager._long_term.get_event(event_id)
            assert updated is not None
            assert updated.status == "resolved"
            assert updated.resolution
            assert updated.source_request_ids == ["previous-request", request_id]
        finally:
            await manager._long_term.delete_event(event_id)
            await manager.close()

    asyncio.run(scenario())
