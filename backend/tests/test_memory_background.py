import asyncio
import json

from app.memory.conversation_memory import MemoryContext, MemoryManager, Message, MsgRole
from app.memory.long_term_memory import ServiceEvent, UserProfile
from app.memory.memory_processor import MemoryCandidates, ProfileCandidate


class FakeExtractor:
    def __init__(self, candidates=None, error=None):
        self.candidates = candidates or MemoryCandidates()
        self.error = error
        self.calls = []

    async def extract(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.candidates


class TextBlock:
    type = "text"

    def __init__(self, text):
        self.text = text


class FakeLLMMessages:
    def __init__(self, text):
        self.text = text

    async def create(self, **kwargs):
        return type("Response", (), {"content": [TextBlock(self.text)]})()


class FakeLLMClient:
    def __init__(self, text):
        self.messages = FakeLLMMessages(text)


class FakeReconciler:
    def __init__(self):
        self.calls = []

    async def reconcile(self, **kwargs):
        self.calls.append(kwargs)
        return type("Outcome", (), {"applied": [], "rejected": []})()


def _manager(extractor):
    manager = MemoryManager.__new__(MemoryManager)
    manager._candidate_extractor = extractor
    manager._memory_reconciler = FakeReconciler()
    manager._background_semaphore = asyncio.Semaphore(1)
    manager._background_tasks = set()
    manager.BACKGROUND_TIMEOUT_S = 1.0
    return manager


def test_process_uses_pre_turn_history_and_skips_judge_when_empty():
    extractor = FakeExtractor()
    manager = _manager(extractor)
    history = [{"role": "user", "content": f"old-{index}"} for index in range(7)]

    asyncio.run(manager.process_long_term_memory(
        user_id="user-1",
        request_id="req-1",
        user_message="当前消息",
        assistant_response="当前回复",
        previous_messages=history,
    ))

    assert [item["content"] for item in extractor.calls[0]["previous_messages"]] == [
        "old-2", "old-3", "old-4", "old-5", "old-6",
    ]
    assert manager._memory_reconciler.calls == []


def test_scheduled_task_snapshots_history_and_contains_failures():
    async def scenario():
        extractor = FakeExtractor(
            candidates=MemoryCandidates(
                profile_candidates=[ProfileCandidate("stable_facts", "常驻北京")]
            )
        )
        manager = _manager(extractor)
        history = [{"role": "user", "content": "原始历史"}]
        task = manager.schedule_long_term_memory(
            user_id="user-1",
            request_id="req-1",
            user_message="我常驻北京",
            assistant_response="知道了",
            previous_messages=history,
        )
        history[0]["content"] = "被外部修改"
        await task
        await asyncio.sleep(0)
        assert extractor.calls[0]["previous_messages"][0]["content"] == "原始历史"
        assert len(manager._memory_reconciler.calls) == 1
        assert manager._background_tasks == set()

        failing = _manager(FakeExtractor(error=RuntimeError("boom")))
        failed_task = failing.schedule_long_term_memory(
            "user-1", "req-2", "消息", "回复", []
        )
        await failed_task
        assert failed_task.exception() is None

    asyncio.run(scenario())


class FakeRedis:
    def __init__(self, summary=""):
        self.summary = summary
        self.setex_calls = []
        self.deleted = []
        self.lpush_calls = []
        self.expire_calls = []

    async def get(self, key):
        return self.summary

    async def setex(self, key, ttl, value):
        self.setex_calls.append((key, ttl, value))

    async def delete(self, key):
        self.deleted.append(key)

    async def lpush(self, key, value):
        self.lpush_calls.append((key, value))

    async def expire(self, key, ttl):
        self.expire_calls.append((key, ttl))


class FakeLongTerm:
    def __init__(self, profile=None, events=None):
        self.profile = profile
        self.events = events or []
        self.search_calls = []

    async def get_profile(self, user_id):
        return self.profile

    async def search_events(self, user_id, query, top_k=5):
        self.search_calls.append((user_id, query, top_k))
        return self.events


def test_get_context_reads_v2_with_raw_query_and_formats_explicit_sections():
    async def scenario():
        manager = MemoryManager.__new__(MemoryManager)
        manager._redis = FakeRedis("本会话此前讨论退款")
        manager._long_term = FakeLongTerm(
            profile=UserProfile(user_id="user-1", preferred_name="小蔡"),
            events=[ServiceEvent(
                event_id="event-1",
                user_id="user-1",
                subject="退款到账",
                description="退款仍未到账",
            )],
        )

        async def working_memory(user_id, conv_id):
            return [Message(MsgRole.USER, "上一条消息")]

        manager._get_working_memory = working_memory
        context = await manager.get_context(
            "user-1", "conv-2", query="退款现在到账了吗"
        )
        prompt = context.to_prompt_text()

        assert manager._long_term.search_calls == [
            ("user-1", "退款现在到账了吗", 5)
        ]
        assert context.user_profile["preferred_name"] == "小蔡"
        assert context.relevant_events[0]["event_id"] == "event-1"
        assert "[相关历史]" not in prompt
        assert prompt.index("[用户画像]") < prompt.index("[相关业务事件]")
        assert prompt.index("[相关业务事件]") < prompt.index("[当前会话摘要]")
        assert prompt.index("[当前会话摘要]") < prompt.index("[最近对话]")

    asyncio.run(scenario())


def test_compression_keeps_five_messages_and_never_writes_legacy_episodic():
    async def scenario():
        manager = MemoryManager.__new__(MemoryManager)
        manager._redis = FakeRedis("旧摘要")
        manager._model = "model"
        manager._client = FakeLLMClient("新增摘要")
        messages = [
            Message(MsgRole.USER if index % 2 == 0 else MsgRole.ASSISTANT, f"消息{index}")
            for index in range(15)
        ]

        async def working_memory(user_id, conv_id):
            return messages

        async def merge_summary(old, new):
            assert old == "旧摘要"
            assert new == "新增摘要"
            return "合并后的唯一摘要"

        manager._get_working_memory = working_memory
        manager._merge_summary = merge_summary
        await manager._compress("user-1", "conv-1")

        assert manager._redis.setex_calls == [
            ("summary:user-1:conv-1", 86400, "合并后的唯一摘要")
        ]
        assert manager._redis.deleted == ["wm:user-1:conv-1"]
        assert len(manager._redis.lpush_calls) == 5
        kept = [json.loads(call[1])["content"] for call in manager._redis.lpush_calls]
        assert kept == [f"消息{index}" for index in range(10, 15)]
        assert manager._redis.expire_calls == [("wm:user-1:conv-1", 86400)]
        assert not hasattr(manager, "_episodic")

    asyncio.run(scenario())


def test_memory_context_with_no_long_term_data_still_keeps_session_context():
    context = MemoryContext(
        recent_messages=[Message(MsgRole.USER, "还在吗")],
        relevant_events=[],
        user_profile={},
        summary="此前讨论登录问题",
    )

    prompt = context.to_prompt_text()

    assert "[当前会话摘要]" in prompt
    assert "[最近对话]" in prompt
    assert "[用户画像]" not in prompt
    assert "[相关业务事件]" not in prompt


def test_long_term_read_failure_does_not_break_session_context():
    class BrokenLongTerm:
        async def get_profile(self, user_id):
            raise RuntimeError("profile unavailable")

        async def search_events(self, user_id, query, top_k=5):
            raise RuntimeError("events unavailable")

    async def scenario():
        manager = MemoryManager.__new__(MemoryManager)
        manager._redis = FakeRedis("仍可使用的会话摘要")
        manager._long_term = BrokenLongTerm()

        async def working_memory(user_id, conv_id):
            return [Message(MsgRole.USER, "仍可使用的最近消息")]

        manager._get_working_memory = working_memory
        context = await manager.get_context("user-1", "conv-1", "当前问题")

        assert context.user_profile == {}
        assert context.relevant_events == []
        assert context.summary == "仍可使用的会话摘要"
        assert context.recent_messages[0].content == "仍可使用的最近消息"

    asyncio.run(scenario())
