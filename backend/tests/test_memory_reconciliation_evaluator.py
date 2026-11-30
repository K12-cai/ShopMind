from app.evaluation.memory_reconciliation_evaluator import InMemoryStore, _candidates
from app.memory.long_term_memory import ServiceEvent
import asyncio


def test_evaluation_store_reads_only_matching_profile():
    from app.memory.long_term_memory import UserProfile
    async def run():
        profile = UserProfile(user_id="owner", preferred_name="test")
        store = InMemoryStore(profile, [])
        assert await store.get_profile("other") is None
        assert await store.get_profile("owner") == profile
    asyncio.run(run())


def test_external_case_candidates_are_parsed():
    candidates = _candidates({
        "profile_candidates": [],
        "event_candidates": [{"subject": "test", "description": "test"}],
    })
    assert candidates.event_candidates[0].status == "active"
