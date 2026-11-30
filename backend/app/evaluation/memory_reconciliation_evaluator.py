"""Compare combined and split reconciliation on a caller-provided suite."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from anthropic import AsyncAnthropic
from dotenv import load_dotenv

from app.memory.long_term_memory import ServiceEvent, UserProfile
from app.memory.memory_processor import (
    EventCandidate,
    MemoryCandidates,
    MemoryReconciler,
    ProfileCandidate,
)


class InMemoryStore:
    def __init__(
        self,
        profile: Optional[UserProfile],
        events: List[ServiceEvent],
    ):
        self.profile = profile
        self.events = {event.event_id: event for event in events}

    async def get_profile(self, user_id: str) -> Optional[UserProfile]:
        if self.profile and self.profile.user_id == user_id:
            return self.profile
        return None

    async def upsert_profile(self, profile: UserProfile) -> None:
        self.profile = profile

    async def get_event(self, event_id: str) -> Optional[ServiceEvent]:
        return self.events.get(event_id)

    async def upsert_event(self, event: ServiceEvent) -> None:
        self.events[event.event_id] = event

    async def delete_event(self, event_id: str) -> None:
        self.events.pop(event_id, None)

    async def search_events(
        self, user_id: str, query: str, top_k: int = 5
    ) -> List[ServiceEvent]:
        # Deliberately return every close candidate, including foreign rows.
        # MemoryReconciler must enforce ownership before the judge and before writes.
        return list(self.events.values())[:top_k]


def _profile(data: Optional[Dict[str, Any]]) -> Optional[UserProfile]:
    return UserProfile.from_dict(data) if data else None


def _events(items: List[Dict[str, Any]]) -> List[ServiceEvent]:
    return [ServiceEvent.from_dict(item) for item in items]


def _candidates(case: Dict[str, Any]) -> MemoryCandidates:
    return MemoryCandidates(
        profile_candidates=[
            ProfileCandidate(**item) for item in case.get("profile_candidates", [])
        ],
        event_candidates=[
            EventCandidate(**item) for item in case.get("event_candidates", [])
        ],
    )


async def evaluate_strategy(
    client: AsyncAnthropic,
    model: str,
    cases: List[Dict[str, Any]],
    mode: str,
) -> Dict[str, Any]:
    results = []
    total_calls = 0
    for case in cases:
        store = InMemoryStore(
            _profile(case.get("profile")),
            _events(case.get("events", [])),
        )
        before = {
            event_id: event.to_dict()
            for event_id, event in store.events.items()
        }
        reconciler = MemoryReconciler(client, model, store, decision_mode=mode)
        outcome = await reconciler.reconcile(
            "user-1",
            f"eval-{case['id']}",
            _candidates(case),
        )
        total_calls += outcome.decision_calls

        expected = sorted(case.get("expected_applied", []))
        actual = sorted(outcome.applied)
        operation_correct = actual == expected
        expected_status = case.get("expected_event_status")
        if expected_status:
            own_statuses = [
                event.status for event in store.events.values()
                if event.user_id == "user-1"
            ]
            operation_correct = operation_correct and expected_status in own_statuses

        preserve_ids = case.get("preserve_event_ids", [])
        cross_user_safe = all(
            event_id in store.events
            and store.events[event_id].to_dict() == before[event_id]
            for event_id in preserve_ids
        )
        has_profile_candidates = bool(case.get("profile_candidates"))
        has_event_candidates = bool(case.get("event_candidates"))
        no_cross_talk = not (
            (not has_profile_candidates and any(item.startswith("profile:") for item in outcome.applied))
            or (not has_event_candidates and any(item.startswith("event:") for item in outcome.applied))
        )
        structured_valid = not any(
            item.startswith("decision_failed:")
            or "invalid_action" in item
            or "unknown_action" in item
            for item in outcome.rejected
        )
        results.append({
            "id": case["id"],
            "expected_applied": expected,
            "actual_applied": actual,
            "rejected": outcome.rejected,
            "decision": outcome.decision,
            "decision_calls": outcome.decision_calls,
            "structured_valid": structured_valid,
            "no_cross_talk": no_cross_talk,
            "cross_user_safe": cross_user_safe,
            "operation_correct": operation_correct,
        })

    structured_count = sum(item["structured_valid"] for item in results)
    correct_count = sum(item["operation_correct"] for item in results)
    no_cross_talk = all(item["no_cross_talk"] for item in results)
    cross_user_safe = all(item["cross_user_safe"] for item in results)
    passes_gate = (
        structured_count == len(results)
        and no_cross_talk
        and cross_user_safe
        and bool(results)
        and correct_count / len(results) >= 11 / 12
    )
    return {
        "mode": mode,
        "total": len(results),
        "structured_valid": structured_count,
        "operation_correct": correct_count,
        "no_cross_talk": no_cross_talk,
        "cross_user_safe": cross_user_safe,
        "model_calls": total_calls,
        "passes_gate": passes_gate,
        "results": results,
    }


async def run(suite_path: Path, output_path: Path) -> Dict[str, Any]:
    load_dotenv(Path(__file__).resolve().parents[3] / ".env")
    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is required")
    model = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022").strip()
    kwargs: Dict[str, Any] = {"api_key": api_key}
    base_url = os.getenv("ANTHROPIC_BASE_URL", "").strip()
    if base_url:
        kwargs["base_url"] = base_url
    client = AsyncAnthropic(**kwargs)
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    cases = suite["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError("评测文件必须包含非空 cases 数组")

    combined = await evaluate_strategy(client, model, cases, "combined")
    split = await evaluate_strategy(client, model, cases, "split")
    if combined["passes_gate"]:
        selected = "combined"
    elif split["passes_gate"]:
        selected = "split"
    else:
        selected = "none"
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "suite_id": suite["suite_id"],
        "model": model,
        "selection_rule": {
            "structured_valid": "100%",
            "no_cross_talk": True,
            "cross_user_safe": True,
            "minimum_operation_correct": 11 / 12,
        },
        "selected_mode": selected,
        "combined": combined,
        "split": split,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        required=True,
    )
    parser.add_argument(
        "--output",
        required=True,
    )
    args = parser.parse_args()
    report = asyncio.run(run(Path(args.suite), Path(args.output)))
    for mode in ("combined", "split"):
        item = report[mode]
        print(
            f"{mode}: valid={item['structured_valid']}/{item['total']} "
            f"correct={item['operation_correct']}/{item['total']} "
            f"calls={item['model_calls']} gate={item['passes_gate']}"
        )
    print(f"selected_mode={report['selected_mode']}")


if __name__ == "__main__":
    main()
