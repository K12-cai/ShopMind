"""Extraction and reconciliation pipeline for ShopMind memory V2."""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from app.core.llm_utils import extract_text_content, response_options
from app.memory.long_term_memory import (
    LongTermMemoryStore,
    ServiceEvent,
    UserProfile,
    utc_now_iso,
)

logger = logging.getLogger(__name__)


PROFILE_FIELDS = {
    "preferred_name",
    "communication_style",
    "service_preferences",
    "stable_facts",
}


@dataclass
class ProfileCandidate:
    field: str
    value: str
    evidence: str = ""


@dataclass
class EventCandidate:
    subject: str
    description: str
    status: str = "active"
    resolution: str = ""
    evidence: str = ""


@dataclass
class MemoryCandidates:
    profile_candidates: List[ProfileCandidate] = field(default_factory=list)
    event_candidates: List[EventCandidate] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not self.profile_candidates and not self.event_candidates

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile_candidates": [asdict(item) for item in self.profile_candidates],
            "event_candidates": [asdict(item) for item in self.event_candidates],
        }


@dataclass
class ReconciliationResult:
    applied: List[str] = field(default_factory=list)
    rejected: List[str] = field(default_factory=list)
    decision_calls: int = 0
    decision: Dict[str, Any] = field(default_factory=dict)


class MemoryCandidateExtractor:
    """Extract only new long-term-memory facts introduced by the current turn."""

    _PURE_SOCIAL_MESSAGES = {
        "你好", "您好", "嗨", "哈喽", "hello", "hi",
        "谢谢", "感谢", "好的", "好", "知道了", "明白了", "再见", "拜拜",
    }
    _TRIM_CHARS = " \t\r\n，,。.!！?？~～"

    def __init__(self, client: Any, model: str):
        self._client = client
        self._model = model

    @classmethod
    def should_skip(cls, message: str) -> bool:
        normalized = str(message or "").strip(cls._TRIM_CHARS).lower()
        return normalized in cls._PURE_SOCIAL_MESSAGES

    async def extract(
        self,
        user_message: str,
        assistant_response: str,
        previous_messages: List[Dict[str, str]],
    ) -> MemoryCandidates:
        if self.should_skip(user_message):
            return MemoryCandidates()

        history = previous_messages[-5:]
        history_text = "\n".join(
            f"{item.get('role', 'user')}: {item.get('content', '')}"
            for item in history
        ) or "（无）"
        prompt = f"""你是长期记忆提取器。请只提取“当前轮”新增、确认、纠正或发生变化的信息。
历史消息只用于理解代词、上下文和“找到了/到账了/能登录了”等简短结果，不得把历史信息重复提取为本轮新记忆。

允许提取的用户画像字段：
- preferred_name：用户希望被如何称呼
- communication_style：稳定的沟通方式或表达风格
- service_preferences：稳定的服务偏好
- stable_facts：用户明确表达且相对稳定的事实

业务事件必须是用户真实描述的订单、退款、支付、物流、账户或技术问题。Agent建议、知识库规则、推测和未执行的方案不能作为已发生事实。
新问题状态为 active。只有用户自然表达问题已经解决时才输出 resolved，并填写非空 resolution；无法确认时保持 active。

[当前轮之前最多5条消息，仅辅助理解]
{history_text}

[当前用户消息]
{user_message}

[当前Agent最终回复]
{assistant_response}

只返回JSON：
{{
  "profile_candidates": [
    {{"field": "preferred_name|communication_style|service_preferences|stable_facts", "value": "...", "evidence": "当前用户原话"}}
  ],
  "event_candidates": [
    {{"subject": "简短主题", "description": "事件事实", "status": "active|resolved", "resolution": "解决结果或空字符串", "evidence": "当前用户原话"}}
  ]
}}
没有值得长期保存的信息时，两个数组都返回空数组。"""

        try:
            response = await self._client.messages.create(
                model=self._model, **response_options(self._model),
                max_tokens=900,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = extract_text_content(response.content)
            data = self._parse_json_object(raw)
            return self._validate_candidates(data)
        except Exception as ex:
            logger.warning("长期记忆候选提取失败: %s", ex)
            return MemoryCandidates()

    @staticmethod
    def _parse_json_object(raw: str) -> Dict[str, Any]:
        start, end = raw.find("{"), raw.rfind("}") + 1
        if start < 0 or end <= start:
            raise ValueError("memory extraction returned no JSON object")
        data = json.loads(raw[start:end])
        if not isinstance(data, dict):
            raise ValueError("memory extraction result must be an object")
        return data

    @staticmethod
    def _validate_candidates(data: Dict[str, Any]) -> MemoryCandidates:
        profiles: List[ProfileCandidate] = []
        for item in data.get("profile_candidates", []):
            if not isinstance(item, dict):
                continue
            field_name = str(item.get("field", "")).strip()
            value = str(item.get("value", "")).strip()
            if field_name in PROFILE_FIELDS and value:
                profiles.append(ProfileCandidate(
                    field=field_name,
                    value=value,
                    evidence=str(item.get("evidence", "")).strip(),
                ))

        events: List[EventCandidate] = []
        for item in data.get("event_candidates", []):
            if not isinstance(item, dict):
                continue
            subject = str(item.get("subject", "")).strip()
            description = str(item.get("description", "")).strip()
            status = str(item.get("status", "active")).strip().lower()
            resolution = str(item.get("resolution", "")).strip()
            if not subject or not description or status not in {"active", "resolved"}:
                continue
            if status == "resolved" and not resolution:
                continue
            events.append(EventCandidate(
                subject=subject,
                description=description,
                status=status,
                resolution=resolution,
                evidence=str(item.get("evidence", "")).strip(),
            ))
        return MemoryCandidates(profile_candidates=profiles, event_candidates=events)


class MemoryReconciler:
    """Compare candidates with existing memory and apply validated mutations."""

    ACTIONS = {"ADD", "UPDATE", "DELETE", "IGNORE"}

    def __init__(
        self,
        client: Any,
        model: str,
        store: LongTermMemoryStore,
        decision_mode: str = "combined",
    ):
        if decision_mode not in {"combined", "split"}:
            raise ValueError("decision_mode must be combined or split")
        self._client = client
        self._model = model
        self._store = store
        self._decision_mode = decision_mode
        self._user_locks: Dict[str, asyncio.Lock] = {}

    async def reconcile(
        self,
        user_id: str,
        request_id: str,
        candidates: MemoryCandidates,
    ) -> ReconciliationResult:
        if candidates.empty:
            return ReconciliationResult()
        lock = self._user_locks.setdefault(str(user_id), asyncio.Lock())
        async with lock:
            return await self._reconcile_locked(str(user_id), str(request_id), candidates)

    async def _reconcile_locked(
        self,
        user_id: str,
        request_id: str,
        candidates: MemoryCandidates,
    ) -> ReconciliationResult:
        current_profile = await self._store.get_profile(user_id)
        related_events: Dict[str, ServiceEvent] = {}
        for candidate in candidates.event_candidates:
            query = f"{candidate.subject} {candidate.description}".strip()
            for event in await self._store.search_events(user_id, query, top_k=5):
                if event.user_id == user_id:
                    related_events[event.event_id] = event

        try:
            decision, decision_calls = await self._decide(
                candidates,
                current_profile,
                list(related_events.values()),
            )
        except Exception as ex:
            logger.warning("长期记忆增删改判断失败: %s", ex)
            return ReconciliationResult(
                rejected=[f"decision_failed:{type(ex).__name__}"],
                decision_calls=1 if self._decision_mode == "combined" else 2,
            )

        result = ReconciliationResult(
            decision_calls=decision_calls,
            decision=decision,
        )
        await self._apply_profile_action(
            user_id, current_profile, decision.get("profile_action"), result
        )
        await self._apply_event_actions(
            user_id,
            request_id,
            candidates,
            related_events,
            decision.get("event_actions"),
            result,
        )
        return result

    async def _decide(
        self,
        candidates: MemoryCandidates,
        current_profile: Optional[UserProfile],
        related_events: List[ServiceEvent],
    ) -> tuple[Dict[str, Any], int]:
        prompt = self._build_prompt(candidates, current_profile, related_events)
        if self._decision_mode == "combined":
            return await self._request_decision(prompt), 1

        profile_action: Dict[str, Any] = {
            "action": "IGNORE", "changes": {}, "delete_fields": [],
        }
        event_actions: List[Dict[str, Any]] = []
        calls = 0
        if candidates.profile_candidates:
            profile_decision = await self._request_decision(
                prompt
                + "\n\n本次只判断用户画像。event_actions必须返回空数组，不得处理业务事件。"
            )
            profile_action = profile_decision.get("profile_action", profile_action)
            calls += 1
        if candidates.event_candidates:
            event_decision = await self._request_decision(
                prompt
                + "\n\n本次只判断业务事件。profile_action必须返回IGNORE，不得处理用户画像。"
            )
            event_actions = event_decision.get("event_actions", [])
            calls += 1
        return {
            "profile_action": profile_action,
            "event_actions": event_actions,
        }, calls

    async def _request_decision(self, prompt: str) -> Dict[str, Any]:
        response = await self._client.messages.create(
            model=self._model, **response_options(self._model),
            max_tokens=1400,
            temperature=0.0,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = extract_text_content(response.content)
        return MemoryCandidateExtractor._parse_json_object(raw)

    @staticmethod
    def _build_prompt(
        candidates: MemoryCandidates,
        current_profile: Optional[UserProfile],
        related_events: List[ServiceEvent],
    ) -> str:
        profile_json = current_profile.to_dict() if current_profile else None
        event_json = [event.to_dict() for event in related_events]
        return f"""你是长期记忆整理器。根据候选信息和同一用户的旧记忆，提出增删改决策。
只处理候选信息涉及的内容，不得把Agent建议或知识库规则当作已经发生的事实。
业务状态只有 active 和 resolved；resolved 必须有明确的 resolution。
不要生成或修改 user_id、event_id、request_id、created_at、updated_at。

严格按照以下语义选择操作：
- ADD：旧记忆中不存在同一画像或同一业务事件。ADD事件时target_event_id必须为空。
- UPDATE：确实是同一条旧记忆，并且候选提供了新的事实、状态或解决结果；必须使用旧记忆中真实存在的target_event_id。
- DELETE：用户明确纠正旧信息为错误、不存在，或明确要求删除某个画像字段。删除画像字段时使用delete_fields，不要把否定句写成新值。
- IGNORE：候选与旧记忆重复，或只是“还是这样”而没有任何新事实。不要为了追加来源而选择UPDATE。
- 没有相关旧事件时不得选择UPDATE或DELETE，也不得编造target_event_id；应在ADD或IGNORE中选择。

动作边界示例：
- 旧画像preferred_name是“小蔡”，候选说“以后别叫我小蔡” → DELETE preferred_name；不是UPDATE为空字符串。
- 旧事件是“发生重复扣款”，候选说“刚才说错了，实际没有重复扣款” → DELETE该事件；“事件从未发生”不是resolved，也不能UPDATE为已解决。
- 旧事件是“包裹未收到”，候选说“在物业找到了” → UPDATE为resolved，并记录resolution。

[候选记忆]
{json.dumps(candidates.to_dict(), ensure_ascii=False)}

[当前用户画像]
{json.dumps(profile_json, ensure_ascii=False)}

[语义相关旧事件]
{json.dumps(event_json, ensure_ascii=False)}

只返回JSON：
{{
  "profile_action": {{
    "action": "ADD|UPDATE|DELETE|IGNORE",
    "changes": {{
      "preferred_name": "可选字符串",
      "communication_style": "可选字符串",
      "service_preferences": ["可选"],
      "stable_facts": ["可选"]
    }},
    "delete_fields": ["只允许上述字段"]
  }},
  "event_actions": [
    {{
      "action": "ADD|UPDATE|DELETE|IGNORE",
      "candidate_index": 0,
      "target_event_id": "UPDATE或DELETE时填写旧事件ID",
      "event": {{
        "subject": "可选",
        "description": "可选",
        "status": "active|resolved",
        "resolution": "resolved时必填"
      }}
    }}
  ]
}}
没有画像操作时profile_action返回IGNORE；没有事件操作时event_actions返回空数组。"""

    async def _apply_profile_action(
        self,
        user_id: str,
        current: Optional[UserProfile],
        raw_action: Any,
        result: ReconciliationResult,
    ) -> None:
        if not isinstance(raw_action, dict):
            result.rejected.append("profile:invalid_action")
            return
        action = str(raw_action.get("action", "IGNORE")).upper()
        if action not in self.ACTIONS:
            result.rejected.append("profile:unknown_action")
            return
        if action == "IGNORE":
            return

        changes = self._profile_changes(raw_action.get("changes"))
        if action == "ADD":
            if current is not None or not changes:
                result.rejected.append("profile:add_invalid")
                return
            profile = UserProfile(user_id=user_id, **changes)
            await self._store.upsert_profile(profile)
            result.applied.append("profile:ADD")
            return
        if current is None:
            result.rejected.append(f"profile:{action.lower()}_missing")
            return
        if action == "UPDATE":
            if not changes:
                result.rejected.append("profile:update_empty")
                return
            data = current.to_dict()
            data.update(changes)
            data["user_id"] = user_id
            data["created_at"] = current.created_at
            data["updated_at"] = utc_now_iso()
            await self._store.upsert_profile(UserProfile.from_dict(data))
            result.applied.append("profile:UPDATE")
            return

        delete_fields = raw_action.get("delete_fields")
        allowed = [name for name in delete_fields or [] if name in PROFILE_FIELDS]
        if not allowed:
            result.rejected.append("profile:delete_empty")
            return
        data = current.to_dict()
        for name in allowed:
            data[name] = [] if name in {"service_preferences", "stable_facts"} else ""
        data["updated_at"] = utc_now_iso()
        await self._store.upsert_profile(UserProfile.from_dict(data))
        result.applied.append("profile:DELETE")

    @staticmethod
    def _profile_changes(raw: Any) -> Dict[str, Any]:
        if not isinstance(raw, dict):
            return {}
        changes: Dict[str, Any] = {}
        for name in PROFILE_FIELDS:
            if name not in raw:
                continue
            value = raw[name]
            if name in {"service_preferences", "stable_facts"}:
                if isinstance(value, list):
                    changes[name] = [str(item).strip() for item in value if str(item).strip()]
            elif isinstance(value, str):
                changes[name] = value.strip()
        return changes

    async def _apply_event_actions(
        self,
        user_id: str,
        request_id: str,
        candidates: MemoryCandidates,
        related_events: Dict[str, ServiceEvent],
        raw_actions: Any,
        result: ReconciliationResult,
    ) -> None:
        if not isinstance(raw_actions, list):
            result.rejected.append("events:invalid_actions")
            return
        for index, raw_action in enumerate(raw_actions):
            if not isinstance(raw_action, dict):
                result.rejected.append(f"event:{index}:invalid_action")
                continue
            action = str(raw_action.get("action", "IGNORE")).upper()
            if action not in self.ACTIONS:
                result.rejected.append(f"event:{index}:unknown_action")
                continue
            if action == "IGNORE":
                continue
            if action == "ADD":
                await self._add_event(user_id, request_id, candidates, raw_action, index, result)
                continue

            target_id = str(raw_action.get("target_event_id", "")).strip()
            target = related_events.get(target_id)
            stored = await self._store.get_event(target_id) if target else None
            if not target or not stored or stored.user_id != user_id:
                result.rejected.append(f"event:{index}:invalid_target")
                continue
            if action == "DELETE":
                await self._store.delete_event(target_id)
                result.applied.append("event:DELETE")
                continue
            await self._update_event(stored, request_id, raw_action, index, result)

    async def _add_event(
        self,
        user_id: str,
        request_id: str,
        candidates: MemoryCandidates,
        raw_action: Dict[str, Any],
        action_index: int,
        result: ReconciliationResult,
    ) -> None:
        candidate_index = raw_action.get("candidate_index")
        if not isinstance(candidate_index, int) or not 0 <= candidate_index < len(candidates.event_candidates):
            result.rejected.append(f"event:{action_index}:invalid_candidate")
            return
        candidate = candidates.event_candidates[candidate_index]
        event_data = raw_action.get("event") if isinstance(raw_action.get("event"), dict) else {}
        subject = str(event_data.get("subject") or candidate.subject).strip()
        description = str(event_data.get("description") or candidate.description).strip()
        status = str(event_data.get("status") or candidate.status).strip().lower()
        resolution = str(event_data.get("resolution") or candidate.resolution).strip()
        try:
            event = ServiceEvent(
                event_id=str(uuid.uuid4()),
                user_id=user_id,
                subject=subject,
                description=description,
                status=status,
                resolution=resolution,
                source_request_ids=[request_id] if request_id else [],
            )
        except ValueError:
            result.rejected.append(f"event:{action_index}:invalid_event")
            return
        await self._store.upsert_event(event)
        result.applied.append("event:ADD")

    async def _update_event(
        self,
        current: ServiceEvent,
        request_id: str,
        raw_action: Dict[str, Any],
        action_index: int,
        result: ReconciliationResult,
    ) -> None:
        changes = raw_action.get("event")
        if not isinstance(changes, dict):
            result.rejected.append(f"event:{action_index}:update_empty")
            return
        data = current.to_dict()
        changed = False
        for name in ("subject", "description", "status", "resolution"):
            if name in changes:
                data[name] = str(changes[name]).strip()
                changed = True
        if not changed:
            result.rejected.append(f"event:{action_index}:update_empty")
            return
        data["event_id"] = current.event_id
        data["user_id"] = current.user_id
        data["created_at"] = current.created_at
        data["updated_at"] = utc_now_iso()
        data["source_request_ids"] = list(dict.fromkeys(
            current.source_request_ids + ([request_id] if request_id else [])
        ))
        try:
            updated = ServiceEvent.from_dict(data)
        except ValueError:
            result.rejected.append(f"event:{action_index}:invalid_event")
            return
        await self._store.upsert_event(updated)
        result.applied.append("event:UPDATE")
