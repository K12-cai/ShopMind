"""Redis session memory plus structured ChromaDB long-term memory."""
import asyncio
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

import chromadb
import redis.asyncio as redis
from anthropic import AsyncAnthropic
from chromadb.api.models.Collection import Collection

from app.core.llm_utils import extract_text_content, response_options
from app.memory.long_term_memory import LongTermMemoryStore
from app.memory.memory_processor import MemoryCandidateExtractor, MemoryReconciler

logger = logging.getLogger(__name__)


class MsgRole(Enum):
    USER      = "user"
    ASSISTANT = "assistant"
    SYSTEM    = "system"


@dataclass
class Message:
    role:       MsgRole
    content:    str
    timestamp:  datetime = field(default_factory=datetime.now)
    metadata:   Dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryContext:
    """传给 Agent 的完整上下文。"""
    recent_messages: List[Message]
    relevant_events: List[Dict[str, Any]]
    user_profile: Dict[str, Any]
    summary: str

    @staticmethod
    def _clean(text: str) -> str:
        """移除 Unicode 代理字符，防止编码错误。"""
        return text.encode("utf-8", errors="ignore").decode("utf-8")

    def to_prompt_text(self) -> str:
        """将记忆上下文格式化为 LLM 可用的文本。"""
        parts = []
        if self.user_profile:
            parts.append(f"[用户画像]\n{json.dumps(self.user_profile, ensure_ascii=False)}")
        if self.relevant_events:
            event_lines = [
                f"- {json.dumps(event, ensure_ascii=False)}"
                for event in self.relevant_events[:5]
            ]
            parts.append("[相关业务事件]\n" + "\n".join(event_lines))
        if self.summary:
            parts.append(f"[当前会话摘要]\n{self._clean(self.summary)}")
        if self.recent_messages:
            parts.append("[最近对话]")
            for m in self.recent_messages[-8:]:
                parts.append(f"{m.role.value}: {self._clean(m.content)}")
        return "\n\n".join(parts)


class MemoryManager:
    """
    Redis stores current-session messages and one rolling summary.
    ChromaDB stores V2 user profiles and service events across conversations.
    """

    WORKING_MAX   = 20    # 工作记忆最大条数，超过则触发压缩
    COMPRESS_AT   = 15    # 达到此条数时压缩，保留摘要 + 最近 5 条
    HISTORY_TOP_K = 5
    SUMMARY_MAX_CHARS = 800
    BACKGROUND_LIMIT = 4
    BACKGROUND_TIMEOUT_S = 45.0

    def __init__(
        self,
        redis_url:    str = "redis://localhost:6379/0",
        chroma_host:  str = "localhost",
        chroma_port:  int = 8000,
        chroma_path:  str = "./data/chroma",
        api_key:      str = "",
        base_url:     Optional[str] = None,
        model:        str = "claude-3-5-sonnet-20241022",
    ):
        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = AsyncAnthropic(**kwargs)
        self._model  = model

        self._redis = redis.from_url(redis_url, decode_responses=True)

        # ChromaDB：优先连接独立服务（docker compose 模式），连不上则降级为本地嵌入式
        try:
            # HttpClient 默认也会初始化 ChromaDB telemetry；显式关闭避免 posthog 兼容性错误日志。
            chroma = chromadb.HttpClient(
                host=chroma_host,
                port=chroma_port,
                settings=chromadb.Settings(anonymized_telemetry=False),
            )
            chroma.heartbeat()  # 测试连接
            logger.info(f"ChromaDB 已连接: {chroma_host}:{chroma_port}")
        except Exception:
            logger.info(f"ChromaDB 服务不可用，使用本地嵌入式模式: {chroma_path}")
            chroma = chromadb.PersistentClient(
                path=chroma_path,
                settings=chromadb.Settings(anonymized_telemetry=False),
            )

        self._profiles_v2: Collection = chroma.get_or_create_collection("user_profiles_v2")
        self._service_events_v2: Collection = chroma.get_or_create_collection("service_events_v2")
        self._long_term = LongTermMemoryStore(self._profiles_v2, self._service_events_v2)
        self._candidate_extractor = MemoryCandidateExtractor(self._client, self._model)
        self._memory_reconciler = MemoryReconciler(self._client, self._model, self._long_term)
        self._background_semaphore = asyncio.Semaphore(self.BACKGROUND_LIMIT)
        self._background_tasks: set[asyncio.Task[Any]] = set()

    # ── 写入 ──────────────────────────────────────────────────────────────────

    async def add_message(
        self,
        user_id: str,
        conv_id: str,
        role:    MsgRole,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """将一条消息写入工作记忆，超阈值时自动压缩。"""
        user_id = self._safe_text(user_id)
        conv_id = self._safe_text(conv_id)
        clean_metadata = {
            self._safe_text(k): self._safe_metadata_value(v)
            for k, v in (metadata or {}).items()
        }
        msg = Message(role=role, content=self._safe_text(content), metadata=clean_metadata)
        key = self._wm_key(user_id, conv_id)

        # 追加到 Redis 列表（左推，最新在前）
        await self._redis.lpush(key, json.dumps({
            "role":      msg.role.value,
            "content":   msg.content,
            "ts":        msg.timestamp.isoformat(),
            "metadata":  msg.metadata,
        }))
        await self._redis.expire(key, 86400)  # 24h TTL

        # 超过压缩阈值时触发压缩
        if await self._redis.llen(key) >= self.COMPRESS_AT:
            await self._compress(user_id, conv_id)

    async def process_long_term_memory(
        self,
        user_id: str,
        request_id: str,
        user_message: str,
        assistant_response: str,
        previous_messages: Optional[List[Dict[str, str]]] = None,
    ) -> None:
        """Extract, reconcile and persist V2 memories for one completed turn."""
        history = list(previous_messages or [])[-5:]
        candidates = await self._candidate_extractor.extract(
            user_message=user_message,
            assistant_response=assistant_response,
            previous_messages=history,
        )
        if candidates.empty:
            return
        outcome = await self._memory_reconciler.reconcile(
            user_id=user_id,
            request_id=request_id,
            candidates=candidates,
        )
        logger.info(
            "长期记忆后台处理完成: user=%s request=%s applied=%s rejected=%s",
            user_id,
            request_id,
            outcome.applied,
            outcome.rejected,
        )

    def schedule_long_term_memory(
        self,
        user_id: str,
        request_id: str,
        user_message: str,
        assistant_response: str,
        previous_messages: Optional[List[Dict[str, str]]] = None,
    ) -> asyncio.Task[Any]:
        """Start bounded background memory processing without delaying the response."""
        history_snapshot = [dict(item) for item in (previous_messages or [])[-5:]]
        task = asyncio.create_task(self._run_bounded_memory_task(
            user_id=user_id,
            request_id=request_id,
            user_message=user_message,
            assistant_response=assistant_response,
            previous_messages=history_snapshot,
        ))
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return task

    async def _run_bounded_memory_task(self, **kwargs: Any) -> None:
        try:
            async with self._background_semaphore:
                await asyncio.wait_for(
                    self.process_long_term_memory(**kwargs),
                    timeout=self.BACKGROUND_TIMEOUT_S,
                )
        except asyncio.TimeoutError:
            logger.warning(
                "长期记忆后台处理超时: user=%s request=%s",
                kwargs.get("user_id"),
                kwargs.get("request_id"),
            )
        except asyncio.CancelledError:
            raise
        except Exception as ex:
            logger.warning(
                "长期记忆后台处理失败: user=%s request=%s error=%s",
                kwargs.get("user_id"),
                kwargs.get("request_id"),
                ex,
            )

    # ── 读取 ──────────────────────────────────────────────────────────────────

    async def get_context(self, user_id: str, conv_id: str, query: str = "") -> MemoryContext:
        """Build session and V2 long-term context for one user request."""
        user_id = self._safe_text(user_id)
        conv_id = self._safe_text(conv_id)
        query = self._safe_text(query)

        # 1. Redis：当前会话最近消息和唯一滚动摘要。
        recent = await self._get_working_memory(user_id, conv_id)
        summary = await self._redis.get(self._summary_key(user_id, conv_id)) or ""

        # 2. ChromaDB V2：画像直接读取；事件只用本轮原始问题语义检索。
        try:
            profile_model = await self._long_term.get_profile(user_id)
        except Exception as ex:
            logger.warning("V2用户画像读取失败，继续使用会话记忆: %s", ex)
            profile_model = None
        try:
            events = await self._long_term.search_events(
                user_id,
                query,
                top_k=self.HISTORY_TOP_K,
            ) if query.strip() else []
        except Exception as ex:
            logger.warning("V2业务事件检索失败，继续使用会话记忆: %s", ex)
            events = []

        return MemoryContext(
            recent_messages=recent,
            relevant_events=[event.to_dict() for event in events],
            user_profile=profile_model.to_dict() if profile_model else {},
            summary=summary,
        )

    # ── 会话压缩 ──────────────────────────────────────────────────────────────

    async def _compress(self, user_id: str, conv_id: str) -> None:
        """
        工作记忆压缩：
          1. 用 LLM 对旧消息生成摘要
          2. 摘要存 Redis（覆盖旧摘要）
          3. 工作记忆只保留最近 5 条

        压缩摘要只服务当前会话，不再写入旧 episodic 集合。
        """
        messages = await self._get_working_memory(user_id, conv_id)
        if len(messages) < self.COMPRESS_AT:
            return

        to_compress = messages[:-5]   # 保留最近 5 条
        keep        = messages[-5:]

        # LLM 摘要
        text = self._safe_text("\n".join(f"{m.role.value}: {m.content}" for m in to_compress))
        prompt = self._safe_text(f"用 2-3 句话总结以下对话的关键信息：\n{text}")
        try:
            resp = await self._client.messages.create(
                model=self._model, **response_options(self._model), max_tokens=256, temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            summary = self._safe_text(extract_text_content(resp.content)).strip()
        except Exception:
            summary = f"对话包含 {len(to_compress)} 条消息（摘要生成失败）"

        # 存摘要到 Redis
        skey = self._summary_key(user_id, conv_id)
        old_summary = await self._redis.get(skey) or ""
        new_summary = await self._merge_summary(old_summary, summary)
        await self._redis.setex(skey, 86400, new_summary)

        # 重置工作记忆为最近 5 条
        key = self._wm_key(user_id, conv_id)
        await self._redis.delete(key)
        # 按时间正序依次 LPUSH，使 Redis 内部保持“最新在前”；
        # 读取时再 reversed 即可还原为正常对话时序。
        for m in keep:
            await self._redis.lpush(key, json.dumps({
                "role": m.role.value, "content": m.content,
                "ts": m.timestamp.isoformat(), "metadata": m.metadata,
            }))
        await self._redis.expire(key, 86400)
        logger.info(f"工作记忆压缩完成: {user_id}/{conv_id}，摘要 {len(summary)} 字")

    # ── 内部辅助 ──────────────────────────────────────────────────────────────

    async def _get_working_memory(self, user_id: str, conv_id: str) -> List[Message]:
        key  = self._wm_key(user_id, conv_id)
        raws = await self._redis.lrange(key, 0, self.WORKING_MAX - 1)
        msgs = []
        for raw in reversed(raws):  # Redis lpush 最新在前，reversed 还原时序
            d = json.loads(raw)
            msgs.append(Message(
                role=MsgRole(d["role"]),
                content=d["content"],
                timestamp=datetime.fromisoformat(d["ts"]),
                metadata=d.get("metadata", {}),
            ))
        return msgs

    async def close(self) -> None:
        """关闭异步 Redis 连接。"""
        tasks = list(self._background_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self._redis.aclose()

    @staticmethod
    def _wm_key(user_id: str, conv_id: str) -> str:
        return f"wm:{user_id}:{conv_id}"

    @staticmethod
    def _summary_key(user_id: str, conv_id: str) -> str:
        return f"summary:{user_id}:{conv_id}"

    @staticmethod
    def _safe_text(value: Any) -> str:
        """转成 ChromaDB 可接受的普通 UTF-8 字符串。"""
        if value is None:
            return ""
        if not isinstance(value, str):
            value = str(value)
        return value.encode("utf-8", errors="ignore").decode("utf-8")

    @classmethod
    def _safe_metadata_value(cls, value: Any) -> Any:
        """递归清洗 metadata，避免 Redis/ChromaDB 后续读写遇到非法 UTF-8。"""
        if isinstance(value, str):
            return cls._safe_text(value)
        if isinstance(value, dict):
            return {cls._safe_text(k): cls._safe_metadata_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [cls._safe_metadata_value(v) for v in value]
        return value

    async def _merge_summary(self, old_summary: str, new_summary: str) -> str:
        old_summary = self._safe_text(old_summary).strip()
        new_summary = self._safe_text(new_summary).strip()
        if not old_summary:
            return new_summary[: self.SUMMARY_MAX_CHARS]
        if not new_summary:
            return old_summary[: self.SUMMARY_MAX_CHARS]

        prompt = self._safe_text(
            f"""你是对话摘要器。请把下面两段摘要合并为一段不超过 {self.SUMMARY_MAX_CHARS} 个中文字符的摘要。
保留：用户偏好、关键实体、待办事项、约束条件、未解决问题。
只输出摘要正文，不要编号，不要解释。

旧摘要:
{old_summary}

新增摘要:
{new_summary}
"""
        )
        try:
            resp = await self._client.messages.create(
                model=self._model, **response_options(self._model),
                max_tokens=256,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            merged = self._safe_text(extract_text_content(resp.content)).strip()
            if merged:
                return merged[: self.SUMMARY_MAX_CHARS]
        except Exception as ex:
            logger.warning(f"合并摘要失败，回退为截断拼接: {ex}")

        merged = self._safe_text(f"{old_summary}\n{new_summary}").strip()
        return merged[-self.SUMMARY_MAX_CHARS :]
