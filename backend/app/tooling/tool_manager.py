"""统一工具调用、缓存、熔断与混合检索编排。"""
import asyncio
import hashlib
import inspect
import json
import logging
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from anthropic import AsyncAnthropic

from app.core.llm_utils import extract_text_content, response_options
from app.tooling.reranker import TextReranker

logger = logging.getLogger(__name__)


# ── 数据结构 ──────────────────────────────────────────────────────────────────

class CircuitState(Enum):
    CLOSED    = "closed"     # 正常
    OPEN      = "open"       # 熔断，拒绝请求
    HALF_OPEN = "half_open"  # 探测恢复


@dataclass
class ToolResult:
    success:        bool
    data:           Any
    tool_name:      str
    error:          Optional[str] = None
    cached:         bool = False
    latency_ms:     float = 0.0
    reranked:       bool = False   # 是否经过重排


@dataclass
class ToolStats:
    """工具运行时统计，供 Monitor 读取。"""
    total:              int = 0
    success:            int = 0
    failed:             int = 0
    total_latency_ms:   float = 0.0
    consecutive_fails:  int = 0

    @property
    def success_rate(self) -> float:
        return self.success / self.total if self.total else 1.0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.total if self.total else 0.0


# ── 熔断器 ────────────────────────────────────────────────────────────────────

class CircuitBreaker:
    """
    三态熔断器：CLOSED → OPEN → HALF_OPEN → CLOSED

    连续失败 failure_threshold 次后打开；
    打开 recovery_s 秒后进入 HALF_OPEN 探测；
    探测成功则关闭，失败则重新打开。
    """

    def __init__(self, failure_threshold: int = 5, recovery_s: float = 60.0):
        self.threshold   = failure_threshold
        self.recovery_s  = recovery_s
        self.state       = CircuitState.CLOSED
        self.fail_count  = 0
        self.opened_at:  Optional[float] = None

    def allow(self) -> bool:
        if self.state == CircuitState.CLOSED:
            return True
        if self.state == CircuitState.OPEN:
            if time.monotonic() - self.opened_at >= self.recovery_s:  # type: ignore
                self.state = CircuitState.HALF_OPEN
                return True
            return False
        return True  # HALF_OPEN：放行一次探测

    def record_success(self) -> None:
        self.fail_count = 0
        self.state = CircuitState.CLOSED

    def record_failure(self) -> None:
        self.fail_count += 1
        if self.fail_count >= self.threshold:
            self.state     = CircuitState.OPEN
            self.opened_at = time.monotonic()
            logger.warning(f"熔断器打开（连续失败 {self.fail_count} 次）")


# ── 工具定义 ──────────────────────────────────────────────────────────────────

@dataclass
class Tool:
    name:        str
    description: str
    handler:     Callable                    # async (params, context) -> Any
    schema:      Dict[str, Any]              # JSON Schema
    cache_ttl:   float = 0.0                 # 0 = 不缓存
    timeout_s:   float = 30.0
    supports_rerank: bool = False            # 是否支持结果重排
    fallback:    Optional[Callable] = None    # sync/async (params, context, error) -> Any

    # 运行时状态（不参与构造）
    stats:   ToolStats    = field(default_factory=ToolStats, init=False)
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker, init=False)


# ── MCP 工具管理器 ────────────────────────────────────────────────────────────

class MCPToolManager:
    """管理工具注册与执行，并编排混合检索和重排。"""

    RRF_K = 60
    RRF_CANDIDATE_COUNT = 10

    def __init__(self, api_key: str, base_url: Optional[str] = None, model: str = "claude-3-5-sonnet-20241022"):
        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = AsyncAnthropic(**kwargs)
        self._model  = model
        self._reranker = TextReranker()
        self._tools: Dict[str, Tool] = {}
        self._cache: Dict[str, tuple] = {}   # key → (result, expire_at, reranked)

    # ── 注册 / 注销 ───────────────────────────────────────────────────────────

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool
        logger.info(f"注册工具: {tool.name}")

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    # ── 核心调用 ──────────────────────────────────────────────────────────────

    async def call(
        self,
        name: str,
        params: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
        *,
        use_cache: bool = True,
        rerank_top_k: int = 0,          # >0 时对结果重排，取 Top-K
    ) -> ToolResult:
        """
        调用工具，完整执行链：
          缓存检查 → 熔断检查 → 参数校验 → 执行（含超时）→ 可选重排 → 缓存写入
        """
        tool = self._tools.get(name)
        if not tool:
            return ToolResult(success=False, data=None, tool_name=name, error=f"工具不存在: {name}")

        cache_rerank_top_k = rerank_top_k if rerank_top_k > 0 and tool.supports_rerank else 0

        # 缓存命中
        if use_cache and tool.cache_ttl > 0:
            cached = self._get_cache(name, params, cache_rerank_top_k)
            if cached is not None:
                cached_data, cached_reranked = cached
                tool.stats.total += 1
                tool.stats.success += 1
                return ToolResult(
                    success=True,
                    data=cached_data,
                    tool_name=name,
                    cached=True,
                    reranked=cached_reranked,
                )

        # 熔断检查
        if not tool.breaker.allow():
            error = f"工具熔断中: {name}，请稍后重试"
            return await self._fallback_result(tool, params, context, error)

        t0 = time.monotonic()
        tool.stats.total += 1
        try:
            # 参数校验（根据 JSON Schema 的 required 和 properties.type）
            self._validate_params(tool, params)

            data = await asyncio.wait_for(self._run_handler(tool, params, context), timeout=tool.timeout_s)
            latency = (time.monotonic() - t0) * 1000

            tool.stats.success += 1
            tool.stats.consecutive_fails = 0
            tool.stats.total_latency_ms += latency
            tool.breaker.record_success()

            # 重排（针对返回列表的检索工具）
            reranked = False
            if rerank_top_k > 0 and tool.supports_rerank and isinstance(data, list):
                query = params.get("query", "")
                data, reranked = await self._rerank(query, data, rerank_top_k), True

            # 写缓存：缓存最终返回结果，避免下次命中未重排的原始结果。
            if tool.cache_ttl > 0:
                self._set_cache(name, params, data, tool.cache_ttl, cache_rerank_top_k, reranked)

            return ToolResult(success=True, data=data, tool_name=name,
                              latency_ms=latency, reranked=reranked)

        except asyncio.TimeoutError:
            tool.stats.failed += 1
            tool.stats.consecutive_fails += 1
            tool.breaker.record_failure()
            logger.error(f"工具超时: {name} ({tool.timeout_s}s)")
            return await self._fallback_result(tool, params, context, "执行超时")

        except Exception as ex:
            tool.stats.failed += 1
            tool.stats.consecutive_fails += 1
            tool.breaker.record_failure()
            logger.error(f"工具异常: {name} — {ex}")
            return await self._fallback_result(tool, params, context, str(ex))

    async def _fallback_result(
        self,
        tool: Tool,
        params: Dict[str, Any],
        context: Optional[Dict[str, Any]],
        error: str,
    ) -> ToolResult:
        """工具不可用时返回降级结果，而不是把空错误直接暴露给调用方。"""
        if tool.fallback is None:
            return ToolResult(success=False, data=None, tool_name=tool.name, error=error)
        try:
            data = tool.fallback(params, context, error)
            if asyncio.iscoroutine(data):
                data = await data
            return ToolResult(
                success=True,
                data=data,
                tool_name=tool.name,
                error=error,
            )
        except Exception as ex:
            logger.error(f"工具降级失败: {tool.name} — {ex}")
            return ToolResult(success=False, data=None, tool_name=tool.name, error=f"{error}; fallback失败: {ex}")

    async def _run_handler(
        self,
        tool: Tool,
        params: Dict[str, Any],
        context: Optional[Dict[str, Any]],
    ) -> Any:
        """
        执行工具 handler。

        优先支持 async handler；如果历史工具仍是同步函数，则放入线程池执行，
        避免阻塞事件循环。
        """
        if inspect.iscoroutinefunction(tool.handler):
            return await tool.handler(params, context)
        result = await asyncio.to_thread(tool.handler, params, context)
        if inspect.isawaitable(result):
            return await result
        return result

    # ── 查询改写 ──────────────────────────────────────────────────────────────

    async def rewrite_query(self, query: str, n: int = 3) -> List[str]:
        """保留原始查询，并生成最多 n 个不同角度的子查询。"""
        prompt = f"""将以下用户查询改写为 {n} 个不同角度的搜索子查询，用于检索知识库。
要求：
1. 各子查询从规则、时效或处理方式等不同角度检索，保持原始诉求。
2. 每条子查询都必须保留与该角度有关、会影响结论的已知条件，包括业务阶段、已完成的操作、时间、金额及商品标识；不能将具体问题泛化后丢失这些条件。
3. 保留否定关系及其对应对象，区分“尚未审核”和“审核通过但未到账”等状态。
4. 不得添加用户未提供的状态、原因或处理结果，缺失的信息不能自行补全。

示例：用户问“退款都审核通过了，钱怎么还没到”，可改写为“退款审核通过后一般多久原路到账”和“退款审核通过后仍未到账如何核实进度”。
两条查询都保留“审核通过”，避免泛化成“退款处理要多久”而转去检索审核时效。

原始查询: "{query}"
仅返回包含 {n} 个字符串的 JSON 数组，不要解释。"""
        prompt = self._clean_text(prompt)
        try:
            resp = await self._client.messages.create(
                model=self._model, **response_options(self._model), max_tokens=256, temperature=0.3,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = extract_text_content(resp.content)
            s, e = raw.find("["), raw.rfind("]") + 1
            queries = json.loads(raw[s:e])
            if not isinstance(queries, list):
                raise ValueError("查询改写结果不是数组")
            # 原始查询也保留，清理、去重，并严格限制为“原始问题 + n 个改写”。
            cleaned = [
                self._clean_text(item).strip()
                for item in queries
                if self._clean_text(item).strip()
            ]
            return list(dict.fromkeys([query] + cleaned))[:n + 1]
        except Exception as ex:
            logger.warning(f"查询改写失败，使用原始查询: {ex}")
            return [query]

    async def search_with_rewrite(
        self,
        tool_name: str,
        query: str,
        top_k: int = 5,
        context: Optional[Dict[str, Any]] = None,
    ) -> ToolResult:
        """
        完整的混合检索链路：
        查询改写 → 每路向量/BM25 并行召回 → 一次全局 RRF → 模型重排 → Top-K

        这是解决"检索不全、召回不好"的完整方案。
        """
        # 1. 查询改写：生成多角度子查询
        sub_queries = await self.rewrite_query(query, n=2)
        logger.info(f"查询改写: {query!r} → {sub_queries}")

        # 2. 并行召回：每个查询分别产生向量和 BM25 两个排名列表。
        recall_k = max(top_k, 5)
        requests = [
            (sub_query, retrieval)
            for sub_query in sub_queries
            for retrieval in ("vector", "bm25")
        ]
        tasks = [
            self.call(
                tool_name,
                {
                    "query": sub_query,
                    "top_k": recall_k,
                    "retrieval": retrieval,
                },
                context,
                use_cache=True,
            )
            for sub_query, retrieval in requests
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        ranked_lists: List[List[Dict[str, Any]]] = []
        for (_, retrieval), result in zip(requests, results):
            if (
                isinstance(result, ToolResult)
                and result.success
                and not result.error
                and isinstance(result.data, list)
            ):
                ranked_list = []
                for item in result.data:
                    if not isinstance(item, dict) or item.get("fallback"):
                        continue
                    tagged = dict(item)
                    tagged["_retrieval_source"] = retrieval
                    ranked_list.append(tagged)
                if ranked_list:
                    ranked_lists.append(ranked_list)

        if not ranked_lists:
            return ToolResult(success=False, data=[], tool_name=tool_name, error="所有子查询均无结果")

        # 3. 一次全局 RRF：同时融合所有查询、所有检索方式的排名。
        candidate_count = max(self.RRF_CANDIDATE_COUNT, top_k * 2)
        fused = self._rrf_fuse(
            ranked_lists,
            limit=candidate_count,
            rrf_k=self.RRF_K,
        )

        # 4. 重排 RRF 候选集，取 Top-K。
        reranked = await self._rerank(query, fused, top_k)
        return ToolResult(success=True, data=reranked, tool_name=tool_name, reranked=True)

    @staticmethod
    def _rrf_fuse(
        ranked_lists: List[List[Dict[str, Any]]],
        *,
        limit: int,
        rrf_k: int = 60,
    ) -> List[Dict[str, Any]]:
        """
        Reciprocal Rank Fusion：只使用各列表中的名次，不直接比较不同分数尺度。

        同一个 Chunk 在多路查询、向量和 BM25 中反复排在前面时，其融合分数会累加。
        """
        if limit <= 0:
            return []

        scores: Dict[str, float] = {}
        items: Dict[str, Dict[str, Any]] = {}
        sources: Dict[str, set[str]] = {}
        first_seen: Dict[str, int] = {}
        seen_order = 0

        for ranked_list in ranked_lists:
            seen_in_list = set()
            for rank, raw_item in enumerate(ranked_list, start=1):
                if raw_item.get("chunk_id"):
                    key = str(raw_item["chunk_id"])
                else:
                    key = hashlib.md5(str(raw_item).encode()).hexdigest()
                if key in seen_in_list:
                    continue
                seen_in_list.add(key)

                if key not in items:
                    items[key] = dict(raw_item)
                    first_seen[key] = seen_order
                    seen_order += 1
                source = str(raw_item.get("_retrieval_source", "unknown"))
                sources.setdefault(key, set()).add(source)
                scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)

        ordered_keys = sorted(
            scores,
            key=lambda key: (-scores[key], first_seen[key]),
        )
        fused: List[Dict[str, Any]] = []
        for key in ordered_keys[:limit]:
            item = dict(items[key])
            item.pop("_retrieval_source", None)
            item["score"] = round(scores[key], 6)
            item["rrf_score"] = round(scores[key], 6)
            item["retrieval_sources"] = sorted(sources[key])
            fused.append(item)
        return fused

    # ── 结果重排 ──────────────────────────────────────────────────────────────

    @staticmethod
    def _rerank_excerpt(query: str, content: str, limit: int = 200) -> str:
        """优先截取查询中状态码、型号等精确词附近的正文，而非永远取开头。"""
        if len(content) <= limit:
            return content

        exact_terms = sorted(
            {
                token.lower()
                for token in re.findall(
                    r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*",
                    query,
                )
                if len(token) >= 3
            },
            key=len,
            reverse=True,
        )
        lowered_content = content.lower()
        for term in exact_terms:
            position = lowered_content.find(term)
            if position < 0:
                continue
            start = max(0, position - limit // 3)
            end = min(len(content), start + limit)
            start = max(0, end - limit)
            return content[start:end]
        return content[:limit]

    async def _rerank(self, query: str, items: List[Any], top_k: int) -> List[Any]:
        """
        优先使用专用重排模型，未配置时使用 LLM 重排。

        两种路径均保留来源信息，并按查询命中位置截取正文附近 200 字符。
        """
        if len(items) <= top_k:
            return items

        reranker = getattr(self, '_reranker', None)
        if reranker is not None and reranker.enabled:
            documents = [
                '\n'.join((
                    str(item.get('title', '')),
                    str(item.get('section', '')),
                    self._rerank_excerpt(query, str(item.get('content', '')), limit=200),
                ))
                if isinstance(item, dict) else self._rerank_excerpt(query, str(item), limit=200)
                for item in items
            ]
            try:
                indices = await reranker.rank(query, documents, top_k)
                return [items[index] for index in indices]
            except Exception as error:
                logger.warning('专用重排失败，保留融合排序: %s', type(error).__name__)
                return items[:top_k]

        # 只把来源信息和正文摘要交给 LLM。包含状态码或型号时截取命中位置附近，
        # 避免精确词位于长 Chunk 后部时在重排阶段“消失”。
        def rerank_text(item: Any) -> str:
            if not isinstance(item, dict):
                return str(item)[:200]
            payload = {
                "title": str(item.get("title", "")),
                "section": str(item.get("section", "")),
                "content": self._rerank_excerpt(
                    query,
                    str(item.get("content", "")),
                    limit=200,
                ),
            }
            return json.dumps(payload, ensure_ascii=False)

        items_text = "\n".join(
            f"{i}. {rerank_text(item)}"
            for i, item in enumerate(items)
        )
        prompt = f"""根据用户查询，对以下检索结果按相关性打分（0-10），返回 JSON 数组。
用户查询: "{query}"
检索结果:
{items_text}

返回格式（按相关性降序排列的索引列表）: [最相关的索引, ..., 最不相关的索引]
只返回 JSON 数组，不要其他文字。"""
        prompt = self._clean_text(prompt)

        try:
            resp = await self._client.messages.create(
                model=self._model, **response_options(self._model), max_tokens=256, temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = extract_text_content(resp.content)
            s, e = raw.find("["), raw.rfind("]") + 1
            order: List[int] = json.loads(raw[s:e])
            seen_indices = set()
            reranked = []
            for raw_index in order:
                if isinstance(raw_index, bool):
                    continue
                try:
                    i = int(raw_index)
                except (TypeError, ValueError):
                    continue
                if 0 <= i < len(items) and i not in seen_indices:
                    seen_indices.add(i)
                    reranked.append(items[i])

            # 模型可能遗漏索引、返回重复索引或只返回部分结果。
            # 用原召回顺序补齐，确保重排异常不会把有效候选变成空结果。
            for i, item in enumerate(items):
                if len(reranked) >= top_k:
                    break
                if i not in seen_indices:
                    seen_indices.add(i)
                    reranked.append(item)
            return reranked[:top_k]
        except Exception as ex:
            logger.warning(f"重排失败，返回原始顺序: {ex}")
            return items[:top_k]

    # ── 缓存 ──────────────────────────────────────────────────────────────────

    def _cache_key(self, name: str, params: Dict, rerank_top_k: int = 0) -> str:
        payload = {"params": params, "rerank_top_k": rerank_top_k}
        return f"{name}:{hashlib.md5(json.dumps(payload, sort_keys=True).encode()).hexdigest()}"

    def _get_cache(self, name: str, params: Dict, rerank_top_k: int = 0) -> Optional[Tuple[Any, bool]]:
        key = self._cache_key(name, params, rerank_top_k)
        if key in self._cache:
            data, expire_at, reranked = self._cache[key]
            if time.monotonic() < expire_at:
                return data, reranked
            del self._cache[key]
        return None

    def _set_cache(
        self,
        name: str,
        params: Dict,
        data: Any,
        ttl: float,
        rerank_top_k: int = 0,
        reranked: bool = False,
    ) -> None:
        if len(self._cache) >= 5000:
            # 清掉最旧的 1/4
            for k in list(self._cache)[:1250]:
                del self._cache[k]
        self._cache[self._cache_key(name, params, rerank_top_k)] = (data, time.monotonic() + ttl, reranked)

    # ── 参数校验 ──────────────────────────────────────────────────────────────

    _TYPE_MAP = {"string": str, "number": (int, float), "integer": int, "boolean": bool, "array": list, "object": dict}

    def _validate_params(self, tool: Tool, params: Dict[str, Any]) -> None:
        """根据工具的 JSON Schema 校验参数，不合法时抛出 ValueError。"""
        schema = tool.schema
        required = schema.get("required", [])
        properties = schema.get("properties", {})

        for field in required:
            if field not in params:
                raise ValueError(f"工具 {tool.name} 缺少必需参数: {field}")

        for key, value in params.items():
            if key in properties:
                expected_type = properties[key].get("type")
                if expected_type and expected_type in self._TYPE_MAP:
                    if not isinstance(value, self._TYPE_MAP[expected_type]):
                        raise ValueError(
                            f"工具 {tool.name} 参数 {key} 类型错误: 期望 {expected_type}，实际 {type(value).__name__}"
                        )

    @staticmethod
    def _clean_text(value: Any) -> str:
        """移除 Unicode 代理字符，避免 LLM 请求编码失败。"""
        if value is None:
            return ""
        if not isinstance(value, str):
            value = str(value)
        return value.encode("utf-8", errors="ignore").decode("utf-8")

    # ── 统计 ──────────────────────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        return {
            name: {
                "total": t.stats.total,
                "success_rate": round(t.stats.success_rate, 3),
                "avg_latency_ms": round(t.stats.avg_latency_ms, 1),
                "consecutive_fails": t.stats.consecutive_fails,
                "circuit_state": t.breaker.state.value,
            }
            for name, t in self._tools.items()
        }
