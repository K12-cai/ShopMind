"""轻量 RAG 检索评测器。

通过真实 /search 接口评测纯向量基线或当前完整混合检索链路。
只评价检索结果，不评价 Agent 最终回答。
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


METRIC_NAMES = ("hit_at_k", "recall_at_k", "precision_at_k", "mrr")


def load_suite(path: Path) -> Dict[str, Any]:
    """读取并校验评测集的基础结构。"""
    suite = json.loads(path.read_text(encoding="utf-8"))
    cases = suite.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("评测文件必须包含非空 cases 数组")
    return suite


def calculate_case_metrics(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    top_k: int,
) -> Dict[str, float]:
    """按 chunk_id 计算单题 Hit、Recall、Precision 和 Reciprocal Rank。"""
    top_ids = list(retrieved_ids[:top_k])
    relevant = set(relevant_ids)
    matched = relevant.intersection(top_ids)

    first_rank = next(
        (rank for rank, chunk_id in enumerate(top_ids, start=1) if chunk_id in relevant),
        None,
    )
    return {
        "hit_at_k": 1.0 if matched else 0.0,
        "recall_at_k": len(matched) / len(relevant) if relevant else 0.0,
        "precision_at_k": len(matched) / top_k if top_k else 0.0,
        "mrr": 1.0 / first_rank if first_rank else 0.0,
    }


def average_metrics(results: Iterable[Dict[str, Any]]) -> Dict[str, float]:
    """汇总一组单题结果；失败请求已在单题中记为零分。"""
    rows = list(results)
    if not rows:
        return {name: 0.0 for name in METRIC_NAMES}
    return {
        name: round(statistics.mean(row["metrics"][name] for row in rows), 4)
        for name in METRIC_NAMES
    }


def search_api(
    base_url: str,
    query: str,
    top_k: int,
    timeout_s: float,
    pipeline: str,
) -> List[Dict[str, Any]]:
    """调用真实 /search 接口并返回最终 Top-K。"""
    params = urllib.parse.urlencode({
        "query": query,
        "top_k": top_k,
        "pipeline": pipeline,
    })
    url = f"{base_url.rstrip('/')}/search?{params}"
    request = urllib.request.Request(
        url,
        data=b"",
        method="POST",
        headers={"Accept": "application/json", "Cache-Control": "no-cache"},
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        payload = json.loads(response.read().decode("utf-8"))

    results = payload.get("results")
    if not isinstance(results, list):
        raise ValueError("/search 未返回 results 数组")
    return results[:top_k]


def discover_runtime_model(base_url: str, timeout_s: float) -> str:
    """从健康接口读取实际运行模型，避免报告只记录本机环境变量。"""
    url = f"{base_url.rstrip('/')}/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as response:
            payload = json.loads(response.read().decode("utf-8"))
        agents = payload.get("agents", {})
        models = sorted({
            str(stats["model"])
            for stats in agents.values()
            if isinstance(stats, dict) and stats.get("model")
        })
        if len(models) == 1:
            return models[0]
        if models:
            return ",".join(models)
    except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError):
        pass
    return os.getenv("ANTHROPIC_MODEL", "unknown")


def discover_knowledge_status(base_url: str, timeout_s: float) -> Dict[str, Any]:
    """读取实际运行的知识库集合和 Embedding，避免报告依赖本机环境变量。"""
    url = f"{base_url.rstrip('/')}/knowledge/stats"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if isinstance(payload, dict):
            return payload
    except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError):
        pass
    return {}


def evaluate(
    *,
    base_url: str,
    suite: Dict[str, Any],
    top_k: int,
    timeout_s: float,
    pipeline: str = "hybrid",
) -> Dict[str, Any]:
    """顺序执行评测，生成整体、分领域和逐题结果。"""
    started_at = datetime.now(timezone.utc)
    case_results: List[Dict[str, Any]] = []

    for case in suite["cases"]:
        case_started = time.monotonic()
        error = None
        items: List[Dict[str, Any]] = []
        try:
            items = search_api(
                base_url,
                case["query"],
                top_k,
                timeout_s,
                pipeline,
            )
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as ex:
            error = f"{type(ex).__name__}: {ex}"

        retrieved_ids = [
            str(item["chunk_id"])
            for item in items
            if isinstance(item, dict) and item.get("chunk_id")
        ]
        metrics = calculate_case_metrics(
            retrieved_ids,
            case["relevant_chunk_ids"],
            top_k,
        )
        first_relevant_rank = next(
            (
                rank
                for rank, chunk_id in enumerate(retrieved_ids, start=1)
                if chunk_id in set(case["relevant_chunk_ids"])
            ),
            None,
        )
        case_results.append({
            "id": case["id"],
            "domain": case["domain"],
            "difficulty": case.get("difficulty", "unknown"),
            "query": case["query"],
            "relevant_chunk_ids": case["relevant_chunk_ids"],
            "retrieved_chunk_ids": retrieved_ids,
            "first_relevant_rank": first_relevant_rank,
            "metrics": metrics,
            "latency_ms": round((time.monotonic() - case_started) * 1000, 2),
            "error": error,
        })

    by_domain_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_difficulty_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in case_results:
        by_domain_rows[row["domain"]].append(row)
        by_difficulty_rows[row["difficulty"]].append(row)

    completed_at = datetime.now(timezone.utc)
    knowledge_status = discover_knowledge_status(base_url, timeout_s)
    embedding_status = knowledge_status.get("embedding", {})
    return {
        "suite_id": suite.get("suite_id", "rag-retrieval-v1"),
        "pipeline": (
            "vector_only"
            if pipeline == "vector"
            else (
                "query_rewrite -> vector+bm25 -> global_rrf -> rerank"
            )
        ),
        "chunking_strategy": "markdown_section_then_sentence_length_500_overlap_80",
        "top_k": top_k,
        "collection_name": knowledge_status.get(
            "collection_name",
            os.getenv("KNOWLEDGE_COLLECTION_NAME", "unknown"),
        ),
        "corpus_file": knowledge_status.get("corpus_file", "unknown"),
        "embedding_provider": embedding_status.get("provider", "unknown"),
        "embedding_model": embedding_status.get("model", "unknown"),
        "rerank_model": knowledge_status.get("reranking", {}).get("model") if pipeline == "hybrid" else None,
        "model": discover_runtime_model(base_url, timeout_s),
        "started_at": started_at.isoformat(),
        "completed_at": completed_at.isoformat(),
        "duration_s": round((completed_at - started_at).total_seconds(), 2),
        "total_cases": len(case_results),
        "failed_cases": sum(1 for row in case_results if row["error"]),
        "metrics": average_metrics(case_results),
        "by_domain": {
            domain: {
                "total_cases": len(rows),
                "metrics": average_metrics(rows),
            }
            for domain, rows in sorted(by_domain_rows.items())
        },
        "by_difficulty": {
            difficulty: {
                "total_cases": len(rows),
                "metrics": average_metrics(rows),
            }
            for difficulty, rows in sorted(by_difficulty_rows.items())
        },
        "cases": case_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="运行 ShopMind RAG 检索基线评测")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--pipeline",
        choices=("vector", "hybrid"),
        default="hybrid",
        help="vector=仅原始问题的向量Top-K；hybrid=当前完整混合检索链路",
    )
    args = parser.parse_args()

    suite = load_suite(args.cases)
    top_k = args.top_k or int(suite.get("top_k", 5))
    report = evaluate(
        base_url=args.base_url,
        suite=suite,
        top_k=top_k,
        timeout_s=args.timeout,
        pipeline=args.pipeline,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(args.output),
        "total_cases": report["total_cases"],
        "failed_cases": report["failed_cases"],
        "metrics": report["metrics"],
    }, ensure_ascii=False, indent=2))
    return 1 if report["failed_cases"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
