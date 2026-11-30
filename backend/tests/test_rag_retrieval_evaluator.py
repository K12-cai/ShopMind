import hashlib
import json
import sys
import types
from collections import Counter
from pathlib import Path


if "chromadb" not in sys.modules:
    try:
        import chromadb  # noqa: F401
    except ModuleNotFoundError:
        sys.modules["chromadb"] = types.ModuleType("chromadb")

from app.evaluation.rag_retrieval_evaluator import (
    average_metrics,
    calculate_case_metrics,
    load_suite,
)
from app.tooling.knowledge_base import KnowledgeBase


ROOT = Path(__file__).resolve().parents[1]


def test_calculate_case_metrics():
    metrics = calculate_case_metrics(
        ["wrong-1", "relevant-a", "wrong-2", "relevant-b", "wrong-3"],
        ["relevant-a", "relevant-b"],
        top_k=5,
    )

    assert metrics == {
        "hit_at_k": 1.0,
        "recall_at_k": 1.0,
        "precision_at_k": 0.4,
        "mrr": 0.5,
    }


def test_average_metrics_includes_failed_zero_score_cases():
    rows = [
        {"metrics": {
            "hit_at_k": 1.0,
            "recall_at_k": 1.0,
            "precision_at_k": 0.2,
            "mrr": 1.0,
        }},
        {"metrics": {
            "hit_at_k": 0.0,
            "recall_at_k": 0.0,
            "precision_at_k": 0.0,
            "mrr": 0.0,
        }},
    ]

    assert average_metrics(rows) == {
        "hit_at_k": 0.5,
        "recall_at_k": 0.5,
        "precision_at_k": 0.1,
        "mrr": 0.5,
    }









def test_load_suite_accepts_external_cases(tmp_path):
    path = tmp_path / "suite.json"
    data = {"suite_id": "unit-test", "cases": [
        {"id": "sample", "query": "test query", "relevant_chunk_ids": ["a", "b"]}
    ]}
    path.write_text(json.dumps(data), encoding="utf-8")
    assert load_suite(path) == data


def test_load_suite_rejects_empty_cases(tmp_path):
    import pytest
    path = tmp_path / "suite.json"
    path.write_text('{"cases": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="cases"):
        load_suite(path)
