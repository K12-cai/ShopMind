import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from app.api import main
from app.evaluation.evaluator import EndToEndEvaluator, QualityScores


def test_eval_requires_external_cases(monkeypatch):
    evaluator = SimpleNamespace(run=AsyncMock())
    monkeypatch.setattr(main, "_evaluator", evaluator)
    client = TestClient(main.app)
    for body in (None, {}, {"dialog_cases": [{"turns": ["  "]}]}):
        response = client.post("/eval/run", json=body)
        assert response.status_code == 422
    evaluator.run.assert_not_awaited()


def test_eval_accepts_single_and_multi_turn_cases(monkeypatch):
    report = SimpleNamespace(
        pass_rate=1.0, total=3, passed=3, avg_scores={},
        regressions=[], recommendations=[], results=[],
    )
    evaluator = SimpleNamespace(run=AsyncMock(return_value=report))
    monkeypatch.setattr(main, "_evaluator", evaluator)
    body = {"dialog_cases": [{"question": "test"}, {"turns": ["first", "second"]}]}
    response = TestClient(main.app).post("/eval/run", json=body)
    assert response.status_code == 200
    assert response.json()["total"] == 3
    assert evaluator.run.call_args.kwargs["dialog_cases"] == body["dialog_cases"]


def test_multi_turn_judge_receives_previous_actual_answer():
    async def run():
        evaluator = EndToEndEvaluator.__new__(EndToEndEvaluator)
        evaluator._orchestrator = SimpleNamespace(run=AsyncMock(return_value=SimpleNamespace(
            response="actual answer", agent_type=SimpleNamespace(value="general"), intent=None,
        )))
        evaluator._judge = SimpleNamespace(judge=AsyncMock(return_value=QualityScores(1, 1, 1, 1)))
        results = await evaluator._evaluate_dialog_case({"turns": ["first", "second"]}, 0)
        assert len(results) == 2
        assert evaluator._judge.judge.call_args_list[0].kwargs["context"] is None
        assert "actual answer" in evaluator._judge.judge.call_args_list[1].kwargs["context"]
    asyncio.run(run())
