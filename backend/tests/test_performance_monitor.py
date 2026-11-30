import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.monitor.performance_monitor import PerformanceMonitor


def make_monitor(**kwargs):
    return PerformanceMonitor(
        SimpleNamespace(get_stats=lambda: {}),
        SimpleNamespace(get_stats=lambda: {}),
        **kwargs,
    )


@pytest.mark.parametrize('metric,bad,worse,recovered', [
    ('agent_avg_ms', 3600, 4200, 3000),
    ('tool_avg_ms', 6000, 6500, 5000),
    ('agent_success_rate', 0.8, 0.7, 0.9),
    ('tool_success_rate', 0.9, 0.8, 0.95),
])
def test_threshold_alert_is_updated_resolved_and_can_recur(metric, bad, worse, recovered):
    monitor = make_monitor()
    for _ in range(20):
        monitor._check_threshold(metric, bad, 'instance_0')
    assert len(monitor._alerts) == 1
    monitor._check_threshold(metric, worse, 'instance_0')
    assert monitor.summary()['active_alerts'][0]['value'] == worse

    monitor._check_threshold(metric, recovered, 'instance_0')
    assert monitor._alerts[0].resolved
    assert monitor.summary()['active_alerts'] == []

    monitor._check_threshold(metric, bad, 'instance_0')
    assert len(monitor._alerts) == 2
    assert len(monitor.summary()['active_alerts']) == 1


def test_alerts_for_distinct_instances_and_metrics_remain_independent():
    monitor = make_monitor()
    for _ in range(5):
        monitor._check_threshold('agent_avg_ms', 3600, 'billing_0')
        monitor._check_threshold('agent_avg_ms', 4000, 'logistics_0')
        monitor._check_threshold('agent_success_rate', 0.7, 'billing_0')
    assert len(monitor.summary()['active_alerts']) == 3
    monitor._check_threshold('agent_avg_ms', 3000, 'billing_0')
    assert {alert['metric'] for alert in monitor.summary()['active_alerts']} == {
        'agent_avg_ms:logistics_0', 'agent_success_rate:billing_0',
    }


def test_webhook_is_sent_once_per_incident():
    async def run():
        monitor = make_monitor(webhook_url='https://example.invalid/alerts')
        monitor._send_webhook = AsyncMock()
        for _ in range(10):
            monitor._check_threshold('agent_avg_ms', 4000, 'billing_0')
        await asyncio.sleep(0)
        assert monitor._send_webhook.await_count == 1
        monitor._check_threshold('agent_avg_ms', 1000, 'billing_0')
        monitor._check_threshold('agent_avg_ms', 4000, 'billing_0')
        await asyncio.sleep(0)
        assert monitor._send_webhook.await_count == 2
    asyncio.run(run())
