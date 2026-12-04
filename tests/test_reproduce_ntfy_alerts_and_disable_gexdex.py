import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

COMMON_LIB_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = COMMON_LIB_ROOT.parent
GEXDEX_ROOT = WORKSPACE_ROOT / "gexdex-snapshot-pipeline"

if str(COMMON_LIB_ROOT) not in sys.path:
    sys.path.insert(0, str(COMMON_LIB_ROOT))


def test_ntfy_title_header_is_latin1_encodable():
    """HTTP headers in requests/http.client must be latin-1 encodable (no raw emoji crash)."""
    from common_lib.connectors import nfty

    captured = {}

    def fake_post(url, data=None, headers=None, auth=None, verify=True, timeout=10):
        # Reproduce exact http.client.HTTPConnection.putheader latin-1 encoding check
        for k, v in (headers or {}).items():
            v.encode("latin-1")
        captured["headers"] = headers
        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status.return_value = None
        return resp

    with patch("common_lib.connectors.nfty.requests.post", side_effect=fake_post):
        nfty.send_ntfy_notification(
            endpoint="http://192.168.1.68:8090",
            topic="quant_alerts",
            title="🚨 PIPELINE FAILURE: gexdex_snapshot",
            message="Test body with emoji 🚨",
            priority=5,
            tags="rotating_light,skull,error",
        )

    assert "Title" in captured["headers"]
    assert "PIPELINE FAILURE: gexdex_snapshot" in captured["headers"]["Title"]


def test_dispatch_pipeline_failure_alert_ascii_title_and_skipped_downstream():
    """Failure alert must use latin-1 safe title and include downstream skipped pipelines."""
    from common_lib.connectors import alerts

    captured = {}

    def fake_send(endpoint, topic, title, message, priority=3, tags=None, auth=None, timeout=10):
        title.encode("latin-1")
        captured.update(
            {"endpoint": endpoint, "topic": topic, "title": title, "message": message, "priority": priority}
        )
        return MagicMock(status_code=200)

    cfg = SimpleNamespace(ntfy_endpoint="http://192.168.1.68:8090")
    with patch("common_lib.connectors.nfty.send_ntfy_notification", side_effect=fake_send):
        ok = alerts.dispatch_pipeline_failure_alert(
            pipeline_name="gexdex_snapshot",
            error="Auth failed",
            session_date=date(2026, 12, 3),
            skipped_downstream=["market_confluence"],
            config=cfg,
        )

    assert ok is True
    assert captured["topic"] == "quant_alerts"
    assert captured["priority"] == 5
    assert "market_confluence" in captured["message"]


def test_resolve_ntfy_endpoint_loads_config_when_none(monkeypatch):
    """When config is None and NTFY_ENDPOINT env is unset, resolve_ntfy_endpoint must check load_config()."""
    from common_lib.connectors import alerts

    monkeypatch.delenv("NTFY_ENDPOINT", raising=False)
    fake_cfg = SimpleNamespace(ntfy_endpoint="http://192.168.1.68:8090/")

    with patch("common_lib.config.main_config.load_config", return_value=fake_cfg):
        endpoint = alerts.resolve_ntfy_endpoint(config=None)

    assert endpoint == "http://192.168.1.68:8090"


def test_gexdex_and_market_confluence_disabled_in_daily_cycle():
    """gexdex_snapshot and market_confluence must be disabled in Prefect and in-process DAG cycles."""
    from common_lib.orchestration import prefect_flow, registry, executor

    assert "gexdex_snapshot" not in prefect_flow.ACTIVE_PIPELINES
    assert "market_confluence" not in prefect_flow.ACTIVE_PIPELINES
    assert "gexdex_snapshot" in prefect_flow.INACTIVE_PIPELINES
    assert "market_confluence" in prefect_flow.INACTIVE_PIPELINES

    assert registry.PIPELINE_DAG["gexdex_snapshot"].get("enabled") is False
    assert registry.PIPELINE_DAG["market_confluence"].get("enabled") is False

    fake_engine = MagicMock()
    with patch("common_lib.orchestration.executor.get_all_pipeline_statuses", return_value={}), patch(
        "common_lib.orchestration.executor.check_upstream_dependencies", return_value=(True, [], {})
    ):
        plan_res = executor.run_dag_cycle(
            engine=fake_engine,
            session_date=date(2026, 12, 3),
            dry_run=True,
            dag=registry.PIPELINE_DAG,
        )

    planned_names = [item["pipeline_name"] for item in plan_res["plan"]]
    assert "gexdex_snapshot" not in planned_names
    assert "market_confluence" not in planned_names
    assert "unusual_option_flow" in planned_names
    assert "quant_levels" in planned_names


def test_flow_watchlist_suppresses_ntfy_warning_on_zero_rows():
    """Failures-only policy: missing flow data warning must log only and NOT send NTFY."""
    if str(GEXDEX_ROOT) not in sys.path:
        sys.path.insert(0, str(GEXDEX_ROOT))
    from src.pipeline import flow_watchlist

    fake_conn = MagicMock()
    fake_conn.execute.return_value.scalar.return_value = 0
    fake_engine = MagicMock()
    fake_engine.connect.return_value.__enter__.return_value = fake_conn

    cfg = SimpleNamespace(ntfy_endpoint="http://192.168.1.68:8090")
    with patch("common_lib.connectors.nfty.send_ntfy_notification") as mock_send:
        exists = flow_watchlist.check_session_flow_exists(fake_engine, date(2026, 12, 3), config=cfg)

    assert exists is False
    mock_send.assert_not_called()
