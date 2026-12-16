from common_lib.orchestration import prefect_flow
from common_lib.orchestration.registry import PIPELINE_DAG


def test_gexdex_and_confluence_enabled():
    assert PIPELINE_DAG["gexdex_snapshot"].get("enabled", True) is True
    assert PIPELINE_DAG["market_confluence"].get("enabled", True) is True
    assert "gexdex_snapshot" in prefect_flow.ACTIVE_PIPELINES
    assert "market_confluence" in prefect_flow.ACTIVE_PIPELINES
    assert "gexdex_snapshot" not in prefect_flow.INACTIVE_PIPELINES
    assert "market_confluence" not in prefect_flow.INACTIVE_PIPELINES
