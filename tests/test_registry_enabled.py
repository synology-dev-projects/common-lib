from common_lib.orchestration.registry import PIPELINE_DAG


def test_gexdex_and_confluence_enabled():
    assert PIPELINE_DAG["gexdex_snapshot"].get("enabled", True) is True
    assert PIPELINE_DAG["market_confluence"].get("enabled", True) is True
