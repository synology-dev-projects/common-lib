from unittest.mock import MagicMock, patch
import pandas as pd
import sqlalchemy as sa
from pydantic import SecretStr

import common_lib.connectors.postgres as pg_conn
from common_lib.config.main_config import MainConfig
from common_lib.flow.transform import transform_flow_records


def _mock_config():
    config = MagicMock(spec=MainConfig)
    config.db_type = "postgres"
    config.postgres_host = "localhost"
    config.postgres_port = 5432
    config.postgres_db = "test_quant_db"
    config.postgres_user = "test_user"
    config.postgres_pass = SecretStr("secret_password")
    return config


def test_transform_flow_records_deduplicates_flow_id():
    """Duplicate prints in a single scrape batch must not emit duplicate flow_id rows."""
    raw = [
        {
            "trade_date": "2026-12-09",
            "order_type": "Buy Call",
            "symbol": "ABBV",
            "strike": "340.00 (17 %)",
            "exp": "2027-06-17",
            "oi": "0",
            "premium": "$315K",
            "net_score": 0.0,
        },
        {
            "trade_date": "2026-12-09",
            "order_type": "Buy Call",
            "symbol": "ABBV",
            "strike": "340.00 (17 %)",
            "exp": "2027-06-17",
            "oi": "12",
            "premium": "$315K",
            "net_score": 0.0,
        },
    ]

    df = transform_flow_records(raw)

    assert len(df) == 1
    assert df["flow_id"].is_unique


def test_write_to_postgres_upsert_deduplicates_pks():
    """write_to_postgres_upsert must deduplicate on pks to prevent PostgreSQL CardinalityViolation."""
    df = pd.DataFrame([
        {"flow_id": "dup_1", "symbol": "ABBV", "premium": 315000.0, "open_interest": 0},
        {"flow_id": "dup_1", "symbol": "ABBV", "premium": 315000.0, "open_interest": 12},
        {"flow_id": "uniq_2", "symbol": "NVDA", "premium": 500000.0, "open_interest": 5},
    ])

    mock_conn = MagicMock()
    mock_engine = MagicMock()
    mock_engine.begin.return_value.__enter__.return_value = mock_conn

    tbl = sa.Table(
        "unusual_option_flow_te",
        sa.MetaData(),
        sa.Column("flow_id", sa.String, primary_key=True),
        sa.Column("symbol", sa.String),
        sa.Column("premium", sa.Float),
        sa.Column("open_interest", sa.Integer),
    )

    with patch.object(pg_conn, "_get_postgres_engine", return_value=mock_engine), \
         patch("sqlalchemy.Table", return_value=tbl):
        pg_conn.write_to_postgres_upsert(_mock_config(), df, "unusual_option_flow_te", ["flow_id"])

    executed_stmt = mock_conn.execute.call_args[0][0]
    compiled_params = executed_stmt.compile().params
    flow_ids = [v for k, v in compiled_params.items() if k.startswith("flow_id")]
    assert len(flow_ids) == 2
    assert set(flow_ids) == {"dup_1", "uniq_2"}
