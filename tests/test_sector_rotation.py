"""Unit tests for common_lib.sector_rotation calculator, fetcher parser, and idempotent runner."""

from datetime import date, timedelta
import numpy as np
import pandas as pd
import sqlalchemy as sa

from common_lib.sector_rotation import (
    ALL_SYMBOLS,
    SECTOR_SYMBOLS,
    classify_quadrant,
    compute_cumulative_performance,
    compute_sector_rrg_and_momentum,
    run_sector_rotation_sync,
)
from common_lib.sector_rotation.fetcher import parse_yahoo_chart_payload
from common_lib.orchestration.registry import PIPELINE_DAG


def _make_synthetic_ohlcv(days: int = 60) -> pd.DataFrame:
    start = date(2026, 9, 1)
    rows = []
    for i in range(days):
        d = start + timedelta(days=i)
        spy_price = 500.0 + i * 0.5
        rows.append(
            {
                "symbol": "SPY",
                "trade_date": d,
                "open": spy_price,
                "high": spy_price + 1,
                "low": spy_price - 1,
                "close": spy_price,
                "adj_close": spy_price,
                "volume": 1000000,
                "source": "yahoo",
            }
        )
        # XLK accelerating / compounding faster than SPY
        xlk_price = 200.0 * (1.01 ** i)
        rows.append(
            {
                "symbol": "XLK",
                "trade_date": d,
                "open": xlk_price,
                "high": xlk_price + 1,
                "low": xlk_price - 1,
                "close": xlk_price,
                "adj_close": xlk_price,
                "volume": 2000000 if i < days - 1 else 3000000,
                "source": "yahoo",
            }
        )
        # XLP lagging SPY
        xlp_price = 80.0 - i * 0.1
        rows.append(
            {
                "symbol": "XLP",
                "trade_date": d,
                "open": xlp_price,
                "high": xlp_price + 0.5,
                "low": xlp_price - 0.5,
                "close": xlp_price,
                "adj_close": xlp_price,
                "volume": 0 if i < 20 else 500000,
                "source": "yahoo",
            }
        )
    return pd.DataFrame(rows)


def test_classify_quadrant_boundaries():
    assert classify_quadrant(1.2, 0.5) == "LEADING"
    assert classify_quadrant(0.0, 0.0) == "LEADING"
    assert classify_quadrant(1.2, -0.1) == "WEAKENING"
    assert classify_quadrant(-0.5, -0.2) == "LAGGING"
    assert classify_quadrant(-0.5, 0.3) == "IMPROVING"
    assert classify_quadrant(None, 0.3) is None
    assert classify_quadrant(float("nan"), 0.3) is None


def test_compute_rrg_and_momentum_math():
    df = _make_synthetic_ohlcv(60)
    rrg = compute_sector_rrg_and_momentum(df, benchmark="SPY")
    assert not rrg.empty
    assert set(rrg["symbol"].unique()) == {"XLK", "XLP"}

    xlk_last = rrg[rrg["symbol"] == "XLK"].iloc[-1]
    xlp_last = rrg[rrg["symbol"] == "XLP"].iloc[-1]

    assert xlk_last["rs_ratio"] > 0
    assert xlk_last["quadrant"] == "LEADING"
    assert xlk_last["ret_1d"] > 0
    assert xlk_last["vol_1d_pct"] > 0

    assert xlp_last["rs_ratio"] < 0
    assert xlp_last["quadrant"] in ("LAGGING", "IMPROVING")
    assert xlp_last["ret_1d"] < 0

    # Zero finite violations
    for col in ("rs_ratio", "rs_momentum", "ret_1d", "ret_3d", "ret_1w", "vol_1d_pct", "vol_3d_pct", "vol_1w_pct"):
        vals = rrg[col].dropna().astype(float)
        assert np.all(np.isfinite(vals))


def test_compute_cumulative_performance_anchored_at_zero():
    df = _make_synthetic_ohlcv(40)
    perf = compute_cumulative_performance(df, window="1m", symbols=["XLK", "XLP"])
    assert perf["dates"]
    assert perf["series"]["XLK"][0] == 0.0
    assert perf["series"]["XLP"][0] == 0.0
    assert perf["series"]["XLK"][-1] > 0
    assert perf["series"]["XLP"][-1] < 0


def test_parse_yahoo_chart_payload():
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [1735257600, 1735344000, 1735430400],
                    "indicators": {
                        "quote": [
                            {
                                "open": [100.0, 101.0, None],
                                "high": [102.0, 103.0, None],
                                "low": [99.0, 100.0, None],
                                "close": [101.0, 102.0, None],
                                "volume": [1000, 1200, None],
                            }
                        ],
                        "adjclose": [{"adjclose": [100.5, 101.5, None]}],
                    },
                }
            ]
        }
    }
    parsed = parse_yahoo_chart_payload("xlk", payload)
    assert len(parsed) == 2
    assert list(parsed["symbol"]) == ["XLK", "XLK"]
    assert parsed.iloc[0]["adj_close"] == 100.5
    assert parsed.iloc[1]["volume"] == 1200


def test_runner_idempotent_upsert_sqlite():
    engine = sa.create_engine("sqlite:///:memory:")
    sample_df = _make_synthetic_ohlcv(35)

    def fake_fetcher(symbols=None, backfill=False):
        return sample_df.copy(), []

    res1 = run_sector_rotation_sync(engine=engine, backfill=True, fetcher=fake_fetcher)
    assert res1["status"] == "ok"
    assert res1["ohlcv_rows_upserted"] == len(sample_df)

    # Second run upserts idempotently without duplicating rows
    res2 = run_sector_rotation_sync(engine=engine, backfill=True, fetcher=fake_fetcher)
    assert res2["status"] == "ok"

    with engine.connect() as conn:
        ohlcv_cnt = conn.execute(sa.text("SELECT COUNT(*) FROM sector_daily_ohlcv")).scalar()
        rrg_cnt = conn.execute(sa.text("SELECT COUNT(*) FROM sector_rrg_daily")).scalar()

    assert ohlcv_cnt == len(sample_df)
    assert rrg_cnt == 70  # 35 days * (XLK, XLP)


def test_pipeline_dag_registration():
    assert "sector_rotation" in PIPELINE_DAG
    assert "sector_daily_ohlcv" in PIPELINE_DAG["sector_rotation"]["target_tables"]
    assert "sector_rrg_daily" in PIPELINE_DAG["sector_rotation"]["target_tables"]
    assert len(SECTOR_SYMBOLS) == 11
    assert len(ALL_SYMBOLS) == 12
