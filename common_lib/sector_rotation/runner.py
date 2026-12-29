"""Idempotent upsert runner and CLI entrypoint for Sector Rotation RRG pipeline."""

import argparse
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from common_lib.database.schemas import SCHEMAS
from common_lib.sector_rotation.calculator import compute_sector_rrg_and_momentum
from common_lib.sector_rotation.constants import ALL_SYMBOLS, BENCHMARK_SYMBOL
from common_lib.sector_rotation.fetcher import fetch_all_sector_ohlcv

logger = logging.getLogger("quant.sector_rotation.runner")


def ensure_sector_tables(engine: sa.Engine) -> None:
    """Idempotently creates sector_daily_ohlcv and sector_rrg_daily tables."""
    with engine.begin() as conn:
        for tbl in ("sector_daily_ohlcv", "sector_rrg_daily"):
            ddl = SCHEMAS[tbl]
            for stmt in [s.strip() for s in ddl.strip().split(";") if s.strip()]:
                conn.execute(sa.text(stmt))


def _dialect_insert(engine: sa.Engine, table: sa.Table):
    if engine.dialect.name == "postgresql":
        return pg_insert(table)
    return sqlite_insert(table)


def _df_to_records(df: pd.DataFrame, columns: List[str]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for row in df[columns].to_dict(orient="records"):
        clean: Dict[str, Any] = {}
        for k, v in row.items():
            clean[k] = None if pd.isna(v) else v
        records.append(clean)
    return records


def upsert_sector_ohlcv(engine: sa.Engine, df: pd.DataFrame, chunk_size: int = 500) -> int:
    """Upserts daily OHLCV rows into sector_daily_ohlcv idempotently in safe parameter batches."""
    if df is None or df.empty:
        return 0

    meta = sa.MetaData()
    table = sa.Table("sector_daily_ohlcv", meta, autoload_with=engine)
    cols = ["symbol", "trade_date", "open", "high", "low", "close", "adj_close", "volume", "source"]
    records = _df_to_records(df, cols)
    if not records:
        return 0

    with engine.begin() as conn:
        for i in range(0, len(records), chunk_size):
            batch = records[i : i + chunk_size]
            stmt = _dialect_insert(engine, table).values(batch)
            update_cols = {
                c: stmt.excluded[c]
                for c in ("open", "high", "low", "close", "adj_close", "volume", "source")
            }
            stmt = stmt.on_conflict_do_update(
                index_elements=["symbol", "trade_date"],
                set_=update_cols,
            )
            conn.execute(stmt)
    return len(records)


def upsert_sector_rrg(engine: sa.Engine, df: pd.DataFrame, chunk_size: int = 500) -> int:
    """Upserts daily RRG and momentum rows into sector_rrg_daily idempotently in safe parameter batches."""
    if df is None or df.empty:
        return 0

    meta = sa.MetaData()
    table = sa.Table("sector_rrg_daily", meta, autoload_with=engine)
    cols = [
        "symbol", "trade_date", "benchmark", "close",
        "rs_ratio", "rs_momentum", "quadrant",
        "ret_1d", "ret_3d", "ret_1w",
        "vol_1d_pct", "vol_3d_pct", "vol_1w_pct",
    ]
    records = _df_to_records(df, cols)
    if not records:
        return 0

    with engine.begin() as conn:
        for i in range(0, len(records), chunk_size):
            batch = records[i : i + chunk_size]
            stmt = _dialect_insert(engine, table).values(batch)
            update_cols = {
                c: stmt.excluded[c]
                for c in cols
                if c not in ("symbol", "trade_date", "benchmark")
            }
            stmt = stmt.on_conflict_do_update(
                index_elements=["symbol", "trade_date", "benchmark"],
                set_=update_cols,
            )
            conn.execute(stmt)
    return len(records)


def run_sector_rotation_sync(
    engine: Optional[sa.Engine] = None,
    backfill: bool = False,
    config: Optional[Any] = None,
    fetcher: Optional[Callable[..., Tuple[pd.DataFrame, List[str]]]] = None,
) -> Dict[str, Any]:
    """
    Runs the Sector Rotation ETL cycle:
      1. Ensure sector_daily_ohlcv and sector_rrg_daily tables exist.
      2. Fetch OHLCV bars (2y on backfill, 1mo on incremental).
      3. Upsert raw OHLCV into sector_daily_ohlcv.
      4. Read full OHLCV history from DB to compute accurate EMA-26 & 20d avg volume.
      5. Upsert computed RRG/momentum rows into sector_rrg_daily.
    """
    if engine is None:
        from common_lib.connectors.postgres import get_postgres_engine
        engine = get_postgres_engine(config)

    ensure_sector_tables(engine)

    fetch_fn = fetcher or fetch_all_sector_ohlcv
    ohlcv_df, failed_symbols = fetch_fn(symbols=ALL_SYMBOLS, backfill=backfill)

    if ohlcv_df.empty:
        return {
            "status": "no_data",
            "backfill": backfill,
            "ohlcv_rows_upserted": 0,
            "rrg_rows_upserted": 0,
            "failed_symbols": failed_symbols,
            "latest_date": None,
        }

    ohlcv_upserted = upsert_sector_ohlcv(engine, ohlcv_df)

    with engine.connect() as conn:
        history_df = pd.read_sql_query(
            sa.text(
                "SELECT symbol, trade_date, open, high, low, close, adj_close, volume "
                "FROM sector_daily_ohlcv ORDER BY trade_date ASC, symbol ASC"
            ),
            conn,
        )

    rrg_df = compute_sector_rrg_and_momentum(history_df, benchmark=BENCHMARK_SYMBOL)
    if not backfill and not rrg_df.empty:
        unique_dates = sorted(rrg_df["trade_date"].unique())
        recent_dates = set(unique_dates[-30:])
        rrg_df = rrg_df[rrg_df["trade_date"].isin(recent_dates)].copy()

    rrg_upserted = upsert_sector_rrg(engine, rrg_df)
    latest_date = str(rrg_df["trade_date"].max()) if not rrg_df.empty else None

    summary = {
        "status": "ok" if not failed_symbols else "partial",
        "backfill": backfill,
        "ohlcv_rows_upserted": ohlcv_upserted,
        "rrg_rows_upserted": rrg_upserted,
        "failed_symbols": failed_symbols,
        "latest_date": latest_date,
    }
    logger.info(f"Sector rotation sync completed: {summary}")
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Sector Rotation RRG & Momentum ETL Runner")
    parser.add_argument("--backfill", action="store_true", help="Backfill 2 years of daily OHLCV and RRG history")
    args = parser.parse_args()
    result = run_sector_rotation_sync(backfill=args.backfill)
    print(result)


if __name__ == "__main__":
    main()
