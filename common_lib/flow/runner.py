import logging
from datetime import datetime, date, timedelta
from typing import Optional
import pandas as pd

from common_lib.config.main_config import load_config, MainConfig
from common_lib.flow import extract, transform, load

logger = logging.getLogger("quant.gateway.flow_pipeline.runner")


def run_daily_incremental(config: Optional[MainConfig] = None) -> int:
    try:
        if config is None:
            config = load_config()

        latest_date = load.get_latest_recorded_date(config)
        if latest_date:
            cutoff_date = latest_date
            logger.info(f"Found latest recorded date in DB: {latest_date}")
        else:
            cutoff_date = (datetime.now() - timedelta(days=30)).date()
            logger.info(f"No previous records found in DB. Ingesting last 30 days (cutoff: {cutoff_date}).")

        session = extract.get_authenticated_flow_session(config)
        symbols = extract.extract_all_displayed_symbols(config, session)
        if not symbols:
            logger.warning("Could not extract active symbol list, using fallback watchlist.")
            symbols = ["SPY", "QQQ", "NVDA", "TSLA", "AAPL", "AMD", "MSFT", "AMZN", "META", "GOOGL", "IWM", "COIN"]

        logger.info(f"Targeting {len(symbols)} universe symbols.")
        all_raw_records = []
        for sym in symbols:
            recs = extract.extract_flow_for_symbol(config, sym, cutoff_date=cutoff_date, session=session)
            if recs:
                all_raw_records.extend(recs)

        rows_inserted = 0
        if not all_raw_records:
            logger.info("Zero new flow records detected beyond cutoff date.")
        else:
            df_clean = transform.transform_flow_records(all_raw_records)
            rows_inserted = load.run(config, df_clean, write_mode="upsert")
            logger.info(f"Incremental flow sync completed. Rows inserted: {rows_inserted}")

        try:
            raw_oi = extract.extract_oi_changes(config, session=session)
            if raw_oi:
                df_oi = transform.transform_oi_change_records(raw_oi)
                oi_inserted = load.run_oi_changes(config, df_oi)
                logger.info(f"OI changes sync completed. Rows inserted: {oi_inserted}")
        except Exception as oi_ex:
            logger.warning(f"Non-fatal error syncing Large OI Increase/Decrease tables: {oi_ex}")

        return rows_inserted

    except Exception as ex:
        logger.error(f"Options Flow incremental pipeline crash: {ex}", exc_info=True)
        try:
            from common_lib.connectors.alerts import dispatch_pipeline_failure_alert
            dispatch_pipeline_failure_alert(
                pipeline_name="Unusual Options Flow",
                error=ex,
                config=config
            )
        except Exception as alert_ex:
            logger.error(f"Failed to dispatch failure alert: {alert_ex}")
        raise
