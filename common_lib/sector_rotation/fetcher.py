"""Lightweight Yahoo Finance v8 Chart JSON daily OHLCV fetcher."""

import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

from common_lib.sector_rotation.constants import ALL_SYMBOLS

logger = logging.getLogger("quant.sector_rotation.fetcher")

YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}
REQUEST_TIMEOUT = (5.0, 15.0)


def parse_yahoo_chart_payload(symbol: str, payload: Dict[str, Any]) -> pd.DataFrame:
    """Parses a Yahoo Finance v8 chart JSON payload into canonical daily OHLCV rows."""
    clean_sym = symbol.strip().upper()
    results = (payload or {}).get("chart", {}).get("result") or []
    if not results:
        return pd.DataFrame()

    res0 = results[0]
    timestamps = res0.get("timestamp") or []
    indicators = res0.get("indicators") or {}
    quote_list = indicators.get("quote") or [{}]
    quote = quote_list[0] if quote_list else {}
    adj_list = indicators.get("adjclose") or [{}]
    adj_closes = (adj_list[0] if adj_list else {}).get("adjclose") or []

    opens = quote.get("open") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    closes = quote.get("close") or []
    volumes = quote.get("volume") or []

    rows_by_date: Dict[Any, Dict[str, Any]] = {}
    for idx, ts in enumerate(timestamps):
        if ts is None:
            continue
        close_val = closes[idx] if idx < len(closes) else None
        if close_val is None:
            continue

        trade_date = datetime.fromtimestamp(float(ts), tz=timezone.utc).date()
        adj_val = adj_closes[idx] if idx < len(adj_closes) and adj_closes[idx] is not None else close_val
        open_val = opens[idx] if idx < len(opens) else None
        high_val = highs[idx] if idx < len(highs) else None
        low_val = lows[idx] if idx < len(lows) else None
        vol_val = volumes[idx] if idx < len(volumes) and volumes[idx] is not None else 0

        rows_by_date[trade_date] = {
            "symbol": clean_sym,
            "trade_date": trade_date,
            "open": round(float(open_val), 4) if open_val is not None else None,
            "high": round(float(high_val), 4) if high_val is not None else None,
            "low": round(float(low_val), 4) if low_val is not None else None,
            "close": round(float(close_val), 4),
            "adj_close": round(float(adj_val), 4),
            "volume": int(max(0, vol_val)),
            "source": "yahoo",
        }

    if not rows_by_date:
        return pd.DataFrame()

    df = pd.DataFrame(list(rows_by_date.values()))
    return df.sort_values("trade_date").reset_index(drop=True)


def fetch_yahoo_daily_ohlcv(
    symbol: str,
    range_str: str = "1mo",
    session: Optional[requests.Session] = None,
    max_attempts: int = 3,
) -> pd.DataFrame:
    """Fetches daily OHLCV bars from Yahoo v8 Chart JSON with explicit timeout and exponential backoff."""
    clean_sym = symbol.strip().upper()
    url = YAHOO_CHART_URL.format(symbol=clean_sym)
    params = {"range": range_str, "interval": "1d", "includePrePost": "false"}
    client = session or requests

    last_err: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = client.get(url, params=params, headers=DEFAULT_HEADERS, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            return parse_yahoo_chart_payload(clean_sym, resp.json())
        except Exception as exc:
            last_err = exc
            if attempt < max_attempts:
                backoff = min(10.0, float(2 ** attempt))
                logger.warning(f"[{clean_sym}] Yahoo fetch attempt {attempt}/{max_attempts} failed: {exc}. Retrying in {backoff}s.")
                time.sleep(backoff)

    raise RuntimeError(f"Failed to fetch Yahoo OHLCV for {clean_sym} after {max_attempts} attempts: {last_err}")


def fetch_all_sector_ohlcv(
    symbols: Optional[List[str]] = None,
    backfill: bool = False,
) -> Tuple[pd.DataFrame, List[str]]:
    """Fetches daily OHLCV for SPY + 11 sector ETFs. Returns (combined_df, failed_symbols)."""
    target_symbols = list(symbols or ALL_SYMBOLS)
    range_str = "2y" if backfill else "1mo"
    frames: List[pd.DataFrame] = []
    failed: List[str] = []

    with requests.Session() as session:
        for sym in target_symbols:
            try:
                df = fetch_yahoo_daily_ohlcv(sym, range_str=range_str, session=session)
                if not df.empty:
                    frames.append(df)
                else:
                    logger.warning(f"[{sym}] Yahoo returned empty OHLCV payload.")
                    failed.append(sym)
            except Exception as exc:
                logger.error(f"[{sym}] Sector OHLCV fetch error: {exc}")
                failed.append(sym)

    if not frames:
        return pd.DataFrame(), failed

    combined = pd.concat(frames, ignore_index=True)
    return combined, failed
