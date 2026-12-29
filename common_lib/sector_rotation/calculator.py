"""Pure vectorized calculator for Sector RRG, momentum returns, relative volume, and cumulative performance."""

from datetime import date, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from common_lib.sector_rotation.constants import BENCHMARK_SYMBOL, SECTOR_SYMBOLS


def _sanitize_float(val: Any, ndigits: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(f):
        return None
    return round(f, ndigits)


def classify_quadrant(rs_ratio: Optional[float], rs_momentum: Optional[float]) -> Optional[str]:
    """Classifies 0%-centered RS-Ratio and RS-Momentum into canonical RRG quadrants."""
    if rs_ratio is None or rs_momentum is None:
        return None
    if not (np.isfinite(rs_ratio) and np.isfinite(rs_momentum)):
        return None
    if rs_ratio >= 0 and rs_momentum >= 0:
        return "LEADING"
    if rs_ratio >= 0 and rs_momentum < 0:
        return "WEAKENING"
    if rs_ratio < 0 and rs_momentum < 0:
        return "LAGGING"
    return "IMPROVING"


def compute_sector_rrg_and_momentum(
    ohlcv_df: pd.DataFrame,
    benchmark: str = BENCHMARK_SYMBOL,
) -> pd.DataFrame:
    """
    Computes daily 0%-centered percentage RS-Ratio, RS-Momentum, quadrant,
    1D/3D/1W returns, and relative volume vs 20-day rolling average volume.

    Formulas:
        RS_t          = adj_close_sector / adj_close_benchmark
        RS-Ratio_t    = (EMA_10(RS) / EMA_26(RS) - 1) * 100
        RS-Momentum_t = EMA_5(RS-Ratio_t - RS-Ratio_{t-5})
    """
    if ohlcv_df is None or ohlcv_df.empty:
        return pd.DataFrame()

    df = ohlcv_df.copy()
    df["symbol"] = df["symbol"].astype(str).str.upper()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["adj_close"] = pd.to_numeric(df["adj_close"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)

    bench_sym = benchmark.upper()
    bench_df = (
        df[df["symbol"] == bench_sym][["trade_date", "adj_close"]]
        .dropna(subset=["adj_close"])
        .drop_duplicates(subset=["trade_date"], keep="last")
        .sort_values("trade_date")
        .rename(columns={"adj_close": "bench_adj_close"})
    )
    if bench_df.empty:
        return pd.DataFrame()

    results: List[pd.DataFrame] = []
    sector_symbols = [s for s in df["symbol"].unique() if s != bench_sym]

    for sym in sorted(sector_symbols):
        sdf = (
            df[df["symbol"] == sym]
            .drop_duplicates(subset=["trade_date"], keep="last")
            .sort_values("trade_date")
            .merge(bench_df, on="trade_date", how="inner")
        )
        if sdf.empty:
            continue

        valid_bench = sdf["bench_adj_close"].replace(0.0, np.nan)
        rs = sdf["adj_close"] / valid_bench
        ema_fast = rs.ewm(span=10, adjust=False).mean()
        ema_slow = rs.ewm(span=26, adjust=False).mean()

        rs_ratio = ((ema_fast / ema_slow.replace(0.0, np.nan)) - 1.0) * 100.0
        rs_momentum = (rs_ratio - rs_ratio.shift(5)).ewm(span=5, adjust=False).mean()

        ret_1d = sdf["adj_close"].pct_change(1) * 100.0
        ret_3d = sdf["adj_close"].pct_change(3) * 100.0
        ret_1w = sdf["adj_close"].pct_change(5) * 100.0

        vol_avg_20 = sdf["volume"].rolling(20, min_periods=5).mean().replace(0.0, np.nan)
        vol_1d_pct = ((sdf["volume"] - vol_avg_20) / vol_avg_20) * 100.0
        vol_3d_pct = ((sdf["volume"].rolling(3, min_periods=1).mean() - vol_avg_20) / vol_avg_20) * 100.0
        vol_1w_pct = ((sdf["volume"].rolling(5, min_periods=1).mean() - vol_avg_20) / vol_avg_20) * 100.0

        out = pd.DataFrame(
            {
                "symbol": sym,
                "trade_date": sdf["trade_date"],
                "benchmark": bench_sym,
                "close": sdf["close"].apply(lambda v: _sanitize_float(v, 4)),
                "rs_ratio": rs_ratio.apply(lambda v: _sanitize_float(v, 4)),
                "rs_momentum": rs_momentum.apply(lambda v: _sanitize_float(v, 4)),
                "ret_1d": ret_1d.apply(lambda v: _sanitize_float(v, 4)),
                "ret_3d": ret_3d.apply(lambda v: _sanitize_float(v, 4)),
                "ret_1w": ret_1w.apply(lambda v: _sanitize_float(v, 4)),
                "vol_1d_pct": vol_1d_pct.apply(lambda v: _sanitize_float(v, 2)),
                "vol_3d_pct": vol_3d_pct.apply(lambda v: _sanitize_float(v, 2)),
                "vol_1w_pct": vol_1w_pct.apply(lambda v: _sanitize_float(v, 2)),
            }
        )
        out["quadrant"] = [
            classify_quadrant(r, m) for r, m in zip(out["rs_ratio"], out["rs_momentum"])
        ]
        results.append(out)

    if not results:
        return pd.DataFrame()

    return pd.concat(results, ignore_index=True).sort_values(["trade_date", "symbol"]).reset_index(drop=True)


def _window_start_date(latest_date: date, window: str) -> date:
    w = (window or "3m").strip().lower()
    if w == "1m":
        return latest_date - timedelta(days=31)
    if w == "3m":
        return latest_date - timedelta(days=92)
    if w == "6m":
        return latest_date - timedelta(days=183)
    if w == "ytd":
        return date(latest_date.year, 1, 1)
    if w == "1y":
        return latest_date - timedelta(days=366)
    return latest_date - timedelta(days=92)


def compute_cumulative_performance(
    ohlcv_df: pd.DataFrame,
    window: str = "3m",
    symbols: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Computes cumulative % return series anchored at 0.0% on the first session in the window.
    """
    if ohlcv_df is None or ohlcv_df.empty:
        return {"window": window, "start_date": None, "dates": [], "series": {}}

    df = ohlcv_df.copy()
    df["symbol"] = df["symbol"].astype(str).str.upper()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["adj_close"] = pd.to_numeric(df["adj_close"], errors="coerce")

    target_syms = [s.upper() for s in (symbols or SECTOR_SYMBOLS)]
    df = df[df["symbol"].isin(target_syms)].dropna(subset=["adj_close"])
    if df.empty:
        return {"window": window, "start_date": None, "dates": [], "series": {}}

    latest_date = df["trade_date"].max()
    cutoff = _window_start_date(latest_date, window)
    window_df = df[df["trade_date"] >= cutoff]
    if window_df.empty:
        window_df = df

    pivot = (
        window_df.drop_duplicates(subset=["symbol", "trade_date"], keep="last")
        .pivot(index="trade_date", columns="symbol", values="adj_close")
        .sort_index()
    )
    if pivot.empty:
        return {"window": window, "start_date": None, "dates": [], "series": {}}

    dates = [d.isoformat() for d in pivot.index]
    series: Dict[str, List[Optional[float]]] = {}
    for sym in target_syms:
        if sym not in pivot.columns:
            continue
        col = pivot[sym]
        first_valid = col.dropna()
        if first_valid.empty or first_valid.iloc[0] == 0:
            continue
        base = float(first_valid.iloc[0])
        pct_series = ((col / base) - 1.0) * 100.0
        series[sym] = [_sanitize_float(v, 2) for v in pct_series.tolist()]

    return {
        "window": (window or "3m").lower(),
        "start_date": dates[0] if dates else None,
        "dates": dates,
        "series": series,
    }
