"""Canonical SPY benchmark and 11 SPDR Sector ETF definitions."""

from typing import Dict, List

BENCHMARK_SYMBOL = "SPY"

SECTOR_ETFS: List[Dict[str, str]] = [
    {"symbol": "XLK", "name": "Technology", "short_name": "Tech", "color": "#3b82f6"},
    {"symbol": "XLF", "name": "Financials", "short_name": "Fin", "color": "#10b981"},
    {"symbol": "XLE", "name": "Energy", "short_name": "Energy", "color": "#f59e0b"},
    {"symbol": "XLV", "name": "Healthcare", "short_name": "Health", "color": "#ef4444"},
    {"symbol": "XLI", "name": "Industrials", "short_name": "Ind", "color": "#6366f1"},
    {"symbol": "XLP", "name": "Consumer Staples", "short_name": "Staples", "color": "#06b6d4"},
    {"symbol": "XLY", "name": "Consumer Discretionary", "short_name": "Disc", "color": "#ec4899"},
    {"symbol": "XLU", "name": "Utilities", "short_name": "Util", "color": "#22c55e"},
    {"symbol": "XLB", "name": "Materials", "short_name": "Mat", "color": "#f97316"},
    {"symbol": "XLRE", "name": "Real Estate", "short_name": "RE", "color": "#14b8a6"},
    {"symbol": "XLC", "name": "Communication Services", "short_name": "Comm", "color": "#a855f7"},
]

SECTOR_SYMBOLS: List[str] = [s["symbol"] for s in SECTOR_ETFS]
ALL_SYMBOLS: List[str] = [BENCHMARK_SYMBOL] + SECTOR_SYMBOLS
SECTOR_META_MAP: Dict[str, Dict[str, str]] = {s["symbol"]: s for s in SECTOR_ETFS}
