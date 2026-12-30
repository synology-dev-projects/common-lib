"""Sector Rotation RRG, cumulative performance, and momentum pipeline."""

from common_lib.sector_rotation.constants import (
    BENCHMARK_SYMBOL,
    SECTOR_ETFS,
    SECTOR_SYMBOLS,
    ALL_SYMBOLS,
    SECTOR_META_MAP,
)
from common_lib.sector_rotation.calculator import (
    classify_quadrant,
    compute_sector_rrg_and_momentum,
    compute_cumulative_performance,
)
from common_lib.sector_rotation.runner import run_sector_rotation_sync

__all__ = [
    "BENCHMARK_SYMBOL",
    "SECTOR_ETFS",
    "SECTOR_SYMBOLS",
    "ALL_SYMBOLS",
    "SECTOR_META_MAP",
    "classify_quadrant",
    "compute_sector_rrg_and_momentum",
    "compute_cumulative_performance",
    "run_sector_rotation_sync",
]
