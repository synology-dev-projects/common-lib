"""
common_lib/utility/request_telemetry.py

Reusable, thread-safe request-latency telemetry module backed by an in-memory
moving window (default: 20 requests). Records per-stage timings and metadata
without database persistence, emits a single structured log line per request,
and provides moving-window aggregate bottleneck summaries.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
import logging
import math
import secrets
import threading
import time
from typing import Any, Deque, Dict, Iterator, List, Optional

logger = logging.getLogger("quant.telemetry")

DEFAULT_WINDOW_SIZE = 20


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return sorted_vals[lo]
    weight = rank - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * weight


class TelemetryStore:
    """Thread-safe in-memory ring buffer storing the most recent N request traces."""

    def __init__(self, maxlen: int = DEFAULT_WINDOW_SIZE) -> None:
        self._maxlen = max(1, int(maxlen))
        self._entries: Deque[Dict[str, Any]] = deque(maxlen=self._maxlen)
        self._lock = threading.Lock()

    @property
    def window_size(self) -> int:
        return self._maxlen

    def record(self, entry: Dict[str, Any]) -> None:
        with self._lock:
            self._entries.append(dict(entry))

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def list_recent(
        self,
        operation: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._entries)
        if operation:
            items = [e for e in items if e.get("operation") == operation]
        items.reverse()
        if limit is not None:
            items = items[: max(0, int(limit))]
        return items

    def summary(self, operation: Optional[str] = None) -> Dict[str, Any]:
        entries = self.list_recent(operation=operation)
        count = len(entries)
        if count == 0:
            return {
                "count": 0,
                "avg_total_ms": 0.0,
                "p50_total_ms": 0.0,
                "p95_total_ms": 0.0,
                "max_total_ms": 0.0,
                "sources": {},
                "stages": {},
            }

        totals = sorted(float(e.get("total_ms", 0.0)) for e in entries)
        total_sum = sum(totals)
        sources: Dict[str, int] = {}
        stage_buckets: Dict[str, List[float]] = {}

        for entry in entries:
            src = str(entry.get("source", "unknown"))
            sources[src] = sources.get(src, 0) + 1
            for stage_name, stage_ms in (entry.get("stages") or {}).items():
                stage_buckets.setdefault(stage_name, []).append(float(stage_ms))

        stage_stats: Dict[str, Dict[str, Any]] = {}
        for stage_name, vals in stage_buckets.items():
            s_sum = sum(vals)
            stage_stats[stage_name] = {
                "count": len(vals),
                "avg_ms": round(s_sum / len(vals), 2),
                "max_ms": round(max(vals), 2),
                "pct_of_total": round((s_sum / total_sum) * 100.0, 1) if total_sum > 0 else 0.0,
            }

        ordered_stages = dict(
            sorted(stage_stats.items(), key=lambda kv: kv[1]["avg_ms"], reverse=True)
        )

        return {
            "count": count,
            "avg_total_ms": round(total_sum / count, 2),
            "p50_total_ms": round(_percentile(totals, 50.0), 2),
            "p95_total_ms": round(_percentile(totals, 95.0), 2),
            "max_total_ms": round(totals[-1], 2),
            "sources": sources,
            "stages": ordered_stages,
        }


_DEFAULT_STORE = TelemetryStore(maxlen=DEFAULT_WINDOW_SIZE)


def get_telemetry_store() -> TelemetryStore:
    """Returns the process-wide moving-window telemetry store."""
    return _DEFAULT_STORE


class RequestTelemetry:
    """Tracks per-stage execution durations and metadata for a single request."""

    def __init__(
        self,
        operation: str,
        subject: str = "",
        request_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        store: Optional[TelemetryStore] = None,
    ) -> None:
        self.request_id = request_id or f"tr-{secrets.token_hex(3)}"
        self.operation = operation
        self.subject = subject
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.stages: Dict[str, float] = {}
        self.metadata: Dict[str, Any] = dict(metadata) if metadata else {}
        self._store = store if store is not None else get_telemetry_store()
        self._start_perf = time.perf_counter()
        self._finished = False
        self._entry: Optional[Dict[str, Any]] = None

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.stages[name] = self.stages.get(name, 0.0) + elapsed_ms

    def record_stage(self, name: str, duration_ms: float) -> None:
        self.stages[name] = self.stages.get(name, 0.0) + float(duration_ms)

    def set_meta(self, key: str, value: Any) -> None:
        self.metadata[key] = value

    def inc_meta(self, key: str, delta: int = 1) -> None:
        self.metadata[key] = int(self.metadata.get(key, 0)) + delta

    def finish(
        self,
        status: str = "ok",
        source: str = "unknown",
        error: Optional[str] = None,
        emit_log: bool = True,
    ) -> Dict[str, Any]:
        if self._finished and self._entry is not None:
            return self._entry

        total_ms = round((time.perf_counter() - self._start_perf) * 1000.0, 2)
        rounded_stages = {k: round(v, 2) for k, v in self.stages.items()}
        entry: Dict[str, Any] = {
            "request_id": self.request_id,
            "operation": self.operation,
            "subject": self.subject,
            "started_at": self.started_at,
            "status": status,
            "source": source,
            "total_ms": total_ms,
            "stages": rounded_stages,
            "metadata": dict(self.metadata),
        }
        if error:
            entry["error"] = str(error)

        self._finished = True
        self._entry = entry
        self._store.record(entry)

        if emit_log:
            stages_str = ", ".join(f"{k}={v:.1f}ms" for k, v in rounded_stages.items())
            meta_str = ", ".join(f"{k}={v}" for k, v in self.metadata.items())
            err_part = f" error={error}" if error else ""
            logger.info(
                f"[{self.request_id}] [TELEMETRY] op={self.operation} subject={self.subject} "
                f"status={status} source={source} total_ms={total_ms:.1f} "
                f"stages={{{stages_str}}} meta={{{meta_str}}}{err_part}"
            )

        return entry
