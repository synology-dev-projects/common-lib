import threading
import time
from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

from common_lib.extractors.ibkr_gexdex import fetch_gex_dex_payload
from common_lib.utility.request_telemetry import (
    DEFAULT_WINDOW_SIZE,
    RequestTelemetry,
    TelemetryStore,
)


def test_telemetry_store_moving_window_eviction():
    store = TelemetryStore(maxlen=20)
    assert store.window_size == DEFAULT_WINDOW_SIZE

    for idx in range(25):
        t = RequestTelemetry(operation="ibkr_gexdex", subject=f"T{idx}", store=store)
        t.record_stage("ibkr_spot", float(idx))
        t.finish(status="ok", source="ibkr_gateway", emit_log=False)

    recent = store.list_recent()
    assert len(recent) == 20
    # Newest first: T24 down to T5
    assert recent[0]["subject"] == "T24"
    assert recent[-1]["subject"] == "T5"


def test_telemetry_stage_accumulation_and_exception_safety():
    store = TelemetryStore(maxlen=5)
    t = RequestTelemetry(operation="ibkr_gexdex", subject="SPY", store=store)

    for _ in range(3):
        with t.stage("ibkr_stream_poll"):
            time.sleep(0.005)

    try:
        with t.stage("failing_stage"):
            time.sleep(0.005)
            raise ValueError("boom")
    except ValueError:
        pass

    entry = t.finish(status="error", source="error", error="boom", emit_log=False)
    assert entry["stages"]["ibkr_stream_poll"] >= 10.0
    assert entry["stages"]["failing_stage"] >= 3.0
    assert entry["status"] == "error"
    assert entry["error"] == "boom"

    # Idempotent finish does not duplicate records
    t.finish(status="ok", source="memory_cache", emit_log=False)
    assert len(store.list_recent()) == 1


def test_telemetry_summary_and_operation_filter():
    store = TelemetryStore(maxlen=20)

    t1 = RequestTelemetry(operation="ibkr_gexdex", subject="SPY", store=store)
    t1.record_stage("ibkr_stream_poll", 100.0)
    t1.record_stage("ibkr_spot", 20.0)
    e1 = t1.finish(status="ok", source="ibkr_gateway", emit_log=False)
    e1["total_ms"] = 120.0

    t2 = RequestTelemetry(operation="ibkr_gexdex", subject="QQQ", store=store)
    t2.record_stage("ibkr_stream_poll", 300.0)
    t2.record_stage("ibkr_spot", 40.0)
    e2 = t2.finish(status="ok", source="ibkr_gateway", emit_log=False)
    e2["total_ms"] = 340.0

    t3 = RequestTelemetry(operation="other_op", subject="AAPL", store=store)
    t3.record_stage("other_stage", 50.0)
    t3.finish(status="ok", source="memory_cache", emit_log=False)

    # Re-record controlled total_ms values in a fresh store to verify exact stats
    exact_store = TelemetryStore(maxlen=20)
    exact_store.record(e1)
    exact_store.record(e2)

    summary = exact_store.summary(operation="ibkr_gexdex")
    assert summary["count"] == 2
    assert summary["avg_total_ms"] == 230.0
    assert summary["max_total_ms"] == 340.0
    assert summary["sources"] == {"ibkr_gateway": 2}
    # Highest average stage first
    stage_names = list(summary["stages"].keys())
    assert stage_names == ["ibkr_stream_poll", "ibkr_spot"]
    assert summary["stages"]["ibkr_stream_poll"]["avg_ms"] == 200.0
    assert summary["stages"]["ibkr_stream_poll"]["max_ms"] == 300.0


def test_telemetry_store_thread_safety():
    store = TelemetryStore(maxlen=20)
    errors = []

    def worker(worker_id: int):
        try:
            for i in range(10):
                t = RequestTelemetry(operation="ibkr_gexdex", subject=f"W{worker_id}_{i}", store=store)
                t.record_stage("s", 1.0)
                t.finish(status="ok", source="memory_cache", emit_log=False)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert not errors
    assert len(store.list_recent()) == 20


def test_fetch_gex_dex_payload_populates_telemetry_stages():
    store = TelemetryStore(maxlen=20)
    telemetry = RequestTelemetry(operation="ibkr_gexdex", subject="SPY", store=store)

    exp_str = (date.today() + timedelta(days=7)).strftime("%Y%m%d")

    ib = MagicMock()
    ib.errorEvent = MagicMock()
    ib.sleep.side_effect = lambda secs: None

    def qualify_side_effect(*contracts):
        for idx, c in enumerate(contracts, start=1):
            c.conId = 1000 + idx
        return list(contracts)

    ib.qualifyContracts.side_effect = qualify_side_effect
    ib.reqSecDefOptParams.return_value = [
        SimpleNamespace(
            exchange="SMART",
            tradingClass="SPY",
            multiplier="100",
            expirations=[exp_str],
            strikes=[500.0],
        )
    ]

    spot_ticker = SimpleNamespace(
        marketPrice=lambda: 500.0,
        last=500.0,
        bid=499.9,
        ask=500.1,
        close=499.5,
    )
    opt_ticker = SimpleNamespace(
        modelGreeks=SimpleNamespace(
            gamma=0.05,
            delta=0.5,
            impliedVol=0.20,
            vega=0.1,
            theta=-0.05,
            undPrice=500.0,
        ),
        callOpenInterest=1000,
        putOpenInterest=800,
        close=5.0,
    )

    def req_mkt_data_side_effect(contract, genericTickList="", snapshot=False, *args, **kwargs):
        if genericTickList == "":
            return spot_ticker
        return opt_ticker

    ib.reqMktData.side_effect = req_mkt_data_side_effect

    payload = fetch_gex_dex_payload(
        ib=ib,
        symbol="SPY",
        max_expirations=2,
        max_dte=30,
        use_cboe=False,
        batch_timeout=1.0,
        telemetry=telemetry,
    )
    entry = telemetry.finish(status="ok", source="ibkr_gateway", emit_log=False)

    assert payload["ticker"] == "SPY"
    for stage_name in (
        "ibkr_spot",
        "ibkr_chain_params",
        "ibkr_qualify",
        "ibkr_stream_subscribe",
        "ibkr_stream_poll",
        "ibkr_stream_cancel",
        "ibkr_gex_calc",
    ):
        assert stage_name in entry["stages"]
    assert entry["metadata"]["spot_source"] == "live"
    assert entry["metadata"]["expirations_count"] == 1
    assert entry["metadata"]["strikes_count"] == 1
    assert entry["metadata"]["contracts_built"] == 2
    assert entry["metadata"]["contracts_qualified"] == 2
    assert entry["metadata"]["chunks_total"] == 1
    assert entry["metadata"]["chunks_early_exit"] == 1
    assert entry["metadata"]["chunks_timed_out"] == 0
