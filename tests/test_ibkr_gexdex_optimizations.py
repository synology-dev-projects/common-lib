from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from common_lib.extractors.ibkr_gexdex import (
    clear_conid_cache,
    fetch_gex_dex_payload,
    seed_conid_cache,
)
from common_lib.utility.request_telemetry import RequestTelemetry, TelemetryStore


@pytest.fixture(autouse=True)
def reset_conid_cache():
    clear_conid_cache()
    yield
    clear_conid_cache()


def _make_mock_ib(strikes, exp_str, spot_mode="live", opt_mode="all_ready"):
    ib = MagicMock()
    ib.errorEvent = MagicMock()
    ib.sleep.side_effect = lambda secs: None

    def qualify_side_effect(*contracts):
        for idx, c in enumerate(contracts, start=1):
            # Simulate strike 999.0 as non-existent (conId=0)
            if float(getattr(c, "strike", 0.0)) == 999.0:
                c.conId = 0
            else:
                c.conId = 1000 + idx
        return list(contracts)

    ib.qualifyContracts.side_effect = qualify_side_effect
    ib.reqSecDefOptParams.return_value = [
        SimpleNamespace(
            exchange="SMART",
            tradingClass="SPY",
            multiplier="100",
            expirations=[exp_str],
            strikes=strikes,
        )
    ]

    if spot_mode == "live":
        spot_ticker = SimpleNamespace(
            marketPrice=lambda: 500.0,
            last=500.0,
            bid=499.9,
            ask=500.1,
            close=499.5,
        )
    else:
        spot_ticker = SimpleNamespace(
            marketPrice=lambda: float("nan"),
            last=float("nan"),
            bid=float("nan"),
            ask=float("nan"),
            close=499.5,
        )

    def req_mkt_data_side_effect(contract, genericTickList="", snapshot=False, *args, **kwargs):
        if genericTickList == "":
            return spot_ticker
        if opt_mode == "empty":
            return SimpleNamespace(modelGreeks=None, callOpenInterest=None, putOpenInterest=None, close=None)
        if opt_mode == "partial_stall":
            # Make strike 505.0 never populate while all others are ready
            if float(getattr(contract, "strike", 0.0)) == 505.0:
                return SimpleNamespace(modelGreeks=None, callOpenInterest=None, putOpenInterest=None, close=None)
        return SimpleNamespace(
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

    ib.reqMktData.side_effect = req_mkt_data_side_effect
    return ib


def test_conid_cache_hits_on_repeat_and_skips_nonexistent():
    exp_str = (date.today() + timedelta(days=7)).strftime("%Y%m%d")
    ib = _make_mock_ib([500.0, 999.0], exp_str)
    store = TelemetryStore(maxlen=10)

    t1 = RequestTelemetry(operation="ibkr_gexdex", subject="SPY", store=store)
    p1 = fetch_gex_dex_payload(
        ib=ib, symbol="SPY", max_expirations=1, max_dte=30,
        use_cboe=False, batch_timeout=1.0, telemetry=t1,
    )
    e1 = t1.finish(status="ok", source="ibkr_gateway", emit_log=False)

    assert p1["ticker"] == "SPY"
    assert e1["metadata"]["conid_cache_hits"] == 0
    assert e1["metadata"]["conid_cache_misses"] == 4
    assert e1["metadata"]["contracts_qualified"] == 2
    assert ib.qualifyContracts.call_count == 2  # 1 underlying + 1 options chunk

    # Second call should use cached conIds (and skip 999.0) with 0 option qualifyContracts calls
    t2 = RequestTelemetry(operation="ibkr_gexdex", subject="SPY", store=store)
    p2 = fetch_gex_dex_payload(
        ib=ib, symbol="SPY", max_expirations=1, max_dte=30,
        use_cboe=False, batch_timeout=1.0, telemetry=t2,
    )
    e2 = t2.finish(status="ok", source="ibkr_gateway", emit_log=False)

    assert p2["ticker"] == "SPY"
    assert e2["metadata"]["conid_cache_hits"] == 4
    assert e2["metadata"]["conid_cache_misses"] == 0
    assert e2["metadata"]["contracts_qualified"] == 2
    # Only +1 for underlying qualification, 0 for options
    assert ib.qualifyContracts.call_count == 3


def test_quorum_early_exit_with_one_dead_strike():
    exp_str = (date.today() + timedelta(days=7)).strftime("%Y%m%d")
    # 10 strikes * 2 = 20 contracts; 2 contracts at 505.0 are dead -> 18/20 = 90% ready -> quorum exit
    strikes = [495.0 + i for i in range(10)]
    strikes.append(505.0)
    strikes = sorted(set(strikes))
    ib = _make_mock_ib(strikes, exp_str, opt_mode="partial_stall")
    store = TelemetryStore(maxlen=10)
    t = RequestTelemetry(operation="ibkr_gexdex", subject="SPY", store=store)

    fetch_gex_dex_payload(
        ib=ib, symbol="SPY", max_expirations=1, max_dte=30,
        use_cboe=False, batch_size=80, batch_timeout=5.0,
        allow_partial_greeks=True, early_exit_quorum=0.90, stall_timeout=0.8, telemetry=t,
    )
    entry = t.finish(status="ok", source="ibkr_gateway", emit_log=False)

    assert entry["metadata"]["chunks_early_exit"] == 1
    assert entry["metadata"]["chunks_timed_out"] == 0


def test_chunk1_fail_fast_aborts_remaining_chunks():
    exp_str = (date.today() + timedelta(days=7)).strftime("%Y%m%d")
    strikes = [490.0 + i for i in range(25)]  # 50 contracts -> 2 chunks at batch_size=25
    ib = _make_mock_ib(strikes, exp_str, opt_mode="empty")
    store = TelemetryStore(maxlen=10)
    t = RequestTelemetry(operation="ibkr_gexdex", subject="SPY", store=store)

    with pytest.raises(RuntimeError, match="0 contracts"):
        fetch_gex_dex_payload(
            ib=ib, symbol="SPY", max_expirations=1, max_dte=30,
            use_cboe=False, batch_size=25, batch_timeout=0.05,
            allow_partial_greeks=True, fail_fast_empty_chunk=True, telemetry=t,
        )
    entry = t.finish(status="error", source="unavailable", emit_log=False)
    assert entry["metadata"]["aborted_empty_feed"] is True
    # Should only have subscribed chunk 1 (25 contracts) + 1 underlying spot call = 26, not 51
    assert ib.reqMktData.call_count == 26


def test_fast_spot_exit_with_override():
    exp_str = (date.today() + timedelta(days=7)).strftime("%Y%m%d")
    ib = _make_mock_ib([500.0], exp_str, spot_mode="close_only")
    store = TelemetryStore(maxlen=10)
    t = RequestTelemetry(operation="ibkr_gexdex", subject="SPY", store=store)

    fetch_gex_dex_payload(
        ib=ib, symbol="SPY", max_expirations=1, max_dte=30,
        use_cboe=False, batch_timeout=1.0, spot_override=501.25, telemetry=t,
    )
    entry = t.finish(status="ok", source="ibkr_gateway", emit_log=False)
    assert entry["metadata"]["spot_source"] == "override"
    assert entry["stages"]["ibkr_spot"] < 1000.0


def test_seed_conid_cache_avoids_option_qualification_on_cold_start():
    exp_str = (date.today() + timedelta(days=7)).strftime("%Y%m%d")
    ib = _make_mock_ib([500.0], exp_str)
    seeded = seed_conid_cache("SPY", {(exp_str, 500.0, "C"): 7001, (exp_str, 500.0, "P"): 7002})
    assert seeded == 2

    store = TelemetryStore(maxlen=10)
    t = RequestTelemetry(operation="ibkr_gexdex", subject="SPY", store=store)
    payload, contracts = fetch_gex_dex_payload(
        ib=ib, symbol="SPY", max_expirations=1, max_dte=30,
        use_cboe=False, batch_timeout=1.0, return_contracts=True, telemetry=t,
    )
    entry = t.finish(status="ok", source="ibkr_gateway", emit_log=False)
    assert payload["ticker"] == "SPY"
    assert entry["metadata"]["conid_cache_hits"] == 2
    assert entry["metadata"]["conid_cache_misses"] == 0
    assert ib.qualifyContracts.call_count == 1  # underlying only, 0 option qualification RPCs
    assert all(c.con_id in (7001, 7002) for c in contracts)
