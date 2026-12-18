import logging
import math
import threading
import time as time_mod
from contextlib import nullcontext
from datetime import date, datetime, time, timezone
from zoneinfo import ZoneInfo
from typing import List, Dict, Any, Optional, Set, Sequence, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from common_lib.utility.request_telemetry import RequestTelemetry

try:
    from ib_async import IB, Stock, Index, Option, Contract, Ticker
except ImportError:
    IB = None
    Stock = None
    Index = None
    Option = None
    Contract = None
    Ticker = None

from common_lib.extractors.ibkr_options import OptionContractRecord
from common_lib.connectors.cboe_oi import fetch_cboe_open_interest, fetch_cboe_delayed_data

logger = logging.getLogger("quant.extractors.ibkr_gexdex")

INDEX_SYMBOLS: Set[str] = {"SPX", "NDX", "RUT", "VIX", "DJX"}

# Daily thread-safe contract conId cache: (date_iso, symbol, exp, strike, right) -> Optional[int]
_CONID_CACHE_LOCK = threading.Lock()
_CONID_CACHE_DATE: str = ""
_CONID_CACHE: Dict[Tuple[str, str, str, float, str], Optional[int]] = {}


def clear_conid_cache() -> None:
    """Clears the in-memory daily option conId cache."""
    global _CONID_CACHE_DATE
    with _CONID_CACHE_LOCK:
        _CONID_CACHE.clear()
        _CONID_CACHE_DATE = ""


def seed_conid_cache(
    symbol: str,
    entries: Dict[Tuple[str, float, str], Optional[int]],
    date_iso: Optional[str] = None,
) -> int:
    """Pre-populates the daily conId cache from persisted DB rows."""
    global _CONID_CACHE_DATE
    if not entries:
        return 0
    sym = symbol.upper().strip()
    today_iso = date_iso or date.today().isoformat()
    seeded = 0
    with _CONID_CACHE_LOCK:
        if _CONID_CACHE_DATE != today_iso:
            _CONID_CACHE.clear()
            _CONID_CACHE_DATE = today_iso
        for (exp, strike, right), cid in entries.items():
            ckey = (today_iso, sym, str(exp), float(strike), str(right).upper()[:1])
            if ckey not in _CONID_CACHE and cid and int(cid) > 0:
                _CONID_CACHE[ckey] = int(cid)
                seeded += 1
    return seeded


class TokenBucketPacer:
    """
    Token bucket rate limiter enforcing IBKR's 50 msgs/sec limit with burst capacity (Gritli pattern).
    """
    def __init__(self, rate: float = 45.0, capacity: float = 10.0):
        self.rate = rate
        self.capacity = capacity
        self.tokens = capacity
        self.last_refill = time_mod.monotonic()

    def wait(self, ib: IB):
        now = time_mod.monotonic()
        elapsed = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
        self.last_refill = now
        if self.tokens < 1.0:
            sleep_needed = (1.0 - self.tokens) / self.rate
            ib.sleep(sleep_needed)
            self.tokens = 0.0
            self.last_refill = time_mod.monotonic()
        else:
            self.tokens -= 1.0


def _is_valid_float(val: Any) -> bool:
    """Helper to check if a value is a non-null, non-NaN float."""
    if val is None:
        return False
    try:
        f = float(val)
        return not (math.isnan(f) or math.isinf(f))
    except (TypeError, ValueError):
        return False


def _get_open_interest(ticker_obj: Ticker, right: str) -> Optional[float]:
    """Extracts open interest from ticker object for Call or Put if populated."""
    if not ticker_obj:
        return None
    oi = None
    if right == "C":
        oi = getattr(ticker_obj, "callOpenInterest", None)
    elif right == "P":
        oi = getattr(ticker_obj, "putOpenInterest", None)

    if oi is None or (isinstance(oi, float) and math.isnan(oi)):
        oi = getattr(ticker_obj, "openInterest", None)

    if _is_valid_float(oi):
        return max(0.0, float(oi))
    return None


def _extract_ibkr_greeks(ticker_obj: Any) -> Optional[Any]:
    """Returns the first IBKR tick Greek container with valid gamma and delta."""
    if not ticker_obj:
        return None
    for attr in ("modelGreeks", "lastGreeks", "bidGreeks", "askGreeks"):
        g = getattr(ticker_obj, attr, None)
        if g is not None and _is_valid_float(getattr(g, "gamma", None)) and _is_valid_float(getattr(g, "delta", None)):
            return g
    return getattr(ticker_obj, "modelGreeks", None)


def _bsm_option_price(spot: float, strike: float, tau: float, vol: float, right: str, r: float = 0.045, q: float = 0.013) -> float:
    """Analytical Black-Scholes-Merton option price (pure Python, zero scipy)."""
    if tau <= 1e-5 or vol <= 1e-4 or spot <= 1e-4 or strike <= 1e-4:
        return max(0.0, spot - strike) if right == "C" else max(0.0, strike - spot)
    sqrt_tau = math.sqrt(tau)
    d1 = (math.log(spot / strike) + (r - q + 0.5 * vol * vol) * tau) / (vol * sqrt_tau)
    d2 = d1 - vol * sqrt_tau
    nd1 = 0.5 * (1.0 + math.erf(d1 / math.sqrt(2.0)))
    nd2 = 0.5 * (1.0 + math.erf(d2 / math.sqrt(2.0)))
    df_q = math.exp(-q * tau)
    df_r = math.exp(-r * tau)
    if right == "C":
        return max(0.0, spot * df_q * nd1 - strike * df_r * nd2)
    return max(0.0, strike * df_r * (1.0 - nd2) - spot * df_q * (1.0 - nd1))


def _solve_implied_vol(market_price: float, spot: float, strike: float, tau: float, right: str) -> Optional[float]:
    """Fast 20-iteration bisection BSM implied volatility solver (pure Python)."""
    if market_price <= 0.01 or spot <= 0.0 or strike <= 0.0 or tau <= 1e-5:
        return None
    intrinsic = max(0.0, spot - strike) if right == "C" else max(0.0, strike - spot)
    if market_price <= intrinsic + 1e-4:
        return None
    lo, hi = 0.05, 3.0
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        px = _bsm_option_price(spot, strike, tau, mid, right)
        if px < market_price:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fetch_gex_dex_payload(
    ib: IB,
    symbol: str,
    min_strike: int = 0,
    max_strike: int = 0,
    max_expirations: int = 2,
    batch_size: int = 80,
    batch_timeout: float = 8.0,
    min_dte: int = 0,
    max_dte: int = 30,
    use_cboe: bool = True,
    allow_partial_greeks: bool = False,
    prefer_standard_fridays: bool = False,
    return_contracts: bool = False,
    spot_override: Optional[float] = None,
    telemetry: Optional["RequestTelemetry"] = None,
    early_exit_quorum: float = 0.90,
    stall_timeout: float = 0.8,
    fail_fast_empty_chunk: bool = True,
    num_strikes: int = 31,
) -> Any:
    """
    Fetches an options chain snapshot from Interactive Brokers for a single underlying ticker
    using ib_async with strict pacing (<50 msgs/sec), smart early-exit polling, and error 1100/1102
    disconnect resilience. Returns a TradingEdge-compatible GEX/DEX dictionary payload.

    :param ib: Existing connected IB client instance.
    :param symbol: Underlying stock or index ticker symbol (e.g. 'AMKR', 'SPY', 'SPX').
    :param min_strike: Minimum strike filter (inclusive). If min_strike and max_strike are > 0,
                       retrieves strikes in [min_strike, max_strike]. Otherwise defaults to 25 strikes near spot.
    :param max_strike: Maximum strike filter (inclusive).
    :param max_expirations: Number of nearest active expirations to evaluate (default: 2).
    :param batch_size: Maximum contracts to stream concurrently (max 40 per IBKR 100-line limit).
    :param batch_timeout: Maximum polling seconds per market data batch (default: 4.0).
    :return: 1:1 TradingEdge-compatible GEX/DEX dictionary payload.
    """
    sym = symbol.upper().strip()
    is_index = sym in INDEX_SYMBOLS
    today = date.today()

    def _stage(name: str):
        return telemetry.stage(name) if telemetry is not None else nullcontext()

    pacer = TokenBucketPacer(rate=45.0, capacity=40.0)

    # Pre-fetch official OCC open interest and delayed settlement Greeks from CBOE (Gritli pattern)
    cboe_delayed_data: Dict[Tuple[str, float, str], Dict[str, Any]] = {}
    cboe_oi: Dict[Tuple[str, float, str], float] = {}
    if use_cboe:
        with _stage("ibkr_cboe_prefetch"):
            try:
                cboe_delayed_data = fetch_cboe_delayed_data(sym)
            except Exception as e:
                logger.warning(f"Could not load CBOE delayed market data for {sym}: {e}")
                cboe_delayed_data = {}

        if cboe_delayed_data:
            cboe_oi = {
                k: v["open_interest"]
                for k, v in cboe_delayed_data.items()
                if v.get("open_interest") is not None
            }

    from common_lib.calculators.gexdex import GexDexCalculator

    # --------------------------------------------------------------------------
    # 1. Attach Error 1100/1101/1102 Disconnect Resilience Listener
    # --------------------------------------------------------------------------
    is_paused = False

    def on_error(reqId: int, errorCode: int, errorString: str, contract: Any = None):
        nonlocal is_paused
        if errorCode == 1100:
            logger.warning(f"IBKR Error 1100: Connectivity lost between TWS and IB servers. Pausing batch execution.")
            is_paused = True
        elif errorCode in (1101, 1102):
            logger.info(f"IBKR Error {errorCode}: Connectivity restored ({errorString}). Resuming batch execution.")
            is_paused = False

    ib.errorEvent += on_error

    def wait_if_paused():
        while is_paused:
            logger.warning("IBKR connection paused (Error 1100). Sleeping 0.5s...")
            ib.sleep(0.5)

    try:
        # Enable delayed-frozen market data (type 4) for after-hours Greek extraction
        try:
            ib.reqMarketDataType(4)
        except Exception as e:
            logger.debug(f"Could not set reqMarketDataType(4): {e}")

        # ----------------------------------------------------------------------
        # 2. Qualify Underlying & Resolve Spot Price
        # ----------------------------------------------------------------------
        with _stage("ibkr_spot"):
            wait_if_paused()
            if is_index:
                underlying = Index(sym, "CBOE", "USD")
            else:
                underlying = Stock(sym, "SMART", "USD")

            qualified_und = ib.qualifyContracts(underlying)
            if qualified_und:
                underlying = qualified_und[0]

            spot_price = 0.0
            has_live_spot = False
            has_override = bool(spot_override and float(spot_override) > 0.0)
            spot_timeout = 0.6 if has_override else 4.0
            mkt_ticker = ib.reqMktData(underlying, "", False, False)
            start_spot = time_mod.monotonic()
            while (time_mod.monotonic() - start_spot) < spot_timeout:
                ib.sleep(0.1)
                mp = getattr(mkt_ticker, "marketPrice", lambda: None)()
                if _is_valid_float(mp) and mp > 0.0:
                    spot_price = float(mp)
                    has_live_spot = True
                    break
                for attr in ("last", "bid", "ask"):
                    val = getattr(mkt_ticker, attr, None)
                    if _is_valid_float(val) and val > 0.0:
                        spot_price = float(val)
                        has_live_spot = True
                        break
                if has_live_spot:
                    break
                close_val = getattr(mkt_ticker, "close", None)
                if _is_valid_float(close_val) and close_val > 0.0:
                    spot_price = float(close_val)
                    if has_override or (time_mod.monotonic() - start_spot) >= 1.5:
                        break

            ib.cancelMktData(underlying)
            ib.sleep(0.025)

            spot_source = "live" if has_live_spot else ("close" if spot_price > 0.0 else "none")
            if not has_live_spot and spot_override and float(spot_override) > 0.0:
                spot_price = float(spot_override)
                spot_source = "override"
            if telemetry is not None:
                telemetry.set_meta("spot_source", spot_source)

        if spot_price <= 0.0:
            logger.warning(f"Unable to resolve spot price for {sym}. Attempting contract selection with fallback.")

        # ----------------------------------------------------------------------
        # 3. Retrieve Option Chains and Filter Expirations & Strikes
        # ----------------------------------------------------------------------
        with _stage("ibkr_chain_params"):
            wait_if_paused()
            chains = ib.reqSecDefOptParams(
                underlying.symbol,
                "",
                underlying.secType,
                underlying.conId
            )

            if not chains:
                logger.error(f"No option chains returned from IBKR for {sym}.")
                return GexDexCalculator().calculate([], spot_price or 1.0, sym, today)

            # Select preferred SMART chain
            preferred_chains = []
            for ch in chains:
                if getattr(ch, "tradingClass", None) and ch.tradingClass != sym and not is_index:
                    continue
                if is_index:
                    if ch.exchange in ("SMART", "CBOE"):
                        preferred_chains.append(ch)
                else:
                    if ch.exchange == "SMART":
                        preferred_chains.append(ch)

            if not preferred_chains:
                preferred_chains = chains

            chain = preferred_chains[0]

            # Filter valid standard expirations chronologically (within [min_dte, max_dte])
            valid_expirations: List[str] = []
            now_et = datetime.now(ZoneInfo("America/New_York"))
            for exp_str in sorted(chain.expirations):
                try:
                    exp_dt = datetime.strptime(exp_str, "%Y%m%d").date()
                    dte = (exp_dt - today).days
                    if dte < min_dte or dte > max_dte:
                        continue
                    # If dte == 0 and market closed (>= 16:00 ET), contract has expired
                    if dte == 0 and now_et.time() >= time(16, 0):
                        continue
                    valid_expirations.append(exp_str)
                except (ValueError, TypeError):
                    continue

            if prefer_standard_fridays and len(valid_expirations) > max_expirations:
                fridays = [
                    exp_s for exp_s in valid_expirations
                    if datetime.strptime(exp_s, "%Y%m%d").date().weekday() == 4
                ]
                pool = fridays if len(fridays) >= max_expirations else valid_expirations
                if len(pool) > max_expirations:
                    step = (len(pool) - 1) / max(1, max_expirations - 1)
                    selected_expirations = [pool[int(round(i * step))] for i in range(max_expirations)]
                else:
                    extras = [e for e in valid_expirations if e not in pool]
                    selected_expirations = sorted(pool + extras[: max_expirations - len(pool)])
            else:
                selected_expirations = valid_expirations[:max_expirations]
            if not selected_expirations:
                logger.error(f"No valid future expirations found for {sym}.")
                empty_payload = GexDexCalculator().calculate([], spot_price or 1.0, sym, today)
                return (empty_payload, []) if return_contracts else empty_payload

            # Filter standard strikes
            standard_strikes = [
                float(s) for s in chain.strikes
                if round(float(s) * 2.0, 4) == int(round(float(s) * 2.0, 4))
            ]
            if not standard_strikes:
                standard_strikes = [float(s) for s in chain.strikes]

            standard_strikes = sorted(set(standard_strikes))

            # Strike selection logic
            if min_strike > 0 and max_strike >= min_strike:
                selected_strikes = [
                    s for s in standard_strikes
                    if float(min_strike) <= s <= float(max_strike)
                ]
                if not selected_strikes and standard_strikes:
                    # If exact strike not in standard list, search closest
                    closest = min(standard_strikes, key=lambda s: abs(s - min_strike))
                    if abs(closest - min_strike) <= 0.5:
                        selected_strikes = [closest]
            else:
                ref_price = spot_price if spot_price > 0.0 else standard_strikes[len(standard_strikes) // 2]
                sorted_by_dist = sorted(standard_strikes, key=lambda s: abs(s - ref_price))
                selected_strikes = sorted(sorted_by_dist[:max(1, int(num_strikes))])

            if telemetry is not None:
                telemetry.set_meta("expirations_count", len(selected_expirations))
                telemetry.set_meta("strikes_count", len(selected_strikes))

        logger.info(
            f"Configured {sym} extraction: {len(selected_expirations)} expirations {selected_expirations}, "
            f"{len(selected_strikes)} strikes (Range: {min(selected_strikes, default=0)} - {max(selected_strikes, default=0)})."
        )

        # ----------------------------------------------------------------------
        # 4. Build Contracts & Qualify in Chunks of <= 40 with 0.05s Pacing
        # ----------------------------------------------------------------------
        all_contracts: List[Tuple[Option, str, str, float, int]] = []
        exchange = "CBOE" if is_index else "SMART"
        multiplier = getattr(chain, "multiplier", "100") or "100"

        for exp in selected_expirations:
            exp_dt = datetime.strptime(exp, "%Y%m%d").date()
            dte = (exp_dt - today).days
            for strike in selected_strikes:
                for right in ("C", "P"):
                    opt = Option(
                        sym,
                        exp,
                        strike,
                        right,
                        exchange,
                        multiplier=multiplier,
                        currency="USD"
                    )
                    all_contracts.append((opt, exp, right, strike, dte))

        # Qualify in chunks of at most 40 contracts, backed by daily conId cache
        if telemetry is not None:
            telemetry.set_meta("contracts_built", len(all_contracts))
        today_iso = today.isoformat()
        with _stage("ibkr_qualify"):
            global _CONID_CACHE_DATE
            with _CONID_CACHE_LOCK:
                if _CONID_CACHE_DATE != today_iso:
                    _CONID_CACHE.clear()
                    _CONID_CACHE_DATE = today_iso

                cached_valid: List[Tuple[Option, str, str, float, int]] = []
                uncached: List[Tuple[Option, str, str, float, int]] = []
                cache_hits = 0
                for item in all_contracts:
                    opt, exp, right, strike, _ = item
                    ckey = (today_iso, sym, exp, float(strike), right)
                    if ckey in _CONID_CACHE:
                        cache_hits += 1
                        cached_cid = _CONID_CACHE[ckey]
                        if cached_cid and cached_cid > 0:
                            opt.conId = cached_cid
                            cached_valid.append(item)
                    else:
                        uncached.append(item)

            qual_chunk_size = 40
            for i in range(0, len(uncached), qual_chunk_size):
                wait_if_paused()
                chunk_opts = [item[0] for item in uncached[i:i + qual_chunk_size]]
                try:
                    ib.qualifyContracts(*chunk_opts)
                except Exception as q_err:
                    logger.debug(f"Contract qualification notice: {q_err}")
                ib.sleep(0.05)

            uncached_qualified = [
                item for item in uncached
                if getattr(item[0], "conId", 0) and item[0].conId > 0
            ]
            if uncached_qualified:
                with _CONID_CACHE_LOCK:
                    for item in uncached:
                        opt, exp, right, strike, _ = item
                        cid = getattr(opt, "conId", 0)
                        ckey = (today_iso, sym, exp, float(strike), right)
                        _CONID_CACHE[ckey] = int(cid) if (cid and cid > 0) else None
                all_contracts = cached_valid + uncached_qualified
            elif cached_valid:
                all_contracts = cached_valid
            elif uncached:
                all_contracts = uncached
        if telemetry is not None:
            telemetry.set_meta("conid_cache_hits", cache_hits)
            telemetry.set_meta("conid_cache_misses", len(uncached))
            telemetry.set_meta("contracts_qualified", len(all_contracts))

        # ----------------------------------------------------------------------
        # 5. Stream Market Data in Batches of batch_size with Early-Exit & Pacing
        # ----------------------------------------------------------------------
        extracted_records: List[OptionContractRecord] = []
        chunks = [
            all_contracts[i:i + batch_size]
            for i in range(0, len(all_contracts), batch_size)
        ]
        if telemetry is not None:
            telemetry.set_meta("chunks_total", len(chunks))
            telemetry.set_meta("chunks_early_exit", 0)
            telemetry.set_meta("chunks_stall_exit", 0)
            telemetry.set_meta("chunks_timed_out", 0)
            telemetry.set_meta("aborted_empty_feed", False)

        for chunk_idx, chunk in enumerate(chunks, start=1):
            wait_if_paused()
            active_subscriptions = []
            ticker_map: Dict[int, Any] = {}
            chunk_exit_reason = "timeout"

            try:
                # Subscribe with genericTickList="100,101,106" and snapshot=False, token bucket pacing
                with _stage("ibkr_stream_subscribe"):
                    for item in chunk:
                        contract = item[0]
                        pacer.wait(ib)
                        t = ib.reqMktData(contract, genericTickList="100,101,106", snapshot=False)
                        active_subscriptions.append((contract, item))
                        ticker_map[id(contract)] = t

                # Smart Early-Exit Polling loop (quorum + stall detection up to batch_timeout)
                with _stage("ibkr_stream_poll"):
                    start_poll = time_mod.monotonic()
                    threshold_needed = max(1, math.ceil(len(chunk) * max(0.1, min(1.0, early_exit_quorum))))
                    best_ready = 0
                    last_progress_ts = start_poll
                    last_ready_count = 0

                    while (time_mod.monotonic() - start_poll) < batch_timeout:
                        wait_if_paused()
                        ib.sleep(0.2)

                        ready_count = 0
                        for contract, item in active_subscriptions:
                            _, exp, right, strike, _ = item
                            t = ticker_map.get(id(contract))
                            if not t:
                                continue

                            # Check Greeks and Open Interest
                            mg = _extract_ibkr_greeks(t)
                            key = (exp, float(strike), right)
                            cboe_entry = cboe_delayed_data.get(key)
                            has_greeks = (
                                (mg is not None and
                                 _is_valid_float(getattr(mg, "gamma", None)) and
                                 _is_valid_float(getattr(mg, "delta", None))) or
                                (cboe_entry is not None and
                                 cboe_entry.get("gamma") is not None and
                                 cboe_entry.get("delta") is not None)
                            )
                            if (cboe_entry and cboe_entry.get("open_interest") is not None) or (key in cboe_oi):
                                has_oi = True
                            else:
                                oi_val = _get_open_interest(t, right)
                                has_oi = oi_val is not None

                            has_px = _is_valid_float(getattr(t, "close", None)) and float(getattr(t, "close", 0.0)) > 0.0
                            if has_oi and (has_greeks or (allow_partial_greeks and has_px)):
                                ready_count += 1

                        last_ready_count = ready_count
                        now_mono = time_mod.monotonic()
                        if ready_count > best_ready:
                            best_ready = ready_count
                            last_progress_ts = now_mono

                        if ready_count >= threshold_needed:
                            chunk_exit_reason = "quorum"
                            logger.debug(
                                f"Early exit (quorum): Chunk {chunk_idx}/{len(chunks)} reached "
                                f"({ready_count}/{len(chunk)}) ready in {now_mono - start_poll:.2f}s."
                            )
                            break

                        if (
                            stall_timeout > 0.0
                            and best_ready > 0
                            and (now_mono - last_progress_ts) >= stall_timeout
                        ):
                            chunk_exit_reason = "stall"
                            logger.debug(
                                f"Early exit (stall): Chunk {chunk_idx}/{len(chunks)} plateaued at "
                                f"{ready_count}/{len(chunk)} for {stall_timeout:.1f}s."
                            )
                            break

                if telemetry is not None:
                    if chunk_exit_reason == "quorum":
                        telemetry.inc_meta("chunks_early_exit", 1)
                    elif chunk_exit_reason == "stall":
                        telemetry.inc_meta("chunks_stall_exit", 1)
                    else:
                        telemetry.inc_meta("chunks_timed_out", 1)


                # Extract records from completed batch
                for contract, item in active_subscriptions:
                    _, exp, right, strike, dte = item
                    t = ticker_map.get(id(contract))
                    key = (exp, float(strike), right)
                    cboe_entry = cboe_delayed_data.get(key)

                    mg = _extract_ibkr_greeks(t) if t else None
                    # Greeks precedence: IBKR real live streaming ticks first, then CBOE official exchange settlement Greeks
                    gamma_val = float(mg.gamma) if (mg and _is_valid_float(mg.gamma)) else (cboe_entry.get("gamma") if cboe_entry else None)
                    delta_val = float(mg.delta) if (mg and _is_valid_float(mg.delta)) else (cboe_entry.get("delta") if cboe_entry else None)
                    iv_val = float(mg.impliedVol) if (mg and _is_valid_float(mg.impliedVol)) else (cboe_entry.get("iv") if cboe_entry else None)
                    vega_val = float(mg.vega) if (mg and _is_valid_float(mg.vega)) else (cboe_entry.get("vega") if cboe_entry else None)
                    theta_val = float(mg.theta) if (mg and _is_valid_float(mg.theta)) else (cboe_entry.get("theta") if cboe_entry else None)
                    und_p = float(mg.undPrice) if (mg and _is_valid_float(mg.undPrice)) else spot_price

                    if iv_val is None and allow_partial_greeks and t is not None and spot_price > 0.0:
                        opt_px = None
                        for px_attr in ("last", "close"):
                            pv = getattr(t, px_attr, None)
                            if _is_valid_float(pv) and float(pv) > 0.01:
                                opt_px = float(pv)
                                break
                        if opt_px is not None:
                            solved_iv = _solve_implied_vol(opt_px, spot_price, float(strike), max(1e-5, float(max(0, dte)) / 365.0), right)
                            if solved_iv is not None:
                                iv_val = solved_iv

                    if spot_price <= 0.0 and und_p > 0.0:
                        spot_price = und_p

                    # Open Interest precedence: CBOE OCC ground-truth first, then IBKR tick fallback
                    if cboe_entry and cboe_entry.get("open_interest") is not None:
                        oi_val = int(cboe_entry["open_interest"])
                    elif key in cboe_oi:
                        oi_val = int(cboe_oi[key])
                    else:
                        raw_oi = _get_open_interest(t, right)
                        oi_val = int(raw_oi) if raw_oi is not None else 0

                    record = OptionContractRecord(
                        ticker=sym,
                        strike=strike,
                        expiration=exp,
                        right=right,
                        dte=dte,
                        open_interest=oi_val,
                        implied_vol=iv_val,
                        delta=delta_val,
                        gamma=gamma_val,
                        vega=vega_val,
                        theta=theta_val,
                        und_price=und_p,
                        con_id=int(getattr(contract, "conId", 0) or 0) or None,
                    )
                    extracted_records.append(record)

            finally:
                # Cancel market data with token bucket pacing
                with _stage("ibkr_stream_cancel"):
                    for contract, _ in active_subscriptions:
                        try:
                            pacer.wait(ib)
                            ib.cancelMktData(contract)
                        except Exception as c_err:
                            logger.debug(f"Cancel market data notice: {c_err}")

            if (
                fail_fast_empty_chunk
                and chunk_idx == 1
                and len(chunks) > 1
                and not any(
                    (rec.open_interest or 0) > 0 or (rec.gamma is not None and rec.delta is not None)
                    for rec in extracted_records
                )
            ):
                logger.warning(
                    f"IBKR chunk 1/1 returned 0 contracts with OI or Greeks for {sym}; "
                    f"aborting remaining {len(chunks) - 1} chunks."
                )
                if telemetry is not None:
                    telemetry.set_meta("aborted_empty_feed", True)
                break

        # ----------------------------------------------------------------------
        # 6. Calculate GEX/DEX Distribution matching TradingEdge Schema
        # ----------------------------------------------------------------------
        with _stage("ibkr_gex_calc"):
            calc_records = extracted_records
            if allow_partial_greeks:
                from common_lib.calculators.gexdex import bsm_delta_gamma
                ref_spot = spot_price if spot_price > 0.0 else 1.0
                repaired_records: List[OptionContractRecord] = []
                for rec in extracted_records:
                    if rec.gamma is not None and not math.isnan(rec.gamma) and rec.delta is not None and not math.isnan(rec.delta):
                        repaired_records.append(rec)
                    elif (rec.open_interest or 0) > 0 and ref_spot > 0.0:
                        tau = max(1e-5, float(max(0, rec.dte)) / 365.0)
                        vol = float(rec.implied_vol) if (rec.implied_vol and rec.implied_vol > 0.01) else 0.20
                        c_d, p_d, g_val = bsm_delta_gamma(ref_spot, float(rec.strike), tau, vol)
                        rec.delta = c_d if rec.right == "C" else p_d
                        rec.gamma = g_val
                        repaired_records.append(rec)
                calc_records = repaired_records
                if not calc_records:
                    raise RuntimeError(f"IBKR returned 0 contracts with valid Greeks or Open Interest for {sym}.")

            calc = GexDexCalculator()
            payload = calc.calculate(
                contracts=calc_records,
                spot_price=spot_price or 1.0,
                ticker=sym,
                target_date=today
            )
        return (payload, calc_records) if return_contracts else payload

    finally:
        # Detach error event handler
        try:
            if hasattr(ib, "errorEvent") and ib.errorEvent is not None:
                ib.errorEvent -= on_error
        except Exception:
            pass
