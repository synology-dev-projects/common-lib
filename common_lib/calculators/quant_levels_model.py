"""
common_lib/calculators/quant_levels_model.py

Pure-Python IV-anchored 4-factor SPX structural levels & same-day close probability engine.
Zero database or scipy dependencies; strictly objective quantitative microstructure output.
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple


TRADING_DAYS_PER_YEAR = 252.0
SESSION_MINUTES = 390.0


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@dataclass(frozen=True)
class ModelParams:
    """Four interpretable, regularized parameters anchored on Black-Scholes N(d2)."""
    vrp_scale: float = 0.88
    gex_regime_beta: float = 0.12
    wall_barrier_weight: float = 0.18
    breadth_drift_beta: float = 0.15
    cluster_width_pts: float = 5.0
    max_levels_per_side: int = 5


@dataclass
class StructuralDriver:
    price: float
    label: str
    weight: float
    kind: str  # "BUY", "SELL", or "PIVOT"


@dataclass
class ProprietaryLevel:
    start_price: float
    end_price: Optional[float]
    type: str  # "BUY", "SELL", or "PIVOT"
    confluence_score: float
    drivers: List[str] = field(default_factory=list)
    prob_close_above: float = 0.5
    prob_close_below: float = 0.5
    raw_iv_prob_above: float = 0.5

    @property
    def midpoint(self) -> float:
        if self.end_price is not None:
            return round((self.start_price + self.end_price) / 2.0, 2)
        return round(self.start_price, 2)

    @property
    def comments(self) -> str:
        return " + ".join(self.drivers)


def raw_iv_prob_close_above(
    spot: float,
    level: float,
    iv_annual: float,
    remaining_minutes: float = SESSION_MINUTES,
) -> float:
    """Risk-neutral lognormal N(d2) probability of SPX closing above `level`."""
    if spot <= 0 or level <= 0:
        return 0.5
    sigma = max(0.05, min(1.50, float(iv_annual)))
    tau = max(1.0, float(remaining_minutes)) / (TRADING_DAYS_PER_YEAR * SESSION_MINUTES)
    vol_t = sigma * math.sqrt(tau)
    if vol_t <= 1e-9:
        return 1.0 if spot > level else (0.5 if spot == level else 0.0)
    d2 = (math.log(spot / level) - 0.5 * (sigma ** 2) * tau) / vol_t
    return max(0.001, min(0.999, norm_cdf(d2)))


def calibrated_prob_close_above(
    spot: float,
    level: float,
    iv_annual: float,
    remaining_minutes: float = SESSION_MINUTES,
    net_gex_z: float = 0.0,
    breadth_tilt: float = 0.0,
    wall_between: bool = False,
    params: ModelParams = ModelParams(),
) -> Tuple[float, float]:
    """
    Returns (calibrated_prob_close_above, raw_iv_prob_close_above).
    Anchored on N(d2) with VRP scaling, GEX regime vol adjustment, wall barrier damping,
    and QQQ/breadth directional drift. Guaranteed monotonic across strikes.
    """
    raw_p = raw_iv_prob_close_above(spot, level, iv_annual, remaining_minutes)
    if spot <= 0 or level <= 0:
        return 0.5, 0.5

    sigma = max(0.05, min(1.50, float(iv_annual)))
    tau = max(1.0, float(remaining_minutes)) / (TRADING_DAYS_PER_YEAR * SESSION_MINUTES)

    clamped_gex = max(-1.5, min(1.5, float(net_gex_z)))
    regime_mult = max(0.70, min(1.35, 1.0 - params.gex_regime_beta * clamped_gex))
    barrier_mult = (1.0 - params.wall_barrier_weight) if wall_between else 1.0
    eff_sigma = max(0.04, min(1.50, sigma * params.vrp_scale * regime_mult * barrier_mult))

    vol_t = eff_sigma * math.sqrt(tau)
    clamped_breadth = max(-1.0, min(1.0, float(breadth_tilt)))
    drift_shift = params.breadth_drift_beta * clamped_breadth

    d2_cal = (math.log(spot / level) - 0.5 * (eff_sigma ** 2) * tau) / vol_t + drift_shift
    cal_p = max(0.001, min(0.999, norm_cdf(d2_cal)))
    return round(cal_p, 4), round(raw_p, 4)


def _extract_option_drivers(
    spot: float,
    strike_rows: Sequence[Dict[str, Any]],
) -> Tuple[List[StructuralDriver], Optional[float], Optional[float], float]:
    """Extract Call/Put Gamma Walls, Zero-GEX pivot, and OI clusters from strike rows."""
    drivers: List[StructuralDriver] = []
    if not strike_rows:
        return drivers, None, None, 0.0

    rows = sorted(
        [r for r in strike_rows if r.get("strike") is not None],
        key=lambda r: float(r["strike"]),
    )
    if not rows:
        return drivers, None, None, 0.0

    above = [r for r in rows if float(r["strike"]) >= spot]
    below = [r for r in rows if float(r["strike"]) <= spot]

    call_wall = None
    if above:
        top_calls = sorted(above, key=lambda r: abs(float(r.get("call_gex") or r.get("net_gex") or 0.0)), reverse=True)[:2]
        for idx, row in enumerate(top_calls):
            k = float(row["strike"])
            if idx == 0:
                call_wall = k
            drivers.append(StructuralDriver(k, "Gamma Call Wall" if idx == 0 else "Secondary Call GEX", 3.0 if idx == 0 else 1.8, "SELL"))

        top_call_oi = max(above, key=lambda r: float(r.get("call_oi") or 0.0))
        if float(top_call_oi.get("call_oi") or 0.0) > 0:
            drivers.append(StructuralDriver(float(top_call_oi["strike"]), "Peak Call OI", 1.6, "SELL"))

    put_wall = None
    if below:
        top_puts = sorted(below, key=lambda r: abs(float(r.get("put_gex") or r.get("net_gex") or 0.0)), reverse=True)[:2]
        for idx, row in enumerate(top_puts):
            k = float(row["strike"])
            if idx == 0:
                put_wall = k
            drivers.append(StructuralDriver(k, "Gamma Put Wall" if idx == 0 else "Secondary Put GEX", 3.0 if idx == 0 else 1.8, "BUY"))

        top_put_oi = max(below, key=lambda r: float(r.get("put_oi") or 0.0))
        if float(top_put_oi.get("put_oi") or 0.0) > 0:
            drivers.append(StructuralDriver(float(top_put_oi["strike"]), "Peak Put OI", 1.6, "BUY"))

    # Zero-GEX pivot via sign flip interpolation
    zero_gex = _find_zero_gex(rows)
    if zero_gex is not None:
        drivers.append(StructuralDriver(zero_gex, "Zero-GEX Flip", 2.8, "PIVOT"))

    total_net_gex = sum(float(r.get("net_gex") or 0.0) for r in rows)
    total_abs_gex = sum(abs(float(r.get("net_gex") or 0.0)) for r in rows)
    net_gex_z = (total_net_gex / total_abs_gex) * 1.5 if total_abs_gex > 0 else 0.0
    return drivers, call_wall, put_wall, net_gex_z


def _find_zero_gex(sorted_rows: Sequence[Dict[str, Any]]) -> Optional[float]:
    for i in range(len(sorted_rows) - 1):
        g1 = float(sorted_rows[i].get("net_gex") or 0.0)
        g2 = float(sorted_rows[i + 1].get("net_gex") or 0.0)
        if g1 == 0.0:
            return round(float(sorted_rows[i]["strike"]), 2)
        if (g1 < 0 < g2) or (g1 > 0 > g2):
            k1 = float(sorted_rows[i]["strike"])
            k2 = float(sorted_rows[i + 1]["strike"])
            frac = abs(g1) / (abs(g1) + abs(g2))
            return round(k1 + frac * (k2 - k1), 2)
    return None


def _extract_price_and_vol_drivers(
    spot: float,
    iv_annual: float,
    ohlcv_summary: Optional[Dict[str, float]] = None,
) -> List[StructuralDriver]:
    drivers: List[StructuralDriver] = []
    daily_1sigma = spot * max(0.05, iv_annual) / math.sqrt(TRADING_DAYS_PER_YEAR)
    for mult, tag, weight in ((0.5, "0.5σ IV Move", 1.4), (1.0, "1.0σ IV Move", 2.0)):
        drivers.append(StructuralDriver(round(spot + mult * daily_1sigma, 2), f"+{tag}", weight, "SELL"))
        drivers.append(StructuralDriver(round(spot - mult * daily_1sigma, 2), f"-{tag}", weight, "BUY"))

    if ohlcv_summary:
        for key, label, weight in (
            ("prior_high", "Prior Day High", 1.7),
            ("prior_low", "Prior Day Low", 1.7),
            ("vwap", "Session VWAP", 1.5),
            ("swing_high", "5D Swing High", 1.4),
            ("swing_low", "5D Swing Low", 1.4),
        ):
            val = ohlcv_summary.get(key)
            if val is not None and float(val) > 0:
                p = float(val)
                kind = "PIVOT" if key == "vwap" else ("SELL" if p >= spot else "BUY")
                drivers.append(StructuralDriver(round(p, 2), label, weight, kind))
    return drivers


def _cluster_drivers(
    drivers: Sequence[StructuralDriver],
    cluster_width_pts: float,
) -> List[ProprietaryLevel]:
    if not drivers:
        return []
    ordered = sorted(drivers, key=lambda d: d.price)
    clusters: List[List[StructuralDriver]] = [[ordered[0]]]
    for d in ordered[1:]:
        anchor = clusters[-1][0].price
        if abs(d.price - anchor) <= cluster_width_pts and d.kind == clusters[-1][0].kind:
            clusters[-1].append(d)
        else:
            clusters.append([d])

    levels: List[ProprietaryLevel] = []
    for group in clusters:
        prices = [g.price for g in group]
        lo, hi = round(min(prices), 2), round(max(prices), 2)
        labels = list(dict.fromkeys(g.label for g in group))
        score = round(sum(g.weight for g in group), 2)
        levels.append(ProprietaryLevel(
            start_price=lo,
            end_price=hi if (hi - lo) >= 0.5 else None,
            type=group[0].kind,
            confluence_score=score,
            drivers=labels,
        ))
    return levels


def _assign_monotonic_probabilities(
    selected: List[ProprietaryLevel],
    spot_price: float,
    iv_annual: float,
    remaining_minutes: float,
    net_gex_z: float,
    breadth_tilt: float,
    call_wall: Optional[float],
    put_wall: Optional[float],
    params: ModelParams,
) -> None:
    for lv in selected:
        mid = lv.midpoint
        wall_between = (
            (call_wall is not None and mid > call_wall > spot_price)
            or (put_wall is not None and mid < put_wall < spot_price)
        )
        cal_above, raw_above = calibrated_prob_close_above(
            spot=spot_price,
            level=mid,
            iv_annual=iv_annual,
            remaining_minutes=remaining_minutes,
            net_gex_z=net_gex_z,
            breadth_tilt=breadth_tilt,
            wall_between=wall_between,
            params=params,
        )
        lv.prob_close_above = cal_above
        lv.prob_close_below = round(1.0 - cal_above, 4)
        lv.raw_iv_prob_above = raw_above

    prev_p = 0.0
    for lv in selected:
        if lv.prob_close_above < prev_p:
            lv.prob_close_above = prev_p
            lv.prob_close_below = round(1.0 - prev_p, 4)
        prev_p = lv.prob_close_above


def generate_spx_quant_levels(
    spot_price: float,
    strike_rows: Sequence[Dict[str, Any]],
    vix: Optional[float] = None,
    ohlcv_summary: Optional[Dict[str, float]] = None,
    remaining_minutes: float = SESSION_MINUTES,
    breadth_tilt: float = 0.0,
    params: ModelParams = ModelParams(),
) -> Dict[str, Any]:
    """Generate SPX BUY/SELL/PIVOT structural zones with IV-anchored 4-factor close probabilities."""
    if spot_price <= 0:
        return {"spot_price": spot_price, "iv_annual": 0.0, "net_gex_z": 0.0, "levels": []}

    iv_annual = (float(vix) / 100.0) if (vix and float(vix) > 0) else 0.16
    opt_drivers, call_wall, put_wall, net_gex_z = _extract_option_drivers(spot_price, strike_rows)
    pv_drivers = _extract_price_and_vol_drivers(spot_price, iv_annual, ohlcv_summary)
    clustered = _cluster_drivers(opt_drivers + pv_drivers, params.cluster_width_pts)

    pivots = sorted([lv for lv in clustered if lv.type == "PIVOT"], key=lambda x: x.confluence_score, reverse=True)[:1]
    sells = sorted([lv for lv in clustered if lv.type == "SELL" and lv.midpoint >= spot_price], key=lambda x: x.confluence_score, reverse=True)[:params.max_levels_per_side]
    buys = sorted([lv for lv in clustered if lv.type == "BUY" and lv.midpoint <= spot_price], key=lambda x: x.confluence_score, reverse=True)[:params.max_levels_per_side]
    selected = sorted(sells + pivots + buys, key=lambda x: x.midpoint, reverse=True)

    _assign_monotonic_probabilities(
        selected, spot_price, iv_annual, remaining_minutes, net_gex_z, breadth_tilt, call_wall, put_wall, params
    )
    return {
        "spot_price": round(float(spot_price), 2),
        "iv_annual": round(iv_annual, 4),
        "net_gex_z": round(net_gex_z, 4),
        "call_wall": call_wall,
        "put_wall": put_wall,
        "levels": selected,
    }
