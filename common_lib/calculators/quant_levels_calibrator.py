"""
common_lib/calculators/quant_levels_calibrator.py

Walk-forward calibration & evaluation harness for FEAT-004:
  1. Brier Score & Brier Skill Score (Model vs Raw IV N(d2) baseline)
  2. Expected Calibration Error (ECE) across probability buckets
  3. TradingEdge Fidelity (nearest-level MAE in SPX pts, +-5 / +-10 pt match rates)
  4. Empirical Hold-to-Close Rate on historical SPX sessions
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence


@dataclass
class ProbabilityObservation:
    level_price: float
    level_type: str  # "BUY", "SELL", "PIVOT"
    model_prob_above: float
    raw_iv_prob_above: float
    actual_close: float
    session_high: float = 0.0
    session_low: float = 0.0


def compute_brier_score(probs: Sequence[float], outcomes: Sequence[int]) -> float:
    if not probs or len(probs) != len(outcomes):
        return 0.0
    return round(sum((p - y) ** 2 for p, y in zip(probs, outcomes)) / len(probs), 6)


def compute_brier_skill_score(model_brier: float, baseline_brier: float) -> float:
    if baseline_brier <= 1e-12:
        return 0.0
    return round(1.0 - (model_brier / baseline_brier), 4)


def compute_ece(probs: Sequence[float], outcomes: Sequence[int], n_bins: int = 10) -> float:
    """Expected Calibration Error across `n_bins` uniform probability bins."""
    n = len(probs)
    if n == 0 or n != len(outcomes):
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [
            i for i, p in enumerate(probs)
            if (lo <= p <= hi if b == n_bins - 1 else lo <= p < hi)
        ]
        if not idxs:
            continue
        avg_conf = sum(probs[i] for i in idxs) / len(idxs)
        avg_acc = sum(outcomes[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_acc - avg_conf)
    return round(ece, 4)


def evaluate_te_fidelity(
    model_prices: Sequence[float],
    te_prices: Sequence[float],
) -> Dict[str, Any]:
    """Compare proprietary levels against TradingEdge levels for the same date."""
    if not model_prices or not te_prices:
        return {
            "te_count": len(te_prices),
            "model_count": len(model_prices),
            "mae_pts": None,
            "match_5pt_pct": 0.0,
            "match_10pt_pct": 0.0,
        }
    deltas = [min(abs(te - m) for m in model_prices) for te in te_prices]
    mae = sum(deltas) / len(deltas)
    m5 = sum(1 for d in deltas if d <= 5.0) / len(deltas) * 100.0
    m10 = sum(1 for d in deltas if d <= 10.0) / len(deltas) * 100.0
    return {
        "te_count": len(te_prices),
        "model_count": len(model_prices),
        "mae_pts": round(mae, 2),
        "match_5pt_pct": round(m5, 1),
        "match_10pt_pct": round(m10, 1),
    }


def evaluate_probability_observations(
    observations: Sequence[ProbabilityObservation],
    touch_buffer_pts: float = 3.0,
) -> Dict[str, Any]:
    """Compute Brier, Brier Skill Score vs raw IV, ECE, and empirical hold-to-close rate."""
    if not observations:
        return {
            "count": 0,
            "model_brier": None,
            "raw_iv_brier": None,
            "brier_skill_score": None,
            "model_ece": None,
            "raw_iv_ece": None,
            "touched_count": 0,
            "hold_to_close_rate": None,
        }

    outcomes = [1 if obs.actual_close > obs.level_price else 0 for obs in observations]
    model_probs = [obs.model_prob_above for obs in observations]
    raw_probs = [obs.raw_iv_prob_above for obs in observations]

    model_brier = compute_brier_score(model_probs, outcomes)
    raw_brier = compute_brier_score(raw_probs, outcomes)
    bss = compute_brier_skill_score(model_brier, raw_brier)

    touched = 0
    held = 0
    for obs in observations:
        if obs.session_high <= 0 or obs.session_low <= 0:
            continue
        if obs.level_type == "SELL" and obs.session_high >= (obs.level_price - touch_buffer_pts):
            touched += 1
            if obs.actual_close <= obs.level_price:
                held += 1
        elif obs.level_type == "BUY" and obs.session_low <= (obs.level_price + touch_buffer_pts):
            touched += 1
            if obs.actual_close >= obs.level_price:
                held += 1

    return {
        "count": len(observations),
        "model_brier": model_brier,
        "raw_iv_brier": raw_brier,
        "brier_skill_score": bss,
        "model_ece": compute_ece(model_probs, outcomes),
        "raw_iv_ece": compute_ece(raw_probs, outcomes),
        "touched_count": touched,
        "hold_to_close_rate": round((held / touched) * 100.0, 1) if touched > 0 else None,
    }
