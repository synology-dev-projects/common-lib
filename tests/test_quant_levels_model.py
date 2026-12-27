import math
from common_lib.calculators.quant_levels_model import (
    ModelParams,
    calibrated_prob_close_above,
    generate_spx_quant_levels,
    raw_iv_prob_close_above,
)
from common_lib.calculators.quant_levels_calibrator import (
    ProbabilityObservation,
    compute_brier_score,
    compute_brier_skill_score,
    compute_ece,
    evaluate_probability_observations,
    evaluate_te_fidelity,
)


def _sample_strikes():
    return [
        {"strike": 5900, "call_gex": 100, "put_gex": -900, "net_gex": -800, "call_oi": 1000, "put_oi": 18000},
        {"strike": 5950, "call_gex": 200, "put_gex": -500, "net_gex": -300, "call_oi": 2000, "put_oi": 12000},
        {"strike": 5990, "call_gex": 400, "put_gex": -420, "net_gex": -20, "call_oi": 3000, "put_oi": 5000},
        {"strike": 6010, "call_gex": 600, "put_gex": -200, "net_gex": 400, "call_oi": 4500, "put_oi": 4000},
        {"strike": 6050, "call_gex": 1500, "put_gex": -100, "net_gex": 1400, "call_oi": 22000, "put_oi": 1500},
        {"strike": 6100, "call_gex": 950, "put_gex": -50, "net_gex": 900, "call_oi": 15000, "put_oi": 800},
    ]


def test_raw_iv_probability_is_monotonic_and_near_half_at_spot():
    p_below = raw_iv_prob_close_above(6000.0, 5950.0, iv_annual=0.16)
    p_spot = raw_iv_prob_close_above(6000.0, 6000.0, iv_annual=0.16)
    p_above = raw_iv_prob_close_above(6000.0, 6050.0, iv_annual=0.16)
    assert p_below > p_spot > p_above
    assert 0.45 < p_spot < 0.55


def test_positive_gex_tightens_tail_break_probability_vs_negative_gex():
    p_pos_gex, _ = calibrated_prob_close_above(6000.0, 6080.0, iv_annual=0.18, net_gex_z=1.2)
    p_neg_gex, _ = calibrated_prob_close_above(6000.0, 6080.0, iv_annual=0.18, net_gex_z=-1.2)
    assert p_pos_gex < p_neg_gex


def test_generate_spx_quant_levels_clusters_zones_and_enforces_monotonicity():
    result = generate_spx_quant_levels(
        spot_price=6000.0,
        strike_rows=_sample_strikes(),
        vix=16.0,
        ohlcv_summary={"prior_high": 6052.0, "prior_low": 5902.0, "vwap": 6001.0},
        remaining_minutes=300.0,
        breadth_tilt=0.4,
    )
    levels = result["levels"]
    assert len(levels) >= 3
    assert result["call_wall"] == 6050.0
    assert result["put_wall"] == 5900.0

    # Verify descending price order and non-decreasing prob_close_above
    for i in range(len(levels) - 1):
        assert levels[i].midpoint >= levels[i + 1].midpoint
        assert levels[i].prob_close_above <= levels[i + 1].prob_close_above
        assert math.isclose(levels[i].prob_close_above + levels[i].prob_close_below, 1.0, abs_tol=1e-3)

    # Verify 6050 Call Wall clustered with 6052 Prior Day High into a zone
    call_zone = next(lv for lv in levels if lv.start_price <= 6050.0 <= (lv.end_price or lv.start_price))
    assert "Gamma Call Wall" in call_zone.drivers
    assert "Prior Day High" in call_zone.drivers


def test_calibrator_brier_ece_te_fidelity_and_hold_rate():
    obs = [
        ProbabilityObservation(6050.0, "SELL", model_prob_above=0.20, raw_iv_prob_above=0.35, actual_close=6035.0, session_high=6049.0, session_low=5990.0),
        ProbabilityObservation(5950.0, "BUY", model_prob_above=0.82, raw_iv_prob_above=0.68, actual_close=6010.0, session_high=6020.0, session_low=5952.0),
        ProbabilityObservation(6000.0, "PIVOT", model_prob_above=0.55, raw_iv_prob_above=0.50, actual_close=6010.0, session_high=6020.0, session_low=5990.0),
    ]
    metrics = evaluate_probability_observations(obs)
    assert metrics["count"] == 3
    assert metrics["model_brier"] < metrics["raw_iv_brier"]
    assert metrics["brier_skill_score"] > 0.0
    assert metrics["touched_count"] == 2
    assert metrics["hold_to_close_rate"] == 100.0

    fidelity = evaluate_te_fidelity([5900.0, 6000.0, 6050.0], [5903.0, 6002.0, 6054.0])
    assert fidelity["mae_pts"] == 3.0
    assert fidelity["match_5pt_pct"] == 100.0
    assert fidelity["match_10pt_pct"] == 100.0
