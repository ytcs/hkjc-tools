"""Unit tests for hkjc.model.trip."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from hkjc.model.trip import (
    TIER0_DRAW_FEATURES,
    TIER2_FEATURES,
    TripExpectationModel,
    build_prerace_trip_features,
    course_turns_pi,
    dist_to_first_turn,
    expected_trip_cost,
    parse_course_code,
    parse_first_call,
    parse_surface,
)


def _sample_history() -> pl.DataFrame:
    """Three historical dates with 4 runners per race and distinct running styles."""
    rows = []
    # H1 = consistent front-runner (pos 1), H2 = stalker (pos 2),
    # H3 = mid-pack (pos 3), H4 = backmarker (pos 4)
    for dt, rno, draws, pos1s, sec1s in [
        ("20250101", "1", [1, 2, 3, 4], ["1 1 1", "2 2 2", "3 3 3", "4 4 4"], [23.0, 23.4, 23.8, 24.2]),
        ("20250115", "1", [4, 3, 2, 1], ["1 1 2", "2 2 1", "3 3 3", "4 4 4"], [23.1, 23.5, 23.9, 24.3]),
        ("20250201", "1", [2, 4, 1, 3], ["1 1 1", "2 2 2", "3 3 4", "4 4 3"], [23.0, 23.3, 23.8, 24.1]),
    ]:
        for idx, (hid, jid, tid) in enumerate([("H1", "J_FAST", "T1"), ("H2", "J_MID", "T1"), ("H3", "J_MID", "T2"), ("H4", "J_HOLD", "T2")]):
            rows.append(
                {
                    "Date": dt,
                    "Venue": "ST",
                    "RaceNumber": rno,
                    "HorseNo": idx + 1,
                    "HorseID": hid,
                    "Jockey": jid,
                    "Trainer": tid,
                    "Dr": str(draws[idx]),
                    "RaceDistance": "1400",
                    "Course": 'TURF - "A" Course',
                    "Going": "GOOD",
                    "RunningPosition": pos1s[idx],
                    "sec1_time": sec1s[idx],
                    "WinOdds": 3.0 + idx * 4.0,
                    "FinishTime": 82.0 + idx * 0.2,
                }
            )
    return pl.DataFrame(rows)


def test_geometry_and_parsing_helpers():
    assert parse_course_code('TURF - "C+3" Course') == "C+3"
    assert parse_course_code('TURF - "A" Course') == "A"
    assert parse_course_code("ALL WEATHER TRACK") == "AWT"
    assert parse_surface('TURF - "B+2" Course') == "turf"
    assert parse_surface("ALL WEATHER TRACK") == "awt"

    assert dist_to_first_turn("ST", 1200) == 300.0
    assert dist_to_first_turn("ST", 1400) == 500.0
    assert dist_to_first_turn("ST", 2000) == 100.0
    assert dist_to_first_turn("HV", 1650) == 170.0
    assert dist_to_first_turn("ST", 1000) == 1000.0

    assert course_turns_pi("ST", 1000) == 0.0
    assert course_turns_pi("ST", 1200) == pytest.approx(1.0, rel=1e-2)
    assert course_turns_pi("HV", 1650) > 1.8

    assert parse_first_call("6 5 4 1") == 6
    assert parse_first_call("12 11 10") == 12
    assert parse_first_call("--") is None
    assert parse_first_call(None) is None


def test_zero_leakage_strictly_earlier_date_and_no_odds():
    hist = _sample_history()
    # Target race on 20250201 (middle/last date in history) + a future race on 20250215
    target = pl.DataFrame(
        {
            "Date": ["20250201"] * 4,
            "Venue": ["ST"] * 4,
            "RaceNumber": ["2"] * 4,
            "HorseNo": [1, 2, 3, 4],
            "HorseID": ["H1", "H2", "H3", "H4"],
            "Jockey": ["J_FAST", "J_MID", "J_MID", "J_HOLD"],
            "Trainer": ["T1", "T1", "T2", "T2"],
            "Dr": [4, 2, 1, 3],
            "RaceDistance": ["1400"] * 4,
            "Course": ['TURF - "B" Course'] * 4,
            "Going": ["GOOD TO FIRM"] * 4,
        }
    )

    base = build_prerace_trip_features(target, hist)

    # 1. Mutate same-day (20250201) and append future (20250301) history to extreme inverted values
    hist_corrupted = hist.with_columns(
        pl.when(pl.col("Date") >= "20250201")
        .then(pl.lit("4 4 4"))
        .otherwise(pl.col("RunningPosition"))
        .alias("RunningPosition"),
        pl.when(pl.col("Date") >= "20250201")
        .then(pl.lit(99.9))
        .otherwise(pl.col("sec1_time"))
        .alias("sec1_time"),
    )
    future_rows = hist.filter(pl.col("Date") == "20250101").with_columns(
        pl.lit("20250301").alias("Date"),
        pl.lit("4 4 4").alias("RunningPosition"),
    )
    hist_corrupted = pl.concat([hist_corrupted, future_rows])

    # 2. Inject extreme bogus odds and outcome columns directly into target races_df
    target_with_leak_cols = target.with_columns(
        [
            pl.Series("WinOdds", [1.1, 99.0, 2.0, 50.0]),
            pl.Series("RunningPosition", ["4 4 4", "1 1 1", "1 1 1", "1 1 1"]),
            pl.Series("FinishTime", [80.0, 90.0, 81.0, 89.0]),
            pl.Series("Pla", [4, 1, 2, 3]),
        ]
    )

    perturbed = build_prerace_trip_features(target_with_leak_cols, hist_corrupted)

    assert base.columns == perturbed.columns
    for col in TIER2_FEATURES:
        assert np.allclose(base[col].to_numpy(), perturbed[col].to_numpy(), equal_nan=True), f"Leakage in {col}"

    # Verify strict prior counts on 20250201: only 20250101 and 20250115 are strictly earlier -> n_prior == 2
    assert base["horse_n_prior"].to_list() == [2, 2, 2, 2]
    assert base["horse_is_debut"].to_list() == [0.0, 0.0, 0.0, 0.0]

    # Debut horse with no history gets neutral priors
    debut_race = target.with_columns(pl.lit("NEW_HORSE").alias("HorseID"))
    deb_feat = build_prerace_trip_features(debut_race, hist)
    assert deb_feat["horse_n_prior"].to_list() == [0, 0, 0, 0]
    assert deb_feat["horse_is_debut"].to_list() == [1.0, 1.0, 1.0, 1.0]
    assert np.allclose(deb_feat["horse_g_ewma"].to_numpy(), 0.5)
    assert np.allclose(deb_feat["horse_sec1_ewma"].to_numpy(), 0.0)


def test_multi_agent_pace_pressure_and_scratched_gates():
    hist = _sample_history()
    # Target on 20250215 (all 3 prior dates visible):
    # Speed order strictly: g(H1) < g(H2) < g(H3) < g(H4)
    # Assign draws with a scratched gate (gate 2 missing):
    #   H4 (slowest) in gate 1
    #   H2 (2nd fastest) in gate 3
    #   H3 (3rd fastest) in gate 4
    #   H1 (fastest) in gate 5
    race = pl.DataFrame(
        {
            "Date": ["20250215"] * 4,
            "Venue": ["HV"] * 4,
            "RaceNumber": ["5"] * 4,
            "HorseNo": [1, 2, 3, 4],
            "HorseID": ["H4", "H2", "H3", "H1"],
            "Jockey": ["J_HOLD", "J_MID", "J_MID", "J_FAST"],
            "Trainer": ["T2", "T1", "T2", "T1"],
            "Dr": [1, 3, 4, 5],
            "RaceDistance": ["1650"] * 4,
            "Course": ['TURF - "C" Course'] * 4,
            "Going": ["YIELDING"] * 4,
        }
    )
    f = build_prerace_trip_features(race, hist)
    by_h = {row["HorseID"]: row for row in f.iter_rows(named=True)}

    # Check strict speed ordering from history
    assert by_h["H1"]["horse_g_ewma"] < by_h["H2"]["horse_g_ewma"] < by_h["H3"]["horse_g_ewma"] < by_h["H4"]["horse_g_ewma"]
    assert by_h["H1"]["horse_sec1_ewma"] < 0.0 < by_h["H4"]["horse_sec1_ewma"]
    assert by_h["H1"]["g_rank_field"] == pytest.approx(0.0)
    assert by_h["H4"]["g_rank_field"] == pytest.approx(1.0)
    assert by_h["H4"]["going_soft"] == 1.0
    assert by_h["H4"]["is_hv"] == 1.0
    assert by_h["H4"]["course_width"] == pytest.approx(22.5)

    # Inside/outside faster counts:
    # H4 (gate 1, slowest): 0 inside, 3 faster outside (H2, H3, H1)
    assert by_h["H4"]["inside_faster_count"] == 0.0
    assert by_h["H4"]["outside_faster_count"] == 3.0
    # H2 (gate 3, 2nd fastest): 0 faster inside (H4 is slower), 1 faster outside (H1)
    assert by_h["H2"]["inside_faster_count"] == 0.0
    assert by_h["H2"]["outside_faster_count"] == 1.0
    # H3 (gate 4, 3rd fastest): 1 faster inside (H2), 1 faster outside (H1)
    assert by_h["H3"]["inside_faster_count"] == 1.0
    assert by_h["H3"]["outside_faster_count"] == 1.0
    # H1 (gate 5, fastest): 0 faster inside, 0 faster outside
    assert by_h["H1"]["inside_faster_count"] == 0.0
    assert by_h["H1"]["outside_faster_count"] == 0.0

    # Immediate neighbours skip scratched gate 2 cleanly: H2 (gate 3) has inside neighbour H4 (gate 1)
    assert by_h["H2"]["inside_nbr_g_diff"] == pytest.approx(by_h["H2"]["horse_g_ewma"] - by_h["H4"]["horse_g_ewma"])
    assert by_h["H4"]["inside_nbr_g_diff"] == 0.0
    assert by_h["H1"]["outside_nbr_g_diff"] == 0.0

    # Interaction physics:
    # H1 is front-runner (g < 0.5) drawn wide (draw_norm = 1.0) -> draw_x_speed > 0
    assert by_h["H1"]["draw_x_speed"] > 0.0
    # H4 is slow closer (g > 0.5) drawn rail (draw_norm = 0.0) -> rail_x_slow > 0 & rail_x_outside_faster == 1.0
    assert by_h["H4"]["rail_x_slow"] > 0.0
    assert by_h["H4"]["rail_x_outside_faster"] == pytest.approx(1.0)


def test_trip_expectation_model_ridge_gradient_and_expected_cost():
    rng = np.random.default_rng(123)
    n_races = 30
    n_per = 10
    n = n_races * n_per
    rids = np.repeat([f"R{i:02d}" for i in range(n_races)], n_per)
    draw_norm = np.tile(np.linspace(0.0, 1.0, n_per), n_races)
    field_size = np.full(n, float(n_per))
    course_width = np.repeat(rng.choice([21.3, 26.0, 30.5], size=n_races), n_per)
    turns_pi = np.repeat(rng.choice([1.0, 2.0], size=n_races), n_per)
    g = rng.uniform(0.1, 0.9, size=n)

    # Synthetic linear DGP with moderate noise
    early_rank = np.clip(0.5 + 0.35 * (draw_norm - 0.5) + 0.55 * (g - 0.5) + rng.normal(0, 0.08, n), 0.0, 1.0)
    bend_early_lane_rel = 1.2 * (draw_norm - 0.5) - 0.8 * (g - 0.5) + rng.normal(0, 0.2, n)
    ground_excess_early_m = np.maximum(0.0, 2.5 * turns_pi + 3.0 * (draw_norm - 0.5) + rng.normal(0, 0.4, n))
    cover_frac = np.clip(0.35 + 0.3 * (g - 0.5) - 0.01 * (course_width - 26.0) + rng.normal(0, 0.08, n), 0.0, 1.0)
    p_enc_midlate_max = np.clip(0.55 - 0.35 * (draw_norm - 0.5) + 0.25 * (g - 0.5) + rng.normal(0, 0.1, n), 0.0, 1.0)

    df = pl.DataFrame(
        {
            "rid": rids,
            "HorseID": [f"H{i}" for i in range(n)],
            "draw_norm": draw_norm,
            "field_size": field_size,
            "course_width": course_width,
            "turns_pi": turns_pi,
            "horse_g_ewma": g,
            "early_rank": early_rank,
            "bend_early_lane_rel": bend_early_lane_rel,
            "ground_excess_early_m": ground_excess_early_m,
            "cover_frac": cover_frac,
            "p_enc_midlate_max": p_enc_midlate_max,
        }
    )

    feats = (*TIER0_DRAW_FEATURES, "turns_pi", "horse_g_ewma")
    # 1. Exact first-order optimality check (stationarity of ridge objective) at fixed alpha
    alpha = 5.0
    m_fixed = TripExpectationModel(feats, alphas=alpha, within_race_center=False)
    m_fixed.fit(df)
    fit_cov = m_fixed._fits["cover_frac"]
    x_mat = df.select(list(feats)).to_numpy().astype(float)
    x_std = ((x_mat - fit_cov.mean_x) / fit_cov.sd_x)[:, fit_cov.active_mask]
    y_c = df["cover_frac"].to_numpy() - fit_cov.y_mean
    beta_act = fit_cov.beta[fit_cov.active_mask]
    grad = x_std.T @ (x_std @ beta_act - y_c) + alpha * beta_act
    assert np.max(np.abs(grad)) < 1e-10

    # 2. Inner-CV model recovers strong signal and correct signs
    m_cv = TripExpectationModel(feats)
    m_cv.fit(df)
    preds = m_cv.predict(df)
    assert set(m_cv.selected_alphas().keys()) == {
        "early_rank",
        "bend_early_lane_rel",
        "ground_excess_early_m",
        "cover_frac",
        "p_enc_midlate_max",
    }
    assert np.corrcoef(preds["pred_early_rank"].to_numpy(), early_rank)[0, 1] > 0.85
    assert np.corrcoef(preds["pred_bend_early_lane_rel"].to_numpy(), bend_early_lane_rel)[0, 1] > 0.85
    assert m_cv.coefficients("bend_early_lane_rel")["draw_norm"] > 0.0
    assert m_cv.coefficients("p_enc_midlate_max")["draw_norm"] < 0.0

    # 3. Expected trip cost sign convention and turns_pi scaling
    cost_pred = expected_trip_cost(preds)
    assert cost_pred.len() == n
    assert np.all(np.isfinite(cost_pred.to_numpy()))

    # Direct sign & turns scaling check on controlled 2-row frame
    toy = pl.DataFrame(
        {
            "turns_pi": [1.0, 2.0],
            "pred_bend_early_lane_rel": [1.0, 1.0],
            "pred_cover_frac": [0.5, 0.5],
            "pred_p_enc_midlate_max": [0.2, 0.2],
        }
    )
    w = {"bend_early_lane_rel": 2.0, "cover_frac": -4.0, "p_enc_midlate_max": 5.0}
    c = expected_trip_cost(toy, weights=w).to_numpy()
    # Row 0: 2.0 * (1.0 * 1.0) + (-4.0) * 0.5 + 5.0 * 0.2 = 1.0
    # Row 1: 2.0 * (1.0 * 2.0) + (-4.0) * 0.5 + 5.0 * 0.2 = 3.0
    assert c == pytest.approx([1.0, 3.0])

    # Unprefixed realised columns work identically
    toy_real = toy.rename(
        {
            "pred_bend_early_lane_rel": "bend_early_lane_rel",
            "pred_cover_frac": "cover_frac",
            "pred_p_enc_midlate_max": "p_enc_midlate_max",
        }
    )
    assert expected_trip_cost(toy_real, weights=w).to_numpy() == pytest.approx([1.0, 3.0])
