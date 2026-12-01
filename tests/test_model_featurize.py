"""Unit tests for hkjc.model.featurize."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from hkjc.data.tracks import track_for
from hkjc.model.featurize import (
    BOX_GRID,
    LANE_PITCH_POOL,
    bend_curvature,
    box_features,
    cover_mask,
    era_lat_metres,
    featurize_paths,
    featurize_race,
    free_mask,
    lane_features,
    lane_period,
)
from hkjc.recon.calibration import LAT_MAP, lat_b, lat_m_scope


def _mock_info(venue="ST", distance=1200.0, course="A", surface="turf", date="20260301"):
    return SimpleNamespace(
        venue=venue,
        distance=float(distance),
        course=course,
        surface=surface,
        date=str(date),
        geometry=track_for(venue, float(distance), surface),
    )


def test_lane_period_boundaries():
    assert lane_period("20230801") is None
    assert lane_period("20230910") == "2023/24"
    assert lane_period("20240915") == "2024/25"
    assert lane_period("20251012") == "2025/26 pre-drone"
    assert lane_period("20260107") == "2026 silk"
    assert lane_period("20260906") == "2026/27 disc"


def test_era_lat_metres_matches_drone_and_bridges_pre_drone():
    info_drone = _mock_info(venue="ST", distance=1200.0, course="A", date="20260301")
    d = np.array([700.0, 500.0, 200.0])  # bend, bend, home
    t = np.array([25.0, 38.0, 56.0])
    lat_2026 = np.array([4.0, 4.0, 6.0])
    sdl = np.full(3, 0.2)

    res_drone = era_lat_metres(d, t, lat_2026, sdl, t_r0=1.0, info=info_drone)
    b = lat_b(d, info_drone.geometry.home_straight("A"))
    expected = LAT_MAP[0] + b * lat_2026
    assert np.allclose(res_drone["lat_m_cal"], expected)
    assert np.allclose(res_drone["sd_lat_m_cal"], b * sdl)
    assert np.all(res_drone["lat_m_source"] == "drone")
    assert np.all(lat_m_scope(d, t, 1.0, info_drone))

    # Scale render lat down by 2023/24 pitch ratio on bend (x >= 400 -> d = 900) and home (d = 200)
    info_23 = _mock_info(venue="ST", distance=1200.0, course="A", date="20231015")
    d_bh = np.array([850.0, 200.0])  # bend (x=420 >= 400), home (x=-230 <= 0)
    t_bh = np.array([20.0, 56.0])
    ref = LANE_PITCH_POOL[("ST", "2026 silk")]
    era = LANE_PITCH_POOL[("ST", "2023/24")]
    lat_ref = np.array([4.0, 6.0])
    lat_23 = np.array([4.0 * era["bend"] / ref["bend"], 6.0 * era["home"] / ref["home"]])

    out_ref = era_lat_metres(d_bh, t_bh, lat_ref, np.full(2, 0.2), t_r0=1.0, info=info_drone)
    out_23 = era_lat_metres(d_bh, t_bh, lat_23, np.full(2, 0.2), t_r0=1.0, info=info_23)
    assert np.all(out_23["lat_m_source"] == "era_bridge")
    assert np.allclose(out_23["lat_m_cal"], out_ref["lat_m_cal"], atol=1e-6)

    # Straight and AWT return NaN
    info_str = _mock_info(venue="ST", distance=1000.0, course="A", surface="turf", date="20260301")
    out_str = era_lat_metres(d, t, lat_2026, sdl, t_r0=1.0, info=info_str)
    assert np.all(np.isnan(out_str["lat_m_cal"]))
    info_awt = _mock_info(venue="ST", distance=1200.0, course="AWT", surface="awt", date="20260301")
    out_awt = era_lat_metres(d, t, lat_2026, sdl, t_r0=1.0, info=info_awt)
    assert np.all(np.isnan(out_awt["lat_m_cal"]))


def test_lane_features_scale_invariant():
    # 3 abreast horses over 30 ticks at 0.5 s => 90 abreast gaps (>= LANE_MIN_GAPS=20)
    ts = np.arange(10.0, 25.0, 0.5)
    t = np.repeat(ts, 3)
    d = np.repeat(700.0 - 15.0 * (ts - 10.0), 3)
    seg = np.full(len(t), "bend")
    sdl = np.full(len(t), 0.1)
    base_lat = np.tile([1.0, 3.0, 5.0], len(ts))

    res1, used1 = lane_features(t, d, base_lat, sdl, seg, "ST", "20260301")
    res2, used2 = lane_features(t, d, 0.7 * base_lat, sdl, seg, "ST", "20231015")

    assert used1["bend"]["pitch_source"] == "race"
    assert pytest.approx(used1["bend"]["pitch"], abs=1e-6) == 2.0
    assert np.allclose(res1["lane_units"], np.tile([1.0, 2.0, 3.0], len(ts)))
    assert np.allclose(res1["lane"], np.tile([1.0, 2.0, 3.0], len(ts)))
    # Invariant under render scale change
    assert np.allclose(res2["lane_units"], res1["lane_units"])
    assert pytest.approx(used2["bend"]["pitch"], abs=1e-6) == 1.4


def test_free_and_cover_masks():
    # 4 horses at t = 10.0:
    # h1 leader at s=300, lane 1 (free=True, cover=False)
    # h2 at s=297, lane 1 (3 m behind h1 -> free=True since >2.4 m, cover=True since 1..5 m & dL=0)
    # h3 at s=295.5, lane 1.4 (1.5 m behind h2, 0.4 lanes out -> near h2 so h2 & h3 free=False, h3 cover=True)
    # h4 at s=295.5, lane 3.5 (same s as h3, 2.1 lanes out -> free=True, cover=False)
    pitch = np.full(4, 2.0)
    h = np.array([1, 2, 3, 4])
    t = np.full(4, 10.0)
    s = np.array([300.0, 297.0, 295.5, 295.5])
    lu = np.array([1.0, 1.0, 1.4, 3.5])
    lat = 1.0 + (lu - 1.0) * pitch
    sds = np.full(4, 0.2)

    fm = free_mask(h, t, s, lat, sds, pitch)
    assert fm.tolist() == [True, False, False, True]
    # Scale invariance of free_mask when both lat and pitch scale together
    fm_scaled = free_mask(h, t, s, 0.65 * lat, sds, 0.65 * pitch)
    assert fm_scaled.tolist() == fm.tolist()
    # Non-firm horse cannot be free
    sds_loose = np.array([2.0, 0.2, 0.2, 0.2])
    assert free_mask(h, t, s, lat, sds_loose, pitch)[0] is np.False_

    cm = cover_mask(h, t, s, lu)
    assert cm.tolist() == [False, True, True, False]


def test_box_features_binary_and_probabilistic_monotonicity():
    # 4 horses over 4.0 s (40 ticks at 0.1 s) in the final 400 m (d <= 600):
    # h1: rail horse trapped behind h2 (closes from 2.2 m to 1.2 m over first 1.0 s, then held at 1.2 m)
    # h2: wall directly ahead of h1 (rail)
    # h3: wall immediately outside h1 (2-wide)
    # h4: clear runner 20 m behind the leader (out of contention and clear)
    n_t = 40
    ts = np.round(np.arange(n_t) * BOX_GRID, 2)
    dist = 1200.0
    s_h2 = 850.0 + 16.0 * ts  # leader at d=350..286
    gap = np.concatenate([np.linspace(2.2, 1.2, 11), np.full(n_t - 11, 1.2)])
    s_h1 = s_h2 - gap
    s_h3 = s_h1 + 0.1
    s_h4 = s_h2 - 20.0

    horses = [1, 2, 3, 4]
    h_arr = np.repeat(horses, n_t)
    t_arr = np.tile(ts, 4)
    s_arr = np.concatenate([s_h1, s_h2, s_h3, s_h4])
    d_arr = dist - s_arr
    lu_arr = np.concatenate([np.full(n_t, 1.0), np.full(n_t, 1.0), np.full(n_t, 2.0), np.full(n_t, 3.0)])
    pitch_val = 2.0
    lat_arr = 1.0 + (lu_arr - 1.0) * pitch_val
    seg_arr = np.full(len(h_arr), "home")
    used = {c: {"pitch": pitch_val, "origin": 1.0, "pitch3": pitch_val} for c in ("bend", "home", "straight")}

    # Crisp tracks (small uncertainty)
    res_crisp = box_features(
        h_arr, t_arr, s_arr, d_arr, lat_arr,
        sd_s=np.full(len(h_arr), 0.1), sd_lat=np.full(len(h_arr), 0.1),
        lane_units=lu_arr, seg=seg_arr, used=used,
    )
    m1 = h_arr == 1
    m4 = h_arr == 4
    assert res_crisp["enclosed"][m1].all()
    assert res_crisp["enclosed_late"][m1].all()
    assert res_crisp["boxed_in"][m1].any()
    assert res_crisp["p_enclosed"][m1].mean() > 0.80
    assert res_crisp["p_enclosed_late"][m1].mean() > 0.80

    assert not res_crisp["enclosed"][m4].any()
    assert not res_crisp["enclosed_late"][m4].any()
    assert not res_crisp["boxed_in"][m4].any()
    assert res_crisp["p_enclosed"][m4].max() < 0.05
    assert res_crisp["p_enclosed_late"][m4].max() < 0.05

    # Higher positional uncertainty smoothly lowers wall confidence
    res_noisy = box_features(
        h_arr, t_arr, s_arr, d_arr, lat_arr,
        sd_s=np.full(len(h_arr), 2.5), sd_lat=np.full(len(h_arr), 1.5),
        lane_units=lu_arr, seg=seg_arr, used=used,
    )
    assert res_noisy["p_enclosed"][m1].mean() < res_crisp["p_enclosed"][m1].mean() - 0.25
    assert res_noisy["p_enclosed_late"][m1].mean() < res_crisp["p_enclosed_late"][m1].mean() - 0.25


def test_bend_curvature_and_featurize_race_end_to_end(tmp_path):
    info = _mock_info(venue="ST", distance=1200.0, course="A", surface="turf", date="20260301")
    # ST 1200m has 1 bend [430, 900] -> total turning angle = pi
    dg = np.arange(0.5, 1200.0, 1.0)
    assert pytest.approx(bend_curvature(dg, info.geometry).sum(), rel=1e-3) == np.pi

    # Build a clean synthetic 4-horse race over 75 s (0.1 s grid) at 16 m/s (0..1200 m)
    ts = np.round(np.arange(0.0, 75.0, BOX_GRID), 2)
    n_t = len(ts)
    # h1 rail leader; h2 +2 m outside rail on bend (~3.71 render units at b_far=0.539); h3 3 m behind h1 rail; h4 tail
    b_far = lat_b(np.array([700.0]), info.geometry.home_straight("A"))[0]
    lat_rail = 1.0
    lat_wide = lat_rail + 2.0 / b_far  # exactly +2.0 m outside rail on bend
    rows = []
    specs = [
        (1, 0.0, lat_rail),
        (2, -0.5, lat_wide),
        (3, -3.0, lat_rail),
        (4, -12.0, lat_rail + 1.5),
    ]
    for h_no, s_off, lat_val in specs:
        s_h = np.clip(16.0 * ts + s_off, 0.0, 1200.0)
        rows.append(
            pl.DataFrame(
                {
                    "horse_no": np.full(n_t, h_no, dtype=np.int64),
                    "t": ts,
                    "s": s_h,
                    "lat": np.full(n_t, lat_val),
                    "sd_s": np.full(n_t, 0.2),
                    "sd_lat": np.full(n_t, 0.15),
                    "sd_s_rel": np.full(n_t, 0.5),
                    "valid": np.ones(n_t, dtype=bool),
                    "pos_ok": np.ones(n_t, dtype=bool),
                }
            )
        )
    paths = pl.concat(rows)

    node_df, horse_df, meta = featurize_paths(paths, info, t_r0=0.0, contract={"quality": {"recon_ok": True}})
    assert node_df.height == paths.height
    assert horse_df.height == 4
    assert meta["recon_ok"] is True

    h1 = horse_df.filter(pl.col("horse_no") == 1).row(0, named=True)
    h2 = horse_df.filter(pl.col("horse_no") == 2).row(0, named=True)
    h3 = horse_df.filter(pl.col("horse_no") == 3).row(0, named=True)
    h4 = horse_df.filter(pl.col("horse_no") == 4).row(0, named=True)

    assert h1["early_rank"] == 0.0
    assert h4["early_rank"] == 1.0
    assert h1["ground_excess_m"] == pytest.approx(0.0, abs=0.1)
    # h2 is +2.0 m outside rail across the full pi-radian home bend -> ~2 * pi = 6.28 m extra ground
    assert h2["ground_excess_m"] == pytest.approx(2.0 * np.pi, rel=0.08)
    assert 0.0 < h2["ground_excess_early_m"] < h2["ground_excess_m"]
    assert np.isfinite(h2["bend_early_lane_mean"])
    assert np.isfinite(h2["bend_exit_lane_mean"])
    assert h2["bend_early_lane_rel"] > h1["bend_early_lane_rel"]
    assert h3["cover_frac"] > 0.8
    assert h1["cover_frac"] < 0.1
    assert h1["in_contention_600"] is True
    assert h4["in_contention_600"] is False
    assert h4["free_pos_ok_frac"] > 0.8
    assert h4["enc_midlate_s"] == 0.0
    assert h4["p_enc_midlate_max"] < 0.05

    # End-to-end featurize_race from directory artifacts
    paths.write_parquet(tmp_path / "paths.parquet")
    (tmp_path / "contract.json").write_text(json.dumps({"quality": {"recon_ok": True}}))
    np.savez(
        tmp_path / "det_margins_final.npz",
        labels=np.array([1, 1, 2, 3, 4]),
        margin=np.array([8.0, 10.0, 6.0, 4.0, 2.0]),
    )
    _, horse_dir, _ = featurize_race(tmp_path, info)
    m_map = dict(zip(horse_dir["horse_no"].to_list(), horse_dir["mean_det_margin"].to_list()))
    assert m_map[1] == pytest.approx(9.0)
    assert m_map[4] == pytest.approx(2.0)


def test_far_unobs_excluded_from_lanes_clearance_cover_and_box():
    info = _mock_info(venue="ST", distance=1200.0, course="A", surface="turf", date="20260301")
    ts = np.round(np.arange(0.0, 75.0, BOX_GRID), 2)
    n_t = len(ts)
    # h1 leader; h2 and h3 close behind h1 (observed); h4 trapped right behind h5, both far_unobs=True on [20, 50]
    specs = [
        (1, 0.0, 1.0, False),
        (2, -1.5, 3.0, False),
        (3, -3.0, 5.0, False),
        (4, -35.0, 1.0, True),
        (5, -33.5, 1.0, True),
        (6, -35.0, 3.0, True),
    ]
    rows = []
    for h_no, s_off, lat_val, is_far in specs:
        s_h = np.clip(16.0 * ts + s_off, 0.0, 1200.0)
        far_h = ((ts >= 20.0) & (ts <= 50.0)) if is_far else np.zeros(n_t, dtype=bool)
        rows.append(
            pl.DataFrame(
                {
                    "horse_no": np.full(n_t, h_no, dtype=np.int64),
                    "t": ts,
                    "s": s_h,
                    "lat": np.full(n_t, lat_val),
                    "sd_s": np.full(n_t, 0.2),
                    "sd_lat": np.full(n_t, 0.15),
                    "sd_s_rel": np.full(n_t, 0.5),
                    "valid": ~far_h,
                    "pos_ok": ~far_h,
                    "far_unobs": far_h,
                }
            )
        )
    paths = pl.concat(rows)
    node_df, horse_df, meta = featurize_paths(
        paths, info, t_r0=0.0, contract={"quality": {"recon_ok": True, "far_unobs_share": 0.2}}
    )
    assert meta["far_unobs_share"] == pytest.approx(0.2)
    far_rows = node_df.filter(pl.col("far_unobs"))
    assert far_rows["lane_units"].is_nan().all()
    assert not far_rows["free"].any()
    assert not far_rows["cover"].any()
    assert not far_rows["enclosed"].any()
    assert not far_rows["boxed_in"].any()
    assert (far_rows["p_enclosed"].to_numpy() == 0.0).all()

    h1 = horse_df.filter(pl.col("horse_no") == 1).row(0, named=True)
    h4 = horse_df.filter(pl.col("horse_no") == 4).row(0, named=True)
    assert h1["far_unobs_frac"] == 0.0
    assert 0.3 < h4["far_unobs_frac"] < 0.6
