"""Unit tests for observation-faithful lateral exclusion (repel_lateral)."""

from __future__ import annotations

import numpy as np

from hkjc.recon.core.constants import A_SD_L, DT, L_MIN, VL_SD
from hkjc.recon.core.state import _physics, _start_prior, race_clearance_radius, repel_lateral


def _base_band(n: int, width: float = 25.0, obs_mask: np.ndarray | None = None) -> np.ndarray:
    ab = _physics(n, np.full(n - 2, A_SD_L), VL_SD) + _start_prior(n, 0.5 * width, width, 0.0, VL_SD)[0]
    if obs_mask is not None:
        ab[0] += np.where(obs_mask, 1.0 / (0.35**2), 0.0)
    return ab


def test_gap_horse_routes_around_observed_horse_without_moving_observed():
    # 80 ticks (8.0 s): h0 observed along lat=3.0; h1 unobserved in middle [20..60] crossing right through h0 at t=4.0 s
    n = 80
    t = np.arange(n) * DT
    s0 = 200.0 + 16.0 * t
    s1 = 200.0 + 16.5 * t - 2.0  # crosses s0 exactly at t=4.0 s (tick 40)
    S = np.stack([s0, s1])
    L0 = np.stack([np.full(n, 3.0), np.full(n, 3.05)])  # passes within 0.05 render units
    obs0 = np.ones(n, dtype=float)
    obs1 = np.zeros(n, dtype=float)
    obs1[:15] = 1.0
    obs1[65:] = 1.0
    n_obs = np.stack([obs0, obs1])
    in_race = np.ones((2, n), dtype=bool)
    Al = [_base_band(n, 25.0, obs0 > 0), _base_band(n, 25.0, obs1 > 0)]

    L1 = repel_lateral(S, L0, Al, n_obs, in_race, width=25.0, r_l=1.2)
    # Observed horse h0 stays tightly pinned (< 0.02 render units everywhere)
    assert np.max(np.abs(L1[0] - L0[0])) < 0.02
    # Unobserved horse h1 separates cleanly at the crossing (tick 40) and stays anchored at observed ends
    assert abs(L1[1, 40] - L1[0, 40]) > 0.65
    assert np.max(np.abs(L1[1, :12] - L0[1, :12])) < 0.02
    assert np.max(np.abs(L1[1, 68:] - L0[1, 68:])) < 0.02
    # Smooth C2 detour (no kinks)
    acc = np.abs(np.diff(L1[1], n=2)) / (DT * DT)
    assert np.max(acc) < 3.0


def test_both_observed_close_pass_is_untouched():
    n = 60
    t = np.arange(n) * DT
    S = np.stack([200.0 + 16.0 * t, 200.0 + 16.4 * t - 1.2])
    L0 = np.stack([np.full(n, 4.0), np.full(n, 4.2)])
    n_obs = np.ones((2, n), dtype=float)
    in_race = np.ones((2, n), dtype=bool)
    Al = [_base_band(n, 25.0, np.ones(n, bool)) for _ in range(2)]

    L1 = repel_lateral(S, L0, Al, n_obs, in_race, width=25.0, r_l=1.2)
    # 1 - obs_i * obs_j == 0 everywhere -> bitwise identical to L0
    assert np.array_equal(L1, L0)


def test_both_unobserved_separate_symmetrically():
    n = 80
    t = np.arange(n) * DT
    S = np.stack([200.0 + 16.0 * t, 200.0 + 16.5 * t - 2.0])
    L0 = np.stack([np.full(n, 5.0), np.full(n, 5.05)])
    n_obs = np.zeros((2, n), dtype=float)
    n_obs[:, :10] = 1.0
    n_obs[:, 70:] = 1.0
    in_race = np.ones((2, n), dtype=bool)
    Al = [_base_band(n, 25.0, n_obs[h] > 0) for h in range(2)]

    L1 = repel_lateral(S, L0, Al, n_obs, in_race, width=25.0, r_l=1.2)
    assert abs(L1[1, 40] - L1[0, 40]) > 0.70
    # Approximately symmetric displacement around midpoint
    d0 = L0[0, 40] - L1[0, 40]
    d1 = L1[1, 40] - L0[1, 40]
    assert d0 > 0.25 and d1 > 0.25
    assert abs(d0 - d1) < 0.08


def test_rail_bounds_and_no_free_end_ballooning():
    # Observed horse right on inner rail (L_MIN); unobserved horse crossing it on a long free end
    n = 100
    t = np.arange(n) * DT
    S = np.stack([200.0 + 16.0 * t, 200.0 + 16.5 * t - 2.0])  # crossing at tick 40
    L0 = np.stack([np.full(n, L_MIN), np.full(n, L_MIN + 0.05)])
    obs0 = np.ones(n, dtype=float)
    obs1 = np.zeros(n, dtype=float)
    obs1[:10] = 1.0  # ticks 10..99 completely unobserved free end!
    n_obs = np.stack([obs0, obs1])
    in_race = np.ones((2, n), dtype=bool)
    Al = [_base_band(n, 20.0, obs0 > 0), _base_band(n, 20.0, obs1 > 0)]

    L1 = repel_lateral(S, L0, Al, n_obs, in_race, width=20.0, r_l=1.2)
    assert np.min(L1) >= L_MIN - 1e-12
    assert np.max(L1) <= 20.0 - L_MIN + 1e-12
    # Tether keeps the unobserved free end bounded and decaying back toward L0 (no linear drift)
    assert np.max(np.abs(L1[1] - L0[1])) < 1.3
    assert abs(L1[1, 99] - L0[1, 99]) < 0.5 * abs(L1[1, 40] - L0[1, 40])


def test_well_separated_fast_path_and_clearance_radius():
    n = 50
    t = np.arange(n) * DT
    S = np.stack([200.0 + 16.0 * t, 200.0 + 16.0 * t, 200.0 + 16.0 * t])
    L0 = np.stack([np.full(n, 1.0), np.full(n, 3.0), np.full(n, 5.0)])
    n_obs = np.zeros((3, n), dtype=float)
    in_race = np.ones((3, n), dtype=bool)
    Al = [_base_band(n, 25.0) for _ in range(3)]

    rl = race_clearance_radius(S, L0, in_race)
    assert abs(rl - 1.55) < 1e-6  # 0.78 * 2.0 = 1.56 clamped to 1.55
    L1 = repel_lateral(S, L0, Al, n_obs, in_race, width=25.0, r_l=rl)
    assert np.array_equal(L1, L0)
