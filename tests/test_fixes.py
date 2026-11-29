"""Regression tests for mathematical, solver, exclusivity, and perception fixes."""

from __future__ import annotations

import numpy as np

from hkjc.recon import circles, core, film, finishcam, nbk, rails, start


def test_p_order_second_derivative_matches_finite_difference():
    h = 1e-5
    for d in (-1.0, 0.0, 0.5, 1.5, 3.0):
        _, _, _, h0 = core._p_order(np.array([d]), core.EPS_LIST)
        _, _, gp, _ = core._p_order(np.array([d + h]), core.EPS_LIST)
        _, _, gm, _ = core._p_order(np.array([d - h]), core.EPS_LIST)
        h_num = max((gp[0] - gm[0]) / (2.0 * h), 0.0)
        assert abs(h0[0] - h_num) < 1e-7


def test_solve_s_places_unseen_horse_between_listed_neighbours():
    t = np.arange(10.0, 40.0, 0.1)
    rows, tt, ss, ll, who = [], [], [], [], []
    for f, ti in enumerate(t):
        for h, s0 in ((0, 18.0 * ti + 5.0), (1, 18.0 * ti - 5.0)):
            rows.append([f, 800, 200 + 30 * (2 + h), 20, 20, 0.9])
            tt.append(ti)
            ss.append(s0)
            ll.append(2.0 + h)
            who.append(h)
    rows, tt, ss, ll, who = map(np.array, (rows, tt, ss, ll, who))
    n = len(t)
    pose = dict(
        idx=np.arange(n, dtype=int),
        edges=np.array([[i, i + 1, 1.0] for i in range(n - 1)]),
        kinds=np.array(["seq"] * (n - 1)),
        resid=np.full(n - 1, 0.2),
    )
    ev = core.build_evidence(
        np.array([1, 2, 3]),
        dict(rows=rows, t=tt, s=ss, lat=ll),
        [np.flatnonzero(who == 0), np.flatnonzero(who == 1)],
        pose,
        1000.0,
        True,
        panel_w=1600.0,
    )
    fr = np.unique(rows[:, 0])
    leg = np.c_[fr, np.tile([1, 3, 2, 0, 0, 0, 0, 0], (len(fr), 1))]
    Lr = core.list_rows(leg, lambda f: np.asarray(f, float) * 0.1 + 10.0, np.array([1, 2, 3]))
    m = core.Model(ev, Lr, np.arange(10.0, 40.0, 0.1), 20.0)
    lab = np.array([who[ev.seg == k][0] for k in range(ev.n_seg)])
    st = core.evaluate(m, lab)
    # Unseen horse #3 (col 2) must sit between #1 (545 m) and #2 (535 m) at t=30 s
    assert st.S[1, 200] < st.S[2, 200] < st.S[0, 200]
    assert st.parts["J_list"] < 20.0


def test_refit_sees_fault_chain_deactivation_on_swapped_pair():
    t = np.arange(1.0, 20.0, 0.1)
    rows, tt, ss, ll, who = [], [], [], [], []
    for f, ti in enumerate(t):
        for h, (s0, l0) in enumerate(((100.0 + 16 * ti, 2.0), (96.0 + 16 * ti, 3.5))):
            rows.append([f, 800 - 8 * (s0 - 16 * ti - 90), 200 + 30 * l0, 20, 20, 0.9])
            tt.append(ti)
            ss.append(s0)
            ll.append(l0)
            who.append(h)
    rows, tt, ss, ll, who = map(np.array, (rows, tt, ss, ll, who))
    n = len(t)
    pose = dict(
        idx=np.arange(n, dtype=int),
        edges=np.array([[i, i + 1, 1.0] for i in range(n - 1)]),
        kinds=np.array(["seq"] * (n - 1)),
        resid=np.full(n - 1, 0.2),
    )
    ev = core.build_evidence(
        np.array([1, 2]),
        dict(rows=rows, t=tt, s=ss, lat=ll),
        [np.flatnonzero(who == 0), np.flatnonzero(who == 1)],
        pose,
        1000.0,
        True,
        panel_w=1600.0,
    )
    fr = np.unique(rows[:, 0])
    Lr = core.ListRows(
        fr * 0.1 + 1.0 - core.LAG,
        np.tile([0, 1, -1, -1, -1, -1, -1, -1], (len(fr), 1)),
        np.ones(len(fr), bool),
        np.zeros(len(fr), bool),
    )
    m = core.Model(ev, Lr, np.arange(1.0, 20.0, 0.1), 20.0)
    right = np.array([who[ev.seg == k][0] for k in range(ev.n_seg)])
    wrong = 1 - right
    st_w, st_r = core.evaluate(m, wrong), core.evaluate(m, right)
    exact = st_r.J - st_w.J
    rf = core.Refit(m, st_w, wrong)
    assert exact < -50.0
    assert rf.score_quick(right) < 0.8 * exact
    assert abs(rf.score_p1(right) - exact) < 5.0
    assert abs(rf.score(right, sweeps=True) - exact) < 5.0


def test_numba_hmm_ragged_matches_batch_exact():
    rng = np.random.default_rng(42)
    lens = [1, 5, 20, 100, 3]
    p_in, p_stay = 3e-3, 0.98
    parts = [rng.normal(0.0, 1.5, ln) for ln in lens]
    flat = np.concatenate(parts)
    offs = np.r_[0, np.cumsum(lens)].astype(np.int64)
    tot_lz, post_flat = nbk.hmm_ragged_e1(flat, offs, p_in, p_stay)
    ref_lz = 0.0
    for c, arr in enumerate(parts):
        lz_c, post_c = nbk.hmm_batch(np.zeros((1, len(arr))), arr[None, :], p_in, p_stay)
        ref_lz += float(lz_c[0])
        assert np.allclose(post_flat[offs[c] : offs[c + 1]], post_c[0], atol=1e-13)
    assert abs(tot_lz - ref_lz) < 1e-11


def test_handoff_duplicate_splits_without_clash():
    # Two tracklets of the same horse overlapping by 2 frames within DUP_S / DUP_LAT
    fr = np.array([0, 1, 2, 3, 4, 3, 4, 5, 6, 7, 8, 9])
    t = fr * 0.1
    s = 100.0 + 16.0 * t
    lat = np.full(len(fr), 2.5)
    m0 = np.arange(0, 5)  # shorter piece (5 dets), ends on frames 3, 4
    m1 = np.arange(5, 12)  # longer piece (7 dets), starts on frames 3, 4
    seg, _links = core.segments(t, s, lat, fr, [m0, m1], cam_frames=[])
    # Main part of m0 (frames 0..2) and m1 (frames 3..9) no longer overlap in frames
    s0 = int(seg[0])
    s1 = int(seg[11])
    assert s0 != s1
    assert fr[seg == s0].max() < fr[seg == s1].min()


def test_finish_gaps_prefers_exact_shared_frame():
    # Horse #1 crosses line_x=900 moving left 20 px/frame; non-crosser #2 is read only before line_x,
    # 100 px behind #1 on every shared frame (picking u-1 instead of u==ur would bias gap to 80 px)
    lx, reads = 900.0, []
    for u in range(40):
        x1 = 1500.0 - 20.0 * u
        reads.append((u, u, x1, 300.0, 1, 0.95))
        x2 = x1 + 100.0
        if x2 > 950.0:
            reads.append((u, u, x2, 400.0, 2, 0.95))
    sc = dict(line_x=lx, reads=np.array(reads, float), overhead=True)
    _order, gaps, _u = finishcam.finish_gaps(sc)
    assert abs((gaps[2] - gaps[1]) - 100.0) < 1.0


def test_finishcam_tracks_rejects_static_object_after_median_filter():
    # Static background object read 5 times at x=704.5 plus two isolated far-away misreads:
    # raw ptp(x) > 100, but after running-median filtering only the 0-motion cluster survives -> must reject.
    reads = np.array([
        [10, 10, 1100.0, 347.0, 7, 0.8],
        [146, 146, 704.5, 347.0, 7, 0.9],
        [147, 147, 704.5, 347.0, 7, 0.9],
        [148, 148, 704.5, 347.0, 7, 0.9],
        [149, 149, 704.5, 347.0, 7, 0.9],
        [150, 150, 704.5, 347.0, 7, 0.9],
        [160, 160, 500.0, 347.0, 7, 0.8],
    ], float)
    tr = finishcam.tracks(dict(reads=reads, overhead=False))
    assert 7 not in tr


def test_start_onset_handles_noisy_early_frame_without_blowup():
    G = np.full((80, 4, 6), 0.2)
    G[30:, 1, :] = 0.02  # clean drop at frame 30
    G[22, 1, :] = 0.0  # noisy dip right at bi - w
    f = start.onset(G, 10, 40)
    assert f is not None and 20.0 <= f <= 35.0


def test_film_speed_consistent_rejects_backwards_crossing():
    # 200 m crossed at t=50, 100 m crossed at t=44 (backwards in time!), 50 m crossed at t=59
    got = {200: 50.0, 100: 44.0, 50: 59.0}
    kept = film._speed_consistent(got)
    assert 100 not in kept


def test_rails_ridge_response_does_not_wrap_and_project_handles_k1():
    # Narrow window with a bright edge at column 0: must not wrap into the last column
    L = np.zeros((20, 12), np.float32)
    L[:, 0] = 200.0
    S = np.zeros_like(L)
    V = np.ones_like(L)
    R = rails.ridge_response(L, S, V, half_w=2, ctx=4, along=1)
    assert R[:, -1].max() == 0.0
    # RailFrame.project with tiny rail (k == 1)
    Rpts = np.array([[0.0, 0.0], [10.0, 0.0]])
    rf = rails.RailFrame.from_points(Rpts, inner=1)
    s, lat = rf.project(np.array([[5.0, 2.0]]), s_hint=np.array([0.0]), window=1.0)
    assert len(s) == 1 and np.isfinite(s[0]) and np.isfinite(lat[0])


def test_circles_saturated_disc_returns_centroid():
    import cv2

    panel = np.zeros((160, 160, 3), np.uint8)
    # Blue disc slightly larger than R=25 (r=30 -> flat s==1.0 plateau around (80, 80))
    cv2.circle(panel, (80, 80), 30, (230, 120, 20), -1)
    dets = circles.centres(panel)
    assert len(dets) == 1
    assert abs(dets[0, 0] - 80.0) <= 1.0 and abs(dets[0, 1] - 80.0) <= 1.0


def test_p_horse_suppresses_short_same_frame_duplicate_box():
    # Two boxes on frame 10 within (0.8 m, 0.25 lat): long tracklet (200) vs short duplicate (15)
    rows = np.array([
        [10, 400.0, 250.0, 30.0, 30.0, 0.90],
        [10, 403.0, 251.0, 30.0, 30.0, 0.70],
    ], float)
    s = np.array([500.0, 500.4])
    lat = np.array([4.0, 4.05])
    trk_len = np.array([200, 15])
    ph = core.p_horse(rows, lat, trk_len, panel_h=600.0, silk=True, s=s)
    assert ph[0] == core.P_HORSE0
    assert ph[1] == core.P_GHOST
