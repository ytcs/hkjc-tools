"""Tests for Track 1 surge fixes (warp-in, double-box, standing start, sub-splits) and Track 2 TV cross-feed."""

from __future__ import annotations

import numpy as np

from hkjc.recon import core, tvfeed
from hkjc.recon.core.constants import LIST_RATE, P_DUP, P_GHOST, P_HORSE0, P_LOW_CONF
from hkjc.recon.core.evidence import p_horse, warp_in_mask
from hkjc.recon.core.orders import ListRows, list_chains, statement_weights, statements


def test_warp_in_mask_flags_only_unphysical_turn_on_prefix():
    # Tracklet 0: 0.5 s of 60 m/s sprite fly-in at render start, then steady 18 m/s gallop
    t0 = np.array([11.7, 11.8, 11.9, 12.0, 12.1, 12.2, 12.3, 12.4, 12.5, 12.6])
    s0 = np.array([154.0, 160.0, 166.0, 172.0, 178.0, 184.0, 185.8, 187.6, 189.4, 191.2])
    # Tracklet 1: steady 17 m/s gallop from the start
    t1 = t0.copy()
    s1 = 170.0 + 17.0 * (t1 - t1[0])
    t = np.r_[t0, t1]
    s = np.r_[s0, s1]
    members = [np.arange(len(t0)), len(t0) + np.arange(len(t1))]
    bad = warp_in_mask(t, s, members)
    # First 5 steps (indices 0..4) have v=60 m/s -> indices 0..4 flagged, 5..9 kept; tracklet 1 untouched
    assert bad[:5].all()
    assert not bad[5:len(t0)].any()
    assert not bad[len(t0):].any()


def test_p_horse_suppresses_long_tracklet_double_box():
    # Two overlapping boxes on the same frame from long tracklets (len 300): one conf 0.72, one conf 0.36
    rows = np.array([
        [100, 300.0, 250.0, 40.0, 40.0, 0.72],
        [100, 305.0, 252.0, 40.0, 40.0, 0.36],
        [100, 500.0, 250.0, 40.0, 40.0, 0.42],  # isolated low-conf horse -> P_LOW_CONF
        [100, 700.0, 250.0, 40.0, 40.0, 0.78],  # isolated normal-conf horse -> P_HORSE0
    ])
    lat = np.array([3.0, 3.08, 6.0, 9.0])
    s = np.array([600.0, 600.5, 620.0, 630.0])
    tl = np.array([300, 300, 300, 300])
    ph = p_horse(rows, lat, tl, panel_h=600.0, silk=True, s=s)
    assert ph[0] == P_HORSE0
    assert ph[1] == P_DUP
    assert ph[2] == P_LOW_CONF
    assert ph[3] == P_HORSE0

    # When the loser is short-lived (< GHOST_TRACK), it still gets P_GHOST
    tl_short = np.array([300, 12, 300, 300])
    ph2 = p_horse(rows, lat, tl_short, panel_h=600.0, silk=True, s=s)
    assert ph2[1] == P_GHOST


def test_standing_start_prior_prevents_backwards_overshoot():
    # Minimal model starting at gate t=0 with steep observations at t=12..14s
    horses = np.array([1, 2])
    tg = np.arange(0.0, 16.01, 0.1)
    ev = core.Evidence(
        horses=horses, fr=np.zeros(0, int), t=np.zeros(0), s=np.zeros(0), lat=np.zeros(0),
        p_horse=np.zeros(0), seg=np.zeros(0, int), n_seg=0, links=np.zeros((0, 3)),
        seg_lo=np.zeros(0, int), seg_hi=np.zeros(0, int), chunk=np.zeros(0, int),
        ch_seg=np.zeros(0, int), ch_t=np.zeros(0), ch_s=np.zeros(0), ch_l=np.zeros(0),
        ch_sds=np.zeros(0), ch_sdl=np.zeros(0), ch_scat=np.zeros(0), cam=np.zeros(0, bool),
    )
    Lr = ListRows(np.zeros(0), np.zeros((0, 8), int), np.zeros(0, bool), np.zeros(0, bool))
    model = core.Model(ev, Lr, tg, width=20.0)
    obs = core.Obs(
        h=np.array([0, 0, 0, 0, 1, 1, 1, 1]),
        t=np.array([0.0, 12.0, 13.0, 14.0, 0.0, 12.0, 13.0, 14.0]),
        y=np.array([0.0, 175.0, 198.0, 220.0, 0.0, 190.0, 208.0, 226.0]),
        sd=np.array([0.3, 0.4, 0.4, 0.4, 0.3, 0.4, 0.4, 0.4]),
    )
    Xs, *_ = model.solve_s(obs)
    # Standing start v(0) ~ N(0, 0.5^2): neither horse runs backwards behind the gate
    assert Xs.min() > -0.5


def test_tv_bar_merge_modes_and_mask():
    horses = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    # Build TV bar from t=6..40 s (order 1..8)
    tv_ts = np.arange(6.0, 40.1, 0.5)
    tv_bar = np.column_stack([tv_ts, np.tile(np.arange(1, 9), (len(tv_ts), 1))])
    tv_lr = tvfeed.tv_bar_to_list_rows(tv_bar, horses)
    assert len(tv_lr.tau) == len(tv_ts)
    assert np.allclose(tv_lr.rate, tvfeed.TV_ROW_RATE)

    # Mode 1: disc race (empty render legend) -> uses all TV bar rows
    empty_ren = ListRows(np.zeros(0), np.zeros((0, 8), int), np.zeros(0, bool), np.zeros(0, bool))
    m1, info1 = tvfeed.merge_legend_with_tv(empty_ren, tv_lr, horses)
    assert info1["mode"] == "tv_only_disc" and len(m1.tau) == len(tv_lr.tau)

    # Mode 2: normal silk race (agreeing render legend starting at t=14 s) -> pre-render TV rows + render only
    ren_ts = np.arange(14.0, 50.0, 0.1)
    ren_sl = np.tile(np.arange(8), (len(ren_ts), 1))
    ren_ok = ListRows(ren_ts, ren_sl, np.ones(len(ren_ts), bool), np.zeros(len(ren_ts), bool))
    m2, info2 = tvfeed.merge_legend_with_tv(ren_ok, tv_lr, horses)
    assert info2["mode"] == "tv_prerender_plus_render"
    assert info2["agree"] > 0.99
    assert info2["tv_used"] > 10
    assert m2.tau.min() < 10.0  # pre-render rows prepended
    assert len(m2.tau) == info2["tv_used"] + len(ren_ok.tau)  # zero double-counting on overlap

    # Mode 3: corrupt render legend (reversed order!) -> discard corrupt render legend completely, trust TV bar alone
    ren_bad_sl = np.tile(np.arange(7, -1, -1), (len(ren_ts), 1))
    ren_bad = ListRows(ren_ts, ren_bad_sl, np.ones(len(ren_ts), bool), np.zeros(len(ren_ts), bool))
    m3, info3 = tvfeed.merge_legend_with_tv(ren_bad, tv_lr, horses)
    assert info3["mode"] == "tv_replaces_corrupt_render"
    assert info3["agree"] < 0.1
    assert len(m3.tau) == len(tv_lr.tau)
    assert m3.tau.max() <= tv_lr.tau.max()

    # Mode 3b: moderately corrupt render legend (~0.86 agreement, 4/28 inverted pairs) -> still discarded (< 0.90)
    ren_mod_sl = np.tile(np.array([0, 3, 2, 1, 4, 6, 5, 7]), (len(ren_ts), 1))
    ren_mod = ListRows(ren_ts, ren_mod_sl, np.ones(len(ren_ts), bool), np.zeros(len(ren_ts), bool))
    m3b, info3b = tvfeed.merge_legend_with_tv(ren_mod, tv_lr, horses)
    assert info3b["mode"] == "tv_replaces_corrupt_render"
    assert 0.80 < info3b["agree"] < tvfeed.CORRUPT_AGREE_THR
    assert len(m3b.tau) == len(tv_lr.tau)

    # Mask compliance: keep_fn filters TV bar rows cleanly
    masked_tv = tvfeed.tv_bar_to_list_rows(tv_bar, horses, keep_fn=lambda tau: tau < 15.0)
    assert len(masked_tv.tau) > 0 and (masked_tv.tau < 15.0).all()


def test_statements_and_list_chains_with_external_orders():
    L = ListRows(
        tau=np.array([10.0, 10.5]),
        slots=np.array([[0, 1, 2, 3, -1, -1, -1, -1], [0, 1, 2, 3, -1, -1, -1, -1]]),
        full=np.array([True, True]),
        same=np.array([False, True]),
        rate=np.array([1.0, 1.0]),
    )
    ext = dict(tau=np.array([5.0]), a=np.array([0]), b=np.array([3]), eps=np.array([0.04]), weight=np.array([1.0]))
    St = statements(L, 4, ext_orders=ext)
    assert St.ext.sum() == 1 and (~St.ext).sum() == 6
    # Satisfied order -> near-zero cost; violated external order -> positive cost
    d_ok = np.full(len(St.a), 5.0)
    d_bad = np.where(St.ext, -5.0, 5.0)
    j_ok, pf, om, pw = list_chains(L, St, core.orders._p_order(d_ok, St.eps)[1], 4, d_ok)
    j_bad, *_ = list_chains(L, St, core.orders._p_order(d_bad, St.eps)[1], 4, d_bad)
    assert j_bad > j_ok + 5.0
    wt = statement_weights(St, pf, om, pw)
    assert wt[St.ext][0] == 1.0
    assert np.all(wt[~St.ext] > 0.0) and np.all(wt[~St.ext] <= 1.0)
    # Default LIST_RATE still applies when ListRows.rate is None
    L_def = ListRows(L.tau, L.slots, L.full, L.same)
    St_def = statements(L_def, 4)
    assert np.allclose(St_def.rate, LIST_RATE)


def test_official_retime_corrects_large_200m_bend_lag_preserving_400m():
    from hkjc.recon import calibration as cal
    from hkjc.recon.fusion import Path

    class _FakeInfo:
        distance = 1000.0

        def official_boundaries(self):
            return [800.0, 400.0, 0.0], {1: np.array([13.0, 34.0, 57.0]), 2: np.array([12.5, 33.5, 57.2])}

        def official_subsplits(self):
            # Horse 1 officially crossed 200 m (s=800) at 45.5 s, horse 2 at 45.3 s
            return [600.0, 200.0], {1: np.array([23.5, 45.5]), 2: np.array([23.0, 45.3])}

        def official_finish(self):
            return {1: 57.0, 2: 57.2}

        def official_placing(self):
            return {1: 1, 2: 2}

    t = np.arange(0.0, 60.01, 0.1)
    # Smooth C1 input path with a +0.35 s (~6 m) AVV bend-exit lag at s=800 (crosses s=800 at 45.85 s instead of 45.5 s)
    from scipy.interpolate import PchipInterpolator

    s1 = PchipInterpolator([0.0, 34.0, 45.85, 57.0, 60.0], [0.0, 600.0, 800.0, 1000.0, 1050.0])(t)
    # Horse 2 is already within dead-zone at s=800 (45.32 vs 45.30)
    s2 = PchipInterpolator([0.0, 33.5, 45.32, 57.2, 60.0], [0.0, 600.0, 800.0, 1000.0, 1050.0])(t)
    paths = {
        1: Path(1, t, s1, np.full_like(t, 12.0), np.full_like(t, 0.2), np.full_like(t, 0.2), np.ones_like(t)),
        2: Path(2, t, s2, np.full_like(t, 2.0), np.full_like(t, 0.2), np.full_like(t, 0.2), np.ones_like(t)),
    }
    out, _w = cal.official_retime(paths, _FakeInfo(), tie_step=1e-4)
    # 400 m (s=600) stays bitwise untouched for both horses
    assert abs(float(np.interp(600.0, out[1].s, out[1].t)) - 34.0) < 1e-6
    assert abs(float(np.interp(600.0, out[2].s, out[2].t)) - 33.5) < 1e-6
    # Horse 1's 200 m (s=800) lag reduced from 0.35 s down to dead-zone (~0.04 s)
    t1_200 = float(np.interp(800.0, out[1].s, out[1].t))
    assert abs(t1_200 - 45.5) <= cal.SUB_DEAD_ZONE + 0.01
    # Both finish crossings stay exact
    assert abs(float(np.interp(1000.0, out[1].s, out[1].t)) - 57.0) < 0.01
    assert abs(float(np.interp(1000.0, out[2].s, out[2].t)) - 57.2) < 0.01
    # C1 continuity at 400 m boundary (t=34.0): no velocity kink across tl
    v1 = np.diff(out[1].s) / np.diff(out[1].t)
    tm1 = 0.5 * (out[1].t[:-1] + out[1].t[1:])
    a1 = np.diff(v1) / np.diff(tm1)
    ta1 = 0.5 * (tm1[:-1] + tm1[1:])
    a_at_tl = float(np.max(np.abs(a1[(ta1 >= 33.0) & (ta1 <= 35.0)])))
    assert a_at_tl < 0.5, f"Velocity kink at 400 m boundary: {a_at_tl:.2f} m/s^2"


def test_segments_splits_multi_frame_handoff_duplicate():
    from hkjc.recon.core.evidence import segments

    # Tracklet A (25 frames: 0..24) and Tracklet B (40 frames: 10..49) overlap on 15 frames (10..24)
    # boxing the exact same horse within 0.4 m and 0.1 lanes (e.g. 20250105_ST_9 seg 23/13)
    fr_a = np.arange(0, 25)
    fr_b = np.arange(10, 50)
    fr = np.concatenate([fr_a, fr_b])
    t = fr * 0.1
    s = np.concatenate([100.0 + 1.6 * fr_a, 100.4 + 1.6 * fr_b])
    lat = np.concatenate([np.full(len(fr_a), 2.0), np.full(len(fr_b), 2.1)])
    members = [np.arange(0, len(fr_a)), np.arange(len(fr_a), len(fr))]

    seg, _links = segments(t, s, lat, fr, members, cam_frames=np.array([], int))
    # Tracklet A's non-overlapping prefix (frames 0..9) must not share any frame with Tracklet B's pieces
    seg_a_head = int(seg[0])
    fr_ah = set(fr[seg == seg_a_head].tolist())
    assert fr_ah == set(range(0, 10))
    for k in set(seg[len(fr_a) :].tolist()):
        assert fr_ah.isdisjoint(set(fr[seg == k].tolist()))
    # Every frame 0..49 is covered by mutually disjoint segments that can share one horse
    chosen = [seg_a_head] + sorted(set(seg[len(fr_a) :].tolist()))
    seen = set()
    for k in chosen:
        fk = set(fr[seg == k].tolist())
        assert seen.isdisjoint(fk)
        seen |= fk
    assert seen == set(range(0, 50))
