"""Tests for Track 1 surge fixes (warp-in, double-box, standing start, sub-splits) and Track 2 TV cross-feed."""

from __future__ import annotations

import numpy as np

from hkjc.recon import core, tvfeed
from hkjc.recon.core.constants import LIST_RATE, P_DUP, P_GHOST, P_HORSE0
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
        [100, 500.0, 250.0, 40.0, 40.0, 0.42],  # isolated low-conf horse -> stays P_HORSE0
    ])
    lat = np.array([3.0, 3.08, 6.0])
    s = np.array([600.0, 600.5, 620.0])
    tl = np.array([300, 300, 300])
    ph = p_horse(rows, lat, tl, panel_h=600.0, silk=True, s=s)
    assert ph[0] == P_HORSE0
    assert ph[1] == P_DUP
    assert ph[2] == P_HORSE0

    # When the loser is short-lived (< GHOST_TRACK), it still gets P_GHOST
    tl_short = np.array([300, 12, 300])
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

    # Mode 3: corrupt render legend (reversed order!) -> TV replaces overlapping render, keeps post-TV render
    ren_bad_sl = np.tile(np.arange(7, -1, -1), (len(ren_ts), 1))
    ren_bad = ListRows(ren_ts, ren_bad_sl, np.ones(len(ren_ts), bool), np.zeros(len(ren_ts), bool))
    m3, info3 = tvfeed.merge_legend_with_tv(ren_bad, tv_lr, horses)
    assert info3["mode"] == "tv_replaces_corrupt_render"
    assert info3["agree"] < 0.1
    # Post-TV-bar render rows (> tv_lr.tau.max() + 1.0) are preserved
    assert (m3.tau > tv_lr.tau.max() + 1.0).any()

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
