"""Output contract: frozen list, validity and position flags, uncertainty decomposition, and race quality."""

import numpy as np
import polars as pl

from hkjc.recon import contract


# ------------------------------------------------------------------------------------------- frozen running-order list
def _held(read, t):
    return np.tile(np.asarray(read, int), (len(t), 1))


def test_legend_frozen_marks_a_held_near_cloth_read_only():
    t = np.arange(0.0, 30.0, 0.1)
    live = np.array([(2, 11, 12, 10, 5, 6, 1, 4), (2, 11, 10, 12, 5, 6, 1, 4)] * 150)  # changes every 0.1 s
    S = live.copy()
    w = (t >= 10) & (t < 20)
    S[w] = (2, 1, 3, 4, 5, 6, 7, 8)  # one adjacent swap off cloth order, held 10 s
    S[(t >= 14) & (t < 14.5), 3] = 0  # an unread slot does not break the hold
    m, wins = contract.legend_frozen(S, t, 12)
    assert m.tolist() == w.tolist()
    assert len(wins) == 1 and wins[0]["read"] == [2, 1, 3, 4, 5, 6, 7, 8] and abs(wins[0]["t1"] - t[w][-1]) < 1e-9
    # a strung-out field: a non-cloth read held 30 s is a race reading
    assert not contract.legend_frozen(_held((5, 9, 2, 12, 1, 7, 3, 10), t), t, 12)[0].any()
    # a near-cloth read shorter than the hold, or one interrupted by another full read, is not marked
    S2 = live.copy()
    S2[(t >= 10) & (t < 10 + contract.FROZEN_HOLD - 0.5)] = (1, 2, 3, 4, 5, 6, 7, 8)
    assert not contract.legend_frozen(S2, t, 12)[0].any()
    S3 = _held((2, 1, 3, 4, 5, 6, 7, 8), t)
    S3[::30] = (2, 1, 3, 4, 5, 6, 7, 9)  # another (also near-cloth) full read every 3 s
    assert not contract.legend_frozen(S3, t, 12)[0].any()
    # a small field: a list of < FROZEN_MIN_READ slots is never judged
    assert not contract.legend_frozen(_held((1, 2, 3, 4, 5, 0, 0, 0), t), t, 5)[0].any()
    assert contract.legend_frozen(_held((1, 2, 3, 4, 5, 6, 0, 0), t), t, 6)[0].all()


def _silk_run(tmp_path, read, t_end=10.0):
    """One horse (#1) seen alone from 2 s to ``t_end`` at 10 Hz on the silk render; ``read`` the legend list at every
    frame (one list, or rows x 8)."""
    from types import SimpleNamespace

    D = 1000.0
    t = np.round(np.arange(2.0, t_end, 0.1), 2)
    fr = np.round(t * 30).astype(int)
    rows = np.zeros((len(t), 2), int)
    rows[:, 0] = fr
    members = np.empty(1, dtype=object)
    members[0] = np.arange(len(t))
    np.savez(tmp_path / "tracks.npz", t=t, d=D - (100 + 15 * t), rows=rows, members=members, lat=np.full(len(t), 2.0))
    np.savez(tmp_path / "det_labels.npz", labels=np.ones(len(t), int))
    np.savez(tmp_path / "det_labels_final.npz", labels=np.ones(len(t), int))
    read = np.asarray(read, int)
    leg = np.c_[fr, read if read.ndim == 2 else np.tile(read, (len(t), 1))]
    info = SimpleNamespace(distance=D, runners=tuple(range(1, 13)))
    run = SimpleNamespace(p=lambda n: tmp_path / n, legend_rows=lambda: leg, info=info)
    tg = np.round(np.arange(0.0, t_end + 2.0, 0.1), 2)
    P = pl.DataFrame({"horse_no": 1, "t": tg, "s": 100 + 15 * tg, "lat": 2.0, "sd_s": 0.3})
    return run, P


def test_frozen_list_reads_do_not_confirm_ranks(tmp_path, monkeypatch):
    # a live list that ranks #1 first confirms its stretch; the guard finds nothing to mark
    run, P = _silk_run(tmp_path, (1, 7, 3, 12, 5, 6, 2, 4))
    st, _ = contract.flag_stretches(run, P)
    assert [(s["horse"], s["n_leg_conf"]) for s in st] == [(1, 70)]
    monkeypatch.setattr(contract, "FROZEN_HOLD", np.inf)  # no guard: the same stretches
    assert contract.flag_stretches(run, P)[0] == st
    # a list frozen in cloth order also "ranks" #1 first; with the guard its frames are not reads
    run, P = _silk_run(tmp_path, (1, 2, 3, 4, 5, 6, 7, 8))
    assert [s["n_leg_conf"] for s in contract.flag_stretches(run, P)[0]] == [70]
    monkeypatch.setattr(contract, "FROZEN_HOLD", 5.0)
    assert contract.flag_stretches(run, P)[0] == []
    assert contract.frozen_windows(run)[0]["read"] == [1, 2, 3, 4, 5, 6, 7, 8]


def test_no_stretch_spans_a_frozen_window(tmp_path, monkeypatch):
    # a live list confirms #1 from 2 to 30 s except where it freezes in cloth order (10-20 s). Without the guard one
    # stretch runs through the window; with it the sides stand alone, and the 1.4 s after the window is too short
    t = np.round(np.arange(2.0, 30.0, 0.1), 2)
    reads = np.tile((1, 7, 3, 12, 5, 6, 2, 4), (len(t), 1))
    reads[(t >= 10) & (t < 20)] = (1, 2, 3, 4, 5, 6, 7, 8)
    keep = (t < 21.5) | (t > 26.0)  # #1 unseen at 21.5-26.0 s
    run, P = _silk_run(tmp_path, reads, t_end=30.0)
    T = dict(np.load(tmp_path / "tracks.npz", allow_pickle=True))
    members = np.empty(1, dtype=object)
    members[0] = np.arange(int(keep.sum()))
    np.savez(tmp_path / "tracks.npz", t=T["t"][keep], d=T["d"][keep], rows=T["rows"][keep], members=members,
             lat=T["lat"][keep])
    for f in ("det_labels.npz", "det_labels_final.npz"):
        np.savez(tmp_path / f, labels=np.ones(int(keep.sum()), int))
    monkeypatch.setattr(contract, "FROZEN_HOLD", np.inf)
    assert [(s["t0"], s["t1"]) for s in contract.flag_stretches(run, P)[0]] == [(3.0, 21.4), (26.1, 29.9)]
    monkeypatch.setattr(contract, "FROZEN_HOLD", 5.0)
    assert [(s["t0"], s["t1"]) for s in contract.flag_stretches(run, P)[0]] == [(3.0, 9.9), (26.1, 29.9)]


# -------------------------------------------------------------------------------------------------- position flag
def _pos_case(withheld=None):
    from types import SimpleNamespace

    D, v = 1200.0, 16.0
    bnd = [800.0, 400.0, 0.0]
    off = {1: 0.0, 2: 0.5, 3: 1.0, 4: 1.5}  # official time behind horse 1 at every boundary (s)
    cum = {h: np.array([(D - b) / v + o for b in bnd]) for h, o in off.items()}
    if withheld is not None:
        for c in cum.values():
            c[withheld] = np.nan
    info = SimpleNamespace(distance=D, official_boundaries=lambda: (bnd, cum))
    tg = np.round(np.arange(0.0, 80.0, 0.1), 2)
    vid_shift = {1: 0.0, 2: 0.0, 3: 0.0, 4: 3.0}  # horse 4's video-only path runs 3 m ahead of its official position
    P = pl.concat([pl.DataFrame({"horse_no": h, "t": tg, "s": np.maximum(v * (tg - o), 0.0), "sd_s": 0.4})
                   for h, o in off.items()])
    Pv = pl.concat([pl.DataFrame({"horse_no": h, "t": tg, "s": np.maximum(v * (tg - o), 0.0) + vid_shift[h]})
                    for h, o in off.items()])
    dets = {h: tg[(tg > 5) & ~((h == 2) & (tg > 49.8) & (tg < 60))] for h in off}  # horse 2 unseen at 49.9-59.9 s
    return SimpleNamespace(info=info), P, Pv, dets


def test_position_crossings_check_identity_field_relative():
    run, P, Pv, dets = _pos_case()
    cr = contract.position_crossings(run, P, Pv, dets)
    assert len(cr) == 12 and all(c["firm"] for c in cr)
    by = {(c["horse"], c["j"]): c for c in cr}
    # the boundary median (three horses at 0, one at -3 m) is removed: horses 1-3 sit at 0; horse 4 is 3 m ahead of its
    # official position, i.e. early: r_v = -3 m (late / behind is +)
    assert all(abs(by[(h, j)]["r_v"]) < 1e-6 and by[(h, j)]["pass"] for h in (1, 3) for j in range(3))
    assert all(abs(by[(4, j)]["r_v"] + 3.0) < 1e-6 and not by[(4, j)]["pass"] for j in range(3))
    # horse 2 is not observed at its 400 m to go crossing (50.5 s; nearest detection 49.8 s)
    assert not by[(2, 1)]["observed"] and by[(2, 1)]["id_ok"] and not by[(2, 1)]["pass"]
    # a withheld boundary is not seen
    run, P, Pv, dets = _pos_case(withheld=1)
    assert {c["j"] for c in contract.position_crossings(run, P, Pv, dets)} == {0, 2}


def test_node_pos_ok_reads_the_node_and_the_bounding_boundaries():
    run, P, Pv, dets = _pos_case()
    cr = contract.position_crossings(run, P, Pv, dets)
    for c in cr:  # horse 1 fails the identity check at the last boundary (the line) only
        if c["horse"] == 1 and c["j"] == 2:
            c["id_ok"] = False
    pos = contract.node_pos_ok(cr, P, dets)
    t, s, h = P["t"].to_numpy(), P["s"].to_numpy(), P["horse_no"].to_numpy()
    seen, unseen = t > 5.0, t < 4.5  # first detection 5.1 s
    # horse 3: observed and firm from 5 s on, identity good at every boundary
    assert pos[(h == 3) & seen].all() and not pos[(h == 3) & unseen].any()
    # horse 4: identity fails everywhere -> never pos_ok
    assert not pos[h == 4].any()
    # horse 1: pos_ok up to the 400 m to go boundary; between it and the line, and beyond the line, the line's check fails
    m1 = (h == 1) & seen
    assert (pos[m1] == (s[m1] < 800.0)).all()
    # horse 2: not observed at 50-60 s -> not pos_ok there, though its boundaries' identity checks hold
    m2 = h == 2
    assert not pos[m2 & (t > 50.6) & (t < 59.4)].any() and pos[m2 & (t > 20) & (t < 49)].all()



def test_axis_core_var_is_pinned_at_anchors_and_grows_away_from_them():
    from hkjc.recon import contract as ct

    a = [400.0, 800.0, 1200.0]
    v = ct.axis_core_var([400.0, 500.0, 600.0, 1300.0, 1600.0], a)
    assert abs(v[0]) < 1e-9 and 0 < v[1] < v[2] and 0 < v[3] < v[4] < ct.AXIS_S2
    assert np.isnan(ct.axis_core_var([500.0], [])).all()
    mix = 1 - ct.AXIS_PI + ct.AXIS_PI * ct.AXIS_K ** 2
    assert np.allclose(ct.axis_var([600.0], a), ct.axis_core_var([600.0], a) * mix)


def test_uncertainty_columns_add_in_quadrature_and_the_gap_grows_with_time_since_the_last_label():
    from hkjc.recon import contract as ct

    t = np.array([10.0, 11.0, 14.0, 20.0])
    s = 15.0 * t
    out = ct.uncertainty_columns(s, t, np.full(4, 0.2), [150.0, 300.0], "silk", np.array([10.0, 11.0]))
    assert np.allclose(ct.gap_dt(t, [10.0, 11.0]), [0.0, 0.0, 3.0, 9.0])
    v = ct.GAP_SA ** 2 * np.array([0.0, 0.0, 27.0, 729.0]) / 3
    assert np.allclose(out["sd_s_gap"] ** 2, v / (1 + v / ct.GAP_CAP ** 2))
    assert np.allclose(out["sd_s_ident"], 0.0)
    assert np.allclose(out["sd_s_rel"] ** 2, 0.04 + ct.HORSE_VAR["silk"] + out["sd_s_gap"] ** 2)
    assert np.all(np.diff(out["sd_s_gap"]) >= 0) and ct.gap_var([1e4])[0] < ct.GAP_CAP ** 2
    idn = ct.uncertainty_columns(s, t, np.full(4, 0.2), [150.0, 300.0], "silk", np.array([10.0, 11.0]), np.full(4, 0.5))
    assert np.allclose(idn["sd_s_rel"] ** 2, out["sd_s_rel"] ** 2 + 0.5)
    assert np.allclose(out["sd_s_total"] ** 2, out["sd_s_rel"] ** 2 + out["sd_s_axis"] ** 2)
    # 0 labelled detections -> gap saturates at GAP_CAP (finite sd_s_rel and sd_s_total), while NaN dt stays NaN
    no_det = ct.uncertainty_columns(s, t, np.full(4, 0.2), [150.0], "circle", np.zeros(0))
    assert np.allclose(no_det["sd_s_gap"], ct.GAP_CAP)
    assert np.isfinite(no_det["sd_s_rel"]).all() and np.isfinite(no_det["sd_s_total"]).all()
    assert np.isnan(ct.gap_var([np.nan])[0])


def test_ident_var_is_eps_times_the_mean_squared_offset_to_the_two_nearest_neighbours_across_within_the_lane():
    import polars as pl

    from hkjc.recon import contract as ct

    t = np.array([1.0, 2.0])
    rows = [(1, 100.0, 0.0), (2, 103.0, 1.0), (3, 96.0, 0.5), (4, 101.0, 9.0)]  # 4 is beyond IDENT_DLAT across
    P = pl.DataFrame({"horse_no": np.repeat([r[0] for r in rows], 2), "t": np.tile(t, 4),
                      "s": np.repeat([r[1] for r in rows], 2), "lat": np.repeat([r[2] for r in rows], 2)})
    v = ct.ident_var(P)
    assert np.allclose(v[1][1], ct.IDENT_EPS * (9.0 + 16.0) / 2)
    assert np.allclose(v[4][1], 0.0)  # no neighbour within the lane
    assert np.allclose(v[2][1], ct.IDENT_EPS * (9.0 + 49.0) / 2)


# ------------------------------------------------------------------------------------------------ lateral-metre error
def test_lat_m_err_is_provisional_sha_tin_bend_and_home_only_and_adds_in_quadrature():
    from hkjc.data import Mask, MaskedRace, RaceInfo, Runner
    from hkjc.recon import contract as ct
    from hkjc.recon.pipeline import RaceRun

    assert ct.LAT_M_ERR == {("ST", "bend"): (0.98 / 1.645, 0.25), ("ST", "home"): (0.95 / 1.645, 0.0)}
    seg = np.array(["start", "straight", "bend", "home", "bend", ""])
    sd = np.array([0.03, 0.03, 0.04, 0.05, np.nan, np.nan])  # lat_m undefined at the last two nodes
    dev = np.array([3.0, 2.0, 4.0, 1.5, 2.0, 2.0])
    x = np.array([900.0, 700.0, 200.0, -100.0, 200.0, 0.0])
    e = ct.lat_m_err("ST", seg, sd, dev, x)
    hb, hh = 0.98 / 1.645, 0.95 / 1.645
    assert round(hb, 2) == 0.60 and round(hh, 2) == 0.58
    assert np.allclose(e["sd_lat_m_horse"][2:4], [hb, hh]) and np.allclose(e["sd_lat_m_node"][2:4], [0.25, 0.0])
    assert np.allclose(e["sd_lat_m_total"][2:4] ** 2, sd[2:4] ** 2 + e["sd_lat_m_horse"][2:4] ** 2
                       + e["sd_lat_m_node"][2:4] ** 2 + e["sd_lat_m_scale"][2:4] ** 2)
    for k in ("sd_lat_m_horse", "sd_lat_m_node", "sd_lat_m_total"):  # start / straight: no value; NaN where lat_m is NaN
        assert np.isnan(e[k][[0, 1, 4, 5]]).all()
    # the race-level scale is defined wherever lat_m is, at every venue
    assert np.allclose(e["sd_lat_m_scale"][:4], [0.15 * 3.0, 0.15 * 2.0, (0.11 + 0.15 * 0.5) * 4.0, 0.11 * 1.5])
    assert np.isnan(e["sd_lat_m_scale"][4:]).all()
    eh = ct.lat_m_err("HV", seg, sd, dev, x)
    assert np.isnan(eh["sd_lat_m_total"]).all() and np.allclose(eh["sd_lat_m_scale"][:4], e["sd_lat_m_scale"][:4])
    # segments as the pipeline derives them (ST disc, home straight 430 m): start, straight, bend, home, past the post
    info = RaceInfo("20260913", "ST", 1, 1200.0, "B", "turf", "GOOD", "Class 4", (Runner(1, "H1", "X001", 1),),
                    pl.DataFrame(), pl.DataFrame())
    run = RaceRun.__new__(RaceRun)
    run.info = MaskedRace(info, Mask())
    s2 = run.lat_m_segment(np.array([1100.0, 1000.0, 700.0, 200.0, -0.1]), np.array([12.0, 20.0, 40.0, 62.0, 71.0]), 11.0)
    assert s2.tolist() == ["start", "straight", "bend", "home", ""]
    e2 = ct.lat_m_err("ST", s2, np.full(5, 0.03), np.full(5, 2.0), np.zeros(5))
    assert np.isfinite(e2["sd_lat_m_total"]).tolist() == [False, False, True, True, False]


def test_describe_lists_the_provisional_lat_m_err_values():
    from hkjc.recon import contract as ct

    d = ct.describe([])["lat_m_err"]
    assert d["sd_m"] == {"ST bend": {"horse": 0.98 / 1.645, "node": 0.25}, "ST home": {"horse": 0.95 / 1.645, "node": 0.0}}
    assert "provisional" in d["status"]
    rs = d["race_scale"]
    assert rs["sigma_start_straight"] == 0.15 and rs["sigma_ramp_x_m"] == [[0.0, 0.11], [400.0, 0.26]]
    assert "one per race x segment" in rs["form"]


def test_lat_m_scale_sd_ramps_between_home_and_far_and_is_flat_on_straights():
    from hkjc.recon import contract as ct

    seg = np.array(["home", "home", "bend", "bend", "bend", "straight", "start", ""])
    x = np.array([-300.0, 0.0, 100.0, 400.0, 900.0, 1200.0, 1500.0, 0.0])
    s = ct.lat_m_scale_sd(seg, x)
    assert np.allclose(s[:7], [0.11, 0.11, 0.11 + 0.15 * 0.25, 0.26, 0.26, 0.15, 0.15]) and np.isnan(s[7])
    assert s[3] == 0.26 and s[0] == 0.11  # the end values exactly


def test_describe_reports_finite_horse_ou_tau_and_quality():
    q = contract.recon_quality([1, 2, 1, 2], [0, 0, 1, 1], [{"pass": True}, {"pass": True}])
    assert q["recon_ok"] is True and q["clash_frames"] == 0 and q["flags"] == []
    d = contract.describe([], quality=q)
    assert d["uncertainty"]["horse"]["tau_s"] == contract.HORSE_TAU_S
    assert d["quality"]["recon_ok"] is True


def test_recon_quality_flags_clashes_high_clutter_and_low_boundary_pass():
    # Per-frame exclusivity clash (horse 1 appears twice on frame 5)
    q_clash = contract.recon_quality([1, 1, 2], [5, 5, 5])
    assert q_clash["recon_ok"] is False and q_clash["clash_frames"] == 1
    assert any(f.startswith("exclusivity_clash:") for f in q_clash["flags"])
    # High clutter (> 5%)
    q_clut = contract.recon_quality([0, 0, 1, 2, 3], [0, 1, 2, 3, 4])
    assert q_clut["recon_ok"] is False
    assert any(f.startswith("high_clutter:") for f in q_clut["flags"])
    # Low boundary pass (< 50%)
    q_bnd = contract.recon_quality([1, 2], [0, 1], [{"pass": False}, {"pass": False}, {"pass": True}])
    assert q_bnd["recon_ok"] is False
    assert any(f.startswith("low_boundary_pass:") for f in q_bnd["flags"])


def test_far_unobs_flags_long_unobserved_stretches_far_behind_only():
    """far_unobs: continuous run >= FAR_MIN_S outside POS_WIN while >= FAR_BEHIND_M behind the leader (capped at the
    finish line once the leader crosses) and d > 0; shoulders within POS_WIN, short runs, close horses, and pre-render
    nodes are not flagged."""
    import polars as pl

    from hkjc.recon import contract as ct

    t = np.round(np.arange(0.0, 80.0, 0.1), 1)
    dist = 1000.0
    lead_s = 17.0 * t  # leader finishes at ~58.8 s
    rows = []
    for h, gap in ((1, 0.0), (2, 10.0), (3, 40.0), (4, 300.0)):
        s = lead_s - gap
        n = np.ones(len(t), int)
        n[t < 5.0] = 0  # before the first render observation
        if h == 3:
            n[(t >= 20.0) & (t < 30.0)] = 0  # 10 s gap (strictly outside POS_WIN: 20.5..29.4), 40 m behind: flagged
            n[(t >= 40.0) & (t < 42.0)] = 0  # 2 s: too short
        if h == 2:
            n[(t >= 20.0) & (t < 30.0)] = 0  # 10 s unobserved but 10 m behind: not far
        if h == 4:
            n[:] = 0  # never seen, trails leader well past leader finish (58.8 s) until finishing at ~76.5 s
        rows.append(pl.DataFrame({"horse_no": h, "t": t, "s": s, "d": dist - s, "n_obs": n}))
    P = pl.concat(rows)
    far = ct.far_unobserved(P)
    h3 = P["horse_no"].to_numpy() == 3
    h4 = P["horse_no"].to_numpy() == 4
    tt = P["t"].to_numpy()
    dd = P["d"].to_numpy()
    # Inside 20..30 gap: shoulders within POS_WIN (0.5 s) of 19.9 and 30.0 are observed (not far_unobs); interior is
    assert far[h3 & (tt >= 20.5) & (tt <= 29.4)].all()
    assert not far[h3 & (tt >= 20.0) & (tt <= 20.4)].any()
    assert not far[h3 & (tt >= 29.5) & (tt <= 29.9)].any()
    assert not far[h3 & (tt >= 40.0) & (tt < 42.0)].any()
    assert not far[P["horse_no"].to_numpy() == 2].any()
    assert not far[tt < 5.0].any()
    # Tailed-off horse #4 stays far_unobs AFTER leader finishes (t > 58.8 s) while d >= FAR_BEHIND_M, then clears
    assert far[h4 & (tt >= 60.0) & (dd >= ct.FAR_BEHIND_M)].all()
    assert not far[h4 & (dd <= 0.0)].any()
    summ = ct.far_summary(P, far)
    assert set(summ["far_unobs_s"]) == {3, 4} and abs(summ["far_unobs_s"][3] - 9.0) < 0.2
