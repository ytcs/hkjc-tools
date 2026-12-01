"""Fast paths that must give exactly the reference results: seeking decode, render-gate and finish-line fast paths."""

import numpy as np
import pytest


def _h264(path, n=90, gop=20):
    av = pytest.importorskip("av")
    try:
        av.codec.Codec("libx264", "w")
    except Exception:
        pytest.skip("no libx264 encoder")
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (72, 128, 3), np.uint8)
    with av.open(str(path), "w") as c:
        st = c.add_stream("libx264", rate=25)
        st.width, st.height, st.pix_fmt = 128, 72, "yuv420p"
        st.codec_context.gop_size = gop
        st.codec_context.options = {"bf": "2", "keyint_min": str(gop)}
        for k in range(n):
            img = np.roll(base, 3 * k, axis=1)
            for pk in st.encode(av.VideoFrame.from_ndarray(img, format="bgr24")):
                c.mux(pk)
        for pk in st.encode():
            c.mux(pk)


def test_decode_from_matches_the_decode_from_frame_0(tmp_path):
    import av

    from hkjc.recon import video

    p = tmp_path / "v.mp4"
    _h264(p)
    with av.open(str(p)) as c:
        ref = [fr.to_ndarray(format="bgr24") for fr in c.decode(video=0)]
    for start in (0, 1, 19, 20, 21, 47, 60, 89):
        with av.open(str(p)) as c:
            assert start == 0 or video._seek_point(c, c.streams.video[0], start) is not None
        with av.open(str(p)) as c:
            got = list(video.decode_from(c, start))
        assert [i for i, _ in got] == list(range(start, len(ref)))
        assert all(np.array_equal(fr.to_ndarray(format="bgr24"), ref[i]) for i, fr in got)


def test_texture_gate_equals_the_float64_laplacian_variance():
    import cv2

    from hkjc.recon import video

    rng = np.random.default_rng(1)
    for sd in (2.0, 5.0, 6.0, 8.0, 15.0):
        g = np.clip(128 + rng.normal(0, sd, (90, 160)), 0, 255).astype(np.uint8)
        v = float(cv2.Laplacian(g, cv2.CV_64F).var())
        for thr in (240.0, v, np.nextafter(v, 0), np.nextafter(v, np.inf)):  # thresholds at the value itself
            assert video._texture_var_at_least(g, thr) == (v >= thr)


def test_green_fraction_and_legend_top_match_the_numpy_forms():
    import cv2

    from hkjc.recon import video

    rng = np.random.default_rng(2)
    for _ in range(20):
        p = rng.integers(0, 255, (120, 200, 3), np.uint8)
        p[90:100, rng.integers(0, 150) :][:, :40] = (0, 0, 255)  # a vivid legend box low in the panel
        hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
        h, s = hsv[..., 0], hsv[..., 1]
        assert video._green_frac(hsv) == float(((h > 35) & (h < 90) & (s > 60)).mean())
        vivid = (hsv[..., 1] > 110) & (hsv[..., 2] > 110) & ((hsv[..., 0] < 25) | (hsv[..., 0] > 80))
        band = vivid.sum(1).astype(float)
        band[: int(0.65 * p.shape[0])] = 0
        want = int(0.80 * p.shape[0]) if band.max() < 0.05 * p.shape[1] else int(np.where(band > 0.3 * band.max())[0].min())
        assert video.legend_top(p) == want


def test_finish_line_x_matches_the_numpy_form():
    import cv2

    from hkjc.recon import finishcam

    rng = np.random.default_rng(3)
    for k in range(10):
        img = rng.integers(0, 255, (1080, 400, 3), np.uint8)
        img[:, 100 + 20 * k] = 250  # a white column
        hsv = cv2.cvtColor(img[300:1000], cv2.COLOR_BGR2HSV)
        white = ((hsv[..., 1] < 70) & (hsv[..., 2] > 160)).mean(0)
        x = int(np.argmax(white))
        assert finishcam.line_x(img) == (x if white[x] > 0.6 else None)


def test_band_inv_diag_matches_dense_inverse():
    from scipy.linalg import cho_solve_banded, cholesky_banded

    from hkjc.recon import nbk

    rng = np.random.default_rng(7)
    for n in (5, 25, 200):
        # Strictly diagonally dominant SPD bandwidth-2 band
        ab = np.zeros((3, n))
        ab[1, :-1] = rng.uniform(-0.8, 0.8, n - 1)
        ab[2, :-2] = rng.uniform(-0.4, 0.4, n - 2)
        ab[0] = 4.0 + rng.uniform(0.1, 2.0, n)
        c = cholesky_banded(ab, lower=True)
        ref = np.diag(cho_solve_banded((c, True), np.eye(n)))
        got = nbk.band_inv_diag(ab)
        assert np.allclose(got, ref, rtol=1e-12, atol=1e-13)


def test_segment_base_and_list_votes_cache_without_recomputing():
    from unittest import mock

    from hkjc.recon import core
    from hkjc.recon.core import assignment as asgn
    from hkjc.recon.core import evidence as evmod

    t = np.arange(1.0, 10.0, 0.1)
    rows = np.c_[np.arange(len(t)), np.full(len(t), 400.0), np.full(len(t), 200.0),
                 np.full(len(t), 20.0), np.full(len(t), 20.0), np.full(len(t), 0.9)]
    pose = dict(idx=np.arange(len(t), dtype=int),
                edges=np.array([[i, i + 1, 1.0] for i in range(len(t) - 1)]),
                kinds=np.array(["seq"] * (len(t) - 1)),
                resid=np.full(len(t) - 1, 0.2))
    ev = core.build_evidence(np.array([1, 2]), dict(rows=rows, t=t, s=16.0 * t, lat=np.full(len(t), 3.0)),
                             [np.arange(len(t))], pose, 600.0, True, panel_w=960.0)
    with mock.patch.object(evmod.np, "bincount", wraps=np.bincount) as bc:
        b1 = core.segment_base(ev)
        n1 = bc.call_count
        b2 = core.segment_base(ev)
        assert bc.call_count == n1 and b2 is b1
        ev.ch_scat = core.mean_scatter(ev)
        b3 = core.segment_base(ev)
        assert bc.call_count > n1 and b3 is not b1

    fr = np.unique(rows[:, 0])
    leg = np.c_[fr, np.tile([1, 2, 0, 0, 0, 0, 0, 0], (len(fr), 1))]
    Lr = core.list_rows(leg, lambda f: np.asarray(f, float) * 0.1 + 1.0, np.array([1, 2]))
    m = core.Model(ev, Lr, np.arange(1.0, 10.0, 0.1), 20.0)
    with mock.patch.object(asgn.np, "argsort", wraps=np.argsort) as ag:
        v1 = core.list_votes(m, None, None)
        c1 = ag.call_count
        v2 = core.list_votes(m, None, None)
        assert ag.call_count == c1 and np.array_equal(v1, v2)


def test_refit_list_part_uses_precomputed_state_costs():
    from unittest import mock

    from hkjc.recon import core
    from hkjc.recon.core import moves

    t = np.arange(1.0, 10.0, 0.1)
    rows, tt, ss, ll, who = [], [], [], [], []
    for f, ti in enumerate(t):
        for h, s0 in ((0, 100.0 + 16 * ti), (1, 96.0 + 16 * ti)):
            rows.append([f, 400.0, 200.0 + 30 * h, 20.0, 20.0, 0.9])
            tt.append(ti)
            ss.append(s0)
            ll.append(2.0 + h)
            who.append(h)
    rows, tt, ss, ll, who = map(np.array, (rows, tt, ss, ll, who))
    pose = dict(idx=np.arange(len(t), dtype=int),
                edges=np.array([[i, i + 1, 1.0] for i in range(len(t) - 1)]),
                kinds=np.array(["seq"] * (len(t) - 1)),
                resid=np.full(len(t) - 1, 0.2))
    ev = core.build_evidence(np.array([1, 2]), dict(rows=rows, t=tt, s=ss, lat=ll),
                             [np.flatnonzero(who == 0), np.flatnonzero(who == 1)], pose, 600.0, True, panel_w=960.0)
    fr = np.unique(rows[:, 0])
    leg = np.c_[fr, np.tile([1, 2, 0, 0, 0, 0, 0, 0], (len(fr), 1))]
    Lr = core.list_rows(leg, lambda f: np.asarray(f, float) * 0.1 + 1.0, np.array([1, 2]))
    m = core.Model(ev, Lr, np.arange(1.0, 10.0, 0.1), 20.0)
    lab = np.array([who[ev.seg == k][0] for k in range(ev.n_seg)])
    st = core.evaluate(m, lab)
    rf = core.Refit(m, st, lab)
    with mock.patch.object(moves, "_f_order", wraps=moves._f_order) as fo:
        val = rf.list_part(st.S, [0, 1])
        assert fo.call_count == 0
    ref = rf.list_part(st.S.copy(), [0, 1])
    assert abs(val - ref) < 1e-12


def test_start_cell_means_matches_array_split():
    from hkjc.recon import start

    rng = np.random.default_rng(9)
    for h, w in ((270, 480), (135, 241), (100, 103)):
        m = (rng.random((h, w)) > 0.7).astype(np.float32)
        rs, cs = start._split_bounds(h, start.NR), start._split_bounds(w, start.NC)
        got = start._cell_means(m, rs, cs)
        ref = np.array([[b.mean() for b in np.array_split(r, start.NC, axis=1)] for r in np.array_split(m, start.NR, axis=0)])
        assert np.allclose(got, ref, rtol=1e-6, atol=1e-7)


def test_horse_newton_matches_scipy_reference_and_is_duplicate_matches_int16():
    from scipy.linalg import cho_solve_banded, cholesky_banded

    from hkjc.recon import core, nbk, video
    from hkjc.recon.core.orders import _f_order, _p_order
    from hkjc.recon.core.state import _band_add_obs, _band_matvec, _logdet, _quad_band

    rng = np.random.default_rng(11)
    n = 40
    tg = np.arange(0.0, n * 0.1, 0.1)
    ab_base = np.zeros((3, n))
    ab_base[0] = 3.0 + rng.uniform(0.1, 1.0, n)
    ab_base[1, :-1] = rng.uniform(-0.5, 0.5, n - 1)
    ab_base[2, :-2] = rng.uniform(-0.2, 0.2, n - 2)
    r_base = rng.normal(0.0, 2.0, n)
    t_obs = rng.uniform(0.2, 3.6, 15)
    y_obs = 100.0 + 16.0 * t_obs + rng.normal(0.0, 0.4, 15)
    sd_obs = rng.uniform(0.3, 1.5, 15)
    x0 = 100.0 + 16.0 * tg
    m = 30
    k = rng.integers(0, n - 1, m)
    w = rng.uniform(0.0, 1.0, m)
    sg = rng.choice([-1.0, 1.0], m)
    xo = 100.0 + 16.0 * (tg[k] + 0.1 * w) + rng.normal(0.0, 3.0, m)
    wt = rng.uniform(0.1, 1.0, m)
    eps = np.full(m, core.EPS_LIST)

    # Reference Python/SciPy Newton loop
    ab = ab_base.copy()
    r = r_base.copy()
    _band_add_obs(ab, r, tg, t_obs, y_obs, sd_obs)
    cst = float(((y_obs / sd_obs) ** 2).sum())

    def obj_at(x):
        quad = _quad_band(ab, x) - 2.0 * float(r @ x) + cst
        d = sg * (x[k] * (1 - w) + x[k + 1] * w - xo)
        return quad + float((wt * _f_order(d, eps)).sum()), quad, d

    x = x0.copy()
    obj, quad, d = obj_at(x)
    Hb = ab
    for _ in range(core.NEWTON_IT):
        _p, _f, gd, hd = _p_order(d, eps)
        g = 2.0 * (_band_matvec(ab, x) - r)
        g += np.bincount(k, wt * gd * sg * (1 - w), n) + np.bincount(k + 1, wt * gd * sg * w, n)
        cw = 0.5 * wt * hd
        Hb = ab.copy()
        Hb[0] += np.bincount(k, cw * (1 - w) ** 2, n) + np.bincount(k + 1, cw * w * w, n)
        Hb[1] += np.bincount(k, cw * w * (1 - w), n)
        step = cho_solve_banded((cholesky_banded(Hb, lower=True), True), -0.5 * g)
        if float(-g @ step) < 1e-6:
            break
        lam, done = 1.0, False
        while lam > 1e-4:
            o2, q2, d2 = obj_at(x + lam * step)
            if o2 <= obj:
                done = True
                break
            lam *= 0.5
        if not done:
            break
        x, gain = x + lam * step, obj - o2
        obj, quad, d = o2, q2, d2
        if gain < 1e-4:
            break
    J_ref = quad + _logdet(Hb)[0]

    J_got, x_got = nbk.horse_newton(
        ab_base, r_base, float(tg[0]), 0.1, t_obs, y_obs, sd_obs, x0,
        k.astype(np.int64), w, sg, xo, wt, eps, float(core.SIG_AB), int(core.NEWTON_IT),
    )
    assert np.isclose(J_got, J_ref, rtol=1e-11, atol=1e-10)
    assert np.allclose(x_got, x, rtol=1e-11, atol=1e-10)

    a = rng.integers(0, 256, (100, 120, 3), np.uint8)
    b = np.clip(a.astype(np.int16) + rng.integers(-2, 3, a.shape), 0, 255).astype(np.uint8)
    ref_dup = float(np.abs(a[::4, ::4].astype(np.int16) - b[::4, ::4]).mean()) < 3.0
    assert video.is_duplicate(a, b, tol=3.0) == ref_dup
