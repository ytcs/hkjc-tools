"""Tests for hkjc.model.rating_filter (L1+L4 state-space filter, quadrature pricing, L5 eval)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hkjc.model import rating_filter as rf


def _make_synthetic_dataset(n_races: int = 24, n_max: int = 8, seed: int = 42) -> dict:
    """Build a small self-contained synthetic dataset exercising all R4 + R5 code paths."""
    rng = np.random.default_rng(seed)
    n_h, n_j, n_t = 30, 8, 6
    m_max = 4

    hidx = np.full((n_races, n_max), n_h, dtype=np.int32)
    jidx = np.full((n_races, n_max), n_j, dtype=np.int32)
    tidx = np.full((n_races, n_max), n_t, dtype=np.int32)
    pres = np.zeros((n_races, n_max), dtype=bool)
    fin = np.zeros((n_races, n_max), dtype=bool)
    cens = np.zeros((n_races, n_max), dtype=bool)
    first = np.zeros((n_races, n_max), dtype=bool)
    cohort = np.zeros((n_races, n_max), dtype=bool)
    hastv = np.zeros((n_races, n_max), dtype=bool)
    hgrp = np.zeros((n_races, n_max), dtype=np.int32)
    k_arr = np.zeros((n_races, n_max), dtype=np.int32)
    kexact = np.full((n_races, n_max), -1, dtype=np.int32)
    mates = np.full((n_races, n_max, m_max), n_h, dtype=np.int32)
    nmates = np.zeros((n_races, n_max), dtype=np.int32)

    o = np.zeros((n_races, n_max), dtype=np.float64)
    wc = np.zeros((n_races, n_max), dtype=np.float64)
    dc = np.zeros((n_races, n_max), dtype=np.float64)
    new = np.zeros((n_races, n_max), dtype=np.float64)
    lay = np.zeros((n_races, n_max), dtype=np.float64)
    tvz = np.zeros((n_races, n_max), dtype=np.float64)
    bwc = np.zeros((n_races, n_max), dtype=np.float64)
    dlog = np.zeros((n_races, n_max), dtype=np.float64)
    rtgc = np.zeros((n_races, n_max), dtype=np.float64)
    unr = np.zeros((n_races, n_max), dtype=np.float64)
    drt = np.zeros((n_races, n_max), dtype=np.float64)
    is_pp = np.zeros((n_races, n_max), dtype=np.float64)
    is_eu = np.zeros((n_races, n_max), dtype=np.float64)
    is_nz = np.zeros((n_races, n_max), dtype=np.float64)
    age_c = np.zeros((n_races, n_max), dtype=np.float64)
    pg_neg = np.zeros((n_races, n_max), dtype=np.float64)
    pg_pos = np.zeros((n_races, n_max), dtype=np.float64)
    is_new_peak = np.zeros((n_races, n_max), dtype=np.float64)
    win = np.zeros((n_races, n_max), dtype=np.float64)
    pmkt = np.zeros((n_races, n_max), dtype=np.float64)

    cls = rng.integers(0, 8, size=n_races, dtype=np.int32)
    dgrp = rng.integers(0, 6, size=n_races, dtype=np.int32)
    going = rng.integers(0, 4, size=n_races, dtype=np.int32)
    nfield = np.zeros(n_races, dtype=np.int32)
    othr = np.full(n_races, -3.5, dtype=np.float64)
    window = np.where(np.arange(n_races) < 6, 0, np.where(np.arange(n_races) < 18, 1, 2)).astype(
        np.int32
    )
    dates = np.array([f"202401{r + 1:02d}" for r in range(n_races)])

    seen_counts = np.zeros(n_h, dtype=np.int32)
    horse_coh = np.arange(n_h) < 18
    horse_pp = rng.random(n_h) < 0.4
    horse_eu = rng.random(n_h) < 0.2
    horse_nz = (~horse_eu) & (rng.random(n_h) < 0.3)

    for r in range(n_races):
        n = int(rng.integers(5, n_max + 1))
        nfield[r] = n
        hs = rng.choice(n_h, size=n, replace=False)
        js = rng.choice(n_j, size=n, replace=False)
        ts = rng.integers(0, n_t, size=n)
        hidx[r, :n] = hs
        jidx[r, :n] = js
        tidx[r, :n] = ts
        pres[r, :n] = True
        fin[r, :n] = True
        if r % 5 == 2:
            fin[r, n - 1] = False  # non-finisher

        obs = rng.normal(0.0, 1.3, size=n)
        obs -= np.median(obs)
        o[r, :n] = obs
        cens[r, :n] = fin[r, :n] & (obs < othr[r])

        w_raw = rng.normal(0.0, 5.0, size=n)
        wc[r, :n] = w_raw - w_raw.mean()
        d_raw = np.arange(n, dtype=np.float64)
        dc[r, :n] = d_raw - d_raw.mean()
        rtg_raw = rng.normal(0.0, 0.8, size=n)
        rtgc[r, :n] = rtg_raw - rtg_raw.mean()
        drt[r, :n] = rng.normal(0.0, 0.3, size=n)
        bwc[r, :n] = rng.normal(0.0, 8.0, size=n)
        dlog[r, :n] = rng.normal(0.0, 0.15, size=n)
        age_c[r, :n] = rng.uniform(-1.0, 3.0, size=n)
        pg_raw = rng.normal(-0.5, 0.8, size=n)
        pg_neg[r, :n] = np.minimum(pg_raw, 0.0)
        pg_pos[r, :n] = np.maximum(pg_raw, 0.0)
        is_new_peak[r, :n] = (pg_raw > 0.0).astype(np.float64)

        w_idx = int(np.argmax(np.where(fin[r, :n], obs, -1e9)))
        win[r, w_idx] = 1.0
        logits = rng.normal(0.0, 0.6, size=n)
        p_raw = np.exp(logits - logits.max())
        pmkt[r, :n] = p_raw / p_raw.sum()

        for j in range(n):
            hid = int(hs[j])
            k_cur = int(seen_counts[hid])
            k_arr[r, j] = k_cur
            first[r, j] = k_cur == 0
            cohort[r, j] = bool(horse_coh[hid])
            hgrp[r, j] = 0 if horse_coh[hid] else (1 if hid < 26 else 2)
            kexact[r, j] = k_cur if horse_coh[hid] else (k_cur if k_cur >= 6 else -1)
            new[r, j] = float(horse_coh[hid] and k_cur <= 2)
            lay[r, j] = float(k_cur > 0 and rng.random() < 0.2)
            is_pp[r, j] = float(horse_pp[hid])
            is_eu[r, j] = float(horse_eu[hid])
            is_nz[r, j] = float(horse_nz[hid])
            if k_cur == 0 and horse_coh[hid]:
                hastv[r, j] = rng.random() < 0.7
                tvz[r, j] = rng.normal(0.0, 1.0)
                raced_ids = np.where(seen_counts > 0)[0]
                if len(raced_ids) >= 2:
                    m_pick = rng.choice(raced_ids, size=min(3, len(raced_ids)), replace=False)
                    nmates[r, j] = len(m_pick)
                    mates[r, j, : len(m_pick)] = m_pick
            seen_counts[hid] += 1

    return {
        "H": n_h,
        "J": n_j,
        "T": n_t,
        "R": n_races,
        "hidx": hidx,
        "jidx": jidx,
        "tidx": tidx,
        "pres": pres,
        "fin": fin,
        "cens": cens,
        "first": first,
        "cohort": cohort,
        "hastv": hastv,
        "hgrp": hgrp,
        "k": k_arr,
        "kexact": kexact,
        "mates": mates,
        "nmates": nmates,
        "o": o,
        "wc": wc,
        "dc": dc,
        "new": new,
        "lay": lay,
        "tvz": tvz,
        "bwc": bwc,
        "dlog": dlog,
        "rtgc": rtgc,
        "unr": unr,
        "drt": drt,
        "is_pp": is_pp,
        "is_eu": is_eu,
        "is_nz": is_nz,
        "age_c": age_c,
        "pg_neg": pg_neg,
        "pg_pos": pg_pos,
        "is_new_peak": is_new_peak,
        "cls": cls,
        "cls_hi": np.isin(cls, [0, 1, 2]),
        "cls_lo": np.isin(cls, [5, 6]),
        "dgrp": dgrp,
        "going": going,
        "nfield": nfield,
        "othr": othr,
        "window": window,
        "date": dates,
        "win": win,
        "pmkt": pmkt,
    }


def _sample_r5_theta(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    th = np.zeros(rf.N_R5_PARAMS, dtype=np.float64)
    base_vals = {
        "logQ": -2.3,
        "logQnew": -1.8,
        "d": 0.12,
        "logP0_deb": 0.5,
        "logP0_old": 0.2,
        "logP0_vis": 0.1,
        "a_Group": 2.0,
        "a_C1": 1.4,
        "a_C2": 1.0,
        "a_C3": 0.5,
        "a_C5": -0.9,
        "a_Griffin": -0.5,
        "a_4YO": 0.1,
        "b_wt": -0.04,
        "log_n0": 0.4,
        "logit_lam": 0.7,
        "b_tv": 0.5,
        "b_s": 0.15,
        "b_miss": -0.05,
        "lpi0": -1.3,
        "delta": 2.8,
        "log_kappa": 1.0,
        "log_sn": -0.05,
        "b_new": 0.0,
        "b_lay": 0.0,
        "rho": 0.1,
        "dd2": -0.05,
        "dd3": -0.08,
        "logQe_off": 0.2,
        "logQJ": -5.5,
        "logP0J": -3.5,
        "logQT": -5.0,
        "logP0T": -3.2,
        "g_gy": 0.08,
        "g_ys": 0.25,
        "g_awt": 0.2,
        "g_f": -0.02,
        "g_hi": -0.1,
        "g_lo": 0.05,
        "b_bw": -0.005,
        "b_dl": -0.4,
        "b_r": 0.1,
        "b_rm": -0.1,
        "b_dr": 0.15,
        "b_r0": 0.4,
    }
    for k, v in base_vals.items():
        th[rf.PARAM_IDX[k]] = v
    for g in range(6):
        th[rf.PARAM_IDX[f"b_dr{g}"]] = rng.normal(-0.04, 0.03)
    for name in rf.R5_EXTRA_NAMES:
        th[rf.PARAM_IDX[name]] = float(rng.uniform(-0.25, 0.25))
    return th


def test_numpy_vs_jax_exact_agreement():
    """Pure-NumPy and JAX filters agree to machine precision with all R5 terms active."""
    data = _make_synthetic_dataset(n_races=24, n_max=8, seed=11)
    theta = _sample_r5_theta(seed=13)

    ll_np, out_np = rf.run_filter_numpy(data, theta, score_windows=(1,), return_outputs=True)
    ll_jx, out_jx = rf.run_filter_jax(data, theta, score_windows=(1,), return_outputs=True)

    assert np.isfinite(ll_np)
    assert abs(ll_np - ll_jx) < 1e-10
    for key in ("mu", "m", "P", "Ph", "pi", "resp", "gain", "pit", "Fthr", "ll", "fr", "fh"):
        max_diff = float(np.max(np.abs(out_np[key] - out_jx[key])))
        assert max_diff < 1e-10, f"Mismatch on {key}: {max_diff}"


def test_jax_jacfwd_vs_finite_difference_gradients():
    """Forward-mode AD matches central finite differences on both R4 and R5 parameters."""
    data = _make_synthetic_dataset(n_races=20, n_max=8, seed=17)
    theta = _sample_r5_theta(seed=19)
    check_names = [
        "logQ",
        "logQnew",
        "d",
        "logP0_deb",
        "b_wt",
        "lpi0",
        "delta",
        "log_kappa",
        "log_sn",
        "logQJ",
        "logP0J",
        "logQT",
        "logP0T",
        "g_gy",
        "b_r",
        "b_r0",
        "a_deb",
        "a_pp_deb",
        "log_p0_pp_off",
        "b_r0_deb",
        "b_pp",
        "b_eu",
        "b_nz",
        "b_age",
        "b_pg_neg",
        "b_pg_pos",
        "b_pi_peak",
        "g_exp0",
        "g_exp1",
        "g_exp2",
        "g_pp_deb",
        "b_pi_exp0",
        "b_pi_exp1",
        "b_pi_exp2",
    ]
    chk = rf.check_gradients_fd(data, theta, check_names, score_windows=(1,), eps=1e-5)
    assert chk["max_rel_err"] < 1e-5, (
        f"Gradient check failed: max_rel_err={chk['max_rel_err']:.2e}\n"
        + "\n".join(
            f"  {n}: ad={a:+.6f} fd={f:+.6f} rel={e:.2e}"
            for n, a, f, e in zip(
                chk["names"], chk["grad_ad"], chk["grad_fd"], chk["rel_err"]
            )
            if e > 1e-5
        )
    )


def test_l4_quadrature_and_newton_inversion():
    """L4 quadrature sums to 1 (and 3 for top-3), matches MC, and Newton inverts < 1e-5."""
    rng = np.random.default_rng(123)
    for n in (6, 12, 14):
        m = rng.normal(0.0, 1.2, size=n)
        p_var = rng.uniform(0.1, 2.0, size=n)
        pi = rng.uniform(0.08, 0.45, size=n)
        delta = rng.uniform(2.0, 3.8, size=n)
        kappa = rng.uniform(2.2, 3.5, size=n)
        sn = rng.uniform(0.8, 1.4, size=n)

        pw, p3 = rf.l4_win_top3(m, p_var, pi, delta, kappa, sn, n_grid=2000, top3=True)
        assert p3 is not None
        assert np.all(pw > 0.0)
        assert abs(pw.sum() - 1.0) < 1e-6
        assert abs(p3.sum() - min(3, n)) < 1e-5

        # Newton inversion recovers win probs to max |q - p| < 1e-5
        m_inv, q_inv, err = rf.invert_win_probs_l4(pw, p_var, pi, delta, kappa, sn)
        assert err < 1e-5, f"Newton max |q - p| = {err:.2e}"
        assert abs(m_inv.mean()) < 1e-12
        # Centered strengths match original centered strengths
        assert np.max(np.abs((m_inv - m_inv.mean()) - (m - m.mean()))) < 1e-4

    # Monte Carlo cross-check for per-horse heterogeneous (delta, kappa, sn)
    m = np.array([1.1, 0.4, 0.0, -0.5, -0.9, -1.2])
    p_var = np.array([0.4, 0.8, 1.5, 0.5, 0.3, 1.0])
    pi = np.array([0.15, 0.25, 0.35, 0.20, 0.18, 0.30])
    delta = np.array([2.5, 3.0, 3.4, 2.5, 2.5, 2.8])
    kappa = np.array([2.8, 3.1, 3.5, 2.8, 2.8, 3.0])
    sn = np.array([0.9, 1.1, 1.3, 1.0, 1.0, 1.0])
    pw, p3 = rf.l4_win_top3(m, p_var, pi, delta, kappa, sn, n_grid=2000, top3=True)
    n_mc = 120_000
    q = rng.normal(m, np.sqrt(p_var), size=(n_mc, len(m)))
    bad = rng.random((n_mc, len(m))) < pi
    eps = np.where(bad, rng.normal(delta, kappa, size=(n_mc, len(m))), rng.normal(0.0, sn, size=(n_mc, len(m))))
    rk = np.argsort(np.argsort(eps - q, axis=1), axis=1)
    mc_w = (rk == 0).mean(axis=0)
    mc_3 = (rk <= 2).mean(axis=0)
    z_w = np.abs(pw - mc_w) / np.sqrt(mc_w * (1.0 - mc_w) / n_mc)
    z_3 = np.abs(p3 - mc_3) / np.sqrt(mc_3 * (1.0 - mc_3) / n_mc)
    assert np.max(z_w) < 4.0 and np.max(z_3) < 4.0


def test_benter_logit_and_pit_helpers():
    """Benter conditional logit, skill share, bootstrap CI, and bucket PIT run cleanly."""
    rng = np.random.default_rng(99)
    n_r, n_max = 120, 10
    pres = np.ones((n_r, n_max), dtype=bool)
    pres[:, 8:] = rng.random((n_r, 2)) > 0.3
    lm = rng.normal(0.0, 0.8, size=(n_r, n_max))
    lk = rng.normal(0.0, 1.0, size=(n_r, n_max))
    pm = np.exp(np.where(pres, lm, -1e9))
    pm /= pm.sum(axis=1, keepdims=True)
    pk = np.exp(np.where(pres, lk, -1e9))
    pk /= pk.sum(axis=1, keepdims=True)
    # Draw winners from true Benter mixture a=0.4, b=0.8
    true_s = np.where(pres, 0.4 * np.log(np.clip(pm, 1e-12, 1.0)) + 0.8 * np.log(np.clip(pk, 1e-12, 1.0)), -np.inf)
    true_p = np.exp(true_s - true_s.max(axis=1, keepdims=True))
    true_p = np.where(pres, true_p, 0.0)
    true_p /= true_p.sum(axis=1, keepdims=True)
    win = np.zeros((n_r, n_max), dtype=np.float64)
    for r in range(n_r):
        w_i = rng.choice(n_max, p=true_p[r])
        win[r, w_i] = 1.0

    dates = np.array([f"2025{(r // 20) + 1:02d}{(r % 20) + 1:02d}" for r in range(n_r)])
    sel_idx = np.arange(n_r)
    res = rf.evaluate_benter(pm, pk, win, pres, dates, sel_idx, n_boot=100, seed=7)
    assert res.a_ci_lo < res.a < res.a_ci_hi
    assert res.b > 0.0
    assert res.oos_races > 0

    sk = rf.market_skill_share(pm, pk, win, pres, sel_idx)
    assert np.isfinite(sk)

    # PIT helper on exact Uniform(0, 1) draws passes
    pit_u = rng.random((n_r, n_max))
    cens = np.zeros((n_r, n_max), dtype=bool)
    kexact = rng.choice([0, 1, 2, 3, 6], size=(n_r, n_max))
    rows = rf.pit_by_experience_bucket(pit_u, pit_u, cens, pres, kexact, np.ones(n_r, dtype=bool))
    assert [row.bucket for row in rows] == ["0", "1", "2", "3-5", "6+", "3+"]
    assert all(0.75 < row.cov90 < 1.0 for row in rows if row.n > 20)


def test_reproduces_frozen_r4c_if_cache_present():
    """Verify exact reproduction of frozen R4c fit LL (-33287.544) when dev cache is present."""
    root = Path(__file__).resolve().parents[1]
    r4_json = root / "scripts" / "model_rnd" / "r4" / "fit_R4c.json"
    if not r4_json.exists() or not (root / "scripts" / "model_rnd" / "l1_data.npz").exists():
        pytest.skip("Official dev cache not present")
    data = rf.load_official_dataset(root)
    assert max(str(d) for d in data["date"]) <= rf.MAX_DEV_DATE
    r4c = json.loads(r4_json.read_text())
    th = rf.pad_theta_to_r5(r4c["theta"])
    # Check first 60 races NumPy vs JAX on real data
    d60 = rf.slice_dataset(data, 60)
    ll_np, o_np = rf.run_filter_numpy(d60, th, score_windows=(0, 1), return_outputs=True)
    ll_jx, o_jx = rf.run_filter_jax(d60, th, score_windows=(0, 1), return_outputs=True)
    assert abs(ll_np - ll_jx) < 1e-10
    assert float(np.max(np.abs(o_np["m"] - o_jx["m"]))) < 1e-10

    # Check exact fit-window LL reproduction against fit_R4c.json
    r_fit_end = int(np.where(data["window"] == 1)[0][-1]) + 1
    dfit = rf.slice_dataset(data, r_fit_end)
    ll_fit = rf.run_filter_jax(dfit, th, score_windows=(1,), return_outputs=False)
    assert abs(ll_fit - float(r4c["ll_fit"])) < 1e-6
