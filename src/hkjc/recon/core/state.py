"""Joint banded-Gaussian state estimation (along-track Newton + fault-chain EM, lateral box-bounded smoother)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .constants import (
    A_SD_L,
    A_SD_S,
    A_SD_SETTLE,
    A_SD_START,
    DT,
    EM_ROUNDS,
    L_MIN,
    PF0_FROZEN,
    S0_SD,
    S_NEWTON_IT,
    SD_EVERY,
    T_LAUNCH,
    T_START,
    V0,
    V0_SD,
    V0_START_SD,
    VL_SD,
    _add_cpu,
    cho_solve_banded,
    cholesky_banded,
)
from .evidence import Evidence, Obs, _interp, chunk_obs, in_view, label_terms, miss_terms
from .orders import ListRows, _f_order, _p_order, list_chains, statement_weights, statements


class Band:
    """Symmetric banded matrix in scipy's lower form, with additive assembly."""

    def __init__(self, n, bw):
        self.ab = np.zeros((bw + 1, n))
        self.n = n

    def add(self, i, j, v):
        i, j, v = np.broadcast_arrays(np.asarray(i), np.asarray(j), np.asarray(v, float))
        lo, hi = np.minimum(i, j), np.maximum(i, j)
        np.add.at(self.ab, (hi - lo, lo), v)


def _physics(n, a_sd, v_sd=None):
    """Per-horse precision of the physics prior on n nodes: 3 x n lower band (second differences, optional first)."""
    g2 = (1.0 / (np.asarray(a_sd, float) * DT * DT)) ** 2
    ab = np.zeros((3, n))
    i = np.arange(n - 2)
    np.add.at(ab[0], i, g2)
    np.add.at(ab[0], i + 1, 4 * g2)
    np.add.at(ab[0], i + 2, g2)
    np.add.at(ab[1], i, -2 * g2)
    np.add.at(ab[1], i + 1, -2 * g2)
    np.add.at(ab[2], i, g2)
    if v_sd:
        h2 = (1.0 / (v_sd * DT)) ** 2
        j = np.arange(n - 1)
        np.add.at(ab[0], j, h2)
        np.add.at(ab[0], j + 1, h2)
        np.add.at(ab[1], j, -h2)
    return ab


def _start_prior(n, m0, sd0, v0, sdv):
    """Proper prior at the first two nodes: x0 ~ N(m0, sd0^2), (x1 - x0)/DT ~ N(v0, sdv^2). -> (3 x n band, rhs)."""
    ab = np.zeros((3, n))
    r = np.zeros(n)
    ab[0, 0] += 1 / sd0**2
    r[0] += m0 / sd0**2
    c = 1.0 / (sdv * DT) ** 2
    ab[0, 0] += c
    ab[0, 1] += c
    ab[1, 0] -= c
    r[0] -= v0 * DT * c
    r[1] += v0 * DT * c
    return ab, r


def _quad_band(ab, x):
    """x' A x for a lower-banded symmetric A."""
    out = float((ab[0] * x * x).sum())
    for d in range(1, ab.shape[0]):
        out += 2.0 * float((ab[d, :-d] * x[:-d] * x[d:]).sum())
    return out


def _logdet(ab):
    c = cholesky_banded(ab, lower=True)
    return 2.0 * float(np.log(c[0]).sum()), c


@dataclass
class State:
    tg: np.ndarray
    S: np.ndarray  # (H, n) along-track mode
    L: np.ndarray  # (H, n) lateral mode
    As: list  # per horse 3 x n band: physics + prior + own obs + diagonal order-factor curvature (E-step marginal)
    Al: list
    pf: np.ndarray  # P(list frozen) per row
    om: np.ndarray  # P(omitted) per (horse, row)
    J: float
    parts: dict
    obs_s: Obs = None
    obs_l: Obs = None
    has_obs: np.ndarray = None  # per horse: any observation

    def sd(self, A, cache=None):
        """Posterior sd of every horse on the grid (from the per-horse marginal bands); ``cache`` (dict keyed by the
        band's id) reuses rows of bands seen before (the lateral solve's cached bands). Variances are sampled every
        SD_EVERY grid points via exact O(n) Takahashi recursion and interpolated."""
        from .. import nbk

        n = len(self.tg)
        idx = np.unique(np.r_[np.arange(0, n, SD_EVERY), n - 1])
        out = np.zeros((len(A), n))
        for h, ab in enumerate(A):
            if cache is not None and id(ab) in cache and cache[id(ab)][0] is ab:
                out[h] = cache[id(ab)][1]
                continue
            v = nbk.band_inv_diag(np.ascontiguousarray(ab, np.float64))[idx]
            out[h] = np.sqrt(np.interp(np.arange(n), idx, v))
            if cache is not None:
                cache[id(ab)] = (ab, out[h].copy())
        return out


class Model:
    """The objective's state step for one race: grid, priors, list statements."""

    def __init__(self, ev: Evidence, L: ListRows, tg, width, ext_orders=None):
        self.ev, self.Lr, self.tg = ev, L, tg
        self.H, self.n = len(ev.horses), len(tg)
        self.width = width
        self.St = statements(L, self.H, ext_orders=ext_orders)
        # the start solve's P(frozen) per row, before any path exists: a near-cloth read held (contract.legend_frozen,
        # from the list alone) is likely frozen; the state step's frozen chain replaces it
        self.pf0 = np.zeros(len(L.tau))
        if len(L.tau):
            from ..contract import legend_frozen

            nums = np.where(L.slots >= 0, np.asarray(ev.horses)[np.maximum(L.slots, 0)], 0)
            self.pf0 = np.where(legend_frozen(nums, L.tau, self.H)[0], PF0_FROZEN, 0.0)
        a_s = np.where(tg[1:-1] < T_LAUNCH, A_SD_START, np.where(tg[1:-1] < T_START, A_SD_SETTLE, A_SD_S))
        self.phys_s = _physics(self.n, a_s)
        self.phys_l = _physics(self.n, np.full(self.n - 2, A_SD_L), VL_SD)
        at_gate = tg[0] < 0.5
        v0 = 0.0 if at_gate else V0
        v0_sd = V0_START_SD if at_gate else V0_SD
        self.pri_s = _start_prior(self.n, 0.0 if at_gate else V0 * tg[0], 1.0 if at_gate else S0_SD, v0, v0_sd)
        self.pri_l = _start_prior(self.n, 0.5 * width, width, 0.0, VL_SD)
        self.ld_prior_s = _logdet(self.phys_s + self.pri_s[0])[0]
        self.ld_prior_l = _logdet(self.phys_l + self.pri_l[0])[0]
        ks, ws = _interp(tg, self.St.tau)
        self.st_k, self.st_w = ks, ws
        # the order factors' indices in the node-major joint system and their lower-band Hessian positions
        H, St = self.H, self.St
        self.st_II = np.stack([ks * H + St.a, (ks + 1) * H + St.a, ks * H + St.b, (ks + 1) * H + St.b], 1)
        self.st_vv = np.stack([1 - ws, ws, -(1 - ws), -ws], 1)
        nn = H * self.n
        idx, val = [], []
        for p in range(4):
            for q in range(p + 1):
                lo = np.minimum(self.st_II[:, p], self.st_II[:, q])
                hi = np.maximum(self.st_II[:, p], self.st_II[:, q])
                idx.append((hi - lo) * nn + lo)
                val.append(self.st_vv[:, p] * self.st_vv[:, q])
        self.st_hidx = np.array(idx).reshape(10, -1)
        self.st_hval = np.array(val).reshape(10, -1)
        if len(St.a):
            self._st_hpos, self._st_hinv = np.unique(self.st_hidx.ravel(), return_inverse=True)
        else:
            self._st_hpos = np.zeros(0, int)
            self._st_hinv = np.zeros(0, int)
        # Precompute invariant physics + start-prior joint band (only diagonals 0, H, 2H are nonzero)
        n = self.n
        ab0 = np.zeros((2 * H + 1, H * n))
        r0 = np.zeros(H * n)
        p0 = self.phys_s + self.pri_s[0]
        for d in range(3):
            v = p0[d, : n - d]
            ab0[d * H, : (n - d) * H] = np.repeat(v, H)
        r0[:] = np.repeat(self.pri_s[1], H)
        self._joint_prior_ab = ab0
        self._joint_prior_r = r0

    # -- along-track: the joint system over all horses
    def _joint_base(self, obs: Obs):
        H = self.H
        ab = self._joint_prior_ab.copy()
        r = self._joint_prior_r.copy()
        if len(obs.h):
            kk, w = _interp(self.tg, obs.t)
            a, b = (1 - w) / obs.sd, w / obs.sd
            i0 = kk * H + obs.h
            i1 = i0 + H
            np.add.at(ab[0], i0, a * a)
            np.add.at(ab[0], i1, b * b)
            np.add.at(ab[H], i0, a * b)
            np.add.at(r, i0, a * obs.y / obs.sd)
            np.add.at(r, i1, b * obs.y / obs.sd)
        return ab, r

    def _stmt_delta(self, X):
        St, k, w = self.St, self.st_k, self.st_w
        sa = X[St.a, k] * (1 - w) + X[St.a, k + 1] * w
        sb = X[St.b, k] * (1 - w) + X[St.b, k + 1] * w
        return sa - sb

    def solve_s(self, obs: Obs, X0=None):
        """Joint mode of every horse's s under physics, observations and the weighted order factors (EM over the
        fault chains, Newton with line search). -> (X, J_s, J_list, pf, om, per-horse marginal bands, P(order wrong)
        per statement)."""
        from .. import nbk

        H, n, St = self.H, self.n, self.St
        tc = time.process_time()
        A0, r0 = self._joint_base(obs)
        if X0 is None:
            # A0 is block-diagonal across horses (nonzero only on diagonals 0, H, 2H): solve H independent 3 x n bands
            xm = np.empty((n, H))
            ab_h = np.empty((3, n))
            for h in range(H):
                ab_h[0] = A0[0, h::H]
                ab_h[1, :-1] = A0[H, h : (n - 1) * H + h : H]
                ab_h[1, -1] = 0.0
                ab_h[2, :-2] = A0[2 * H, h : (n - 2) * H + h : H]
                ab_h[2, -2:] = 0.0
                cf_h, _ok = nbk.band_chol(ab_h)
                xm[:, h] = nbk.band_solve(cf_h, r0[h::H])
            if len(St.a) and len(obs.h):
                # Place unobserved horses at the observed field's median s(t) so they start inside the
                # active gradient region of the order factors rather than stranded on the prior's 16*t plateau
                seen_h = np.zeros(H, bool)
                seen_h[np.unique(obs.h)] = True
                if (~seen_h).any() and seen_h.any():
                    med = np.median(xm[:, seen_h], axis=1)
                    xm[:, ~seen_h] = med[:, None]
            x = xm.ravel()
        else:
            x = X0.T.ravel().copy()
        tc = _add_cpu("state: joint base", tc)
        k, w = self.st_k, self.st_w
        II, vv = self.st_II, self.st_vv
        ia0, ia1, ib0, ib1 = II.T
        m_st = len(St.a)
        hpos, hinv = self._st_hpos, self._st_hinv
        n_hpos = len(hpos)
        a0_0 = A0[0]
        a0_1 = A0[H, :-H]
        a0_2 = A0[2 * H, : -2 * H] if n > 2 else np.zeros(0)

        def a0_mv(v):
            y = a0_0 * v
            y[H:] += a0_1 * v[:-H]
            y[:-H] += a0_1 * v[H:]
            if n > 2:
                y[2 * H :] += a0_2 * v[: -2 * H]
                y[: -2 * H] += a0_2 * v[2 * H :]
            return y

        def delta(v):
            return v[ia0] * (1 - w) + v[ia1] * w - v[ib0] * (1 - w) - v[ib1] * w

        def hess(cw):
            Hb = A0.copy()
            if m_st:
                Hb.ravel()[hpos] += np.bincount(hinv, (cw[None, :] * self.st_hval).ravel(), n_hpos)
            return Hb

        pf = np.zeros(len(self.Lr.tau))
        om = np.zeros((H, len(self.Lr.tau)))
        pw = np.zeros(m_st)
        wt = statement_weights(St, self.pf0, om, pw) if m_st else np.ones(0)
        Ax = a0_mv(x)
        d0 = delta(x) if m_st else None
        for em_it in range(EM_ROUNDS if m_st else 1):
            if m_st and (em_it > 0 or X0 is not None):
                _J, pf, om, pw = list_chains(self.Lr, St, _f_order(d0, St.eps), H, d0)
                wt_new = statement_weights(St, pf, om, pw)
                tc = _add_cpu("state: EM (fault chains)", tc)
                if em_it > 1 and np.abs(wt_new - wt).max() < 1e-3:
                    break
                wt = wt_new
            for _it in range(S_NEWTON_IT):
                gq = 2.0 * (Ax - r0)
                q0 = float(x @ Ax) - 2.0 * float(r0 @ x)
                grad = gq.copy()
                obj = q0
                cw = np.zeros(m_st)
                if m_st:
                    _p, f, gd, hd = _p_order(d0, St.eps)
                    obj += float((wt * f).sum())
                    grad += np.bincount(II.ravel(), ((wt * gd)[:, None] * vv).ravel(), len(x))
                    cw = 0.5 * wt * hd
                step = cho_solve_banded((cholesky_banded(hess(cw), lower=True, overwrite_ab=True), True), -0.5 * grad)
                dec = float(-grad @ step)
                if dec < 1e-6:
                    break
                g1 = float(gq @ step)
                A_step = a0_mv(step)
                g2 = float(step @ A_step)
                ds = delta(step) if m_st else None
                lam, on = 1.0, np.inf
                while lam > 1e-4:
                    on = q0 + lam * g1 + lam * lam * g2
                    if m_st:
                        on += float((wt * _f_order(d0 + lam * ds, St.eps)).sum())
                    if on <= obj:
                        break
                    lam *= 0.5
                if on > obj:
                    break
                x = x + lam * step
                Ax = Ax + lam * A_step
                if m_st:
                    d0 = d0 + lam * ds
                if obj - on < 1e-4:
                    break
            tc = _add_cpu("state: Newton", tc)
        Xs = x.reshape(n, H).T.copy()
        # J_s: the objective at the mode with the exact chains, + Laplace log det
        J_list = 0.0
        hd = np.zeros(m_st)
        if m_st:
            _p, f, _g, hd = _p_order(d0, St.eps)
            J_list, pf, om, pw = list_chains(self.Lr, St, f, H, d0)
            wt = statement_weights(St, pf, om, pw)
        ld = _logdet(hess(0.5 * wt * hd))[0]
        J_s = float(x @ Ax) - 2.0 * float(r0 @ x) + self._const_s(obs) + ld - H * self.ld_prior_s
        # per-horse marginal bands: own physics, prior, observations + the order factors' curvature on its nodes
        As = []
        for h in range(H):
            ab = (self.phys_s + self.pri_s[0]).copy()
            As.append(ab)
        if len(obs.h):
            kk, ww = _interp(self.tg, obs.t)
            a, b = (1 - ww) / obs.sd, ww / obs.sd
            for h in np.unique(obs.h):
                m = obs.h == h
                np.add.at(As[h][0], kk[m], a[m] ** 2)
                np.add.at(As[h][0], kk[m] + 1, b[m] ** 2)
                np.add.at(As[h][1], kk[m], a[m] * b[m])
        if len(St.a):
            cw = 0.5 * wt * hd
            for side in (St.a, St.b):
                for h in np.unique(side):
                    m = side == h
                    np.add.at(As[h][0], k[m], cw[m] * (1 - w[m]) ** 2)
                    np.add.at(As[h][0], k[m] + 1, cw[m] * w[m] ** 2)
                    np.add.at(As[h][1], k[m], cw[m] * (1 - w[m]) * w[m])
        _add_cpu("state: exact chains, log det, bands", tc)
        return Xs, J_s, J_list, pf, om, As, pw

    def _const_s(self, obs):
        """The quadratic objective's constant: sum y^2/sd^2 of the observations and the prior's m0, v0 terms."""
        c = float((obs.y**2 / obs.sd**2).sum()) if len(obs.h) else 0.0
        at_gate = self.tg[0] < 0.5
        sd0 = 1.0 if at_gate else S0_SD
        mm = 0.0 if at_gate else V0 * self.tg[0]
        v0 = 0.0 if at_gate else V0
        v0_sd = V0_START_SD if at_gate else V0_SD
        return c + self.H * ((mm / sd0) ** 2 + (v0 / v0_sd) ** 2)

    def lat_one(self, t, y, sd):
        """One horse's lateral smoother (box-bounded) on its observations: -> (mode, J term, band)."""
        ab = self.phys_l + self.pri_l[0]
        r = self.pri_l[1].copy()
        c = (0.5 * self.width / self.width) ** 2
        lb, ub = L_MIN, self.width - L_MIN
        if len(t):
            kk, ww = _interp(self.tg, t)
            a, b, yy = (1 - ww) / sd, ww / sd, y / sd
            np.add.at(ab[0], kk, a * a)
            np.add.at(ab[0], kk + 1, b * b)
            np.add.at(ab[1], kk, a * b)
            np.add.at(r, kk, a * yy)
            np.add.at(r, kk + 1, b * yy)
            c += float((yy * yy).sum())
        from .. import nbk

        x, Jh = nbk.lat_solve(ab, r, c, lb, ub, self.ld_prior_l)
        return x, Jh, ab

    # -- lateral: per horse, box-bounded
    def solve_l(self, obs: Obs):
        H, n = self.H, self.n
        X = np.zeros((H, n))
        A = []
        J = 0.0
        cache = self.__dict__.setdefault("_lcache", {})
        if len(cache) > 4000:
            cache.clear()
        for h in range(H):
            m = obs.h == h if len(obs.h) else np.zeros(0, bool)
            key = (h, obs.t[m].tobytes(), obs.y[m].tobytes(), obs.sd[m].tobytes()) if m.any() else (h,)
            if key not in cache:  # this horse's lateral observations unchanged: its solve is too
                cache[key] = self.lat_one(obs.t[m], obs.y[m], obs.sd[m]) if m.any() else self.lat_one(
                    np.zeros(0), np.zeros(0), np.zeros(0))
            x, Jh, ab = cache[key]
            X[h] = x
            A.append(ab)
            J += Jh
        return X, J, A


def _band_matvec(ab, x):
    y = ab[0] * x
    for d in range(1, ab.shape[0]):
        y[d:] += ab[d, :-d] * x[:-d]
        y[:-d] += ab[d, :-d] * x[d:]
    return y



def _band_add_obs(ab, r, tg, t, y, sd):
    """Add point observations to a per-horse 3 x n band and its right-hand side."""
    k, w = _interp(tg, t)
    a, b = (1 - w) / sd, w / sd
    np.add.at(ab[0], k, a * a)
    np.add.at(ab[0], k + 1, b * b)
    np.add.at(ab[1], k, a * b)
    np.add.at(r, k, a * y / sd)
    np.add.at(r, k + 1, b * y / sd)



def evaluate(model: Model, seg_lab, extra_s=None, extra_l=None, X0=None, s_shift=None):
    """State step for the labelling ``seg_lab`` (-1 = clutter): the joint mode and J."""
    ev = model.ev
    os_, ol = chunk_obs(ev, seg_lab, s_shift)
    os_ = Obs.cat([os_, extra_s])
    ol = Obs.cat([ol, extra_l])
    Xs, J_s, J_list, pf, om, As, pw = model.solve_s(os_, X0)
    tc = time.process_time()
    Xl, J_l, Al = model.solve_l(ol)
    tc = _add_cpu("state: lateral", tc)
    J_lab = label_terms(ev, seg_lab)
    has = np.zeros(model.H, bool)
    has[np.unique(os_.h)] = True
    st = State(model.tg, Xs, Xl, As, Al, pf, om, 0.0, {}, os_, ol, has)
    st.pw = pw
    sdl_cache = model.__dict__.setdefault("_sdl_cache", {})
    if len(sdl_cache) > 4000:
        sdl_cache.clear()
    st.sdS, st.sdL = st.sd(As), st.sd(Al, cache=sdl_cache)
    tc = _add_cpu("state: sd", tc)
    st.pin = in_view(ev, Xs, Xl, st.sdS, st.sdL, model.tg)
    tc = _add_cpu("state: in_view", tc)
    J_det, st.p_det, st.c_un, st.c_lab = miss_terms(ev, st.pin, seg_lab)
    _add_cpu("state: miss terms", tc)
    st.J = J_s + J_l + J_list + J_lab + J_det
    st.parts = dict(J_s=J_s, J_lat=J_l, J_list=J_list, J_lab=J_lab, J_det=J_det)
    return st


# ------------------------------------------------------------ observation-faithful lateral exclusion
# In an occlusion gap an independent per-horse spline interpolates straight across the gap and can
# momentarily pass through another horse's footprint. Jointly refining the final lateral modes under
# each horse's exact banded posterior precision Al + a compactly supported C2 exclusion barrier over
# gap pairs (gated by 1 - obs_i * obs_j, with observed nodes pinned to L0 and a gentle tether to
# prevent free-end drift) smoothly routes unobserved gap segments around occupied lanes while leaving
# along-track s, rail bounds, and directly observed close passes untouched.
REPEL_S = 2.0  # m along-track half-width of body overlap
REPEL_LAM = 40.0  # barrier weight (log-posterior units per full-overlap tick)
REPEL_TETHER_SD = 1.5  # render units: soft tether to L0 preventing blind-end drift
REPEL_OBS_PIN = 2000.0  # precision pinning directly observed ticks to L0
REPEL_S_START = 50.0  # m from gate: exclude starting-stall scramble
REPEL_D_END = 5.0  # m to finish: exclude post-wire pull-up
_REPEL_RL_BOUNDS = (0.85, 1.55)  # render units: safe clamp for per-race clearance radius
_REPEL_RL_DEFAULT = 1.20
_REPEL_OBS_KER = np.array([0.25, 0.5, 1.0, 0.5, 0.25])


def race_clearance_radius(S: np.ndarray, L: np.ndarray, in_race: np.ndarray, r_s: float = 1.5) -> float:
    """Scale-free lateral body clearance radius (render units) = 0.78 * p15 abreast gap."""
    nT = S.shape[1]
    gaps = []
    for t in range(0, nT, 5):
        idx = np.flatnonzero(in_race[:, t] & np.isfinite(S[:, t]) & np.isfinite(L[:, t]))
        if len(idx) < 2:
            continue
        ds = np.abs(S[idx, t][:, None] - S[idx, t][None, :])
        dl = np.abs(L[idx, t][:, None] - L[idx, t][None, :])
        ab = (ds < r_s) & ~np.eye(len(idx), dtype=bool)
        if ab.any():
            g = np.where(ab, dl, np.inf).min(axis=1)
            gaps.extend(g[np.isfinite(g)].tolist())
    if len(gaps) < 20:
        return _REPEL_RL_DEFAULT
    return float(np.clip(0.78 * float(np.percentile(gaps, 15)), *_REPEL_RL_BOUNDS))


def _smooth_obs_weight(n_obs: np.ndarray) -> np.ndarray:
    """Smooth [0, 1] observation density per horse x tick (1 when observed within +-0.2 s, 0 in gaps)."""
    has = (np.nan_to_num(n_obs, nan=0.0) > 0).astype(float)
    out = np.zeros_like(has)
    for h in range(has.shape[0]):
        out[h] = np.clip(np.convolve(has[h], _REPEL_OBS_KER, mode="same"), 0.0, 1.0)
    return out


def repel_lateral(
    S: np.ndarray,
    L0: np.ndarray,
    Al: list[np.ndarray],
    n_obs: np.ndarray,
    in_race: np.ndarray,
    width: float,
    r_s: float = REPEL_S,
    r_l: float | None = None,
    lam: float = REPEL_LAM,
    tether_sd: float = REPEL_TETHER_SD,
    obs_pin: float = REPEL_OBS_PIN,
) -> np.ndarray:
    """Precision-weighted, observation-faithful lateral exclusion over occlusion gaps.

    Minimizes ``0.5 sum_h (L_h - L0_h)' P_h (L_h - L0_h) + lam sum_{i<j,t} w_ij(t) max(0, 1 - v)^3``
    subject to ``L in [L_MIN, width - L_MIN]``, where ``P_h = Al[h] + diag(1/tether_sd^2 + obs_pin*obs_w[h])``,
    ``w_ij(t) = (1 - (ds/r_s)^2)^2 * (1 - obs_w[i,t] * obs_w[j,t])``, and ``v = sqrt(dL^2 + eps^2) / r_l``.
    Solved via decoupled 3 x n banded-Cholesky majorization-minimization with projected backtracking.
    """
    from .. import nbk

    nH, nT = S.shape
    if nH < 2 or nT < 3:
        return L0.copy()
    if r_l is None:
        r_l = race_clearance_radius(S, L0, in_race)
    obs_w = _smooth_obs_weight(n_obs)

    pi_l, pj_l, pt_l, pw_l, ps_l = [], [], [], [], []
    for i in range(nH):
        for j in range(i + 1, nH):
            m = (
                in_race[i]
                & in_race[j]
                & np.isfinite(S[i])
                & np.isfinite(S[j])
                & np.isfinite(L0[i])
                & np.isfinite(L0[j])
            )
            ds = np.abs(S[i] - S[j])
            dl = np.abs(L0[i] - L0[j])
            gw = 1.0 - obs_w[i] * obs_w[j]
            cand = m & (ds < r_s) & (dl < 2.5 * r_l) & (gw > 0.05)
            if not cand.any():
                continue
            ts = np.flatnonzero(cand)
            us = ds[ts] / r_s
            ws = ((1.0 - us * us) ** 2) * gw[ts]
            sgns = np.ones(len(ts), dtype=float)
            for k_idx, tk in enumerate(ts):
                lo, hi = max(0, tk - 15), min(nT, tk + 16)
                diff = L0[i, lo:hi] - L0[j, lo:hi]
                fin = diff[np.isfinite(diff)]
                mean_d = float(np.mean(fin)) if len(fin) else 0.0
                if abs(mean_d) > 1e-3:
                    sgns[k_idx] = 1.0 if mean_d > 0 else -1.0
                else:
                    sgns[k_idx] = 1.0 if obs_w[i, tk] <= obs_w[j, tk] else -1.0
            pi_l.append(np.full(len(ts), i, dtype=np.int32))
            pj_l.append(np.full(len(ts), j, dtype=np.int32))
            pt_l.append(ts.astype(np.int32))
            pw_l.append(ws)
            ps_l.append(sgns)

    if not pi_l:
        return L0.copy()
    pi = np.concatenate(pi_l)
    pj = np.concatenate(pj_l)
    pt = np.concatenate(pt_l)
    pw = np.concatenate(pw_l)
    psgn = np.concatenate(ps_l)
    if not np.any(np.abs(L0[pi, pt] - L0[pj, pt]) < r_l):
        return L0.copy()

    act_h = np.unique(np.concatenate([pi, pj]))
    h_to_loc = {int(h): k for k, h in enumerate(act_h)}
    li = np.array([h_to_loc[int(h)] for h in pi], dtype=np.int32)
    lj = np.array([h_to_loc[int(h)] for h in pj], dtype=np.int32)
    nA = len(act_h)
    L0_a = L0[act_h].copy()
    tether_prec = 1.0 / (tether_sd * tether_sd)
    Al_a = []
    for h in act_h:
        ab = np.ascontiguousarray(Al[int(h)], np.float64).copy()
        ab[0] += tether_prec + obs_pin * obs_w[int(h)]
        Al_a.append(ab)

    eps = 0.05 * r_l
    lb, ub = L_MIN, max(L_MIN, width - L_MIN)

    def eval_fn(L: np.ndarray, need_deriv: bool = True):
        dL = L - L0_a
        val = 0.0
        grad = np.empty_like(L) if need_deriv else None
        curv = np.zeros_like(L) if need_deriv else None
        for k in range(nA):
            Ad = _band_matvec(Al_a[k], dL[k])
            val += 0.5 * float(dL[k] @ Ad)
            if need_deriv:
                grad[k] = Ad
        diff = L[li, pt] - L[lj, pt]
        v = np.sqrt(diff * diff + eps * eps) / r_l
        act = v < 1.0
        if act.any():
            omv = 1.0 - v[act]
            w_act = lam * pw[act]
            val += float(np.sum(w_act * (omv**3)))
            if need_deriv:
                d_act = diff[act]
                d_eff = np.where(np.abs(d_act) < 0.02 * r_l, psgn[act] * 0.02 * r_l, d_act)
                g_pair = -3.0 * w_act * (omv * omv) / r_l * (d_eff / np.sqrt(d_eff * d_eff + eps * eps))
                c_pair = 12.0 * w_act * omv / (r_l * r_l)
                np.add.at(grad, (li[act], pt[act]), g_pair)
                np.add.at(grad, (lj[act], pt[act]), -g_pair)
                np.add.at(curv, (li[act], pt[act]), c_pair)
                np.add.at(curv, (lj[act], pt[act]), c_pair)
        return val, grad, curv

    L = np.clip(L0_a.copy(), lb, ub)
    for _ in range(25):
        val, grad, curv = eval_fn(L, need_deriv=True)
        step = np.empty_like(L)
        for k in range(nA):
            ab = Al_a[k].copy()
            ab[0] += curv[k]
            cf, ok = nbk.band_chol(ab)
            step[k] = nbk.band_solve(cf, -grad[k]) if ok else 0.0
        alpha = 1.0
        accepted = False
        val_try = val
        while alpha >= 1e-3:
            L_try = np.clip(L + alpha * step, lb, ub)
            val_try, _, _ = eval_fn(L_try, need_deriv=False)
            if val_try <= val - 1e-8:
                L = L_try
                accepted = True
                break
            alpha *= 0.5
        if not accepted or (val - val_try) < 1e-4:
            break

    L_out = L0.copy()
    L_out[act_h] = L
    return L_out



