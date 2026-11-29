"""One-horse refit scoring, local-search move generators, crossovers, and tempered alternative posteriors."""

from __future__ import annotations

import numpy as np

from .constants import (
    ABREAST_L,
    ABREAST_S,
    ABREAST_T,
    CHAIN_DT,
    CHAIN_K,
    CHAIN_NEAR,
    DET_RATE,
    DT,
    EXCH_L,
    EXCH_S,
    INF,
    INSERT_JUMP,
    INSERT_MIN_T,
    LIST_EM,
    LIST_EXACT,
    LIST_RATE,
    LONG_N,
    MIN_GAIN,
    NEWTON_IT,
    P_DET_MIN,
    REFIT_SWEEPS,
    REL_GATE,
    SEG_SLACK,
    SWEEP_IT,
    T_PROB,
    VIEW_PX,
    cho_solve_banded,
    cholesky_banded,
)
from .evidence import Evidence, _repair_exclusivity, has_clash, segment_base
from .orders import _f_order, _p_order, list_chains
from .state import Model, State, _band_add_obs, _band_matvec, _interp, _logdet, _quad_band

def permutation_moves(ev: Evidence, lab):
    """Label permutations to try over a stretch of the race. Where tracker links are broken with both ends labelled,
    the labels before and after a cut time T define a permutation sigma (label before -> label after). Each move
    applies sigma to every labelled segment lying in [B, T) for an earlier cut time B (or the race start), or
    sigma^-1 to those in (T, B'] for a later one (B, B' where >= 3 labelled segments start together, or the race's
    ends): the same reassignment carried across a whole stretch at once.
    Horses sigma maps onto but does not map from lose their segments in the stretch. -> list of labellings."""
    lo = np.full(ev.n_seg, np.inf)
    hi = np.full(ev.n_seg, -np.inf)
    np.minimum.at(lo, ev.seg, ev.t)
    np.maximum.at(hi, ev.seg, ev.t)
    groups = {}
    for a, b, _w in ev.links:
        a, b = int(a), int(b)
        if lab[a] >= 0 and lab[b] >= 0 and lab[a] != lab[b]:
            groups.setdefault(round(float(lo[b]) * 5) / 5, []).append((int(lab[a]), int(lab[b])))
    st_t, cnt = np.unique(np.round(lo[lab >= 0] * 5) / 5, return_counts=True)
    cuts = st_t[cnt >= 3]  # stretch ends: times where >= 3 labelled segments start together (camera cuts)
    # at such a cut the tracker's continuity is often lost: pair the segments ending just before it with those
    # starting just after it by along-track rank (a render camera cut moves every box alike)
    s_lo = np.zeros(ev.n_seg)
    s_hi = np.zeros(ev.n_seg)
    first = np.full(ev.n_seg, -1)
    last = np.full(ev.n_seg, -1)
    o = np.argsort(ev.t, kind="stable")
    first[ev.seg[o[::-1]]] = o[::-1]
    last[ev.seg[o]] = o
    s_lo, s_hi = ev.s[first], ev.s[last]
    for T in cuts:
        a = np.flatnonzero((lab >= 0) & (hi < T - 0.01) & (hi >= T - 0.35))
        b = np.flatnonzero((lab >= 0) & (lo >= T - 0.11) & (lo <= T + 0.35))
        if len(a) >= 3 and len(a) == len(b):
            a, b = a[np.argsort(-s_hi[a])], b[np.argsort(-s_lo[b])]
            for x, y in zip(a, b):
                if lab[x] != lab[y]:
                    groups.setdefault(float(T), []).append((int(lab[x]), int(lab[y])))
    out, seen = [], set()
    for T, pairs in sorted(groups.items()):
        sig = {}
        for x, y in pairs:
            if sig.get(x, y) != y or y in [v for k, v in sig.items() if k != x]:
                continue
            sig[x] = y
        if len(sig) < 2:
            continue
        inv = {v: k for k, v in sig.items()}
        for side, f in ((-1, sig), (1, inv)):
            bounds = [b for b in cuts if (b < T - 0.5 if side < 0 else b > T + 0.5)] + [(-np.inf if side < 0 else np.inf)]
            for B in bounds:
                w0, w1 = (B - 0.15, T - 0.05) if side < 0 else (T + 0.05, B + 0.15)
                inside = (lo >= w0) & (hi <= w1) & (lab >= 0)
                if not inside.any():
                    continue
                new = lab.copy()
                moved = np.zeros(ev.n_seg, bool)
                for k in np.flatnonzero(inside):
                    if lab[k] in f:
                        new[k] = f[lab[k]]
                        moved[k] = True
                    elif lab[k] in f.values():
                        new[k] = -1
                _repair_exclusivity(ev, new, moved)
                key = new.tobytes()
                if not np.array_equal(new, lab) and key not in seen:
                    seen.add(key)
                    out.append((T, B, new))
    return out



def insertion_moves(model: Model, st: State, lab):
    """Insertions over a stretch between camera cuts (times where >= 3 labelled segments start together, or the race's
    ends): where a horse's box rank in the first labelled frame after the stretch (or the last before it) is at least
    INSERT_JUMP places ahead of its rank by mean position inside the stretch, the horse is put at that rank over the
    stretch and every horse from there to its old rank moves one avatar back (a horse the list omitted sits ahead of
    where the list's order put it). Stretches of >= INSERT_MIN_T s. -> list of (description, labelling)."""
    ev, tg = model.ev, model.tg
    lo = np.full(ev.n_seg, np.inf)
    hi = np.full(ev.n_seg, -np.inf)
    np.minimum.at(lo, ev.seg, ev.t)
    np.maximum.at(hi, ev.seg, ev.t)
    st_t, cnt = np.unique(np.round(lo[lab >= 0] * 5) / 5, return_counts=True)
    cuts = np.r_[tg[0], st_t[cnt >= 3], tg[-1] + 1.0]
    lab_det = lab[ev.seg]
    frames = np.unique(ev.fr[lab_det >= 0])
    ft = np.array([ev.t[ev.fr == f][0] for f in frames]) if len(frames) else np.zeros(0)

    def ranks_at(f):
        j = np.flatnonzero((ev.fr == f) & (lab_det >= 0))
        j = j[np.argsort(-ev.s[j])]
        return {int(lab_det[x]): r for r, x in enumerate(j)}

    out, seen = [], set()
    for i, b0 in enumerate(cuts):
        for b1 in cuts[i + 1:]:
            if b1 - b0 < INSERT_MIN_T:
                continue
            k, w = _interp(tg, np.clip(np.arange(b0, b1, 0.5), tg[0], tg[-1]))
            order = list(np.argsort(-(st.S[:, k] * (1 - w) + st.S[:, k + 1] * w).mean(1)))
            inside = np.flatnonzero((lo >= b0 - 0.15) & (hi < b1 - 0.05) & (lab >= 0))
            if not len(inside):
                continue
            edge = []
            after = frames[ft >= b1]
            before = frames[ft < b0]
            if len(after):
                edge.append(ranks_at(after[0]))
            if len(before):
                edge.append(ranks_at(before[-1]))
            for rk in edge:
                for u, r in rk.items():
                    q = order.index(u)
                    if q - r < INSERT_JUMP:
                        continue
                    mp = {order[r]: u, **{order[j]: order[j - 1] for j in range(r + 1, q + 1)}}
                    new = lab.copy()
                    moved = np.zeros(ev.n_seg, bool)
                    for s_ in inside:
                        if int(lab[s_]) in mp:
                            new[s_] = mp[int(lab[s_])]
                            moved[s_] = True
                    _repair_exclusivity(ev, new, moved)
                    key = new.tobytes()
                    if key not in seen and not np.array_equal(new, lab):
                        seen.add(key)
                        out.append((f"insert #{ev.horses[u]} at rank {r + 1} over {b0:.1f}-{b1:.1f} s", new))
    return out



class Refit:
    """One-horse refits at a state: a horse re-solved alone with a changed set of segments (its along-track mode under
    physics, prior, its observations and its order statements against the other horses' paths at the state, the
    fault weights frozen at the state; its lateral smoother exactly), the posterior sds held at the state."""

    def __init__(self, model: Model, st: State, lab, extra_s=None, extra_l=None, s_shift=None):
        ev, St = model.ev, model.St
        self.model, self.st, self.lab = model, st, np.asarray(lab)
        self.ys = ev.ch_s if s_shift is None else ev.ch_s + s_shift(ev.ch_s)
        self.ex_s = extra_s if extra_s is not None and len(extra_s.h) else None
        self.ex_l = extra_l if extra_l is not None and len(extra_l.h) else None
        self.wt = (LIST_RATE * (1 - st.pf[St.row]) * np.where(St.unl, 1 - st.om[St.b, St.row], 1.0 - st.pw)
                   if len(St.a) else np.zeros(0))
        self.order = np.argsort(ev.ch_seg, kind="stable")
        self.cb = np.r_[0, np.cumsum(np.bincount(ev.ch_seg, minlength=ev.n_seg))]
        self.memo, self.lmemo, self.ld0 = {}, {}, {}
        self.smemo = {}  # (screen, labelling bytes) -> score: a labelling scored at this state is not scored again
        self.qmemo = {}  # (horse, dropped chunks, added chunks) -> horse_quick's result at this state
        self.q_calls = self.q_hits = 0
        self.p1memo = {}  # (horse, segments) -> its along-track mode and cost without the order factors
        self.p1_calls = self.p1_hits = 0
        self.stq = []  # per horse: its statements, the sign of its side, the other horse
        self.faulty_h = np.zeros(model.H, bool)  # horses with a persistent omission/wrong-order fault chain
        self.any_fault = np.zeros(model.H, bool)  # horses with any active omission/wrong-order fault at this state
        for h in range(model.H):
            ia, ib = np.flatnonzero(St.a == h), np.flatnonzero(St.b == h)
            q = np.r_[ia, ib]
            self.stq.append((q, np.r_[np.ones(len(ia)), -np.ones(len(ib))], np.r_[St.b[ia], St.a[ib]]))
            if len(St.a):
                om_n = int((st.om[h] > 0.25).sum()) if st.om.shape[1] else 0
                pw_n = int((st.pw[q] > 0.25).sum()) if len(q) else 0
                self.faulty_h[h] = (om_n >= 3) or (pw_n >= 3)
                om_any = bool(st.om.shape[1] and (st.om[h] > 0.1).any())
                pw_any = bool(len(q) and (st.pw[q] > 0.1).any())
                self.any_fault[h] = om_any or pw_any
        # label terms by segment (the change of J_lab is a sum over changed segments and their links)
        self.seg_cost = segment_base(ev)[:, None] + ev.read_cost + ev.silk_cost
        self.seg_links = [[] for _ in range(ev.n_seg)]
        for i, (a, b, _w) in enumerate(ev.links):
            self.seg_links[int(a)].append(i)
            self.seg_links[int(b)].append(i)
        # detection terms by frame: per segment its frames; per frame the in-view sum, labelled count, unlabelled sum
        if st.pin.shape[1]:
            fi = np.searchsorted(ev.view["frames"], ev.fr)
            o = np.argsort(ev.seg, kind="stable")
            db = np.r_[0, np.cumsum(np.bincount(ev.seg, minlength=ev.n_seg))]
            self.seg_fr = [np.unique(fi[o[db[k]:db[k + 1]]]) for k in range(ev.n_seg)]
            self.labd = np.zeros(st.pin.shape, bool)
            for k in np.flatnonzero(self.lab >= 0):
                self.labd[self.lab[k], self.seg_fr[k]] = True
            self.p_sum = st.pin.sum(0)
            self.n_lab = self.labd.sum(0)
            self.u_sum = (st.pin * ~self.labd).sum(0)

    def d_lab(self, ch, new):
        """J_lab(new) - J_lab(state's labelling); ``ch`` the changed segments."""
        ev, lab = self.model.ev, self.lab
        o, n = lab[ch], new[ch]
        d = float(np.where(n >= 0, self.seg_cost[ch, np.maximum(n, 0)], 0.0).sum()
                  - np.where(o >= 0, self.seg_cost[ch, np.maximum(o, 0)], 0.0).sum())
        if ev.forbid[ch[n >= 0], n[n >= 0]].any() or has_clash(ev, new):
            d += INF
        li = sorted({i for k in ch for i in self.seg_links[k]})
        if li:
            L = ev.links[li]
            a, b, w = L[:, 0].astype(int), L[:, 1].astype(int), L[:, 2]
            d += float(w[(new[a] != new[b]) | (new[a] < 0)].sum() - w[(lab[a] != lab[b]) | (lab[a] < 0)].sum())
        return d

    def view_rows(self, hs, S, L):
        """``in_view`` for the rows ``hs`` (the frames' grid interpolation kept from the first call)."""
        st, ev = self.st, self.model.ev
        V = ev.view
        if not hasattr(self, "_vk"):
            self._vk = _interp(self.model.tg, V["t"])
        k, w = self._vk

        def at(X):
            return X[:, k] * (1 - w) + X[:, k + 1] * w

        from .. import nbk

        (x0, x1), (y0, y1) = V["x"], V["y"]
        return nbk.view(S[hs], L[hs], st.sdS[hs], st.sdL[hs], k, w, V["A"], float(x0), float(x1), float(y0),
                        float(y1), VIEW_PX)

    def d_det(self, hs, new, S, L):
        """J_det at the paths S, L (rows ``hs`` changed) and labelling ``new`` minus the state's J_det."""
        st, ev = self.st, self.model.ev
        if not st.pin.shape[1]:
            return 0.0
        rows = self.view_rows(hs, S, L)
        lb = np.zeros(rows.shape, bool)
        for i, h in enumerate(hs):
            for k in np.flatnonzero(new == h):
                lb[i, self.seg_fr[k]] = True
        p_sum = self.p_sum - st.pin[hs].sum(0) + rows.sum(0)
        n_lab = self.n_lab - self.labd[hs].sum(0) + lb.sum(0)
        u_sum = self.u_sum - (st.pin[hs] * ~self.labd[hs]).sum(0) + (rows * ~lb).sum(0)
        V = ev.view
        p = np.clip((V["n"] + 1.0) / (p_sum + 2.0), P_DET_MIN, V["cap"])
        return float(DET_RATE * (n_lab * (-2.0 * np.log(p)) + u_sum * (-2.0 * np.log(1.0 - p))).sum()) - st.parts["J_det"]

    def chunks(self, segs):
        segs = np.asarray(segs, int)
        if not len(segs):
            return np.zeros(0, int)
        return np.concatenate([self.order[self.cb[k]:self.cb[k + 1]] for k in segs])

    def horse(self, h, segs, S=None, wt_all=None):
        """Horse h holding the segments ``segs``, the other horses at ``S`` (default: the state's paths) ->
        (quadratic + log det part of J_s, J_lat, s mode, lat mode)."""
        segs = np.sort(np.asarray(segs, int))
        key = (int(h), segs.tobytes())
        if S is None and wt_all is None and key in self.memo:
            return self.memo[key]
        m, ev, st, St = self.model, self.model.ev, self.st, self.model.St
        S_ctx = st.S if S is None else S
        tg = m.tg
        c = self.chunks(segs)
        t, y, sd = ev.ch_t[c], self.ys[c], ev.ch_sds[c]
        if self.ex_s is not None:
            e = self.ex_s.h == h
            t, y, sd = np.r_[t, self.ex_s.t[e]], np.r_[y, self.ex_s.y[e]], np.r_[sd, self.ex_s.sd[e]]
        ab = m.phys_s + m.pri_s[0]
        r = m.pri_s[1].copy()
        _band_add_obs(ab, r, tg, t, y, sd)
        cst = float(((y / sd) ** 2).sum())
        q, sg, oth = self.stq[h]
        k, w = m.st_k[q], m.st_w[q]
        xo = S_ctx[oth, k] * (1 - w) + S_ctx[oth, k + 1] * w
        wt, eps = (self.wt if wt_all is None else wt_all)[q], St.eps[q]
        n = m.n

        def obj_at(x):
            quad = _quad_band(ab, x) - 2.0 * float(r @ x) + cst
            d = sg * (x[k] * (1 - w) + x[k + 1] * w - xo)
            return quad + float((wt * _f_order(d, eps)).sum()), quad, d

        x = (st.S[h] if S is None else S[h]).copy()
        obj, quad, d = obj_at(x)
        Hb = ab
        for _ in range(NEWTON_IT if S is None else SWEEP_IT):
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
        J_q = quad + _logdet(Hb)[0]
        xl, J_l = self.lat(h, segs)
        out = (J_q, J_l, x, xl)
        if S is None and wt_all is None:
            if len(self.memo) > 4000:
                self.memo.clear()
            self.memo[key] = out
        return out

    def list_part(self, S, hs):
        """Frozen-weight list cost of the statements touching horses ``hs`` at the paths ``S``."""
        m, St = self.model, self.model.St
        on = np.zeros(len(St.a), bool)
        for h in hs:
            on[self.stq[h][0]] = True
        q = np.flatnonzero(on)
        k, w = m.st_k[q], m.st_w[q]
        d = S[St.a[q], k] * (1 - w) + S[St.a[q], k + 1] * w - S[St.b[q], k] * (1 - w) - S[St.b[q], k + 1] * w
        return float((self.wt[q] * _f_order(d, St.eps[q])).sum())

    def horse_quick(self, h, drop, add):
        """Closed-form along-track change of horse h's J_s when its render chunks ``drop`` leave and ``add`` join, under
        the state's marginal band (the order factors as the quadratic at the state) -> (dJ_s, s mode); memoised per
        (horse, dropped chunks, added chunks) at this state."""
        key = (int(h), np.asarray(drop).tobytes(), np.asarray(add).tobytes())
        self.q_calls += 1
        hit = self.qmemo.get(key)
        if hit is not None:
            self.q_hits += 1
            return hit
        if len(self.qmemo) > 20000:
            self.qmemo.clear()
        out = self.qmemo[key] = self._horse_quick(h, drop, add)
        return out

    def _horse_quick(self, h, drop, add):
        from .. import nbk

        st, tg, ev = self.st, self.model.tg, self.model.ev
        A, X = st.As[h], st.S[h]
        ld0 = self.ld0.get(h)
        if ld0 is None:
            ld0 = self.ld0[h] = _logdet(A)[0]
        drop, add = np.asarray(drop, int), np.asarray(add, int)
        d, x = nbk.horse_quick(A, X, ld0, float(tg[0]), DT, len(tg), ev.ch_t[drop], self.ys[drop], ev.ch_sds[drop],
                               ev.ch_t[add], self.ys[add], ev.ch_sds[add], INF)
        return float(d), x

    def _memo(self, key, f):
        hit = self.smemo.get(key)
        if hit is None:
            if len(self.smemo) > 20000:
                self.smemo.clear()
            hit = self.smemo[key] = f()
        return hit

    def score_quick(self, new):
        """Closed-form estimate of J(new) - J(state's labelling): ``horse_quick`` per changed horse, its lateral
        smoother exactly, J_lab exactly, J_det at the new paths (memoised per labelling at this state)."""
        return self._memo(("quick", np.asarray(new).tobytes()), lambda: self._score_quick(new))

    def _score_quick(self, new):
        st, lab = self.st, self.lab
        ch = np.flatnonzero(new != lab)
        if not len(ch):
            return 0.0
        hs = np.unique(np.r_[lab[ch], new[ch]])
        hs = hs[hs >= 0]
        dJ = self.d_lab(ch, new)
        S, L = st.S.copy(), st.L.copy()
        for h in hs:
            drop = self.chunks(ch[(lab[ch] == h)])
            add = self.chunks(ch[(new[ch] == h)])
            d_s, S[h] = self.horse_quick(h, drop, add)
            Jn, Jb = self.lat(h, np.flatnonzero(new == h)), self.lat(h, np.flatnonzero(lab == h))
            dJ += d_s + Jn[1] - Jb[1]
            L[h] = Jn[0]
        if len(hs) >= 2 and self.faulty_h[hs].any() and len(self.model.St.a):
            # When a multi-horse move (exchange/swap/chain) touches a horse with an active fault chain,
            # frozen-weight horse_quick misses the exact list-chain gain from turning the fault OFF
            m, St = self.model, self.model.St
            d = m._stmt_delta(S)
            j_exact = list_chains(m.Lr, St, _p_order(d, St.eps)[1], m.H, d)[0] - st.parts["J_list"]
            j_frozen = self.list_part(S, hs) - self.list_part(st.S, hs)
            dJ += j_exact - j_frozen
        return float(dJ + self.d_det(hs, new, S, L))

    def horse_p1(self, h, segs):
        """Horse h holding ``segs`` under physics, prior and its observations alone (no order factors) -> (quadratic +
        log det of that system at its mode, the mode); memoised per (horse, segments): it does not depend on the
        state."""
        segs = np.sort(np.asarray(segs, int))
        key = (int(h), segs.tobytes())
        self.p1_calls += 1
        hit = self.p1memo.get(key)
        if hit is not None:
            self.p1_hits += 1
            return hit
        m, ev = self.model, self.model.ev
        c = self.chunks(segs)
        t, y, sd = ev.ch_t[c], self.ys[c], ev.ch_sds[c]
        if self.ex_s is not None:
            e = self.ex_s.h == h
            t, y, sd = np.r_[t, self.ex_s.t[e]], np.r_[y, self.ex_s.y[e]], np.r_[sd, self.ex_s.sd[e]]
        ab = m.phys_s + m.pri_s[0]
        r = m.pri_s[1].copy()
        _band_add_obs(ab, r, m.tg, t, y, sd)
        cf = cholesky_banded(ab, lower=True)
        x = cho_solve_banded((cf, True), r)
        if len(self.p1memo) > 20000:
            self.p1memo.clear()
        out = self.p1memo[key] = (float(((y / sd) ** 2).sum()) - float(r @ x) + 2.0 * float(np.log(cf[0]).sum()), x)
        return out

    def score_p1(self, new):
        """Estimate of J(new) - J(state's labelling) without the order factors' curvature: per changed horse the
        change of ``horse_p1``, the list's statements touching the changed horses at those modes (fault weights frozen),
        its lateral smoother exactly, J_lab exactly, J_det at the new paths (memoised per labelling at this state)."""
        return self._memo(("p1", np.asarray(new).tobytes()), lambda: self._score_p1(new))

    def _score_p1(self, new):
        st, lab = self.st, self.lab
        ch = np.flatnonzero(new != lab)
        if not len(ch):
            return 0.0
        hs = np.unique(np.r_[lab[ch], new[ch]])
        hs = hs[hs >= 0]
        dJ = self.d_lab(ch, new)
        S0, S, L = st.S.copy(), st.S.copy(), st.L.copy()
        for h in hs:
            Jb, S0[h] = self.horse_p1(h, np.flatnonzero(lab == h))
            Jn, S[h] = self.horse_p1(h, np.flatnonzero(new == h))
            ln, lb = self.lat(h, np.flatnonzero(new == h)), self.lat(h, np.flatnonzero(lab == h))
            dJ += Jn - Jb + ln[1] - lb[1]
            L[h] = ln[0]
        if len(hs) and self.faulty_h[hs].any() and len(self.model.St.a):
            m, St = self.model, self.model.St
            d = m._stmt_delta(S)
            dJ += list_chains(m.Lr, St, _p_order(d, St.eps)[1], m.H, d)[0] - st.parts["J_list"]
        else:
            dJ += self.list_part(S, hs) - self.list_part(S0, hs)
        return float(dJ + self.d_det(hs, new, S, L))

    def lat(self, h, segs):
        """(lateral mode, J_lat term) of horse h holding ``segs``."""
        segs = np.sort(np.asarray(segs, int))
        key = (int(h), segs.tobytes())
        if key not in self.lmemo:  # the lateral smoother does not depend on the other horses
            ev = self.model.ev
            c = self.chunks(segs)
            tl, yl, sdl = ev.ch_t[c], ev.ch_l[c], ev.ch_sdl[c]
            if self.ex_l is not None:
                e = self.ex_l.h == h
                tl, yl, sdl = np.r_[tl, self.ex_l.t[e]], np.r_[yl, self.ex_l.y[e]], np.r_[sdl, self.ex_l.sd[e]]
            if len(self.lmemo) > 4000:
                self.lmemo.clear()
            self.lmemo[key] = self.model.lat_one(tl, yl, sdl)[:2]
        return self.lmemo[key]

    def score(self, new, sweeps=True):
        """One-horse-refit estimate of J(new) - J(state's labelling): every horse whose segments change re-solved alone
        (REFIT_SWEEPS Gauss-Seidel sweeps over them when several change, each against the others' re-solved paths), the
        list's statements touching them at the re-solved paths with the fault weights frozen (above LIST_EXACT: the
        list's chains exactly; with sweeps, first the weights re-estimated at the re-solved paths and the horses
        re-solved under them, LIST_EM rounds), J_lab exactly, J_det at the re-solved paths (memoised per labelling and
        sweeps at this state)."""
        return self._memo(("refit", bool(sweeps), np.asarray(new).tobytes()), lambda: self._score(new, sweeps))

    def _score(self, new, sweeps):
        st, lab = self.st, self.lab
        ch = np.flatnonzero(new != lab)
        if not len(ch):
            return 0.0
        hs = np.unique(np.r_[lab[ch], new[ch]])
        hs = hs[hs >= 0]
        dJ = self.d_lab(ch, new)
        S0, S, L = st.S.copy(), st.S.copy(), st.L.copy()
        segs = {h: np.flatnonzero(new == h) for h in hs}
        cur = {}
        for h in hs:
            Jb = self.horse(h, np.flatnonzero(lab == h))
            dJ -= Jb[0] + Jb[1]
            S0[h] = Jb[2]
            cur[h] = self.horse(h, segs[h])
            S[h], L[h] = cur[h][2], cur[h][3]
        for _ in range(REFIT_SWEEPS if sweeps and len(hs) > 1 else 0):
            for h in hs:
                cur[h] = self.horse(h, segs[h], S)
                S[h], L[h] = cur[h][2], cur[h][3]
        dJ += sum(cur[h][0] + cur[h][1] for h in hs)
        lp = self.list_part(S, hs) - self.list_part(S0, hs)
        faulty = bool(len(hs) and self.any_fault[hs].any() and len(self.model.St.a))
        if lp > LIST_EXACT * LIST_RATE or faulty:
            m, St = self.model, self.model.St
            d = m._stmt_delta(S)
            j_lc, pf, om, pw = list_chains(m.Lr, St, _p_order(d, St.eps)[1], m.H, d)
            lp_ex = j_lc - st.parts["J_list"]
            if sweeps and (lp > LIST_EXACT * LIST_RATE or lp_ex - lp < -MIN_GAIN):
                dJ -= sum(cur[h][0] for h in hs)
                for _it in range(min(LIST_EM, 2)):
                    if _it > 0:
                        d = m._stmt_delta(S)
                        _j, pf, om, pw = list_chains(m.Lr, St, _p_order(d, St.eps)[1], m.H, d)
                    wt2 = LIST_RATE * (1 - pf[St.row]) * np.where(St.unl, 1 - om[St.b, St.row], 1.0 - pw)
                    for h in hs:
                        cur[h] = self.horse(h, segs[h], S, wt2)
                        S[h] = cur[h][2]
                dJ += sum(cur[h][0] for h in hs)
                d = m._stmt_delta(S)
                lp_ex = list_chains(m.Lr, St, _p_order(d, St.eps)[1], m.H, d)[0] - st.parts["J_list"]
            lp = lp_ex
        dJ += lp
        return float(dJ + self.d_det(hs, new, S, L))


def crossover_parts(ev: Evidence, lab, other):
    """The parts of the segments where ``lab`` and ``other`` differ, in time order: a part links differing segments
    that overlap in time and share a label (old or new), so taking ``other``'s labels on a part keeps per-frame
    exclusivity. -> list of segment index arrays."""
    ch = np.flatnonzero(lab != other)
    if not len(ch):
        return []
    par = np.arange(len(ch))

    def root(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    for i in range(len(ch)):
        a = ch[i]
        la = {int(lab[a]), int(other[a])} - {-1}
        for j in range(i + 1, len(ch)):
            b = ch[j]
            if ev.seg_lo[a] <= ev.seg_hi[b] and ev.seg_hi[a] >= ev.seg_lo[b] and la & {int(lab[b]), int(other[b])}:
                par[root(i)] = root(j)
    r = np.array([root(i) for i in range(len(ch))])
    return sorted((ch[r == u] for u in np.unique(r)), key=lambda g: ev.seg_lo[g].min())


def crossovers(ev: Evidence, lab, other):
    """Labellings that take ``other``'s labels over a run of consecutive parts (in time) of the segments where the two
    differ (``crossover_parts``). -> list of (description, labelling)."""
    parts = crossover_parts(ev, lab, other)
    nd = np.bincount(ev.seg, minlength=ev.n_seg)
    out = []
    for i in range(len(parts)):
        for j in range(i, len(parts)):
            g = np.concatenate(parts[i:j + 1])
            new = lab.copy()
            moved = np.zeros(ev.n_seg, bool)
            new[g] = other[g]
            moved[g] = True
            _repair_exclusivity(ev, new, moved, nd)
            out.append((f"crossover of parts {i + 1}-{j + 1} of {len(parts)} ({len(g)} segments)", new))
    return out


def pair_exchanges(ev: Evidence, lab, st: State):
    """Every two labelled horses exchange labels on every segment inside a window: the whole race, from a cut
    (a time where >= 2 labelled segments start together) to either end, or between consecutive cuts (up to 2 apart),
    where the two paths are within EXCH_S along and EXCH_L across at each interior cut boundary. Every generated
    labelling is repaired for per-frame exclusivity. -> list of (description, labelling)."""
    tg = st.tg
    lo = np.full(ev.n_seg, np.inf)
    hi = np.full(ev.n_seg, -np.inf)
    np.minimum.at(lo, ev.seg, ev.t)
    np.maximum.at(hi, ev.seg, ev.t)
    st_t, cnt = np.unique(np.round(lo[lab >= 0] * 5) / 5, return_counts=True)
    # All >= 3-segment cuts plus up to 8 largest 2-segment cuts so 2-horse crossings are covered cleanly
    c3 = st_t[cnt >= 3]
    c2 = st_t[cnt == 2]
    if len(c2) > 8:
        c2 = c2[np.linspace(0, len(c2) - 1, 8, dtype=int)]
    cuts = np.sort(np.r_[c3, c2])
    if len(cuts) > 16:
        cuts = cuts[np.linspace(0, len(cuts) - 1, 16, dtype=int)]
    t0, t1 = tg[0] - 1.0, tg[-1] + 1.0
    wins = [(t0, t1, ())] + [(c, t1, (c,)) for c in cuts] + [(t0, c, (c,)) for c in cuts]
    # Interior windows between consecutive cuts (catches temporary swaps that undo at a later cut)
    for i in range(len(cuts) - 1):
        if cuts[i + 1] - cuts[i] >= 1.5:
            wins.append((cuts[i], cuts[i + 1], (cuts[i], cuts[i + 1])))
    present = np.unique(lab[lab >= 0])
    nd = np.bincount(ev.seg, minlength=ev.n_seg)
    out, seen = [], {lab.tobytes()}
    for x0, x1, tcs in wins:
        inside = (lo >= x0 - 0.15) & (hi < x1 - 0.05)
        ks = [int(np.clip(np.searchsorted(tg, tc), 0, len(tg) - 1)) for tc in tcs]
        for ia, a in enumerate(present):
            ma = inside & (lab == a)
            for b in present[ia + 1:]:
                if any(abs(st.S[a, k] - st.S[b, k]) > EXCH_S or abs(st.L[a, k] - st.L[b, k]) > EXCH_L for k in ks):
                    continue
                mb = inside & (lab == b)
                if not (ma.any() or mb.any()):
                    continue
                new = lab.copy()
                new[ma], new[mb] = b, a
                _repair_exclusivity(ev, new, ma | mb, nd)
                key = new.tobytes()
                if key not in seen:
                    seen.add(key)
                    out.append((f"exchange #{ev.horses[a]}/#{ev.horses[b]} over {max(x0, tg[0]):.1f}-"
                                f"{min(x1, tg[-1]):.1f} s", new))
    return out


def _seg_bounds(ev: Evidence):
    lo = np.full(ev.n_seg, np.inf)
    hi = np.full(ev.n_seg, -np.inf)
    np.minimum.at(lo, ev.seg, ev.t)
    np.maximum.at(hi, ev.seg, ev.t)
    return lo, hi


def _seg_first_s(ev: Evidence):
    o = np.argsort(ev.t, kind="stable")
    first = np.full(ev.n_seg, -1)
    first[ev.seg[o[::-1]]] = o[::-1]
    return ev.s[first]


def tracker_chains(ev: Evidence):
    """Chains of segments joined by unambiguous tracker links (a link a -> b where a has no other outgoing link and b
    no other incoming one), through segments with P(horse) >= 0.5 only. -> (successor per segment, -1 none; list of
    chains, each a list of segments in time order)."""
    n = np.bincount(ev.seg, minlength=ev.n_seg)
    ph = np.bincount(ev.seg, ev.p_horse, ev.n_seg) / np.maximum(n, 1)
    succ = np.full(ev.n_seg, -1)
    pred = np.full(ev.n_seg, -1)
    if len(ev.links):
        la, lb = ev.links[:, 0].astype(int), ev.links[:, 1].astype(int)
        n_out, n_in = np.bincount(la, minlength=ev.n_seg), np.bincount(lb, minlength=ev.n_seg)
        for x, y in zip(la, lb):
            if n_out[x] == 1 and n_in[y] == 1 and ph[x] >= 0.5 and ph[y] >= 0.5:
                succ[x], pred[y] = y, x
    chains = []
    for h in np.flatnonzero((pred < 0) & (ph >= 0.5)):
        c = [int(h)]
        while succ[c[-1]] >= 0:
            c.append(int(succ[c[-1]]))
        chains.append(c)
    return succ, chains


def chain_moves(ev: Evidence, lab, st: State):
    """Moves of whole tracker chains (tracker_chains), carrying every linked continuation, clutter included. A chain
    is inconsistent where its label changes along it (a horse to another or to clutter); for each inconsistent chain c
    and the CHAIN_K chains whose boxes are closest to c's along the track in the frames within CHAIN_DT of its change
    point (median, within CHAIN_NEAR; a gate on detections and time overlap, not on the fitted paths): c's label carried over its continuation, the exchange of c's and d's labels and the two 3-cycles of c, d, e,
    over the whole chains (each takes the other's majority label) and from c's change point onwards. A horse that ends
    up on a moved chain loses its other overlapping segments. -> list of (description, labelling)."""
    lo, hi = _seg_bounds(ev)
    _succ, chains = tracker_chains(ev)
    nd = np.bincount(ev.seg, minlength=ev.n_seg)
    cid = np.full(ev.n_seg, -1)
    for i, c in enumerate(chains):
        cid[c] = i

    def major(c, segs=None):
        segs = c if segs is None else segs
        ls = lab[segs]
        if not (ls >= 0).any():
            return -1
        return int(np.bincount(ls[ls >= 0], weights=nd[segs][ls >= 0]).argmax())

    # per chain: frames and along-track positions of its boxes
    fr_t = dict(zip(ev.fr.tolist(), ev.t.tolist()))
    fr_s = {}
    for i, c in enumerate(chains):
        k = np.flatnonzero(np.isin(ev.seg, c))
        fr_s[i] = dict(zip(ev.fr[k].tolist(), ev.s[k].tolist()))
    incons = []
    for i, c in enumerate(chains):
        ls = lab[c]
        for q in range(1, len(c)):
            if ls[q] != ls[q - 1] and (ls[q] >= 0 or ls[q - 1] >= 0):
                incons.append((i, q))
                break
    out, seen = [], {lab.tobytes()}

    def near_chains(i, T):  # the CHAIN_K chains whose boxes are closest along the track to c's around its change
        fi = {f: x for f, x in fr_s[i].items() if abs(fr_t[f] - T) <= CHAIN_DT}
        res = []
        for j in range(len(chains)):
            if j == i:
                continue
            common = fi.keys() & fr_s[j].keys()
            if common:
                d = float(np.median([abs(fi[f] - fr_s[j][f]) for f in common]))
                if d <= CHAIN_NEAR:
                    res.append((d, j))
        return [j for _d, j in sorted(res)[:CHAIN_K]]

    def apply(assign):  # assign: {chain index: (segments, new label)}
        new = lab.copy()
        moved = np.zeros(ev.n_seg, bool)
        for segs, y in assign.values():
            new[segs] = y
            moved[segs] = True
        return _repair_exclusivity(ev, new, moved, nd)

    def add(desc, new):
        key = new.tobytes()
        if key not in seen:
            seen.add(key)
            out.append((desc, new))

    H = ev.horses
    for i, q in incons:
        c = chains[i]
        T = lo[c[q]]
        nb = near_chains(i, T)
        for whole in (True, False):
            def part(j):
                cj = chains[j]
                return cj if whole else [x for x in cj if lo[x] >= T - 0.11]
            segs_i = part(i)
            Li = major(c) if whole else (int(lab[c[q - 1]]) if lab[c[q - 1]] >= 0 else major(c))
            span = "whole chains" if whole else f"from {T:.1f} s"
            # c made consistent: its label carried over its continuation
            if Li >= 0:
                add(f"chain {i} carried as #{H[Li]} {span}", apply({i: (segs_i, Li)}))
            for a_, j in enumerate(nb):
                sj = part(j)
                if not sj:
                    continue
                Lj = major(chains[j], sj)
                if Lj == Li:
                    continue
                add(f"chain exchange {i}/{j} {span}", apply({i: (segs_i, Lj), j: (sj, Li)}))
                for e in nb[a_ + 1:]:
                    se = part(e)
                    if not se:
                        continue
                    Le = major(chains[e], se)
                    if len({Li, Lj, Le}) < 3:
                        continue
                    add(f"chain cycle {i}->{j}->{e} {span}", apply({i: (segs_i, Lj), j: (sj, Le), e: (se, Li)}))
                    add(f"chain cycle {i}->{e}->{j} {span}", apply({i: (segs_i, Le), e: (se, Lj), j: (sj, Li)}))
    return out


def single_relabels(ev: Evidence, lab, st: State):
    """Relabels of long segments (>= LONG_N detections; clutter ones with P(horse) >= 0.5): each segment, with its
    unambiguous tracker continuation (tracker_chains), to clutter or to every horse whose path is within REL_GATE along
    the track of the segment's first position; a horse's overlapping segments become clutter.
    -> list of (segment, label, labelling)."""
    succ, _chains = tracker_chains(ev)
    lo, hi = _seg_bounds(ev)
    n = np.bincount(ev.seg, minlength=ev.n_seg)
    ph = np.bincount(ev.seg, ev.p_horse, ev.n_seg) / np.maximum(n, 1)
    s0 = _seg_first_s(ev)
    tg = st.tg
    out = []
    for x in np.flatnonzero((n >= LONG_N) & ((lab >= 0) | (ph >= 0.5))):
        k = int(np.clip(np.searchsorted(tg, lo[x]), 0, len(tg) - 1))
        hs = np.flatnonzero(np.abs(st.S[:, k] - s0[x]) <= REL_GATE)
        segs = [int(x)]
        while succ[segs[-1]] >= 0:
            segs.append(int(succ[segs[-1]]))
        t0, t1 = ev.seg_lo[segs].min(), ev.seg_hi[segs].max()
        for y in list(hs) + [-1]:
            if y == lab[x] and all(lab[z] == y for z in segs):
                continue
            new = lab.copy()
            if y >= 0:
                new[(lab == y) & (ev.seg_lo <= t1) & (ev.seg_hi >= t0)] = -1
            new[segs] = y
            out.append((int(x), int(y), new))
    return out


def swap_moves(model: Model, st: State, lab):
    """Abreast-pair swaps: for two horses whose paths stay within ABREAST_S along and ABREAST_L across for >= ABREAST_T
    s, exchange their labels on every segment inside the stretch, widened to the nearest camera cuts (times where >= 3
    labelled segments start together) or the race's ends, and from there to the race's end or from its start.
    -> list of (description, labelling)."""
    ev, tg = model.ev, model.tg
    lo = np.full(ev.n_seg, np.inf)
    hi = np.full(ev.n_seg, -np.inf)
    np.minimum.at(lo, ev.seg, ev.t)
    np.maximum.at(hi, ev.seg, ev.t)
    st_t, cnt = np.unique(np.round(lo[lab >= 0] * 5) / 5, return_counts=True)
    cuts = np.r_[tg[0], st_t[cnt >= 3], tg[-1] + 1.0]
    out = []
    has = st.has_obs
    for a in range(model.H):
        for b in range(a + 1, model.H):
            if not (has[a] and has[b]):
                continue
            close = (np.abs(st.S[a] - st.S[b]) < ABREAST_S) & (np.abs(st.L[a] - st.L[b]) < ABREAST_L)
            if close.sum() * DT < ABREAST_T:
                continue
            edges = np.flatnonzero(np.diff(np.r_[0, close.astype(int), 0]))
            for r0, r1 in zip(edges[::2], edges[1::2]):
                if (r1 - r0) * DT < ABREAST_T:
                    continue
                w0 = cuts[cuts <= tg[r0]].max(initial=tg[0])
                w1 = cuts[cuts >= tg[r1 - 1]].min(initial=tg[-1] + 1.0)
                # the stretch itself, and the exchange carried on to the race's end or back to its start (two
                # horses that ran level may have been told apart wrongly for the rest of the race)
                for x0, x1 in ((w0, w1), (w0, tg[-1] + 1.0), (tg[0], w1)):
                    inside = (lo >= x0 - 0.15) & (hi < x1 - 0.05)
                    ma, mb = inside & (lab == a), inside & (lab == b)
                    if not (ma.any() or mb.any()):
                        continue
                    new = lab.copy()
                    new[ma] = b
                    new[mb] = a
                    _repair_exclusivity(ev, new, ma | mb)
                    if not np.array_equal(new, lab) and not any(np.array_equal(new, o) for _d, o in out):
                        out.append((f"swap #{ev.horses[a]}/#{ev.horses[b]} over {x0:.1f}-{x1:.1f} s", new))
    return out


def alternative_posterior(lab, alts, H):
    """Per segment P(label) (H + 1 columns, the last clutter) from a fixed alternative set around the kept labelling:
    weight 1 for the kept label, exp(-dJ / (2 T_PROB)) for each alternative's label on every segment it changes.
    ``alts``: list of (labelling, dJ). A segment no alternative changes has P 1 on its label."""
    S = len(lab)
    P = np.zeros((S, H + 1))
    P[np.arange(S), np.where(lab >= 0, lab, H)] = 1.0
    for alt, dj in alts:
        ch = np.flatnonzero(alt != lab)
        if len(ch):
            P[ch, np.where(alt[ch] >= 0, alt[ch], H)] += np.exp(-max(dj, 0.0) / (2.0 * T_PROB))
    return P / P.sum(1, keepdims=True)


def segment_moves(model: Model, lab, U):
    """Every single segment moved to a horse (the horse's segments overlapping it become clutter) or to clutter, where
    its unary at the state is less than SEG_SLACK above its current one. -> list of (description, labelling)."""
    ev = model.ev
    H = ev.horses
    out = []
    Uc = np.c_[U, np.zeros(len(U))]
    cur = Uc[np.arange(len(lab)), np.where(lab >= 0, lab, -1)]
    for k, y in zip(*np.nonzero(Uc < cur[:, None] + SEG_SLACK)):
        y = int(y) if y < model.H else -1
        if y == lab[k]:
            continue
        new = lab.copy()
        if y >= 0:
            new[(lab == y) & (ev.seg_lo <= ev.seg_hi[k]) & (ev.seg_hi >= ev.seg_lo[k])] = -1
        new[k] = y
        out.append((f"segment {k} -> {'#' + str(H[y]) if y >= 0 else 'clutter'}", new))
    return out


def polish_candidates(model: Model, st: State, lab, U, pool=()):
    """The polish's candidate labellings: ``pool`` (description, labelling) first; every single segment moved to a
    horse (its overlapping segments become clutter) or to clutter whose unary at the state is less than SEG_SLACK
    above its current one; the single relabels, pair exchanges, tracker-chain moves, abreast swaps, permutation moves
    and insertions at the state; distinct, each different from ``lab``. -> list of (description, labelling)."""
    ev = model.ev
    H = ev.horses
    cands = list(pool) + segment_moves(model, lab, U)
    cands += [(f"relabel seg {x} -> {'#' + str(H[y]) if y >= 0 else 'clutter'}", pm)
              for x, y, pm in single_relabels(ev, lab, st)]
    cands += pair_exchanges(ev, lab, st) + chain_moves(ev, lab, st) + swap_moves(model, st, lab)
    cands += [(f"permutation move at {T:.1f} s over {min(B, T):.1f}-{max(B, T):.1f} s", pm)
              for T, B, pm in permutation_moves(ev, lab)]
    cands += insertion_moves(model, st, lab)
    out, seen = [], {np.asarray(lab).tobytes()}
    for d, pm in cands:
        key = pm.tobytes()
        if key not in seen:
            seen.add(key)
            out.append((d, pm))
    return out



def alternatives(model: Model, lab, st: State):
    """The fixed alternative set around a labelling: the chain-aware single relabels of every segment with >= LONG_N
    detections (single_relabels) and the pair exchanges over the whole race, cut -> end and start -> cut
    (pair_exchanges). -> list of labellings."""
    return [pm for _x, _y, pm in single_relabels(model.ev, lab, st)] + [pm for _d, pm in pair_exchanges(model.ev, lab, st)]


