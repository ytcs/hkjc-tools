"""Segment unary costs, O(n) band-Cholesky kinematic predictives, rank-count votes, and link-aggregated MILP."""

from __future__ import annotations

import hashlib
import sys
import time

import numpy as np
from scipy.special import ndtr

from .constants import (
    EPS_LIST,
    INF,
    LIST_RATE,
    MAX_RANK,
    MILP_MEMO_MAX,
    MILP_NODE_LIMIT,
    MILP_STATS,
    P_AHEAD_UNSEEN,
    P_DROP,
    SIG_AB,
    _MILP_MEMO,
    _add_cpu,
)
from .evidence import Evidence, _view_frame_idx, segment_base
from .state import Model, State, _interp

def kin_costs(model: Model, st: State, seg_lab):
    """(segments x horses) exact block predictive -2 log-likelihood ratio of each segment's chunks against each horse's
    posterior, along-track and lateral: for its current owner with the segment left out; for a horse holding other
    segments that overlap it in time, with those segments' chunks left out (one-horse refit). Computed directly in O(n)
    on the bandwidth-2 precision bands via ``nbk.kin_costs_coord``."""
    from .. import nbk

    ev, tg = model.ev, model.tg
    S, H = ev.n_seg, model.H
    out = np.zeros((S, H))
    kc = model.__dict__.get("_kin_static")
    if kc is None:
        order = np.argsort(ev.ch_seg, kind="stable")
        offs = np.r_[0, np.cumsum(np.bincount(ev.ch_seg, minlength=S))].astype(np.int64)
        kk, ww = _interp(tg, ev.ch_t)
        kc = model._kin_static = (
            offs,
            np.ascontiguousarray(kk[order], np.int64),
            np.ascontiguousarray(ww[order], np.float64),
            np.ascontiguousarray(ev.ch_s[order], np.float64),
            np.ascontiguousarray(1.0 / ev.ch_sds[order], np.float64),
            np.ascontiguousarray(ev.ch_l[order], np.float64),
            np.ascontiguousarray(1.0 / ev.ch_sdl[order], np.float64),
            np.ascontiguousarray(ev.seg_lo, np.int64),
            np.ascontiguousarray(ev.seg_hi, np.int64),
            np.ascontiguousarray(ev.forbid, np.bool_),
        )
    offs, k0, w0, ys, inv_sds, yl, inv_sdl, seg_lo, seg_hi, forbid = kc
    lab = np.ascontiguousarray(seg_lab, np.int64)
    tc = time.process_time()
    nbk.kin_costs_coord(
        np.ascontiguousarray(st.As, np.float64),
        np.ascontiguousarray(st.S, np.float64),
        offs, k0, w0, ys, inv_sds, seg_lo, seg_hi, lab, forbid, out,
    )
    tc = _add_cpu("unaries: along-track kin", tc)
    nbk.kin_costs_coord(
        np.ascontiguousarray(st.Al, np.float64),
        np.ascontiguousarray(st.L, np.float64),
        offs, k0, w0, yl, inv_sdl, seg_lo, seg_hi, lab, forbid, out,
    )
    _add_cpu("unaries: lateral kin", tc)
    return out


def list_votes(model: Model, st: State | None, seg_lab):
    """(segments x horses) the list's rank-count vote: per detection i and listed horse h at slot r,
    -2 log(N P(slot r = h | i is h)), with the count of horses ahead of i identity-free: every other detection
    weighted by its P(horse) (by 1 when labelled, 0 when clutter, once labels exist) and every runner without a
    detection in the frame by its posterior P(ahead); omitted runners count for nothing, a frozen row says nothing.
    Unlisted horses (full rows): -2 log(P(rank > 8) / ((N-8)/N))."""
    ev, L = model.ev, model.Lr
    H, S = model.H, ev.n_seg
    out = np.zeros((S, H))
    if not len(L.tau):
        return out
    lab_det = seg_lab[ev.seg] if seg_lab is not None else None
    need = min(MAX_RANK, H)
    # a slot whose adjacent pair facts are in their order-wrong state places its horse uninformatively;
    # cap attenuation in the assignment step so an erroneously tripped fault chain never silences a fix
    pws = np.zeros(L.slots.shape)
    St = model.St
    if st is not None and getattr(st, "pw", None) is not None and len(St.a):
        ext = St.ext if St.ext is not None else np.zeros(len(St.a), bool)
        adj = (~St.unl) & (~ext)
        for off in (0, 1):
            np.maximum.at(pws, (St.row[adj], St.slot[adj] + off), np.minimum(st.pw[adj], 0.80))
    # Cache static frame-to-list-row alignment per (ev, L) identity
    lv_cache = model.__dict__.get("_lv_static")
    if lv_cache is None or lv_cache[0] is not L or lv_cache[1] is not ev:
        part = (L.partner if L.partner is not None else np.zeros((H, H), bool)).any(1)
        eps_h = 1.0 - (1.0 - EPS_LIST) * (1.0 - P_DROP) ** part.astype(float)
        fr, t, s = ev.fr, ev.t, ev.s
        o = np.argsort(fr, kind="stable")
        bnd = np.r_[0, np.flatnonzero(np.diff(fr[o])) + 1, len(o)]
        fj, fr_row = [], []
        for a, b in zip(bnd[:-1], bnd[1:]):
            j = o[a:b]
            tf_i = t[j[0]]
            r = int(np.argmin(np.abs(L.tau - tf_i)))
            if abs(L.tau[r] - tf_i) > 0.15:
                continue
            fj.append(j)
            fr_row.append(r)
        if not fj:
            lv_cache = (L, ev, None)
        else:
            F = len(fj)
            nd = np.array([len(j) for j in fj])
            D = int(nd.max())
            jj = np.zeros((F, D), int)
            dm = np.arange(D)[None, :] < nd[:, None]
            for i, j in enumerate(fj):
                jj[i, : len(j)] = j
            rr = np.array(fr_row)
            tf = t[jj[:, 0]]
            sj = np.where(dm, s[jj], 0.0)
            sl = L.slots[rr]
            lv_cache = (L, ev, (eps_h, F, D, jj, dm, rr, tf, sj, sl))
        model._lv_static = lv_cache
    if lv_cache[2] is None:
        return out
    eps_h, F, D, jj, dm, rr, tf, sj, sl = lv_cache[2]
    ok = 1.0 - (st.pf[rr] if st is not None else model.pf0[rr])  # (F,)
    omit = st.om[:, rr].T if st is not None else np.zeros((F, H))  # (F, H)
    if st is None or lab_det is None:
        w = np.where(dm, ev.p_horse[jj], 0.0)
        n_un = np.maximum(0, H - (np.where(dm, ev.p_horse[jj], 0.0) >= 0.5).sum(1))
        und = np.where(np.arange(H)[None, None, :] < n_un[:, None, None], P_AHEAD_UNSEEN, 0.0)
        und = np.broadcast_to(und, (F, D, H))
    else:
        lj = np.where(dm, lab_det[jj], -1)
        w = np.where(lj >= 0, 1.0 - np.take_along_axis(omit, np.maximum(lj, 0), 1), 0.0)
        seen = np.zeros((F, H), bool)
        fi, di = np.nonzero(lj >= 0)
        seen[fi, lj[fi, di]] = True
        k, ww = _interp(model.tg, tf)
        mu = (st.S[:, k] * (1 - ww) + st.S[:, k + 1] * ww).T  # (F, H)
        sdv = st.sdS[:, k].T
        unp = ndtr((mu[:, None, :] - sj[:, :, None]) / np.sqrt(sdv[:, None, :] ** 2 + SIG_AB**2))
        unp = unp * (1 - omit)[:, None, :]
        bl = np.full((F, D, H), P_AHEAD_UNSEEN) * (1 - omit)[:, None, :]
        # columns per frame: the unseen horses with a path (ascending), then those without (ascending), then nothing
        is_un = ~seen & st.has_obs[None, :]
        is_bl = ~seen & ~st.has_obs[None, :]
        key = np.where(is_un, 0, np.where(is_bl, 1, 2)) * H + np.arange(H)[None, :]
        cols = np.argsort(key, axis=1, kind="stable")  # (F, H)
        val = np.where(is_un[:, None, :], unp, np.where(is_bl[:, None, :], bl, 0.0))
        und = np.take_along_axis(val, np.broadcast_to(cols[:, None, :], (F, D, H)), 2)
    pa = ndtr((sj[:, None, :] - sj[:, :, None]) / SIG_AB) * w[:, None, :]
    pa[:, np.arange(D), np.arange(D)] = 0.0
    pa = np.where(dm[:, None, :], pa, 0.0)
    probs = np.concatenate([pa, und], 2)  # F x D x (D + H); padded columns are 0 (no-ops in the recursion)
    # Poisson-binomial count of horses ahead, per detection
    cnt = np.zeros((F, D, H + 1))
    cnt[:, :, 0] = 1.0
    for q in range(probs.shape[2]):
        p = probs[:, :, q:q + 1]
        cnt[:, :, 1:] = cnt[:, :, 1:] * (1 - p) + cnt[:, :, :-1] * p
        cnt[:, :, 0] *= 1 - p[:, :, 0]
    cnt /= np.maximum(cnt.sum(2, keepdims=True), 1e-300)
    for h in range(H):  # per runner its votes over the frames, accumulated in the frame loop's order (frame, slot)
        rows_v, rows_f, rows_q = [], [], []
        for q in range(need):
            on = np.flatnonzero(sl[:, q] == h)
            if not len(on):
                continue
            e, wq = eps_h[h], pws[rr[on], q]
            okq = ok[on][:, None]
            P = okq * ((1 - wq)[:, None] * ((1 - e) * cnt[on, :, q] + e / H) + wq[:, None] / H) + (1 - okq) / H
            rows_v.append(-2.0 * np.log(P * H))
            rows_f.append(on)
            rows_q.append(np.full(len(on), q))
        if H > MAX_RANK:
            unl = np.flatnonzero(L.full[rr] & ~(sl[:, :need] == h).any(1))
            if len(unl):
                base = (H - MAX_RANK) / H
                pb = cnt[unl, :, MAX_RANK:].sum(2)
                oh = omit[unl, h][:, None]
                okq = ok[unl][:, None]
                P = okq * ((1 - oh) * ((1 - EPS_LIST) * pb + EPS_LIST * base) + oh * base) + (1 - okq) * base
                rows_v.append(-2.0 * np.log(P / base))
                rows_f.append(unl)
                rows_q.append(np.full(len(unl), need))
        if not rows_v:
            continue
        fv, qv, vv = np.concatenate(rows_f), np.concatenate(rows_q), np.concatenate(rows_v)
        o2 = np.lexsort((qv, fv))
        fv, vv = fv[o2], vv[o2]
        m_ = dm[fv]
        np.add.at(out[:, h], ev.seg[jj[fv]][m_], vv[m_])
    return LIST_RATE * out



def _digest(*arrays) -> bytes:
    h = hashlib.sha256()
    for a in arrays:
        if a is None:
            h.update(b"none")
            continue
        a = np.ascontiguousarray(a)
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.digest()


def milp(U, ev: Evidence, allow=None):
    """min sum U x - sum link rewards z over x[segment, horse] binary (a segment has at most one horse; leaving it
    out is clutter, cost 0), one segment per horse per frame, z[link, horse] <= x at both ends. A pair whose cost
    exceeds every link reward its segment could collect is never in an optimum and gets no variable. Results are
    memoised by a digest of every input (U, allow, the links, the segments' frame spans, the exclusions)."""
    key = _digest(U, allow, ev.links, ev.seg_lo, ev.seg_hi, ev.forbid)
    hit = _MILP_MEMO.get(key)
    if hit is not None:
        return hit.copy()
    pkg = sys.modules.get(__package__)
    solve_fn = getattr(pkg, "_milp_solve", _milp_solve) if pkg is not None else _milp_solve
    out = solve_fn(U, ev, allow)
    if len(_MILP_MEMO) >= MILP_MEMO_MAX:
        _MILP_MEMO.clear()
    _MILP_MEMO[key] = out.copy()
    return out


def _milp_solve(U, ev: Evidence, allow=None):
    from scipy.optimize import Bounds, LinearConstraint, milp as _milp

    S = U.shape[0]
    prob = _milp_problem(U, ev, allow)
    if prob is None:
        return np.full(S, -1)
    c, A, ub, vs, vh = prob
    nx = len(vs)
    t0 = time.perf_counter()
    res = _milp(c, constraints=LinearConstraint(A, -np.inf, ub), integrality=np.ones(len(c)), bounds=Bounds(0, 1),
                options=dict(node_limit=MILP_NODE_LIMIT))
    gap, nodes = getattr(res, "mip_gap", None), getattr(res, "mip_node_count", None)
    MILP_STATS.append((int(res.status), np.nan if gap is None else float(gap), -1 if nodes is None else int(nodes),
                       time.perf_counter() - t0))
    if res.x is None:
        raise RuntimeError(f"segment MILP failed: {res.message}")
    out = np.full(S, -1)
    on = np.round(res.x[:nx]) > 0.5
    out[vs[on]] = vh[on]
    return out


def _milp_problem(U, ev: Evidence, allow=None):
    """The segment MILP's arrays: objective c over the x (segment, horse) then z (link, horse) variables, the
    constraint matrix A (CSR) with upper bounds ub (rows: one horse per segment, one segment per horse per frame, z <= x
    at both link ends, link aggregation), and the x variables' segments and horses; None without any variable."""
    from scipy.sparse import coo_matrix

    S, H = U.shape
    links = ev.links
    reward = np.zeros(S)
    if len(links):
        np.add.at(reward, links[:, 0].astype(int), links[:, 2])
        np.add.at(reward, links[:, 1].astype(int), links[:, 2])
    ok = np.isfinite(U) & (U < INF / 2) & (~ev.forbid) & (U <= reward[:, None])
    if allow is not None:
        ok &= allow
    vs, vh = np.nonzero(ok)  # x variables
    nx = len(vs)
    if not nx:
        return None
    vid = np.full((S, H), -1)
    vid[vs, vh] = np.arange(nx)
    rows, cols = [vs.copy()], [np.arange(nx)]  # one horse per segment
    r = S
    lo, hi = np.asarray(ev.seg_lo), np.asarray(ev.seg_hi)
    # one segment per horse per frame: per first frame x of a segment (ascending), per horse (ascending), the variables
    # of the segments covering x (ascending), when there are at least two
    xs = np.unique(lo)
    cover = (lo[None, :] <= xs[:, None]) & (hi[None, :] >= xs[:, None])  # (frames x, segments)
    has = cover[:, :, None] & (vid >= 0)[None, :, :]  # (x, segment, horse)
    keep = has.sum(1) > 1  # (x, horse) rows that exist
    ex, eh, es = np.nonzero(has.transpose(0, 2, 1) & keep[:, :, None])  # entries in (x, horse, segment) order
    row_id = np.cumsum(keep.ravel()) - 1
    rows.append(r + row_id[ex * H + eh])
    cols.append(vid[es, eh])
    r += int(keep.sum())
    n_ub1 = r
    # z only where both ends can hold the horse, in (link, horse) order
    la, lb = links[:, 0].astype(int) if len(links) else np.zeros(0, int), links[:, 1].astype(int) if len(links) else \
        np.zeros(0, int)
    zl, zh = np.nonzero((vid[la] >= 0) & (vid[lb] >= 0)) if len(links) else (np.zeros(0, int), np.zeros(0, int))
    zc = -links[zl, 2] if len(links) else np.zeros(0)
    za, zb = vid[la[zl], zh], vid[lb[zl], zh]
    nz = len(zl)
    zi = nx + np.arange(nz)
    if nz:
        rr = r + np.arange(2 * nz)
        rows += [rr, rr]
        cols += [np.repeat(zi, 2), np.ravel(np.c_[za, zb])]
        r += 2 * nz
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    vals = np.ones(len(rows))
    if nz:
        vals[-2 * nz:] = -1.0  # the x entries of the link rows
    # link aggregation (valid, tightens the LP): a segment's links with one horse to partners that pairwise overlap in
    # frames can hold that horse at most once together, so their z sum to at most the segment's x (greedy cliques of
    # partners, in order of first frame); groups (segment, horse) in order of their first link, forward then backward
    ar, ac, av = [], [], []
    for own, other in ((la[zl], lb[zl]), (lb[zl], la[zl])):
        code = own * H + zh
        order = np.argsort(code, kind="stable")
        bnd = np.r_[0, np.flatnonzero(np.diff(code[order])) + 1, nz]
        firsts = [(order[i], i, j) for i, j in zip(bnd[:-1], bnd[1:]) if j - i > 1]
        for _f, i, j in sorted(firsts):
            mem = order[i:j]
            part = other[mem]
            o2 = np.lexsort((mem, lo[part]))
            rest = list(zip(part[o2].tolist(), mem[o2].tolist()))
            a_, h_ = int(own[mem[0]]), int(zh[mem[0]])
            while len(rest) > 1:
                cl, kp = [rest[0]], []
                for p in rest[1:]:
                    if all(lo[p[0]] <= hi[q[0]] and lo[q[0]] <= hi[p[0]] for q in cl):
                        cl.append(p)
                    else:
                        kp.append(p)
                rest = kp
                if len(cl) > 1:
                    ar += [r] * (len(cl) + 1)
                    ac += [nx + k for _b, k in cl] + [vid[a_, h_]]
                    av += [1.0] * len(cl) + [-1.0]
                    r += 1
    if ar:
        rows, cols, vals = np.r_[rows, ar], np.r_[cols, ac], np.r_[vals, av]
    A = coo_matrix((vals, (rows, cols)), shape=(r, nx + nz)).tocsr()
    c = np.r_[U[vs, vh], np.asarray(zc, float)]
    return c, A, np.r_[np.ones(n_ub1), np.zeros(r - n_ub1)], vs, vh


def unaries(model: Model, st: State, seg_lab):
    """The assignment step's increments of J per (segment, horse), relative to clutter, at the state: the kinematic
    block (``kin_costs``: one-horse refits), the list's rank-count vote, the detection terms, the segment base, reads
    and silk."""
    ev = model.ev
    lab = np.asarray(seg_lab)
    U = kin_costs(model, st, lab)
    tc = time.process_time()
    U = U + list_votes(model, st, lab)
    tc = _add_cpu("unaries: list votes", tc)
    U += segment_base(ev)[:, None] + ev.read_cost + ev.silk_cost
    if st.c_un is not None:  # detection terms: a labelled frame instead of a (possibly in-view) missed one
        fi = _view_frame_idx(ev)
        for h in range(model.H):
            U[:, h] += np.bincount(ev.seg, st.c_lab[h, fi] - st.c_un[h, fi], ev.n_seg)
    U[ev.forbid] = INF
    _add_cpu("unaries: detection terms, base", tc)
    return U

