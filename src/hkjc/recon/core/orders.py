"""Running-order list statements, pairwise order likelihood, and exact HMM fault chains."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from .constants import (
    EPS_LIST,
    LAG,
    LIST_RATE,
    MAX_RANK,
    OMIT_MARGIN,
    P_DROP,
    P_FROZEN_IN,
    P_FROZEN_STAY,
    P_OMIT_IN,
    P_OMIT_STAY,
    P_WRONG_IN,
    P_WRONG_STAY,
    SIG_AB,
)

@dataclass
class ListRows:
    tau: np.ndarray  # race time the row describes (render tick time - LAG)
    slots: np.ndarray  # (R, 8) runner column index, -1 unread / not a runner
    full: np.ndarray  # every slot the field fills read, distinct runners
    same: np.ndarray  # identical to the previous full row
    partner: np.ndarray | None = None  # (H, H) bool: runner columns whose numbers are dropped-digit partners


def drop_partners(horses) -> np.ndarray:
    """(H, H) bool: numbers one of which contains the other's digits (1 <-> 11, 12, ...; 2 <-> 12), a list read that
    can be the other with a digit dropped."""
    s = [str(int(h)) for h in horses]
    return np.array([[a != b and (a in b or b in a) for b in s] for a in s], bool).reshape(len(s), len(s))


def list_rows(leg, t_of_frame, horses) -> ListRows:
    """legend rows (frame, 8 slot numbers; masked reads are 0) -> ListRows on the race clock."""
    col = {int(h): c for c, h in enumerate(horses)}
    H = len(horses)
    need = min(MAX_RANK, H)
    if leg is None or not len(leg):
        z = np.zeros(0)
        return ListRows(z, np.zeros((0, MAX_RANK), int), z.astype(bool), z.astype(bool), drop_partners(horses))
    leg = leg[np.argsort(leg[:, 0], kind="stable")]
    tau = t_of_frame(leg[:, 0]) - LAG
    sl = np.vectorize(lambda x: col.get(int(x), -1))(leg[:, 1:1 + MAX_RANK])
    sl = sl.reshape(len(leg), MAX_RANK)
    sl[:, need:] = -1
    rd = sl[:, :need] >= 0
    full = rd.all(1) & np.array([len(set(r[:need].tolist())) == need for r in sl])
    same = np.zeros(len(sl), bool)
    last = None
    for i in range(len(sl)):
        if full[i]:
            same[i] = last is not None and np.array_equal(sl[i], sl[last])
            last = i
    keep = rd.any(1)
    return ListRows(tau[keep], sl[keep], full[keep], same[keep], drop_partners(horses))


def _hmm(log_e0, log_e1, p_in, p_stay):
    """Two-state chains (0 = ok, 1 = fault) starting in 0, one per row of ``log_e0`` / ``log_e1`` (C x n, or one chain
    as a 1-d array); exact O(C*n) sequential forward-backward via Numba. -> (log Z per chain, P(fault) per chain and
    step)."""
    from .. import nbk

    e0 = np.ascontiguousarray(np.atleast_2d(log_e0), dtype=np.float64)
    e1 = np.ascontiguousarray(np.atleast_2d(log_e1), dtype=np.float64)
    C, n = e0.shape
    if not n:
        return (0.0, np.zeros(0)) if np.ndim(log_e0) == 1 else (np.zeros(C), np.zeros((C, 0)))
    lz, post = nbk.hmm_batch(e0, e1, float(p_in), float(p_stay))
    return (float(lz[0]), post[0]) if np.ndim(log_e0) == 1 else (lz, post)


def _p_order(d, eps=EPS_LIST):
    """P(stated order | the ahead-minus-behind gap d) with the misread mixture (``eps`` per fact or one value);
    -> (p, -2 log p, d/dd, d2/dd2)."""
    u = d / SIG_AB
    phi = np.exp(-0.5 * u * u) / np.sqrt(2 * np.pi)
    P = ndtr(u)
    p = (1 - eps) * P + 0.5 * eps
    f = -2.0 * np.log(p)
    g = -2.0 * (1 - eps) * phi / (SIG_AB * p)
    h = 2.0 * (1 - eps) * phi * u / (SIG_AB**2 * p) + 0.5 * g * g
    return p, f, g, np.maximum(h, 0.0)


def _f_order(d, eps):
    """-2 log P(stated order | gap d) alone (``_p_order``'s second output)."""
    return -2.0 * np.log((1 - eps) * ndtr(d / SIG_AB) + 0.5 * eps)


@dataclass
class Statements:
    """Pairwise order statements of the list: horse a ahead of horse b at time tau (row r)."""

    row: np.ndarray
    tau: np.ndarray
    a: np.ndarray
    b: np.ndarray
    unl: np.ndarray  # bool: an unlisted horse (b) behind the last listed (a)
    eps: np.ndarray = None  # per fact misread probability (EPS_LIST, more where a read has a dropped-digit partner)
    pair: np.ndarray = None  # per adjacent fact: its unordered pair's order-wrong chain (-1: unlisted facts)
    slot: np.ndarray = None  # the list slot of a (adjacent facts: b sits in slot + 1)


def statements(L: ListRows, H: int) -> Statements:
    """The list rows' pairwise facts: adjacent read slots, and on full rows the last listed horse ahead of every
    unlisted runner; per fact its misread probability: EPS_LIST, and P_DROP more for each of its two horses whose list
    read can be a dropped-digit partner's number (a listed horse with partners; an unlisted runner that partners a
    read of the row)."""
    rr, aa, bb, uu, kk, qq = [], [], [], [], [], []
    need = min(MAX_RANK, H)
    P = L.partner if L.partner is not None else np.zeros((H, H), bool)
    pr = P.any(1)
    for i in range(len(L.tau)):
        sl = L.slots[i, :need]
        for q in range(need - 1):
            if sl[q] >= 0 and sl[q + 1] >= 0 and sl[q] != sl[q + 1]:
                rr.append(i)
                aa.append(sl[q])
                bb.append(sl[q + 1])
                uu.append(False)
                kk.append(int(pr[sl[q]]) + int(pr[sl[q + 1]]))
                qq.append(q)
        if L.full[i] and H > MAX_RANK:
            read = sl[sl >= 0]
            for u in sorted(set(range(H)) - set(sl.tolist())):
                rr.append(i)
                aa.append(sl[need - 1])
                bb.append(u)
                uu.append(True)
                kk.append(int(pr[sl[need - 1]]) + int(P[u, read].any()))
                qq.append(need - 1)
    rr = np.array(rr, int)
    aa, bb, uu = np.array(aa, int), np.array(bb, int), np.array(uu, bool)
    eps = 1.0 - (1.0 - EPS_LIST) * (1.0 - P_DROP) ** np.array(kk, float)
    pair = np.full(len(rr), -1)
    if (~uu).any():
        key = np.minimum(aa, bb) * H + np.maximum(aa, bb)
        pair[~uu] = np.unique(key[~uu], return_inverse=True)[1].ravel()
    return Statements(rr, L.tau[rr] if len(rr) else np.zeros(0), aa, bb, uu, eps, pair, np.array(qq, int))


def list_chains(L: ListRows, St: Statements, f_stmt, H, delta=None):
    """Fault chains at the statements' -2 log p ``f_stmt`` (``delta``: their ahead-minus-behind gaps), each fact's
    likelihood taken relative to a clearly kept order (q = p / p_max).
    - The list-level frozen chain acts on the adjacent facts: a frozen row (only a row identical to the previous full
      row can be one) makes each adjacent fact a coin flip (1/2).
    - One order-wrong chain per unordered pair the list states adjacent, over that pair's adjacent facts in row order:
      in the wrong state the pair's stated order says nothing (a coin flip), so a list that misplaces a horse for a
      stretch costs the chain's entry, not every fact (emission: the ratio to the kept order, weighted by the row's
      P(not frozen)).
    - One omission chain per horse over every list row on its unlisted facts: an omitted horse explains being ahead of
      the last listed horse by more than OMIT_MARGIN (likelihood max(q(d), 1 - q(d + OMIT_MARGIN))), so a horse level
      with the last listed one gains nothing from the omitted state and the list keeps ordering it; a listed horse is
      not omitted, unless its read can be a dropped-digit partner's number (then at P_DROP).
    -> (J_list, P(frozen) per row, P(omitted) per (horse, row), P(order wrong) per fact (0 for unlisted facts))."""
    R = len(L.tau)
    st_cache = getattr(St, "_lc_cache", None)
    if st_cache is None or st_cache[0] != (R, H):
        eps = St.eps if St.eps is not None else np.full(len(St.a), EPS_LIST)
        pmax = 1.0 - 0.5 * eps
        log_pmax = np.log(pmax)
        adj = ~St.unl
        ka = np.flatnonzero(adj)
        ku = np.flatnonzero(St.unl)
        n_adj = np.bincount(St.row[adj], minlength=R) if R else np.zeros(0)
        e_fz = np.where(L.same, LIST_RATE * n_adj * np.log(0.5), -690.0) if R else np.zeros(0)
        pair_csr = None
        if len(ka) and St.pair is not None:
            o = ka[np.argsort(St.pair[ka], kind="stable")]
            cnt = np.bincount(St.pair[o])
            offs = np.r_[0, np.cumsum(cnt)].astype(np.int64)
            log_half_o = np.log(0.5 / pmax[o])
            pair_csr = (o, offs, St.row[o], log_half_o)
        e1_base = None
        if R and len(ku):
            e1_base = np.zeros((H, R))
            part = (L.partner if L.partner is not None else np.zeros((H, H), bool)).any(1)
            for q in range(L.slots.shape[1]):
                sl = L.slots[:, q]
                m = sl >= 0
                e1_base[sl[m], np.flatnonzero(m)] = np.where(
                    part[sl[m]], max(np.log(P_DROP), -690.0) if P_DROP > 0 else -690.0, -690.0
                )
        st_cache = ((R, H), eps, pmax, log_pmax, adj, ku, e_fz, pair_csr, e1_base)
        St._lc_cache = st_cache
    _key, eps, pmax, log_pmax, adj, ku, e_fz, pair_csr, e1_base = st_cache
    lp = -0.5 * np.asarray(f_stmt) - log_pmax
    e_ok = LIST_RATE * np.bincount(St.row[adj], lp[adj], R) if R else np.zeros(0)
    lz_f, pf = _hmm(e_ok, e_fz, P_FROZEN_IN, P_FROZEN_STAY)
    ok = 1.0 - pf
    om = np.zeros((H, R))
    pw = np.zeros(len(St.a))
    lz_w = 0.0
    if pair_csr is not None:
        from .. import nbk

        o, offs, row_o, log_half_o = pair_csr
        e1_flat = np.ascontiguousarray(LIST_RATE * ok[row_o] * (log_half_o - lp[o]), dtype=np.float64)
        lz_w, post_flat = nbk.hmm_ragged_e1(e1_flat, offs, P_WRONG_IN, P_WRONG_STAY)
        pw[o] = post_flat
    if not R or not len(ku):
        return -2.0 * (lz_f + lz_w), pf, om, pw
    d = np.zeros(len(St.a)) if delta is None else np.asarray(delta)
    q_far = 1.0 - _p_order(d[ku] + OMIT_MARGIN, eps[ku])[0] / pmax[ku]
    l_om = np.maximum(lp[ku], np.log(np.maximum(q_far, 1e-300)))
    e0 = np.zeros((H, R))
    e1 = e1_base.copy()
    w_ku = LIST_RATE * ok[St.row[ku]]
    np.add.at(e0, (St.b[ku], St.row[ku]), lp[ku] * w_ku)
    np.add.at(e1, (St.b[ku], St.row[ku]), l_om * w_ku)
    lz, om = _hmm(e0, e1, P_OMIT_IN, P_OMIT_STAY)
    return -2.0 * (lz_f + lz_w + float(lz.sum())), pf, om, pw


