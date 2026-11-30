"""Multistart alternating MILP + joint state descent, bounded polish, end step, and posterior probability output."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np

from .assignment import list_votes, milp, unaries
from .constants import (
    DESCENTS,
    END_N,
    END_P1,
    END_ROUNDS,
    END_STEPS,
    EXACT_TAIL,
    INF,
    LIST_SPLIT,
    MILP_NODE_LIMIT,
    MILP_STATS,
    MIN_GAIN,
    PART_CPU,
    POLISH_STEPS,
    POST_BAND,
    POST_FULL,
    POST_K,
    POST_PRUNE,
    REFIT_ROUNDS,
    REFIT_TOP,
    SWEEP_TOP,
    TAIL_SLACK,
)
from .evidence import _repair_exclusivity, label_terms
from .moves import (
    Refit,
    alternative_posterior,
    alternatives,
    crossover_parts,
    crossovers,
    polish_candidates,
    segment_moves,
)
from .orders import ListRows
from .state import Model, State, evaluate

@dataclass
class Result:
    seg_lab: np.ndarray
    state: State
    U: np.ndarray
    marg: np.ndarray | None  # None for a solve asked for no marginals
    log: list
    ends: list = field(default_factory=list)  # the DESCENTS lowest alternation ends (labellings)



def end_step(model: Model, lab, st: State, inits, look, extra_s=None, extra_l=None, s_shift=None, log=print,
             partners=(), wholes=(), polish=None, last_rf=None):
    """The final product's end step at the solve's best end. Whole-labelling candidates first: every complete
    labelling in ``wholes`` (the companion solve's final labelling, each start) gets a full state step (``look``); the
    lowest is kept when J falls by more than MIN_GAIN, then ``polish`` (the solve's bounded polish) descends from it.
    Init crossovers: every single part
    (``crossover_parts``) of the labelling against each init labelling, and every single part and every run of two
    consecutive parts against each partner labelling (``partners``: the companion solve's), the END_N lowest in closed form
    (``Refit.score_quick``) re-scored by one-horse refits (``Refit.score`` without sweeps), the lowest refit given a
    full state step (``look``) and kept when J falls by more than MIN_GAIN; again from a kept labelling, END_ROUNDS
    rounds at most. Then the finish: the single-segment moves (``segment_moves``), the REFIT_TOP - END_P1 lowest in
    closed form and the END_P1 lowest by ``Refit.score_p1`` (filled to REFIT_TOP distinct from the closed-form order)
    re-scored by refits, the lowest refit given a full state step and kept when J falls by more than MIN_GAIN,
    END_STEPS steps at most. -> (labelling, state)."""
    ev = model.ev
    best = None
    for x in wholes:
        x = np.asarray(x)
        if len(x) != ev.n_seg or np.array_equal(x, lab):
            continue
        sx = look(x)
        if sx.J < st.J - MIN_GAIN and (best is None or sx.J < best[1].J):
            best = (x, sx)
    if best is not None:
        n_ch, j0 = int((best[0] != lab).sum()), st.J
        lab, st = best[0].copy(), best[1]
        if polish is not None:
            lab, st = polish(lab, st)
        log(f"   core: end step whole-labelling candidate: {n_ch} segments, J {j0:.1f} -> {best[1].J:.1f}, "
            f"polished to {st.J:.1f}")
    rf = last_rf[0] if last_rf and last_rf[0].st is st and np.array_equal(last_rf[0].lab, lab) else None

    def get_rf():
        nonlocal rf
        if rf is None or rf.st is not st or not np.array_equal(rf.lab, lab):
            rf = Refit(model, st, lab, extra_s, extra_l, s_shift)
            if last_rf is not None:
                last_rf[:] = [rf]
        return rf

    tried = set()
    for rnd in range(END_ROUNDS):
        parts = []
        nd = np.bincount(ev.seg, minlength=ev.n_seg)
        for x, runs in [(x, 1) for x in inits] + [(x, 2) for x in partners]:
            ps = crossover_parts(ev, lab, x)
            for i in range(len(ps)):
                for j in range(i, min(i + runs, len(ps))):
                    g = np.concatenate(ps[i:j + 1])
                    new = lab.copy()
                    moved = np.zeros(ev.n_seg, bool)
                    new[g] = x[g]
                    moved[g] = True
                    _repair_exclusivity(ev, new, moved, nd)
                    if new.tobytes() not in tried:
                        tried.add(new.tobytes())
                        parts.append(new)
        if not parts:
            break
        rf = get_rf()
        q = np.array([rf.score_quick(pm) for pm in parts])
        top = np.argsort(q, kind="stable")[:END_N]
        i = int(top[int(np.argmin([rf.score(parts[j], sweeps=False) for j in top]))])
        st2 = look(parts[i])
        if st2.J >= st.J - MIN_GAIN:
            break
        log(f"   core: end step init crossover {rnd + 1} ({len(parts)} parts): {int((parts[i] != lab).sum())} segments, "
            f"J {st.J:.1f} -> {st2.J:.1f}")
        lab, st = parts[i], st2
    for k in range(END_STEPS):
        cands = [pm for _d, pm in segment_moves(model, lab, unaries(model, st, lab))]
        if not cands:
            break
        rf = get_rf()
        oq = np.argsort([rf.score_quick(pm) for pm in cands], kind="stable")
        op = np.argsort([rf.score_p1(pm) for pm in cands], kind="stable")
        sel = list(dict.fromkeys([int(i) for i in oq[:REFIT_TOP - END_P1]] + [int(i) for i in op[:END_P1]]))
        for i in oq[REFIT_TOP - END_P1:]:
            if len(sel) >= REFIT_TOP:
                break
            if int(i) not in sel:
                sel.append(int(i))
        i = sel[int(np.argmin([rf.score(cands[j], sweeps=False) for j in sel]))]
        st2 = look(cands[i])
        if st2.J >= st.J - MIN_GAIN:
            break
        log(f"   core: end step finish {k + 1}: {int((cands[i] != lab).sum())} segments, J {st.J:.1f} -> {st2.J:.1f}")
        lab, st = cands[i], st2
    return lab, st



def solve(model: Model, start=(), extra_s=None, extra_l=None, s_shift=None, log=print, polish=True, final=True,
          partners=(), shared_state=None):
    """Global solve. Starts: five init MILPs (list votes with reads and silk; list votes; reads and silk; the list
    rows of alternate LIST_SPLIT s blocks of each parity with reads and silk) and the caller's labellings. Every start
    alternates: the exact MILP assignment over segments on unaries at the current state (one-horse-refit kinematic
    block), then a full state step of its proposal, kept when J falls by more than MIN_GAIN, until the MILP returns the
    current labelling or its proposal raises J (REFIT_ROUNDS proposals at most per descent). The DESCENTS lowest
    distinct alternation ends then descend with a bounded polish (POLISH_STEPS full state steps at most per descent):
    candidates (the pool: the rejected proposal's label-connected parts; single segments whose unaries prefer another
    label; the move generators' labellings) scored by one-horse refits (generator candidates first in closed form,
    ``Refit.score_quick``, the REFIT_TOP lowest of those by refits), the SWEEP_TOP lowest again with Gauss-Seidel
    sweeps over their horses; the predicted-negative ones with disjoint horses go together into one full state step,
    on rejection the single best ones one at a time, then the round's other predicted-negative ones whose horses no
    accepted change touched; an accepted step resumes the alternation. Then the lowest end descends again with the
    crossover runs toward every other end (``crossovers``) as its pool, while that lowers J. The pre-solve without
    the finish camera (``polish`` False) keeps the lowest alternation end; its DESCENTS lowest alternation ends are
    further starts of the solve after it. The final product (``final``) then takes the end step (``end_step``: whole
    candidates from the companion's final labelling and every start, then crossovers against the five init labellings
    and the companion) and the probability output."""
    ev = model.ev
    memo = {}
    last_rf = []  # the latest polish round's Refit (its state and memoised one-horse refits)
    cnt = dict(full=0, rounds=0, steps=0, acc_r=0, acc_p=0)
    cpu = dict(state=0.0, unaries=0.0, milp=0.0, scores=0.0)
    pol = dict(candidates=0.0, refit_setup=0.0, closed_form=0.0, refits=0.0, sweeps=0.0)  # parts of cpu["scores"]
    q_count = [0, 0]  # closed-form horse terms requested / memo hits
    part0 = dict(PART_CPU)
    n_milp0 = len(MILP_STATS)

    def look(labs):  # the state step from scratch: J a function of the labelling alone
        key = np.asarray(labs).tobytes()
        if key in memo:
            return memo[key]
        if shared_state is not None and key in shared_state:
            # ch_scat enters J only through label_terms; reuse the scatter-independent state (exact)
            base_st = shared_state[key]
            st_ = copy.copy(base_st)
            st_.parts = dict(base_st.parts)
            J_lab = label_terms(ev, labs)
            st_.parts["J_lab"] = J_lab
            st_.J = st_.parts["J_s"] + st_.parts["J_lat"] + st_.parts["J_list"] + J_lab + st_.parts["J_det"]
            memo[key] = st_
            return st_
        t0 = time.process_time()
        st_ = evaluate(model, labs, extra_s, extra_l, s_shift=s_shift)
        cpu["state"] += time.process_time() - t0
        cnt["full"] += 1
        memo[key] = st_
        if shared_state is not None:
            shared_state[key] = st_
        return st_

    hist = []
    # inits: MILPs on the list votes with reads and silk, the list votes alone, reads and silk alone, and the list
    # rows of alternate LIST_SPLIT s blocks (each parity) with reads and silk (a list stretch the full vote gets wrong
    # can be outvoted only from a start that leaves it out); then the caller's labellings
    lv0 = list_votes(model, None, None)
    app = ev.read_cost + ev.silk_cost
    vot = [("init", lv0 + app), ("list-only init", lv0), ("appearance-only init", app)]
    for par in (0, 1):
        keep = (np.floor(model.Lr.tau / LIST_SPLIT).astype(int) % 2) == par
        m2 = copy.copy(model)
        m2.Lr = ListRows(model.Lr.tau, np.where(keep[:, None], model.Lr.slots, -1), model.Lr.full & keep,
                         model.Lr.same & keep)
        vot.append((f"split-list init {par}", list_votes(m2, None, None) + app))
    inits = []
    for name, U0 in vot:
        U0 = np.array(U0, float)
        U0[ev.forbid] = INF
        inits.append((name, milp(np.where(U0 < 0, U0, 0.0) - 1e-3 * (U0 < 0), ev, allow=U0 < 0)))
    nd_all = np.bincount(ev.seg, minlength=ev.n_seg)
    inits += [(f"start {k + 1}", _repair_exclusivity(ev, np.asarray(o).copy(), np.ones(ev.n_seg, bool), nd_all))
              for k, o in enumerate(start)]
    ucache = {}

    def unaries_of(st_, labs):
        key = (id(st_), np.asarray(labs).tobytes())
        if key not in ucache or ucache[key][0] is not st_:
            ucache.clear()
            t0 = time.process_time()
            ucache[key] = (st_, unaries(model, st_, labs))
            cpu["unaries"] += time.process_time() - t0
        return ucache[key][1]

    def descend(lab, st, pool, polish=polish):
        rounds = steps = 0
        pcache, pkeys_h = {}, {}  # polish scores by candidate change, and the horses each changes

        def changed(a, b):  # forget the polish scores of candidates touching horses whose labels changed
            ch = np.flatnonzero(a != b)
            hs = (set(a[ch].tolist()) | set(b[ch].tolist())) - {-1}
            for kk in [kk for kk, v in pkeys_h.items() if v & hs]:
                del pkeys_h[kk], pcache[kk]

        fresh = bool(pool)
        while True:
            while not fresh and rounds < REFIT_ROUNDS:  # alternation: exact assignment, joint state step
                U = unaries_of(st, lab)
                t0 = time.process_time()
                prop = milp(U, ev)
                cpu["milp"] += time.process_time() - t0
                if np.array_equal(prop, lab):
                    log(f"   core: assignment fixed point at J {st.J:.1f}")
                    break
                rounds += 1
                cnt["rounds"] += 1
                st2 = look(prop)
                nch = int((prop != lab).sum())
                if st2.J < st.J - MIN_GAIN:
                    log(f"   core: round {rounds}: {nch} segments relabelled, J {st.J:.1f} -> {st2.J:.1f} "
                        f"{_fmt(st2.parts)}")
                    hist.append((f"round {rounds}", st2.J, nch))
                    cnt["acc_r"] += 1
                    changed(lab, prop)
                    lab, st = prop, st2
                    continue
                log(f"   core: round {rounds}: proposal ({nch} segments) raised J ({st2.J:.1f}); its parts to the "
                    f"polish")
                pool = [(f"part of round {rounds}'s proposal: {d}", pm) for d, pm in crossovers(ev, lab, prop)]
                break
            if not polish or steps >= POLISH_STEPS:
                break
            U = unaries_of(st, lab)
            pool = list({pm.tobytes(): (d, pm) for d, pm in pool
                         if pm.tobytes() not in memo and not np.array_equal(pm, lab)}.values())
            npool = len(pool)
            t0 = time.process_time()
            cands = polish_candidates(model, st, lab, U, pool)
            cands = cands[:npool] + [(d, pm) for d, pm in cands[npool:] if pm.tobytes() not in memo]
            t1 = time.process_time()
            pol["candidates"] += t1 - t0
            if not cands:
                break
            rf = Refit(model, st, lab, extra_s, extra_l, s_shift)
            last_rf[:] = [rf]
            lab_r = lab
            # a candidate's score is kept from an earlier polish round while none of its horses changed since
            keys, hsets, pred, todo = [], [], np.zeros(len(cands)), []
            for i, (_d, pm) in enumerate(cands):
                ch = np.flatnonzero(pm != lab)
                keys.append((ch.tobytes(), lab[ch].tobytes(), pm[ch].tobytes()))
                hsets.append(set(lab[ch].tolist()) | set(pm[ch].tolist()))
                if keys[-1] in pcache:
                    pred[i] = pcache[keys[-1]]
                else:
                    todo.append(i)
            todo = np.array(todo, int)
            gen = todo[todo >= npool]  # the pool (listed first) is refit-scored whole: the closed form misjudges
            # multi-horse moves
            t2 = time.process_time()
            pol["refit_setup"] += t2 - t1
            for i in gen:
                pred[i] = rf.score_quick(cands[i][1])
            t3 = time.process_time()
            pol["closed_form"] += t3 - t2
            q_count[0] += rf.q_calls
            q_count[1] += rf.q_hits
            for i in np.r_[todo[todo < npool], gen[np.argsort(pred[gen], kind="stable")[:REFIT_TOP]]].astype(int):
                pred[i] = rf.score(cands[i][1], sweeps=False)
            t4 = time.process_time()
            pol["refits"] += t4 - t3
            for i in todo[np.argsort(pred[todo], kind="stable")[:SWEEP_TOP]]:
                pred[i] = rf.score(cands[i][1])
            pol["sweeps"] += time.process_time() - t4
            for i in todo:
                pcache[keys[i]] = pred[i]
                pkeys_h[keys[i]] = hsets[i]
            cpu["scores"] += time.process_time() - t0
            neg = [i for i in np.argsort(pred, kind="stable") if pred[i] < -MIN_GAIN]
            log(f"   core: polish at J {st.J:.1f}: {len(cands)} candidates, {len(todo)} scored, {len(neg)} predicted "
                f"to lower J" + (f" (best {pred[neg[0]]:+.1f}: {cands[neg[0]][0]})" if neg else ""))
            if not neg and len(todo) < len(cands):  # kept scores may be stale: all scored afresh before ending
                pcache.clear()
                pkeys_h.clear()
                fresh = True
                continue
            pool, fresh = [], False
            tail = not neg
            if tail:  # none predicted to lower J: the EXACT_TAIL best scores within TAIL_SLACK get full steps
                neg = [i for i in np.argsort(pred, kind="stable") if pred[i] < TAIL_SLACK][:EXACT_TAIL]
                if not neg:
                    break
            # the predicted-negative candidates with disjoint horses and segments, together
            batch, used_h, used_s = [], set(), np.zeros(len(lab), bool)
            for i in neg if not tail else []:
                ch = np.flatnonzero(cands[i][1] != lab)
                hs = set(lab[ch].tolist()) | set(cands[i][1][ch].tolist())
                hs.discard(-1)
                if hs & used_h or used_s[ch].any():
                    continue
                batch.append(i)
                used_h |= hs
                used_s[ch] = True
            trials = []
            if len(batch) > 1:
                comb = lab.copy()
                for i in batch:
                    ch = cands[i][1] != lab
                    comb[ch] = cands[i][1][ch]
                trials.append((f"{len(batch)} disjoint candidates together (predicted {pred[batch].sum():+.1f})",
                               comb, None))
            trials += [(f"{cands[i][0]} (predicted {pred[i]:+.1f})", cands[i][1], keys[i]) for i in neg]
            moved = False
            for desc, pm, kk in trials:
                if steps >= POLISH_STEPS:
                    break
                if pm.tobytes() in memo:
                    continue
                steps += 1
                cnt["steps"] += 1
                st2 = look(pm)
                if st2.J < st.J - MIN_GAIN:
                    log(f"   core: polish step {steps}: {desc}, {int((pm != lab).sum())} segments, J {st.J:.1f} -> "
                        f"{st2.J:.1f} {_fmt(st2.parts)}")
                    hist.append((f"polish {steps}", st2.J, int((pm != lab).sum())))
                    cnt["acc_p"] += 1
                    changed(lab, pm)
                    lab, st = pm, st2
                    moved = True
                    break
                log(f"   core: polish step {steps}: {desc} raised J ({st2.J:.1f})")
                if kk is not None:  # a rejected change is not tried again while its horses keep their labels
                    pcache[kk] = np.inf
            if not moved:
                break
            # the round's other predicted-negative candidates whose horses no accepted change touched, each applied
            # on the current labelling
            touched = set(np.unique(np.r_[lab_r[lab_r != lab], lab[lab_r != lab]]).tolist()) - {-1}
            for i in neg:
                if steps >= POLISH_STEPS:
                    break
                if hsets[i] - {-1} & touched:
                    continue
                ch = np.flatnonzero(cands[i][1] != lab_r)
                pm = lab.copy()
                pm[ch] = cands[i][1][ch]
                if pm.tobytes() in memo:
                    continue
                steps += 1
                cnt["steps"] += 1
                st2 = look(pm)
                if st2.J < st.J - MIN_GAIN:
                    log(f"   core: polish step {steps}: {cands[i][0]} (predicted {pred[i]:+.1f}), {len(ch)} segments, "
                        f"J {st.J:.1f} -> {st2.J:.1f}")
                    hist.append((f"polish {steps}", st2.J, len(ch)))
                    cnt["acc_p"] += 1
                    changed(lab, pm)
                    touched |= hsets[i] - {-1}
                    lab, st = pm, st2
                else:
                    pcache[keys[i]] = np.inf
        return lab, st

    starts, done = [], set()
    for name, lab0 in inits:
        if lab0.tobytes() in done:
            continue
        done.add(lab0.tobytes())
        st0 = look(lab0)
        hist.append((name, st0.J, int((lab0 >= 0).sum())))
        log(f"   core: {name} J {st0.J:.1f} ({int((lab0 >= 0).sum())}/{ev.n_seg} segments labelled)")
        starts.append((name, lab0, st0))
    alt = []  # every start's alternation end (no polish); the DESCENTS lowest distinct ends are polished
    for name, lab0, st0 in starts:
        la, sa = descend(lab0, st0, [], polish=False)
        log(f"   core: {name} alternates to J {sa.J:.1f}")
        if all(not np.array_equal(la, o[1]) for o in alt):
            alt.append((name, la, sa))
    alt.sort(key=lambda x: x[2].J)
    ends = []
    for name, la, sa in alt[:DESCENTS] if polish else alt[:1]:
        e = descend(la, sa, []) if polish else (la, sa)
        if polish:
            log(f"   core: {name}'s end polishes to J {e[1].J:.1f}")
        if all(not np.array_equal(e[0], o[0]) for o in ends):
            ends.append(e)
    lab, st = min(ends, key=lambda e: e[1].J)
    others = [e for e in ends if not np.array_equal(e[0], lab)]
    while polish and others:  # the lowest end with the crossover runs toward the other ends as its pool
        pool = [(f"crossover toward an end at J {sb.J:.1f}: {d}", pm)
                for lb, sb in others for d, pm in crossovers(ev, lab, lb)]
        lab2, st2 = descend(lab, st, pool)
        if st2.J >= st.J - MIN_GAIN:
            break
        log(f"   core: crossovers J {st.J:.1f} -> {st2.J:.1f}")
        lab, st = lab2, st2
        others = [e for e in others if not np.array_equal(e[0], lab)]
    if polish and final:
        t0 = time.process_time()
        prt = [np.asarray(x) for x in partners if len(x) == ev.n_seg]
        lab, st = end_step(model, lab, st, [x for _n, x in inits[:len(vot)]], look, extra_s, extra_l, s_shift, log,
                           prt, wholes=prt + [x for _n, x in inits], polish=lambda la, sa: descend(la, sa, []),
                           last_rf=last_rf)
        log(f"   core: end step CPU s {time.process_time() - t0:.1f}")
    ms = MILP_STATS[n_milp0:]
    stopped = [(round(g, 4), round(w)) for stt, g, _nd, w in ms if stt == 1]
    log(f"   core: MILPs solved {len(ms)}: stopped at the {MILP_NODE_LIMIT}-node limit {len(stopped)}"
        + (f" (gap, wall s: {stopped})" if stopped else "")
        + (f"; max nodes {max(nd for _s, _g, nd, _w in ms)}, max gap {max(g for _s, g, _n, _w in ms):.2e}, max wall "
           f"{max(w for _s, _g, _n, w in ms):.1f} s, max root-solved wall "
           f"{max((w for _s, _g, nd, w in ms if nd <= 1), default=0.0):.1f} s" if ms else ""))
    log("   core: state and unaries CPU s by part " + ", ".join(f"{k} {v - part0.get(k, 0.0):.1f}"
                                                            for k, v in PART_CPU.items()))
    log("   core: polish scores CPU s " + ", ".join(f"{k} {v:.1f}" for k, v in pol.items())
        + f"; closed-form horse terms {q_count[0]}, memo hits {q_count[1]}")
    log(f"   core: end J {st.J:.1f}; {len(ends)} start ends; alternation proposals {cnt['rounds']} (kept "
        f"{cnt['acc_r']}), polish steps {cnt['steps']} (kept {cnt['acc_p']}), full state steps {cnt['full']}; CPU s "
        + ", ".join(f"{k} {v:.1f}" for k, v in cpu.items()))
    U = unaries_of(st, lab)
    ends = [a[1] for a in alt[:DESCENTS]]
    if not (polish and final):  # a pre-solve or a product whose probabilities nothing reads
        return Result(lab, st, U, None, hist, ends)
    t0 = time.process_time()
    rf = last_rf[0] if last_rf and last_rf[0].st is st and np.array_equal(last_rf[0].lab, lab) else None
    known = {k: v.J for k, v in memo.items()}
    marg, _alts = probability_output(model, lab, extra_s, extra_l, s_shift, st=st, rf=rf, known=known, log=log)
    log(f"   core: probability output CPU s {time.process_time() - t0:.1f}")
    return Result(lab, st, U, marg, hist, ends)



def probability_output(model: Model, lab, extra_s=None, extra_l=None, s_shift=None, st=None, rf=None, known=None,
                       log=print):
    """Per segment P(label) for a final labelling and its evidence, independent of how the labelling was found: the
    alternatives (alternatives()) screened in closed form (Refit.score_quick); those screened at most POST_PRUNE
    re-screened by their one-horse-refit scores without sweeps (Refit.score); a full state step from scratch for those
    screened below POST_BAND and for the POST_K lowest screened below POST_FULL (``known``: labelling bytes -> J of
    full state steps already taken); combined by alternative_posterior at T_PROB. ``rf``: a Refit at (lab, st) to reuse.
    -> (P (segments x H + 1), list of (labelling, dJ))."""
    lab = np.asarray(lab)
    if st is None:
        st = evaluate(model, lab, extra_s, extra_l, s_shift=s_shift)
    known = {} if known is None else known
    alts = alternatives(model, lab, st)
    if rf is None:
        rf = Refit(model, st, lab, extra_s, extra_l, s_shift)
    qd = np.array([rf.score_quick(pm) for pm in alts])
    near = np.flatnonzero(qd <= POST_PRUNE)
    for i in near:
        qd[i] = rf.score(alts[i], sweeps=False)
    low = np.argsort(qd, kind="stable")[:POST_K]
    full = set(low[qd[low] < POST_FULL].tolist()) | set(np.flatnonzero(qd < POST_BAND).tolist())
    dj = qd.tolist()
    n_new = 0
    for i in sorted(full):
        J = known.get(alts[i].tobytes())
        if J is None:
            J = evaluate(model, alts[i], extra_s, extra_l, s_shift=s_shift).J
            n_new += 1
        dj[i] = J - st.J
    log(f"   core: probabilities from {len(alts)} alternatives ({len(near)} refit-scored, {len(full)} with a full "
        f"state step, {n_new} new)")
    pairs = list(zip(alts, dj))
    return alternative_posterior(lab, pairs, model.H), pairs


def _fmt(parts):
    return "(" + ", ".join(f"{k} {v:.0f}" for k, v in parts.items()) + ")"
