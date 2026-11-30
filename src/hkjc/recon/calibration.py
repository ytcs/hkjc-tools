"""Pure geometric, lateral-metre, distance-bias, and finish re-timing calibration helpers."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

# Lateral in metres: true = a + b(x) * render_lat, x = d - home_straight_length.
# Continuous piecewise-linear ramp between home straight (x <= 0) and far (x >= 400 m).
LAT_MAP = (-0.019562873395157165, 0.645046455287541)
LAT_B_FAR = 0.5390915106662988
LAT_RAMP = (0.0, 400.0)
LAT_M_SEGMENTS = {
    ("ST", "disc"): ("straight", "bend", "home"),
    ("ST", "silk"): ("start", "straight", "bend", "home"),
    ("HV", "disc"): ("start", "straight"),
    ("HV", "silk"): ("straight", "bend"),
}
LAT_M_START = 6.0  # s after the first render frame: start segment
LAT_M_DATES = ("20260107", "20270731")
LAT_M_DISC_FROM = "20260901"

# Render metric bias step between last visible boundary and withheld finish line, by render style (m)
FINISH_STEP = {"silk": 1.07, "circle": 0.0}
CLOCK_MIN_HORSES = 3


def line_withheld(bnd, cum) -> bool:
    """True when the finish line (d = 0) is absent from the visible official boundaries."""
    if not bnd or bnd[-1] != 0.0:
        return True
    return not any(np.isfinite(c[-1]) for c in cum.values())


def lat_b(d, home_straight: float) -> np.ndarray:
    """Lateral-metre map slope b at distance-to-go ``d`` (continuous, piecewise linear in d)."""
    x = np.asarray(d, float) - home_straight
    x0, x1 = LAT_RAMP
    w = np.clip((x1 - x) / (x1 - x0), 0.0, 1.0)
    bh, bf = LAT_MAP[1], LAT_B_FAR
    return np.where(w >= 1.0, bh, np.where(w <= 0.0, bf, bf + (bh - bf) * w))


def lat_m_segment(d, t, t_r0: float, geometry, course: str) -> np.ndarray:
    """Segment label per node: 'start', 'bend', 'home', 'straight', or '' outside the race."""
    d, t = np.asarray(d, float), np.asarray(t, float)
    bend = np.array([geometry.is_bend(v) if np.isfinite(v) else False for v in d.ravel()], bool).reshape(d.shape)
    seg = np.where(bend, "bend", np.where(d < geometry.home_straight(course), "home", "straight"))
    seg = np.where(t < t_r0 + LAT_M_START, "start", seg)
    return np.where((t >= t_r0) & (d >= 0.0), seg, "")


def lat_m_scope(d, t, t_r0: float, info) -> np.ndarray:
    """True at nodes where the lateral-metre map is validated and defined."""
    d = np.asarray(d, float)
    lo, hi = LAT_M_DATES
    if not (info.surface == "turf" and info.geometry.handedness != "straight" and lo <= info.date <= hi):
        return np.zeros(d.shape, bool)
    segs = LAT_M_SEGMENTS.get((info.venue, "disc" if info.date >= LAT_M_DISC_FROM else "silk"), ())
    return np.isin(lat_m_segment(d, t, t_r0, info.geometry, info.course), list(segs))


def lat_metres(path, t_r0: float, info) -> dict:
    """{'lat_m', 'sd_lat_m'} for ``path`` inside ``lat_m_scope``, NaN outside."""
    d = info.distance - path.s
    b = lat_b(d, info.geometry.home_straight(info.course))
    m = lat_m_scope(d, path.t, t_r0, info)
    return {"lat_m": np.where(m, LAT_MAP[0] + b * path.lat, np.nan), "sd_lat_m": np.where(m, b * path.sd_l, np.nan)}


def registration_shift(bias, distance: float, v_line: float) -> float:
    """Shift (s) of the label-free finish registration's clock into fuse_final's bias-shifted render frame."""
    return -float(np.interp(distance, *bias)) / v_line


def official_clock_offset(t_cam: dict, official: dict, min_horses: int = CLOCK_MIN_HORSES):
    """Median shift (s) putting finish-camera crossing times on the official clock, or None if too few horses."""
    dt = [official[h] - t for h, t in t_cam.items() if np.isfinite(official.get(h, np.nan))]
    return float(np.median(dt)) if len(dt) >= min_horses else None


def finish_warp(tl: float, tf: float, wf: float, t: np.ndarray) -> np.ndarray:
    """Strictly increasing C1 map t -> w: identity up to ``tl``, cubic Hermite from (tl, tl) to (tf, wf), linear after."""
    from scipy.interpolate import CubicHermiteSpline

    m = (wf - tl) / (tf - tl)
    d0 = min(1.0, 3.0 * m)
    seg = CubicHermiteSpline([tl, tf], [tl, wf], [d0, m])(np.clip(t, tl, tf))
    return np.where(t <= tl, t, np.where(t >= tf, wf + m * (t - tf), seg))


def section_warp(kt: np.ndarray, kw: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Strictly increasing C1 map t -> w: identity up to ``kt[0]``, monotone cubic Hermite through ``(kt, kw)``
    with unit entry slope ``w'(kt[0]) = 1`` (exact C1 join to identity), linear continuation after ``kt[-1]``."""
    from scipy.interpolate import CubicHermiteSpline

    h = np.diff(kt)
    m = np.diff(kw) / h
    d = np.empty_like(kt)
    d[0] = min(1.0, 3.0 * m[0])
    d[-1] = m[-1]
    if len(m) > 1:
        w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
        d[1:-1] = (w1 + w2) / (w1 / m[:-1] + w2 / m[1:])
        # Fritsch-Carlson clamp for guaranteed monotonicity on every sub-interval
        for i in range(len(m)):
            alpha, beta = d[i] / m[i], d[i + 1] / m[i]
            r2 = alpha * alpha + beta * beta
            if r2 > 9.0:
                tau = 3.0 / np.sqrt(r2)
                if i > 0:
                    d[i] *= tau
                d[i + 1] *= tau
    seg = CubicHermiteSpline(kt, kw, d)(np.clip(t, kt[0], kt[-1]))
    return np.where(t <= kt[0], t, np.where(t >= kt[-1], kw[-1] + d[-1] * (t - kt[-1]), seg))


def monotone_warp(kt: np.ndarray, kw: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Strictly increasing C1 Fritsch-Butland (PCHIP) cubic Hermite warp through knots (kt -> kw)."""
    from scipy.interpolate import CubicHermiteSpline

    h = np.diff(kt)
    m = np.diff(kw) / h
    d = np.empty_like(kt)
    d[0], d[-1] = m[0], m[-1]
    if len(m) > 1:
        w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
        d[1:-1] = (w1 + w2) / (w1 / m[:-1] + w2 / m[1:])
    w = CubicHermiteSpline(kt, kw, d)(np.clip(t, kt[0], kt[-1]))
    w = np.where(t < kt[0], kw[0] + d[0] * (t - kt[0]), w)
    return np.where(t > kt[-1], kw[-1] + d[-1] * (t - kt[-1]), w)


# Soft dead-zone (s) for interior 200 m sub-split retiming (matches the 0.04 s official quantization step)
SUB_DEAD_ZONE = 0.04
SUB_SLOPE_BOUNDS = (0.82, 1.22)


def official_retime(paths: dict, info, tie_step: float) -> tuple[dict, dict]:
    """Locally C1-warp each horse's last section (t >= tl at 400 m) so its line crossing matches the official
    photo-finish time and any large (> SUB_DEAD_ZONE) 200 m AVV bend-exit lag is smoothly removed."""
    bnd, cum = info.official_boundaries()
    spts, scum = info.official_subsplits()
    fin = info.official_finish()
    placing = info.official_placing()
    default_place = max(placing.values(), default=0) + 1
    D = info.distance

    # Visible 200 m sub-split index (hidden automatically by MaskedRace when 400 m, finish, or subsplit is masked)
    sub200_idx = next((i for i, b in enumerate(spts) if abs(float(b) - 200.0) < 1.0), None)

    targets = {h: ([0.0], [c[-1]]) for h, c in cum.items() if bnd and bnd[-1] == 0.0 and np.isfinite(c[-1])}
    for h, ft in fin.items():
        targets.setdefault(h, ([0.0], [ft]))

    # Equal official finish times (0.01 s resolution) keep official placing order inside the interval
    groups: dict[float, list[int]] = {}
    for h in fin:
        if h in targets and targets[h][0] and targets[h][0][-1] == 0.0 and np.isfinite(targets[h][1][-1]):
            groups.setdefault(round(targets[h][1][-1], 2), []).append(h)
    for tie in groups.values():
        places = sorted({placing.get(h, default_place) for h in tie})
        for h in tie:
            targets[h][1][-1] += places.index(placing.get(h, default_place)) * tie_step

    out, warp = {}, {}
    for h, p in paths.items():
        if h not in targets:
            out[h] = p
            continue
        bnd_h, c = targets[h]
        s_mono = np.maximum.accumulate(p.s)
        kt, kw = [float(p.t[0])], [float(p.t[0])]
        for b, tc in zip(bnd_h, c):
            if not np.isfinite(tc) or not (s_mono[0] < D - b <= s_mono[-1]):
                continue
            tp = float(np.interp(D - b, s_mono, p.t))
            if tp > kt[-1] and tc > kw[-1]:
                kt.append(tp)
                kw.append(float(tc))
        if len(kt) < 2:
            out[h] = p
            continue
        kt_a, kw_a = np.array(kt), np.array(kw)
        tl = float(np.interp(D - bnd[-2], s_mono, p.t)) if len(bnd) >= 2 and s_mono[0] < D - bnd[-2] else None
        if tl is not None and tl < kt_a[-1] and tl < kw_a[-1]:
            w = None
            if sub200_idx is not None and h in scum and np.isfinite(scum[h][sub200_idx]):
                tc2 = float(scum[h][sub200_idx])
                if s_mono[0] < D - 200.0 <= s_mono[-1]:
                    tp2 = float(np.interp(D - 200.0, s_mono, p.t))
                    r2 = tc2 - tp2
                    if tl + 1.0 < tp2 < kt_a[-1] - 1.0 and abs(r2) > SUB_DEAD_ZONE:
                        kw2 = tp2 + float(np.sign(r2)) * (abs(r2) - SUB_DEAD_ZONE)
                        m1 = (kw2 - tl) / (tp2 - tl)
                        m2 = (kw_a[-1] - kw2) / (kt_a[-1] - tp2)
                        lo_m, hi_m = SUB_SLOPE_BOUNDS
                        if lo_m <= m1 <= hi_m and lo_m <= m2 <= hi_m:
                            kt3 = np.array([tl, tp2, kt_a[-1]])
                            kw3 = np.array([tl, kw2, kw_a[-1]])
                            w = section_warp(kt3, kw3, p.t)
            if w is None:
                w = finish_warp(tl, kt_a[-1], kw_a[-1], p.t)
        else:
            w = monotone_warp(kt_a, kw_a, p.t)
        warp[h] = float(np.max(np.abs(kw_a - kt_a)))
        out[h] = replace(
            p,
            s=np.interp(p.t, w, p.s),
            lat=np.interp(p.t, w, p.lat),
            sd_s=np.interp(p.t, w, p.sd_s),
            sd_l=np.interp(p.t, w, p.sd_l),
        )
    return out, warp


def metric_bias(paths: dict, info, render_style, finish_step: dict | None = None):
    """(s at visible boundaries, shared render metric bias m) or None.

    ``render_style`` may be a string or a zero-arg callable (evaluated lazily only when the finish is withheld).
    """
    from .validate import crossing

    step = FINISH_STEP if finish_step is None else finish_step
    bnd, cum = info.official_boundaries()
    D = info.distance
    bs = []
    for j, bd in enumerate(bnd):
        r = []
        for h, c in cum.items():
            p = paths.get(h)
            if p is None or not np.isfinite(c[j]):
                continue
            tr = crossing(p.t, D - p.s, p.sd_s, bd)
            if np.isfinite(tr):
                v = np.interp(tr, p.t[1:], np.diff(p.s) / np.diff(p.t))
                r.append((tr - c[j]) * v)
        bs.append((D - bd, float(np.median(r)) if len(r) >= 3 else np.nan))
    fin_hidden = line_withheld(bnd, cum)
    bs = [(sb, b) for sb, b in bs if np.isfinite(b)]
    if not bs:
        return None
    if fin_hidden:
        st = render_style() if callable(render_style) else render_style
        bs.append((float(D), bs[-1][1] + step[st]))
    sb, b = np.array(bs).T
    o = np.argsort(sb)
    return sb[o], b[o]


def axis_anchors(bias, info) -> list[float]:
    """Measured shared-axis anchor positions (excluding a withheld finish line's prior step)."""
    if bias is None:
        return []
    sb = [float(x) for x in bias[0]]
    if line_withheld(*info.official_boundaries()):
        sb = [x for x in sb if x != float(info.distance)]
    return sb
