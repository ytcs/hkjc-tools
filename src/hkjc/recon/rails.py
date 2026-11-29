"""Rails, track frame and distance metric on the static world map: racing rail -> (s, lateral) coordinates.

Rails are extracted once from the mosaic (horses averaged out) as ridge peaks on normal profiles at
stations along the smoothed camera path, linked across stations by dynamic programming. The racing
(movable) rail is the first thin bright ridge just inside the innermost horses. The inner side is the
right of travel (HK turf racing is clockwise; see ``inner_side``). Map units are world px; d(s) converts
to metres to go.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def resample_path(C: np.ndarray, step: float, smooth: float = 60.0):
    """Smooth an ordered 2-D path and resample at uniform arclength ``step``.
    Returns P (N,2), T (N,2) unit tangents, s (N,) arclength."""
    from scipy.ndimage import gaussian_filter1d

    d = np.r_[0, np.cumsum(np.hypot(*np.diff(C, axis=0).T))]
    keep = np.r_[True, np.diff(d) > 1e-6]
    C, d = C[keep], d[keep]
    s = np.arange(0, d[-1], step)
    P = np.c_[np.interp(s, d, C[:, 0]), np.interp(s, d, C[:, 1])]
    sig = smooth / step
    P = np.c_[
        gaussian_filter1d(P[:, 0], sig, mode="nearest"),
        gaussian_filter1d(P[:, 1], sig, mode="nearest"),
    ]
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    return P, T, s


def inner_sign(T: np.ndarray) -> int:
    """+1 if the track turns to the RIGHT of travel on average (clockwise in image coords), else -1.
    The right normal of tangent (tx,ty) in y-down image coords is (-ty, tx)."""
    cross = T[:-1, 0] * T[1:, 1] - T[:-1, 1] * T[1:, 0]  # >0 = turning right (y down)
    return 1 if cross.sum() > 0 else -1


def inner_side(T: np.ndarray, handedness: str | None = None) -> int:
    """The racing rail's side of travel (+1 right / clockwise, -1 left / anti-clockwise).
    On a turning course: the measured turning sign of the camera path (ovals turn 2.7-8.8 rad; every
    oval measures +1). On a straight (``is_straight``) the turning sign is noise, so it comes from
    ``handedness`` ("left"/"anti..." -> -1, else +1: on the HKJC straight stall 1 is right of travel)."""
    if not is_straight(T):
        return inner_sign(T)
    return -1 if (handedness or "").lower().startswith(("left", "anti")) else 1


def is_straight(T: np.ndarray) -> bool:
    """The path never turns decisively: the range of its cumulative turning stays under a quarter
    turn (ovals 2.8-9.1 rad, the Sha Tin 1000 m straights <= 0.28). The range, not the total: a
    fold-back at one end (parked post-finish frames) can cancel an oval's turning in the sum."""
    cross = T[:-1, 0] * T[1:, 1] - T[:-1, 1] * T[1:, 0]
    turned = np.r_[0.0, np.cumsum(np.arcsin(np.clip(cross, -1.0, 1.0)))]
    return float(np.ptp(turned)) < np.pi / 2


def right_normal(T):
    return np.c_[-T[:, 1], T[:, 0]]


_PLANES = None  # (img, cnt, L, S, covered): the map planes ``sample_profiles`` last converted


def _planes(img, cnt):
    """HLS lightness and saturation and the 0/1 coverage mask of a map, converted once per map: the rails stage
    samples the same map several times. Released by ``release_planes``."""
    import cv2

    global _PLANES
    if _PLANES is None or _PLANES[0] is not img or _PLANES[1] is not cnt:
        _PLANES = None
        hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
        _PLANES = (img, cnt, hls[..., 1].copy(), hls[..., 2].copy(), (cnt > 0.5).astype(np.uint8))
    return _PLANES[2:]


def release_planes():
    global _PLANES
    _PLANES = None


def sample_profiles(img, cnt, to_px, P, Nin, offs):
    """Bilinear-sample map luminance/saturation + coverage along INWARD normals.
    img: BGR mosaic, cnt: coverage, to_px: world->mosaic px. offs: offsets (world px), +ve = inward.
    Returns L, S, V (N, len(offs))."""
    import cv2

    X = P[:, None, :] + offs[None, :, None] * Nin[:, None, :]
    uv = to_px(X.reshape(-1, 2)).astype(np.float32)
    mx, my = uv[:, 0].reshape(len(P), -1), uv[:, 1].reshape(len(P), -1)
    hl, hs, cov = _planes(img, cnt)
    L = cv2.remap(hl, mx, my, cv2.INTER_LINEAR).astype(np.float32)
    S = cv2.remap(hs, mx, my, cv2.INTER_LINEAR).astype(np.float32)
    V = cv2.remap(cov, mx, my, cv2.INTER_NEAREST).astype(np.float32)  # 0/1 nearest: as on a float32 mask
    return L, S, V


def ridge_response(L, S, V, half_w: int = 2, ctx: int = 6, along: int = 15):
    """Thin bright low-saturation line response along each profile (world px sampling)."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d

    core = uniform_filter1d(L, 2 * half_w + 1, axis=1)
    sm = uniform_filter1d(L, ctx, axis=1)
    # a thin line is darker on BOTH sides: compare with the brighter side (the mean passes step edges);
    # pad with edge values rather than np.roll so narrow windows cannot wrap to the opposite side
    sh = half_w + ctx
    smp = np.pad(sm, ((0, 0), (sh, sh)), mode="edge")
    side = np.maximum(smp[:, :-2 * sh], smp[:, 2 * sh :])
    Vw = minimum_filter1d(V, 2 * (half_w + 2 * ctx) + 1, axis=1)  # whole window must be on-map
    r = np.clip((core - side) * (S < 140) * Vw, 0, None)
    if along > 1:
        # a rail PERSISTS along s; painted markers / glyphs crossing the profile are thin along s
        from scipy.ndimage import median_filter

        r = median_filter(r, size=(along, 1), mode="nearest")
    return r


RAIL_NEAR = 0.002  # DP cost per world px inside the field's inner edge


def dp_track(R, offs, prior_hi, *, jump: float, lam: float = 0.4, min_r: float = 4.0):
    """Viterbi over stations: choose one offset per station maximising ridge response with a
    smoothness penalty on |delta offset| (world px). ``prior_hi[n]`` = the innermost horse offset —
    the rail must lie INSIDE it (offset > prior_hi + margin is required by caller via R masking).
    Returns offset per station (NaN where no support)."""
    N, M = R.shape
    # binary score: the Viterbi rewards continuity, not brightness (a brightness score jumps to the
    # brighter fixed rail / apron edge inside the movable rail)
    score = np.where(R >= min_r, 1.0, -1.0)
    # cost per px inside the field's inner edge -- the racing rail is the FIRST rail inside the
    # horses, not a brighter line further in (fixed rail, apron edge)
    score = score - RAIL_NEAR * np.clip(offs[None, :] - np.asarray(prior_hi)[:, None], 0, None)
    acc = score[0].copy()
    back = np.zeros((N, M), int)
    oi = np.arange(M)
    step = offs[1] - offs[0]
    wj = int(jump / step)
    for n in range(1, N):
        best = np.full(M, -1e9)
        arg = np.zeros(M, int)
        for dj in range(-wj, wj + 1):
            src = np.clip(oi - dj, 0, M - 1)
            cand = acc[src] - lam * abs(dj * step)
            better = cand > best
            best[better] = cand[better]
            arg[better] = src[better]
        acc = best + score[n]
        back[n] = arg
    path = np.zeros(N, int)
    path[-1] = int(np.argmax(acc))
    for n in range(N - 1, 0, -1):
        path[n - 1] = back[n, path[n]]
    out = offs[path].astype(float)
    sup = R[np.arange(N), path] >= min_r
    out[~sup] = np.nan
    return out


@dataclass
class RailFrame:
    """Racing rail as a dense world-px polyline with arclength; projects points to (s, lateral).
    lateral > 0 = OUTSIDE the rail (toward the outer rail), in world px; s in world px along the rail
    in the direction of travel."""

    R: np.ndarray  # (N,2) rail points, direction of travel
    s: np.ndarray  # (N,) cumulative arclength (world px)
    Nout: np.ndarray  # (N,2) outward unit normals

    @classmethod
    def from_points(cls, R, inner, win=121):
        """Rail position and normals from a local cubic fit over ``win`` stations (~12 m): rails are
        smooth over tens of metres, and differentiating per-station ridge wobble makes noisy normals
        (amplified into lateral/d noise for wide runners)."""
        from scipy.signal import savgol_filter

        if len(R) > win + 2:
            T = savgol_filter(R, win, 3, deriv=1, axis=0, mode="interp")
            R = savgol_filter(R, win, 3, axis=0, mode="interp")
        else:
            T = np.gradient(R, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(R, axis=0).T))]
        return cls(R, s, -inner * right_normal(T))

    def project(self, X, s_hint=None, window: float = 1500.0):
        """X (M,2) world px -> (s, lat) world px, via nearest rail vertex + tangent refinement.
        ``s_hint`` (M,) restricts the search to rail vertices with |s - hint| < window — REQUIRED
        when the trip revisits ground (multi-pass): the nearest vertex in space may be another lap."""
        from scipy.spatial import cKDTree

        X = np.asarray(X, float)
        if not len(X):
            return np.zeros(0, float), np.zeros(0, float)
        if s_hint is None:
            tree = getattr(self, "_tree", None)
            if tree is None:
                tree = self._tree = cKDTree(self.R)
            _, j = tree.query(X)
        else:
            s_hint = np.asarray(s_hint, float)
            j = np.empty(len(X), int)
            # bucket by hint (also capping each bucket's s-span so multi-pass laps stay separated)
            order = np.argsort(s_hint, kind="stable")
            n = len(order)
            a = 0
            while a < n:
                b = min(a + 2000, n)
                s0 = s_hint[order[a]]
                # keep each bucket within <= 3000 px of s so one local tree cannot fold onto another lap
                while b > a + 1 and s_hint[order[b - 1]] - s0 > 3000.0:
                    b = a + (b - a) // 2
                ids = order[a:b]
                a = b
                lo, hi = s_hint[ids].min() - window, s_hint[ids].max() + window
                v = np.where((self.s >= lo) & (self.s <= hi))[0]
                if not len(v):
                    v = np.arange(len(self.s))
                tree = cKDTree(self.R[v])
                k = min(32, len(v))
                dd, jj = tree.query(X[ids], k=k)
                dd = np.asarray(dd, float).reshape(len(ids), k)
                jj = np.asarray(jj, int).reshape(len(ids), k)
                cand = v[jj]
                ok = np.abs(self.s[cand] - s_hint[ids][:, None]) < window
                dd_m = np.where(ok, dd, np.inf)
                best = np.argmin(dd_m, axis=1)
                j[ids] = cand[np.arange(len(ids)), best]
        T = getattr(self, "_T", None)
        if T is None:
            T = np.c_[self.Nout[:, 1], -self.Nout[:, 0]]
            T = T * np.sign((np.gradient(self.R, axis=0) * T).sum(1))[:, None]
            self._T = T
        d = X - self.R[j]
        along = (d * T[j]).sum(1)
        lat = (d * self.Nout[j]).sum(1)
        return self.s[j] + along, lat


def inward_turning(rail: "RailFrame") -> np.ndarray:
    """Cumulative turning of the rail toward its inner side (rad) at each station, 0 at the first: the integral of the
    curvature along s, from the unwrapped direction of the rail's (smoothed) normals."""
    T = np.c_[rail.Nout[:, 1], -rail.Nout[:, 0]]  # a unit tangent; one sign for the whole rail
    T = T * np.sign(np.sum(np.gradient(rail.R, axis=0) * T))  # direction of travel
    phi = np.unwrap(np.arctan2(T[:, 1], T[:, 0]))
    # d phi / ds > 0 turns toward (-Ty, Tx); the inner side is -Nout
    sgn = np.sign(np.median(-(np.c_[-T[:, 1], T[:, 0]] * rail.Nout).sum(1)))
    return sgn * (phi - phi[0])


def offset_arc(rail: "RailFrame", w_px: float):
    """s -> arc length (world px) along the line ``w_px`` world px outside the rail, s + w_px * Theta(s), Theta the
    rail's inward turning (constant beyond the rail's ends)."""
    th = inward_turning(rail)

    def sp(x):
        return np.asarray(x, float) + w_px * np.interp(x, rail.s, th)

    return sp


def marker_profile(img, cnt, to_px, rail: "RailFrame", s_lo, s_hi, lat=(30.0, 450.0)):
    """Per-s (1 world px) response of thin bright lines PERPENDICULAR to the rail in an outward band
    — the render's painted distance markers (FINISH/50/100/150/200/300, drawn across the track)."""
    import cv2
    from scipy.ndimage import uniform_filter1d

    ss = np.arange(max(s_lo, 0), min(s_hi, rail.s[-1]), 1.0)
    j = np.searchsorted(rail.s, ss).clip(0, len(rail.s) - 1)
    T = np.gradient(rail.R, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    base = rail.R[j] + (ss - rail.s[j])[:, None] * T[j]
    ls = np.arange(lat[0], lat[1], 2.0)
    X = base[:, None, :] + ls[None, :, None] * rail.Nout[j][:, None, :]
    uv = to_px(X.reshape(-1, 2)).astype(np.float32)
    hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
    L = cv2.remap(
        hls[..., 1], uv[:, 0].reshape(len(ss), -1), uv[:, 1].reshape(len(ss), -1), cv2.INTER_LINEAR
    ).astype(np.float32)
    V = cv2.remap(
        (cnt > 0.5).astype(np.float32),
        uv[:, 0].reshape(len(ss), -1),
        uv[:, 1].reshape(len(ss), -1),
        cv2.INTER_NEAREST,
    )
    # line contrast along s per lat row, then the fraction of rows where a line is present
    c = L - uniform_filter1d(L, 15, axis=0)
    resp = ((c > 18) & (V > 0)).sum(1) / np.maximum(V.sum(1), 1)
    return ss, resp


def fit_marker_grid(ss, resp, *, spacing_m=50.0, ppm_range=(14.0, 24.0), kmax=8, tol=40.0):
    """Fit s_k = sF + direction*k*spacing*ppm to the marker peaks. Returns (ppm, sF, matched k list,
    peak positions) or None. Direction: markers count UP away from the finish, against travel."""
    from scipy.signal import find_peaks

    pk, pr = find_peaks(resp, height=0.10, distance=int(20 * ppm_range[0]), prominence=0.08)
    # tolerance is generous (map scale drift ~1-5% between markers); LS refine below
    if len(pk) < 3:
        return None
    pos = ss[pk]
    best = None
    for ppm in np.arange(ppm_range[0], ppm_range[1], 0.01):
        step = spacing_m * ppm
        for sF in pos:  # FINISH = the downstream-most matched peak
            k = (sF - pos) / step
            kr = np.round(k)
            ok = (np.abs(k - kr) * step < tol) & (kr >= 0) & (kr <= kmax)
            sc = ok.sum() - 0.01 * (np.abs(k - kr)[ok] * step).sum()
            if best is None or sc > best[0]:
                best = (sc, ppm, sF, kr[ok].astype(int), pos[ok])
    if best[0] < 3.5:
        return None
    _, ppm, sF, ks, ps = best
    # least-squares refine ppm, sF on matched peaks
    A = np.c_[np.ones(len(ks)), -ks * spacing_m]
    (sF, ppm), *_ = np.linalg.lstsq(A, ps, rcond=None)
    return float(ppm), float(sF), ks, ps


def tick_events(fu, s_lead, odo):
    """Odometer TICK events (V+10 -> V within 3 frames): (s_lead at the tick, V)."""
    o = clean_odometer(odo)
    ev_s, ev_v = [], []
    last = None
    for k in range(len(o)):
        if np.isnan(o[k]):
            continue
        if last is not None and o[last] - o[k] == 10 and k - last <= 3:
            ev_s.append(0.5 * (s_lead[last] + s_lead[k]))
            ev_v.append(o[k])
        last = k
    return np.array(ev_s), np.array(ev_v)


def fit_marker_grid_seeded(ss, resp, ev_s, ev_v, *, spacing_m=50.0, kmax=8, rel=0.08, win_m=60.0):
    """Marker grid seeded by the odometer ticks (markers are exactly 50 m apart): scale within +-rel
    of the ticks' zone scale (tick px/m runs 3-4 % above paint px/m: the HUD counts fewer metres than
    the paint), FINISH within +-win_m of the tick-predicted finish; low-threshold peaks scored by
    response. -> (ppm, sF, ks, ps) or None."""
    from scipy.signal import find_peaks

    zone = (ev_v > 0) & (ev_v < 400)
    if zone.sum() < 5:
        return None
    a, b = np.polyfit(ev_v[zone], ev_s[zone], 1)  # s = b + a*V  (a < 0: s falls as V grows)
    ppm_t, sF_t = -a, b
    pk, _ = find_peaks(resp, height=0.04, distance=int(15 * ppm_t), prominence=0.03)
    if len(pk) < 3:
        return None
    pos, w = ss[pk], resp[pk]
    best = None
    for ppm in np.linspace(ppm_t * (1 - rel), ppm_t * (1 + rel), 81):
        step = spacing_m * ppm
        tol = 0.35 * spacing_m * ppm * 0.1  # 1.75 m
        for sF in np.arange(sF_t - win_m * ppm, sF_t + win_m * ppm, 0.25 * ppm):
            k = (sF - pos) / step
            kr = np.round(k)
            ok = (np.abs(k - kr) * step < tol) & (kr >= 0) & (kr <= kmax)
            if ok.sum() < 3 or len(np.unique(kr[ok])) < ok.sum():
                continue
            # prior: paint scale ~ tick-zone scale / 1.035 (measured HUD/paint ratio), sd 3 %
            sc = w[ok].sum() + 0.2 * ok.sum() - 0.5 * ((ppm * 1.035 / ppm_t - 1) / 0.03) ** 2
            if best is None or sc > best[0]:
                best = (sc, kr[ok].astype(int), pos[ok])
    if best is None:
        return None
    _, ks, ps = best
    if len(ks) < 4 or 0 not in ks:  # accept only grids that include the FINISH line + >= 3 more
        return None
    A = np.c_[np.ones(len(ks)), -ks * spacing_m]
    (sF, ppm), *_ = np.linalg.lstsq(A, ps, rcond=None)
    return float(ppm), float(sF), ks, ps


TIME_RES_M = 10.0  # m: tick residual (vs its median) that flags a time-local pose slip
TIME_MIN_TICKS = 3  # consecutive flagged ticks


def time_local_shift(tf, d_lead, odo, *, res_m=None, min_ticks=None):
    """Per-frame ALONG-TRACK shift (m, subtract from d) where the calibrated leader departs from the
    odometer ticks for a few seconds: a per-FRAME pose slip that no d(s) mapping can absorb.

    ``tf``: frame times (s), ``d_lead``: calibrated leader distance-to-go per frame, ``odo``: HUD
    odometer per frame. At each tick event (V+10 -> V) the residual r = d_lead - V (minus its median,
    i.e. the convention/lag offset); runs of >= ``min_ticks`` consecutive ticks with |r| > ``res_m``
    (+- one tick) get shift(t) = r interpolated in time, tapered to 0 over one tick at both ends.
    Fires on the 1000 m straights, where the render camera swings 180 deg at t ~ 28-32 s and the pose
    slips per frame (up to ~+-28 m). -> (shift per frame, n_windows)"""
    res_m = TIME_RES_M if res_m is None else res_m
    min_ticks = TIME_MIN_TICKS if min_ticks is None else min_ticks
    o = clean_odometer(odo)
    et, er = [], []
    last = None
    for k in range(len(o)):
        if np.isnan(o[k]):
            continue
        if last is not None and o[last] - o[k] == 10 and k - last <= 3:
            et.append(0.5 * (tf[last] + tf[k]))
            er.append(0.5 * (d_lead[last] + d_lead[k]) - o[k])
        last = k
    shift = np.zeros(len(tf))
    if len(er) < 2 * min_ticks:
        return shift, 0
    et, er = np.array(et), np.array(er)
    er = er - np.median(er)
    bad = np.abs(er) > res_m
    edges = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
    n = 0
    for a0, a1 in zip(edges[::2], edges[1::2]):
        if a1 - a0 < min_ticks:
            continue
        kt = list(et[a0:a1])
        kr = list(er[a0:a1])
        if a0 > 0:
            kt.insert(0, et[a0 - 1])
            kr.insert(0, 0.0)
        if a1 < len(et):
            kt.append(et[a1])
            kr.append(0.0)
        kt, kr = np.asarray(kt, float), np.asarray(kr, float)
        m = (tf >= kt[0]) & (tf <= kt[-1])
        shift[m] = np.interp(tf[m], kt, kr)
        n += 1
    return shift, n


def clean_odometer(odo, win=15, tol=15.0):
    """Drop OCR misreads: readings > ``tol`` m from a running median of the interpolated sequence."""
    from scipy.ndimage import median_filter

    o = np.asarray(odo, float).copy()
    ok = ~np.isnan(o)
    if ok.sum() < 5:
        return o
    med = median_filter(np.interp(np.arange(len(o)), np.where(ok)[0], o[ok]), win, mode="nearest")
    o[np.abs(o - med) > tol] = np.nan
    return o


LOCAL_RES_M = 10.0  # m: smoothed tick residual that triggers a local dense-knot refit
LOCAL_KNOT_M = 25.0  # m: knot spacing of that local refit
LOCAL_MIN_TICKS = 4  # consecutive flagged ticks (~40 m) needed


def calibrate_distance_ticks(
    fu,
    s_lead,
    odo,
    ppm0,
    sF,
    *,
    c=0.0,
    knot_m=150.0,
    huber=3.0,
    smooth=2.0,
    pin_finish=None,
    have_markers=True,
):
    """Distance-to-go d(s) from odometer TICK events ALONE (in-video; no painted markers needed).

    The display is a round-up readout: it ticks V+10 -> V as the leader reaches V, so at a tick the
    leader's true distance-to-go = V + c (c: the render's convention, default 0).
    Model: a robust global line through the ticks (scale + finish position) + a smooth cubic-spline
    correction B(s) for slow map-scale drift (2nd-difference penalty: linear trends stay free).
    ``ppm0``/``sF`` (marker estimates) are only an initial guess unless ``pin_finish`` (True/False;
    None = auto): the painted FINISH line is then the exact d=0 anchor. Auto pins only when the marker
    grid is consistent with the ticks (zone offset within 6 m after resolving whole-marker shifts,
    scale within 8 %); a mis-assigned grid fails and falls back to the ticks. Returns
    (d_of_s, c, ppm_local, resid_at_ticks, (ppm_odo, sF_odo, pinned, c_m, n_shift))."""
    from scipy.interpolate import BSpline
    from scipy.optimize import least_squares

    o = clean_odometer(odo)
    ev_s, ev_v = [], []
    last = None
    for k in range(len(o)):
        if np.isnan(o[k]):
            continue
        if last is not None and o[last] - o[k] == 10 and k - last <= 3:
            ev_s.append(0.5 * (s_lead[last] + s_lead[k]))
            ev_v.append(o[k])
        last = k
    ev_s, ev_v = np.array(ev_s), np.array(ev_v)
    zone = (ev_v > 0) & (ev_v < 200)
    c_m = float(np.median((sF - ev_s[zone]) / ppm0 - ev_v[zone])) if zone.sum() >= 5 else np.inf
    # The tick convention c is measured per race on its own painted markers (Sha Tin ~ -3.2 m, HV ~ 0).
    # A marker grid shifted by n markers shows c_m ~ -50 n + c: resolve n, correct the finish.
    n_shift = int(np.round(c_m / 50.0)) if np.isfinite(c_m) else 0
    c_res = c_m - 50.0 * n_shift
    grid_ok = have_markers and np.isfinite(c_m) and abs(c_res) < 6.0
    ppm_zone = -1.0 / np.polyfit(ev_s[zone], ev_v[zone], 1)[0] if zone.sum() >= 5 else np.nan
    if pin_finish is None:
        pin_finish = bool(grid_ok) and abs(ppm_zone / ppm0 - 1) < 0.08
    if pin_finish:
        # the measured convention is used only with a fully consistent, pinned grid
        sF = sF - n_shift * 50.0 * ppm0  # markers count UP against travel: s decreases with k
        c = c_res if grid_ok else c
    target = ev_v + c
    # robust global line d = (sF' - s) / ppm'
    lin = least_squares(
        lambda p: (p[0] - ev_s) / p[1] - target, [sF, ppm0], loss="soft_l1", f_scale=huber
    )
    sF1, ppm1 = float(lin.x[0]), float(lin.x[1])
    # The pin test uses the marker-zone scale (map scale drifts along the race). The HUD's tick px/m
    # runs 2.7-4.3 % above the paint's, while mis-assigned grids are off by tens of metres or > 20 %
    # in scale: the offset is the discriminating test and the scale tolerance is 8 %.
    if pin_finish:
        sF1 = sF
    lo, hi = min(ev_s.min(), sF1) - 50, max(ev_s.max(), sF1) + 50
    nk = max(2, int(np.ceil((hi - lo) / (knot_m * ppm1))))
    k = 3
    t = np.r_[[lo] * k, np.linspace(lo, hi, nk + 1), [hi] * k]
    nb = len(t) - k - 1

    def res(coef):
        Bv = BSpline(t, coef, k, extrapolate=True)
        pin = 50.0 * Bv(np.array([sF1])) if pin_finish else np.zeros(0)
        return np.r_[(sF1 - ev_s) / ppm1 + Bv(ev_s) - target, pin, smooth * np.diff(coef, 2)]

    r = least_squares(res, np.zeros(nb), loss="huber", f_scale=huber)
    # the BASE fit's derivative sets the local px/m for LATERAL offsets: the local refit below models
    # an along-track slip, which must not rescale lateral
    dB = BSpline(t, r.x, k, extrapolate=True).derivative()
    # LOCAL map distortion: where the smoothed tick residual stays > LOCAL_RES_M, refit with dense
    # knots (LOCAL_KNOT_M). Fires where the pose takes a scale step during the straights' 180 deg
    # camera swing; the 150 m huber spline treats that 14-28 m distortion as outliers.
    from scipy.ndimage import median_filter

    order = np.argsort(ev_s)
    rt = res(r.x)[: len(ev_s)][order]
    bad = np.abs(median_filter(rt, 5, mode="nearest")) > LOCAL_RES_M
    # contiguous runs of >= LOCAL_MIN_TICKS flagged ticks only (an isolated start tick is pose noise);
    # dense knots over each run +- 50 m, kept inside the tick-covered range
    es = ev_s[order]
    extra = []
    edges = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
    for a0, a1 in zip(edges[::2], edges[1::2]):
        if a1 - a0 >= LOCAL_MIN_TICKS:
            x0 = max(es[a0] - 50 * ppm1, es[0] + 25 * ppm1)
            x1 = min(es[a1 - 1] + 50 * ppm1, es[-1] - 25 * ppm1)
            extra += list(np.arange(x0, x1, LOCAL_KNOT_M * ppm1))
    if extra:
        extra = np.array(extra)
        inner_k = np.unique(np.r_[np.linspace(lo, hi, nk + 1), extra[(extra > lo) & (extra < hi)]])
        t = np.r_[[lo] * k, inner_k, [hi] * k]
        nb = len(t) - k - 1
        r = least_squares(res, np.zeros(nb), loss="huber", f_scale=huber)
    Bsp = BSpline(t, r.x, k, extrapolate=True)

    def d_of_s(x):
        x = np.asarray(x, float)
        return (sF1 - x) / ppm1 + Bsp(x)

    def ppm_local(x):
        x = np.clip(np.asarray(x, float), lo, hi)
        return 1.0 / np.clip(1.0 / ppm1 - dB(x), 1e-4, None)

    return d_of_s, c, ppm_local, res(r.x)[: len(ev_s)], (ppm1, sF1, bool(pin_finish), c_m, n_shift)


# ----------------------------------------------------------------------------- racing rail
def inner_field(Ps, Nin, X, win=25, q=90):
    """Per-station inward offset of the INNERMOST horses (robust percentile over a station window)."""
    from scipy.spatial import cKDTree

    j = cKDTree(Ps).query(X)[1]
    ho = ((X - Ps[j]) * Nin[j]).sum(1)
    order = np.argsort(j)
    js, hs = j[order], ho[order]
    bnd = np.searchsorted(js, np.arange(len(Ps) + 1))
    hin = np.full(len(Ps), np.nan)
    for n in range(len(Ps)):
        a, b = bnd[max(0, n - win)], bnd[min(len(Ps), n + win + 1)]
        if b - a >= 8:
            hin[n] = np.percentile(hs[a:b], q)
    good = ~np.isnan(hin)
    return np.interp(np.arange(len(Ps)), np.where(good)[0], hin[good])


def robust_offset(h, *, wavelength=1000.0, huber=10.0, iters=8):
    """The field's INNER-EDGE offset per station, robustly smoothed (Huber IRLS Whittaker, second-
    difference penalty, cutoff ~``wavelength`` stations = 100 m at 2 px/station). Robust because
    ``inner_field`` is a 90th percentile over +-25 stations: where detections are sparse, a few
    outliers far inside the field would bend the station scaffold and fold every rail ridge."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    n = len(h)
    if n < 10:
        return h
    D = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    P = (wavelength / (2 * np.pi)) ** 4 * (D.T @ D)
    w = np.ones(n)
    z = h.copy()
    for _ in range(iters):
        z = spsolve((sparse.diags(w) + P).tocsc(), w * h)
        r = np.abs(h - z)
        w = np.where(r <= huber, 1.0, huber / np.maximum(r, 1e-9))
    return z


def smooth_rail(W, ok, *, wavelength=200.0, huber=10.0, iters=6):
    """The rail is a smooth curve: robust (Huber IRLS) support-weighted Whittaker smoother in world px
    with a THIRD-difference penalty (straights and constant-radius arcs cost nothing; cutoff
    ~``wavelength`` stations = 20 m at 2 px/station). Unsupported stations get weight 0.1, so gaps are
    bridged by the smooth curve; unsupported end runs continue along the last supported tangent."""
    if len(W) < 10 or ok.sum() < 10:
        return W
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    n = len(W)
    D = sparse.diags([-1.0, 3.0, -3.0, 1.0], [0, 1, 2, 3], shape=(n - 3, n))
    P = (wavelength / (2 * np.pi)) ** 6 * (D.T @ D)
    w0 = np.where(ok, 1.0, 0.1)  # unsupported: weak evidence
    w, Z = w0.copy(), W.copy()
    for _ in range(iters):
        A = (sparse.diags(w) + P).tocsc()
        Z = np.c_[spsolve(A, w * W[:, 0]), spsolve(A, w * W[:, 1])]
        r = np.hypot(*(W - Z).T)
        w = w0 * np.where(r <= huber, 1.0, huber / np.maximum(r, 1e-9))
    # unsupported END runs carry no data (the smoother can curl them back on themselves)
    idx = np.flatnonzero(ok)
    lo, hi = int(idx[0]), int(idx[-1])
    k = min(20, (hi - lo) // 2)
    if k >= 2:
        step = np.hypot(*np.diff(Z[lo : hi + 1], axis=0).T).mean()
        t0 = Z[lo] - Z[lo + k]
        t0 /= np.linalg.norm(t0) + 1e-12
        t1 = Z[hi] - Z[hi - k]
        t1 /= np.linalg.norm(t1) + 1e-12
        Z[:lo] = Z[lo] + np.outer(np.arange(lo, 0, -1), t0) * step
        Z[hi + 1 :] = Z[hi] + np.outer(np.arange(1, len(Z) - hi), t1) * step
    return Z


def fill_world(W, ok):
    """Bridge unsupported rail stations in WORLD coordinates (linear in station index between the
    supported neighbours); interpolating the offset would hump wherever the station scaffold jogs."""
    if ok.all() or ok.sum() < 2:
        return W
    n_ = np.arange(len(W))
    lo, hi = n_[ok][0], n_[ok][-1]
    gap = ~ok & (n_ > lo) & (n_ < hi)  # interior only: clamped ends would give zero tangents/NaN normals
    out = (
        W.copy()
    )
    out[gap, 0] = np.interp(n_[gap], n_[ok], W[ok, 0])
    out[gap, 1] = np.interp(n_[gap], n_[ok], W[ok, 1])
    return out


def despike_world(W, ok, *, win=241, thr=10.0, iters=4):
    """Robust smoothness check in WORLD px: rails are smooth, so supported points more than ``thr``
    px (~0.55 m) off a local QUADRATIC trend (Savitzky-Golay, ``win`` stations x 2 px ~ 26 m) are
    false ridges, demoted to unsupported and bridged with ``fill_world``. -> (W, ok)."""
    from scipy.signal import savgol_filter

    ok = ok.copy()
    if len(W) < win + 2:
        return fill_world(W, ok), ok
    for _ in range(iters):
        F = fill_world(W, ok)
        Tr = savgol_filter(F, win, 2, axis=0, mode="interp")
        T = savgol_filter(F, win, 2, deriv=1, axis=0, mode="interp")
        T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
        dev = np.abs(((W - Tr) * right_normal(T)).sum(1))
        bad = ok & (dev > thr)
        if not bad.any():
            break
        ok &= ~bad
    return fill_world(W, ok), ok


def refine_rail(img, cnt, to_px, Rail, inner, ok, half=25.0, nearest=False):
    """Snap the rail to the sub-pixel ridge peak along its own normals; keep coarse where unsupported.
    The peak is the strongest ridge within ``half`` px, or with ``nearest`` the supported ridge peak
    nearest the coarse rail: where the render draws two parallel rail lines inside the window (A
    courses: a second line ~0.95 m inside the racing rail at Sha Tin, ~0.55 m at Happy Valley), the
    strongest one alternates along the track and the snap would switch lines; the nearest keeps the
    line the DP chose."""
    from scipy.ndimage import gaussian_filter1d

    T = np.gradient(Rail, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    Nn = inner * right_normal(T)
    offs = np.arange(-half, half + 0.01, 0.5)
    L, S, V = sample_profiles(img, cnt, to_px, Rail, Nn, offs)
    R = ridge_response(L, S, V, half_w=3, ctx=10)
    if nearest:
        Rm = R[:, 1:-1]
        peak = (Rm >= R[:, :-2]) & (Rm > R[:, 2:]) & (Rm >= 4.0)
        k = np.argmin(np.where(peak, np.abs(offs[1:-1]), np.inf), axis=1) + 1
        sup = peak.any(axis=1)
    else:
        k = np.argmax(R, axis=1)
        pk = R[np.arange(len(R)), k]
        sup = (pk >= 4.0) & (k > 0) & (k < len(offs) - 1)
    km = np.clip(k, 1, len(offs) - 2)
    a, b, c = (R[np.arange(len(R)), km + d] for d in (-1, 0, 1))
    den = a - 2 * b + c
    frac = np.where(np.abs(den) > 1e-6, 0.5 * (a - c) / den, 0.0).clip(-1, 1)
    dlt = offs[km] + frac * 0.5
    n_ = np.arange(len(Rail))
    if sup.sum() < 10:
        return Rail, ok
    dlt = gaussian_filter1d(np.interp(n_, n_[sup], dlt[sup]), 4)
    keep = ok & sup
    return fill_world(Rail + dlt[:, None] * Nn, keep), keep


def extract_racing_rail(img, cnt, to_px, G, shape, X, handedness=None):
    """Racing rail on the map, in 3 passes:
      A. stations along the (extended) camera-centre path; innermost-horse offsets per station;
      B. re-station along the field's INNER EDGE (parallel to the racing rail by construction);
         thin-bright-ridge profiles -2..+14 m inward; Viterbi DP (stiff: rails are smooth);
      C. sub-px refinement along the rail's own normals, to the ridge nearest the DP rail (the DP
         chose the line nearest the field; see ``refine_rail``).
    Also returns each camera frame's station index (time-ordered -> disambiguates revisited ground).
    """
    from scipy.ndimage import gaussian_filter1d
    from .pose import centres

    C = centres(G, shape)

    def ext(a, b, L=700.0):
        d = a - b
        nrm = float(np.linalg.norm(d))
        if nrm < 1e-9:
            return np.repeat(a[None, :], 0, axis=0)
        t = d / nrm
        return a + np.outer(np.arange(20, L + 1, 20), t)

    Ce = np.vstack([ext(C[0], C[min(30, len(C) - 1)])[::-1], C, ext(C[-1], C[max(-31, -len(C))])])
    Ps, T, _s = resample_path(Ce, step=2.0, smooth=80.0)
    inner = inner_side(T, handedness)
    straight = is_straight(T)
    Nin = inner * right_normal(T)
    hin = inner_field(Ps, Nin, X)
    hs = robust_offset(hin)
    Q = Ps + hs[:, None] * Nin
    Ps, T, _s = resample_path(Q, step=2.0, smooth=40.0)
    Nin = inner * right_normal(T)
    hin = inner_field(Ps, Nin, X)
    hin = robust_offset(hin)
    offs = np.arange(-40, 261, 1.0)
    L, S, V = sample_profiles(img, cnt, to_px, Ps, Nin, offs)
    R = ridge_response(L, S, V)
    for n in range(len(Ps)):
        R[n, (offs < hin[n] - 30) | (offs > hin[n] + 200)] = 0
    rail_off = dp_track(R, offs, hin, jump=2.0, lam=2.0, min_r=4.0)
    ok = ~np.isnan(rail_off)
    if straight:
        return straight_datum(Ps, Nin, hin, rail_off, inner, C)
    n_ = np.arange(len(Ps))
    ro = gaussian_filter1d(np.interp(n_, n_[ok], rail_off[ok]), 5)
    Rail0, ok = despike_world(Ps + ro[:, None] * Nin, ok)
    Rail, ok = refine_rail(img, cnt, to_px, Rail0, inner, ok, nearest=True)
    Rail, ok = despike_world(Rail, ok)
    Rail = smooth_rail(Rail, ok)
    return dict(
        rail=Rail, support=ok, inner=inner, stations=Ps, Nin=Nin, st_of_frame=_station_of_frame(C, Ps)
    )


def _station_of_frame(C, Ps):
    """Each camera frame's station (time-ordered search: disambiguates revisited ground)."""
    st = np.zeros(len(C), int)
    last = 0
    for k, c in enumerate(C):
        lo, hi = max(0, last - 50), min(len(Ps), last + 800)
        st[k] = lo + int(np.argmin(np.hypot(*(Ps[lo:hi] - c).T)))
        last = st[k]
    return st


def straight_datum(Ps, Nin, hin, rail_off, inner, C):
    """STRAIGHT COURSES (``is_straight``): the rail polyline is the field's INNER-EDGE scaffold
    ``Ps + hin * Nin`` and the fence is a measured per-race constant ``lat0_px`` (world px, added to
    every lateral in observe): the median ridge-minus-edge offset over the DP's longest contiguous
    supported run. The mosaic shows the real fence only over a short window (d ~400-550 on the Sha Tin
    1000 m); elsewhere the DP follows grass texture. Straight-course lateral is therefore
    pack-edge-relative plus one constant (pack/fence drift along the straight is not modelled)."""
    ok = ~np.isnan(rail_off)
    lat0, rng = 0.0, (np.nan, np.nan)
    idx = np.flatnonzero(ok)
    if len(idx):
        cut = np.flatnonzero(np.diff(idx) > 1) + 1
        run = max(np.split(idx, cut), key=len)
        rel = rail_off[run] - hin[run]
        lat0, rng = float(np.median(rel)), (float(rel.min()), float(rel.max()))
    Rail = smooth_rail(Ps + hin[:, None] * Nin, np.ones(len(Ps), bool))
    return dict(
        rail=Rail,
        support=np.ones(len(Ps), bool),
        inner=inner,
        stations=Ps,
        Nin=Nin,
        st_of_frame=_station_of_frame(C, Ps),
        lat0_px=lat0,
        lat0_range=np.array(rng),
    )


def movable_rail_check(img, cnt, to_px, rail, inner, X, expected_m, *, ppm_lo=15.0, ppm_hi=24.0):
    """Is the extracted rail the FIXED inner rail instead of the movable racing rail? Course-table
    prior: the movable rail lies ``expected_m`` (A width - course width) OUTWARD of the fixed rail.
    Test: a supported ridge exists at that offset toward the field on most stations AND the innermost
    horses still lie outside it. -> (shift_px or 0.0, support)."""
    from scipy.spatial import cKDTree

    if expected_m < 1.5 or len(X) < 50:
        return 0.0, 0.0
    T = np.gradient(rail, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    Nout = -inner * right_normal(T)
    # innermost-horse lateral per station (px, outward positive)
    j = cKDTree(rail).query(X)[1]
    lat = ((X - rail[j]) * Nout[j]).sum(1)
    per = {}
    for jj, ll in zip(j, lat):
        per.setdefault(jj // 50, []).append(ll)
    inner_h = np.array([np.percentile(v, 5) for v in per.values() if len(v) >= 10])
    if len(inner_h) < 10:
        return 0.0, 0.0
    h_in = float(np.median(inner_h))
    lo, hi = expected_m * ppm_lo * 0.8, expected_m * ppm_hi * 1.2
    if h_in < lo + 15:  # horses too close: no room for a movable rail outside this one
        return 0.0, 0.0
    offs = np.arange(lo, min(hi, h_in - 10), 1.0)
    if len(offs) < 5:
        return 0.0, 0.0
    L, S, V = sample_profiles(img, cnt, to_px, rail[::5], -Nout[::5], -offs)
    Rr = ridge_response(L, S, V)
    k = np.argmax(Rr, axis=1)
    sup = Rr[np.arange(len(Rr)), k] >= 4.0
    if sup.mean() < 0.5:
        return 0.0, float(sup.mean())
    return float(np.median(offs[k[sup]])), float(sup.mean())


def fixed_rail_gap(img, cnt, to_px, rail, inner, ppm, expected_m, *, band_m=2.5, min_support=0.15):
    """Lateral-scale check: measure the gap from the racing rail to the FIXED inner rail where the
    map shows it (search a +-band around the course-table gap, inward). Returns (median gap m,
    support fraction) or (nan, 0) when not measurable (e.g. A course: the rails coincide)."""
    if expected_m < 3.0:
        return float("nan"), 0.0
    T = np.gradient(rail, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    Nin = inner * right_normal(T)
    # ``ridge_response`` uses np.roll, which WRAPS at the window ends: sample a PADDED window and take
    # the argmax inside the band only, or band-edge offsets compare against the far end and fire.
    pad = 32
    offs_all = np.arange((expected_m - band_m) * ppm - pad, (expected_m + band_m) * ppm + pad, 1.0)
    L, S, V = sample_profiles(img, cnt, to_px, rail, Nin, offs_all)
    R = ridge_response(L, S, V)[:, pad:-pad]
    offs = offs_all[pad:-pad]
    k = np.argmax(R, axis=1)
    pk = R[np.arange(len(R)), k]
    sup = pk >= 6.0
    if sup.mean() < min_support:
        return float("nan"), float(sup.mean())
    return float(np.median(offs[k[sup]]) / ppm), float(sup.mean())
