"""Gate opening in the start film: the race-clock zero when the overlay clock lags it.

The aerial feed opens on the live start film. The closed stalls' doors are a band of dark pixels that drops sharply
when they swing open. Their colour depends on the light: dark green in sun, dark teal in shade (evening Happy
Valley), so ``DOOR_HUES`` holds two hue bands, tried in order; the teal band is consulted only when the green band
finds no opening, and it stops short of the turf's green, which the green band admits where the turf is shaded.
``onset`` finds that step on an NR x NC grid of the 1/4-resolution frames, within [clock0 - 100, clock0 + 2]
frames (the doors cannot open after the clock starts): the row strip with the largest relative drop whose drop
persists (doors stay open) and is shared across the strip's width (not a person crossing). ``lag_frames`` is the overlay clock's lag behind the opening, net of the detector's convention lag
(measured where the clock matches the official start); lags within the measured spread count as zero."""

from __future__ import annotations

import numpy as np

NR, NC = 8, 6
CONVENTION = {"ST": 1.4, "HV": 2.55}  # frames: clock zero - detected onset where the clock is synced
TRIGGER = 4.0  # frames: larger lags re-anchor the clock
SEARCH = 100  # frames before the clock zero searched for the opening
# OpenCV hue bands (0-180) of closed doors, tried in order: green (sunlit), then teal (shaded; turf is <= 55, the
# blue banner and night sky >= 105)
DOOR_HUES = ((35, 95), (60, 105))


def door_mask(hsv: np.ndarray, hue: tuple[int, int]) -> np.ndarray:
    """Dark, saturated pixels of an HSV image within the OpenCV hue band ``hue``."""
    return (hsv[..., 0] >= hue[0]) & (hsv[..., 0] <= hue[1]) & (hsv[..., 1] > 60) & (hsv[..., 2] < 110)


def _cell_means(m: np.ndarray, rs: list[tuple[int, int]], cs: list[tuple[int, int]]) -> np.ndarray:
    """Mean of 2D float array ``m`` over precomputed ``np.array_split`` row/col spans (exact match)."""
    ii = np.zeros((m.shape[0] + 1, m.shape[1] + 1), dtype=np.float64)
    ii[1:, 1:] = m.cumsum(0).cumsum(1)
    out = np.empty((len(rs), len(cs)), dtype=np.float64)
    for ir, (r0, r1) in enumerate(rs):
        dr = r1 - r0
        for ic, (c0, c1) in enumerate(cs):
            out[ir, ic] = (ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0]) / (dr * (c1 - c0))
    return out


def _split_bounds(n: int, k: int) -> list[tuple[int, int]]:
    q, rem = divmod(n, k)
    offs = [0]
    for i in range(k):
        offs.append(offs[-1] + q + (1 if i < rem else 0))
    return list(zip(offs[:-1], offs[1:]))


def door_grid(path, nmax: int) -> np.ndarray:
    """(len(DOOR_HUES), T, NR, NC) closed-door fraction per grid cell of the first ``nmax`` frames, per hue band."""
    import av
    import cv2

    out = []
    rs = cs = None
    with av.open(str(path)) as c:
        c.streams.video[0].thread_type = "AUTO"
        for i, fr in enumerate(c.decode(video=0)):
            if i >= nmax:
                break
            hsv = cv2.cvtColor(fr.to_ndarray(format="bgr24")[::4, ::4], cv2.COLOR_BGR2HSV)
            if rs is None:
                rs, cs = _split_bounds(hsv.shape[0], NR), _split_bounds(hsv.shape[1], NC)
            out.append([_cell_means(door_mask(hsv, hue).astype(np.float32), rs, cs) for hue in DOOR_HUES])
    return np.array(out, float).reshape(-1, len(DOOR_HUES), NR, NC).transpose(1, 0, 2, 3)


def onset(G, lo, hi, *, w=8, rel_min=0.35, abs_min=0.05, persist=0.7, plen=40, share=0.6):
    """Sub-frame index of the doors opening in grid series ``G`` within [lo, hi), or None."""
    D = G.mean(2)
    best = (0.0, None, None)
    for s in range(G.shape[1]):
        d = D[:, s]
        for i in range(max(w, lo), min(len(d) - w - 2, hi)):
            pre, post = np.median(d[i - w : i]), np.median(d[i + 2 : i + 2 + w])
            drop = pre - post
            if pre <= 0 or drop < abs_min or drop / pre < rel_min:
                continue
            if pre - np.median(d[i + 2 : i + 2 + plen]) < persist * drop:
                continue
            pb = np.median(G[i - w : i, s, :], axis=0)
            qb = np.median(G[i + 2 : i + 2 + w, s, :], axis=0)
            door = pb > 0.05
            if door.sum() < 2 or ((pb - qb)[door] / pb[door] >= 0.15).mean() < share:
                continue
            if drop > best[0]:
                best = (drop, i, s)
    drop, bi, s = best
    if bi is None:
        return None
    d = D[:, s]
    pre, post = np.median(d[bi - w : bi]), np.median(d[bi + 2 : bi + 2 + w])
    thr = pre - 0.25 * (pre - post)
    j = max(1, bi - w)
    while j < len(d) - 1 and d[j] >= thr:
        j += 1
    if d[j] >= thr or d[j - 1] <= d[j]:
        return float(j)
    frac = np.clip((d[j - 1] - thr) / (d[j - 1] - d[j]), 0.0, 1.0)
    return float(j - 1 + frac)


def lag(path, clock0: float, venue: str) -> dict:
    """{clock0, onset, lag_frames, status}: status 'late' (lag applied), 'synced' or 'none' (no opening found)."""
    f = None
    for G in door_grid(path, int(clock0) + 50):  # hue bands in order; the first that finds an opening
        f = onset(G, int(clock0) - SEARCH, int(clock0) + 2)
        if f is not None:
            break
    if f is None:
        return dict(clock0=clock0, onset=np.nan, lag_frames=0.0, status="none")
    net = clock0 - f - CONVENTION.get(venue, 2.0)
    late = net > TRIGGER
    return dict(clock0=clock0, onset=f, lag_frames=net if late else 0.0, status="late" if late else "synced")
