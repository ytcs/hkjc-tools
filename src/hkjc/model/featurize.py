"""Trip, clearance, lateral-calibration, and box-in features from reconstructed paths.

Consumes the path-only reconstruction output contract (``paths.parquet``, ``contract.json``,
``det_margins_final.npz``) and produces:

1. **Scale-free and era-calibrated lateral coordinates** (``lane_units``, ``lane``, ``lat_m_cal``,
   ``sd_lat_m_cal``): on drone-calibrated dates (``>= 20260107``), ``lat_m_cal`` matches
   :func:`hkjc.recon.calibration.lat_metres`; on pre-drone silk turf ovals (``2023/24`` to
   ``2025/26``), render lateral units are bridged onto the ``2026 silk`` drone anchor via the
   empirical venue x period x segment abreast-pitch ratio.
2. **Per-node tactical states** (``free``, ``cover``, ``enclosed``, ``boxed_in``, ``enclosed_late``)
   plus **uncertainty-aware probabilities** (``p_enclosed``, ``p_enclosed_late``) computed by
   propagating pair along-track and lateral standard deviations through Gaussian wall overlap.
3. **Per-horse race summaries** (``ground_excess_m``, ``ground_excess_lu``, ``bend_lane_mean``,
   ``bend_lane_rel``, ``cover_frac``, ``early_rank``, ``early_s_rel``, ``pos600_s_rel``,
   ``in_contention_600``, ``enclosed_s``, ``boxed_in_any``, ``enclosed_late_any``,
   ``enclosed_late_s``, ``p_enclosed_late_max``, ``p_enclosed_late_s``, ``free_frac``,
   ``free_valid_frac``, ``pos_ok_frac``, ``valid_frac``, ``mean_det_margin``, ``recon_ok``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import ndtr

from hkjc.recon.calibration import (
    LAT_MAP,
    LAT_M_DATES,
    LAT_RAMP,
    lat_b,
    lat_m_scope,
    lat_m_segment,
)
from hkjc.recon.contract import FIRM_SD

# -------------------------------------------------------------------------------------- lane scale
LANE_GRID, LANE_FIRM, LANE_ABREAST, LANE_MIN_GAPS = 0.5, 1.5, 1.0, 20
LANE_CUTS = (1.5, 2.5)
# Render era boundaries (YYYYMMDD, ascending)
LANE_PERIODS = (
    ("20230901", "2023/24"),
    ("20240901", "2024/25"),
    ("20250901", "2025/26 pre-drone"),
    ("20260107", "2026 silk"),
    ("20260901", "2026/27 disc"),
)
# Median race abreast pitch (>= LANE_MIN_GAPS gaps) per (venue, period, segment class) across 459
# scored turf-oval races (render units). Used both as fallback when a race has few abreast gaps
# and to bridge pre-drone silk eras onto the drone-calibrated 2026 silk lateral scale.
LANE_PITCH_POOL: dict[tuple[str, str], dict[str, float]] = {
    ("ST", "2023/24"): {
        "bend": 1.4782105789052054,
        "home": 2.22870791167592,
        "straight": 1.848585200313603,
    },
    ("ST", "2024/25"): {
        "bend": 1.7024693291082102,
        "home": 2.3872162687991367,
        "straight": 1.9687545485925788,
    },
    ("ST", "2025/26 pre-drone"): {
        "bend": 1.8955454317250395,
        "home": 2.3992178787966676,
        "straight": 2.1057563102337387,
    },
    ("ST", "2026 silk"): {
        "bend": 2.190847062604993,
        "home": 2.6282802457775274,
        "straight": 2.448576447690632,
    },
    ("ST", "2026/27 disc"): {
        "bend": 2.125265605877618,
        "home": 2.847586753518297,
        "straight": 2.34348215450569,
    },
    ("HV", "2023/24"): {
        "bend": 1.5387919617741668,
        "home": 2.323477400927679,
        "straight": 1.7300944698216623,
    },
    ("HV", "2024/25"): {
        "bend": 1.7988209095119068,
        "home": 2.5029744606568176,
        "straight": 1.8277507889349727,
    },
    ("HV", "2025/26 pre-drone"): {
        "bend": 2.065614824943134,
        "home": 2.5146546558742564,
        "straight": 1.9876326717133765,
    },
    ("HV", "2026 silk"): {
        "bend": 2.1081422779068983,
        "home": 2.6788714958951045,
        "straight": 2.2166205541601136,
    },
    ("HV", "2026/27 disc"): {
        "bend": 2.2787977140836935,
        "home": 3.2011608211831355,
        "straight": 2.2264745890481237,
    },
}
_ERA_BRIDGE_ANCHOR = "2026 silk"

# ------------------------------------------------------------------------ clearance, cover, box-in
FREE_DS = 2.4  # m along-track exclusion half-width for clear running
FREE_DLANE = 1.2  # lane-pitch exclusion half-width (~2.63 render units on 2026 silk bend)

COVER_DS = (1.0, 5.0)  # m ahead for drafting/cover
COVER_DLANE = 0.5  # lane-unit alignment window for cover
COVER_START_S = 200.0  # m from start where drafting window begins
COVER_END_D = 500.0  # m to go where drafting window ends

BOX_GRID = 0.1  # s node grid
BOX_LEN = 2.4  # m (one horse length)
BOX_BRIDGE_N = 5  # bridge valid gaps < 0.5 s
BOX_MIN_N = 10  # keep episodes >= 1.0 s
BOX_LATE_D = 600.0  # m to go: late-race window
BOX_LATE_N = 5  # minimum late nodes inside an enclosed episode for boxed_in
BOX_CLOSE_N = 10  # 1.0 s closing check window
BOX_CLOSE = -0.3  # m closing threshold over BOX_CLOSE_N
BOX_HOLD_N = 10  # minimum held nodes inside hold window
BOX_HOLD_WIN = 30  # 3.0 s hold window
BOX_CONTEND = 4.0 * BOX_LEN  # 9.6 m behind leader (capped at post)
BOX_SIGMA_S_FLOOR = 0.15  # m minimum longitudinal edge tolerance
BOX_SIGMA_L_FLOOR = 0.15  # lane-unit minimum lateral edge tolerance

EARLY_S_REF = 400.0  # m run by race leader for early_rank / early_s_rel
BEND_EXIT_M = 120.0  # m before home straight: bend-exit peel-out zone
MIDLATE_D = (200.0, 550.0)  # m to go: collider-free traffic window before final 200 m sprint


def lane_period(date: str) -> str | None:
    """Return the :data:`LANE_PERIODS` label for ``date`` (YYYYMMDD), or ``None`` if earlier."""
    out = None
    d = str(date)
    for d0, lab in LANE_PERIODS:
        if d >= d0:
            out = lab
    return out


def era_lat_metres(d, t, lat, sd_lat, t_r0: float, info) -> dict:
    """Era-calibrated lateral metres for turf ovals across all silk and disc seasons.

    On drone-calibrated dates (``date >= LAT_M_DATES[0]``), uses :func:`lat_b` directly (exact
    match to :func:`hkjc.recon.calibration.lat_metres` inside ``lat_m_scope``). On pre-drone silk
    turf ovals (``2023/24`` to ``2025/26 pre-drone``), rescales ``lat_b`` by the smooth
    ``pitch_2026_silk / pitch_era`` bridge ratio from :data:`LANE_PITCH_POOL`.

    Returns dict with ``lat_m_cal``, ``sd_lat_m_cal`` (float arrays, NaN outside turf-oval in-race
    nodes or unknown era), ``lat_m_source`` (string array: ``"drone"``, ``"extrapolated"``,
    ``"era_bridge"``, or ``""``), and ``seg`` (segment label per node).
    """
    d_arr = np.asarray(d, float)
    t_arr = np.asarray(t, float)
    lat_arr = np.asarray(lat, float)
    sdl_arr = np.asarray(sd_lat, float)
    seg = lat_m_segment(d_arr, t_arr, t_r0, info.geometry, info.course)
    in_race = seg != ""

    nan_arr = np.full(d_arr.shape, np.nan, dtype=float)
    empty_src = np.full(d_arr.shape, "", dtype=object)
    if info.surface != "turf" or info.geometry.handedness == "straight":
        return {"lat_m_cal": nan_arr, "sd_lat_m_cal": nan_arr.copy(), "lat_m_source": empty_src, "seg": seg}

    hs_len = info.geometry.home_straight(info.course)
    b_base = lat_b(d_arr, hs_len)
    scope = lat_m_scope(d_arr, t_arr, t_r0, info)

    if str(info.date) >= LAT_M_DATES[0]:
        ratio = np.ones(d_arr.shape, dtype=float)
        src = np.where(scope, "drone", np.where(in_race, "extrapolated", ""))
    else:
        per = lane_period(info.date)
        ref_pool = LANE_PITCH_POOL.get((info.venue, _ERA_BRIDGE_ANCHOR))
        era_pool = LANE_PITCH_POOL.get((info.venue, per)) if per is not None else None
        if ref_pool is None or era_pool is None:
            return {"lat_m_cal": nan_arr, "sd_lat_m_cal": nan_arr.copy(), "lat_m_source": empty_src, "seg": seg}
        r_home = ref_pool["home"] / era_pool["home"]
        r_bend = ref_pool["bend"] / era_pool["bend"]
        r_str = ref_pool["straight"] / era_pool["straight"]
        x0, x1 = LAT_RAMP
        w = np.clip((x1 - (d_arr - hs_len)) / (x1 - x0), 0.0, 1.0)
        r_ramp = r_bend + (r_home - r_bend) * w
        ratio = np.where(np.isin(seg, ["straight", "start"]), r_str, r_ramp)
        src = np.where(in_race, "era_bridge", "")

    b_eff = b_base * ratio
    lat_m = np.where(in_race, LAT_MAP[0] + b_eff * lat_arr, np.nan)
    sd_m = np.where(in_race, b_eff * sdl_arr, np.nan)
    return {"lat_m_cal": lat_m, "sd_lat_m_cal": sd_m, "lat_m_source": src, "seg": seg}


def lane_features(t, d, lat, sd_lat, seg, venue: str, date: str, far_unobs=None) -> tuple[dict, dict]:
    """Scale-free lateral position in abreast-pitch lane units (1 = rail, 2 = two-wide, 3 = 3+).

    Nodes flagged ``far_unobs`` are excluded from pitch/origin estimation and receive NaN lane units.
    Returns ``({"lane_units", "lane"}, per_class_meta)``.
    """
    t_arr, d_arr, lat_arr, sdl_arr = (np.asarray(x, float) for x in (t, d, lat, sd_lat))
    seg_arr = np.asarray(seg).astype(str)
    firm = np.isfinite(lat_arr) & (sdl_arr < LANE_FIRM)
    if far_unobs is not None:
        firm &= ~np.asarray(far_unobs, bool)
    tk = np.round(t_arr / LANE_GRID).astype(np.int64)
    grid = np.abs(t_arr / LANE_GRID - tk) < 1e-6

    gap = np.full(len(t_arr), np.nan)
    gap3 = np.full(len(t_arr), np.nan)
    gi = np.flatnonzero(grid)
    if len(gi):
        order = gi[np.argsort(tk[gi], kind="stable")]
        for idx in np.split(order, np.flatnonzero(np.diff(tk[order])) + 1):
            if len(idx) < 2:
                continue
            ab = (np.abs(d_arr[idx][:, None] - d_arr[idx][None, :]) < LANE_ABREAST) & ~np.eye(
                len(idx), dtype=bool
            )
            ab &= firm[idx][:, None] & firm[idx][None, :]
            g = np.where(ab, np.abs(lat_arr[idx][:, None] - lat_arr[idx][None, :]), np.inf).min(1)
            gap[idx] = np.where(np.isfinite(g), g, np.nan)
            inside = (
                ab
                & (seg_arr[idx][:, None] == seg_arr[idx][None, :])
                & (lat_arr[idx][None, :] < lat_arr[idx][:, None])
            )
            dep3 = inside.sum(1) == 2
            if dep3.any():
                inner_max = np.where(inside, lat_arr[idx][None, :], -np.inf).max(1)
                gap3[idx[dep3]] = lat_arr[idx[dep3]] - inner_max[dep3]

    cls = {}
    for c in ("bend", "home", "straight"):
        sel = grid & firm & (seg_arr == c)
        if not sel.any():
            continue
        g = gap[sel & np.isfinite(gap)]
        g3 = gap3[sel & np.isfinite(gap3)]
        k, lo = tk[sel], lat_arr[sel]
        o = np.argsort(k, kind="stable")
        cut = np.flatnonzero(np.diff(k[o])) + 1
        inner = np.array([v.min() for v in np.split(lo[o], cut)])
        cls[c] = {
            "pitch": float(np.median(g)) if len(g) else None,
            "n_gaps": int(len(g)),
            "origin": float(np.median(inner)),
            "pitch3": float(np.median(g3)) if len(g3) else None,
            "n_gaps3": int(len(g3)),
        }

    pool = LANE_PITCH_POOL.get((venue, lane_period(date)), {})
    used = {}
    for c in ("bend", "home", "straight"):
        v = cls.get(c)
        if v and v["n_gaps"] >= LANE_MIN_GAPS:
            own3 = v["n_gaps3"] >= LANE_MIN_GAPS
            used[c] = {
                "pitch": v["pitch"],
                "origin": v["origin"],
                "pitch_source": "race",
                "n_gaps": v["n_gaps"],
                "pitch3": v["pitch3"] if own3 else v["pitch"],
                "pitch3_source": "race" if own3 else "pitch",
                "n_gaps3": v["n_gaps3"],
            }
        else:
            o = v["origin"] if v else (cls.get("straight") or cls.get("bend") or {}).get("origin", np.nan)
            p = pool.get(c, np.nan)
            used[c] = {
                "pitch": p,
                "origin": o,
                "pitch_source": "pooled",
                "n_gaps": v["n_gaps"] if v else 0,
                "pitch3": p,
                "pitch3_source": "pitch",
                "n_gaps3": v["n_gaps3"] if v else 0,
            }

    units = np.full(len(t_arr), np.nan)
    for c in ("start", "bend", "home", "straight"):
        u = used["straight" if c == "start" else c]
        sel = firm & (seg_arr == c)
        if not sel.any() or not np.isfinite(u["pitch"]) or u["pitch"] <= 0:
            continue
        x = 1.0 + (lat_arr[sel] - u["origin"]) / u["pitch"]
        units[sel] = np.where(x <= 2.0, x, 2.0 + (x - 2.0) * u["pitch"] / u["pitch3"])

    lane = np.where(
        np.isfinite(units),
        np.where(units < LANE_CUTS[0], 1.0, np.where(units < LANE_CUTS[1], 2.0, 3.0)),
        np.nan,
    )
    return {"lane_units": units, "lane": lane}, used


def _segment_pitch_array(seg, used: dict) -> np.ndarray:
    """Per-node abreast pitch (render units) from ``lane_features`` metadata."""
    seg_arr = np.asarray(seg).astype(str)
    out = np.full(len(seg_arr), np.nan)
    for c in ("start", "bend", "home", "straight"):
        p = used["straight" if c == "start" else c]["pitch"]
        out[seg_arr == c] = p
    return out


def _dense_grid(horse_no, t, *cols):
    """Pivot long rows onto a dense ``(H, T)`` grid on :data:`BOX_GRID` ticks."""
    h_arr = np.asarray(horse_no).astype(np.int64)
    horses = np.unique(h_arr)
    k = np.round(np.asarray(t, float) / BOX_GRID).astype(np.int64)
    hi = np.searchsorted(horses, h_arr)
    ki = k - k.min()
    n_t = int(ki.max()) + 1 if len(ki) else 0
    grids = []
    for c in cols:
        g = np.full((len(horses), n_t), np.nan, dtype=float)
        g[hi, ki] = np.asarray(c, float)
        grids.append(g)
    return hi, ki, horses, grids


def free_mask(horse_no, t, s, lat, sd_s, pitch, far_unobs=None) -> np.ndarray:
    """Scale-free clear-running mask per node.

    True when the horse is firm (``sd_s < FIRM_SD``) and not ``far_unobs``, with finite ``s``,
    ``lat``, and ``pitch``, and no other such horse lies within :data:`FREE_DS` m along and
    :data:`FREE_DLANE` lane pitches across at the same time step.
    """
    if len(horse_no) == 0:
        return np.zeros(0, dtype=bool)
    far_arr = np.zeros(len(horse_no), dtype=float) if far_unobs is None else np.asarray(far_unobs, float)
    hi, ki, horses, (s_g, lat_g, sds_g, p_g, far_g) = _dense_grid(horse_no, t, s, lat, sd_s, pitch, far_arr)
    n_h = len(horses)
    firm = (
        np.isfinite(s_g)
        & np.isfinite(lat_g)
        & np.isfinite(p_g)
        & (p_g > 0)
        & (sds_g < FIRM_SD)
        & ~(far_g > 0.5)
    )
    ds = np.abs(s_g[None, :, :] - s_g[:, None, :])
    dl = np.abs(lat_g[None, :, :] - lat_g[:, None, :]) / p_g[:, None, :]
    eye = np.eye(n_h, dtype=bool)[:, :, None]
    with np.errstate(invalid="ignore"):
        near = (~eye) & firm[None, :, :] & (ds <= FREE_DS) & (dl <= FREE_DLANE)
        is_free = firm & ~near.any(axis=1)
    return is_free[hi, ki]


def cover_mask(horse_no, t, s, lane_units, far_unobs=None) -> np.ndarray:
    """Per-node drafting/cover mask.

    True when the horse has finite ``s`` and ``lane_units`` (and is not ``far_unobs``) and another
    such horse is ``COVER_DS[0] <= s_j - s_i <= COVER_DS[1]`` m ahead with
    ``|Δlane_units| < COVER_DLANE``.
    """
    if len(horse_no) == 0:
        return np.zeros(0, dtype=bool)
    far_arr = np.zeros(len(horse_no), dtype=float) if far_unobs is None else np.asarray(far_unobs, float)
    hi, ki, horses, (s_g, lu_g, far_g) = _dense_grid(horse_no, t, s, lane_units, far_arr)
    n_h = len(horses)
    ok = np.isfinite(s_g) & np.isfinite(lu_g) & ~(far_g > 0.5)
    ds = s_g[None, :, :] - s_g[:, None, :]
    dl = np.abs(lu_g[None, :, :] - lu_g[:, None, :])
    eye = np.eye(n_h, dtype=bool)[:, :, None]
    with np.errstate(invalid="ignore"):
        tuck = (~eye) & ok[None, :, :] & (ds >= COVER_DS[0]) & (ds <= COVER_DS[1]) & (dl < COVER_DLANE)
        has_cover = ok & tuck.any(axis=1)
    return has_cover[hi, ki]


def _runs(b: np.ndarray) -> list[tuple[int, int]]:
    x = np.diff(np.r_[0, b.astype(np.int8), 0])
    return list(zip(np.flatnonzero(x == 1), np.flatnonzero(x == -1)))


def _episodes(node: np.ndarray, valid: np.ndarray) -> list[list[tuple[int, int]]]:
    """Per horse ``[(a, b_exclusive)]`` bridged over valid gaps < ``BOX_BRIDGE_N``, kept >= ``BOX_MIN_N``."""
    out = []
    for i in range(node.shape[0]):
        r = _runs(node[i] & valid[i])
        eps: list[tuple[int, int]] = []
        if r:
            merged = [list(r[0])]
            for a, e in r[1:]:
                if a - merged[-1][1] < BOX_BRIDGE_N and valid[i, merged[-1][1] : a].all():
                    merged[-1][1] = e
                else:
                    merged.append([a, e])
            eps = [(a, e) for a, e in merged if e - a >= BOX_MIN_N]
        out.append(eps)
    return out


def _binary_walls(s_g, lat_g, lu_g, p_g):
    """Binary ``(ahead, enclosed)`` masks ``(H, T)`` and nearest ahead-wall horse index ``(-1 none)``."""
    n_h = s_g.shape[0]
    ok = np.isfinite(lu_g) & np.isfinite(s_g) & np.isfinite(p_g) & (p_g > 0)
    ds = s_g[None, :, :] - s_g[:, None, :]
    dl = (lat_g[None, :, :] - lat_g[:, None, :]) / p_g[:, None, :]
    okj = ok[None, :, :] & ok[:, None, :] & ~np.eye(n_h, dtype=bool)[:, :, None]
    with np.errstate(invalid="ignore"):
        ahead_j = okj & (ds > 0.0) & (ds <= 2.0 * BOX_LEN) & (np.abs(dl) < 1.0)
        side = okj & (np.abs(ds) < BOX_LEN)
        outside = (side & (dl > 0.0) & (dl < 2.0)).any(axis=1)
        inside = (side & (-dl > 0.0) & (-dl < 2.0)).any(axis=1)
        ahead = ahead_j.any(axis=1)
        enc = ahead & outside & (inside | (lu_g < LANE_CUTS[0]))
        nearest = np.where(ahead, np.argmin(np.where(ahead_j, ds, np.inf), axis=1), -1)
    return ahead & ok, enc & ok, nearest


def _held_up(i: int, la: int, lb: int, s_g, lat_g, p_g, late_ok, nearest) -> bool:
    """True when enclosed horse ``i`` closes onto its ahead wall and is held behind it."""
    n_t = s_g.shape[1]
    for tk in range(max(la - BOX_CLOSE_N, BOX_CLOSE_N), lb):
        j = int(nearest[i, tk])
        if j < 0 or not (late_ok[i, tk] and late_ok[i, tk - BOX_CLOSE_N]):
            continue
        d0 = s_g[j, tk] - s_g[i, tk]
        d1 = s_g[j, tk - BOX_CLOSE_N] - s_g[i, tk - BOX_CLOSE_N]
        if not (np.isfinite(d0) and np.isfinite(d1) and d0 - d1 <= BOX_CLOSE):
            continue
        sl = slice(tk, min(tk + BOX_HOLD_WIN, n_t))
        with np.errstate(invalid="ignore"):
            ds = s_g[j, sl] - s_g[i, sl]
            dl = (lat_g[j, sl] - lat_g[i, sl]) / p_g[i, sl]
            held = (ds > 0.0) & (ds <= BOX_LEN) & (np.abs(dl) < 1.0) & late_ok[i, sl] & late_ok[j, sl]
        return int(held.sum()) >= BOX_HOLD_N
    return False


def _prob_interval(mean: np.ndarray, sd: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Gaussian probability ``P(lo < X < hi)`` for ``X ~ N(mean, sd^2)``."""
    return np.clip(ndtr((hi - mean) / sd) - ndtr((lo - mean) / sd), 0.0, 1.0)


def _prob_walls(s_g, lat_g, lu_g, p_g, sds_g, sdl_g):
    """Uncertainty-propagated ``p_enclosed`` per ``(H, T)`` node via Gaussian wall overlap.

    For each pair ``(i, j)``, longitudinal relative error has standard deviation
    ``sqrt(sds_i^2 + sds_j^2)`` (floored at :data:`BOX_SIGMA_S_FLOOR`) and lateral error in lane
    units has standard deviation ``sqrt(sdl_i^2 + sdl_j^2) / pitch_i`` (floored at
    :data:`BOX_SIGMA_L_FLOOR`). Wall probabilities combine neighbours via noisy-OR and combine
    independent walls multiplicatively: ``p_enclosed = p_ahead * p_outside * p_inside``.
    """
    n_h = s_g.shape[0]
    ok = np.isfinite(lu_g) & np.isfinite(s_g) & np.isfinite(p_g) & (p_g > 0)
    sds_clean = np.where(np.isfinite(sds_g), sds_g, 0.0)
    sdl_clean = np.where(np.isfinite(sdl_g), sdl_g, 0.0)

    ds = s_g[None, :, :] - s_g[:, None, :]
    dl = (lat_g[None, :, :] - lat_g[:, None, :]) / p_g[:, None, :]
    sig_s = np.maximum(np.sqrt(sds_clean[:, None, :] ** 2 + sds_clean[None, :, :] ** 2), BOX_SIGMA_S_FLOOR)
    sig_l = np.maximum(
        np.sqrt(sdl_clean[:, None, :] ** 2 + sdl_clean[None, :, :] ** 2) / np.where(p_g > 0, p_g, 1.0)[:, None, :],
        BOX_SIGMA_L_FLOOR,
    )
    okj = ok[None, :, :] & ok[:, None, :] & ~np.eye(n_h, dtype=bool)[:, :, None]

    with np.errstate(invalid="ignore"):
        p_ah_j = np.where(
            okj,
            _prob_interval(ds, sig_s, 0.0, 2.0 * BOX_LEN) * _prob_interval(dl, sig_l, -1.0, 1.0),
            0.0,
        )
        p_side_s = _prob_interval(ds, sig_s, -BOX_LEN, BOX_LEN)
        p_out_j = np.where(okj, p_side_s * _prob_interval(dl, sig_l, 0.0, 2.0), 0.0)
        p_in_j = np.where(okj, p_side_s * _prob_interval(-dl, sig_l, 0.0, 2.0), 0.0)

    p_ahead = 1.0 - np.prod(1.0 - p_ah_j, axis=1)
    p_outside = 1.0 - np.prod(1.0 - p_out_j, axis=1)
    p_in_horse = 1.0 - np.prod(1.0 - p_in_j, axis=1)

    sig_l_self = np.maximum(sdl_clean / np.where(p_g > 0, p_g, 1.0), BOX_SIGMA_L_FLOOR)
    with np.errstate(invalid="ignore"):
        p_rail = np.where(ok, ndtr((LANE_CUTS[0] - lu_g) / sig_l_self), 0.0)
    p_inside = 1.0 - (1.0 - p_in_horse) * (1.0 - p_rail)
    return np.where(ok, p_ahead * p_outside * p_inside, 0.0)


def box_features(horse_no, t, s, d, lat, sd_s, sd_lat, lane_units, seg, used: dict, far_unobs=None) -> dict:
    """Binary and probabilistic traffic/box-in indicators per node.

    Pass field-relative uncertainty (``sd_s_rel`` if available, otherwise ``sd_s``) as ``sd_s``
    so pair wall probabilities reflect along-track gap, per-horse, and identity uncertainty.
    Nodes flagged ``far_unobs`` are excluded as both subjects and walls.

    Returns dict with boolean ``enclosed``, ``boxed_in``, ``enclosed_late`` and float
    ``p_enclosed``, ``p_enclosed_late`` (in ``[0, 1]``, ``0.0`` where ``lane_units`` is NaN or
    ``far_unobs`` is True).
    """
    n = len(horse_no)
    if n == 0:
        z_b = np.zeros(0, dtype=bool)
        z_f = np.zeros(0, dtype=float)
        return {
            "enclosed": z_b,
            "boxed_in": z_b.copy(),
            "enclosed_late": z_b.copy(),
            "p_enclosed": z_f,
            "p_enclosed_late": z_f.copy(),
        }

    pitch = _segment_pitch_array(seg, used)
    far_arr = np.zeros(n, dtype=float) if far_unobs is None else np.asarray(far_unobs, float)
    hi, ki, _horses, (s_g, d_g, lat_g, lu_g, p_g, sds_g, sdl_g, far_g) = _dense_grid(
        horse_no, t, s, d, lat, lane_units, pitch, sd_s, sd_lat, far_arr
    )
    lu_g = np.where(far_g > 0.5, np.nan, lu_g)
    valid = np.isfinite(lu_g) & np.isfinite(s_g) & np.isfinite(p_g) & (p_g > 0)
    _ahead, enc, nearest = _binary_walls(s_g, lat_g, lu_g, p_g)

    late_ok = valid & (d_g <= BOX_LATE_D)
    enc_out = np.zeros(s_g.shape, dtype=bool)
    box_out = np.zeros(s_g.shape, dtype=bool)
    for i, eps in enumerate(_episodes(enc, valid)):
        for a, b in eps:
            enc_out[i, a:b] = True
            late = np.flatnonzero(late_ok[i, a:b]) + a
            if len(late) >= BOX_LATE_N and _held_up(i, int(late[0]), int(late[-1]) + 1, s_g, lat_g, p_g, late_ok, nearest):
                box_out[i, late[0] : late[-1] + 1] = True

    with np.errstate(invalid="ignore"):
        d_min = np.where(np.isfinite(d_g), d_g, np.inf).min(axis=0)
        gap_lead = d_g - np.maximum(d_min, 0.0)[None, :]
        contend = gap_lead <= BOX_CONTEND

    late_enc_out = np.zeros(s_g.shape, dtype=bool)
    for i, eps in enumerate(_episodes(enc & late_ok & contend, valid)):
        for a, b in eps:
            late_enc_out[i, a:b] = True

    p_enc = _prob_walls(s_g, lat_g, lu_g, p_g, sds_g, sdl_g)
    sig_s_self = np.maximum(np.where(np.isfinite(sds_g), sds_g, 0.0), BOX_SIGMA_S_FLOOR)
    with np.errstate(invalid="ignore"):
        p_contend = np.where(late_ok & np.isfinite(gap_lead), ndtr((BOX_CONTEND - gap_lead) / sig_s_self), 0.0)
    p_enc_late = p_enc * p_contend

    return {
        "enclosed": enc_out[hi, ki],
        "boxed_in": box_out[hi, ki],
        "enclosed_late": late_enc_out[hi, ki],
        "p_enclosed": p_enc[hi, ki],
        "p_enclosed_late": p_enc_late[hi, ki],
    }


def bend_curvature(d, geometry) -> np.ndarray:
    """Approximate rail curvature ``κ(d)`` (rad/m) per node from :class:`TrackGeometry`.

    Each bend segment ``(a, b)`` of a turf/AWT oval turns ``π`` radians over arc length ``b - a``,
    so running at lateral offset ``r`` metres outside the rail over step ``Δs`` adds ``r * κ(d) * Δs``
    metres of extra distance. Returns ``0.0`` on straights and outside the race.
    """
    d_arr = np.asarray(d, float)
    kappa = np.zeros(d_arr.shape, dtype=float)
    if not geometry.bend_segments:
        return kappa
    fin = np.isfinite(d_arr) & (d_arr >= 0.0)
    dm = np.mod(np.where(fin, d_arr, 0.0), geometry.circumference)
    for a, b in geometry.bend_segments:
        if b > a:
            on = fin & (dm >= a) & (dm < b)
            kappa[on] = np.pi / (b - a)
    return kappa


def _rolling_mean_1d(x: np.ndarray, win: int) -> float:
    """Maximum rolling mean of length ``win`` over 1D array ``x`` (0.0 if shorter than ``win``)."""
    if len(x) < win:
        return float(np.mean(x)) if len(x) else 0.0
    cs = np.cumsum(np.r_[0.0, x])
    return float(np.max((cs[win:] - cs[:-win]) / win))


def horse_trip_summary(
    node_df: pl.DataFrame,
    info,
    contract: dict | None = None,
    det_margins: dict[int, float] | None = None,
) -> pl.DataFrame:
    """Aggregate node-level features into one row per horse for downstream modelling."""
    dist = float(info.distance)
    recon_ok = None if contract is None else contract.get("quality", {}).get("recon_ok")

    # Turning count in units of pi for the race's distance (matching TD1 definition)
    dg = np.arange(0.5, dist, 1.0)
    turns_pi = float(bend_curvature(dg, info.geometry).sum() / np.pi)

    # Race-level leader checkpoints at s_leader = EARLY_S_REF (400 m) and d_leader = BOX_LATE_D (600 m)
    early_pos: dict[int, float] = {}
    pos600: dict[int, float] = {}
    t_arr = node_df["t"].to_numpy().astype(float)
    s_arr = node_df["s"].to_numpy().astype(float)
    h_arr = node_df["horse_no"].to_numpy().astype(int)
    if len(t_arr):
        hi, ki, horses, (s_g,) = _dense_grid(h_arr, t_arr, s_arr)
        with np.errstate(invalid="ignore"):
            s_lead = np.nanmax(s_g, axis=0)
        # Early checkpoint: first tick where leader reaches min(EARLY_S_REF, 0.4 * dist)
        s_early_target = min(EARLY_S_REF, 0.4 * dist)
        k_early = np.flatnonzero(s_lead >= s_early_target)
        if len(k_early):
            col = s_g[:, int(k_early[0])]
            lead_val = float(np.nanmax(col))
            for idx_h, h in enumerate(horses):
                if np.isfinite(col[idx_h]):
                    early_pos[int(h)] = float(col[idx_h] - lead_val)
        # Late contention checkpoint: first tick where leader reaches d = BOX_LATE_D (s = dist - 600)
        s_late_target = dist - BOX_LATE_D
        if s_late_target > 0:
            k_late = np.flatnonzero(s_lead >= s_late_target)
            if len(k_late):
                col = s_g[:, int(k_late[0])]
                lead_val = float(np.nanmax(col))
                for idx_h, h in enumerate(horses):
                    if np.isfinite(col[idx_h]):
                        pos600[int(h)] = float(col[idx_h] - lead_val)

    # Normalized early rank [0, 1] (0 = leader, 1 = last)
    early_rank: dict[int, float] = {}
    if len(early_pos) >= 2:
        ordered = sorted(early_pos, key=lambda h: early_pos[h], reverse=True)
        early_rank = {h: i / (len(ordered) - 1) for i, h in enumerate(ordered)}

    # Rail baseline in lat_m_cal on bends (innermost firm bend node median across time, excluding far_unobs)
    has_far_col = "far_unobs" in node_df.columns
    not_far_all = ~node_df["far_unobs"].to_numpy().astype(bool) if has_far_col else np.ones(node_df.height, dtype=bool)
    bend_mask_all = (node_df["seg"].to_numpy() == "bend") & np.isfinite(node_df["lat_m_cal"].to_numpy()) & not_far_all
    if bend_mask_all.any():
        b_expr = (pl.col("seg") == "bend") & pl.col("lat_m_cal").is_finite() & (pl.col("sd_lat") < LANE_FIRM)
        if has_far_col:
            b_expr = b_expr & ~pl.col("far_unobs")
        b_df = node_df.filter(b_expr)
        if b_df.height:
            rail_m_bend = float(b_df.group_by("t").agg(pl.col("lat_m_cal").min())["lat_m_cal"].median())
        else:
            rail_m_bend = float(np.nanmin(node_df["lat_m_cal"].to_numpy()[bend_mask_all]))
    else:
        rail_m_bend = np.nan

    rows = []
    hs_len = info.geometry.home_straight(info.course)
    for (h,), g in node_df.sort("horse_no", "t").group_by(["horse_no"], maintain_order=True):
        h_int = int(h)
        t_h = g["t"].to_numpy().astype(float)
        s_h = g["s"].to_numpy().astype(float)
        d_h = dist - s_h
        seg_h = g["seg"].to_numpy().astype(str)
        lu_h = g["lane_units"].to_numpy().astype(float)
        lm_h = g["lat_m_cal"].to_numpy().astype(float)
        free_h = g["free"].to_numpy().astype(bool)
        cov_h = g["cover"].to_numpy().astype(bool)
        enc_h = g["enclosed"].to_numpy().astype(bool)
        box_h = g["boxed_in"].to_numpy().astype(bool)
        el_h = g["enclosed_late"].to_numpy().astype(bool)
        penc_h = g["p_enclosed"].to_numpy().astype(float)
        pel_h = g["p_enclosed_late"].to_numpy().astype(float)

        in_race = seg_h != ""
        has_valid = "valid" in g.columns
        has_pos_ok = "pos_ok" in g.columns
        has_far = "far_unobs" in g.columns
        val_h = g["valid"].to_numpy().astype(bool) if has_valid else np.zeros(len(t_h), dtype=bool)
        pok_h = g["pos_ok"].to_numpy().astype(bool) if has_pos_ok else np.zeros(len(t_h), dtype=bool)
        far_h = g["far_unobs"].to_numpy().astype(bool) if has_far else np.zeros(len(t_h), dtype=bool)
        obs_h = ~far_h

        # Bend width (full, early-bend ground loss vs bend-exit peel-out) and integrated excess ground
        on_bend = (seg_h == "bend") & np.isfinite(lu_h) & obs_h
        on_bend_early = on_bend & (d_h > hs_len + BEND_EXIT_M)
        on_bend_exit = on_bend & (d_h <= hs_len + BEND_EXIT_M)
        bend_lu_mean = float(np.mean(lu_h[on_bend])) if on_bend.sum() >= 10 else np.nan
        bend_early_lu_mean = float(np.mean(lu_h[on_bend_early])) if on_bend_early.sum() >= 10 else np.nan
        bend_exit_lu_mean = float(np.mean(lu_h[on_bend_exit])) if on_bend_exit.sum() >= 10 else np.nan
        on_bend_m = (seg_h == "bend") & np.isfinite(lm_h) & obs_h
        bend_lm_mean = float(np.mean(lm_h[on_bend_m])) if on_bend_m.sum() >= 10 else np.nan

        kappa = bend_curvature(d_h, info.geometry)
        ds_step = np.maximum(np.diff(s_h, prepend=s_h[0]), 0.0) if len(s_h) else np.zeros(0)
        dtheta = kappa * ds_step
        bend_pts = (dtheta > 0) & np.isfinite(lu_h) & obs_h
        ge_lu = float(np.sum(np.maximum(lu_h[bend_pts] - 1.0, 0.0) * dtheta[bend_pts])) if bend_pts.any() else np.nan
        bend_pts_m = (dtheta > 0) & np.isfinite(lm_h) & np.isfinite(rail_m_bend) & obs_h
        ge_m = (
            float(np.sum(np.maximum(lm_h[bend_pts_m] - rail_m_bend, 0.0) * dtheta[bend_pts_m]))
            if bend_pts_m.any()
            else np.nan
        )
        bend_pts_early_m = bend_pts_m & (d_h > hs_len + BEND_EXIT_M)
        ge_early_m = (
            float(np.sum(np.maximum(lm_h[bend_pts_early_m] - rail_m_bend, 0.0) * dtheta[bend_pts_early_m]))
            if bend_pts_early_m.any()
            else np.nan
        )

        # Cover fraction in drafting window [200 m run .. 500 m to go]
        cov_win = (s_h >= COVER_START_S) & (d_h >= COVER_END_D) & np.isfinite(lu_h) & obs_h
        cov_frac = float(cov_h[cov_win].mean()) if cov_win.sum() >= 20 else np.nan

        # Collider-free mid-late traffic window [200..550 m to go] (strictly before final sprint)
        ml_win = (d_h >= MIDLATE_D[0]) & (d_h <= MIDLATE_D[1]) & np.isfinite(lu_h) & obs_h
        enc_ml_s = float(enc_h[ml_win].sum() * BOX_GRID)
        p_enc_ml_max = _rolling_mean_1d(penc_h[ml_win], BOX_MIN_N) if ml_win.sum() >= BOX_MIN_N else 0.0
        p_enc_ml_s = float(penc_h[ml_win].sum() * BOX_GRID)

        # Coverage fractions over in-race nodes
        n_ir = int(in_race.sum())
        free_frac = float(free_h[in_race].mean()) if n_ir else np.nan
        valid_frac = float(val_h[in_race].mean()) if (n_ir and has_valid) else np.nan
        pos_ok_frac = float(pok_h[in_race].mean()) if (n_ir and has_pos_ok) else np.nan
        far_unobs_frac = float(far_h[in_race].mean()) if (n_ir and has_far) else np.nan
        free_valid_frac = float((free_h & val_h)[in_race].mean()) if (n_ir and has_valid) else np.nan
        free_pos_ok_frac = float((free_h & pok_h)[in_race].mean()) if (n_ir and has_pos_ok) else np.nan

        # Late probabilistic episode score (max 1.0 s rolling mean and expected seconds)
        p600_val = pos600.get(h_int, np.nan)
        rows.append(
            {
                "horse_no": h_int,
                "turns_pi": turns_pi,
                "bend_lane_mean": bend_lu_mean,
                "bend_early_lane_mean": bend_early_lu_mean,
                "bend_exit_lane_mean": bend_exit_lu_mean,
                "bend_lat_m_mean": bend_lm_mean,
                "ground_excess_lu": ge_lu,
                "ground_excess_m": ge_m,
                "ground_excess_early_m": ge_early_m,
                "cover_frac": cov_frac,
                "early_s_rel": early_pos.get(h_int, np.nan),
                "early_rank": early_rank.get(h_int, np.nan),
                "pos600_s_rel": p600_val,
                "in_contention_600": bool(np.isfinite(p600_val) and p600_val >= -BOX_CONTEND),
                "enclosed_s": float(enc_h.sum() * BOX_GRID),
                "boxed_in_any": bool(box_h.any()),
                "enclosed_late_any": bool(el_h.any()),
                "enclosed_late_s": float(el_h.sum() * BOX_GRID),
                "p_enclosed_late_max": _rolling_mean_1d(pel_h, BOX_MIN_N),
                "p_enclosed_late_s": float(pel_h.sum() * BOX_GRID),
                "enc_midlate_s": enc_ml_s,
                "p_enc_midlate_max": p_enc_ml_max,
                "p_enc_midlate_s": p_enc_ml_s,
                "free_frac": free_frac,
                "free_valid_frac": free_valid_frac,
                "free_pos_ok_frac": free_pos_ok_frac,
                "valid_frac": valid_frac,
                "pos_ok_frac": pos_ok_frac,
                "far_unobs_frac": far_unobs_frac,
                "mean_det_margin": float(det_margins.get(h_int, np.nan)) if det_margins is not None else np.nan,
                "recon_ok": recon_ok,
            }
        )

    out = pl.DataFrame(rows)
    if out.height == 0:
        return out
    rel_cols = []
    for src_col, dst_col in (
        ("bend_lane_mean", "bend_lane_rel"),
        ("bend_early_lane_mean", "bend_early_lane_rel"),
        ("bend_exit_lane_mean", "bend_exit_lane_rel"),
    ):
        arr = out[src_col].to_numpy().astype(float)
        med = float(np.nanmedian(arr)) if np.isfinite(arr).any() else np.nan
        rel_cols.append(pl.Series(dst_col, arr - med, dtype=pl.Float64))
    return out.with_columns(rel_cols)


def featurize_paths(
    paths: pl.DataFrame,
    info,
    t_r0: float | None = None,
    contract: dict | None = None,
    det_margins: dict[int, float] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Compute node-level and per-horse trip features from a ``paths.parquet`` DataFrame.

    Returns ``(node_df, horse_df, meta)``.
    """
    t_arr = paths["t"].to_numpy().astype(float)
    s_arr = paths["s"].to_numpy().astype(float)
    d_arr = float(info.distance) - s_arr
    lat_arr = paths["lat"].to_numpy().astype(float)
    sdl_arr = paths["sd_lat"].to_numpy().astype(float)
    sds_arr = paths["sd_s"].to_numpy().astype(float)
    sds_rel = paths["sd_s_rel"].to_numpy().astype(float) if "sd_s_rel" in paths.columns else sds_arr
    far_arr = paths["far_unobs"].to_numpy().astype(bool) if "far_unobs" in paths.columns else None
    h_arr = paths["horse_no"].to_numpy().astype(np.int64)
    t0 = float(np.nanmin(t_arr)) if (t_r0 is None and len(t_arr)) else float(t_r0 or 0.0)

    era = era_lat_metres(d_arr, t_arr, lat_arr, sdl_arr, t0, info)
    seg = era["seg"]
    lanes, used = lane_features(t_arr, d_arr, lat_arr, sdl_arr, seg, info.venue, info.date, far_unobs=far_arr)
    pitch = _segment_pitch_array(seg, used)

    is_free = free_mask(h_arr, t_arr, s_arr, lat_arr, sds_arr, pitch, far_unobs=far_arr)
    has_cov = cover_mask(h_arr, t_arr, s_arr, lanes["lane_units"], far_unobs=far_arr)
    box = box_features(
        h_arr, t_arr, s_arr, d_arr, lat_arr, sds_rel, sdl_arr, lanes["lane_units"], seg, used, far_unobs=far_arr
    )

    node_df = paths.with_columns(
        [
            pl.Series("d", d_arr, dtype=pl.Float64),
            pl.Series("seg", seg.astype(str), dtype=pl.Utf8),
            pl.Series("lat_m_cal", era["lat_m_cal"], dtype=pl.Float64),
            pl.Series("sd_lat_m_cal", era["sd_lat_m_cal"], dtype=pl.Float64),
            pl.Series("lat_m_source", era["lat_m_source"].astype(str), dtype=pl.Utf8),
            pl.Series("lane_units", lanes["lane_units"], dtype=pl.Float64),
            pl.Series("lane", lanes["lane"], dtype=pl.Float64),
            pl.Series("free", is_free, dtype=pl.Boolean),
            pl.Series("cover", has_cov, dtype=pl.Boolean),
            pl.Series("enclosed", box["enclosed"], dtype=pl.Boolean),
            pl.Series("boxed_in", box["boxed_in"], dtype=pl.Boolean),
            pl.Series("enclosed_late", box["enclosed_late"], dtype=pl.Boolean),
            pl.Series("p_enclosed", box["p_enclosed"], dtype=pl.Float64),
            pl.Series("p_enclosed_late", box["p_enclosed_late"], dtype=pl.Float64),
        ]
    )
    horse_df = horse_trip_summary(node_df, info, contract=contract, det_margins=det_margins)
    meta = {
        "period": lane_period(info.date),
        "t_r0": t0,
        "lane_classes": used,
        "recon_ok": None if contract is None else contract.get("quality", {}).get("recon_ok"),
        "far_unobs_share": None if contract is None else contract.get("quality", {}).get("far_unobs_share"),
    }
    return node_df, horse_df, meta


def _load_horse_margins(run_dir: Path) -> dict[int, float] | None:
    """Per-horse mean detection log-odds margin from ``det_margins_final.npz``."""
    mp = run_dir / "det_margins_final.npz"
    if not mp.exists():
        return None
    data = np.load(mp)
    margins = data["margin"].astype(float)
    if "labels" in data:
        labels = data["labels"].astype(int)
    else:
        lp = run_dir / "det_labels_final.npz"
        if not lp.exists():
            return None
        labels = np.load(lp)["labels"].astype(int)
    out = {}
    for h in np.unique(labels[labels > 0]):
        vals = margins[labels == h]
        fin = vals[np.isfinite(vals)]
        if len(fin):
            out[int(h)] = float(np.mean(fin))
    return out


def featurize_race(run_dir: str | Path, info) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Load a reconstructed race directory and compute node- and horse-level modelling features."""
    rdir = Path(run_dir)
    paths = pl.read_parquet(rdir / "paths.parquet")
    t_r0 = None
    tp = rdir / "tracks.npz"
    if tp.exists():
        t_tracks = np.load(tp, allow_pickle=True)["t"]
        if len(t_tracks):
            t_r0 = float(np.min(t_tracks))
    cp = rdir / "contract.json"
    contract = json.loads(cp.read_text()) if cp.exists() else None
    det_margins = _load_horse_margins(rdir)
    return featurize_paths(paths, info, t_r0=t_r0, contract=contract, det_margins=det_margins)
