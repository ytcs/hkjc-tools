"""Pre-race L2 trip-expectation features, ridge predictor, and expected trip cost.

Strict design invariants:
1. **Zero market leakage:** Betting odds and market probabilities never enter pre-race features
   or model fits; ``build_prerace_trip_features`` explicitly ignores any odds or outcome columns
   present in ``races_df``.
2. **Strict causal history:** Every historical horse, jockey, and trainer running-style feature
   for a race on date ``d`` uses exclusively official runs dated strictly ``< d``.
3. **Lean runtime:** Pure NumPy / Polars / SciPy implementation with no JAX or GBDT runtime
   dependency.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from hkjc.data.tracks import track_for

# -------------------------------------------------------------------------------------- constants
DEFAULT_HORSE_HALF_LIFE = 3.0  # runs (matches empirical AR(1) half-life ~2.9 runs)
DEFAULT_HORSE_PRIOR = 1.5  # Bayesian shrinkage pseudo-count toward neutral 0.5
DEFAULT_HORSE_DRAW_ADJ = 0.22  # draw-adjustment slope removed before updating horse style
DEFAULT_SEC1_PRIOR = 2.0  # Bayesian shrinkage pseudo-count for relative first-section time (%)
DEFAULT_JOCKEY_PRIOR = 30.0  # Bayesian shrinkage pseudo-count for jockey tactical residual
DEFAULT_TRAINER_PRIOR = 30.0  # Bayesian shrinkage pseudo-count for trainer tactical residual
DEFAULT_FRONT_CUTOFF = 0.32  # g_i threshold defining expected front-runners

# Physical straight run (metres) from starting stalls to first bend entry on HKJC courses.
# Chute starts (HV 1000/1200, ST 2400) begin on straight extensions not encoded in the oval loop.
_HKJC_FIRST_TURN_M: dict[tuple[str, str, int], float] = {
    ("HV", "turf", 1000): 410.0,
    ("HV", "turf", 1200): 280.0,
    ("HV", "turf", 1650): 170.0,
    ("HV", "turf", 1800): 320.0,
    ("HV", "turf", 2200): 130.0,
    ("ST", "turf", 1000): 1000.0,
    ("ST", "turf", 1200): 300.0,
    ("ST", "turf", 1400): 500.0,
    ("ST", "turf", 1600): 700.0,
    ("ST", "turf", 1800): 900.0,
    ("ST", "turf", 2000): 100.0,
    ("ST", "turf", 2400): 500.0,
}

# Feature tiers for structured L2 evaluation and default modelling
TIER0_DRAW_FEATURES: tuple[str, ...] = (
    "draw_norm",
    "field_size",
    "course_width",
)

TIER0_GEOM_FEATURES: tuple[str, ...] = (
    "draw_norm",
    "draw_norm_sq",
    "field_size",
    "course_width",
    "dist_to_first_turn_km",
    "inv_dist_to_turn",
    "turns_pi",
    "is_hv",
    "dist_km",
    "going_soft",
    "going_firm",
    "draw_x_inv_turn",
    "draw_x_turns_pi",
)

TIER1_HORSE_JOCKEY_FEATURES: tuple[str, ...] = (
    "horse_g_ewma",
    "horse_g_sq",
    "horse_g_mean",
    "horse_g_front_rate",
    "horse_sec1_ewma",
    "horse_log_n_prior",
    "horse_is_debut",
    "jockey_g_resid",
    "jockey_g_mean",
    "trainer_g_resid",
)

TIER2_MULTIAGENT_FEATURES: tuple[str, ...] = (
    "g_rel_field",
    "g_rank_field",
    "inside_faster_count",
    "inside_faster_frac",
    "outside_faster_count",
    "outside_faster_frac",
    "inside_pace_pressure",
    "outside_pace_pressure",
    "inside_nbr_g_diff",
    "outside_nbr_g_diff",
    "field_front_count",
    "field_pace_mean",
    "draw_x_speed",
    "draw_x_inside_faster",
    "rail_x_outside_faster",
    "rail_x_slow",
)

TIER0_FEATURES: tuple[str, ...] = TIER0_GEOM_FEATURES
TIER1_FEATURES: tuple[str, ...] = TIER0_GEOM_FEATURES + TIER1_HORSE_JOCKEY_FEATURES
TIER2_FEATURES: tuple[str, ...] = TIER1_FEATURES + TIER2_MULTIAGENT_FEATURES

TRIP_TARGETS: tuple[str, ...] = (
    "early_rank",
    "bend_early_lane_rel",
    "ground_excess_early_m",
    "cover_frac",
    "p_enc_midlate_max",
)

DEFAULT_CLIP_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "early_rank": (0.0, 1.0),
    "cover_frac": (0.0, 1.0),
    "p_enc_midlate_max": (0.0, 1.0),
    "ground_excess_early_m": (0.0, None),
}

# Physically grounded default trip-cost weights (positive = harder / more costly trip in metres).
# When ``scale_bend_by_turns=True`` and ``turns_pi`` is present, ``bend_early_lane_rel`` is
# multiplied by ``turns_pi`` (metres of finish-margin drag per lane-turn).
DEFAULT_TRIP_COST_WEIGHTS: dict[str, float] = {
    "bend_early_lane_rel": 1.80,
    "cover_frac": -5.00,
    "p_enc_midlate_max": 5.50,
}

_COURSE_CODE_RE = re.compile(r'"([A-C](?:\+\d)?)"|\b([A-C](?:\+\d)?)\b', re.IGNORECASE)
_AWT_TOKENS = ("ALL WEATHER", "AWT", "DIRT")


# -------------------------------------------------------------------------------------- geometry & parsing
def parse_surface(course: str | None, surface: str | None = None) -> str:
    """Infer canonical surface (``'turf'`` or ``'awt'``) from HKJC course/surface strings."""
    if surface is not None and str(surface).strip():
        s = str(surface).strip().upper()
        if any(tok in s for tok in _AWT_TOKENS):
            return "awt"
        if "TURF" in s:
            return "turf"
    c = str(course or "").strip().upper()
    if any(tok in c for tok in _AWT_TOKENS):
        return "awt"
    return "turf"


def parse_course_code(course: str | None) -> str:
    """Extract HKJC course setting code (e.g. ``'A'``, ``'B+2'``, ``'C+3'``, ``'AWT'``)."""
    raw = str(course or "").strip()
    if not raw:
        return "A"
    up = raw.upper()
    if any(tok in up for tok in _AWT_TOKENS):
        return "AWT"
    m = _COURSE_CODE_RE.search(up)
    if m:
        return (m.group(1) or m.group(2)).upper()
    return "A"


def dist_to_first_turn(venue: str, distance: float, surface: str = "turf") -> float:
    """Distance in metres from starting stalls to the first bend entry."""
    v = (venue or "").strip().upper()
    s = parse_surface(None, surface)
    d_int = int(round(float(distance)))
    hit = _HKJC_FIRST_TURN_M.get((v, s, d_int))
    if hit is not None:
        return hit
    geom = track_for(v, float(distance), s)
    if geom.handedness == "straight" or not geom.bend_segments:
        return float(distance)
    for step in range(0, max(d_int, 1), 5):
        if geom.is_bend(float(distance) - float(step)):
            return float(step)
    return float(distance)


def course_turns_pi(venue: str, distance: float, surface: str = "turf") -> float:
    """Total turning angle of a race course in units of ``pi`` (purely geometric, pre-race)."""
    v = (venue or "").strip().upper()
    s = parse_surface(None, surface)
    geom = track_for(v, float(distance), s)
    if geom.handedness == "straight" or not geom.bend_segments:
        return 0.0
    dg = np.arange(0.5, float(distance), 1.0)
    dm = np.mod(dg, geom.circumference)
    turns = 0.0
    for a, b in geom.bend_segments:
        if b > a:
            turns += float(np.sum((dm >= a) & (dm < b))) / (b - a)
    return turns


def parse_first_call(running_pos: str | None) -> int | None:
    """Parse the first running-position call from an HKJC ``RunningPosition`` string."""
    if running_pos is None:
        return None
    txt = str(running_pos).strip()
    if not txt or txt == "--":
        return None
    first = txt.split()[0]
    try:
        val = int(first)
    except ValueError:
        return None
    return val if val >= 1 else None


def _norm_date(val: object) -> str:
    """Normalize date string to compact sortable ``YYYYMMDD``."""
    s = str(val or "").strip().replace("-", "").replace("/", "")
    return s


def _going_flags(going: str | None) -> tuple[float, float]:
    """Return ``(going_soft, going_firm)`` indicators from HKJC going string."""
    g = str(going or "").strip().upper()
    soft = 1.0 if any(tok in g for tok in ("YIELDING", "SOFT", "SLOW", "HEAVY")) else 0.0
    firm = 1.0 if "FIRM" in g else 0.0
    return soft, firm


# -------------------------------------------------------------------------------------- causal history state
@dataclass
class _HistoryState:
    """Mutable causal state updated strictly after each historical race date."""

    horse_w: dict[str, float]
    horse_g_sum: dict[str, float]
    horse_raw_cnt: dict[str, int]
    horse_raw_sum: dict[str, float]
    horse_front_sum: dict[str, float]
    horse_sec1_w: dict[str, float]
    horse_sec1_sum: dict[str, float]
    jockey_cnt: dict[str, float]
    jockey_resid_sum: dict[str, float]
    jockey_raw_sum: dict[str, float]
    trainer_cnt: dict[str, float]
    trainer_resid_sum: dict[str, float]

    @classmethod
    def empty(cls) -> _HistoryState:
        return cls(
            horse_w={},
            horse_g_sum={},
            horse_raw_cnt={},
            horse_raw_sum={},
            horse_front_sum={},
            horse_sec1_w={},
            horse_sec1_sum={},
            jockey_cnt={},
            jockey_resid_sum={},
            jockey_raw_sum={},
            trainer_cnt={},
            trainer_resid_sum={},
        )


def _prepare_history(history_df: pl.DataFrame) -> pl.DataFrame:
    """Extract and clean strictly valid historical runs with normalized early position."""
    cols = set(history_df.columns)
    if history_df.height == 0:
        return pl.DataFrame(
            schema={
                "_date": pl.Utf8,
                "_rid": pl.Utf8,
                "_horse_id": pl.Utf8,
                "_jockey": pl.Utf8,
                "_trainer": pl.Utf8,
                "_g_obs": pl.Float64,
                "_draw_norm": pl.Float64,
                "_sec1_rel": pl.Float64,
            }
        )

    date_col = "Date" if "Date" in cols else "date"
    venue_col = "Venue" if "Venue" in cols else "venue"
    rno_col = "RaceNumber" if "RaceNumber" in cols else ("rno" if "rno" in cols else "race_no")
    hid_col = "HorseID" if "HorseID" in cols else "horse_id"
    dr_col = "Dr" if "Dr" in cols else "draw"
    j_col = "Jockey" if "Jockey" in cols else ("jockey" if "jockey" in cols else None)
    t_col = "Trainer" if "Trainer" in cols else ("trainer" if "trainer" in cols else None)
    rp_col = "RunningPosition" if "RunningPosition" in cols else "running_position"

    sec1_col = None
    for cand in ("sec1_time", "sub1", "first_sec_time"):
        if cand in cols:
            sec1_col = cand
            break

    rid_expr = (
        pl.col("rid").cast(pl.Utf8)
        if "rid" in cols
        else (
            pl.col(date_col).cast(pl.Utf8).str.replace_all("-", "")
            + "_"
            + pl.col(venue_col).cast(pl.Utf8)
            + "_"
            + pl.col(rno_col).cast(pl.Utf8)
        )
    )

    exprs = [
        pl.col(date_col).cast(pl.Utf8).str.replace_all("-", "").str.replace_all("/", "").alias("_date"),
        rid_expr.alias("_rid"),
        pl.col(hid_col).cast(pl.Utf8).alias("_horse_id"),
        (pl.col(j_col).cast(pl.Utf8).fill_null("") if j_col else pl.lit("")).alias("_jockey"),
        (pl.col(t_col).cast(pl.Utf8).fill_null("") if t_col else pl.lit("")).alias("_trainer"),
        pl.col(dr_col).cast(pl.Int64, strict=False).alias("_dr"),
        pl.col(rp_col)
        .cast(pl.Utf8)
        .str.strip_chars()
        .str.split(" ")
        .list.first()
        .cast(pl.Int64, strict=False)
        .alias("_pos1"),
        (pl.col(sec1_col).cast(pl.Float64, strict=False) if sec1_col else pl.lit(None, dtype=pl.Float64)).alias(
            "_sec1"
        ),
    ]

    h = history_df.select(exprs).filter(
        pl.col("_dr").is_not_null()
        & (pl.col("_dr") >= 1)
        & pl.col("_pos1").is_not_null()
        & (pl.col("_pos1") >= 1)
        & pl.col("_horse_id").is_not_null()
        & (pl.col("_horse_id") != "")
    )
    if h.height == 0:
        return _prepare_history(pl.DataFrame())

    h = h.with_columns(pl.len().over("_rid").alias("_n_run")).filter(pl.col("_n_run") >= 2)
    h = h.with_columns(
        [
            ((pl.col("_pos1") - 1.0) / (pl.col("_n_run") - 1.0)).clip(0.0, 1.0).alias("_g_obs"),
            ((pl.col("_dr") - 1.0) / (pl.col("_n_run") - 1.0)).clip(0.0, 1.0).alias("_draw_norm"),
            pl.col("_sec1").median().over("_rid").alias("_sec1_med"),
        ]
    )
    h = h.with_columns(
        pl.when(pl.col("_sec1").is_finite() & pl.col("_sec1_med").is_finite() & (pl.col("_sec1_med") > 0))
        .then((pl.col("_sec1") - pl.col("_sec1_med")) / pl.col("_sec1_med") * 100.0)
        .otherwise(np.nan)
        .alias("_sec1_rel")
    )
    return h.select(["_date", "_rid", "_horse_id", "_jockey", "_trainer", "_g_obs", "_draw_norm", "_sec1_rel"]).sort(
        ["_date", "_rid"]
    )


def _ingest_history_date(
    state: _HistoryState,
    rows: list[tuple[str, str, str, float, float, float]],
    *,
    lam: float,
    horse_prior: float,
    horse_draw_adj: float,
    front_cutoff: float,
) -> None:
    """Update causal state with all official runs from a single completed historical date.

    All horse priors used to compute jockey/trainer residuals are read *before* updating any horse
    on that date so runs on the same calendar date cannot leak into one another.
    """
    # Snapshot pre-date horse running style for residualizing jockey/trainer tendencies
    priors = [
        (state.horse_g_sum.get(hid, 0.0) + horse_prior * 0.5) / (state.horse_w.get(hid, 0.0) + horse_prior)
        for hid, _, _, _, _, _ in rows
    ]
    for (hid, jid, tid, g_obs, dr_norm, sec1_rel), g_prior in zip(rows, priors):
        g_adj = float(np.clip(g_obs - horse_draw_adj * (dr_norm - 0.5), 0.0, 1.0))
        state.horse_w[hid] = state.horse_w.get(hid, 0.0) * lam + 1.0
        state.horse_g_sum[hid] = state.horse_g_sum.get(hid, 0.0) * lam + g_adj
        state.horse_raw_cnt[hid] = state.horse_raw_cnt.get(hid, 0) + 1
        state.horse_raw_sum[hid] = state.horse_raw_sum.get(hid, 0.0) + g_obs
        state.horse_front_sum[hid] = state.horse_front_sum.get(hid, 0.0) + (1.0 if g_obs <= front_cutoff else 0.0)

        if np.isfinite(sec1_rel):
            state.horse_sec1_w[hid] = state.horse_sec1_w.get(hid, 0.0) * lam + 1.0
            state.horse_sec1_sum[hid] = state.horse_sec1_sum.get(hid, 0.0) * lam + float(sec1_rel)

        resid = g_adj - g_prior
        if jid:
            state.jockey_cnt[jid] = state.jockey_cnt.get(jid, 0.0) + 1.0
            state.jockey_resid_sum[jid] = state.jockey_resid_sum.get(jid, 0.0) + resid
            state.jockey_raw_sum[jid] = state.jockey_raw_sum.get(jid, 0.0) + g_obs
        if tid:
            state.trainer_cnt[tid] = state.trainer_cnt.get(tid, 0.0) + 1.0
            state.trainer_resid_sum[tid] = state.trainer_resid_sum.get(tid, 0.0) + resid


# -------------------------------------------------------------------------------------- pre-race L2 builder
def build_prerace_trip_features(
    races_df: pl.DataFrame,
    history_df: pl.DataFrame | None = None,
    *,
    horse_half_life: float = DEFAULT_HORSE_HALF_LIFE,
    horse_prior: float = DEFAULT_HORSE_PRIOR,
    horse_draw_adj: float = DEFAULT_HORSE_DRAW_ADJ,
    sec1_prior: float = DEFAULT_SEC1_PRIOR,
    jockey_prior: float = DEFAULT_JOCKEY_PRIOR,
    trainer_prior: float = DEFAULT_TRAINER_PRIOR,
    front_cutoff: float = DEFAULT_FRONT_CUTOFF,
) -> pl.DataFrame:
    """Build strictly causal, market-independent pre-race L2 trip features.

    Parameters
    ----------
    races_df:
        One row per runner in target races. Uses ONLY pre-race columns (``Date``, ``Venue``,
        ``RaceNumber``/``rid``, ``HorseID``, optional ``HorseNo``, ``Dr``, ``RaceDistance``/``dist``,
        ``Course``, optional ``surface`` / ``course_width``, ``Going``, ``Jockey``, ``Trainer``).
        Any odds or outcome columns present in ``races_df`` are strictly ignored.
    history_df:
        Historical official runs (e.g. ``official_runs.parquet``, optionally joined with
        ``sec1_time``). For any target race on date ``d``, ONLY rows with ``Date < d`` contribute.

    Returns
    -------
    pl.DataFrame
        Aligned row-for-row with ``races_df``, containing keys (``rid``, ``Date``, ``Venue``,
        ``HorseID``, ``HorseNo``, ``draw``) and all Tier 0 / Tier 1 / Tier 2 pre-race features.
    """
    if races_df.height == 0:
        return pl.DataFrame()

    cols = set(races_df.columns)
    date_col = "Date" if "Date" in cols else "date"
    venue_col = "Venue" if "Venue" in cols else "venue"
    rno_col = "RaceNumber" if "RaceNumber" in cols else ("rno" if "rno" in cols else ("race_no" if "race_no" in cols else None))
    hid_col = "HorseID" if "HorseID" in cols else "horse_id"
    hno_col = "HorseNo" if "HorseNo" in cols else ("horse_no" if "horse_no" in cols else None)
    dr_col = "Dr" if "Dr" in cols else "draw"
    dist_col = "dist" if "dist" in cols else ("RaceDistance" if "RaceDistance" in cols else "distance")
    course_col = "Course" if "Course" in cols else ("course" if "course" in cols else None)
    surf_col = "surface" if "surface" in cols else ("Surface" if "Surface" in cols else None)
    width_col = "course_width" if "course_width" in cols else None
    going_col = "Going" if "Going" in cols else ("going" if "going" in cols else None)
    j_col = "Jockey" if "Jockey" in cols else ("jockey" if "jockey" in cols else None)
    t_col = "Trainer" if "Trainer" in cols else ("trainer" if "trainer" in cols else None)

    n_rows = races_df.height
    dates = [_norm_date(v) for v in races_df[date_col].to_list()]
    venues = [str(v or "").strip().upper() for v in races_df[venue_col].to_list()]
    if "rid" in cols:
        rids = [str(v) for v in races_df["rid"].to_list()]
    elif rno_col is not None:
        rnos = races_df[rno_col].to_list()
        rids = [f"{d}_{v}_{rn}" for d, v, rn in zip(dates, venues, rnos)]
    else:
        raise ValueError("races_df must contain 'rid' or ('Date', 'Venue', 'RaceNumber')")

    hids = [str(v or "") for v in races_df[hid_col].to_list()]
    hnos = (
        [int(v) if v is not None and str(v).strip() != "" else None for v in races_df[hno_col].to_list()]
        if hno_col
        else [None] * n_rows
    )
    raw_dr = races_df[dr_col].to_list()
    draws = []
    for v in raw_dr:
        try:
            draws.append(int(v) if v is not None and str(v).strip() != "" else -1)
        except (TypeError, ValueError):
            draws.append(-1)

    dists = [float(v) for v in races_df[dist_col].to_list()]
    courses = [str(v or "") for v in races_df[course_col].to_list()] if course_col else ["A"] * n_rows
    surfs = [str(v or "") if v is not None else None for v in races_df[surf_col].to_list()] if surf_col else [None] * n_rows
    widths_in = [float(v) if v is not None else np.nan for v in races_df[width_col].to_list()] if width_col else [np.nan] * n_rows
    goings = [str(v or "") for v in races_df[going_col].to_list()] if going_col else [""] * n_rows
    jockeys = [str(v or "") for v in races_df[j_col].to_list()] if j_col else [""] * n_rows
    trainers = [str(v or "") for v in races_df[t_col].to_list()] if t_col else [""] * n_rows

    # Group history strictly by calendar date ascending
    hist_by_date: list[tuple[str, list[tuple[str, str, str, float, float, float]]]] = []
    if history_df is not None and history_df.height > 0:
        h_clean = _prepare_history(history_df)
        if h_clean.height > 0:
            cur_d = None
            cur_rows: list[tuple[str, str, str, float, float, float]] = []
            for row in h_clean.iter_rows():
                d_h, _rid_h, hid_h, j_h, t_h, g_h, dr_h, s1_h = row
                if d_h != cur_d:
                    if cur_d is not None:
                        hist_by_date.append((cur_d, cur_rows))
                    cur_d = d_h
                    cur_rows = []
                cur_rows.append((hid_h, j_h, t_h, float(g_h), float(dr_h), float(s1_h)))
            if cur_d is not None:
                hist_by_date.append((cur_d, cur_rows))

    # Group target row indices by target date ascending (two-pointer causal sweep)
    target_by_date: dict[str, list[int]] = {}
    for idx, d in enumerate(dates):
        target_by_date.setdefault(d, []).append(idx)

    lam = 0.5 ** (1.0 / float(horse_half_life)) if horse_half_life > 0 else 1.0
    state = _HistoryState.empty()

    horse_g_ewma = np.full(n_rows, 0.5, dtype=float)
    horse_g_mean = np.full(n_rows, 0.5, dtype=float)
    horse_g_front_rate = np.full(n_rows, front_cutoff, dtype=float)
    horse_sec1_ewma = np.zeros(n_rows, dtype=float)
    horse_n_prior = np.zeros(n_rows, dtype=np.int64)
    horse_log_n_prior = np.zeros(n_rows, dtype=float)
    horse_is_debut = np.ones(n_rows, dtype=float)
    jockey_g_resid = np.zeros(n_rows, dtype=float)
    jockey_g_mean = np.full(n_rows, 0.5, dtype=float)
    trainer_g_resid = np.zeros(n_rows, dtype=float)

    h_ptr = 0
    n_hdates = len(hist_by_date)
    for tgt_date in sorted(target_by_date):
        # Strictly advance history for all dates < tgt_date
        while h_ptr < n_hdates and hist_by_date[h_ptr][0] < tgt_date:
            _ingest_history_date(
                state,
                hist_by_date[h_ptr][1],
                lam=lam,
                horse_prior=horse_prior,
                horse_draw_adj=horse_draw_adj,
                front_cutoff=front_cutoff,
            )
            h_ptr += 1

        # Snapshot strictly causal pre-race priors for all runners on tgt_date
        for idx in target_by_date[tgt_date]:
            hid = hids[idx]
            jid = jockeys[idx]
            tid = trainers[idx]

            hw = state.horse_w.get(hid, 0.0)
            hs = state.horse_g_sum.get(hid, 0.0)
            hcnt = state.horse_raw_cnt.get(hid, 0)
            hrsum = state.horse_raw_sum.get(hid, 0.0)
            hfsum = state.horse_front_sum.get(hid, 0.0)
            s1w = state.horse_sec1_w.get(hid, 0.0)
            s1s = state.horse_sec1_sum.get(hid, 0.0)

            horse_g_ewma[idx] = (hs + horse_prior * 0.5) / (hw + horse_prior)
            horse_g_mean[idx] = (hrsum + horse_prior * 0.5) / (hcnt + horse_prior)
            horse_g_front_rate[idx] = (hfsum + horse_prior * front_cutoff) / (hcnt + horse_prior)
            horse_sec1_ewma[idx] = s1s / (s1w + sec1_prior) if s1w > 0 else 0.0
            horse_n_prior[idx] = hcnt
            horse_log_n_prior[idx] = float(np.log1p(hcnt))
            horse_is_debut[idx] = 1.0 if hcnt == 0 else 0.0

            jcnt = state.jockey_cnt.get(jid, 0.0)
            jockey_g_resid[idx] = state.jockey_resid_sum.get(jid, 0.0) / (jcnt + jockey_prior)
            jockey_g_mean[idx] = (state.jockey_raw_sum.get(jid, 0.0) + jockey_prior * 0.5) / (jcnt + jockey_prior)

            tcnt = state.trainer_cnt.get(tid, 0.0)
            trainer_g_resid[idx] = state.trainer_resid_sum.get(tid, 0.0) / (tcnt + trainer_prior)

    # Geometry & race-level features (cached per venue, dist, surface, course)
    geom_cache: dict[tuple[str, float, str, str], tuple[float, float, float]] = {}
    course_width = np.empty(n_rows, dtype=float)
    dist_turn_km = np.empty(n_rows, dtype=float)
    inv_dist_turn = np.empty(n_rows, dtype=float)
    turns_pi = np.empty(n_rows, dtype=float)
    is_hv = np.empty(n_rows, dtype=float)
    dist_km = np.empty(n_rows, dtype=float)
    going_soft = np.empty(n_rows, dtype=float)
    going_firm = np.empty(n_rows, dtype=float)

    for idx in range(n_rows):
        v = venues[idx]
        d_m = dists[idx]
        s_str = parse_surface(courses[idx], surfs[idx])
        c_code = parse_course_code(courses[idx])
        key = (v, d_m, s_str, c_code)
        cached = geom_cache.get(key)
        if cached is None:
            geom = track_for(v, d_m, s_str)
            w_m = float(geom.width(c_code))
            dt_m = dist_to_first_turn(v, d_m, s_str)
            tp = course_turns_pi(v, d_m, s_str)
            cached = (w_m, dt_m, tp)
            geom_cache[key] = cached
        w_m, dt_m, tp = cached
        course_width[idx] = widths_in[idx] if np.isfinite(widths_in[idx]) else w_m
        dist_turn_km[idx] = dt_m / 1000.0
        inv_dist_turn[idx] = 100.0 / max(dt_m, 100.0)
        turns_pi[idx] = tp
        is_hv[idx] = 1.0 if v == "HV" else 0.0
        dist_km[idx] = d_m / 1000.0
        gs, gf = _going_flags(goings[idx])
        going_soft[idx] = gs
        going_firm[idx] = gf

    # Within-race multi-agent draw & pace-pressure features
    field_size = np.zeros(n_rows, dtype=float)
    draw_norm = np.full(n_rows, 0.5, dtype=float)
    g_rel_field = np.zeros(n_rows, dtype=float)
    g_rank_field = np.full(n_rows, 0.5, dtype=float)
    inside_faster_count = np.zeros(n_rows, dtype=float)
    inside_faster_frac = np.zeros(n_rows, dtype=float)
    outside_faster_count = np.zeros(n_rows, dtype=float)
    outside_faster_frac = np.zeros(n_rows, dtype=float)
    inside_pace_pressure = np.zeros(n_rows, dtype=float)
    outside_pace_pressure = np.zeros(n_rows, dtype=float)
    inside_nbr_g_diff = np.zeros(n_rows, dtype=float)
    outside_nbr_g_diff = np.zeros(n_rows, dtype=float)
    field_front_count = np.zeros(n_rows, dtype=float)
    field_pace_mean = np.full(n_rows, 0.5, dtype=float)

    race_groups: dict[str, list[int]] = {}
    for idx, rid in enumerate(rids):
        race_groups.setdefault(rid, []).append(idx)

    for idxs in race_groups.values():
        ix = np.asarray(idxs, dtype=np.int64)
        n_f = len(ix)
        denom = float(max(n_f - 1, 1))
        dr = np.asarray([draws[i] for i in idxs], dtype=float)
        g = horse_g_ewma[ix]

        field_size[ix] = float(n_f)
        valid_dr = dr >= 1
        # Normalize draw using field size (capped to [0, 1] when outer stalls exceed field size due to scratches)
        if valid_dr.any():
            max_dr = max(float(n_f), float(dr[valid_dr].max()))
            dn = np.where(valid_dr, (dr - 1.0) / max(max_dr - 1.0, 1.0), 0.5)
        else:
            dn = np.full(n_f, 0.5)
        draw_norm[ix] = np.clip(dn, 0.0, 1.0)

        g_mean_r = float(np.mean(g))
        g_rel_field[ix] = g - g_mean_r
        field_pace_mean[ix] = g_mean_r
        field_front_count[ix] = float(np.sum(g < front_cutoff))

        # Average rank for ties, normalized to [0, 1] (0 = fastest early in race)
        if n_f >= 2:
            order = np.argsort(g, kind="mergesort")
            ranks = np.empty(n_f, dtype=float)
            # Handle ties cleanly via average rank
            i_pos = 0
            while i_pos < n_f:
                j_pos = i_pos + 1
                while j_pos < n_f and g[order[j_pos]] == g[order[i_pos]]:
                    j_pos += 1
                avg_r = 0.5 * (i_pos + j_pos - 1)
                ranks[order[i_pos:j_pos]] = avg_r / denom
                i_pos = j_pos
            g_rank_field[ix] = ranks

        # Pairwise draw & speed comparison matrices (i = focal horse, j = rival)
        valid_pair = valid_dr[:, None] & valid_dr[None, :] & ~np.eye(n_f, dtype=bool)
        inside_mask = valid_pair & (dr[None, :] < dr[:, None])
        outside_mask = valid_pair & (dr[None, :] > dr[:, None])
        faster_mask = g[None, :] < g[:, None]

        in_fast = (inside_mask & faster_mask).sum(axis=1).astype(float)
        out_fast = (outside_mask & faster_mask).sum(axis=1).astype(float)
        inside_faster_count[ix] = in_fast
        inside_faster_frac[ix] = in_fast / denom
        outside_faster_count[ix] = out_fast
        outside_faster_frac[ix] = out_fast / denom

        speed_mag = np.maximum(0.0, 0.5 - g)[None, :]
        inside_pace_pressure[ix] = (inside_mask * speed_mag).sum(axis=1) / denom
        outside_pace_pressure[ix] = (outside_mask * speed_mag).sum(axis=1) / denom

        # Immediate inside/outside gate neighbours (handles scratched gates cleanly)
        if valid_dr.sum() >= 2:
            v_pos = np.flatnonzero(valid_dr)
            ord_dr = v_pos[np.argsort(dr[v_pos], kind="mergesort")]
            for k, cur in enumerate(ord_dr):
                if k > 0:
                    prev_i = ord_dr[k - 1]
                    inside_nbr_g_diff[ix[cur]] = g[cur] - g[prev_i]
                if k + 1 < len(ord_dr):
                    next_i = ord_dr[k + 1]
                    outside_nbr_g_diff[ix[cur]] = g[cur] - g[next_i]

    draw_norm_sq = (draw_norm - 0.5) ** 2
    horse_g_sq = (horse_g_ewma - 0.5) ** 2
    draw_x_inv_turn = (draw_norm - 0.5) * inv_dist_turn
    draw_x_turns_pi = (draw_norm - 0.5) * turns_pi
    draw_x_speed = (draw_norm - 0.5) * (0.5 - horse_g_ewma)
    draw_x_inside_faster = draw_norm * inside_faster_frac
    rail_x_outside_faster = (1.0 - draw_norm) * outside_faster_frac
    rail_x_slow = (1.0 - draw_norm) * (horse_g_ewma - 0.5)

    return pl.DataFrame(
        {
            "rid": rids,
            "Date": dates,
            "Venue": venues,
            "HorseID": hids,
            "HorseNo": pl.Series("HorseNo", hnos, dtype=pl.Int64),
            "draw": pl.Series("draw", [d if d >= 1 else None for d in draws], dtype=pl.Int64),
            # Tier 0: draw & geometry
            "draw_norm": draw_norm,
            "draw_norm_sq": draw_norm_sq,
            "field_size": field_size,
            "course_width": course_width,
            "dist_to_first_turn_km": dist_turn_km,
            "inv_dist_to_turn": inv_dist_turn,
            "turns_pi": turns_pi,
            "is_hv": is_hv,
            "dist_km": dist_km,
            "going_soft": going_soft,
            "going_firm": going_firm,
            "draw_x_inv_turn": draw_x_inv_turn,
            "draw_x_turns_pi": draw_x_turns_pi,
            # Tier 1: horse style + jockey/trainer tactical tendencies
            "horse_g_ewma": horse_g_ewma,
            "horse_g_sq": horse_g_sq,
            "horse_g_mean": horse_g_mean,
            "horse_g_front_rate": horse_g_front_rate,
            "horse_sec1_ewma": horse_sec1_ewma,
            "horse_n_prior": horse_n_prior,
            "horse_log_n_prior": horse_log_n_prior,
            "horse_is_debut": horse_is_debut,
            "jockey_g_resid": jockey_g_resid,
            "jockey_g_mean": jockey_g_mean,
            "trainer_g_resid": trainer_g_resid,
            # Tier 2: multi-agent field pace & positional pressure
            "g_rel_field": g_rel_field,
            "g_rank_field": g_rank_field,
            "inside_faster_count": inside_faster_count,
            "inside_faster_frac": inside_faster_frac,
            "outside_faster_count": outside_faster_count,
            "outside_faster_frac": outside_faster_frac,
            "inside_pace_pressure": inside_pace_pressure,
            "outside_pace_pressure": outside_pace_pressure,
            "inside_nbr_g_diff": inside_nbr_g_diff,
            "outside_nbr_g_diff": outside_nbr_g_diff,
            "field_front_count": field_front_count,
            "field_pace_mean": field_pace_mean,
            "draw_x_speed": draw_x_speed,
            "draw_x_inside_faster": draw_x_inside_faster,
            "rail_x_outside_faster": rail_x_outside_faster,
            "rail_x_slow": rail_x_slow,
        }
    )


# -------------------------------------------------------------------------------------- ridge predictor
def _demean_by_group(arr: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
    """Subtract group mean along axis 0 for a 1-D or 2-D float array."""
    out = arr.astype(float, copy=True)
    if len(out) == 0:
        return out
    order = np.argsort(group_ids, kind="mergesort")
    sorted_g = group_ids[order]
    cuts = np.flatnonzero(sorted_g[1:] != sorted_g[:-1]) + 1
    for sl in np.split(order, cuts):
        out[sl] -= np.mean(out[sl], axis=0, keepdims=True)
    return out


def _ridge_solve(x_std: np.ndarray, y_centered: np.ndarray, alpha: float) -> np.ndarray:
    """Closed-form L2-regularized least squares ``(X^T X + alpha I) beta = X^T y``."""
    p = x_std.shape[1]
    if p == 0:
        return np.zeros(0, dtype=float)
    xtx = x_std.T @ x_std
    xtx.flat[:: p + 1] += float(alpha)
    xty = x_std.T @ y_centered
    return np.linalg.solve(xtx, xty)


@dataclass
class _TargetFit:
    target: str
    feature_cols: tuple[str, ...]
    within_race: bool
    alpha: float
    medians: np.ndarray
    mean_x: np.ndarray
    sd_x: np.ndarray
    active_mask: np.ndarray
    y_mean: float
    beta: np.ndarray


class TripExpectationModel:
    """Regularized linear (ridge) L2 model predicting per-horse path trip targets.

    Supports within-race centering for purely relative targets (``early_rank``,
    ``bend_early_lane_rel``) and global z-score standardization for level-varying targets
    (``ground_excess_early_m``, ``cover_frac``, ``p_enc_midlate_max``), with race-grouped
    inner cross-validation for selecting the ridge penalty ``alpha`` per target.
    """

    def __init__(
        self,
        feature_cols: Sequence[str] = TIER2_FEATURES,
        targets: Sequence[str] = TRIP_TARGETS,
        *,
        alphas: float | Sequence[float] = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0),
        within_race_targets: Iterable[str] | None = ("early_rank", "bend_early_lane_rel"),
        within_race_center: bool | None = None,
        cv_folds: int = 5,
        clip_bounds: Mapping[str, tuple[float | None, float | None]] | None = None,
    ) -> None:
        self.feature_cols = tuple(feature_cols)
        self.targets = tuple(targets)
        self.alphas = (float(alphas),) if isinstance(alphas, (int, float)) else tuple(float(a) for a in alphas)
        self.within_race_targets = set(within_race_targets or ())
        self.within_race_center = within_race_center
        self.cv_folds = int(cv_folds)
        self.clip_bounds = dict(DEFAULT_CLIP_BOUNDS if clip_bounds is None else clip_bounds)
        self._fits: dict[str, _TargetFit] = {}

    def _use_within_race(self, target: str) -> bool:
        if self.within_race_center is not None:
            return bool(self.within_race_center)
        return target in self.within_race_targets

    def _fit_single_target(
        self,
        x_raw: np.ndarray,
        y_raw: np.ndarray,
        rids: np.ndarray,
        target: str,
        within_race: bool,
    ) -> _TargetFit:
        fin_y = np.isfinite(y_raw)
        x = x_raw[fin_y].astype(float, copy=True)
        y = y_raw[fin_y].astype(float, copy=True)
        r = rids[fin_y]

        if len(y) == 0:
            raise ValueError(f"No finite observations for target {target!r}")

        p = x.shape[1]
        medians = np.zeros(p, dtype=float)
        for j in range(p):
            col = x[:, j]
            fin = np.isfinite(col)
            med = float(np.median(col[fin])) if fin.any() else 0.0
            medians[j] = med
            if not fin.all():
                col[~fin] = med

        y_mean = float(np.mean(y))
        if within_race:
            x_work = _demean_by_group(x, r)
            y_work = _demean_by_group(y, r)
        else:
            x_work = x
            y_work = y - y_mean

        mean_x = np.zeros(p, dtype=float) if within_race else np.mean(x_work, axis=0)
        sd_x = np.std(x_work, axis=0)
        active = sd_x > 1e-10
        sd_safe = np.where(active, sd_x, 1.0)
        x_std = ((x_work - mean_x) / sd_safe)[:, active]

        # Select alpha via deterministic race-grouped inner CV when multiple candidates are given
        unique_rids = np.unique(r)
        if len(self.alphas) == 1 or len(unique_rids) < 2 or not active.any():
            best_alpha = self.alphas[0]
        else:
            k_folds = min(self.cv_folds, len(unique_rids))
            rid_to_fold = {u: i % k_folds for i, u in enumerate(unique_rids)}
            folds = np.array([rid_to_fold[u] for u in r], dtype=np.int64)
            best_alpha = self.alphas[0]
            best_mse = np.inf
            for alpha in self.alphas:
                sq_err = 0.0
                n_val = 0
                for fk in range(k_folds):
                    val_m = folds == fk
                    tr_m = ~val_m
                    if not tr_m.any() or not val_m.any():
                        continue
                    x_tr = x_work[tr_m]
                    y_tr = y_work[tr_m]
                    x_va = x_work[val_m]
                    y_va = y_work[val_m]
                    if within_race:
                        mu_tr = np.zeros(p, dtype=float)
                        ym_tr = 0.0
                    else:
                        mu_tr = np.mean(x_tr, axis=0)
                        ym_tr = float(np.mean(y_tr))
                    sd_tr = np.std(x_tr, axis=0)
                    act_tr = sd_tr > 1e-10
                    if not act_tr.any():
                        pred_va = np.full(len(y_va), ym_tr)
                    else:
                        sd_s = np.where(act_tr, sd_tr, 1.0)
                        b_tr = _ridge_solve(((x_tr - mu_tr) / sd_s)[:, act_tr], y_tr - ym_tr, alpha)
                        pred_va = ym_tr + ((x_va - mu_tr) / sd_s)[:, act_tr] @ b_tr
                    diff = y_va - pred_va
                    sq_err += float(np.dot(diff, diff))
                    n_val += len(y_va)
                mse = sq_err / max(n_val, 1)
                if mse < best_mse:
                    best_mse = mse
                    best_alpha = alpha

        beta_active = _ridge_solve(x_std, y_work, best_alpha) if active.any() else np.zeros(0, dtype=float)
        beta_full = np.zeros(p, dtype=float)
        beta_full[active] = beta_active

        return _TargetFit(
            target=target,
            feature_cols=self.feature_cols,
            within_race=within_race,
            alpha=best_alpha,
            medians=medians,
            mean_x=mean_x,
            sd_x=sd_safe,
            active_mask=active,
            y_mean=y_mean,
            beta=beta_full,
        )

    def fit(self, df: pl.DataFrame, *, race_col: str = "rid") -> TripExpectationModel:
        """Fit ridge predictors for all configured targets present in ``df``."""
        missing_feats = [c for c in self.feature_cols if c not in df.columns]
        if missing_feats:
            raise KeyError(f"Missing feature columns in df: {missing_feats}")
        if race_col not in df.columns:
            raise KeyError(f"Missing race identifier column {race_col!r}")

        x_raw = df.select(list(self.feature_cols)).to_numpy().astype(float)
        rids = df[race_col].cast(pl.Utf8).to_numpy()

        fits: dict[str, _TargetFit] = {}
        for target in self.targets:
            if target not in df.columns:
                continue
            y_raw = df[target].to_numpy().astype(float)
            fits[target] = self._fit_single_target(
                x_raw,
                y_raw,
                rids,
                target,
                within_race=self._use_within_race(target),
            )
        if not fits:
            raise ValueError(f"None of targets {self.targets} found in df columns")
        self._fits = fits
        return self

    def predict(
        self,
        df: pl.DataFrame,
        *,
        race_col: str = "rid",
        clip: bool = True,
        prefix: str = "pred_",
    ) -> pl.DataFrame:
        """Predict expected trip components for every runner row in ``df``."""
        if not self._fits:
            raise RuntimeError("TripExpectationModel must be fitted before calling predict()")
        missing_feats = [c for c in self.feature_cols if c not in df.columns]
        if missing_feats:
            raise KeyError(f"Missing feature columns in df: {missing_feats}")

        x_base = df.select(list(self.feature_cols)).to_numpy().astype(float)
        rids = df[race_col].cast(pl.Utf8).to_numpy() if race_col in df.columns else np.arange(df.height).astype(str)

        out_cols: dict[str, pl.Series] = {}
        for key in (race_col, "Date", "Venue", "HorseID", "HorseNo", "turns_pi"):
            if key in df.columns:
                out_cols[key] = df[key]

        for target, fit in self._fits.items():
            x = x_base.copy()
            for j in range(x.shape[1]):
                bad = ~np.isfinite(x[:, j])
                if bad.any():
                    x[bad, j] = fit.medians[j]
            x_work = _demean_by_group(x, rids) if fit.within_race else x
            x_std = (x_work - fit.mean_x) / fit.sd_x
            pred = fit.y_mean + x_std @ fit.beta
            if clip and target in self.clip_bounds:
                lo, hi = self.clip_bounds[target]
                if lo is not None:
                    pred = np.maximum(pred, lo)
                if hi is not None:
                    pred = np.minimum(pred, hi)
            out_cols[f"{prefix}{target}"] = pl.Series(f"{prefix}{target}", pred, dtype=pl.Float64)

        return pl.DataFrame(out_cols)

    def coefficients(self, target: str) -> dict[str, float]:
        """Return standardized ridge coefficients ``{feature: beta}`` for ``target``."""
        if target not in self._fits:
            raise KeyError(f"Target {target!r} not fitted")
        fit = self._fits[target]
        return {col: float(val) for col, val in zip(fit.feature_cols, fit.beta)}

    def selected_alphas(self) -> dict[str, float]:
        """Return the selected ridge penalty ``alpha`` per fitted target."""
        return {t: fit.alpha for t, fit in self._fits.items()}


# -------------------------------------------------------------------------------------- expected trip cost
def expected_trip_cost(
    pred_df: pl.DataFrame,
    weights: Mapping[str, float] | None = None,
    *,
    prefix: str | None = None,
    scale_bend_by_turns: bool = True,
    turns_col: str = "turns_pi",
    out_col: str = "expected_trip_cost_m",
) -> pl.Series:
    """Map predicted (or realised) trip components to expected trip cost in metres.

    Sign convention: **positive** values denote a harder / more costly trip in metres of expected
    finish-margin drag (wider early bend, less cover, higher mid-late enclosure probability);
    **negative** values denote an easier / beneficial trip.

    Parameters
    ----------
    pred_df:
        DataFrame with either predicted columns (``pred_<component>``) or realised columns
        (``<component>``) for each key in ``weights``.
    weights:
        Mapping of trip component name to cost weight in metres. Defaults to
        :data:`DEFAULT_TRIP_COST_WEIGHTS` (``bend_early_lane_rel``, ``cover_frac``,
        ``p_enc_midlate_max``).
    prefix:
        Column prefix (e.g. ``'pred_'`` or ``''``). When ``None``, automatically uses ``'pred_'``
        for any component where ``f'pred_{k}'`` exists in ``pred_df``, else ``k``.
    scale_bend_by_turns:
        When ``True`` and ``turns_col`` exists in ``pred_df``, multiplies ``bend_early_lane_rel``
        (and ``bend_lane_rel``) by ``turns_pi`` so ground-loss cost scales with turning angle.
    """
    w = DEFAULT_TRIP_COST_WEIGHTS if weights is None else weights
    if pred_df.height == 0:
        return pl.Series(out_col, [], dtype=pl.Float64)

    cols = set(pred_df.columns)
    turns = (
        pred_df[turns_col].to_numpy().astype(float)
        if (scale_bend_by_turns and turns_col in cols)
        else np.ones(pred_df.height, dtype=float)
    )

    cost = np.zeros(pred_df.height, dtype=float)
    for comp, weight in w.items():
        if prefix is not None:
            cname = f"{prefix}{comp}"
        else:
            cname = f"pred_{comp}" if f"pred_{comp}" in cols else comp
        if cname not in cols:
            raise KeyError(f"Expected trip column {cname!r} not found in pred_df")
        vals = pred_df[cname].to_numpy().astype(float)
        if scale_bend_by_turns and comp in ("bend_early_lane_rel", "bend_lane_rel"):
            vals = vals * turns
        cost = cost + float(weight) * vals

    return pl.Series(out_col, cost, dtype=pl.Float64)
