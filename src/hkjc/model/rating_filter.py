"""Consolidated L1+L4 state-space rating filter, quadrature pricing, and L5 Benter evaluation.

Consolidates the official-records latent-ability filter (originally split across
``scripts/model_rnd/{bd2/l1b_filter.py, s1/s1_filter.py, r4/r4_filter.py}``) into a
single, self-contained NumPy + JAX module with:

- Exact backwards compatibility with frozen ``R4c`` (51 parameters) and nested ``R5``
  extensions (DA4 static profile covariates, strictly prior career peak-rating gap,
  and per-horse experience-bucket ``0-2`` dispersion / bad-day calibration).
- Pure-NumPy and JIT-compiled ``jax.lax.scan`` filter implementations verified to
  agree to machine precision, plus central finite-difference gradient checks.
- Exact L4 quadrature win and top-3 pricing with lower integration limit
  ``min(min(-m - 9*s_n), min(delta - m - 9*s_b))`` and analytic-Jacobian Newton
  win-probability inversion (``max |q - p| < 1e-5``).
- L5 Benter conditional logit evaluation, expanding monthly OOS scoring, race-clustered
  bootstrap confidence intervals, market skill share, and experience-bucket PIT checks.

Strict market independence holds throughout L1-L4: betting odds never enter the filter
or pricing layers and are used only in L5 / evaluation metrics. All data loaders enforce
the sealed holdout boundary (``Date <= "20261118"``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr, logsumexp, ndtr

# ------------------------------------------------------------------ constants
MAX_DEV_DATE = "20261118"
S_SCALE = 0.0035
NC = 201
CHALF = 10.0
LOG2PI = float(np.log(2.0 * np.pi))

BASE_PARAM_NAMES: tuple[str, ...] = (
    "logQ",
    "logQnew",
    "d",
    "logP0_deb",
    "logP0_old",
    "logP0_vis",
    "a_Group",
    "a_C1",
    "a_C2",
    "a_C3",
    "a_C5",
    "a_Griffin",
    "a_4YO",
    "b_wt",
    "b_dr0",
    "b_dr1",
    "b_dr2",
    "b_dr3",
    "b_dr4",
    "b_dr5",
    "log_n0",
    "logit_lam",
    "b_tv",
    "b_s",
    "b_miss",
    "lpi0",
    "delta",
    "log_kappa",
    "log_sn",
    "b_new",
    "b_lay",
    "rho",
    "dd2",
    "dd3",
    "logQe_off",
)

S1_PARAM_NAMES: tuple[str, ...] = (
    "logQJ",
    "logP0J",
    "logQT",
    "logP0T",
    "g_gy",
    "g_ys",
    "g_awt",
    "g_f",
    "g_hi",
    "g_lo",
    "b_bw",
    "b_dl",
)

R4_EXTRA_NAMES: tuple[str, ...] = (
    "b_r",
    "b_rm",
    "b_dr",
    "b_r0",
)

R4_PARAM_NAMES: tuple[str, ...] = BASE_PARAM_NAMES + S1_PARAM_NAMES + R4_EXTRA_NAMES

R5_EXTRA_NAMES: tuple[str, ...] = (
    "a_deb",
    "a_pp_deb",
    "log_p0_pp_off",
    "b_r0_deb",
    "b_pp",
    "b_eu",
    "b_nz",
    "b_age",
    "b_pg_neg",
    "b_pg_pos",
    "b_pi_peak",
    "g_exp0",
    "g_exp1",
    "g_exp2",
    "g_pp_deb",
    "b_pi_exp0",
    "b_pi_exp1",
    "b_pi_exp2",
)

R5_PARAM_NAMES: tuple[str, ...] = R4_PARAM_NAMES + R5_EXTRA_NAMES
PARAM_IDX: dict[str, int] = {name: i for i, name in enumerate(R5_PARAM_NAMES)}
N_R4_PARAMS = len(R4_PARAM_NAMES)
N_R5_PARAMS = len(R5_PARAM_NAMES)

DEFAULT_BOUNDS: dict[str, tuple[float, float]] = {
    "logQ": (-12.0, 3.0),
    "logQnew": (-12.0, 3.0),
    "d": (-5.0, 5.0),
    "logP0_deb": (-6.0, 5.0),
    "logP0_old": (-6.0, 5.0),
    "logP0_vis": (-6.0, 5.0),
    "log_n0": (-3.0, 18.5),
    "logit_lam": (-6.0, 8.0),
    "lpi0": (-6.0, 2.0),
    "delta": (0.0, 10.0),
    "log_kappa": (-1.0, 3.0),
    "log_sn": (-1.0, 1.0),
    "b_new": (-5.0, 5.0),
    "b_lay": (-5.0, 5.0),
    "rho": (-0.5, 1.0),
    "dd2": (-5.0, 5.0),
    "dd3": (-5.0, 5.0),
    "logQe_off": (-6.0, 6.0),
    "logQJ": (-30.0, 1.0),
    "logP0J": (-30.0, 2.0),
    "logQT": (-30.0, 1.0),
    "logP0T": (-30.0, 2.0),
    "g_gy": (-2.0, 2.0),
    "g_ys": (-2.0, 2.0),
    "g_awt": (-2.0, 2.0),
    "g_f": (-2.0, 2.0),
    "g_hi": (-2.0, 2.0),
    "g_lo": (-2.0, 2.0),
    "b_bw": (-1.0, 1.0),
    "b_dl": (-20.0, 20.0),
    "b_r": (-10.0, 10.0),
    "b_rm": (-10.0, 10.0),
    "b_dr": (-10.0, 10.0),
    "b_r0": (-10.0, 10.0),
    "a_deb": (-5.0, 5.0),
    "a_pp_deb": (-5.0, 5.0),
    "log_p0_pp_off": (-4.0, 4.0),
    "b_r0_deb": (-5.0, 5.0),
    "b_pp": (-5.0, 5.0),
    "b_eu": (-5.0, 5.0),
    "b_nz": (-5.0, 5.0),
    "b_age": (-5.0, 5.0),
    "b_pg_neg": (-5.0, 5.0),
    "b_pg_pos": (-5.0, 5.0),
    "b_pi_peak": (-5.0, 5.0),
    "g_exp0": (-1.5, 1.5),
    "g_exp1": (-1.5, 1.5),
    "g_exp2": (-1.5, 1.5),
    "g_pp_deb": (-1.5, 1.5),
    "b_pi_exp0": (-4.0, 4.0),
    "b_pi_exp1": (-4.0, 4.0),
    "b_pi_exp2": (-4.0, 4.0),
}

# Brand letter -> HKJC import season start year (I is not issued).
_BRAND_SEASON: dict[str, int] = {
    "V": 2015,
    "A": 2016,
    "B": 2017,
    "C": 2018,
    "D": 2019,
    "E": 2020,
    "G": 2021,
    "H": 2022,
    "J": 2023,
    "K": 2024,
    "L": 2025,
    "M": 2026,
}

SCAN_KEYS: tuple[str, ...] = (
    "hidx",
    "pres",
    "fin",
    "o",
    "cens",
    "wc",
    "dc",
    "new",
    "lay",
    "first",
    "hgrp",
    "k",
    "cohort",
    "tvz",
    "hastv",
    "mates",
    "nmates",
    "cls",
    "dgrp",
    "othr",
    "window",
    "jidx",
    "tidx",
    "bwc",
    "dlog",
    "going",
    "nfield",
    "cls_hi",
    "cls_lo",
    "rtgc",
    "unr",
    "drt",
    "is_pp",
    "is_eu",
    "is_nz",
    "age_c",
    "pg_neg",
    "pg_pos",
    "is_new_peak",
)


@dataclass(frozen=True)
class BucketPitRow:
    """PIT calibration summary for one experience bucket."""

    bucket: str
    n: int
    cov90: float
    mean_pit: float
    chi2: float
    bin_rel: tuple[float, ...]
    passed: bool


@dataclass(frozen=True)
class BenterResult:
    """Summary of L5 Benter conditional logit combination."""

    a: float
    a_ci_lo: float
    a_ci_hi: float
    b: float
    oos_gain: float
    oos_ci_lo: float
    oos_ci_hi: float
    oos_races: int


def pad_theta_to_r5(theta: np.ndarray | list[float]) -> np.ndarray:
    """Pad an R4 (length 51) or R5 (length 69) parameter vector to full R5 length."""
    arr = np.asarray(theta, dtype=np.float64)
    if arr.shape == (N_R5_PARAMS,):
        return arr.copy()
    if arr.shape == (N_R4_PARAMS,):
        out = np.zeros(N_R5_PARAMS, dtype=np.float64)
        out[:N_R4_PARAMS] = arr
        return out
    raise ValueError(f"Expected theta of length {N_R4_PARAMS} or {N_R5_PARAMS}, got {arr.shape}")


def _race_season_year(date_str: str) -> int:
    year = int(date_str[:4])
    month = int(date_str[4:6])
    return year if month >= 9 else year - 1


def build_da4_arrays(
    runs_path: Path,
    horse_form_path: Path,
    horse_profile_path: Path,
    n_races: int,
    n_max: int,
) -> dict[str, np.ndarray]:
    """Assemble strictly non-leaky DA4 profile and prior peak-rating arrays.

    Every rating history quantity uses strictly earlier dates (``Date < race_date``)
    from ``horse_form.parquet`` (asserted ``<= MAX_DEV_DATE``). Profile features
    (import type, country of origin) are static attributes from ``horse_profile.parquet``.
    """
    form = pl.read_parquet(horse_form_path)
    if form["Date"].max() > MAX_DEV_DATE:
        raise ValueError(f"Sealed holdout violation in horse_form: max Date {form['Date'].max()}")
    prof = pl.read_parquet(horse_profile_path)
    runs = pl.read_parquet(runs_path)
    if runs["Date"].max() > MAX_DEV_DATE:
        raise ValueError(f"Sealed holdout violation in l1_runs: max Date {runs['Date'].max()}")

    form_day = (
        form.with_columns(pl.col("Rtg").cast(pl.Float64, strict=False).alias("rtg"))
        .select(pl.col("brand").alias("HorseID"), "Date", "rtg")
        .unique(["HorseID", "Date"], keep="first")
        .sort("HorseID", "Date")
        .with_columns(
            pl.col("rtg").fill_null(-1e9).cum_max().shift(1).over("HorseID").alias("peak_raw"),
            pl.int_range(pl.len()).over("HorseID").alias("k_career_prior"),
        )
        .with_columns(
            pl.when(pl.col("peak_raw") > -1e8)
            .then(pl.col("peak_raw"))
            .otherwise(None)
            .alias("peak_rtg_prior")
        )
        .select("HorseID", "Date", "rtg", "peak_rtg_prior", "k_career_prior")
    )

    joined = runs.join(form_day, on=["HorseID", "Date"], how="left").join(
        prof.select(pl.col("brand").alias("HorseID"), "origin", "import_type"),
        on="HorseID",
        how="left",
    )

    is_pp = np.zeros((n_races, n_max), dtype=np.float64)
    is_eu = np.zeros((n_races, n_max), dtype=np.float64)
    is_nz = np.zeros((n_races, n_max), dtype=np.float64)
    age_c = np.zeros((n_races, n_max), dtype=np.float64)
    pg_neg = np.zeros((n_races, n_max), dtype=np.float64)
    pg_pos = np.zeros((n_races, n_max), dtype=np.float64)
    is_new_peak = np.zeros((n_races, n_max), dtype=np.float64)
    k_career = np.full((n_races, n_max), -1, dtype=np.int32)

    eu_origins = {"IRE", "GB", "FR", "GER"}
    for row in joined.iter_rows(named=True):
        r = int(row["r"])
        j = int(row["j"])
        imp = row["import_type"]
        if imp == "PP":
            is_pp[r, j] = 1.0
        orig = row["origin"]
        if orig in eu_origins:
            is_eu[r, j] = 1.0
        elif orig == "NZ":
            is_nz[r, j] = 1.0

        hid = str(row["HorseID"])
        prefix = "".join(ch for ch in hid if ch.isalpha())
        brand_letter = prefix[-1] if prefix else ""
        if brand_letter in _BRAND_SEASON:
            seasons = _race_season_year(str(row["Date"])) - _BRAND_SEASON[brand_letter]
            age_c[r, j] = float(np.clip(seasons, 0, 10) - 2.0)

        rtg = row["rtg"]
        peak = row["peak_rtg_prior"]
        if rtg is not None and peak is not None and np.isfinite(rtg) and np.isfinite(peak):
            gap = float(rtg - peak)
            pg_neg[r, j] = min(gap, 0.0) / 10.0
            pg_pos[r, j] = max(gap, 0.0) / 10.0
            if gap > 0.0:
                is_new_peak[r, j] = 1.0

        kc = row["k_career_prior"]
        if kc is not None:
            k_career[r, j] = int(kc)

    return {
        "is_pp": is_pp,
        "is_eu": is_eu,
        "is_nz": is_nz,
        "age_c": age_c,
        "pg_neg": pg_neg,
        "pg_pos": pg_pos,
        "is_new_peak": is_new_peak,
        "k_career": k_career,
    }


def load_official_dataset(root: Path | str | None = None) -> dict[str, Any]:
    """Load the official dev corpus (burn-in, fit, selection; all ``<= 2026-11-18``)."""
    repo_root = Path(root) if root is not None else Path(__file__).resolve().parents[3]
    mr = repo_root / "scripts" / "model_rnd"
    data: dict[str, Any] = {}
    with np.load(mr / "l1_data.npz") as z:
        for k in z.files:
            data[k] = z[k]
    max_date = max(str(x) for x in data["date"])
    if max_date > MAX_DEV_DATE:
        raise ValueError(f"Sealed holdout violation: max race date {max_date} > {MAX_DEV_DATE}")

    for extra_path in (mr / "s1" / "s1_extra.npz", mr / "r4" / "r4_extra.npz"):
        with np.load(extra_path) as z:
            for k in z.files:
                data[k] = z[k]

    data["cls_hi"] = np.isin(data["cls"], [0, 1, 2])
    data["cls_lo"] = np.isin(data["cls"], [5, 6])

    n_races, n_max = data["pres"].shape
    da4 = build_da4_arrays(
        runs_path=mr / "l1_runs.parquet",
        horse_form_path=repo_root / "data_cache" / "model_racecard" / "horse_form.parquet",
        horse_profile_path=repo_root / "data_cache" / "model_racecard" / "horse_profile.parquet",
        n_races=n_races,
        n_max=n_max,
    )
    data.update(da4)
    return data


def slice_dataset(data: dict[str, Any], n_races: int) -> dict[str, Any]:
    """Return a view of the first ``n_races`` races of ``data``."""
    total_r = int(data["R"])
    out: dict[str, Any] = {}
    for k, v in data.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == total_r:
            out[k] = v[:n_races]
        else:
            out[k] = v
    out["R"] = int(n_races)
    return out


# ------------------------------------------------------------------ parameter unpacking
def unpack_params_numpy(theta: np.ndarray) -> dict[str, Any]:
    """Unpack an R4 or R5 parameter vector into physical quantities (NumPy)."""
    th = pad_theta_to_r5(theta)
    idx = PARAM_IDX
    alpha = np.concatenate(
        [
            th[idx["a_Group"] : idx["a_C3"] + 1],
            np.zeros(1, dtype=np.float64),
            th[idx["a_C5"] : idx["a_4YO"] + 1],
        ]
    )
    p: dict[str, Any] = {
        "q_var": float(np.exp(th[idx["logQ"]])),
        "q_new": float(np.exp(th[idx["logQnew"]])),
        "d": float(th[idx["d"]]),
        "p0": np.exp(th[idx["logP0_deb"] : idx["logP0_vis"] + 1]),
        "alpha": alpha,
        "bw": float(th[idx["b_wt"]]),
        "bdr": th[idx["b_dr0"] : idx["b_dr5"] + 1],
        "n0": float(np.exp(th[idx["log_n0"]])),
        "lam": float(expit(th[idx["logit_lam"]])),
        "btv": float(th[idx["b_tv"]]),
        "bs": float(th[idx["b_s"]]),
        "bmiss": float(th[idx["b_miss"]]),
        "pi0": float(expit(th[idx["lpi0"]])),
        "delta": float(th[idx["delta"]]),
        "kappa": float(np.exp(th[idx["log_kappa"]])),
        "sn": float(np.exp(th[idx["log_sn"]])),
        "bnew": float(th[idx["b_new"]]),
        "blay": float(th[idx["b_lay"]]),
        "rho": float(th[idx["rho"]]),
        "dd2": float(th[idx["dd2"]]),
        "dd3": float(th[idx["dd3"]]),
        "qe": float(np.exp(th[idx["logQe_off"]])),
        "q_j": float(np.exp(th[idx["logQJ"]])),
        "p0_j": float(np.exp(th[idx["logP0J"]])),
        "q_t": float(np.exp(th[idx["logQT"]])),
        "p0_t": float(np.exp(th[idx["logP0T"]])),
    }
    scalar_names = (
        "g_gy",
        "g_ys",
        "g_awt",
        "g_f",
        "g_hi",
        "g_lo",
        "b_bw",
        "b_dl",
        "b_r",
        "b_rm",
        "b_dr",
        "b_r0",
    ) + R5_EXTRA_NAMES
    for name in scalar_names:
        p[name] = float(th[idx[name]])
    return p


def _norm_logpdf_np(x: np.ndarray, var: np.ndarray) -> np.ndarray:
    return -0.5 * (LOG2PI + np.log(var) + x * x / var)


# ------------------------------------------------------------------ NumPy filter
def run_filter_numpy(
    data: dict[str, Any],
    theta: np.ndarray,
    score_windows: tuple[int, ...] = (1,),
    return_outputs: bool = False,
) -> float | tuple[float, dict[str, np.ndarray]]:
    """Run the sequential L1 state-space filter in pure NumPy."""
    p = unpack_params_numpy(theta)
    n_h = int(data["H"])
    n_j = int(data["J"])
    n_t = int(data["T"])
    n_r = int(data["pres"].shape[0])
    n_max = int(data["pres"].shape[1])

    mu_s = np.zeros(n_h + 1, dtype=np.float64)
    p_s = np.ones(n_h + 1, dtype=np.float64)
    a_p = np.zeros(n_h + 1, dtype=np.float64)
    b_p = np.zeros(n_h + 1, dtype=np.float64)
    mu_j = np.zeros(n_j + 1, dtype=np.float64)
    p_j = np.full(n_j + 1, p["p0_j"], dtype=np.float64)
    mu_t = np.zeros(n_t + 1, dtype=np.float64)
    p_t = np.full(n_t + 1, p["p0_t"], dtype=np.float64)

    score_set = set(score_windows)
    total_score = 0.0
    grid_u = np.linspace(-1.0, 1.0, NC)

    if return_outputs:
        outs = {
            k: np.zeros((n_r, n_max), dtype=np.float64)
            for k in (
                "mu",
                "m",
                "P",
                "Ph",
                "pi",
                "resp",
                "gain",
                "pit",
                "Fthr",
                "mu_post",
                "P_post",
                "fh",
            )
        }
        outs["ll"] = np.zeros(n_r, dtype=np.float64)
        outs["fr"] = np.zeros(n_r, dtype=np.float64)
    else:
        outs = {}

    m_col = np.arange(data["mates"].shape[2])[None, :]

    for r in range(n_r):
        h = data["hidx"][r]
        pres = data["pres"][r]
        fin = data["fin"][r] & pres
        cens = data["cens"][r] & fin
        first = data["first"][r] & pres
        jj = data["jidx"][r]
        tt = data["tidx"][r]

        mu0s = mu_s[h]
        p0s = p_s[h]
        notfirst = pres & ~first
        nf = max(int(notfirst.sum()), 1)
        m_field = float(np.where(notfirst, mu0s, 0.0).sum()) / nf

        mates_mu = mu_s[data["mates"][r]]
        nmates = data["nmates"][r]
        mm = m_col < nmates[:, None]
        has2 = nmates >= 2
        m_mates = np.where(mm, mates_mu, 0.0).sum(1) / np.maximum(nmates, 1)

        hgrp = data["hgrp"][r]
        deb = first & (hgrp == 0)
        is_pp = data["is_pp"][r]
        rtgc = data["rtgc"][r]
        trial = np.where(
            deb,
            p["btv"] * data["tvz"][r] * data["hastv"][r]
            + np.where(has2, p["bs"] * (m_mates - m_field), p["bmiss"]),
            0.0,
        )
        mu_init = (
            p["alpha"][data["cls"][r]]
            + trial
            + np.where(hgrp != 0, p["b_r0"] * rtgc, p["b_r0_deb"] * rtgc)
            + np.where(deb, p["a_deb"] + p["a_pp_deb"] * is_pp, 0.0)
        )
        p_init = p["p0"][hgrp] * np.exp(np.where(deb, p["log_p0_pp_off"] * is_pp, 0.0))

        k = data["k"][r]
        coh = data["cohort"][r]
        qn = np.where(coh & (k <= 5), p["q_new"] * np.where(k <= 2, p["qe"], 1.0), p["q_var"])
        drift = np.where(
            coh & (k >= 1) & (k <= 3),
            p["d"] + p["dd2"] * (k == 2) + p["dd3"] * (k == 3),
            0.0,
        )
        mu = np.where(first, mu_init, mu0s + drift)
        p_h = np.where(first, p_init, p0s + qn)

        m_j = mu_j[jj]
        v_j = p_j[jj] + p["q_j"]
        m_t = mu_t[tt]
        v_t = p_t[tt] + p["q_t"]
        p_sum = p_h + v_j + v_t

        pi0 = p["pi0"]
        hprop = (p["n0"] * pi0 + a_p[h]) / (p["n0"] + b_p[h])
        exp0 = coh & (k == 0)
        exp1 = coh & (k == 1)
        exp2 = coh & (k == 2)
        lpi = (
            p["bnew"] * data["new"][r]
            + p["blay"] * data["lay"][r]
            + p["b_pi_exp0"] * exp0
            + p["b_pi_exp1"] * exp1
            + p["b_pi_exp2"] * exp2
            + p["b_pi_peak"] * data["is_new_peak"][r]
            + np.log(hprop)
            - np.log1p(-hprop)
        )
        pi = expit(lpi)

        m = (
            mu
            + m_j
            + m_t
            + p["bw"] * data["wc"][r]
            + p["bdr"][data["dgrp"][r]] * data["dc"][r]
            + p["b_bw"] * data["bwc"][r]
            + p["b_dl"] * np.abs(data["dlog"][r])
            + p["b_r"] * rtgc
            + p["b_rm"] * data["unr"][r]
            + p["b_dr"] * data["drt"][r]
            + p["b_pp"] * is_pp
            + p["b_eu"] * data["is_eu"][r]
            + p["b_nz"] * data["is_nz"][r]
            + p["b_age"] * data["age_c"][r]
            + p["b_pg_neg"] * data["pg_neg"][r]
            + p["b_pg_pos"] * data["pg_pos"][r]
        )
        o_obs = np.where(fin, data["o"][r], 0.0)
        if np.any(fin):
            c0 = float(np.median((m - o_obs)[fin]))
            if not np.isfinite(c0):
                c0 = 0.0
        else:
            c0 = 0.0

        going = int(data["going"][r])
        fr = float(
            np.exp(
                p["g_gy"] * (going == 1)
                + p["g_ys"] * (going == 2)
                + p["g_awt"] * (going == 3)
                + p["g_f"] * (data["nfield"][r] - 12.0) / 4.0
                + p["g_hi"] * bool(data["cls_hi"][r])
                + p["g_lo"] * bool(data["cls_lo"][r])
            )
        )
        fh = np.exp(
            p["g_exp0"] * exp0
            + p["g_exp1"] * exp1
            + p["g_exp2"] * exp2
            + p["g_pp_deb"] * (coh & (k <= 1) & (is_pp > 0.5))
        )
        scale_i = fr * fh
        max_scale = max(fr, float(np.max(np.where(fin, scale_i, 1.0))))
        half = CHALF * max(max_scale, 1.0)
        cg = c0 + grid_u * half
        dc_step = 2.0 * half / (NC - 1)

        dl = p["delta"] * scale_i
        ka = p["kappa"] * scale_i
        sn = p["sn"] * scale_i
        rho = p["rho"]

        v_n = sn**2 + p_sum
        v_b = ka**2 + p_sum
        m_n = m[:, None] - cg[None, :]
        m_b = m_n - dl[:, None]
        l1p = np.log1p(-pi)[:, None]
        lp = np.log(pi)[:, None]
        e_n = o_obs[:, None] - m_n
        e_b = o_obs[:, None] - m_b

        ln_d = l1p + _norm_logpdf_np(e_n, v_n[:, None])
        lb_d = lp + _norm_logpdf_np(e_b, v_b[:, None])
        thr = float(data["othr"][r])
        sqrt_vn = np.sqrt(v_n)[:, None]
        sqrt_vb = np.sqrt(v_b)[:, None]
        a_n = (thr - m_n) / sqrt_vn
        a_b = (thr - m_b) / sqrt_vb
        lnd_an = log_ndtr(a_n)
        lnd_ab = log_ndtr(a_b)
        ln_c = l1p + lnd_an
        lb_c = lp + lnd_ab

        ln = np.where(cens[:, None], ln_c, ln_d)
        lb = np.where(cens[:, None], lb_c, lb_d)
        lpi_c = np.logaddexp(ln, lb)
        lpi_c = np.where(fin[:, None], lpi_c, 0.0)
        log_l = lpi_c.sum(0)
        lse = float(logsumexp(log_l))
        ll_race = (lse + np.log(dc_step)) if int(fin.sum()) >= 2 else 0.0
        wc = np.exp(log_l - lse)
        rb = np.exp(lb - lpi_c)
        wn = wc[None, :] * (1.0 - rb)
        wb = wc[None, :] * rb
        lam_n = np.exp(-0.5 * a_n**2 - 0.5 * LOG2PI - lnd_an)
        lam_b = np.exp(-0.5 * a_b**2 - 0.5 * LOG2PI - lnd_ab)

        def _post(
            mu_x: np.ndarray,
            var_x: np.ndarray,
            cn: np.ndarray,
            cb: np.ndarray,
            mshift_b: np.ndarray,
            var_b: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            mn_d = mu_x[:, None] + (cn / v_n)[:, None] * e_n
            vn_d = (var_x - cn**2 / v_n)[:, None] * np.ones_like(e_n)
            mb0 = mu_x + mshift_b
            mb_d = mb0[:, None] + (cb / v_b)[:, None] * e_b
            vb_d = (var_b - cb**2 / v_b)[:, None] * np.ones_like(e_b)
            mn_c = mu_x[:, None] - (cn / np.sqrt(v_n))[:, None] * lam_n
            vn_c = var_x[:, None] - (cn**2 / v_n)[:, None] * (a_n * lam_n + lam_n**2)
            mb_c = mb0[:, None] - (cb / np.sqrt(v_b))[:, None] * lam_b
            vb_c = var_b[:, None] - (cb**2 / v_b)[:, None] * (a_b * lam_b + lam_b**2)
            mn_ = np.where(cens[:, None], mn_c, mn_d)
            vn_ = np.where(cens[:, None], vn_c, vn_d)
            mb_ = np.where(cens[:, None], mb_c, mb_d)
            vb_ = np.where(cens[:, None], vb_c, vb_d)
            mp = (wn * mn_ + wb * mb_).sum(1)
            vp = (wn * (vn_ + mn_**2) + wb * (vb_ + mb_**2)).sum(1) - mp**2
            return mp, vp

        mpost, vpost = _post(mu, p_h, p_h, p_h + rho * ka**2, -rho * dl, p_h + rho**2 * ka**2)
        m_jp, v_jp = _post(m_j, v_j, v_j, v_j, np.zeros_like(v_j), v_j)
        m_tp, v_tp = _post(m_t, v_t, v_t, v_t, np.zeros_like(v_t), v_t)

        resp = (wc[None, :] * rb).sum(1)
        gain = (wn * (p_h / v_n)[:, None] + wb * ((p_h + rho * ka**2) / v_b)[:, None]).sum(1)
        mu_new = np.where(fin, mpost, mu)
        p_new = np.where(fin, np.maximum(vpost, 1e-9), p_h)
        a_new = np.where(fin, p["lam"] * a_p[h] + resp, a_p[h])
        b_new = np.where(fin, p["lam"] * b_p[h] + 1.0, b_p[h])

        hw = np.where(pres, h, n_h)
        mu_s[hw] = np.where(pres, mu_new, mu_s[hw])
        p_s[hw] = np.where(pres, p_new, p_s[hw])
        a_p[hw] = np.where(pres, a_new, a_p[hw])
        b_p[hw] = np.where(pres, b_new, b_p[hw])

        jw = np.where(pres, jj, n_j)
        mu_j[jw] = np.where(fin, m_jp, m_j)
        p_j[jw] = np.where(fin, np.maximum(v_jp, 1e-12), v_j)

        tw = np.where(pres, tt, n_t)
        dm_t = np.where(fin, m_tp - m_t, 0.0)
        dv_t = np.where(fin, v_tp - v_t, 0.0)
        n_tr = np.zeros_like(p_t)
        np.add.at(n_tr, tw, pres.astype(np.float64))
        np.add.at(mu_t, tw, dm_t)
        p_t_prev = p_t.copy()
        p_t_next = p_t_prev + np.where(n_tr > 0, p["q_t"], 0.0)
        np.add.at(p_t_next, tw, dv_t)
        p_t = np.maximum(p_t_next, 1e-12 + 0.05 * p_t_prev)

        if int(data["window"][r]) in score_set:
            total_score += ll_race

        if return_outputs:
            l_loo = log_l[None, :] - lpi_c
            w_loo = np.exp(l_loo - logsumexp(l_loo, axis=1, keepdims=True))
            f_n = ndtr(e_n / sqrt_vn)
            f_b = ndtr(e_b / sqrt_vb)
            pit = (w_loo * ((1.0 - pi)[:, None] * f_n + pi[:, None] * f_b)).sum(1)
            f_thr = (w_loo * ((1.0 - pi)[:, None] * ndtr(a_n) + pi[:, None] * ndtr(a_b))).sum(1)
            outs["mu"][r] = mu
            outs["m"][r] = m
            outs["P"][r] = p_sum
            outs["Ph"][r] = p_h
            outs["pi"][r] = pi
            outs["resp"][r] = resp
            outs["gain"][r] = gain
            outs["pit"][r] = pit
            outs["Fthr"][r] = f_thr
            outs["mu_post"][r] = mu_new
            outs["P_post"][r] = p_new
            outs["fh"][r] = fh
            outs["ll"][r] = ll_race
            outs["fr"][r] = fr

    if return_outputs:
        return float(total_score), outs
    return float(total_score)


# ------------------------------------------------------------------ JAX filter
def _import_jax():
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    return jax, jnp


def unpack_params_jax(theta: Any) -> dict[str, Any]:
    """Unpack an R5 parameter vector into physical quantities (JAX)."""
    jax, jnp = _import_jax()
    idx = PARAM_IDX
    alpha = jnp.concatenate(
        [
            theta[idx["a_Group"] : idx["a_C3"] + 1],
            jnp.zeros(1),
            theta[idx["a_C5"] : idx["a_4YO"] + 1],
        ]
    )
    p: dict[str, Any] = {
        "q_var": jnp.exp(theta[idx["logQ"]]),
        "q_new": jnp.exp(theta[idx["logQnew"]]),
        "d": theta[idx["d"]],
        "p0": jnp.exp(theta[idx["logP0_deb"] : idx["logP0_vis"] + 1]),
        "alpha": alpha,
        "bw": theta[idx["b_wt"]],
        "bdr": theta[idx["b_dr0"] : idx["b_dr5"] + 1],
        "n0": jnp.exp(theta[idx["log_n0"]]),
        "lam": jax.nn.sigmoid(theta[idx["logit_lam"]]),
        "btv": theta[idx["b_tv"]],
        "bs": theta[idx["b_s"]],
        "bmiss": theta[idx["b_miss"]],
        "pi0": jax.nn.sigmoid(theta[idx["lpi0"]]),
        "delta": theta[idx["delta"]],
        "kappa": jnp.exp(theta[idx["log_kappa"]]),
        "sn": jnp.exp(theta[idx["log_sn"]]),
        "bnew": theta[idx["b_new"]],
        "blay": theta[idx["b_lay"]],
        "rho": theta[idx["rho"]],
        "dd2": theta[idx["dd2"]],
        "dd3": theta[idx["dd3"]],
        "qe": jnp.exp(theta[idx["logQe_off"]]),
        "q_j": jnp.exp(theta[idx["logQJ"]]),
        "p0_j": jnp.exp(theta[idx["logP0J"]]),
        "q_t": jnp.exp(theta[idx["logQT"]]),
        "p0_t": jnp.exp(theta[idx["logP0T"]]),
    }
    scalar_names = (
        "g_gy",
        "g_ys",
        "g_awt",
        "g_f",
        "g_hi",
        "g_lo",
        "b_bw",
        "b_dl",
        "b_r",
        "b_rm",
        "b_dr",
        "b_r0",
    ) + R5_EXTRA_NAMES
    for name in scalar_names:
        p[name] = theta[idx[name]]
    return p


def _device_data_jax(data: dict[str, Any]) -> dict[str, Any]:
    _, jnp = _import_jax()
    return {k: jnp.asarray(data[k]) for k in SCAN_KEYS}


def make_filter_jax(
    data: dict[str, Any],
    score_windows: tuple[int, ...] = (1,),
    return_outputs: bool = False,
):
    """Build a differentiable JAX callable ``run(theta)`` for the L1 state-space filter."""
    jax, jnp = _import_jax()
    from jax.scipy.special import log_ndtr as jlog_ndtr
    from jax.scipy.special import logsumexp as jlogsumexp

    dd = _device_data_jax(data)
    n_h = int(data["H"])
    n_j = int(data["J"])
    n_t = int(data["T"])
    sw = tuple(int(s) for s in score_windows)
    grid_u = jnp.linspace(-1.0, 1.0, NC)

    def _score_window(w):
        return jnp.any(jnp.stack([w == s for s in sw]))

    def _norm_logpdf_j(x, var):
        return -0.5 * (LOG2PI + jnp.log(var) + x * x / var)

    def _race_step(p, carry, x):
        mu_s, p_s, a_p, b_p, mu_j, p_j, mu_t, p_t = carry
        h = x["hidx"]
        pres = x["pres"]
        fin = x["fin"] & pres
        cens = x["cens"] & fin
        first = x["first"] & pres
        jj = x["jidx"]
        tt = x["tidx"]

        mu0s = mu_s[h]
        p0s = p_s[h]
        notfirst = pres & ~first
        nf = jnp.maximum(notfirst.sum(), 1)
        m_field = jnp.where(notfirst, mu0s, 0.0).sum() / nf

        mates_mu = mu_s[x["mates"]]
        mm = jnp.arange(x["mates"].shape[1])[None, :] < x["nmates"][:, None]
        has2 = x["nmates"] >= 2
        m_mates = jnp.where(mm, mates_mu, 0.0).sum(1) / jnp.maximum(x["nmates"], 1)

        hgrp = x["hgrp"]
        deb = first & (hgrp == 0)
        is_pp = x["is_pp"]
        rtgc = x["rtgc"]
        trial = jnp.where(
            deb,
            p["btv"] * x["tvz"] * x["hastv"]
            + jnp.where(has2, p["bs"] * (m_mates - m_field), p["bmiss"]),
            0.0,
        )
        mu_init = (
            p["alpha"][x["cls"]]
            + trial
            + jnp.where(hgrp != 0, p["b_r0"] * rtgc, p["b_r0_deb"] * rtgc)
            + jnp.where(deb, p["a_deb"] + p["a_pp_deb"] * is_pp, 0.0)
        )
        p_init = p["p0"][hgrp] * jnp.exp(jnp.where(deb, p["log_p0_pp_off"] * is_pp, 0.0))

        k = x["k"]
        coh = x["cohort"]
        qn = jnp.where(coh & (k <= 5), p["q_new"] * jnp.where(k <= 2, p["qe"], 1.0), p["q_var"])
        drift = jnp.where(
            coh & (k >= 1) & (k <= 3),
            p["d"] + p["dd2"] * (k == 2) + p["dd3"] * (k == 3),
            0.0,
        )
        mu = jnp.where(first, mu_init, mu0s + drift)
        p_h = jnp.where(first, p_init, p0s + qn)

        m_j = mu_j[jj]
        v_j = p_j[jj] + p["q_j"]
        m_t = mu_t[tt]
        v_t = p_t[tt] + p["q_t"]
        p_sum = p_h + v_j + v_t

        pi0 = p["pi0"]
        hprop = (p["n0"] * pi0 + a_p[h]) / (p["n0"] + b_p[h])
        exp0 = coh & (k == 0)
        exp1 = coh & (k == 1)
        exp2 = coh & (k == 2)
        lpi = (
            p["bnew"] * x["new"]
            + p["blay"] * x["lay"]
            + p["b_pi_exp0"] * exp0
            + p["b_pi_exp1"] * exp1
            + p["b_pi_exp2"] * exp2
            + p["b_pi_peak"] * x["is_new_peak"]
            + jnp.log(hprop)
            - jnp.log1p(-hprop)
        )
        pi = jax.nn.sigmoid(lpi)

        m = (
            mu
            + m_j
            + m_t
            + p["bw"] * x["wc"]
            + p["bdr"][x["dgrp"]] * x["dc"]
            + p["b_bw"] * x["bwc"]
            + p["b_dl"] * jnp.abs(x["dlog"])
            + p["b_r"] * rtgc
            + p["b_rm"] * x["unr"]
            + p["b_dr"] * x["drt"]
            + p["b_pp"] * is_pp
            + p["b_eu"] * x["is_eu"]
            + p["b_nz"] * x["is_nz"]
            + p["b_age"] * x["age_c"]
            + p["b_pg_neg"] * x["pg_neg"]
            + p["b_pg_pos"] * x["pg_pos"]
        )
        o_obs = jnp.where(fin, x["o"], 0.0)
        c0 = jax.lax.stop_gradient(jnp.nanmedian(jnp.where(fin, m - o_obs, jnp.nan)))
        c0 = jnp.where(jnp.isfinite(c0), c0, 0.0)

        fr = jnp.exp(
            p["g_gy"] * (x["going"] == 1)
            + p["g_ys"] * (x["going"] == 2)
            + p["g_awt"] * (x["going"] == 3)
            + p["g_f"] * (x["nfield"] - 12.0) / 4.0
            + p["g_hi"] * x["cls_hi"]
            + p["g_lo"] * x["cls_lo"]
        )
        fh = jnp.exp(
            p["g_exp0"] * exp0
            + p["g_exp1"] * exp1
            + p["g_exp2"] * exp2
            + p["g_pp_deb"] * (coh & (k <= 1) & (is_pp > 0.5))
        )
        scale_i = fr * fh
        max_scale = jnp.maximum(fr, jnp.max(jnp.where(fin, scale_i, 1.0)))
        half = CHALF * jnp.maximum(jax.lax.stop_gradient(max_scale), 1.0)
        cg = c0 + grid_u * half
        dc_step = 2.0 * half / (NC - 1)

        dl = p["delta"] * scale_i
        ka = p["kappa"] * scale_i
        sn = p["sn"] * scale_i
        rho = p["rho"]

        v_n = sn**2 + p_sum
        v_b = ka**2 + p_sum
        m_n = m[:, None] - cg[None, :]
        m_b = m_n - dl[:, None]
        l1p = jnp.log1p(-pi)[:, None]
        lp = jnp.log(pi)[:, None]
        e_n = o_obs[:, None] - m_n
        e_b = o_obs[:, None] - m_b

        ln_d = l1p + _norm_logpdf_j(e_n, v_n[:, None])
        lb_d = lp + _norm_logpdf_j(e_b, v_b[:, None])
        thr = x["othr"]
        sqrt_vn = jnp.sqrt(v_n)[:, None]
        sqrt_vb = jnp.sqrt(v_b)[:, None]
        a_n = (thr - m_n) / sqrt_vn
        a_b = (thr - m_b) / sqrt_vb
        lnd_an = jlog_ndtr(a_n)
        lnd_ab = jlog_ndtr(a_b)
        ln_c = l1p + lnd_an
        lb_c = lp + lnd_ab

        ln = jnp.where(cens[:, None], ln_c, ln_d)
        lb = jnp.where(cens[:, None], lb_c, lb_d)
        lpi_c = jnp.logaddexp(ln, lb)
        lpi_c = jnp.where(fin[:, None], lpi_c, 0.0)
        log_l = lpi_c.sum(0)
        lse = jlogsumexp(log_l)
        ll_race = jnp.where(fin.sum() >= 2, lse + jnp.log(dc_step), 0.0)
        wc = jnp.exp(log_l - lse)
        rb = jnp.exp(lb - lpi_c)
        wn = wc[None, :] * (1.0 - rb)
        wb = wc[None, :] * rb
        lam_n = jnp.exp(-0.5 * a_n**2 - 0.5 * LOG2PI - lnd_an)
        lam_b = jnp.exp(-0.5 * a_b**2 - 0.5 * LOG2PI - lnd_ab)

        def _post(mu_x, var_x, cn, cb, mshift_b, var_b):
            mn_d = mu_x[:, None] + (cn / v_n)[:, None] * e_n
            vn_d = (var_x - cn**2 / v_n)[:, None] * jnp.ones_like(e_n)
            mb0 = mu_x + mshift_b
            mb_d = mb0[:, None] + (cb / v_b)[:, None] * e_b
            vb_d = (var_b - cb**2 / v_b)[:, None] * jnp.ones_like(e_b)
            mn_c = mu_x[:, None] - (cn / jnp.sqrt(v_n))[:, None] * lam_n
            vn_c = var_x[:, None] - (cn**2 / v_n)[:, None] * (a_n * lam_n + lam_n**2)
            mb_c = mb0[:, None] - (cb / jnp.sqrt(v_b))[:, None] * lam_b
            vb_c = var_b[:, None] - (cb**2 / v_b)[:, None] * (a_b * lam_b + lam_b**2)
            mn_ = jnp.where(cens[:, None], mn_c, mn_d)
            vn_ = jnp.where(cens[:, None], vn_c, vn_d)
            mb_ = jnp.where(cens[:, None], mb_c, mb_d)
            vb_ = jnp.where(cens[:, None], vb_c, vb_d)
            mp = (wn * mn_ + wb * mb_).sum(1)
            vp = (wn * (vn_ + mn_**2) + wb * (vb_ + mb_**2)).sum(1) - mp**2
            return mp, vp

        mpost, vpost = _post(mu, p_h, p_h, p_h + rho * ka**2, -rho * dl, p_h + rho**2 * ka**2)
        m_jp, v_jp = _post(m_j, v_j, v_j, v_j, 0.0 * v_j, v_j)
        m_tp, v_tp = _post(m_t, v_t, v_t, v_t, 0.0 * v_t, v_t)

        resp = (wc[None, :] * rb).sum(1)
        gain = (wn * (p_h / v_n)[:, None] + wb * ((p_h + rho * ka**2) / v_b)[:, None]).sum(1)
        mu_new = jnp.where(fin, mpost, mu)
        p_new = jnp.where(fin, jnp.maximum(vpost, 1e-9), p_h)
        a_new = jnp.where(fin, p["lam"] * a_p[h] + resp, a_p[h])
        b_new = jnp.where(fin, p["lam"] * b_p[h] + 1.0, b_p[h])

        hw = jnp.where(pres, h, mu_s.shape[0] - 1)
        jw = jnp.where(pres, jj, mu_j.shape[0] - 1)
        mu_jn = mu_j.at[jw].set(jnp.where(fin, m_jp, m_j))
        p_jn = p_j.at[jw].set(jnp.where(fin, jnp.maximum(v_jp, 1e-12), v_j))

        tw = jnp.where(pres, tt, mu_t.shape[0] - 1)
        dm_t = jnp.where(fin, m_tp - m_t, 0.0)
        dv_t = jnp.where(fin, v_tp - v_t, 0.0)
        n_tr = jnp.zeros_like(p_t).at[tw].add(pres.astype(p_t.dtype))
        mu_tn = mu_t.at[tw].add(dm_t)
        p_tn = p_t + jnp.where(n_tr > 0, p["q_t"], 0.0)
        p_tn = jnp.maximum(p_tn.at[tw].add(dv_t), 1e-12 + 0.05 * p_t)

        next_carry = (
            mu_s.at[hw].set(jnp.where(pres, mu_new, mu_s[hw])),
            p_s.at[hw].set(jnp.where(pres, p_new, p_s[hw])),
            a_p.at[hw].set(jnp.where(pres, a_new, a_p[hw])),
            b_p.at[hw].set(jnp.where(pres, b_new, b_p[hw])),
            mu_jn,
            p_jn,
            mu_tn,
            p_tn,
        )
        score = jnp.where(_score_window(x["window"]), ll_race, 0.0)
        if not return_outputs:
            return next_carry, score

        l_loo = log_l[None, :] - lpi_c
        w_loo = jnp.exp(l_loo - jlogsumexp(l_loo, axis=1, keepdims=True))
        f_n = jax.scipy.stats.norm.cdf(e_n / sqrt_vn)
        f_b = jax.scipy.stats.norm.cdf(e_b / sqrt_vb)
        pit = (w_loo * ((1.0 - pi)[:, None] * f_n + pi[:, None] * f_b)).sum(1)
        f_thr = (
            w_loo
            * (
                (1.0 - pi)[:, None] * jax.scipy.stats.norm.cdf(a_n)
                + pi[:, None] * jax.scipy.stats.norm.cdf(a_b)
            )
        ).sum(1)
        out = {
            "mu": mu,
            "m": m,
            "P": p_sum,
            "Ph": p_h,
            "pi": pi,
            "resp": resp,
            "gain": gain,
            "pit": pit,
            "Fthr": f_thr,
            "ll": ll_race,
            "mu_post": mu_new,
            "P_post": p_new,
            "fr": fr,
            "fh": fh,
        }
        return next_carry, (score, out)

    def run(theta):
        p = unpack_params_jax(theta)
        init_carry = (
            jnp.zeros(n_h + 1),
            jnp.ones(n_h + 1),
            jnp.zeros(n_h + 1),
            jnp.zeros(n_h + 1),
            jnp.zeros(n_j + 1),
            jnp.full(n_j + 1, p["p0_j"]),
            jnp.zeros(n_t + 1),
            jnp.full(n_t + 1, p["p0_t"]),
        )
        _, ys = jax.lax.scan(lambda c, x: _race_step(p, c, x), init_carry, dd)
        if return_outputs:
            return ys[0].sum(), ys[1]
        return ys.sum()

    return run


def run_filter_jax(
    data: dict[str, Any],
    theta: np.ndarray,
    score_windows: tuple[int, ...] = (1,),
    return_outputs: bool = False,
) -> float | tuple[float, dict[str, np.ndarray]]:
    """Convenience wrapper to JIT-compile and run the JAX filter."""
    jax, jnp = _import_jax()
    th = pad_theta_to_r5(theta)
    fn = jax.jit(make_filter_jax(data, score_windows=score_windows, return_outputs=return_outputs))
    res = fn(jnp.asarray(th))
    if return_outputs:
        score, out = res
        return float(score), {k: np.asarray(v) for k, v in out.items()}
    return float(res)


def check_gradients_fd(
    data: dict[str, Any],
    theta: np.ndarray,
    free_names: list[str] | tuple[str, ...],
    score_windows: tuple[int, ...] = (1,),
    eps: float = 1e-5,
) -> dict[str, Any]:
    """Compare forward-mode AD (``jax.jacfwd``) against central finite differences."""
    jax, jnp = _import_jax()
    th = pad_theta_to_r5(theta)
    idx = np.array([PARAM_IDX[n] for n in free_names], dtype=np.int32)
    rf = make_filter_jax(data, score_windows=score_windows, return_outputs=False)
    th_j = jnp.asarray(th)
    idx_j = jnp.asarray(idx)
    x0 = th[idx].copy()

    def _f(x):
        return rf(th_j.at[idx_j].set(x))

    f_jit = jax.jit(_f)
    g_ad = np.asarray(jax.jit(jax.jacfwd(_f))(jnp.asarray(x0)), dtype=np.float64)
    g_fd = np.zeros_like(g_ad)
    for i in range(len(idx)):
        xp = x0.copy()
        xm = x0.copy()
        xp[i] += eps
        xm[i] -= eps
        g_fd[i] = (float(f_jit(jnp.asarray(xp))) - float(f_jit(jnp.asarray(xm)))) / (2.0 * eps)
    rel_err = np.abs(g_ad - g_fd) / np.maximum(1.0, np.abs(g_fd))
    return {
        "names": list(free_names),
        "grad_ad": g_ad,
        "grad_fd": g_fd,
        "rel_err": rel_err,
        "max_rel_err": float(np.max(rel_err)) if len(rel_err) else 0.0,
    }


def fit_filter_jax(
    data: dict[str, Any],
    start_theta: np.ndarray,
    free_names: list[str] | tuple[str, ...],
    score_windows: tuple[int, ...] = (1,),
    bounds: dict[str, tuple[float, float]] | None = None,
    maxiter: int = 400,
    ftol: float = 1e-9,
    gtol: float = 1e-3,
    compute_se: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    """Fit ``free_names`` by L-BFGS-B on ``score_windows`` (default: fit window only).

    Truncates the scan after the last race in ``score_windows`` so later windows
    (e.g. selection) are never touched during fitting.
    """
    jax, jnp = _import_jax()
    w = np.asarray(data["window"])
    max_w = max(score_windows)
    eligible = np.where(np.isin(w, score_windows))[0]
    if len(eligible) == 0:
        raise ValueError(f"No races found in score_windows={score_windows}")
    r_end = int(eligible[-1]) + 1
    dt = slice_dataset(data, r_end)
    if np.any(dt["window"] > max_w):
        raise ValueError("Windows must be chronologically ordered")

    base = pad_theta_to_r5(start_theta)
    idx = np.array([PARAM_IDX[n] for n in free_names], dtype=np.int32)
    bnd_map = dict(DEFAULT_BOUNDS)
    if bounds:
        bnd_map.update(bounds)
    bnds = [bnd_map.get(n, (-20.0, 20.0)) for n in free_names]

    rf = make_filter_jax(dt, score_windows=score_windows, return_outputs=False)
    base_j = jnp.asarray(base)
    idx_j = jnp.asarray(idx)
    if len(idx) <= 4:
        vg_fwd = jax.jit(jax.jacfwd(lambda x: (rf(base_j.at[idx_j].set(x)),) * 2, has_aux=True))

        def _val_grad(x_j):
            g_val, v_val = vg_fwd(x_j)
            return v_val, g_val
    else:
        _val_grad = jax.jit(jax.value_and_grad(lambda x: rf(base_j.at[idx_j].set(x))))

    nev = [0]

    def _obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        v_val, g_val = _val_grad(jnp.asarray(x))
        val = float(v_val)
        grad = np.asarray(g_val, dtype=np.float64)
        nev[0] += 1
        if verbose and nev[0] % 10 == 1:
            print(
                f"  eval {nev[0]:3d} LL={val:.3f} |g|_inf={np.max(np.abs(grad)):.3g}",
                flush=True,
            )
        if not np.isfinite(val) or not np.all(np.isfinite(grad)):
            return 1e12, np.zeros_like(x)
        return -val, -grad

    x0 = np.clip(base[idx], [b[0] for b in bnds], [b[1] for b in bnds])
    ll_start = -_obj(x0)[0]
    opt = minimize(
        _obj,
        x0,
        jac=True,
        method="L-BFGS-B",
        bounds=bnds,
        options={"maxiter": maxiter, "ftol": ftol, "gtol": gtol},
    )
    theta_hat = base.copy()
    theta_hat[idx] = opt.x
    ll_fit = -float(opt.fun)
    active = [n for n, v, (lo, hi) in zip(free_names, opt.x, bnds) if min(v - lo, hi - v) < 1e-3]

    se_list: list[float] | None = None
    hess_min_eig: float | None = None
    if compute_se:
        g_only = jax.jit(jax.jacfwd(lambda x: rf(base_j.at[idx_j].set(x))))
        hh = 1e-4
        k_free = len(idx)
        h_mat = np.zeros((k_free, k_free), dtype=np.float64)
        for a in range(k_free):
            xp = opt.x.copy()
            xm = opt.x.copy()
            xp[a] += hh
            xm[a] -= hh
            h_mat[a] = (
                np.asarray(g_only(jnp.asarray(xp)), dtype=np.float64)
                - np.asarray(g_only(jnp.asarray(xm)), dtype=np.float64)
            ) / (2.0 * hh)
        h_mat = -0.5 * (h_mat + h_mat.T)
        hess_min_eig = float(np.linalg.eigvalsh(h_mat).min())
        cov = np.linalg.pinv(h_mat)
        se_list = np.sqrt(np.clip(np.diag(cov), 0.0, None)).tolist()

    return {
        "theta": theta_hat,
        "free": list(free_names),
        "ll_fit": ll_fit,
        "ll_start": ll_start,
        "nev": nev[0],
        "success": bool(opt.success),
        "message": str(opt.message),
        "active": active,
        "se": se_list,
        "hess_min_eig": hess_min_eig,
    }


# ------------------------------------------------------------------ L4 exact quadrature pricing
def l4_win_top3(
    m: np.ndarray,
    p_var: np.ndarray,
    pi: np.ndarray,
    delta: float | np.ndarray,
    kappa: float | np.ndarray,
    sn: float | np.ndarray,
    n_grid: int = 2000,
    top3: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Exact L4 trapezoidal quadrature for win and top-3 probabilities.

    Time-like latent score ``t_i = eps_i - q_i`` with ``q_i ~ N(m_i, p_var_i)`` and
    ``eps_i ~ (1 - pi_i) N(0, sn_i^2) + pi_i N(delta_i, kappa_i^2)``; smallest ``t_i`` wins.
    Uses lower integration limit ``min(min(-m - 9*s_n), min(delta - m - 9*s_b))``
    (matching ``min(-9, delta - 9*kappa)`` at ``m=0, p_var=0, sn=1``).
    """
    m_arr = np.asarray(m, dtype=np.float64)
    p_arr = np.asarray(p_var, dtype=np.float64)
    pi_arr = np.asarray(pi, dtype=np.float64)
    dl = np.broadcast_to(np.asarray(delta, dtype=np.float64), m_arr.shape)
    ka = np.broadcast_to(np.asarray(kappa, dtype=np.float64), m_arr.shape)
    sn_arr = np.broadcast_to(np.asarray(sn, dtype=np.float64), m_arr.shape)

    s_n = np.sqrt(sn_arr**2 + p_arr)
    s_b = np.sqrt(ka**2 + p_arr)
    lo = float(min(np.min(-m_arr - 9.0 * s_n), np.min(dl - m_arr - 9.0 * s_b)))
    hi = float(max(np.max(-m_arr + 9.0 * s_n), np.max(dl - m_arr + 9.0 * s_b)))

    t = np.linspace(lo, hi, n_grid)
    w = np.full(n_grid, t[1] - t[0], dtype=np.float64)
    w[0] *= 0.5
    w[-1] *= 0.5

    z_n = (t[None, :] + m_arr[:, None]) / s_n[:, None]
    z_b = (t[None, :] - dl[:, None] + m_arr[:, None]) / s_b[:, None]
    inv_rt2pi = 1.0 / np.sqrt(2.0 * np.pi)
    f = (1.0 - pi_arr)[:, None] * np.exp(-0.5 * z_n**2) * (inv_rt2pi / s_n[:, None]) + pi_arr[
        :, None
    ] * np.exp(-0.5 * z_b**2) * (inv_rt2pi / s_b[:, None])
    cdf = (1.0 - pi_arr)[:, None] * ndtr(z_n) + pi_arr[:, None] * ndtr(z_b)
    log_s = np.log(np.clip(1.0 - cdf, 1e-300, None))
    log_s_tot = log_s.sum(0)
    pw = (f * np.exp(log_s_tot[None, :] - log_s) * w[None, :]).sum(1)
    if not top3:
        return pw, None

    n_run = len(m_arr)
    cdf_m = np.broadcast_to(cdf[None, :, :], (n_run, n_run, n_grid)).copy()
    cdf_m[np.arange(n_run), np.arange(n_run), :] = 0.0
    c = np.zeros((n_run, 3, n_grid), dtype=np.float64)
    c[:, 0, :] = 1.0
    for kk in range(n_run):
        fk = cdf_m[:, kk, :]
        c = np.stack(
            [
                c[:, 0] * (1.0 - fk),
                c[:, 1] * (1.0 - fk) + c[:, 0] * fk,
                c[:, 2] * (1.0 - fk) + c[:, 1] * fk,
            ],
            axis=1,
        )
    p3 = (f * c.sum(1) * w[None, :]).sum(1)
    return pw, p3


def invert_win_probs_l4(
    p_target: np.ndarray,
    p_var: np.ndarray,
    pi: np.ndarray,
    delta: float | np.ndarray,
    kappa: float | np.ndarray,
    sn: float | np.ndarray,
    n_grid: int = 2000,
    tol: float = 1e-7,
    max_iter: int = 30,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Invert win probabilities ``p_target`` to mean strengths ``m`` via damped Newton.

    Solves ``q(m) = p_target`` (anchored at ``mean(m) = 0``) using the exact analytic
    Jacobian ``dq_i/dm_j = -int h_i(t) h_j(t) S(t) dt`` for ``i != j`` and
    ``dq_i/dm_i = -sum_{j != i} dq_i/dm_j``. Returns ``(m, q, max_abs_err)``.
    """
    p_tgt = np.asarray(p_target, dtype=np.float64)
    p_tgt = np.clip(p_tgt, 1e-12, None)
    p_tgt = p_tgt / p_tgt.sum()
    n_run = len(p_tgt)
    p_arr = np.asarray(p_var, dtype=np.float64)
    pi_arr = np.asarray(pi, dtype=np.float64)
    dl = np.broadcast_to(np.asarray(delta, dtype=np.float64), (n_run,))
    ka = np.broadcast_to(np.asarray(kappa, dtype=np.float64), (n_run,))
    sn_arr = np.broadcast_to(np.asarray(sn, dtype=np.float64), (n_run,))
    s_n = np.sqrt(sn_arr**2 + p_arr)
    s_b = np.sqrt(ka**2 + p_arr)
    inv_rt2pi = 1.0 / np.sqrt(2.0 * np.pi)

    m = np.log(p_tgt) - np.mean(np.log(p_tgt))

    def _eval_q_jac(m_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lo = float(min(np.min(-m_cur - 9.0 * s_n), np.min(dl - m_cur - 9.0 * s_b)))
        hi = float(max(np.max(-m_cur + 9.0 * s_n), np.max(dl - m_cur + 9.0 * s_b)))
        t = np.linspace(lo, hi, n_grid)
        w = np.full(n_grid, t[1] - t[0], dtype=np.float64)
        w[0] *= 0.5
        w[-1] *= 0.5
        z_n = (t[None, :] + m_cur[:, None]) / s_n[:, None]
        z_b = (t[None, :] - dl[:, None] + m_cur[:, None]) / s_b[:, None]
        f = (1.0 - pi_arr)[:, None] * np.exp(-0.5 * z_n**2) * (inv_rt2pi / s_n[:, None]) + pi_arr[
            :, None
        ] * np.exp(-0.5 * z_b**2) * (inv_rt2pi / s_b[:, None])
        cdf = (1.0 - pi_arr)[:, None] * ndtr(z_n) + pi_arr[:, None] * ndtr(z_b)
        surv = np.clip(1.0 - cdf, 1e-300, None)
        log_s = np.log(surv)
        log_s_tot = log_s.sum(0)
        s_all = np.exp(log_s_tot)
        q = (f * np.exp(log_s_tot[None, :] - log_s) * w[None, :]).sum(1)
        # Hazard-based exact Jacobian: dq_i/dm_j = -int (f_i/S_i)(f_j/S_j) S_all dt
        # Use stable clipped surv for hazard where S_all > 0.
        haz = np.where(s_all[None, :] > 1e-300, f / surv, 0.0)
        sw = haz * np.sqrt(np.clip(s_all * w, 0.0, None))[None, :]
        jac = -(sw @ sw.T)
        np.fill_diagonal(jac, 0.0)
        np.fill_diagonal(jac, -jac.sum(axis=1))
        return q, jac

    q, jac = _eval_q_jac(m)
    err = float(np.max(np.abs(q - p_tgt)))
    for _ in range(max_iter):
        if err < tol:
            break
        # Log-space Newton step: J_log = diag(1/q) @ jac; solve J_log @ dm = log(p_tgt) - log(q)
        rhs = np.log(p_tgt) - np.log(np.clip(q, 1e-300, None))
        j_log = jac / np.clip(q[:, None], 1e-300, None)
        # Anchor nullspace (constant shift) via small rank-1 projection
        a_sys = j_log + np.full((n_run, n_run), 1.0 / n_run)
        dm = np.linalg.lstsq(a_sys, rhs, rcond=None)[0]
        dm = dm - dm.mean()
        step = 1.0
        cur_loss = float(np.sum(rhs**2))
        for _ls in range(12):
            m_try = m + step * dm
            q_try, jac_try = _eval_q_jac(m_try)
            r_try = np.log(p_tgt) - np.log(np.clip(q_try, 1e-300, None))
            if float(np.sum(r_try**2)) < cur_loss or float(np.max(np.abs(q_try - p_tgt))) < err:
                m, q, jac = m_try, q_try, jac_try
                err = float(np.max(np.abs(q - p_tgt)))
                break
            step *= 0.5
        else:
            break
    return m, q, err


def price_races_l4(
    outputs: dict[str, np.ndarray],
    pres: np.ndarray,
    delta: float,
    kappa: float,
    sn: float,
    top3: bool = False,
    n_grid: int = 2000,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute exact L4 win (and optionally top-3) probabilities for all races."""
    n_r, n_max = pres.shape
    pw = np.zeros((n_r, n_max), dtype=np.float64)
    p3 = np.zeros((n_r, n_max), dtype=np.float64) if top3 else None
    has_fh = "fh" in outputs
    for r in range(n_r):
        n = int(pres[r].sum())
        if n == 0:
            continue
        fr = float(outputs["fr"][r])
        scale = fr * outputs["fh"][r, :n] if has_fh else fr
        w_r, t3_r = l4_win_top3(
            outputs["m"][r, :n],
            outputs["P"][r, :n],
            outputs["pi"][r, :n],
            delta * scale,
            kappa * scale,
            sn * scale,
            n_grid=n_grid,
            top3=top3,
        )
        pw[r, :n] = w_r
        if p3 is not None and t3_r is not None:
            p3[r, :n] = t3_r
    return pw, p3


# ------------------------------------------------------------------ L5 Benter & evaluation
def race_win_log_lik(p_win: np.ndarray, win: np.ndarray, pres: np.ndarray) -> np.ndarray:
    """Per-race win log-likelihood (higher is better, negative numbers)."""
    active = pres & (win > 0)
    safe_p = np.where(active, np.clip(p_win, 1e-300, None), 1.0)
    return np.where(active, win * np.log(safe_p), 0.0).sum(axis=1)


def market_skill_share(
    p_model: np.ndarray,
    p_mkt: np.ndarray,
    win: np.ndarray,
    pres: np.ndarray,
    race_idx: np.ndarray,
) -> float:
    """Fraction of market's win log-likelihood gain over uniform captured by ``p_model``."""
    wl = race_win_log_lik(p_model, win, pres)[race_idx].mean()
    mk = race_win_log_lik(p_mkt, win, pres)[race_idx].mean()
    unif_ll = -np.log(pres[race_idx].sum(axis=1)).mean()
    return float((wl - unif_ll) / (mk - unif_ll))


def benter_log_lik(
    weights: np.ndarray,
    log_probs: list[np.ndarray],
    win: np.ndarray,
    pres: np.ndarray,
) -> np.ndarray:
    """Per-race log-likelihood of a Benter conditional logit over ``log_probs``."""
    lin = np.zeros_like(log_probs[0], dtype=np.float64)
    for w_k, lp_k in zip(weights, log_probs):
        lin = lin + float(w_k) * lp_k
    s = np.where(pres, lin, -np.inf)
    lse = logsumexp(s, axis=1, keepdims=True)
    log_q = np.where(pres, s - lse, 0.0)
    active = pres & (win > 0)
    return np.where(active, win * log_q, 0.0).sum(axis=1)


def fit_benter_multi(
    log_probs: list[np.ndarray],
    win: np.ndarray,
    pres: np.ndarray,
    init_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Fit Benter conditional logit weights ``w`` by exact BFGS."""
    n_k = len(log_probs)
    if init_weights is None:
        w0 = np.zeros(n_k, dtype=np.float64)
        w0[-1] = 1.0
    else:
        w0 = np.asarray(init_weights, dtype=np.float64)
    masked_lps = [np.where(pres, lp, 0.0) for lp in log_probs]
    active = pres & (win > 0)

    def _nll(w: np.ndarray) -> tuple[float, np.ndarray]:
        lin = np.zeros_like(masked_lps[0])
        for wk, lpk in zip(w, masked_lps):
            lin = lin + wk * lpk
        s = np.where(pres, lin, -np.inf)
        mx = np.max(s, axis=1, keepdims=True)
        e = np.where(pres, np.exp(np.where(pres, s - mx, -1e9)), 0.0)
        z = e.sum(axis=1, keepdims=True)
        pp = e / z
        log_q = np.where(pres, s - mx - np.log(z), 0.0)
        ll = float(np.where(active, win * log_q, 0.0).sum())
        grad = np.array(
            [float(((pp - win) * lpk).sum()) for lpk in masked_lps],
            dtype=np.float64,
        )
        return -ll, grad

    return minimize(_nll, w0, jac=True, method="BFGS").x


def fit_benter_logit(
    log_p_model: np.ndarray,
    log_p_mkt: np.ndarray,
    win: np.ndarray,
    pres: np.ndarray,
) -> np.ndarray:
    """Fit 2-parameter Benter conditional logit ``(a, b)`` for model + market."""
    return fit_benter_multi(
        [log_p_model, log_p_mkt],
        win,
        pres,
        init_weights=np.array([0.0, 1.0], dtype=np.float64),
    )


def race_bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261126,
    stat: str = "sum",
) -> tuple[float, float, float]:
    """Race-clustered bootstrap point estimate and 95% percentile CI."""
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    if stat == "sum":
        draws = arr[idx].sum(axis=1)
        pt = float(arr.sum())
    elif stat == "mean":
        draws = arr[idx].mean(axis=1)
        pt = float(arr.mean())
    else:
        raise ValueError(f"Unknown stat={stat!r}; expected 'sum' or 'mean'")
    return pt, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def evaluate_benter(
    p_model: np.ndarray,
    p_mkt: np.ndarray,
    win: np.ndarray,
    pres: np.ndarray,
    dates: np.ndarray,
    sel_idx: np.ndarray,
    n_boot: int = 1000,
    seed: int = 20261126,
) -> BenterResult:
    """Evaluate Benter combination (in-window ``a`` + race-bootstrap CI + expanding OOS)."""
    lpm = np.log(np.where(pres, np.clip(p_model, 1e-12, None), 1.0))
    lpk = np.log(np.where(pres, np.clip(p_mkt, 1e-12, None), 1.0))
    ab = fit_benter_logit(lpm[sel_idx], lpk[sel_idx], win[sel_idx], pres[sel_idx])

    rng = np.random.default_rng(seed)
    boot_a = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        bi = sel_idx[rng.integers(0, len(sel_idx), size=len(sel_idx))]
        boot_a[b] = fit_benter_logit(lpm[bi], lpk[bi], win[bi], pres[bi])[0]

    months = np.array([str(d)[:6] for d in dates])
    sel_months = sorted(set(months[sel_idx]))
    oos_diffs: list[np.ndarray] = []
    for mth in sel_months[2:]:
        tr = sel_idx[months[sel_idx] < mth]
        te = sel_idx[months[sel_idx] == mth]
        ab_m = fit_benter_logit(lpm[tr], lpk[tr], win[tr], pres[tr])
        b_cal = fit_benter_multi([lpk[tr]], win[tr], pres[tr], init_weights=np.array([1.0]))[0]
        ll_comb = benter_log_lik(ab_m, [lpm[te], lpk[te]], win[te], pres[te])
        ll_mcal = benter_log_lik(np.array([0.0, b_cal]), [lpm[te], lpk[te]], win[te], pres[te])
        oos_diffs.append(ll_comb - ll_mcal)
    oos = np.concatenate(oos_diffs) if oos_diffs else np.zeros(0, dtype=np.float64)
    oos_pt, oos_lo, oos_hi = race_bootstrap_ci(oos, n_boot=2000, seed=seed + 1, stat="sum")
    return BenterResult(
        a=float(ab[0]),
        a_ci_lo=float(np.percentile(boot_a, 2.5)),
        a_ci_hi=float(np.percentile(boot_a, 97.5)),
        b=float(ab[1]),
        oos_gain=oos_pt,
        oos_ci_lo=oos_lo,
        oos_ci_hi=oos_hi,
        oos_races=int(len(oos)),
    )


def pit_by_experience_bucket(
    pit: np.ndarray,
    f_thr: np.ndarray,
    cens: np.ndarray,
    fin: np.ndarray,
    kexact: np.ndarray,
    race_mask: np.ndarray,
    seed: int = 20261124,
) -> list[BucketPitRow]:
    """Compute randomized PIT histograms and 90% central coverage per experience bucket."""
    rng = np.random.default_rng(seed)
    pit_rand = np.where(cens, rng.random(pit.shape) * f_thr, pit)
    buckets = [
        ("0", kexact == 0),
        ("1", kexact == 1),
        ("2", kexact == 2),
        ("3-5", (kexact >= 3) & (kexact <= 5)),
        ("6+", kexact >= 6),
        ("3+", kexact >= 3),
    ]
    rows: list[BucketPitRow] = []
    for name, bmask in buckets:
        ss = fin & bmask & race_mask[:, None]
        n = int(ss.sum())
        if n == 0:
            rows.append(
                BucketPitRow(
                    bucket=name,
                    n=0,
                    cov90=float("nan"),
                    mean_pit=float("nan"),
                    chi2=float("nan"),
                    bin_rel=tuple(float("nan") for _ in range(10)),
                    passed=False,
                )
            )
            continue
        vals = pit_rand[ss]
        hh, _ = np.histogram(vals, bins=10, range=(0.0, 1.0))
        exp_n = n / 10.0
        rel = hh / exp_n
        chi2 = float(((hh - exp_n) ** 2 / exp_n).sum())
        cov90 = float(np.mean((vals > 0.05) & (vals < 0.95)))
        passed = abs(cov90 - 0.90) <= 0.02 and bool(np.all(np.abs(rel - 1.0) <= 0.20))
        rows.append(
            BucketPitRow(
                bucket=name,
                n=n,
                cov90=cov90,
                mean_pit=float(vals.mean()),
                chi2=chi2,
                bin_rel=tuple(float(x) for x in rel),
                passed=passed,
            )
        )
    return rows
