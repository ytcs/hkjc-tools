# Reconstruction Governance & Modelling Passing Bar

This document defines the release governance for `hkjc.recon` and the passing bar that unblocks downstream modelling R&D. It replaces the ad-hoc Gate 1 / Stage A+B / census draft rules with a lean, automated, statistically grounded protocol.

---

## 1. Architectural Boundary: Paths vs. Featurization

`hkjc.recon` and downstream modelling R&D are strictly decoupled:

- **`hkjc.recon` owns reconstructed paths and calibrated measurement uncertainty.**
  `paths.parquet` delivers per-horse trajectories (`horse_no, t, s, d, lat, sd_s, sd_lat, n_obs, lat_m, sd_lat_m`), core observation-quality flags (`valid`, `pos_ok`), and calibrated error decomposition (`sd_s_*`, `sd_lat_m_*`). `contract.json` carries race-level quality (`quality.recon_ok`, `flags`), the finite per-horse OU correlation time (`HORSE_TAU_S`), anchor positions, frozen-list windows, crossing verdicts, and the per-detection noise table.
- **Modelling R&D owns all trip featurization.**
  Clearance (`free`), lane classification (`lane_units`, `lane`), box-in episodes (`enclosed`, `boxed_in`, `enclosed_late`), pace/ground descriptors, and model-specific sample filters (`id_robust`) live in separate modelling modules consuming `paths.parquet` and `contract.json`. Reconstruction merges are never gated on downstream modelling hypotheses.

---

## 2. Data Hygiene

1. **Sealed sets (strictly off-limits to reconstruction development):**
   Never read frames, `race_info`, or labels from `data_cache/index/reserved_all.txt` or `data_cache/index/circle_sealed.txt`.
2. **Reconstruction development set:**
   `journal/research/s_leads/allow_design.txt` (43 turf dev races: silk + circle) is the canonical automated benchmark panel. Perception or solver bugs may be diagnosed on any non-reserved race on disk.
3. **Modelling sealed holdout:**
   Maintained independently by modelling R&D (`journal/research/model_looks.tsv`). Holdout outcomes never feed back into reconstruction tuning.
4. **Fixed validation gates:**
   Thresholds in `src/hkjc/recon/validate.py` (`validate.GATES`) are fixed. Never loosen a gate after seeing numbers; report failures honestly as failures.

---

## 3. Automated Release Gates for `hkjc.recon`

Every change merging from `dev` to `main` must pass all five automated tiers on `allow_design.txt` (single-thread BLAS/OMP: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`):

### Tier A — Correctness, Lint & Hard Invariants (Zero Tolerance)
- `PYTHONHASHSEED=0 uv run pytest -q`: **100% pass**.
- `uv run ruff check src tests`: **0 errors**.
- **Per-frame exclusivity:** **0 clashes** across 100% of dev races in both `paths_video.parquet` (`det_labels.npz`) and `paths.parquet` (`det_labels_final.npz`).
- **Determinism:** fresh full-chain runs and cached re-runs produce identical outputs.

### Tier B — Compute Budget (Hard)
Measured over the 43-race `allow_design.txt` U-cell benchmark (`identify + fuse_video + fuse_final`, single-thread CPU):
- **Median CPU per race:** **≤ 60 s**
- **Worst-case CPU per race:** **≤ 300 s**

### Tier C — Final-Product Fidelity (Primary Consumer Gate)
Only `paths.parquet` (the final product) feeds modelling. Evaluated across all 43 `allow_design.txt` races:
- **`final_official_resid_mae`:** median **≤ 0.040 s**, mean **≤ 0.050 s**.
- **Silk appearance consistency (`bad_silk`, silk races):** long segments (`≥ 50` dets) contradicting the learned appearance model by `> 2.0` nats in mean `logp` **≤ 2.0%** pooled.
- **Clutter rate:** median **≤ 1.5%** of detections.
- **Race-level quality flag (`quality.recon_ok == False`):** flags genuine failures cleanly at a dev flag rate **≤ 15%** (no silent masking of broken runs, and no flagging everything).

### Tier D — Video-Only Regression Guard & Masked Stability
- **Video-only (`paths_video.parquet`, `validate.py`):** aggregate non-lateral gates passed, median `sectional_mae`, median `finish_rho`, and `winner_ok` count on `allow_design.txt` must be **≥ baseline** (non-regressing).
- **Masked stability (`Mask(legend=10)`, `lg0` & `lg1` on the 8-race silk stability panel):**
  - Pooled final-label churn (unmasked vs masked): **≤ 5.0%**.
  - Confident-label (`p ≥ 0.99`) flip rate under masking: **≤ 1.5%** (temperature `T_PROB` calibrated on this bar).

### Tier E — Mandatory Visual Path Audit
For any change to the solver, objective, calibration, or perception:
- Render and inspect by eye the 4-panel trajectory plots (`s - median_s` with official crossings, `lat`, boundary timing residuals, and `final - video` divergence) for the **5 worst races** by `final_official_resid_mae` or `sectional_mae` before merging. Numbers hide teleportation, duplicate-box hijacking, and static-object misreads; visual inspection catches them immediately.

---

## 4. Passing Bar for Unblocking Modelling R&D

Modelling does **not** require zero errors on every historical broadcast with a corrupt legend; it requires **high population accuracy, zero structural contradictions, and honest calibrated uncertainty** so models can weight or filter uncertain stretches cleanly.

| Consumer Tier | Scope | Passing Bar | Status & Guidance |
|---|---|---|---|
| **Tier 1: Disc Render (2026/27+ Turf)** | L3-S1 free-running dynamics, speed/aero, trip models | 0 clashes; median `finish_rho ≥ 0.98`; `p ≥ 0.99` coverage ≥ 95%; finite `HORSE_TAU_S` in `contract.json` | **UNBLOCKED.** Consume `paths.parquet` with `valid == True` and `HORSE_VAR` / `HORSE_TAU_S` OU error model. |
| **Tier 2: Silk Back-Fill (2023–2026 Turf)** | Trip descriptors (D2/TD1), wide-running & box-in R&D | 0 clashes; `final_official_resid_mae` median ≤ 0.04 s; `bad_silk ≤ 2.0%`; `quality.recon_ok` written per race; per-detection margins in `det_margins_final.npz` | **UNBLOCKED** on `quality.recon_ok == True` races. Weight or filter node-level features by `pos_ok`, `valid`, `sd_s_rel`, and `det_margins_final.npz` inside the modelling module. |
| **Out of Scope** | All-weather (dirt) races; pre-render start (`t < render_t0`) | Not supported by recon | Excluded via `surface == "turf"` and `t >= render_t0` / `sd_s_gap`. |

### Replacing Legacy Veto Clauses
- **Retired:** The 10-case Gate 1 "zero-tolerance other-horses clause" (high variance on cherry-picked cases) and mandatory 40-race manual TV-sheet censuses (underpowered: 132–381 races required for 80% power).
- **Retained:** Population-level automated gates (Tiers A–D), hard exclusivity (0 clashes), hard compute budget (≤ 60 s median / ≤ 300 s worst), fixed `validate.py` thresholds, sealed-set hygiene, and mandatory visual inspection (Tier E).
