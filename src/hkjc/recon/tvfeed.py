"""Cross-feed TV broadcast (`full`) extraction: race-clock sync, running-order graphic bar, and legend merge.

Extracts clean, cleanly-gated evidence from the TV broadcast replay (``data_cache/video/full_<date>_<no>.mp4``):
1. Race-clock sync via the broadcast clock overlay (``sync_full_clock``), anchored to the start-gate onset lag.
2. TV running-order graphic bar at 2 Hz (``read_tv_bar``) via HSV integral-image detection of the four rank-coloured
   boxes (layouts A and B) and batched PaddleOCR recognition.
3. Non-redundant merge with the AVV render legend (``merge_legend_with_tv``):
   - Always supplies running-order rows where the AVV render legend is absent: the pre-render blind start window
     (``tau < render_tau_min - 0.5``) and disc-era races (which have no render legend).
   - Over the overlap window on silk races, checks time-lagged pairwise agreement between the TV bar and the AVV
     legend: when they agree (normal races, where the TV bar is a ~1.6 s delayed copy of the AVV legend), keeps the
     AVV legend alone to avoid double-counting; when they diverge sharply (corrupt AVV legend, ``max_A < 0.85``),
     replaces the overlapping corrupt AVV legend rows with the TV bar while retaining post-TV-bar finish legend rows.
   - Respects ``Mask(legend=...)`` identically to the render legend so masked-legend evaluation stays leak-free.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path

import numpy as np

from .core.constants import LIST_RATE, MAX_RANK
from .core.orders import ListRows, drop_partners

# Broadcast race-clock overlay boxes (1920x1080): standard top-right and 2025/26 HV LONGINES lower position
CLOCK_BOX = (45, 118, 1630, 1860)
CLOCK_BOX_LOW = (115, 195, 1630, 1860)

# TV running-order bar layouts: (first slot centre x, pitch, box half-width, box y0, box y1, crop y0, crop y1)
TV_LAYOUTS = {
    "A": (141.0, 217.9, 27, 879, 934, 872, 940),
    "B": (225.0, 204.1, 33, 878, 928, 872, 934),
}
TV_HUES = [((0, 8), (172, 180)), ((20, 35),), ((105, 130),), ((50, 80),)]  # red, yellow, blue, green
TV_STRIP_Y = (820, 1000)
TV_DXS = np.arange(-40, 41, 2)
TV_DYS = np.arange(-24, 25, 2)
TV_PRESENT_FRAC = 0.45
TV_OCR_CONF = 0.60
TV_STEP_S = 0.5  # 2 Hz sampling grid (matches core's CHUNK = 0.5 s effective sample rate)

# Measured lag of TV bar relative to true race time: TV bar lags AVV render by ~1.6 s + render LAG 0.3 s = 1.9 s
TV_BAR_LAG = 1.9
# Pairwise agreement threshold below which the AVV render legend is judged corrupt against the TV bar
CORRUPT_AGREE_THR = 0.85
CORRUPT_MIN_ROWS = 10
# Effective sample-rate factor for 2 Hz TV bar rows (vs LIST_RATE = 0.20 for 10 Hz render legend rows)
TV_ROW_RATE = 1.0


def _grab_frames(video_path: Path, ts: tuple[float, ...]):
    import av
    import cv2

    out = []
    with av.open(str(video_path)) as cont:
        st = cont.streams.video[0]
        for t0 in ts:
            cont.seek(int(max(t0 - 1.0, 0.0) / st.time_base), stream=st)
            for fr in cont.decode(st):
                t = float(fr.pts * st.time_base)
                if t >= t0:
                    img = fr.to_ndarray(format="bgr24")
                    if img.shape[0] != 1080:
                        img = cv2.resize(img, (1920, 1080))
                    out.append((t, img))
                    break
    return out


def sync_full_clock(video_path: Path, lag_s: float = 0.0) -> float | None:
    """Video timestamp ``v0`` corresponding to race time ``t = 0`` (s), or None if clock sync fails."""
    import av

    from .ocr import _parse_clock, read_clock_located, rec_batch

    fr = _grab_frames(video_path, (10.0, 20.0, 30.0, 40.0))
    offs: list[float] = []
    for bx in (CLOCK_BOX, CLOCK_BOX_LOW):
        reads = rec_batch([im[bx[0] : bx[1], bx[2] : bx[3]].copy() for _t, im in fr])
        cand = []
        for (t, _im), (txt, cf) in zip(fr, reads):
            cl = _parse_clock(txt) if cf > 0.8 else None
            if cl is not None:
                cand.append(t - cl)
        if len(cand) >= 2:
            offs = cand
            break
    if len(offs) < 2:
        with av.open(str(video_path)) as cont:
            fps = float(cont.streams.video[0].average_rate)
        frames = [int(round(t * fps)) for t in (10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0)]
        cl, _sh = read_clock_located(str(video_path), frames)
        offs = [f / fps - float(x) for f, x in zip(frames, cl) if np.isfinite(x)]
    if len(offs) < 2:
        return None
    med = float(np.median(offs))
    kept = [o for o in offs if abs(o - med) <= 0.05]
    if len(kept) < 2:
        return None
    return float(np.median(kept)) - float(lag_s)


def _rank_box_masks(strip: np.ndarray) -> list[np.ndarray]:
    import cv2

    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    out = []
    for k, rngs in enumerate(TV_HUES):
        m = np.zeros(h.shape, bool)
        for lo, hi in rngs:
            m |= (h >= lo) & (h <= hi)
        m &= (s > 140) & (v > (150 if k == 1 else 100))
        ii = np.zeros((m.shape[0] + 1, m.shape[1] + 1), np.int32)
        ii[1:, 1:] = m.astype(np.int32).cumsum(0).cumsum(1)
        out.append(ii)
    return out


def locate_tv_bar(strip: np.ndarray):
    """Best ``(score, layout_name, dx, dy, fracs[4])`` for the TV running-order bar inside ``img[820:1000]``."""
    ii = _rank_box_masks(strip)
    dx_g, dy_g = np.meshgrid(TV_DXS, TV_DYS, indexing="ij")
    best = None
    sy0 = TV_STRIP_Y[0]
    for name, (cx0, pitch, hw, by0, by1, _a, _b) in TV_LAYOUTS.items():
        fr = []
        for k in range(4):
            x0 = (cx0 + k * pitch - hw + dx_g).astype(int)
            x1 = (cx0 + k * pitch + hw + dx_g).astype(int)
            y0 = (by0 - sy0 + dy_g).astype(int)
            y1 = (by1 - sy0 + dy_g).astype(int)
            integ = ii[k]
            area = (x1 - x0) * (y1 - y0)
            fr.append((integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0]) / area)
        fr_a = np.array(fr)
        score = np.minimum(fr_a, 0.8).sum(0)
        i, j = np.unravel_index(np.argmax(score), score.shape)
        cand = (float(score[i, j]), name, int(TV_DXS[i]), int(TV_DYS[j]), fr_a[:, i, j])
        if best is None or cand[0] > best[0]:
            best = cand
    return best


def _slot_crops(img: np.ndarray, layout: str, dx: int, dy: int) -> list[np.ndarray]:
    cx0, pitch, _hw, _y0, _y1, cy0, cy1 = TV_LAYOUTS[layout]
    return [
        img[cy0 + dy : cy1 + dy, max(0, int(round(cx0 + k * pitch + dx)) - 46) : int(round(cx0 + k * pitch + dx)) + 42].copy()
        for k in range(MAX_RANK)
    ]


def _digits(txt: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", txt) if "0" <= ch <= "9")


def read_tv_bar(video_path: Path, v0: float, t_end: float, starters) -> np.ndarray:
    """Extract TV running-order bar at 2 Hz over ``[0, t_end]`` -> ``(K, 9)`` float array ``[t_race, s1..s8]``."""
    import av
    import cv2

    from .ocr import rec_batch

    want = np.arange(0.0, float(t_end) + 1e-6, TV_STEP_S)
    if not len(want):
        return np.zeros((0, 1 + MAX_RANK), float)
    nset = {int(h) for h in starters}
    present_ts: list[float] = []
    crops: list[np.ndarray] = []
    with av.open(str(video_path)) as cont:
        st = cont.streams.video[0]
        st.thread_type = "AUTO"
        cont.seek(int(max(v0 + float(want[0]) - 2.0, 0.0) / st.time_base), stream=st)
        wi, prev = 0, None
        for fr in cont.decode(st):
            vt = float(fr.pts * st.time_base)
            while wi < len(want) and vt >= v0 + float(want[wi]):
                tgt = v0 + float(want[wi])
                pick = fr if prev is None or abs(vt - tgt) <= abs(prev[0] - tgt) else prev[1]
                img = pick.to_ndarray(format="bgr24")
                if img.shape[0] != 1080:
                    img = cv2.resize(img, (1920, 1080))
                _score, layout, dx, dy, fr4 = locate_tv_bar(img[TV_STRIP_Y[0] : TV_STRIP_Y[1]])
                if int((fr4 >= TV_PRESENT_FRAC).sum()) >= 3:
                    present_ts.append(float(want[wi]))
                    crops.extend(_slot_crops(img, layout, dx, dy))
                wi += 1
            if wi >= len(want):
                break
            prev = (vt, fr)
    if not present_ts:
        return np.zeros((0, 1 + MAX_RANK), float)
    ocr_res = rec_batch(crops)
    rows = np.zeros((len(present_ts), 1 + MAX_RANK), float)
    for idx, t_r in enumerate(present_ts):
        rows[idx, 0] = t_r
        for k in range(MAX_RANK):
            txt, cf = ocr_res[MAX_RANK * idx + k]
            dg = _digits(txt)
            if dg and cf > TV_OCR_CONF and int(dg) in nset:
                rows[idx, 1 + k] = int(dg)
    keep = (rows[:, 1:] > 0).any(1)
    return rows[keep]


def extract_tv_bar(video_path: Path, lag_s: float, t_end: float, starters) -> dict:
    """Sync TV broadcast video and read its running-order bar -> dict suitable for ``np.savez``."""
    if not video_path.exists():
        return dict(v0=np.nan, bar=np.zeros((0, 1 + MAX_RANK), float))
    v0 = sync_full_clock(video_path, lag_s=lag_s)
    if v0 is None:
        return dict(v0=np.nan, bar=np.zeros((0, 1 + MAX_RANK), float))
    bar = read_tv_bar(video_path, v0, t_end, starters)
    return dict(v0=float(v0), bar=bar)


def tv_bar_to_list_rows(tv_bar: np.ndarray, horses, keep_fn=None) -> ListRows:
    """Convert ``(K, 9)`` ``[t_race, s1..s8]`` TV bar readings to ``ListRows`` on true race time ``tau``."""
    col = {int(h): c for c, h in enumerate(horses)}
    H = len(horses)
    need = min(MAX_RANK, H)
    if tv_bar is None or not len(tv_bar):
        z = np.zeros(0)
        return ListRows(z, np.zeros((0, MAX_RANK), int), z.astype(bool), z.astype(bool), drop_partners(horses), z)
    tv_bar = np.asarray(tv_bar, float)
    tv_bar = tv_bar[np.argsort(tv_bar[:, 0], kind="stable")]
    tau = tv_bar[:, 0] - TV_BAR_LAG
    # Guard against unphysical negative times after lag shift
    valid_t = tau >= 1.0
    tv_bar, tau = tv_bar[valid_t], tau[valid_t]
    if keep_fn is not None and len(tau):
        m = np.asarray(keep_fn(tau), bool)
        tv_bar, tau = tv_bar[m], tau[m]
    if not len(tau):
        z = np.zeros(0)
        return ListRows(z, np.zeros((0, MAX_RANK), int), z.astype(bool), z.astype(bool), drop_partners(horses), z)
    sl = np.vectorize(lambda x: col.get(int(x), -1))(tv_bar[:, 1 : 1 + MAX_RANK]).reshape(len(tv_bar), MAX_RANK)
    sl[:, need:] = -1
    # Drop any row with duplicate runner numbers in its read slots (OCR flicker)
    dup_row = np.array([len(set(r[r >= 0].tolist())) != int((r >= 0).sum()) for r in sl], bool)
    rd = sl[:, :need] >= 0
    keep = (~dup_row) & (rd.sum(1) >= 2)
    tau, sl, rd = tau[keep], sl[keep], rd[keep]
    full = rd.all(1) & np.array([len(set(r[:need].tolist())) == need for r in sl], bool) if len(tau) else np.zeros(0, bool)
    same = np.zeros(len(sl), bool)
    last = None
    for i in range(len(sl)):
        if full[i]:
            same[i] = last is not None and np.array_equal(sl[i], sl[last])
            last = i
    rate = np.full(len(tau), TV_ROW_RATE, float)
    return ListRows(tau, sl, full, same, drop_partners(horses), rate)


def pairwise_agreement(tv_lr: ListRows, ren_lr: ListRows, deltas=np.arange(-3.0, 2.01, 0.5)) -> tuple[float, int]:
    """Max time-lagged pairwise order agreement between ``tv_lr`` and ``ren_lr`` over overlapping rows.
    Returns ``(max_agree, n_overlapping_tv_rows)``."""
    if not len(tv_lr.tau) or not len(ren_lr.tau):
        return 1.0, 0
    # Precompute rank lookup per row for fast pairwise agreement
    ren_t = ren_lr.tau
    ren_sl = ren_lr.slots
    best_a, best_rows = -1.0, 0
    for d in deltas:
        idx = np.searchsorted(ren_t, tv_lr.tau + d)
        ok_n, tot_n, n_rows = 0, 0, 0
        for i, j in enumerate(idx):
            # nearest render row within 0.6 s
            cand = []
            if j < len(ren_t):
                cand.append(j)
            if j > 0:
                cand.append(j - 1)
            if not cand:
                continue
            j_best = min(cand, key=lambda q: abs(ren_t[q] - (tv_lr.tau[i] + d)))
            if abs(ren_t[j_best] - (tv_lr.tau[i] + d)) > 0.6:
                continue
            rs = ren_sl[j_best]
            r_pos = {int(h): p for p, h in enumerate(rs) if h >= 0}
            ts = tv_lr.slots[i]
            common = [int(h) for h in ts if h >= 0 and int(h) in r_pos]
            if len(common) < 2:
                continue
            n_rows += 1
            for u in range(len(common)):
                ru = r_pos[common[u]]
                for v in range(u + 1, len(common)):
                    tot_n += 1
                    if ru < r_pos[common[v]]:
                        ok_n += 1
        if tot_n > 0:
            a = ok_n / tot_n
            if a > best_a:
                best_a = a
                best_rows = n_rows
    return (best_a, best_rows) if best_rows > 0 else (1.0, 0)


def _concat_list_rows(parts: list[ListRows], horses) -> ListRows:
    parts = [p for p in parts if len(p.tau)]
    if not parts:
        z = np.zeros(0)
        return ListRows(z, np.zeros((0, MAX_RANK), int), z.astype(bool), z.astype(bool), drop_partners(horses), z)
    tau = np.concatenate([p.tau for p in parts])
    sl = np.concatenate([p.slots for p in parts], axis=0)
    full = np.concatenate([p.full for p in parts])
    rate = np.concatenate([
        p.rate if p.rate is not None else np.full(len(p.tau), LIST_RATE, float)
        for p in parts
    ])
    o = np.argsort(tau, kind="stable")
    tau, sl, full, rate = tau[o], sl[o], full[o], rate[o]
    same = np.zeros(len(sl), bool)
    last = None
    for i in range(len(sl)):
        if full[i]:
            same[i] = last is not None and np.array_equal(sl[i], sl[last])
            last = i
    return ListRows(tau, sl, full, same, drop_partners(horses), rate)


def merge_legend_with_tv(ren_lr: ListRows, tv_lr: ListRows, horses) -> tuple[ListRows, dict]:
    """Non-redundant merge of AVV render legend ``ren_lr`` with TV running-order bar ``tv_lr``:
    - Disc-era (empty ``ren_lr``): use all of ``tv_lr``.
    - Pre-render window (``tau < ren_lr.tau.min() - 0.5``): always prepend ``tv_lr`` rows.
    - Overlap window: if TV vs render agreement < ``CORRUPT_AGREE_THR`` on >= ``CORRUPT_MIN_ROWS`` rows, replace the
      overlapping corrupt render legend rows with ``tv_lr`` (keeping post-TV-bar finish render rows); otherwise keep
      ``ren_lr`` alone on the overlap so delayed copies are never double-counted.
    Returns ``(merged_ListRows, info_dict)``.
    """
    if not len(tv_lr.tau):
        return ren_lr, dict(mode="render_only", tv_used=0, agree=np.nan)
    if not len(ren_lr.tau):
        return tv_lr, dict(mode="tv_only_disc", tv_used=len(tv_lr.tau), agree=np.nan)

    agree, n_ovl = pairwise_agreement(tv_lr, ren_lr)
    ren_rate = ren_lr.rate if ren_lr.rate is not None else np.full(len(ren_lr.tau), LIST_RATE, float)
    tv_rate = tv_lr.rate if tv_lr.rate is not None else np.full(len(tv_lr.tau), TV_ROW_RATE, float)

    if n_ovl >= CORRUPT_MIN_ROWS and agree < CORRUPT_AGREE_THR:
        # Render legend diverged sharply from TV bar: trust TV bar over its span, keep render legend after TV ends
        tv_end = float(tv_lr.tau.max()) + 1.0
        post = ren_lr.tau > tv_end
        ren_post = ListRows(ren_lr.tau[post], ren_lr.slots[post], ren_lr.full[post], ren_lr.same[post],
                            ren_lr.partner, ren_rate[post])
        merged = _concat_list_rows([tv_lr, ren_post], horses)
        return merged, dict(mode="tv_replaces_corrupt_render", tv_used=len(tv_lr.tau), agree=round(agree, 4))

    # Normal silk race: prepend pre-render TV bar rows only (no double-counting on overlap)
    pre_m = tv_lr.tau < float(ren_lr.tau.min()) - 0.5
    if not pre_m.any():
        return ren_lr, dict(mode="render_only", tv_used=0, agree=round(agree, 4))
    tv_pre = ListRows(tv_lr.tau[pre_m], tv_lr.slots[pre_m], tv_lr.full[pre_m], tv_lr.same[pre_m],
                      tv_lr.partner, tv_rate[pre_m])
    ren_copy = ListRows(ren_lr.tau, ren_lr.slots, ren_lr.full, ren_lr.same, ren_lr.partner, ren_rate)
    merged = _concat_list_rows([tv_pre, ren_copy], horses)
    return merged, dict(mode="tv_prerender_plus_render", tv_used=int(pre_m.sum()), agree=round(agree, 4))


def load_tv_sideon_orders(race_key: str, horses, facts_root: Path | None = None, keep_fn=None) -> dict:
    """Load shot-pooled high-confidence TV side-on pairwise order facts (one fact per unordered pair per shot, using
    the peak-confidence frame in that shot, calibrated against s_feeds2 out-of-sample EVAL concordance).
    Returns dict with arrays ``tau, a, b, eps, weight`` (runner column indices); empty arrays if unavailable."""
    empty = dict(tau=np.zeros(0), a=np.zeros(0, int), b=np.zeros(0, int), eps=np.zeros(0), weight=np.zeros(0))
    if facts_root is None:
        facts_root = Path("data_cache/s_feeds2/v1/facts/full")
    fp = Path(facts_root) / f"{race_key}.parquet"
    if not fp.exists():
        return empty
    import polars as pl

    df = pl.read_parquet(fp)
    if df.is_empty():
        return empty
    col = {int(h): c for c, h in enumerate(horses)}
    # Calibrated per-bin error rate from s_feeds2 EVAL (40 races):
    #   conf >= 0.90: 1.000 (0/141 units across 29 races, 95% ub 2.1%) -> eps = 0.04 (p_max = 0.98)
    # Only emit the clean >= 0.90 bin (lower bins carry look-alike silk swaps, e.g. teal #5/#6 on 20240908_ST_9).
    sub = df.filter(pl.col("conf") >= 0.90)
    if sub.is_empty():
        return empty
    # Pool once per (shot, unordered pair): take the frame in that shot with maximum confidence
    best: dict[tuple[int, int, int], tuple[float, float, int, int]] = {}
    for row in sub.select("shot", "t", "a", "b", "conf").iter_rows():
        shot, t, ha, hb, cf = int(row[0]), float(row[1]), int(row[2]), int(row[3]), float(row[4])
        if ha not in col or hb not in col or ha == hb:
            continue
        ca, cb = col[ha], col[hb]
        key = (shot, min(ca, cb), max(ca, cb))
        cur = best.get(key)
        if cur is None or cf > cur[0]:
            best[key] = (cf, t, ca, cb)
    if not best:
        return empty
    taus, aa, bb, epss, wts = [], [], [], [], []
    for cf, t, ca, cb in sorted(best.values(), key=lambda x: x[1]):
        if keep_fn is not None and not bool(keep_fn(np.array([t]))[0]):
            continue
        taus.append(t)
        aa.append(ca)
        bb.append(cb)
        epss.append(0.04 if cf >= 0.90 else 0.10)
        wts.append(1.0)
    if not taus:
        return empty
    return dict(
        tau=np.array(taus, float),
        a=np.array(aa, int),
        b=np.array(bb, int),
        eps=np.array(epss, float),
        weight=np.array(wts, float),
    )
