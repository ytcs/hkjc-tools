"""Label-free detection evidence: segmentation, chunks, horse prior, occluders, visibility, and label terms."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .constants import (
    DT,
    CAM_RESID,
    CAM_SD_L,
    CAM_SD_S,
    CAM_WIN,
    CHUNK,
    CLIP_PX,
    CLIP_SD_S,
    CLIP_W_FRAC,
    CLUTTER,
    CROSS_GAP,
    CROSS_LAT,
    CROSS_S,
    CUT_GAP,
    CUT_JUMP_LAT,
    CUT_JUMP_T,
    DET_RATE,
    DUP_BOX_CONF,
    DUP_BOX_IOU,
    DUP_BOX_LAT,
    DUP_BOX_S,
    DUP_LAT,
    DUP_MAX_OVL,
    DUP_S,
    DUP_SEG_FRAC,
    DUP_SEG_MAX,
    EDGE_PX,
    ENC_LAT,
    ENC_S,
    ENC_T,
    GHOST_CONF,
    GHOST_CORNER_X,
    GHOST_EDGE_LAT,
    GHOST_EDGE_X,
    GHOST_TEXT_SIZE,
    GHOST_TRACK,
    INF,
    LEGEND_BAND,
    LINK_CROSS,
    LINK_TRACK,
    LINK_WEAK,
    P_DET_MAX,
    P_DET_MIN,
    P_DUP,
    P_EDGE,
    P_GHOST,
    P_HORSE0,
    P_LOW_CONF,
    READ_ERR,
    READ_ERR_DROP,
    READ_ERR_TOUCH,
    SD_L,
    SD_L_COMMON,
    SD_S,
    SD_S_COMMON,
    TOUCH_PX,
    VIEW_PX,
    WARP_V_MAX,
    WARP_V_MIN,
    WARP_WIN,
)


def _interp(tg, t):
    x = (np.asarray(t, float) - tg[0]) / DT
    k = np.clip(np.floor(x).astype(int), 0, len(tg) - 2)
    return k, np.clip(x - k, 0.0, 1.0)


@dataclass
class Obs:
    """Point observations of one coordinate for the state step: horse column, time, value, sd."""

    h: np.ndarray
    t: np.ndarray
    y: np.ndarray
    sd: np.ndarray

    @staticmethod
    def cat(parts):
        parts = [p for p in parts if p is not None and len(p.h)]
        if not parts:
            z = np.zeros(0)
            return Obs(z.astype(int), z, z, z)
        return Obs(*(np.concatenate([getattr(p, a) for p in parts]) for a in ("h", "t", "y", "sd")))


@dataclass
class Evidence:
    horses: np.ndarray  # runner numbers (columns)
    fr: np.ndarray  # per detection: render frame
    t: np.ndarray
    s: np.ndarray  # metres run
    lat: np.ndarray
    p_horse: np.ndarray
    seg: np.ndarray  # per detection: segment index
    n_seg: int
    links: np.ndarray  # (L, 3): segment a, segment b, reward
    seg_lo: np.ndarray  # first / last frame of each segment
    seg_hi: np.ndarray
    chunk: np.ndarray  # per detection: chunk index
    ch_seg: np.ndarray  # per chunk
    ch_t: np.ndarray
    ch_s: np.ndarray
    ch_l: np.ndarray
    ch_sds: np.ndarray
    ch_sdl: np.ndarray
    ch_scat: np.ndarray  # within-chunk chi^2 (s and lat) about the chunk's least-squares line in t
    cam: np.ndarray  # per detection: within CAM_WIN of a camera transition
    read_cost: np.ndarray | None = None  # (S, H) disc reads, -2 log likelihood ratio vs a uniform read
    silk_cost: np.ndarray | None = None  # (S, H) -2 x silk LLR
    forbid: np.ndarray | None = None  # (S, H) bool: hard exclusions
    extra: dict = field(default_factory=dict)
    view: dict = field(default_factory=dict)  # per render frame: local (s, lat) -> panel px map, panel, occluders

    @property
    def horse_prior(self):
        return -2.0 * np.log(self.p_horse / P_HORSE0)

    @property
    def clutter(self):
        return CLUTTER - 2.0 * np.log((1.0 - self.p_horse) / (1.0 - P_HORSE0))


def legend_top(cy, panel_h: float) -> float:
    """The silk legend's top row from the detections alone: the start of the largest box-free row interval >= 50 px in
    the panel's lower part (the detector drops boxes in the icon band); 0.8 x the panel height when none."""
    lo, hi = 0.6 * panel_h, 0.97 * panel_h
    cy = np.asarray(cy, float)
    ys = np.sort(np.r_[cy[(cy >= lo) & (cy <= hi)], lo, hi])
    gap = np.diff(ys)
    i = int(np.argmax(gap))
    return float(ys[i]) if gap[i] >= 50 else 0.8 * panel_h


def panel_edge_clipped(rows, panel_w) -> np.ndarray:
    """Per detection (``rows``: [frame, cx, cy, w, h, conf] in panel px): True when the box touches a horizontal panel
    edge (``x1 <= CLIP_PX`` or ``x2 >= panel_w - CLIP_PX``) and is narrower than ``CLIP_W_FRAC`` of that frame's median
    interior box width. Full-width boxes merely grazing the edge are unaffected; truncated/pinned border boxes have
    biased along-track s."""
    rows = np.asarray(rows, float)
    if not len(rows) or panel_w is None or panel_w <= 0:
        return np.zeros(len(rows), bool)
    fr, cx, bw = rows[:, 0].astype(int), rows[:, 1], rows[:, 3]
    touch = (bw > 0) & (((cx - 0.5 * bw) <= CLIP_PX) | ((cx + 0.5 * bw) >= float(panel_w) - CLIP_PX))
    if not touch.any():
        return touch
    o = np.argsort(fr, kind="stable")
    splits = np.r_[0, np.flatnonzero(np.diff(fr[o])) + 1, len(o)]
    ref_w = np.full(len(rows), np.nan)
    for a, b in zip(splits[:-1], splits[1:]):
        idx = o[a:b]
        if not touch[idx].any():
            continue
        interior = idx[~touch[idx] & (bw[idx] > 0)]
        if len(interior):
            ref_w[idx] = float(np.median(bw[interior]))
        else:
            pos = bw[idx][bw[idx] > 0]
            if len(pos):
                ref_w[idx] = float(np.median(pos))
    return touch & np.isfinite(ref_w) & (bw < CLIP_W_FRAC * ref_w)


def occluder_edge(rows, panel_h: float, silk: bool = True):
    """Per detection: (box overlaps an occluder band, box within EDGE_PX of one). Occluders: the disclaimer text band
    at the top and, on the silk render, the list band (from ``legend_top``) at the bottom."""
    from ..video import DISCLAIMER_ROWS

    rows = np.asarray(rows, float)
    top, bot = rows[:, 2] - rows[:, 4] / 2, rows[:, 2] + rows[:, 4] / 2
    over = top < DISCLAIMER_ROWS
    near = top < DISCLAIMER_ROWS + EDGE_PX
    if silk and len(rows):
        lt = legend_top(rows[:, 2], panel_h)
        over |= bot > lt
        near |= bot > lt - EDGE_PX
    return over, near


def p_horse(rows, lat, trk_len, panel_h: float, silk: bool = True, s=None) -> np.ndarray:
    """Per detection (``rows``: [frame, cx, cy, w, h, conf] in panel px): P(the box is a horse). P_GHOST for a
    short-lived (tracklet < GHOST_TRACK) box in an overlay zone: legend icon band or the dark corner beside it below
    GHOST_CONF (silk render), the disclaimer band at glyph size, or the left edge far outside its frame's field; for
    a short-lived duplicate box on the same frame; and for any box wholly inside the list band (silk render: a list
    icon; a horse there is hidden, not boxed). P_DUP for a longer-tracklet same-frame double-box that shares the same
    physical spot or overlaps a higher-confidence box at high IoU and low confidence. P_EDGE for any other box
    overlapping an occluder band (``occluder_edge``); else P_HORSE0."""
    from ..video import DISCLAIMER_ROWS

    rows = np.asarray(rows, float)
    lat = np.asarray(lat, float)
    tl = np.asarray(trk_len)
    zone = np.zeros(len(rows), bool)
    dup = np.zeros(len(rows), bool)
    if len(rows):
        cx, cy, bw, bh, cf = rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4], rows[:, 5]
        size = np.maximum(bw, bh)
        _u, inv = np.unique(rows[:, 0].astype(int), return_inverse=True)
        med = np.bincount(inv, lat) / np.bincount(inv)
        zone |= (cx < GHOST_EDGE_X) & (lat - med[inv] > GHOST_EDGE_LAT)
        zone |= (cy < DISCLAIMER_ROWS) & (size < GHOST_TEXT_SIZE * np.median(size))
        if silk:
            lt = legend_top(cy, panel_h)
            band = cy <= lt + LEGEND_BAND - 4
            zone |= (cf < GHOST_CONF) & (((cy >= lt + 4) & band) | ((cx < GHOST_CORNER_X) & ~band & (cy > lt)))
        if s is not None:
            sa = np.asarray(s, float)
            fr = rows[:, 0].astype(int)
            o = np.argsort(fr, kind="stable")
            splits = np.r_[0, np.flatnonzero(np.diff(fr[o])) + 1, len(o)]
            x0, y0, x1, y1 = cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh
            area = np.maximum(bw * bh, 1e-6)
            for i0, i1 in zip(splits[:-1], splits[1:]):
                if i1 - i0 < 2:
                    continue
                idx = o[i0:i1]
                for p in range(len(idx)):
                    a = int(idx[p])
                    for q in range(p + 1, len(idx)):
                        b = int(idx[q])
                        same_spot = abs(sa[a] - sa[b]) < DUP_BOX_S and abs(lat[a] - lat[b]) < DUP_BOX_LAT
                        if not same_spot:
                            iw = min(x1[a], x1[b]) - max(x0[a], x0[b])
                            ih = min(y1[a], y1[b]) - max(y0[a], y0[b])
                            if iw <= 0.0 or ih <= 0.0:
                                continue
                            inter = iw * ih
                            iou = inter / (area[a] + area[b] - inter)
                            if iou < DUP_BOX_IOU or min(cf[a], cf[b]) >= DUP_BOX_CONF:
                                continue
                        # Pick loser: short tracklet loses to long; within 0.08 conf, shorter tracklet loses; else lower conf
                        if (tl[a] < GHOST_TRACK) != (tl[b] < GHOST_TRACK):
                            loser = a if tl[a] < GHOST_TRACK else b
                        elif abs(cf[a] - cf[b]) < 0.08 and tl[a] != tl[b]:
                            loser = a if tl[a] < tl[b] else b
                        else:
                            loser = a if (cf[a], tl[a]) < (cf[b], tl[b]) else b
                        if tl[loser] < GHOST_TRACK:
                            zone[loser] = True
                        else:
                            dup[loser] = True
    zone &= tl < GHOST_TRACK
    if silk and len(rows):  # a box wholly inside the list band is one of its icons: a horse there is hidden
        zone |= rows[:, 2] - rows[:, 4] / 2 >= legend_top(rows[:, 2], panel_h) + 4
    over, _near = occluder_edge(rows, panel_h, silk) if len(rows) else (zone, zone)
    low_c = (rows[:, 5] < 0.50) if len(rows) else zone
    return np.where(zone, P_GHOST, np.where(dup, P_DUP, np.where(over, P_EDGE, np.where(low_c, P_LOW_CONF, P_HORSE0))))


def warp_in_mask(t, s, members) -> np.ndarray:
    """Per detection: True for unphysical render turn-on sprite warp-in frames (e.g. 40-66 m/s fly-in during the
    first WARP_WIN seconds of the render)."""
    t = np.asarray(t, float)
    s = np.asarray(s, float)
    bad = np.zeros(len(t), bool)
    if not len(t):
        return bad
    t_cut = float(t.min()) + WARP_WIN
    for mem in members:
        m = np.asarray(mem, int)
        if len(m) < 2:
            continue
        m = m[np.argsort(t[m])]
        if t[m[0]] > t_cut:
            continue
        dt = np.diff(t[m])
        ds = np.diff(s[m])
        ok = (dt >= 0.03) & (dt <= 0.35) & (t[m[:-1]] <= t_cut)
        v = np.where(ok, ds / np.where(ok, dt, 1.0), 16.5)
        jumps = np.flatnonzero(ok & ((v > WARP_V_MAX) | (v < WARP_V_MIN)))
        if len(jumps):
            # Drop the leading warp-in prefix up to and including the last unphysical step in the turn-on window
            bad[m[: int(jumps[-1]) + 1]] = True
    return bad


def camera_transitions(pose, frames) -> np.ndarray:
    """Render frames (sorted ``frames``) that start a camera transition: the sequential pose step into them is missing
    or has a residual > CAM_RESID px."""
    idx = np.asarray(pose["idx"])
    e, kinds, res = pose["edges"], pose["kinds"], pose["resid"]
    ok = {}
    for (a, b, _w), k, r in zip(e, kinds, res):
        if k == "seq":
            ok[int(idx[int(b)])] = r <= CAM_RESID
    frames = np.asarray(frames)
    return np.array([f for f in frames[1:] if not ok.get(int(f), False)], int)


def segments(t, s, lat, fr, members, cam_frames, edge=None):
    """Cut tracker tracklets into segments at stitched gaps, lateral jumps, encounters, render camera transitions and
    where a tracklet enters or leaves an occluder's edge (``edge`` per detection), and split overlapping handoff
    duplicates (up to DUP_MAX_OVL frames) into unlinked segments so consecutive tracklets of one horse stay feasible.
    -> (seg per detection, links)."""
    seg = np.full(len(t), -1)
    mem = [np.asarray(m, int)[np.argsort(t[np.asarray(m, int)])] for m in members if len(m)]
    ends = [(t[m[e]], s[m[e]], lat[m[e]], i) for i, m in enumerate(mem) for e in (0, -1)]
    cam = set(int(f) for f in cam_frames)
    pieces, links, piece_trk = [], [], []
    for i, m in enumerate(mem):
        cut = {}  # position in m where a new segment starts -> link reward (None: no link)
        dt, dl = np.diff(t[m]), np.abs(np.diff(lat[m]))
        for j in np.where(dt > CUT_GAP)[0]:
            cut[j + 1] = LINK_TRACK
        for j in np.where((dt <= CUT_JUMP_T) & (dl > CUT_JUMP_LAT))[0]:
            cut[j + 1] = LINK_WEAK
        last_edge_cut = -10
        for j in range(1, len(m)):
            if int(fr[m[j]]) in cam:
                cut[j] = min(cut.get(j, LINK_WEAK), LINK_WEAK)
            elif edge is not None and edge[m[j]] != edge[m[j - 1]]:
                # debounce 1-2 frame jitter across an occluder boundary
                if j - last_edge_cut >= 3:
                    cut[j] = min(cut.get(j, LINK_WEAK), LINK_WEAK)
                    last_edge_cut = j
        for te, se, le, o in ends:
            if o == i or te <= t[m[0]] or te >= t[m[-1]]:
                continue
            j = int(np.searchsorted(t[m], te))
            jj = j if abs(t[m[j]] - te) < abs(t[m[j - 1]] - te) else j - 1
            if abs(t[m[jj]] - te) <= ENC_T and abs(s[m[jj]] - se) < ENC_S and abs(lat[m[jj]] - le) < ENC_LAT:
                cut.setdefault(j, LINK_TRACK)
        bnd = sorted(cut)
        first = len(pieces)
        sp = np.split(m, bnd)
        pieces.extend(sp)
        piece_trk.extend([i] * len(sp))
        links.extend((first + q, first + q + 1, cut[b]) for q, b in enumerate(bnd))
    # Split overlapping handoff duplicates (<= DUP_MAX_OVL frames, within DUP_S / DUP_LAT) off the shorter piece.
    if len(pieces) > 1:
        p_lo = np.array([int(fr[p[0]]) for p in pieces])
        p_hi = np.array([int(fr[p[-1]]) for p in pieces])
        p_fr = [{int(fr[d]): d for d in p} for p in pieces]
        trim_head = {}  # piece idx -> number of leading detections to split off
        trim_tail = {}  # piece idx -> number of trailing detections to split off
        for a in range(len(pieces)):
            for b in range(len(pieces)):
                if a == b or piece_trk[a] == piece_trk[b]:
                    continue
                if not (p_lo[a] < p_lo[b] <= p_hi[a] < p_hi[b]):
                    continue
                ovl_f = [f for f in p_fr[b] if f in p_fr[a]]
                if not (1 <= len(ovl_f) <= DUP_MAX_OVL):
                    continue
                if all(abs(s[p_fr[a][f]] - s[p_fr[b][f]]) <= DUP_S
                       and abs(lat[p_fr[a][f]] - lat[p_fr[b][f]]) <= DUP_LAT for f in ovl_f):
                    # split the overlap off the shorter piece (later piece b on a tie)
                    if len(pieces[a]) < len(pieces[b]):
                        k = int(np.sum(fr[pieces[a]] >= p_lo[b]))
                        if 0 < k < len(pieces[a]):
                            trim_tail[a] = max(trim_tail.get(a, 0), k)
                    else:
                        k = int(np.sum(fr[pieces[b]] <= p_hi[a]))
                        if 0 < k < len(pieces[b]):
                            trim_head[b] = max(trim_head.get(b, 0), k)
        if trim_head or trim_tail:
            extra_pieces = []
            for idx in range(len(pieces)):
                p = pieces[idx]
                h = trim_head.get(idx, 0)
                tl = trim_tail.get(idx, 0)
                if h + tl >= len(p):
                    continue
                if h > 0:
                    extra_pieces.append(p[:h])
                if tl > 0:
                    extra_pieces.append(p[len(p) - tl :])
                if h > 0 or tl > 0:
                    pieces[idx] = p[h : len(p) - tl]
            pieces.extend(extra_pieces)
    for k, p in enumerate(pieces):
        seg[p] = k
    # cross links: the end of one segment continues as the start of another (<= CROSS_GAP s, kinematic match)
    have = {(a, b) for a, b, _ in links}
    st = np.array([[t[p[0]], s[p[0]], lat[p[0]]] for p in pieces])
    for a, p in enumerate(pieces):
        ta, sa, la = t[p[-1]], s[p[-1]], lat[p[-1]]
        k = p[-min(10, len(p)):]
        v = np.polyfit(t[k], s[k], 1)[0] if len(k) >= 3 and np.ptp(t[k]) > 0 else 16.0
        g = st[:, 0] - ta
        cand = np.where((g >= 0) & (g <= CROSS_GAP) & (np.abs(st[:, 1] - (sa + v * g)) < CROSS_S)
                        & (np.abs(st[:, 2] - la) < CROSS_LAT))[0]
        for b in cand:
            if b != a and (a, b) not in have:
                links.append((a, int(b), LINK_CROSS))
    return seg, np.array(links, float).reshape(-1, 3)


def chunks(t, s, lat, seg, cam, clip=None):
    """Per segment, its detections' means per CHUNK s. -> chunk id per detection and the chunk table."""
    key = np.c_[seg, np.floor((t - t.min()) / CHUNK).astype(int)]
    _u, cid = np.unique(key, axis=0, return_inverse=True)
    cid = cid.ravel()
    nc = int(cid.max()) + 1 if len(cid) else 0
    n = np.bincount(cid, minlength=nc).astype(float)
    mt, ms, ml = (np.bincount(cid, x, nc) / n for x in (t, s, lat))
    clipf = np.bincount(cid, np.asarray(clip, float), nc) / n if clip is not None else np.zeros(nc)
    # within-chunk scatter: squared residuals about the chunk's least-squares line in t (the horse's own motion is
    # not scatter), per coordinate over its row variance; a chunk of < 3 rows has none
    dt = t - mt[cid]
    stt = np.bincount(cid, dt * dt, nc)
    scat = np.zeros(nc)
    sd_s_var = SD_S**2 + (clipf * CLIP_SD_S) ** 2
    for x, mx, var in ((s, ms, sd_s_var), (lat, ml, SD_L**2)):
        dx = x - mx[cid]
        sxx, stx = np.bincount(cid, dx * dx, nc), np.bincount(cid, dt * dx, nc)
        ssr = sxx - np.divide(stx * stx, stt, out=np.zeros(nc), where=stt > 0)
        scat += np.maximum(ssr, 0.0) / var
    scat[n < 3] = 0.0
    camc = np.bincount(cid, cam.astype(float), nc) > 0
    sds = np.sqrt(SD_S**2 / n + SD_S_COMMON**2 + np.where(camc, CAM_SD_S**2, 0.0) + (clipf * CLIP_SD_S) ** 2)
    sdl = np.sqrt(SD_L**2 / n + SD_L_COMMON**2 + np.where(camc, CAM_SD_L**2, 0.0))
    chs = np.zeros(nc, int)
    chs[cid] = seg
    return cid, dict(ch_seg=chs, ch_t=mt, ch_s=ms, ch_l=ml, ch_sds=sds, ch_sdl=sdl, ch_scat=scat)


def read_costs(seg, n_seg, horses, nums, touch):
    """(segments x runners) disc-read term: per confident read r on a detection, -2 log P(r | horse) + 2 log(1/N),
    error READ_ERR (READ_ERR_TOUCH where another disc is within TOUCH_PX), READ_ERR_DROP between a number and its
    dropped-digit partner (1 <-> 11)."""
    H = len(horses)
    out = np.zeros((n_seg, H))
    j = np.flatnonzero(nums > 0)
    if not len(j):
        return out
    err = np.where(touch[j], READ_ERR_TOUCH, READ_ERR)
    for c, h in enumerate(horses):
        r = nums[j]
        drop = np.array([str(h) != str(x) and (str(h) in str(x) or str(x) in str(h)) for x in r])
        p = np.where(r == h, 1.0 - err, np.where(drop, READ_ERR_DROP, err / max(H - 1, 1)))
        np.add.at(out[:, c], seg[j], -2.0 * np.log(p * H))
    return out


def silk_costs(seg, n_seg, horses, feat, proto_no, proto):
    """(segments x runners) -2 x the silk log-likelihood ratio of each segment's mean render signature against each
    runner's mapped official prototype (``silkmap``), segments with >= 10 silk features."""
    from ..silkmap import SILK_LLR_A, SILK_LLR_B, SILK_LLR_CLIP, SILK_MAP, collapse

    Bm = np.asarray(SILK_MAP)
    q = {}
    for h, p in zip(proto_no, proto):
        v = np.clip(np.r_[collapse(np.asarray(p, float)), 1.0] @ Bm, 1e-9, None)
        q[int(h)] = v / v.sum()
    out = np.zeros((n_seg, len(horses)))
    F = np.asarray(feat, float)
    ok = F.sum(1) > 0
    for k in range(n_seg):
        f = F[(seg == k) & ok]
        if len(f) < 10:
            continue
        sig = collapse((f / f.sum(1, keepdims=True)).mean(0))
        for c, h in enumerate(horses):
            if int(h) in q:
                tv = 0.5 * np.abs(q[int(h)] - sig).sum()
                out[k, c] = -2.0 * np.clip(SILK_LLR_A + SILK_LLR_B * tv, -SILK_LLR_CLIP, SILK_LLR_CLIP)
    return out


def view_maps(rows, t, s, lat, ph, panel_h, panel_w, silk_style, bend=None, clip=None):
    """Per render frame with detections: a local affine map (s, lat) -> panel (cx, cy) fitted to the frame's horse
    boxes (P(horse) >= 0.5, preferring unclipped interior boxes; >= 4 of them, else the nearest frame's map), the
    frame's box count, and the visible panel rows (below the disclaimer text, above the list band on the silk render)."""
    from ..video import DISCLAIMER_ROWS

    fr = rows[:, 0].astype(int)
    F, inv = np.unique(fr, return_inverse=True)
    A = np.full((len(F), 3, 2), np.nan)
    good = ph >= 0.5
    fit = good & (~np.asarray(clip, bool)) if clip is not None else good
    for i in range(len(F)):
        j = np.flatnonzero((inv == i) & fit)
        if len(j) < 4:
            j = np.flatnonzero((inv == i) & good)
        if len(j) < 4:
            continue
        M = np.c_[s[j] - s[j].mean(), lat[j] - lat[j].mean(), np.ones(len(j))]
        if np.linalg.matrix_rank(M) < 3 or np.ptp(s[j]) < 2.0 or np.ptp(lat[j]) < 0.5:
            continue
        sol, *_ = np.linalg.lstsq(M, rows[j, 1:3], rcond=None)
        A[i] = sol
        A[i, 2] -= s[j].mean() * sol[0] + lat[j].mean() * sol[1]  # absolute origin
    ok = np.flatnonzero(np.isfinite(A[:, 0, 0]))
    if len(ok):
        near = ok[np.clip(np.searchsorted(ok, np.arange(len(F))), 0, len(ok) - 1)]
        prev = ok[np.clip(np.searchsorted(ok, np.arange(len(F))) - 1, 0, len(ok) - 1)]
        pick = np.where(np.abs(prev - np.arange(len(F))) < np.abs(near - np.arange(len(F))), prev, near)
        A = A[pick]
    tf = np.bincount(inv, t) / np.bincount(inv)
    y_lo = float(DISCLAIMER_ROWS)
    y_hi = legend_top(rows[:, 2], panel_h) if silk_style else float(panel_h)
    on_bend = np.zeros(len(F), bool)
    if bend is not None:
        on_bend = np.bincount(inv, np.asarray(bend, float), len(F)) / np.bincount(inv, minlength=len(F)) > 0.5
    style = "silk" if silk_style else "disc"
    cap = np.where(on_bend, P_DET_MAX[(style, True)], P_DET_MAX[(style, False)])
    return dict(frames=F, t=tf, A=A if len(ok) else None, n=np.bincount(inv, good.astype(float), len(F)),
                x=(0.0, float(panel_w)), y=(y_lo, y_hi), cap=cap)


def in_view(ev: Evidence, S, L, sdS, sdL, tg):
    """(H, F) P(horse h's position projects into the visible panel at frame f), from its posterior mean and sd."""
    V = ev.view
    if not V or V["A"] is None:
        return np.zeros((S.shape[0], 0))
    k, w = _interp(tg, V["t"])
    from .. import nbk

    (x0, x1), (y0, y1) = V["x"], V["y"]
    return nbk.view(np.asarray(S, float), np.asarray(L, float), np.asarray(sdS, float), np.asarray(sdL, float), k, w,
                    V["A"], float(x0), float(x1), float(y0), float(y1), VIEW_PX)


def miss_terms(ev: Evidence, pin, seg_lab):
    """Detection terms per (horse, frame): with p_f the frame's detection probability (its horse-box count over the
    horses projected in view, smoothed, in [P_DET_MIN, the render style's recall ceiling, lower on bends]), a horse
    labelled in the frame costs -2 log p_f and
    an unlabelled one -2 log(1 - p_f) times P(in view). -> (J term, p_f, per (H, F) cost if unlabelled, if labelled)."""
    V = ev.view
    if not pin.shape[1]:
        return 0.0, None, None, None
    p = np.clip((V["n"] + 1.0) / (pin.sum(0) + 2.0), P_DET_MIN, V["cap"])
    c_un = DET_RATE * pin * (-2.0 * np.log(1.0 - p))[None, :]
    c_lab = np.broadcast_to(DET_RATE * (-2.0 * np.log(p))[None, :], pin.shape)
    labd = np.zeros(pin.shape, bool)
    fi = _view_frame_idx(ev)
    lab = seg_lab[ev.seg]
    m = lab >= 0
    labd[lab[m], fi[m]] = True
    return float(np.where(labd, c_lab, c_un).sum()), p, c_un, c_lab


def _view_frame_idx(ev: Evidence) -> np.ndarray:
    """Cached searchsorted(ev.view['frames'], ev.fr), keyed by view frames array identity."""
    frames = ev.view["frames"]
    cached = ev.__dict__.get("_view_fi")
    if cached is None or cached[0] is not frames or cached[1] is not ev.fr:
        cached = (frames, ev.fr, np.searchsorted(frames, ev.fr))
        ev._view_fi = cached
    return cached[2]


def build_evidence(horses, T, members, pose, panel_h, silk_style, nums=None, silk=None, panel_w=None, bend=None,
                   s_shift=None):
    """Label-free evidence from observe's tracks (``T``: rows, t, d->s supplied as T['s'], lat), the tracker's
    tracklets, the pose graph, disc reads and silk features."""
    t, s, lat = np.asarray(T["t"], float), np.asarray(T["s"], float), np.asarray(T["lat"], float)
    rows = np.asarray(T["rows"], float)
    fr = rows[:, 0].astype(int)
    trk_len = np.zeros(len(t), int)
    for m in members:
        trk_len[np.asarray(m, int)] = len(m)
    ph = p_horse(rows, lat, trk_len, panel_h, silk_style, s=s)
    warp = warp_in_mask(t, s, members)
    if warp.any():
        ph = np.where(warp, P_GHOST, ph)
        members = [np.asarray(m, int)[~warp[np.asarray(m, int)]] for m in members]
        members = [m for m in members if len(m)]
    camf = camera_transitions(pose, np.unique(fr))
    _over, near = occluder_edge(rows, panel_h, silk_style)
    seg, links = segments(t, s, lat, fr, members, camf, near)
    lone = seg < 0  # detections in no tracklet: one segment each
    seg[lone] = seg.max() + 1 + np.arange(lone.sum())
    n_seg = int(seg.max()) + 1
    # Propagate duplicate suppression to short segments where >= DUP_SEG_FRAC of frames are duplicates
    if n_seg:
        seg_n = np.bincount(seg, minlength=n_seg)
        seg_dup = np.bincount(seg, (ph <= P_DUP).astype(float), minlength=n_seg)
        dup_seg = (seg_n <= DUP_SEG_MAX) & (seg_dup >= DUP_SEG_FRAC * np.maximum(seg_n, 1))
        if dup_seg.any():
            ph = np.where(dup_seg[seg], np.minimum(ph, P_DUP), ph)
    tcam = np.sort(np.unique(t[np.isin(fr, camf)]))
    if len(tcam):
        i = np.clip(np.searchsorted(tcam, t), 1, len(tcam)) - 1
        near = np.minimum(np.abs(t - tcam[i]), np.abs(t - tcam[np.minimum(i + 1, len(tcam) - 1)]))
        cam = near <= CAM_WIN
    else:
        cam = np.zeros(len(t), bool)
    if s_shift is not None:  # the final product's metric bias moves render s after the (label-free) segmentation
        s = s + s_shift(s)
    clip = panel_edge_clipped(rows, panel_w)
    cid, ch = chunks(t, s, lat, seg, cam, clip=clip)
    lo = np.full(n_seg, np.iinfo(np.int64).max)
    hi = np.full(n_seg, -1)
    np.minimum.at(lo, seg, fr)
    np.maximum.at(hi, seg, fr)
    ev = Evidence(np.asarray(horses, int), fr, t, s, lat, ph, seg, n_seg, links, lo, hi, cid, **ch, cam=cam)
    ev.view = view_maps(rows, t, s, lat, ph, panel_h, panel_w, silk_style, bend, clip=clip)
    H = len(horses)
    ev.read_cost = np.zeros((n_seg, H))
    if nums is not None:
        cx, cy = rows[:, 1], rows[:, 2]
        touch = np.zeros(len(t), bool)
        o = np.argsort(fr, kind="stable")
        b = np.r_[0, np.flatnonzero(np.diff(fr[o])) + 1, len(o)]
        for a, e in zip(b[:-1], b[1:]):
            j = o[a:e]
            if len(j) > 1:
                dd = np.hypot(cx[j][:, None] - cx[j][None, :], cy[j][:, None] - cy[j][None, :])
                np.fill_diagonal(dd, np.inf)
                touch[j] = dd.min(1) < TOUCH_PX
        ev.read_cost = read_costs(seg, n_seg, ev.horses, np.asarray(nums), touch)
    ev.silk_cost = np.zeros((n_seg, H)) if silk is None else silk_costs(seg, n_seg, ev.horses, *silk)
    ev.forbid = np.zeros((n_seg, H), bool)
    return ev




def chunk_obs(ev: Evidence, seg_lab, s_shift=None):
    """Observations of the labelled segments' chunks: (Obs s, Obs lat)."""
    h = seg_lab[ev.ch_seg]
    m = h >= 0
    s = ev.ch_s[m] if s_shift is None else ev.ch_s[m] + s_shift(ev.ch_s[m])
    return (Obs(h[m], ev.ch_t[m], s, ev.ch_sds[m]), Obs(h[m], ev.ch_t[m], ev.ch_l[m], ev.ch_sdl[m]))


def has_clash(ev: Evidence, seg_lab) -> bool:
    """True if any horse holds two segments whose frame spans [seg_lo, seg_hi] overlap."""
    lab = np.asarray(seg_lab)
    on = np.flatnonzero(lab >= 0)
    if len(on) < 2:
        return False
    lo, hi = ev.seg_lo, ev.seg_hi
    o = on[np.lexsort((lo[on], lab[on]))]
    lh = lab[o]
    h_cur = lh[0]
    hi_max = hi[o[0]]
    for idx in range(1, len(o)):
        k = o[idx]
        if lh[idx] != h_cur:
            h_cur = lh[idx]
            hi_max = hi[k]
        else:
            if lo[k] <= hi_max:
                return True
            if hi[k] > hi_max:
                hi_max = hi[k]
    return False


def _repair_exclusivity(ev: Evidence, new: np.ndarray, moved: np.ndarray, nd=None) -> np.ndarray:
    """Ensure ``new`` satisfies per-frame exclusivity (one segment per horse per frame):
    unmoved segments conflicting with moved ones become clutter; if two moved segments of the same
    horse still overlap, keep the longer one (by detection count ``nd``) and drop the shorter."""
    lo, hi = ev.seg_lo, ev.seg_hi
    mv = np.flatnonzero(moved & (new >= 0))
    if not len(mv):
        return new
    # 1. Clear unmoved segments overlapping any moved segment of the same horse
    for h in np.unique(new[mv]):
        m_h = mv[new[mv] == h]
        unm = np.flatnonzero((~moved) & (new == h))
        if len(unm):
            ovl = (lo[unm][:, None] <= hi[m_h][None, :]) & (hi[unm][:, None] >= lo[m_h][None, :])
            new[unm[ovl.any(1)]] = -1
        # 2. If two moved segments for horse h overlap each other, keep the longer one
        if len(m_h) > 1:
            o = m_h[np.argsort(lo[m_h], kind="stable")]
            if np.any(lo[o[1:]] <= np.maximum.accumulate(hi[o[:-1]])):
                if nd is None:
                    nd = np.bincount(ev.seg, minlength=ev.n_seg)
                kept = []
                for k in m_h[np.argsort(-nd[m_h], kind="stable")]:
                    if any(lo[k] <= hi[q] and lo[q] <= hi[k] for q in kept):
                        new[k] = -1
                    else:
                        kept.append(k)
    return new


def label_terms(ev: Evidence, seg_lab):
    """J's label terms: per detection the horse prior or the clutter cost, the within-chunk scatter of labelled
    chunks, broken links, reads, silk, hard exclusions and per-frame exclusivity."""
    lab_det = seg_lab[ev.seg]
    on = lab_det >= 0
    J = float(ev.horse_prior[on].sum() + ev.clutter[~on].sum())
    J += float(ev.ch_scat[seg_lab[ev.ch_seg] >= 0].sum())
    if len(ev.links):
        a, b, wl = ev.links[:, 0].astype(int), ev.links[:, 1].astype(int), ev.links[:, 2]
        J += float(wl[(seg_lab[a] != seg_lab[b]) | (seg_lab[a] < 0)].sum())
    k = np.flatnonzero(seg_lab >= 0)
    J += float(ev.read_cost[k, seg_lab[k]].sum() + ev.silk_cost[k, seg_lab[k]].sum())
    if ev.forbid[k, seg_lab[k]].any() or has_clash(ev, seg_lab):
        J += INF
    return J




def segment_base(ev: Evidence):
    """(segments,) label-independent part of a labelled segment's cost relative to clutter: horse prior minus
    clutter over its detections, plus its chunks' within-chunk scatter (cached by ch_scat identity)."""
    cached = ev.__dict__.get("_seg_base")
    if cached is not None and cached[0] is ev.ch_scat:
        return cached[1]
    b = np.bincount(ev.seg, ev.horse_prior - ev.clutter, ev.n_seg) + np.bincount(ev.ch_seg, ev.ch_scat, ev.n_seg)
    ev._seg_base = (ev.ch_scat, b)
    return b


def mean_scatter(ev: Evidence) -> np.ndarray:
    """Per chunk: the squared residuals of its rows about the chunk's mean, per coordinate over its row variance (the
    companion solve's scatter rule)."""
    nc = len(ev.ch_seg)
    c = ev.chunk
    return np.bincount(c, (ev.s - ev.ch_s[c]) ** 2 / SD_S**2 + (ev.lat - ev.ch_l[c]) ** 2 / SD_L**2, nc)


