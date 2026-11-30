"""Race film (left half of the aerial replay, frame-synchronised with the render): leader crossings of
the REAL painted distance markers.

The aerial replay is a split screen: the live race film on the left (with the broadcast race clock,
the same time base as ours) and the AVV render on the right, on the same frames. In the final
straight the film is a front-on camera that sees each painted marker (400m/300m/200m/150m/100m/50m)
as a long near-horizontal paint stripe sweeping UP the image as the camera moves.

Per sampled frame (final ~26 s): paint = brighter + less saturated than the local grass; all long
near-horizontal Hough segments; horses from the COCO detector; the leader = the box lowest in the
image (closest to the front-on camera). Lines are TRACKED across frames and a track counts as a
marker only if it sweeps up the image (>= SWEEP_PX): static stripes and the side-on camera's
running rail do not sweep. A camera CUT (thumbnail difference > CUT_DIFF) ends every track; a
pan/dissolve to the side-on camera does not fire it, so the sweep test is what rejects side-on
views, where "lowest box" is not the leader. Crossing = the leader's hooves passing the line.
Which marker: the render HUD odometer at that frame, at the marker or up to 40 m behind it (the
render lags reality); then speed consistency between successive markers.

These are REAL-VIDEO observations (no official data)."""

from __future__ import annotations

import contextlib
import os

import numpy as np

MARKERS = np.array([400, 300, 200, 150, 100, 50])
FILM_BOX = (270, 810, 0, 960)  # y0, y1, x0, x1 of the race film in the 1080p aerial replay
SWEEP_PX = 80.0  # a marker line moves at least this far up the image while tracked
CUT_DIFF = 40.0  # mean |diff| of 96x54 grey thumbnails between sampled frames: a camera cut


def paint_lines(film, *, min_len=300):
    """Near-horizontal painted line segments on the turf -> [(yc, x1, y1, x2, y2)], one per stripe
    (yc = y at the image centre column), longest first."""
    import cv2

    # Rows < 200 are zeroed out; cropping at 180 preserves the full (41, 41) blur support for rows >= 200.
    y_crop = 180
    hsv = cv2.cvtColor(film[y_crop:], cv2.COLOR_BGR2HSV)
    h, s, v = [hsv[..., i].astype(np.float32) for i in range(3)]
    grass = (h > 30) & (h < 90)
    sub = ((v - cv2.blur(v, (41, 41)) > 14) & (cv2.blur(s, (41, 41)) - s > 12) & grass).astype(np.uint8)
    paint = np.zeros(film.shape[:2], np.uint8)
    paint[200:] = sub[200 - y_crop :]
    lines = cv2.HoughLinesP(paint * 255, 1, np.pi / 360, 120, minLineLength=min_len, maxLineGap=25)
    if lines is None:
        return []
    xc = film.shape[1] / 2
    segs = []
    for x1, y1, x2, y2 in lines[:, 0]:
        if abs(y2 - y1) > 0.25 * abs(x2 - x1):
            continue
        yc = y1 + (y2 - y1) * (xc - x1) / max(x2 - x1, 1)
        segs.append((np.hypot(x2 - x1, y2 - y1), yc, x1, y1, x2, y2))
    segs.sort(key=lambda q: -q[0])
    out = []
    for _ln, yc, *xy in segs:
        if all(abs(yc - o[0]) > 12 for o in out):
            out.append((yc, *xy))
    return out


OV_MODEL = "models/coco_yolov8x_544x960_openvino_model"


_DETECTOR_CACHE = None


def _detector():
    """-> (model, predict kwargs): torch on CPU (the exact references) unless ``HKJC_FILM_DEVICE``
    (else ``HKJC_DEVICE``) is ``intel:<device>`` (``_openvino_fp32``). Cached in-process."""
    global _DETECTOR_CACHE
    from ultralytics import YOLO

    dev = os.environ.get("HKJC_FILM_DEVICE") or os.environ.get("HKJC_DEVICE", "cpu")
    if _DETECTOR_CACHE is not None and _DETECTOR_CACHE[0] == dev:
        return _DETECTOR_CACHE[1]
    val = _openvino_fp32(dev) if dev.startswith("intel:") else (
        YOLO("models/coco_yolov8x.pt"), dict(imgsz=960, device=dev if dev != "cpu" else None)
    )
    _DETECTOR_CACHE = (dev, val)
    return val


def _openvino_fp32(dev):
    """OpenVINO export compiled at FP32 on ``dev`` (FP16 can miss marker crossings). Raises if unavailable."""
    import openvino as ov
    from ultralytics import YOLO

    name = dev.split(":", 1)[1].upper()
    if name not in ov.Core().available_devices:
        raise RuntimeError(f"{dev}: OpenVINO device {name} not available")
    if not os.path.exists(OV_MODEL):
        raise FileNotFoundError(f"{OV_MODEL} (OpenVINO export of models/coco_yolov8x.pt, imgsz 544x960)")
    model, kw = YOLO(OV_MODEL, task="detect"), dict(imgsz=(544, 960), device=dev)
    with fp32_compile():  # ultralytics compiles at predictor setup (first predict)
        model.predict(np.zeros((1080, 1920, 3), np.uint8), verbose=False, **kw)
    got = model.predictor.model.ov_compiled_model.get_property("INFERENCE_PRECISION_HINT")
    if got != ov.Type.f32:
        raise RuntimeError(f"{dev}: compiled at {got}, not f32")
    return model, kw


@contextlib.contextmanager
def fp32_compile():
    """OpenVINO models compiled inside run at FP32 inference precision."""
    import openvino as ov

    base = ov.Core.compile_model

    def compile_model(self, model, device_name=None, config=None, **kw):
        config = {**(config or {}), "INFERENCE_PRECISION_HINT": ov.Type.f32}
        return base(self, model, device_name=device_name, config=config, **kw)

    ov.Core.compile_model = compile_model
    try:
        yield
    finally:
        ov.Core.compile_model = base


def scan(video, f_start, f_stop, odo_at, *, step=2):
    """-> per sampled frame dict(f, diff, lines, lead): diff = thumbnail change vs the previous
    sample (camera cuts), lead = (hoof_y, cx) of the lowest horse, filled by ``fill_leads``."""
    import cv2

    out, prev = [], None
    for i, film in _film_frames(video, f_start, f_stop, step):
        th = cv2.resize(cv2.cvtColor(film, cv2.COLOR_BGR2GRAY), (96, 54)).astype(np.float32)
        diff = float(np.abs(th - prev).mean()) if prev is not None else 0.0
        prev = th
        out.append(dict(f=i, diff=diff, lines=paint_lines(film), lead=None))
    model, kw = None, None

    def lead_of(film):
        nonlocal model, kw
        if model is None:
            model, kw = _detector()
        b = model.predict(film, conf=0.35, classes=[17], verbose=False, **kw)[0].boxes.xyxy.cpu().numpy()
        j = int(np.argmax(b[:, 3])) if len(b) else -1
        return (float(b[j, 3]), float((b[j, 0] + b[j, 2]) / 2)) if j >= 0 else None

    def frames(need):
        return _film_frames(video, min(need), max(need), step, keep=need)

    return fill_leads(out, frames, lead_of, odo_at)


def fill_leads(rows, frames, lead_of, odo_at):
    """Leads of the rows ``crossings_from_rows`` reads: frames of sweeping line tracks, each track
    only up to the crossing it takes (``_taken_crossing``); other rows keep lead None.
    ``frames(need)`` yields (frame, film) for the needed frames in order; ``lead_of(film)``."""
    on_row: dict = {}  # row -> [(track, line)]
    for t, tr in enumerate(line_tracks(rows)):
        for k, ln in tr:
            on_row.setdefault(k, []).append((t, ln))
    if not on_row:
        return rows
    need = {rows[k]["f"]: k for k in on_row}
    last, closed = {}, set()
    for i, film in frames(need):
        live = [(t, ln) for t, ln in on_row[need[i]] if t not in closed]
        if not live:
            continue
        lead = rows[need[i]]["lead"] = lead_of(film)
        if lead is None:
            continue
        for t, ln in live:
            cur = (i, _below_line(lead, ln))
            if t in last and _taken_crossing(last[t], cur, odo_at) is not None:
                closed.add(t)
            last[t] = cur
    return rows


def _below_line(lead, line):
    """Leader hoof y minus the marker line's y at the leader's x (< 0: not yet across)."""
    hy, cx = lead
    _yc, x1, y1, x2, y2 = line
    return hy - (y1 + (y2 - y1) * (cx - x1) / max(x2 - x1, 1))


def _taken_crossing(a, b, odo_at):
    """Crossing frame between successive (frame, below-line) samples of one track, if it is the one
    the track is read at (bracketed within 6 frames, odometer readable there); else None."""
    (fa, da), (fb, db) = a, b
    if not (da < 0 <= db and fb - fa <= 6):
        return None
    fc = fa + (0 - da) / (db - da) * (fb - fa)
    return fc if np.isfinite(odo_at(fc)) else None


def _film_frames(video, f_start, f_stop, step, keep=None):
    """Yield (frame index, race-film crop) for every ``step``-th frame from ``f_start`` (only indices
    in ``keep`` when given)."""
    import av

    from .video import decode_from

    y0, y1, x0, x1 = FILM_BOX
    first = f_start if keep is None else max(f_start, min(keep))
    with av.open(str(video)) as c:
        c.streams.video[0].thread_type = "AUTO"
        for i, fr in decode_from(c, first):
            if i > f_stop:
                break
            if i < f_start or (i - f_start) % step or (keep is not None and i not in keep):
                continue
            yield i, fr.to_ndarray(format="bgr24")[y0:y1, x0:x1]


def line_tracks(rows, *, max_gap=3, up_max=60.0, down_max=6.0):
    """Link lines across sampled frames (a marker moves UP: yc decreases by 0..up_max per sample);
    a cut ends all tracks. -> list of tracks, each a list of (row index, line)."""
    tracks, live = [], []
    for k, r in enumerate(rows):
        if r["diff"] > CUT_DIFF:
            live = []
        used, new = set(), []
        for ln in r["lines"]:
            best = None
            for ti, tr in enumerate(live):
                kl, ll = tr[-1]
                dy = ll[0] - ln[0]  # > 0: moved up
                if ti not in used and -down_max <= dy <= up_max * (k - kl):
                    if best is None or abs(dy) < best[0]:
                        best = (abs(dy), ti)
            if best is not None:
                used.add(best[1])
                live[best[1]].append((k, ln))
            else:
                new.append([(k, ln)])
        tracks += new
        live = [tr for tr in live + new if k + 1 - tr[-1][0] <= max_gap]
    return [tr for tr in tracks if len(tr) >= 4 and tr[0][1][0] - tr[-1][1][0] >= SWEEP_PX]


STRAIGHT_MARGIN = 20.0  # m: a marker counts only this far inside the home straight


def crossings_from_rows(rows, odo_at, f0, fps=25.0, max_marker=None):
    """Leader crossings on sweeping marker tracks -> {marker_m: race-clock s}. ``max_marker``: only
    markers <= this (m) are accepted -- the front-on camera sees the stripes in the HOME STRAIGHT
    only (Happy Valley's 400 m marker lies on the bend)."""
    got = {}
    mks = MARKERS if max_marker is None else MARKERS[MARKERS <= max_marker]
    for tr in line_tracks(rows):
        seq = [(rows[k]["f"], _below_line(rows[k]["lead"], ln)) for k, ln in tr if rows[k]["lead"]]
        for a, b in zip(seq[:-1], seq[1:]):
            fc = _taken_crossing(a, b, odo_at)
            if fc is None:
                continue
            o = odo_at(fc)
            cand = mks[(o - mks >= -5) & (o - mks <= 40)]
            if len(cand):
                mk = int(cand.max())
                if mk not in got:
                    got[mk] = (fc - f0) / fps
            break  # one crossing per marker line
    return _speed_consistent(got)


def crossings(video, hud_rows, t_last, *, span_s=26.0, fps=25.0, max_marker=None):
    """Leader crossings of the painted markers -> {marker_m: race-clock s}. ``hud_rows`` = the HUD
    stage rows (frame, clock, odometer); ``t_last`` = approximate race-clock time of the finish."""
    ok = ~np.isnan(hud_rows[:, 1])
    hf, ho = hud_rows[:, 0], hud_rows[:, 2]
    g = np.isfinite(ho)
    if not ok.any() or not g.any():
        return {}
    f0 = float(np.median(hud_rows[ok, 0] - fps * hud_rows[ok, 1]))
    hf, ho = hf[g], ho[g]

    def odo_at(f):
        k = int(np.argmin(np.abs(hf - f)))
        return ho[k] if abs(hf[k] - f) <= 6 else np.nan

    rows = scan(video, int(f0 + fps * (t_last - span_s)), int(f0 + fps * (t_last + 2)), odo_at)
    return crossings_from_rows(rows, odo_at, f0, fps, max_marker=max_marker)


def _speed_consistent(got, vmin=12.0, vmax=22.0):
    """Drop crossings whose implied speeds to BOTH neighbours are implausible (spurious lines).
    Enforces forward travel order (smaller distance-to-go crossed strictly later in time)."""
    mk = sorted(got, reverse=True)
    keep = dict(got)
    for i, m in enumerate(mk):
        bad = []
        for j in (i - 1, i + 1):
            if 0 <= j < len(mk):
                dm = m - mk[j]  # > 0 when m is earlier (larger d) than mk[j]
                dt = got[mk[j]] - got[m] if dm > 0 else got[m] - got[mk[j]]
                v = abs(dm) / dt if dt > 0 else np.inf
                bad.append(not (vmin <= v <= vmax))
        if bad and all(bad):
            keep.pop(m)
    return keep


FILM_MIN = 3  # crossings needed to anchor the metric on the film (else: the render-paint pin)
FILM_MAX_DELTA = 18.0  # m: larger offsets indicate a marker-index slip (50 m post); reject and fall back to paint pin


def anchor_offset(t, d_lead, film_t, *, win=1.0):
    """Constant metre offset that puts the render leader on the film's marker crossings.

    ``t``/``d_lead``: the render leader's distance-to-go per frame (any metric that is right up to a
    constant, e.g. the odometer ticks with no convention offset); ``film_t`` = {marker_m: race-clock
    s}. Per marker: delta_k = v_k * (t_render(marker) - t_film), v_k = the leader's local speed over
    +-``win`` s. -> (median delta in m, per-marker deltas) or (None, out) with < FILM_MIN crossings
    or |delta| > FILM_MAX_DELTA. d_true = d - delta. With the ticks unpinned, recon - film is one
    flat offset per race through the straight and the line, so a single constant suffices. Used by RaceRun.observe."""
    t, d_lead = np.asarray(t, float), np.minimum.accumulate(np.asarray(d_lead, float))
    out = []
    for mk, tf in film_t.items():
        k = np.where(d_lead <= mk)[0]
        if len(k) == 0 or k[0] == 0:
            continue
        a, b = k[0] - 1, k[0]
        tc = t[a] + (d_lead[a] - mk) / max(d_lead[a] - d_lead[b], 1e-9) * (t[b] - t[a])
        w = (t > tc - win) & (t < tc + win)
        if w.sum() < 3:
            continue
        v = -np.polyfit(t[w], d_lead[w], 1)[0]
        if 10.0 <= v <= 22.0:
            out.append(v * (tc - tf))
    if len(out) < FILM_MIN:
        return None, out
    delta = float(np.median(out))
    if abs(delta) > FILM_MAX_DELTA:
        return None, out
    return delta, out
