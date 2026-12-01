"""Calibrated physics, observation, order, and solver constants for the reconstruction core."""

from __future__ import annotations

import time
from functools import partial

import numpy as np
from scipy.linalg import cho_solve_banded as _cho_solve_banded
from scipy.linalg import cholesky_banded as _cholesky_banded

# Banded factor and solve without the finiteness scan (bands are finite by construction)
cholesky_banded = partial(_cholesky_banded, check_finite=False)
cho_solve_banded = partial(_cho_solve_banded, check_finite=False)

DT = 0.1
# detections
SD_S, SD_L = 0.8, 0.35  # m, render units: per-detection white noise
CHUNK = 0.5  # s: a segment's detections are summarised by their mean per CHUNK
SD_S_COMMON, SD_L_COMMON = 0.25, 0.15  # correlated part of a chunk mean's error (not averaged away)
CLUTTER = 8.5  # -2 log per det; positive above P_EDGE=0.50 (+1.55) and negative at P_DUP=0.15 (-1.92)
P_HORSE0 = 0.97
P_GHOST = 0.01  # P(horse) of a short-lived low-confidence box in an overlay zone (legend band, corner, text, edge)
P_DUP = 0.15  # P(horse) of a long-tracklet same-frame double-box overlapping a higher-confidence box
P_LOW_CONF = 0.70  # P(horse) of an unoccluded low-confidence (conf < 0.50) YOLO detection
GHOST_TRACK, GHOST_CONF, GHOST_TEXT_SIZE = 50, 0.75, 0.70
GHOST_EDGE_X, GHOST_EDGE_LAT, GHOST_CORNER_X = 40.0, 6.0, 60.0
DUP_BOX_S, DUP_BOX_LAT, DUP_BOX_IOU, DUP_BOX_CONF = 0.85, 0.30, 0.38, 0.60
DUP_SEG_MAX, DUP_SEG_FRAC = 30, 0.30  # short segment with >=30% same-spot duplicate frames -> whole segment P_DUP
WARP_WIN, WARP_V_MAX, WARP_V_MIN = 1.2, 26.0, 4.0  # s, m/s, m/s: render turn-on sprite warp-in filter
LEGEND_BAND = 62  # px below the legend top occupied by number boxes and silk icons
# known occluders (the list band at the panel bottom, the disclaimer text at the top): a box overlapping one is a
# horse partly hidden or an icon / glyph; tracker continuity across an occluder's edge is weak
P_EDGE = 0.5  # P(horse) of a box overlapping an occluder band (not otherwise a ghost)
EDGE_PX = 10.0  # px: a box within this of an occluder band is at its edge
# segments
CUT_GAP = 1.0  # s: a stitched gap inside a tracklet
CUT_JUMP_T, CUT_JUMP_LAT = 0.2, 0.6  # s, units: a lateral jump between consecutive detections
ENC_T, ENC_S, ENC_LAT = 0.2, 3.0, 1.5  # another tracklet starts or ends here (s, m, units)
CAM_RESID = 1.5  # px: a sequential pose step with a larger residual (or none) is a render camera transition
CAM_SD_S, CAM_SD_L = 1.0, 0.5  # extra chunk sd within CAM_WIN of a camera transition
CAM_WIN = 0.3  # s
CLIP_PX = 2.0  # px: box touching a horizontal panel edge (x1 <= CLIP_PX or x2 >= panel_w - CLIP_PX)
CLIP_W_FRAC = 0.85  # edge-touching box narrower than CLIP_W_FRAC * frame median width is truncated/pinned by the border
CLIP_SD_S = 2.0  # m: extra along-track chunk sd for panel-edge-clipped boxes (panel border biases/pins s)
DUP_MAX_OVL = 30  # overlapping render frames (<=3 s) at a tracklet handoff that qualify as a duplicate box
DUP_S, DUP_LAT = 1.0, 0.30  # m, render units: box proximity of a handoff duplicate (same horse boxed twice)
LINK_TRACK, LINK_WEAK, LINK_CROSS = 4.0, 1.0, 2.0  # -2 log link rewards: tracker continuity / jump or camera / cross
CROSS_GAP, CROSS_S, CROSS_LAT = 1.0, 3.0, 1.0
# physics prior (3-regime along-track accel sd + standing-start velocity prior)
A_SD_S, A_SD_START, A_SD_SETTLE, T_LAUNCH, T_START = 0.85, 6.0, 2.5, 3.0, 6.0
A_SD_L, VL_SD, L_MIN = 0.25, 2.0, 0.3
S0_SD, V0, V0_SD, V0_START_SD = 100.0, 16.0, 8.0, 0.5  # proper prior at grid start (v0_sd=0.5 for standing gate start)
# running-order list
LAG = 0.3  # s: the list shows the order 0.3 s before its render tick
SIG_AB = 1.0  # m: order noise of two horses abreast
EPS_LIST = 0.02  # iid misread / wrong-slot probability of one statement
LIST_RATE = 0.20  # effective independent sample rate factor (10 Hz -> 2 Hz, matching CHUNK = 0.5 s)
P_FROZEN_IN, P_FROZEN_STAY = 1e-3, 0.995  # per list row
PF0_FROZEN = 0.9  # start solve: P(frozen) of a row inside a held near-cloth read
P_OMIT_IN, P_OMIT_STAY = 1e-4, 0.999  # per list row, per horse
P_WRONG_IN, P_WRONG_STAY = 3e-3, 0.98  # order-wrong chain per adjacent pair fact
# a slot read whose number has a dropped-digit partner (1 <-> 11, 12, ...) is the partner: the list's one-row flickers
P_DROP = 1e-3
P_AHEAD_UNSEEN = 0.25  # start solve: P(an undetected horse is ahead of a detection) before any path exists
MAX_RANK = 8
# detection: frame-level probability that an in-view horse is boxed, from the frame's own count
DET_RATE = 0.20  # effective independent sample rate factor (10 Hz -> 2 Hz, matching CHUNK = 0.5 s)
P_DET_MIN = 0.05
# ceiling of a frame's detection probability: the detector's measured recall of visible horses: silk 0.95,
# 0.86 on bends (small vertical / diagonal avatars), disc 0.985
P_DET_MAX = {("silk", False): 0.95, ("silk", True): 0.86, ("disc", False): 0.985, ("disc", True): 0.985}
VIEW_PX = 5.0  # px: projection uncertainty floor of the in-view test
# disc reads (circle render)
READ_ERR, READ_ERR_TOUCH, READ_ERR_DROP, TOUCH_PX = 0.01, 0.10, 0.25, 50.0
INF = 1e6

# Fault-chain omission margin
OMIT_MARGIN = 2.4  # m: an omitted horse explains an unlisted horse only ahead of the last listed one by > a length

# State solver & posterior variance sampling
SD_EVERY = 10  # grid points between the posterior variances State.sd solves exactly (interpolated between)
EM_ROUNDS = 20  # EM rounds over the fault chains at most; stop when weights change < 1e-3
S_NEWTON_IT = 30  # Newton steps of the joint s mode per EM round at most

# Alternation, MILP & local search
MIN_GAIN = 2.0  # a proposal is kept when it lowers J by more than this (about 1 nat)
INSERT_MIN_T, INSERT_JUMP = 10.0, 2  # s, ranks
MILP_MEMO_MAX = 256
MILP_NODE_LIMIT = 2  # branch-and-bound nodes: HiGHS stops here (deterministic) and returns its incumbent
REFIT_ROUNDS = 30  # alternation proposals (MILP + full state step) per descent at most
DESCENTS = 2  # alternation ends that are polished: the lowest by J
LIST_SPLIT = 7.0  # s: block length of the split-list inits (off the 10 s grid of the legend masking cells)
POLISH_STEPS = 16  # polish full state steps per descent at most
EXACT_TAIL, TAIL_SLACK = 8, 50.0  # a polish round with no predicted gain gives full steps to its best 8 within +50
NEWTON_IT = 10  # one-horse refit: Newton steps at most
LIST_EXACT, LIST_EM = 30.0, 3  # a refit whose frozen-weight list change exceeds this re-estimates the fault weights
REFIT_SWEEPS, SWEEP_IT = 2, 3  # Gauss-Seidel sweeps over a candidate's horses after their first refits, Newton steps
REFIT_TOP, SWEEP_TOP = 200, 60  # polish candidates re-scored by one-horse refits, and top swept
SEG_SLACK = 50.0  # single-segment polish candidates: labels whose unary is at most this above the current one
END_N, END_ROUNDS = 50, 3  # final product end step: init-crossover parts refit per round, rounds at most
END_STEPS, END_P1 = 10, 50  # end step finish: single-segment steps at most; top by Refit.score_p1
POST_K, POST_BAND = 20, 20.0  # alternatives given a full state step for probabilities
T_PROB = 40.0  # probability output temperature (calibrated at 2 Hz objective scale)
POST_PRUNE = 2.0 * T_PROB * np.log(1e4)  # J: closed-form prune threshold (weight < 1e-4)
POST_FULL = 100.0  # J: of the POST_K lowest, only those screened below this get a full state step
ABREAST_S, ABREAST_L, ABREAST_T = 1.5, 3.0, 5.0  # m, units, s: two paths this close for this long run level
EXCH_S, EXCH_L = 6.0, 5.0  # m, units: two paths this close at a cut may exchange labels across it
CHAIN_NEAR, CHAIN_K, CHAIN_DT = 10.0, 8, 1.0  # m, chains, s: chain-move neighbourhood
LONG_N, REL_GATE = 10, 15.0  # detections, m: single-relabel segment size and proximity gate

PART_CPU: dict[str, float] = {}
MILP_STATS: list = []
_MILP_MEMO: dict[bytes, np.ndarray] = {}


def _add_cpu(part: str, t0: float) -> float:
    t1 = time.process_time()
    PART_CPU[part] = PART_CPU.get(part, 0.0) + t1 - t0
    return t1
