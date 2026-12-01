"""Numba kernels for the core's hot loops (cached compilation). Bandwidth-2 lower bands (3 x n: diagonal, first and second subdiagonal) as core uses them."""
import math

import numpy as np
from numba import njit

SQRT1_2 = 1.0 / math.sqrt(2.0)
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


@njit(cache=True)
def band_chol(ab):
    """Lower Cholesky factor of a 3 x n band; returns (factor, ok)."""
    n = ab.shape[1]
    c = np.zeros_like(ab)
    for j in range(n):
        d = ab[0, j]
        if j >= 1:
            d -= c[1, j - 1] * c[1, j - 1]
        if j >= 2:
            d -= c[2, j - 2] * c[2, j - 2]
        if d <= 0.0:
            return c, False
        c[0, j] = math.sqrt(d)
        if j + 1 < n:
            v = ab[1, j]
            if j >= 1:
                v -= c[2, j - 1] * c[1, j - 1]
            c[1, j] = v / c[0, j]
        if j + 2 < n:
            c[2, j] = ab[2, j] / c[0, j]
    return c, True


@njit(cache=True)
def band_solve(c, r):
    n = c.shape[1]
    z = np.empty(n)
    for j in range(n):
        v = r[j]
        if j >= 1:
            v -= c[1, j - 1] * z[j - 1]
        if j >= 2:
            v -= c[2, j - 2] * z[j - 2]
        z[j] = v / c[0, j]
    x = np.empty(n)
    for j in range(n - 1, -1, -1):
        v = z[j]
        if j + 1 < n:
            v -= c[1, j] * x[j + 1]
        if j + 2 < n:
            v -= c[2, j] * x[j + 2]
        x[j] = v / c[0, j]
    return x


@njit(cache=True)
def band_inv_diag(ab):
    """Exact diagonal of A^{-1} for a 3 x n symmetric lower-banded SPD matrix via Takahashi recursion."""
    n = ab.shape[1]
    c, ok = band_chol(ab)
    d = np.empty(n)
    if not ok:
        d[:] = np.nan
        return d
    z1 = np.zeros(n)  # Z_{j, j+1}
    z2 = np.zeros(n)  # Z_{j, j+2}
    for j in range(n - 1, -1, -1):
        c0 = c[0, j]
        inv_c0 = 1.0 / c0
        l1 = c[1, j] * inv_c0 if j + 1 < n else 0.0
        l2 = c[2, j] * inv_c0 if j + 2 < n else 0.0
        v2 = -(l1 * z1[j + 1] + l2 * d[j + 2]) if j + 2 < n else 0.0
        v1 = -(l1 * d[j + 1] + l2 * z1[j + 1]) if j + 1 < n else 0.0
        z2[j] = v2
        z1[j] = v1
        d[j] = inv_c0 * inv_c0 - l1 * v1 - l2 * v2
    return d


@njit(cache=True)
def band_matvec(ab, x):
    n = x.shape[0]
    y = ab[0] * x
    for d in range(1, 3):
        for i in range(d, n):
            y[i] += ab[d, i - d] * x[i - d]
            y[i - d] += ab[d, i - d] * x[i]
    return y


@njit(cache=True)
def add_obs(ab, r, tg0, dt, nt, t, y, sd, sign):
    for i in range(t.shape[0]):
        xx = (t[i] - tg0) / dt
        k = int(math.floor(xx))
        if k < 0:
            k = 0
        if k > nt - 2:
            k = nt - 2
        w = xx - k
        if w < 0.0:
            w = 0.0
        if w > 1.0:
            w = 1.0
        a, b = (1 - w) / sd[i], w / sd[i]
        ab[0, k] += sign * a * a
        ab[0, k + 1] += sign * b * b
        ab[1, k] += sign * a * b
        r[k] += sign * a * y[i] / sd[i]
        r[k + 1] += sign * b * y[i] / sd[i]


@njit(cache=True)
def horse_quick(A, X, ld0, tg0, dt, nt, td, yd, sdd, ta, ya, sda, inf):
    """core.Refit._horse_quick: (dJ_s, s mode)."""
    ab = A.copy()
    r = band_matvec(A, X)
    q0 = 0.0
    for i in range(X.shape[0]):
        q0 += X[i] * r[i]
    dc = 0.0
    if td.shape[0]:
        add_obs(ab, r, tg0, dt, nt, td, yd, sdd, -1.0)
        for i in range(td.shape[0]):
            dc -= (yd[i] / sdd[i]) ** 2
    if ta.shape[0]:
        add_obs(ab, r, tg0, dt, nt, ta, ya, sda, 1.0)
        for i in range(ta.shape[0]):
            dc += (ya[i] / sda[i]) ** 2
    for j in range(ab.shape[1]):
        if ab[0, j] < 1e-12:
            ab[0, j] = 1e-12
    c, ok = band_chol(ab)
    if not ok:
        return inf, X.copy()
    x = band_solve(c, r)
    rx = 0.0
    ld = 0.0
    for i in range(x.shape[0]):
        rx += r[i] * x[i]
        ld += math.log(c[0, i])
    return dc - rx + q0 + 2.0 * ld - ld0, x


@njit(cache=True)
def _quad_band_nb(ab, x):
    n = x.shape[0]
    q = 0.0
    for i in range(n):
        q += ab[0, i] * x[i] * x[i]
    for i in range(n - 1):
        q += 2.0 * ab[1, i] * x[i] * x[i + 1]
    for i in range(n - 2):
        q += 2.0 * ab[2, i] * x[i] * x[i + 2]
    return q


@njit(cache=True)
def horse_newton(ab_base, r_base, tg0, dt, t_obs, y_obs, sd_obs, x0, k, w, sg, xo, wt, eps, sig_ab, n_it):
    """Exact Numba kernel for core.Refit.horse's 1D along-track Newton solve + logdet.
    Returns (J_q = quad + logdet(Hb), x)."""
    n = x0.shape[0]
    m = k.shape[0]
    ab = ab_base.copy()
    r = r_base.copy()
    cst = 0.0
    if t_obs.shape[0]:
        add_obs(ab, r, tg0, dt, n, t_obs, y_obs, sd_obs, 1.0)
        for i in range(t_obs.shape[0]):
            v = y_obs[i] / sd_obs[i]
            cst += v * v

    x = x0.copy()
    d = np.empty(m)
    inv_sig = 1.0 / sig_ab
    inv_sig2 = inv_sig * inv_sig

    # Initial objective
    rx = 0.0
    for i in range(n):
        rx += r[i] * x[i]
    quad = _quad_band_nb(ab, x) - 2.0 * rx + cst
    obj = quad
    for i in range(m):
        ki = k[i]
        wi = w[i]
        di = sg[i] * (x[ki] * (1.0 - wi) + x[ki + 1] * wi - xo[i])
        d[i] = di
        p = (1.0 - eps[i]) * 0.5 * math.erfc(-di * inv_sig * SQRT1_2) + 0.5 * eps[i]
        obj += wt[i] * (-2.0 * math.log(p))

    Hb = ab
    cf = np.zeros_like(ab)
    have_cf = False
    x_try = np.empty(n)
    d_try = np.empty(m)
    g = np.empty(n)

    for _ in range(n_it):
        ax = band_matvec(ab, x)
        for i in range(n):
            g[i] = 2.0 * (ax[i] - r[i])
        Hb = ab.copy()
        for i in range(m):
            u = d[i] * inv_sig
            phi = math.exp(-0.5 * u * u) * INV_SQRT2PI
            ei = eps[i]
            om_e = 1.0 - ei
            p = om_e * 0.5 * math.erfc(-u * SQRT1_2) + 0.5 * ei
            gd = -2.0 * om_e * phi * inv_sig / p
            hd = 2.0 * om_e * phi * u * inv_sig2 / p + 0.5 * gd * gd
            if hd < 0.0:
                hd = 0.0
            ki = k[i]
            wi = w[i]
            om_w = 1.0 - wi
            wti = wt[i]
            gs = wti * gd * sg[i]
            g[ki] += gs * om_w
            g[ki + 1] += gs * wi
            cw = 0.5 * wti * hd
            Hb[0, ki] += cw * om_w * om_w
            Hb[0, ki + 1] += cw * wi * wi
            Hb[1, ki] += cw * wi * om_w
        cf, ok = band_chol(Hb)
        have_cf = ok
        if not ok:
            break
        rhs = np.empty(n)
        for i in range(n):
            rhs[i] = -0.5 * g[i]
        step = band_solve(cf, rhs)
        desc = 0.0
        for i in range(n):
            desc -= g[i] * step[i]
        if desc < 1e-6:
            break
        lam = 1.0
        done = False
        o2 = obj
        q2 = quad
        while lam > 1e-4:
            rx2 = 0.0
            for i in range(n):
                xi = x[i] + lam * step[i]
                x_try[i] = xi
                rx2 += r[i] * xi
            q2 = _quad_band_nb(ab, x_try) - 2.0 * rx2 + cst
            o2 = q2
            for i in range(m):
                ki = k[i]
                wi = w[i]
                di = sg[i] * (x_try[ki] * (1.0 - wi) + x_try[ki + 1] * wi - xo[i])
                d_try[i] = di
                p = (1.0 - eps[i]) * 0.5 * math.erfc(-di * inv_sig * SQRT1_2) + 0.5 * eps[i]
                o2 += wt[i] * (-2.0 * math.log(p))
            if o2 <= obj:
                done = True
                break
            lam *= 0.5
        if not done:
            break
        gain = obj - o2
        for i in range(n):
            x[i] = x_try[i]
        for i in range(m):
            d[i] = d_try[i]
        obj = o2
        quad = q2
        if gain < 1e-4:
            break

    if not have_cf:
        cf, ok = band_chol(Hb)
    ld = 0.0
    for i in range(n):
        ld += math.log(cf[0, i])
    return quad + 2.0 * ld, x


@njit(cache=True)
def lat_solve(ab, r, c0, lb, ub, ld_prior):
    """core.Model.lat_one after its observations are in ab, r: (box-bounded mode, J term)."""
    n = ab.shape[1]
    pen = np.zeros(n)
    tgt = np.zeros(n)
    big = ab[0].max()
    x = np.zeros(n)
    any_pen = False
    for _ in range(8):
        if any_pen:
            abp = ab.copy()
            for j in range(n):
                abp[0, j] += pen[j]
            cf, ok = band_chol(abp)
            x = band_solve(cf, r + pen * tgt)
        else:
            cf, ok = band_chol(ab)
            x = band_solve(cf, r)
        any_v = False
        for j in range(n):
            if pen[j] == 0.0 and (x[j] < lb - 1e-6 or x[j] > ub + 1e-6):
                any_v = True
        if not any_v:
            break
        any_pen = True
        for j in range(n):
            if pen[j] == 0.0 and x[j] < lb - 1e-6:
                pen[j] = 1e4 * big
                tgt[j] = lb
            elif pen[j] == 0.0 and x[j] > ub + 1e-6:
                pen[j] = 1e4 * big
                tgt[j] = ub
    q = 0.0
    for j in range(n):
        q += ab[0, j] * x[j] * x[j]
    for d in range(1, 3):
        for j in range(n - d):
            q += 2.0 * ab[d, j] * x[j] * x[j + d]
    rx = 0.0
    for j in range(n):
        rx += r[j] * x[j]
    if any_pen:
        cf, ok = band_chol(ab)
    ld = 0.0
    for j in range(n):
        ld += math.log(cf[0, j])
    return x, q - 2.0 * rx + c0 + 2.0 * ld - ld_prior


@njit(cache=True)
def hmm_batch(e0, e1, p_in, p_stay):
    """Exact O(C*n) sequential forward-backward for two-state chains (0=ok, 1=fault) starting in state 0.
    e0, e1: (C, n) float64 log emissions -> (log Z (C,), P(state=1) (C, n))."""
    C, n = e0.shape
    lz = np.zeros(C)
    post = np.zeros((C, n))
    if n == 0:
        return lz, post
    t00 = 1.0 - p_in
    t01 = p_in
    t10 = 1.0 - p_stay
    t11 = p_stay
    a0 = np.empty(n)
    a1 = np.empty(n)
    for c in range(C):
        # Forward pass (starting in state 0 at i=0)
        m = e0[c, 0]
        a0[0] = 1.0
        a1[0] = 0.0
        ll = m
        for i in range(1, n):
            v0 = e0[c, i]
            v1 = e1[c, i]
            mi = v0 if v0 >= v1 else v1
            E0 = math.exp(v0 - mi)
            E1 = math.exp(v1 - mi)
            p0 = a0[i - 1]
            p1 = a1[i - 1]
            n0 = (p0 * t00 + p1 * t10) * E0
            n1 = (p0 * t01 + p1 * t11) * E1
            s = n0 + n1
            if s < 1e-300:
                s = 1e-300
            a0[i] = n0 / s
            a1[i] = n1 / s
            ll += mi + math.log(s)
        lz[c] = ll
        # Backward pass (normalised per step so scales cancel in posterior)
        b0 = 1.0
        b1 = 1.0
        w0 = a0[n - 1]
        w1 = a1[n - 1]
        ws = w0 + w1
        post[c, n - 1] = w1 / ws if ws > 1e-300 else 0.0
        for i in range(n - 2, -1, -1):
            v0 = e0[c, i + 1]
            v1 = e1[c, i + 1]
            mi = v0 if v0 >= v1 else v1
            E0 = math.exp(v0 - mi)
            E1 = math.exp(v1 - mi)
            nb0 = t00 * E0 * b0 + t01 * E1 * b1
            nb1 = t10 * E0 * b0 + t11 * E1 * b1
            s = nb0 + nb1
            if s < 1e-300:
                s = 1e-300
            b0 = nb0 / s
            b1 = nb1 / s
            w0 = a0[i] * b0
            w1 = a1[i] * b1
            ws = w0 + w1
            p = w1 / ws if ws > 1e-300 else 0.0
            if p < 0.0:
                p = 0.0
            elif p > 1.0:
                p = 1.0
            post[c, i] = p
    return lz, post


@njit(cache=True)
def hmm_ragged_e1(e1, offs, p_in, p_stay):
    """Variable-length two-state chains with e0 == 0 everywhere, stored flat with CSR offsets ``offs`` (C + 1,).
    Avoids padding short chains to max length. -> (total log Z, P(state=1) per flat element)."""
    C = offs.shape[0] - 1
    N = e1.shape[0]
    post = np.zeros(N)
    total_lz = 0.0
    if C == 0 or N == 0:
        return total_lz, post
    t00 = 1.0 - p_in
    t01 = p_in
    t10 = 1.0 - p_stay
    t11 = p_stay
    max_len = 0
    for c in range(C):
        ln = offs[c + 1] - offs[c]
        if ln > max_len:
            max_len = ln
    a0 = np.empty(max_len)
    a1 = np.empty(max_len)
    for c in range(C):
        s0 = offs[c]
        ln = offs[c + 1] - s0
        if ln <= 0:
            continue
        a0[0] = 1.0
        a1[0] = 0.0
        ll = 0.0
        for i in range(1, ln):
            v1 = e1[s0 + i]
            mi = 0.0 if v1 <= 0.0 else v1
            E0 = math.exp(-mi)
            E1 = math.exp(v1 - mi)
            p0 = a0[i - 1]
            p1 = a1[i - 1]
            n0 = (p0 * t00 + p1 * t10) * E0
            n1 = (p0 * t01 + p1 * t11) * E1
            s = n0 + n1
            if s < 1e-300:
                s = 1e-300
            a0[i] = n0 / s
            a1[i] = n1 / s
            ll += mi + math.log(s)
        total_lz += ll
        b0 = 1.0
        b1 = 1.0
        w0 = a0[ln - 1]
        w1 = a1[ln - 1]
        ws = w0 + w1
        post[s0 + ln - 1] = w1 / ws if ws > 1e-300 else 0.0
        for i in range(ln - 2, -1, -1):
            v1 = e1[s0 + i + 1]
            mi = 0.0 if v1 <= 0.0 else v1
            E0 = math.exp(-mi)
            E1 = math.exp(v1 - mi)
            nb0 = t00 * E0 * b0 + t01 * E1 * b1
            nb1 = t10 * E0 * b0 + t11 * E1 * b1
            s = nb0 + nb1
            if s < 1e-300:
                s = 1e-300
            b0 = nb0 / s
            b1 = nb1 / s
            w0 = a0[i] * b0
            w1 = a1[i] * b1
            ws = w0 + w1
            p = w1 / ws if ws > 1e-300 else 0.0
            if p < 0.0:
                p = 0.0
            elif p > 1.0:
                p = 1.0
            post[s0 + i] = p
    return total_lz, post


@njit(cache=True)
def ndtr(x):
    return 0.5 * math.erfc(-x * SQRT1_2)


@njit(cache=True)
def view(Sr, Lr, sdSr, sdLr, k, w, A, x0, x1, y0, y1, view_px):
    """core.in_view on path rows: (rows, frames) P(in view)."""
    R, F = Sr.shape[0], k.shape[0]
    out = np.empty((R, F))
    for i in range(R):
        for f in range(F):
            kk, ww = k[f], w[f]
            s_ = Sr[i, kk] * (1 - ww) + Sr[i, kk + 1] * ww
            l_ = Lr[i, kk] * (1 - ww) + Lr[i, kk + 1] * ww
            ss = sdSr[i, kk] * (1 - ww) + sdSr[i, kk + 1] * ww
            sl = sdLr[i, kk] * (1 - ww) + sdLr[i, kk + 1] * ww
            cx = s_ * A[f, 0, 0] + l_ * A[f, 1, 0] + A[f, 2, 0]
            cy = s_ * A[f, 0, 1] + l_ * A[f, 1, 1] + A[f, 2, 1]
            ux = math.hypot(ss * A[f, 0, 0], sl * A[f, 1, 0]) + view_px
            uy = math.hypot(ss * A[f, 0, 1], sl * A[f, 1, 1]) + view_px
            out[i, f] = ndtr((cx - x0) / ux) * ndtr((x1 - cx) / ux) * ndtr((cy - y0) / uy) * ndtr((y1 - cy) / uy)
    return out


@njit(cache=True)
def _band_delta_inplace(ab, r, c, z, x, q0, ld0, dc):
    """In-place band Cholesky + solve -> (dJ, ok). Clamps diagonal floor to 1e-12."""
    n = ab.shape[1]
    for j in range(n):
        if ab[0, j] < 1e-12:
            ab[0, j] = 1e-12
    ld = 0.0
    for j in range(n):
        d = ab[0, j]
        if j >= 1:
            d -= c[1, j - 1] * c[1, j - 1]
        if j >= 2:
            d -= c[2, j - 2] * c[2, j - 2]
        if d <= 0.0:
            return 0.0, False
        s = math.sqrt(d)
        c[0, j] = s
        ld += math.log(s)
        if j + 1 < n:
            v = ab[1, j]
            if j >= 1:
                v -= c[2, j - 1] * c[1, j - 1]
            c[1, j] = v / s
        if j + 2 < n:
            c[2, j] = ab[2, j] / s
    for j in range(n):
        v = r[j]
        if j >= 1:
            v -= c[1, j - 1] * z[j - 1]
        if j >= 2:
            v -= c[2, j - 2] * z[j - 2]
        z[j] = v / c[0, j]
    rx = 0.0
    for j in range(n - 1, -1, -1):
        v = z[j]
        if j + 1 < n:
            v -= c[1, j] * x[j + 1]
        if j + 2 < n:
            v -= c[2, j] * x[j + 2]
        xj = v / c[0, j]
        x[j] = xj
        rx += r[j] * xj
    return dc - rx + q0 + 2.0 * ld - ld0, True


@njit(cache=True)
def _add_seg_chunks(ab, r, ch_k, ch_w, ch_y, ch_inv_sd, i0, i1, sign):
    dc = 0.0
    for i in range(i0, i1):
        k = ch_k[i]
        w = ch_w[i]
        inv_sd = ch_inv_sd[i]
        y = ch_y[i]
        a = (1.0 - w) * inv_sd
        b = w * inv_sd
        ab[0, k] += sign * a * a
        ab[0, k + 1] += sign * b * b
        ab[1, k] += sign * a * b
        ys = y * inv_sd
        r[k] += sign * a * ys
        r[k + 1] += sign * b * ys
        dc += sign * ys * ys
    return dc


@njit(cache=True)
def kin_costs_coord(A_all, X_all, ch_offs, ch_k, ch_w, ch_y, ch_inv_sd, seg_lo, seg_hi, lab, forbid, out):
    """Exact O(n) bandwidth-2 block predictive costs for one coordinate, accumulated into ``out`` (S x H).

    By the matrix determinant lemma and Woodbury identity, adding/removing a segment's chunks on the
    bandwidth-2 marginal precision band A_h equals the exact dense block predictive -2 log-likelihood ratio.
    """
    H = A_all.shape[0]
    n = A_all.shape[2]
    S = seg_lo.shape[0]
    ab = np.empty((3, n))
    c = np.zeros((3, n))
    r0 = np.empty(n)
    r = np.empty(n)
    z = np.empty(n)
    x = np.empty(n)
    ab_d = np.empty((3, n))
    r_d = np.empty(n)
    own = np.empty(S, np.int64)
    own_pos = np.empty(S, np.int64)
    own_d = np.empty(S)
    own_ok = np.empty(S, np.bool_)
    ov = np.empty(S, np.int64)

    for h in range(H):
        Ah = A_all[h]
        Xh = X_all[h]
        # r0 = Ah @ Xh, q0 = Xh @ r0, ld0 = log det Ah
        q0 = 0.0
        for j in range(n):
            v = Ah[0, j] * Xh[j]
            if j >= 1:
                v += Ah[1, j - 1] * Xh[j - 1]
            if j + 1 < n:
                v += Ah[1, j] * Xh[j + 1]
            if j >= 2:
                v += Ah[2, j - 2] * Xh[j - 2]
            if j + 2 < n:
                v += Ah[2, j] * Xh[j + 2]
            r0[j] = v
            q0 += Xh[j] * v
        # Cholesky of Ah for ld0
        ld0 = 0.0
        for j in range(n):
            d = Ah[0, j]
            if j >= 1:
                d -= c[1, j - 1] * c[1, j - 1]
            if j >= 2:
                d -= c[2, j - 2] * c[2, j - 2]
            s = math.sqrt(d if d > 1e-30 else 1e-30)
            c[0, j] = s
            ld0 += 2.0 * math.log(s)
            if j + 1 < n:
                v = Ah[1, j]
                if j >= 1:
                    v -= c[2, j - 1] * c[1, j - 1]
                c[1, j] = v / s
            if j + 2 < n:
                c[2, j] = Ah[2, j] / s

        # Precompute single-segment downdate scalars once per owned segment (shared by leave-one-out & n_ov==1)
        n_own = 0
        for k in range(S):
            own_pos[k] = -1
            if lab[k] == h and ch_offs[k + 1] > ch_offs[k]:
                own[n_own] = k
                own_pos[k] = n_own
                for row in range(3):
                    for j in range(n):
                        ab[row, j] = Ah[row, j]
                for j in range(n):
                    r[j] = r0[j]
                dc = _add_seg_chunks(ab, r, ch_k, ch_w, ch_y, ch_inv_sd, ch_offs[k], ch_offs[k + 1], -1.0)
                val, ok = _band_delta_inplace(ab, r, c, z, x, q0, ld0, dc)
                own_d[n_own] = val
                own_ok[n_own] = ok
                if not forbid[k, h]:
                    if ok:
                        out[k, h] += -val
                    else:
                        for j in range(n):
                            ab[0, j] += 1e-6
                        val2, ok2 = _band_delta_inplace(ab, r, c, z, x, q0, ld0, dc)
                        if ok2:
                            out[k, h] += -val2
                n_own += 1

        for k in range(S):
            i0 = ch_offs[k]
            i1 = ch_offs[k + 1]
            if i1 <= i0 or forbid[k, h] or lab[k] == h:
                continue
            # Find h's owned segments overlapping segment k
            lo_k = seg_lo[k]
            hi_k = seg_hi[k]
            n_ov = 0
            for idx_o in range(n_own):
                jo = own[idx_o]
                if seg_lo[jo] <= hi_k and seg_hi[jo] >= lo_k:
                    ov[n_ov] = jo
                    n_ov += 1
            if n_ov == 0:
                for row in range(3):
                    for j in range(n):
                        ab[row, j] = Ah[row, j]
                for j in range(n):
                    r[j] = r0[j]
                dc = _add_seg_chunks(ab, r, ch_k, ch_w, ch_y, ch_inv_sd, i0, i1, 1.0)
                val, ok = _band_delta_inplace(ab, r, c, z, x, q0, ld0, dc)
                if ok:
                    out[k, h] += val
            else:
                # Downdate overlapping owned segments, then score k against the downdated posterior
                for row in range(3):
                    for j in range(n):
                        ab_d[row, j] = Ah[row, j]
                for j in range(n):
                    r_d[j] = r0[j]
                dc_d = 0.0
                for idx_o in range(n_ov):
                    jo = ov[idx_o]
                    dc_d += _add_seg_chunks(ab_d, r_d, ch_k, ch_w, ch_y, ch_inv_sd, ch_offs[jo], ch_offs[jo + 1], -1.0)
                if n_ov == 1:
                    op = own_pos[ov[0]]
                    d_o, ok_o = own_d[op], own_ok[op]
                else:
                    d_o, ok_o = _band_delta_inplace(ab_d, r_d, c, z, x, q0, ld0, dc_d)
                if ok_o:
                    dc_both = dc_d + _add_seg_chunks(ab_d, r_d, ch_k, ch_w, ch_y, ch_inv_sd, i0, i1, 1.0)
                    d_both, ok_b = _band_delta_inplace(ab_d, r_d, c, z, x, q0, ld0, dc_both)
                    if ok_b:
                        out[k, h] += d_both - d_o
                    else:
                        for row in range(3):
                            for j in range(n):
                                ab[row, j] = Ah[row, j]
                        for j in range(n):
                            r[j] = r0[j]
                        dc = _add_seg_chunks(ab, r, ch_k, ch_w, ch_y, ch_inv_sd, i0, i1, 1.0)
                        val, ok = _band_delta_inplace(ab, r, c, z, x, q0, ld0, dc)
                        if ok:
                            out[k, h] += val
                else:
                    for row in range(3):
                        for j in range(n):
                            ab[row, j] = Ah[row, j]
                    for j in range(n):
                        r[j] = r0[j]
                    dc = _add_seg_chunks(ab, r, ch_k, ch_w, ch_y, ch_inv_sd, i0, i1, 1.0)
                    val, ok = _band_delta_inplace(ab, r, c, z, x, q0, ld0, dc)
                    if ok:
                        out[k, h] += val
