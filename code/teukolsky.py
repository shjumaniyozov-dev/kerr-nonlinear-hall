"""High-precision partial-wave phases of massless spin-s waves on Kerr.

Solves the radial Teukolsky equation (M = 1 units) by Taylor stepping with
multiprecision arithmetic, from the ingoing Frobenius solution at the outer
horizon to the asymptotic region, where the ratio of the outgoing to the
ingoing amplitude is read off from the asymptotic series.

    Delta^2 R'' + 2(s+1)(r-M) Delta R'
        + [K^2 - 2 i s (r-M) K + Delta (4 i s w r - lambda)] R = 0,
    K = (r^2+a^2) w - a m,   lambda = A_{slm}(a w) + a^2 w^2 - 2 a m w.

`eigenphase` returns 2 delta (mod 2 pi) up to terms that do not depend on s
other than the factor (-1)^(l+1); differences between spins are therefore the
physical eigenphase differences of the S matrix.
"""
import math
import numpy as np
import gmpy2
from gmpy2 import mpfr, mpc


def set_prec(bits):
    gmpy2.get_context().precision = bits
    gmpy2.get_context().real_prec = bits
    gmpy2.get_context().imag_prec = bits


def _cos_elements(l, m, s):
    """<l|cos|l>, <l+1|cos|l> for spin-weighted spherical harmonics."""
    d = mpfr(-m * s) / (l * (l + 1)) if l > 0 else mpfr(0)
    o = gmpy2.sqrt(mpfr(((l + 1) ** 2 - m * m) * ((l + 1) ** 2 - s * s))
                   / ((2 * l + 1) * (2 * l + 3))) / (l + 1)
    return d, o


def angular_eigenvalue(s, l, m, aw, pad=40):
    """A_{slm}(a w); A = l(l+1) - s(s+1) at a w = 0 (Teukolsky convention)."""
    aw = mpfr(aw)
    if aw == 0:
        return mpfr(l * (l + 1) - s * (s + 1))
    lmin = max(abs(m), abs(s))
    lo = max(lmin, l - pad)
    hi = l + pad
    ls = list(range(lo, hi + 1))
    n = len(ls)
    # cos matrix on an extended basis so that cos^2 is exact inside
    ext = list(range(max(lmin, lo - 1), hi + 2))
    d = {}
    o = {}
    for q in ext:
        d[q], o[q] = _cos_elements(q, m, s)
    H = [[mpfr(0)] * n for _ in range(n)]
    for i, q in enumerate(ls):
        c2 = d[q] ** 2 + o[q] ** 2 + (o[q - 1] ** 2 if (q - 1) in o else 0)
        H[i][i] = mpfr(q * (q + 1) - s * (s + 1)) - aw ** 2 * c2 + 2 * aw * s * d[q]
        if i + 1 < n:
            H[i][i + 1] = H[i + 1][i] = -aw ** 2 * o[q] * (d[q] + d[q + 1]) + 2 * aw * s * o[q]
        if i + 2 < n:
            H[i][i + 2] = H[i + 2][i] = -aw ** 2 * o[q] * o[q + 1]
    Hd = np.array([[float(x) for x in row] for row in H])
    ev, vec = np.linalg.eigh(Hd)
    k = l - lo                      # eigenvalues keep their order in l
    lam = mpfr(float(ev[k]))
    x = [mpfr(float(t)) for t in vec[:, k]]
    # Rayleigh-quotient iteration with a banded solve
    for _ in range(8):
        y = _band_solve(H, lam, x, n)
        nrm = gmpy2.sqrt(sum(t * t for t in y))
        x = [t / nrm for t in y]
        new = mpfr(0)
        for i in range(n):
            for j in range(max(0, i - 2), min(n, i + 3)):
                new += x[i] * H[i][j] * x[j]
        done = abs(new - lam) < abs(new) * mpfr(2) ** (-gmpy2.get_context().precision + 12)
        lam = new
        if done:
            break
    return lam


def _band_solve(H, lam, b, n):
    A = [[mpfr(0)] * 7 for _ in range(n)]      # columns i-2 .. i+4 (pivot fill)
    for i in range(n):
        for j in range(max(0, i - 2), min(n, i + 3)):
            A[i][j - i + 2] = H[i][j] - (lam if i == j else 0)
    rows = [{j: H[i][j] - (lam if i == j else 0)
             for j in range(max(0, i - 2), min(n, i + 3))} for i in range(n)]
    rhs = list(b)
    for i in range(n):
        piv = max(range(i, min(n, i + 3)), key=lambda q: abs(rows[q].get(i, mpfr(0))))
        rows[i], rows[piv] = rows[piv], rows[i]
        rhs[i], rhs[piv] = rhs[piv], rhs[i]
        p = rows[i].get(i, mpfr(0))
        if p == 0:
            p = mpfr(2) ** (-gmpy2.get_context().precision)
            rows[i][i] = p
        for q in range(i + 1, min(n, i + 3)):
            f = rows[q].get(i, mpfr(0)) / p
            if f != 0:
                for j, v in rows[i].items():
                    if j > i:
                        rows[q][j] = rows[q].get(j, mpfr(0)) - f * v
                rhs[q] -= f * rhs[i]
            rows[q].pop(i, None)
    x = [mpfr(0)] * n
    for i in range(n - 1, -1, -1):
        t = rhs[i]
        for j, v in rows[i].items():
            if j > i:
                t -= v * x[j]
        x[i] = t / rows[i][i]
    return x


def _polymul(a, b):
    c = [mpc(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            c[i + j] += x * y
    return c


def _ode_polys(s, m, a, w, lam):
    """Coefficients (ascending powers of r) of P2 R'' + P1 R' + P0 R = 0."""
    D = [a * a, mpfr(-2), mpfr(1)]
    P2 = _polymul(D, D)
    P1 = [2 * (s + 1) * c for c in _polymul([mpfr(-1), mpfr(1)], D)]
    K = [a * a * w - a * m, mpfr(0), w]
    P0 = _polymul(K, K)
    t = _polymul([mpfr(-1), mpfr(1)], K)
    for i, c in enumerate(t):
        P0[i] += mpc(0, -2 * s) * c
    t = _polymul(D, [mpc(-lam), mpc(0, 4 * s) * w])
    for i, c in enumerate(t):
        P0[i] += c
    return P2, P1, P0


def _shift(P, r0):
    """Taylor coefficients of polynomial P about r0."""
    c = list(P)
    n = len(c)
    for i in range(n - 1):
        for j in range(n - 2, i - 1, -1):
            c[j] += r0 * c[j + 1]
    return c


def _taylor_step(P2, P1, P0, r0, h, R, dR, tol):
    A = _shift(P2, r0)
    B = _shift(P1, r0)
    C = _shift(P0, r0)
    inv = 1 / A[0]
    c = [R, dR]
    k = 0
    S = R + dR * h
    dS = dR
    hp = h                       # h^(k+1)
    small = 0
    while True:
        # coefficient of x^k:  sum_j A_j (k-j+2)(k-j+1) c_{k-j+2} + ...
        t = mpc(0)
        for j in range(1, min(len(A), k + 1)):
            t += A[j] * ((k - j + 2) * (k - j + 1)) * c[k - j + 2]
        for j in range(0, min(len(B), k + 1)):
            t += B[j] * (k - j + 1) * c[k - j + 1]
        for j in range(0, min(len(C), k + 1)):
            t += C[j] * c[k - j]
        cn = -t * inv / ((k + 2) * (k + 1))
        c.append(cn)
        dS += (k + 2) * cn * hp
        hp *= h
        term = cn * hp
        S += term
        k += 1
        if abs(term) < tol * abs(S) and k > 8:
            small += 1
            if small > 4:
                return S, dS
        else:
            small = 0
        if k > 4000:
            raise RuntimeError("Taylor series did not converge")


def _horizon_start(P2, P1, P0, s, m, a, w, x):
    """Ingoing Frobenius solution at r = r_+ + x."""
    root = gmpy2.sqrt(1 - a * a)
    rp = 1 + root
    A = _shift(P2, rp)
    B = _shift(P1, rp)
    C = _shift(P0, rp)
    # A = x^2 (A2 + A3 x + A4 x^2), B = x (B1 + ...), C = C0 + ...
    Kp = (rp * rp + a * a) * w - a * m
    sig = mpc(-s, 0) - mpc(0, 1) * Kp / (2 * root)
    A2, B1, C0 = A[2], B[1], C[0]
    ind = A2 * sig * (sig - 1) + B1 * sig + C0
    assert abs(ind) < abs(C0) * mpfr(2) ** (-gmpy2.get_context().precision // 2)
    c = [mpc(1)]
    S = mpc(1)
    dS = sig / x
    xp = mpfr(1)
    k = 1
    tol = mpfr(2) ** (-gmpy2.get_context().precision)
    while True:
        e = sig + k
        den = A2 * e * (e - 1) + B1 * e + C0
        t = mpc(0)
        for j in range(1, k + 1):
            q = sig + (k - j)
            u = mpc(0)
            if j + 2 < len(A):
                u += A[j + 2] * q * (q - 1)
            if j + 1 < len(B):
                u += B[j + 1] * q
            if j < len(C):
                u += C[j]
            t += u * c[k - j]
            if j >= 5:
                break
        c.append(-t / den)
        xp *= x
        term = c[k] * xp
        S += term
        dS += term * (sig + k) / x
        if abs(term) < tol * abs(S) and k > 10:
            break
        k += 1
        if k > 3000:
            raise RuntimeError("Frobenius series did not converge")
    return rp, S, dS          # overall factor x^sig dropped


def _asymptotic(P2, P1, P0, kap, alpha, r, tol):
    """exp(kap r) r^alpha sum c_n r^-n ; returns series value and derivative
    (without the exponential prefactor) and the size of the smallest term."""
    # Collect powers: operator acting on r^(alpha-n) e^{kap r}
    c = [mpc(1)]
    S = mpc(1)
    dS = kap + alpha / r
    best = None
    rn = mpfr(1)
    n = 0
    # leading balances: r^4 (kap^2 P2_4 + P0_4)=0 ; r^3 fixes alpha; r^2 gives recurrence
    while True:
        n += 1
        t = mpc(0)
        # contribution of c_j to the coefficient of r^(alpha - n + 3)
        for j in range(max(0, n - 6), n):
            e = alpha - j
            pw = 3 - n + j          # power still needed from the polynomials
            u = mpc(0)
            # R'' = kap^2 + 2 kap e / r + e(e-1)/r^2 ; R' = kap + e/r
            if 0 <= pw < len(P2):
                u += P2[pw] * kap * kap
            if 0 <= pw + 1 < len(P2):
                u += P2[pw + 1] * 2 * kap * e
            if 0 <= pw + 2 < len(P2):
                u += P2[pw + 2] * e * (e - 1)
            if 0 <= pw < len(P1):
                u += P1[pw] * kap
            if 0 <= pw + 1 < len(P1):
                u += P1[pw + 1] * e
            if 0 <= pw < len(P0):
                u += P0[pw]
            t += u * c[j]
        e = alpha - n
        u = P2[3] * kap * kap + P2[4] * 2 * kap * e + P1[3] * kap + P0[3]
        c.append(-t / u)
        rn /= r
        term = c[n] * rn
        size = abs(term)
        if best is not None and size > best and n > 20:
            return S, dS, best
        best = size
        S += term
        dS += term * (kap + (alpha - n) / r)
        if size < tol:
            return S, dS, size


def amplitude_ratio(s, l, m, a, w, bits=140, rmax=None, info=False):
    """B_ref/B_inc with the common factor exp(2 i w r_*) removed consistently."""
    set_prec(bits)
    a = mpfr(a)
    w = mpfr(w)
    A = angular_eigenvalue(s, l, m, a * w)
    lam = A + a * a * w * w - 2 * a * m * w
    P2, P1, P0 = _ode_polys(s, m, a, w, lam)
    tol = mpfr(2) ** (-bits + 6)
    root = gmpy2.sqrt(1 - a * a)
    x = root * mpfr("0.4")
    rp, R, dR = _horizon_start(P2, P1, P0, s, m, a, w, x)
    r = rp + x
    if rmax is None:
        rmax = max(60.0, 1.2 * bits / float(w), 6.0 * l * l / float(w) / 4, 6.0 * l / float(w))
    rmax = mpfr(rmax)
    while r < rmax:
        h = min((r - rp) * mpfr("0.45"), mpfr(18) / w, rmax - r)
        R, dR = _taylor_step(P2, P1, P0, r, h, R, dR, tol)
        r += h
        nrm = abs(R)
        R /= nrm
        dR /= nrm
    I = mpc(0, 1)
    Sin, dSin, e1 = _asymptotic(P2, P1, P0, -I * w, mpc(-1) - 2 * I * w, r, tol)
    Sout, dSout, e2 = _asymptotic(P2, P1, P0, I * w, mpc(-1 - 2 * s) + 2 * I * w, r, tol)
    # R = Binc*fin + Bref*fout
    W = Sin * dSout - Sout * dSin
    Binc = (R * dSout - Sout * dR) / W
    Bref = (Sin * dR - R * dSin) / W
    ph = I * w * r + 2 * I * w * gmpy2.log(r)
    ratio = (Bref / Binc) * gmpy2.exp(-2 * ph) * r ** (2 * s)
    if info:
        return ratio, max(e1, e2), lam
    return ratio


def eigenphase(s, l, m, a, w, **kw):
    q = amplitude_ratio(s, l, m, a, w, **kw)
    return gmpy2.phase(q)


def phase_difference(l, m, a, w, s=1, **kw):
    """2 delta^(|s|) - 2 delta^(0) reduced to (-pi/2, pi/2]."""
    d1 = eigenphase(-s, l, m, a, w, **kw)
    d0 = eigenphase(0, l, m, a, w, **kw)
    d = d1 - d0
    pi = gmpy2.const_pi()
    d -= pi * gmpy2.rint(d / pi)     # the relative sign (-1)^s is conventional
    return d
