"""Phase of the helicity-preserving Kerr amplitude at a fixed scattering direction
in the equatorial plane, spin s minus scalar, at O(1/omega) and any a (M = 1).

Closed form, with nu^2 = b^2 - a^2 and mu = (b-a)^(1/2) (b+a)^(-3/2):

  Phi = (s^2/omega) (b+a)^(1/2) (b-a)^(-3/2) { 2 mu K(mu) - tan[Theta(mu)/2] },
  K(mu)     = int_0^u1 u du / sqrt(1 - u^2 + 2 mu u^3),
  Theta(mu) = 2 int_0^u1 du / sqrt(1 - u^2 + 2 mu u^3) - pi ,

b = m/omega > 0 prograde (a -> -a retrograde).

numerical test:  A_s(m) = sum_l [S^s_lm(pi/2)]^2 exp(2 i delta^s_lm) g(l-|m|) with
exact spin-weighted spheroidal functions; Phi = arg A_s - arg A_0.
"""
import csv
import os
import sys
import numpy as np
import mpmath as mp


def _roots(mu):
    r = np.roots([2 * mu, -1, 0, 1]) if mu else np.array([1.0, -1.0])
    r = np.sort(r.real[abs(r.imag) < 1e-9])
    return r


def K_Theta(mu):
    """K(mu) and Theta(mu) by Gauss-Legendre after removing the end-point root."""
    mu = mp.mpf(mu)
    if mu == 0:
        return mp.mpf(1), mp.mpf(0)
    rts = mp.polyroots([2 * mu, -1, 0, 1], maxsteps=500, extraprec=200)
    x = sorted(mp.re(z) for z in rts)
    u3, u1, u2 = x
    g = lambda t, k: (u1 * (1 - t * t))**k * 2 * mp.sqrt(u1) / mp.sqrt(
        2 * mu * (u2 - u1 * (1 - t * t)) * (u1 * (1 - t * t) - u3))
    pts = [0, 0.1, 0.4, 1]
    return mp.quad(lambda t: g(t, 1), pts), 2 * mp.quad(lambda t: g(t, 0), pts) - mp.pi


def mu_of(b, a):
    return mp.sqrt(b - a) / mp.mpf(b + a)**mp.mpf("1.5")


def delta_eq(b, a, w, s=1):
    """equatorial eigenphase difference 2 s^2 K(mu)/(omega (b^2-a^2))"""
    b, a = mp.mpf(b), mp.mpf(a)
    return 2 * s * s / (w * (b * b - a * a)) * K_Theta(mu_of(b, a))[0]


def Phi(b, a, w, s=1):
    b, a = mp.mpf(b), mp.mpf(a)
    mu = mu_of(b, a)
    K, Th = K_Theta(mu)
    return s * s / mp.mpf(w) * mp.sqrt(b + a) / (b - a)**mp.mpf("1.5") * (2 * mu * K - mp.tan(Th / 2))


def Phi_2pm(b, a, w, s=1):
    b, a = mp.mpf(b), mp.mpf(a)
    return -3 * mp.pi * s * s / (8 * w * mp.sqrt(b - a) * (b + a)**mp.mpf("2.5"))


# ------------------------------------------------------------ numerical sum
def spheroidal(s, m, aw, nmax, pad=60):
    """eigenvalues E and S(pi/2)^2 for l = |m| ... |m|+nmax (double precision)."""
    lmin = max(abs(m), abs(s))
    ls = np.arange(lmin, lmin + nmax + pad)
    n = len(ls)
    d = -m * s / (ls * (ls + 1.0))
    o = np.sqrt(((ls + 1.0)**2 - m * m) * ((ls + 1.0)**2 - s * s)
                / ((2 * ls + 1.0) * (2 * ls + 3.0))) / (ls + 1.0)
    C = np.diag(d) + np.diag(o[:-1], 1) + np.diag(o[:-1], -1)
    H = np.diag(ls * (ls + 1.0)) - aw**2 * C @ C + 2 * aw * s * C
    H = H[:-1, :-1]
    ev, V = np.linalg.eigh(H)
    # spin-weighted spherical harmonics at the equator by the three-term recursion of cos
    y = [mp.mpf(1)]
    prev = mp.mpf(0)
    ymp = [mp.mpf(1)]
    for k in range(n - 2):
        up = (-mp.mpf(d[k]) * ymp[k] - (mp.mpf(o[k - 1]) * ymp[k - 1] if k else 0)) / mp.mpf(o[k])
        ymp.append(up)
    Y = np.array([float(q) for q in ymp])
    S = Y @ V
    return ev[:nmax], S[:nmax]**2


_GL = np.polynomial.legendre.leggauss(400)


def radial_phase(E, m, a, w):
    """2 int sqrt(R)/Delta dr regularised, plus pi L  (WKB scalar phase, l dependent part)"""
    lam = E + 0.25 + (a * w)**2 - 2 * a * m * w     # Langer: l(l+1) -> (l+1/2)^2
    c = np.array([w**2, 0, 2 * w * (a * a * w - a * m) - lam, 2 * lam, (a * a * w - a * m)**2 - lam * a * a])
    r = np.roots(c)
    rt = max(z.real for z in r if abs(z.imag) < 1e-7 * abs(z))
    x, g = _GL
    t, g = (x + 1) / 2, g / 2
    q = 1 - t * t
    rr = rt / q
    K = (rr**2 + a * a) * w - a * m
    D = rr**2 - 2 * rr + a * a
    f = (np.sqrt(np.maximum(K * K - lam * D, 0)) - w * (rr**2 + a * a)) / D
    I = np.sum(g * f * 2 * rt * t / q**2)
    rp, rm = 1 + np.sqrt(1 - a * a), 1 - np.sqrt(1 - a * a)
    rs = rt + (2 * rp * np.log(rt - rp) - 2 * rm * np.log(rt - rm)) / (rp - rm)
    return 2 * (I - w * rs)


def delta_nodes(b, a, w, nmax, s=1, exact=False, nodes=13):
    """2 delta^s - 2 delta^0 at nodes in l-|m|, interpolated in 1/L for all l."""
    m = int(round(abs(b) * w))
    sg = -1 if a < 0 else 1
    k = np.arange(nodes)
    xl, xr = 1 / (m + nmax - 0.5), 1 / (m + 0.5)
    x = (xl + xr) / 2 + (xr - xl) / 2 * np.cos(np.pi * k / (nodes - 1))
    ls = sorted({int(q) for q in np.clip(np.rint(1 / x - 0.5), m, m + nmax - 1)})
    val = []
    for l in ls:
        if exact:
            import teukolsky as T
            v = float(T.phase_difference(l, sg * m, str(abs(a)), w, s=s))
        else:
            import wkb_kerr as W
            v = float(W.eigenphase_shift(l + mp.mpf(1) / 2, sg * m, mp.mpf(str(abs(a))), w, s))
        val.append(v)
    ls, val = np.array(ls), np.array(val)
    L = ls + 0.5
    lall = np.arange(m, m + nmax)
    X = lambda q: (2 / q - xl - xr) / (xr - xl)
    c = np.polynomial.chebyshev.chebfit(X(L), val * L**2, len(ls) - 1)
    return ls, val, np.polynomial.chebyshev.chebval(X(lall + 0.5), c) / (lall + 0.5)**2


def phase_sum(b, a, w, D, N0, s=1):
    """arg A_s - arg A_0 at m = b w (a<0 : retrograde); D = table of 2 delta^s - 2 delta^0."""
    m = int(round(b * w))
    if a < 0:
        a, m = -a, -m
    nmax = min(len(D), int(5.5 * N0))
    E1, S1 = spheroidal(s, m, a * w, nmax)
    E0, S0 = spheroidal(0, m, a * w, nmax)
    l = np.arange(abs(m), abs(m) + nmax)
    d0 = np.array([radial_phase(e, m, a, w) for e in E0]) + np.pi * (l + 0.5)
    g = np.exp(-((l - abs(m)) / N0)**2)
    A1, A0 = np.sum(g * S1 * np.exp(1j * (d0 + D[:nmax]))), np.sum(g * S0 * np.exp(1j * d0))
    return np.angle(A1 / A0)


def Phi_sum(b, a, w, s=1, exact=False, N=(30, 60)):
    """two smoothing widths, extrapolated in 1/N0^2."""
    ls, val, D = delta_nodes(b, a, w, int(5.5 * N[1]), s, exact)
    p, q = (phase_sum(b, a, w, D, n, s) for n in N)
    r = (N[1] / N[0])**2
    return (r * q - p) / (r - 1), p, q, ls, val


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "closed"
    if mode == "closed":
        mp.mp.dps = 30
        bc = lambda a: mp.findroot(lambda q: mu_of(q, a) - 1 / mp.sqrt(27),
                                   (abs(a) + mp.mpf("1.2"), mp.mpf(8)), solver="anderson")
        print("critical impact parameter for a = 0, 0.9, -0.9:",
              [mp.nstr(bc(mp.mpf(a)), 8) for a in ("0", "0.9", "-0.9")])
        print("Schwarzschild, omega b^3 Phi (Table I of arXiv:2611.23706):")
        for q in (10, 20, 40, 80, 160, 400):
            print("  ", q, mp.nstr(Phi(q, 0, 1) * q**3, 10))
        print("large-b limit of Phi/Phi_2pm:")
        for a in (0.9, -0.9, 0.99):
            print("  ", a, [mp.nstr(Phi(q, a, 1) / Phi_2pm(q, a, 1), 8) for q in (10, 100, 1000, 10000)])
        import sympy as sp
        e, M = sp.symbols("e M", positive=True)
        ser = sp.series((1 - e)**sp.Rational(-1, 2) * (1 + e)**sp.Rational(-5, 2), e, 0, 4)
        print("(1-e)^(-1/2)(1+e)^(-5/2) =", ser)
    else:
        # mode = wkb | exact : partial-wave sums with semiclassical or exact eigenphase differences
        mp.mp.dps = 20
        exact = mode == "exact"
        cases = [(a, b, w) for a, b in ((0.0, 8), (0.9, 8), (-0.9, 8)) for w in (8, 16, 32, 64)]
        N = (30, 60)
        tag = ""
        if exact:                      # third argument 0 | 1 splits the list in two processes
            cases = [(a, b, 10) for a, bs in ((0.0, (6.5, 9, 14)), (0.9, (4.5, 7, 12)), (-0.9, (8.5, 11, 15)))
                     for b in bs]
            part = int(sys.argv[2])
            cases, N, tag = cases[part::2], (25, 50), "_%d" % part
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data",
                           "data_fixed_%s%s.csv" % (mode, tag))
        with open(out, "w", newline="") as fh:
            cw = csv.writer(fh)
            cw.writerow(["a_signed", "b", "omega", "Phi_sum", "Phi_N_low", "Phi_N_high", "Phi_closed", "ratio"])
            for a, b, w in cases:
                x, p, q, ls, val = Phi_sum(b, a, w, exact=exact, N=N)
                y = float(Phi(b, a, w))
                row = [a, b, w] + ["%.6e" % z for z in (x, p, q, y)] + ["%.5f" % (x / y)]
                cw.writerow(row)
                fh.flush()
                print(row, flush=True)
