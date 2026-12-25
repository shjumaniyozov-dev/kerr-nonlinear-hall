"""Covariant form of the helicity-even phase and its check on Kerr ringdown.

(1)  Delta = - s^2 Re int Psi_2 d(lambda)   along the null geodesic,
     Psi_2 = -M/(r - i a cos(theta))^3 ;  compared with wkb_kerr.eigenphase_shift.
(2)  On the spherical photon orbit it gives the real quasinormal-frequency
     difference   dw = s^2 <Re Psi_2>/<k^t>, compared with Leaver's method.
Units M = 1.
"""
import numpy as np
import mpmath as mp
import wkb_kerr as K


def weyl_eigenphase(L, m, a, w, s=1):
    """theta-phase average of -s^2 int Re Psi_2 dlambda for a scattering orbit."""
    L, m, a, w = map(mp.mpf, (L, m, a, w))
    aw = a * w
    E = K.E_leading(L, m, aw)
    lam = E + aw ** 2 - 2 * a * m * w
    g = K._Ang(E, m, aw)
    I0 = g.loop(lambda x, c, q: 1 / q)
    rts = mp.polyroots([w ** 2, 0, 2 * w * (a * a * w - a * m) - lam, 2 * lam,
                        (a * a * w - a * m) ** 2 - lam * a * a], maxsteps=500, extraprec=300)
    real = [i for i in range(4) if abs(mp.im(rts[i])) < mp.mpf(10) ** (-mp.mp.dps // 3)]
    k = max(real, key=lambda i: mp.re(rts[i]))
    rt = mp.re(rts[k])
    oth = [rts[i] for i in range(4) if i != k]

    def avg(r):       # < Sigma Re (r - i a x)^-3 >
        return g.loop(lambda x, c, q: (r * r + a * a * x * x)
                      * (1 / (r - 1j * a * x) ** 3 + 1 / (r + 1j * a * x) ** 3) / 2 / q, n=48) / I0

    def f(t):
        q = 1 - t * t
        r = rt / q
        P = w ** 2
        for z in oth:
            P *= (r - z)
        return avg(r) / mp.sqrt(mp.re(P) * r) * 2 * rt / q ** 2
    return s * s * 2 * mp.quad(f, [0, 0.5, 1])


# --------------------------------------------------------------- Leaver
def angular_A(s, l, m, c, pad=30):
    """Separation constant A(c) for complex c = a w (Teukolsky convention)."""
    lmin = max(abs(m), abs(s))
    ls = np.arange(lmin, l + pad)
    ext = np.arange(lmin, l + pad + 1)
    d = np.where(ext > 0, -m * s / (ext * (ext + 1.0)), 0)
    o = np.sqrt(((ext + 1.0) ** 2 - m * m) * ((ext + 1.0) ** 2 - s * s)
                / ((2 * ext + 1) * (2 * ext + 3))) / (ext + 1)
    C = np.diag(d) + np.diag(o[:-1], 1) + np.diag(o[:-1], -1)
    C2 = C @ C
    n = len(ls)
    H = np.diag(ls * (ls + 1.0) - s * (s + 1)).astype(complex)
    H += -c * c * C2[:n, :n] + 2 * c * s * C[:n, :n]
    ev = np.linalg.eigvals(H)
    guess = l * (l + 1) - s * (s + 1) - 2 * c * m * s * s / (l * (l + 1.0)) \
        - c * c * (H.shape[0] * 0 + C2[l - lmin, l - lmin])
    return ev[np.argmin(abs(ev - guess))]


def leaver(s, l, m, a, w0, nmax=400):
    """Fundamental quasinormal frequency (M = 1) by Newton iteration."""
    aL = a / 2.0
    b = np.sqrt(1 - 4 * aL * aL)

    def cf(wM):
        w = 2 * wM
        A = angular_A(s, l, m, aL * w)
        q = w / 2 - aL * m
        c0 = 1 - s - 1j * w - 2j / b * q
        c1 = -4 + 2j * w * (2 + b) + 4j / b * q
        c2 = s + 3 - 3j * w - 2j / b * q
        c3 = w * w * (4 + 2 * b - aL * aL) - 2 * aL * m * w - s - 1 + (2 + b) * 1j * w - A \
            + (4 * w + 2j) / b * q
        c4 = s + 1 - 2 * w * w - (2 * s + 3) * 1j * w - (4 * w + 2j) / b * q
        al = lambda n: n * n + (c0 + 1) * n + c0
        be = lambda n: -2.0 * n * n + (c1 + 2) * n + c3
        ga = lambda n: n * n + (c2 - 3) * n + c4 - c2 + 2
        R = 0
        for n in range(nmax, 0, -1):
            R = ga(n) / (be(n) - al(n) * R)
        return be(0) - al(0) * R
    w = complex(w0)
    for _ in range(60):
        f = cf(w)
        h = 1e-6
        df = (cf(w + h) - cf(w - h)) / (2 * h)
        st = f / df
        w -= st
        if abs(st) < 1e-13:
            break
    return w


def light_ring_shift(l, m, a, s=1):
    """Leading (scalar) eikonal frequency and spin shift s^2 <Re Psi2>/<k^t>."""
    L = mp.mpf(l) + mp.mpf("0.5")
    a = mp.mpf(a)
    m = mp.mpf(m)

    def eqs(w, r):
        E = K.E_leading(L, m, a * w)
        lam = E + (a * w) ** 2 - 2 * a * m * w
        D = r * r - 2 * r + a * a
        Kr = (r * r + a * a) * w - a * m
        return [(Kr * Kr - lam * D) / L ** 2, (4 * r * w * Kr - lam * (2 * r - 2)) / L ** 2]
    x = float(m / L)
    r0 = 2 * (1 + mp.cos(mp.mpf(2) / 3 * mp.acos(-a * x))) if a > 0 else mp.mpf(3)
    w0 = m / (r0 ** 1.5 + a) if abs(x) > 0.3 else L / mp.sqrt(27)
    w, r = mp.findroot(eqs, (abs(w0), r0), tol=1e-20, maxsteps=60)
    g = K._Ang(K.E_leading(L, m, a * w), m, a * w)
    avg = lambda f: g.loop(lambda xx, c, q: f(xx) / q)
    D = r * r - 2 * r + a * a
    Kr = (r * r + a * a) * w - a * m
    psi = avg(lambda X: -(r * r + a * a * X * X) * (1 / (r - 1j * a * X) ** 3 + 1 / (r + 1j * a * X) ** 3) / 2)
    # Sigma k^t = (r^2+a^2) K/D - a (a w sin^2 - m)
    kt = avg(lambda X: (r * r + a * a) * Kr / D - a * (a * w * (1 - X * X) - m))
    return w, r, s * s * psi / kt


if __name__ == "__main__":
    mp.mp.dps = 25
    print("(1) scattering:  a, m, Teukolsky-WKB, Weyl formula, ratio-1")
    for a, m in ((0, 80), (0.5, 80), (0.9, 80), (0.9, -80), (0.9, 40), (0.9, -40), (0.9, 0), (0.99, 20)):
        A = K.eigenphase_shift(80.5, m, a, 8)
        B = weyl_eigenphase(80.5, m, a, 8)
        print("   ", a, m, mp.nstr(A, 12), mp.nstr(B, 12), mp.nstr(B / A - 1, 2))
    print("Leaver test (a=0, s=-2, l=2):", leaver(-2, 2, 2, 1e-9, 0.37 - 0.09j), "expected 0.373672-0.088962i")
    import csv, os
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "data_ringdown.csv")
    print("(2) ringdown: a, s, l, m, Re(w_s - w_0) from Leaver, s^2<Re Psi2>/<k^t>, ratio")
    with open(out, "w", newline="") as fh:
        cw = csv.writer(fh)
        cw.writerow(["a", "s", "l", "m", "Re_w0", "Im_w0", "Re_ws", "Im_ws", "shift_Leaver", "shift_Weyl", "ratio"])
        for a in (0.0, 0.5, 0.7, 0.9):
            for l, m in ((2, 2), (5, 5), (10, 10), (20, 20), (20, -20), (20, 10)):
                w, r, d = light_ring_shift(l, m, a)
                q0 = leaver(0, l, m, a + 1e-9, complex(float(w), -0.09))
                for s in (1, 2):
                    d_ = float(s * s * d)
                    q = leaver(-s, l, m, a + 1e-9, complex(q0.real + d_, q0.imag))
                    x = (q - q0).real
                    cw.writerow([a, s, l, m] + ["%.10f" % z for z in (q0.real, q0.imag, q.real, q.imag, x, d_)]
                                + ["%.5f" % (x / d_)])
                    fh.flush()
                    print("   ", a, s, l, m, "%.8f" % x, "%.8f" % d_, "%.4f" % (x / d_),
                          " w0 %.5f%+.5fi  ws %.5f%+.5fi" % (q0.real, q0.imag, q.real, q.imag), flush=True)
