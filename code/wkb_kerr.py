"""Semiclassical helicity-even eigenphase of Kerr for any spin a/M < 1.

Delta_{lm} = 2 delta^{(s)} - 2 delta^{(0)} at O(1/omega), from the Teukolsky
radial and angular equations expanded to second order in s at fixed
L = l + 1/2, m, omega.  Units M = 1.

Angular (Theta = sqrt(sin) S, E = A + s(s+1)):
          U0 = a^2 w^2 cos^2 - m^2/sin^2 + E0,
          U1 = -2 s cos (m/sin^2 + a w),  U2 = -s^2/sin^2 + dE.
Radial (Y'' + V Y = 0 in the tortoise coordinate):
          V0 = (K^2 - lam0 D)/(r^2+a^2)^2,
          V1 = i s [4 w r D - 2 (r-1) K]/(r^2+a^2)^2,
          V2 = -G_s^2 - dG_s/dr* - (lam_s - lam0) D/(r^2+a^2)^2.
The O(s^2) phase density is V2/(2 sqrt V0) - V1^2/(8 V0^{3/2}); the
half-integer singularities at the turning points are passed on a contour in
the complex plane (equivalent to the Hadamard finite part).
"""
import mpmath as mp


class _Ang:
    """Closed angular integrals.  x = cos(theta) = xt sin(u)."""

    def __init__(s, E, m, aw):
        s.E, s.m, s.aw = E, m, aw
        A = aw ** 2
        if A == 0:
            s.x2, s.neg = 1 - m ** 2 / E, None
        else:
            disc = mp.sqrt((A - E) ** 2 + 4 * A * (E - m ** 2))
            s.x2 = ((A - E) + disc) / (2 * A)
            s.neg = ((A - E) - disc) / (2 * A)
        s.xt = mp.sqrt(s.x2)

    def rest(s, x):
        return mp.sqrt(s.E if s.neg is None else s.aw ** 2 * (x * x - s.neg))

    def loop(s, f, n=96, eta=mp.mpf("0.35")):
        """trapezoid rule on the shifted circle: exponentially convergent."""
        tot = mp.mpc(0)
        for k in range(n):
            u = 2 * mp.pi * k / n + 1j * eta
            x = s.xt * mp.sin(u)
            cu = s.xt * mp.cos(u)              # sqrt(x2 - x^2)
            tot += f(x, cu, s.rest(x))
        return mp.re(tot * 2 * mp.pi / n)


def E_leading(L, m, aw):
    """Leading separation constant (Bohr-Sommerfeld)."""
    if aw == 0:
        return L ** 2
    target = 2 * mp.pi * (L - abs(m))

    def f(E):
        g = _Ang(E, m, aw)
        # sqrt(U0) dtheta = sqrt(P)/(1-x^2) dx , sqrt(P) = cu*rest , dx = cu du
        # residue of the pole at x = +-1 is handled by keeping it off the contour
        # cu^2/(1-x^2) = 1 for m = 0, where the turning points reach the poles
        r = (lambda u: 1) if m == 0 else (lambda u: (g.xt * mp.cos(u)) ** 2 / (1 - (g.xt * mp.sin(u)) ** 2))
        return mp.quad(lambda u: r(u) * g.rest(g.xt * mp.sin(u)),
                       mp.linspace(-mp.pi / 2, mp.pi / 2, 9)) * 2 - target
    E0 = L ** 2 - aw ** 2 / 2 * (1 - (m / L) ** 2)
    return mp.findroot(f, (E0, E0 * (1 + mp.mpf(10) ** -5)), tol=mp.mpf(10) ** (-2 * mp.mp.dps + 14))


def dE_spin(E, m, aw, s=1):
    """O(1) shift of the angular eigenvalue E = A + s(s+1); even in s."""
    g = _Ang(E, m, aw)
    I0 = g.loop(lambda x, c, q: 1 / q)
    I2 = g.loop(lambda x, c, q: 1 / (1 - x * x) / q)
    # oint U1^2/U0^{3/2} dtheta ; U0 = P/(1-x^2), dtheta -> dx/sqrt(1-x^2)
    I1 = g.loop(lambda x, c, q: 4 * x * x * (m / (1 - x * x) + aw) ** 2 * (1 - x * x) / (c * c * q ** 3))
    return s * s * (I2 + I1 / 4) / I0


def eigenphase_shift(L, m, a, w, s=1):
    """Delta_{lm} at O(1/w)."""
    L, m, a, w = map(mp.mpf, (L, m, a, w))
    aw = a * w
    E = E_leading(L, m, aw)
    dE = dE_spin(E, m, aw, s)
    lam = E + aw ** 2 - 2 * a * m * w
    c = dE - s * s - s
    rts = mp.polyroots([w ** 2, 0, 2 * w * (a * a * w - a * m) - lam, 2 * lam,
                        (a * a * w - a * m) ** 2 - lam * a * a], maxsteps=500, extraprec=300)
    real = [i for i in range(4) if abs(mp.im(rts[i])) < mp.mpf(10) ** (-mp.mp.dps // 3)]
    k = max(real, key=lambda i: mp.re(rts[i]))
    rt = mp.re(rts[k])
    oth = [rts[i] for i in range(4) if i != k]

    def g(t):
        q = 1 - t * t
        r = rt / q
        P = w ** 2
        for z in oth:
            P *= (r - z)
        root = t * mp.sqrt(P * r)                       # sqrt(K^2 - lam D)
        D = r * r - 2 * r + a * a
        R = r * r + a * a
        K = R * w - a * m
        g0 = r * D / R ** 2
        gs = s * (r - 1) / R
        dgs = s * (R - 2 * r * (r - 1)) / R ** 2
        V2 = -(gs * gs + 2 * gs * g0) - D / R * dgs - c * D / R ** 2
        v1 = s * (4 * w * r * D - 2 * (r - 1) * K) / R ** 2
        sV = root / R
        dens = V2 / (2 * sV) + v1 * v1 / (8 * sV ** 3)
        return dens * R / D * 2 * rt * t / q ** 2
    e = mp.mpf("0.22")
    one = 1 - mp.mpf(10) ** (-mp.mp.dps - 5)
    val = mp.quad(g, [-one, -mp.mpf("0.6"), -e, 1j * e, e, mp.mpf("0.6"), one])
    return mp.re(val)


def Kfun(mu):
    """int_0^{ut} u du / sqrt(1 - u^2 + 2 mu u^3)."""
    mu = mp.mpf(mu)
    if mu == 0:
        return mp.mpf(1)
    rts = mp.polyroots([2 * mu, -1, 0, 1], maxsteps=400, extraprec=200)
    rr = sorted(mp.re(z) for z in rts if abs(mp.im(z)) < mp.mpf(10) ** (-mp.mp.dps // 3))
    pos = [z for z in rr if z > 0]
    ut, u2 = pos[0], pos[1]
    u3 = rr[0]

    def g(t):
        u = ut * (1 - t * t)
        return u * 2 * mp.sqrt(ut) / mp.sqrt(2 * mu * (u2 - u) * (u - u3))
    return mp.quad(g, [0, mp.mpf("0.25"), mp.mpf("0.5"), 1])


def slow_rotation(L, m, a, w, s=1):
    """Closed form, linear in a, all orders in M/b:  (2 s^2/(w b^2)) K(mu_eff)."""
    L, m, a, w = map(mp.mpf, (L, m, a, w))
    b = L / w
    mu = (1 - 2 * (a / b) * (m / L)) / b
    return 2 * s * s / (w * b * b) * Kfun(mu)
