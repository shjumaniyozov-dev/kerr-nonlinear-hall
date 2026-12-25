"""Analytic identities quoted in the paper.

1. (box - 2 Psi2)(1/zeta) = 0 on Kerr, zeta = r - i a cos(theta), Psi2 = -M/zeta^3:
   the Coulomb field phi1 = Q/zeta^2 solves the Fackerell-Ipser equation for
   Upsilon = zeta phi1 (signature -+++).
2. Equatorial null geodesics of Kerr: R/omega^2 = r^4 [1 - u^2 + 2 mu u^3],
   u = (b^2-a^2)^(1/2)/r, mu = M (b-a)^(1/2)/(b+a)^(3/2).
3. The single-integral form of the Teukolsky-WKB eigenphase difference, eq. (B1),
   against the potential form of wkb_kerr.py and the Weyl-scalar integral.
4. omega (b+a)^(1/2)(b-a)^(-3/2) * 2 mu = 2 M omega/(b^2-a^2); O(G) cancellation.
"""
import mpmath as mp
import sympy as sp
import wkb_kerr as W
import weyl_phase as Y

r, th, a, M = sp.symbols("r theta a M", positive=True)
ze = r - sp.I * a * sp.cos(th)
Sig, Del = r**2 + a**2 * sp.cos(th)**2, r**2 - 2 * M * r + a**2
f = 1 / ze
box = (sp.diff(Del * sp.diff(f, r), r) + sp.diff(sp.sin(th) * sp.diff(f, th), th) / sp.sin(th)) / Sig
assert sp.simplify(box + 2 * M / ze**3 * f) == 0
print("1. Fackerell-Ipser, Coulomb solution on Kerr: residual 0")

b = sp.symbols("b", positive=True)
Req = (r**2 + a**2 - a * b)**2 - (b - a)**2 * Del        # lambda = (b-a)^2 omega^2
nu2 = b**2 - a**2
mu = M * (b - a)**2 / nu2**sp.Rational(3, 2)
u = sp.sqrt(nu2) / r
assert sp.simplify(sp.expand(Req) - sp.expand(r**4 * (1 - u**2 + 2 * mu * u**3))) == 0
z = sp.simplify((mu / (M * sp.sqrt(b - a) / (b + a)**sp.Rational(3, 2))).subs({b: 7, a: sp.Rational(9, 10), M: 1}))
assert sp.simplify(z - 1) == 0
print("2. equatorial radial potential depends on mu alone: residual 0")

mp.mp.dps = 25


def single_integral(L, m, a_, w):
    L, m, a_, w = map(mp.mpf, (L, m, a_, w))
    E = W.E_leading(L, m, a_ * w)
    lam = E + (a_ * w)**2 - 2 * a_ * m * w
    eps = W.dE_spin(E, m, a_ * w, 1)
    c = [w**2, 0, 2 * w * (a_ * a_ * w - a_ * m) - lam, 2 * lam, (a_ * a_ * w - a_ * m)**2 - lam * a_**2]
    rts = mp.polyroots(c, maxsteps=500, extraprec=300)
    real = [q for q in rts if abs(mp.im(q)) < mp.mpf(10)**(-8)]
    rt = max(mp.re(q) for q in real)
    k = min(range(4), key=lambda i: abs(rts[i] - rt))
    oth = [rts[i] for i in range(4) if i != k]

    def g(t):
        q = 1 - t * t
        x = rt / q
        P = w**2 * x                                  # R = P * t^2 , R = w^2 prod (x - x_i)
        for y in oth:
            P *= (x - y)
        s = t * mp.sqrt(P)                            # sqrt(R)
        D = x * x - 2 * x + a_ * a_
        K = (x * x + a_ * a_) * w - a_ * m
        num = 4 * w * w * x * x * D - 4 * w * x * (x - 1) * K + lam * (x - 1)**2 - (eps - 1) * s * s
        return num / s**3 * 2 * rt * t / q**2
    e = mp.mpf("0.22")
    one = 1 - mp.mpf(10)**(-22)
    return mp.re(mp.quad(g, [-one, -mp.mpf("0.6"), -e, 1j * e, e, mp.mpf("0.6"), one])) / 2


print("3. a, m : single integral (B1), potential form, Weyl integral")
for a_, m in ((0, 80), ("0.5", 80), ("0.9", 80), ("0.9", -80), ("0.9", 40), ("0.99", 20)):
    L = mp.mpf("80.5")
    x, y = single_integral(L, m, a_, 8), W.eigenphase_shift(L, m, a_, 8, 1)
    z = Y.weyl_eigenphase(L, m, a_, 8)
    print("   ", a_, m, mp.nstr(x, 14), mp.nstr(y, 14), mp.nstr(z, 14))
    assert abs(x / y - 1) < 1e-9 and abs(z / y - 1) < 1e-9
