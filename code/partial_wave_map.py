"""From Kerr eigenphases to the phase of the scattering amplitude at fixed angle.

Everything is expanded to O(1/omega), O(a) and O(G^2); equatorial scattering,
a > 0 prograde.  Units M = 1 factor kept explicit.  See End Matter.
"""
import sympy as sp

M, a, b, w, s, g = sp.symbols('M a b omega s g', positive=True)   # g counts powers of G
u, mu = sp.symbols('u mu', positive=True)
pi = sp.pi

# ---- K(mu) = int_0^{u_t} u du (1-u^2+2 mu u^3)^(-1/2) = 1 + 3 pi mu/4 + ...
# finite-part expansion:  d/dmu -> -(1/2) int u * 2 u^3 (1-u^2)^(-3/2), by analytic continuation
al = sp.symbols('alpha')
beta = lambda p, q: sp.gamma(p) * sp.gamma(q) / sp.gamma(p + q)
# int_0^1 u^n (1-u^2)^(-1/2-k) du = (1/2) B((n+1)/2, 1/2-k)
I = lambda n, k: sp.simplify(beta(sp.Rational(n + 1, 2), sp.Rational(1, 2) - k) / 2)
K0, K1 = I(1, 0), sp.simplify(-I(4, 1))
print('K(mu) = %s + (%s) mu + ...' % (K0, K1))
assert K0 == 1 and sp.simplify(K1 - 3 * pi / 4) == 0

# ---- geodesic radial phase W(L,m) = 2 int Q dr_*, part linear in a:  W_a = a m chi1(L)
L, m = sp.symbols('L m', positive=True)
J0 = I(1, 0) + g * (M * w / L) * (-I(4, 1) + 2 * I(2, 0))       # u (1+2 M u/b)/sqrt(1-u^2+2 mu u^3)
chi1 = sp.expand(-4 * g * M * w**2 / L**2 * J0)
print('chi1 =', chi1)
# static deflection angle of a null ray to O(G^2)
theta0 = lambda bb: 4 * g * M / bb + sp.Rational(15, 4) * pi * g**2 * M**2 / bb**2
# total deflection angle, theta = - d/dL [W_0 + a L chi1]
th_a = -sp.diff(a * L * chi1, L)
b_ = L / w
theta = theta0(b_) + sp.expand(th_a)

# ---- eigenphase difference (photon - scalar), eq. (Delta)
mueff = g * M / b_ * (1 - 2 * a / b_)
Delta = 2 * g * M * s**2 / (w * b_**2) * (1 + sp.Rational(3, 4) * pi * mueff)
D0 = Delta.subs(a, 0)
T1 = sp.expand(Delta - D0)
# spheroidal mixing l -> l+-1 :  S contains  s a.p chi2,  chi2 = theta(b)/b ; its diagonal
# element s^2 a m chi2/L^2 does not act between equatorial directions and is removed
T2 = -a * s**2 / L * theta0(b_) / b_
# rotation functions d^l_ss: phase  L theta - (s^2/L) tan(theta/2)
tan = theta / 2 + theta**3 / 24
T3 = -a * chi1 * s**2 / (2 * L) * (1 + theta0(b_)**2 / 4)
T4 = -(s**2 / L) * tan
Phi = sp.expand(sp.expand(D0 + T1 + T2 + T3 + T4).subs(L, b * w))
for k in (1, 2):
    c = Phi.coeff(g, k)
    print('O(G^%d):' % k, sp.factor(sp.expand(c).coeff(a, 0)), '   O(a):', sp.factor(sp.expand(c).coeff(a, 1)))
c2 = sp.expand(Phi.coeff(g, 2))
res = sp.simplify(c2.coeff(a, 0) + a * c2.coeff(a, 1)
                  + sp.Rational(3, 8) * pi * s**2 * M**2 / (w * b**3) * (1 - 2 * a / b))
print('Phi + (3 pi s^2/8) M^2 (1-2a/b)/(omega b^3) =', res)
assert res == 0 and sp.simplify(Phi.coeff(g, 1).coeff(a, 0)) == 0 and sp.simplify(sp.expand(Phi.coeff(g, 1)).coeff(a, 1)) == 0
