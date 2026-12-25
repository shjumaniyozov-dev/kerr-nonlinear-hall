"""Helicity-even O(hbar^2) velocity linear in J (gravitomagnetic nonlinear Hall velocity).

  xdot_J = dH2/dp - (1/2p^2) grad[ph.(curl w)] x ph ,   H2 = -(1/8p)(ph.grad)^2 (ph.w)

1. closed form in the equatorial plane:
   (3 J/4 p^2 r^4) [ (13 chi^2 - 20 chi^4 - 1) phi_hat - 4 q chi (2 - 5 chi^2) r_hat ]
2. it integrates to zero along any straight ray
3. static counterpart, H2 = -(1/8p)(ph.grad)^2 (-2M/r):  (M/4p^2 r^3)[6 chi r_hat + (1-9 chi^2) ph]
"""
import sympy as sp

x = sp.symbols("x y z", real=True)
p = sp.symbols("p1:4", real=True)
J, M = sp.symbols("J M", positive=True)
r = sp.sqrt(sum(q * q for q in x))
pp = sp.sqrt(sum(q * q for q in p))
ph = [q / pp for q in p]
R = range(3)
w = [-2 * J * x[1] / r**3, 2 * J * x[0] / r**3, sp.Integer(0)]
along = lambda f: sum(ph[k] * sp.diff(f, x[k]) for k in R)
curl = [sp.diff(w[2], x[1]) - sp.diff(w[1], x[2]), sp.diff(w[0], x[2]) - sp.diff(w[2], x[0]),
        sp.diff(w[1], x[0]) - sp.diff(w[0], x[1])]
H2J = -along(along(sum(ph[k] * w[k] for k in R))) / (8 * pp)
H2M = -along(along(-2 * M / r)) / (8 * pp)
far = sum(ph[k] * curl[k] for k in R)
g = [sp.diff(far, q) for q in x]
cr = [g[1] * ph[2] - g[2] * ph[1], g[2] * ph[0] - g[0] * ph[2], g[0] * ph[1] - g[1] * ph[0]]
vJ = [sp.diff(H2J, p[k]) - cr[k] / (2 * pp**2) for k in R]
vM = [sp.diff(H2M, p[k]) for k in R]

rh = [q / r for q in x]
fh = [-x[1] / r, x[0] / r, 0]
chi = sum(ph[k] * rh[k] for k in R)
q = sum(ph[k] * fh[k] for k in R)
closed = [3 * J / (4 * pp**2 * r**4) * ((13 * chi**2 - 20 * chi**4 - 1) * fh[k]
          - 4 * q * chi * (2 - 5 * chi**2) * rh[k]) for k in R]
closedM = [M / (4 * pp**2 * r**3) * (6 * chi * rh[k] + (1 - 9 * chi**2) * ph[k]) for k in R]
for pt in (((3, 4), (5, 12)), ((-8, 15), (4, -3)), ((7, -24), (-20, 21))):
    s = {x[0]: pt[0][0], x[1]: pt[0][1], x[2]: 0, p[0]: pt[1][0], p[1]: pt[1][1], p[2]: 0}
    assert all(sp.simplify((vJ[k] - closed[k]).subs(s)) == 0 for k in R)
    assert all(sp.simplify((vM[k] - closedM[k]).subs(s)) == 0 for k in R)
print("closed forms: exact agreement at three rational points")
t = sp.symbols("t", real=True)
ray = {x[0]: t, x[1]: -1, x[2]: sp.Rational(1, 3), p[0]: 1, p[1]: 0, p[2]: 0}
for name, v in (("J", vJ), ("M", vM)):
    print("integral of the velocity along an inclined ray, part", name, ":",
          [sp.integrate(sp.simplify(v[k].subs(ray)), (t, -sp.oo, sp.oo)) for k in R])
