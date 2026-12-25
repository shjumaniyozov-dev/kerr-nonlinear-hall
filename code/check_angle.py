"""Exit-angle change from the phase at fixed direction, and its check on the
trajectory equations of Akiba and Yamamoto (G = c = hbar = 1, ray at y = +b)."""
import sympy as sp
t, q = sp.symbols('t q', real=True)
b, w, M, a = sp.symbols('b omega M a', positive=True)
Phi = -3*sp.pi*M**2/(8*w*b**3)*(1 - 2*a/b)
angle = sp.diff(Phi, b)/w
assert sp.simplify(angle - 9*sp.pi*M**2/(8*w**2*b**4)*(1 - 8*a/(3*b))) == 0
print("photon - scalar exit angle (s = 1):", sp.expand(angle))
# exact-in-a second-order phase, Eq. (13): same first-order expansion
P13 = -3*sp.pi*M**2/(8*w)*(b - a)**sp.Rational(-1, 2)*(b + a)**sp.Rational(-5, 2)
assert sp.simplify(sp.series(sp.diff(P13, b)/w, a, 0, 2).removeO() - angle) == 0
# velocity linear in the potential: 6M/(w^2 r^3) chi (chi p - rhat)
r = sp.sqrt(t**2 + b**2)
vy = -6*M*b*t/(w**2*r**5)
dy = 2*M*b/(w**2*r**3)
assert sp.simplify(sp.diff(dy, t) - vy) == 0 and sp.limit(dy, t, sp.oo) == 0
# change of the force -w dv/dy, v = 1 - 2M/r, caused by the displacement dy (t = b tan q)
f = -w*dy*sp.diff(2*M*sp.Symbol('y')/(t**2 + sp.Symbol('y')**2)**sp.Rational(3, 2), sp.Symbol('y')).subs(sp.Symbol('y'), b)
g = -4*M**2/(w*b**4)*(sp.cos(q)**4 - 3*sp.cos(q)**6)
for x in (0.3, 1.1):
    s = {b: 1.7, w: 2.3, M: 0.4}
    assert abs((f.subs(t, b*sp.tan(q))*b/sp.cos(q)**2 - g).subs(s).subs(q, x).evalf()) < 1e-12
kick = sp.integrate(sp.expand(g), (q, -sp.pi/2, sp.pi/2))
assert sp.simplify(kick - sp.diff(-3*sp.pi*M**2/(4*w*b**3), b)) == 0
print("c-number-force action: kick from trajectory = d(phase)/db =", sp.simplify(kick))
