"""Second post-Minkowskian (G^2) spin-induced phase of a photon passing a slowly
rotating hole, from the band-projected Maxwell Hamiltonian.

The phase of a scalar wave on the same metric is subtracted.  Units G=c=hbar=1,
isotropic coordinates, J along +z, ray in the equatorial plane.
All integrals are done analytically with sympy.
"""
import sympy as sp

x, y, z = X = sp.symbols('x y z', real=True)
p1, p2, p3 = P = sp.symbols('p1:4', real=True)
M, J = sp.symbols('M J', real=True)
eps = sp.symbols('epsilon')
r = sp.sqrt(x**2 + y**2 + z**2)
pp = sp.sqrt(p1**2 + p2**2 + p3**2)
ph = [q / pp for q in P]
R3 = range(3)
b, om = sp.symbols('b omega', positive=True)
t, u = sp.symbols('t u', real=True)


def D(f, a): return sp.diff(f, X[a])
def Dp(f, a): return sp.diff(f, P[a])
def Pr(i, j): return (1 if i == j else 0) - ph[i] * ph[j]


rho = sp.symbols('rho', positive=True)


def orders(f, n=2):
    s = sp.series(f, eps, 0, n + 1).removeO()
    return [sp.expand(s).coeff(eps, k).subs(rho, r) for k in range(n + 1)]


uu = eps * M / (2 * rho)
Nf = (1 - uu) / (1 + uu)
psi = 1 + uu
v0, v1, v2 = orders(Nf / psi**2)
_, o1, o2 = orders(eps * 2 * J / (rho**3 * psi**6))
w1 = [-o1 * y, o1 * x, sp.Integer(0)]
w2 = [-o2 * y, o2 * x, sp.Integer(0)]


def dot(a, B): return sum(a[i] * B[i] for i in R3)
def dph(f): return sum(ph[k] * D(f, k) for k in R3)


def on(f, tt):
    """value on the straight equatorial ray with L_z = + b p (prograde)."""
    return sp.simplify(f.subs({x: tt, y: -b, z: 0, p1: om, p2: 0, p3: 0}, simultaneous=True))


# ----- photon band Hamiltonian at O(hbar^2): first and second order in G
def lead(f, wj):
    s = 0
    for i in R3:
        for j in R3:
            s += Pr(i, j) * (D(D(f, i), j) + dph(D(wj[j], i)))
    return s / (8 * pp)


h2g_1 = lead(v1, w1)
quad = sum(Pr(i, j) * (D(v1, i) * D(v1, j) + D(v1, i) * D(dot(w1, ph), j)
                       - w1[i] * D(dph(v1), j)) for i in R3 for j in R3) / (8 * pp)
h2g_2 = lead(v2, w2) + quad
# spin-orbit term, h1 = (s/2) phat . curl w   (s = +1)
curl = lambda W: [D(W[2], 1) - D(W[1], 2), D(W[0], 2) - D(W[2], 0), D(W[1], 0) - D(W[0], 1)]
h1_1 = dot(ph, curl(w1)) / 2

# ----- scalar wave: K = p_i v^2 p_i - sigma d_i(C d_i sigma), h = K^(1/2) (Moyal)
sg = orders(sp.sqrt(Nf / psi**6))
Cc = orders(Nf * psi**2)


def scalar_h2():
    lapl = lambda f: sum(D(D(f, a), a) for a in R3)
    lperp = lambda f: sum(Pr(i, j) * D(D(f, i), j) for i in R3 for j in R3)
    T1 = -lapl(sg[1])
    T2 = -(lapl(sg[2]) + sg[1] * lapl(sg[1]) + sum(D(Cc[1] * D(sg[1], a), a) for a in R3))
    k1 = lapl(v1) / 2 + T1 + lperp(v1) / 4
    k2 = (lapl(v2) + v1 * lapl(v1) + sum(D(v1, a)**2 for a in R3)) / 2 + T2 \
        + (lperp(v2) + v1 * lperp(v1)) / 4 - dph(v1)**2 / 4
    return k1 / (2 * pp), (k2 - v1 * k1) / (2 * pp)


def pb(f, g): return sum(D(f, a) * Dp(g, a) - Dp(f, a) * D(g, a) for a in R3)


def scalar_drag():
    """Frame dragging in the canonical (Klein-Gordon-norm) scalar Hamiltonian:
    h = K^(1/2) + (1/2)(K^(1/4) W K^(-1/4) + h.c.),  W = w.p , linear in w.
    Its O(hbar^2) part is -(1/2){L,{L,W}} with L = ln(v p)/2: a second time
    derivative along the static ray, because {L,.} = {vp,.}/(2vp)."""
    L0, L1 = sp.log(pp) / 2, v1 / 2
    W1, W2 = dot(w1, P), dot(w2, P)
    a = -pb(L0, pb(L0, W1)) / 2
    c = -(pb(L0, pb(L0, W2)) + pb(L1, pb(L0, W1)) + pb(L0, pb(L1, W1))) / 2
    return a, c


h2s_1, h2s_2 = scalar_h2()
drag_1, drag_2 = scalar_drag()
d1 = h2g_1 - h2s_1 - drag_1
d2 = h2g_2 - h2s_2 - drag_2


def vanishes(f):
    """exact zero test at three rational points with rational |x| and |p|."""
    pts = [((2, 3, 6), (1, 2, 2)), ((-4, 4, 7), (6, -2, 3)), ((1, -4, 8), (2, 6, -9))]
    return all(sp.simplify(f.subs(dict(zip(X, q)) | dict(zip(P, k)), simultaneous=True)) == 0
               for q, k in pts)


# ---------------------------------------------------------------- integrals
# With t = b tan(theta) every integrand is a trigonometric polynomial; the
# single and time-ordered double integrals are then done exactly mode by mode.
Q = sp.Rational
th = sp.symbols('theta', real=True)


def _terms(f, var):
    """f(var) with b = omega = 1 -> list of (coef, i, n) for var^i/(1+var^2)^(n/2)."""
    R = sp.symbols('R', positive=True)
    f = sp.expand(sp.powdenest(sp.expand(f.subs({b: 1, om: 1})), force=True))
    f = sp.together(f)
    f = f.subs(sp.sqrt(var**2 + 1), R)
    f = sp.simplify(f.subs(var**2 + 1, R**2))
    num, den = sp.fraction(sp.together(f))
    den = sp.factor(sp.expand(den).subs(var, sp.sqrt(R**2 - 1)))
    den = sp.expand(sp.simplify(den))
    n = sp.degree(den, R)
    c = sp.simplify(den / R**n)
    num = sp.Poly(sp.expand(num), var, R)
    return [(co / c, i, n - k) for (i, k), co in num.terms()]


def _modes(i, n):
    """sin^i cos^(n-i) as {k: coef} meaning sum coef e^{i k theta}."""
    m = {0: sp.Integer(1)}
    for _ in range(i):
        q = {}
        for k, c in m.items():
            q[k + 1] = q.get(k + 1, 0) + c / (2 * sp.I)
            q[k - 1] = q.get(k - 1, 0) - c / (2 * sp.I)
        m = q
    for _ in range(n - i):
        q = {}
        for k, c in m.items():
            q[k + 1] = q.get(k + 1, 0) + c / 2
            q[k - 1] = q.get(k - 1, 0) + c / 2
        m = q
    return m


E_ = lambda k, s_: sp.I**(k * s_)                    # e^{i k s pi/2}


def single(f, var=t):
    tot = 0
    for c, i, n in _terms(f, var):
        assert n - i - 2 >= 0, "divergent integral"
        for k, a in _modes(i, n - 2).items():
            tot += c * a * (sp.pi if k == 0 else (E_(k, 1) - E_(k, -1)) / (sp.I * k))
    return sp.expand(sp.simplify(tot))


def double(FG):
    """int_{t>u} sum F(t) G(u) for a list of factorised pairs."""
    tot = 0
    for F, G in FG:
        for c, i, n in _terms(F, t):
            assert n - i - 2 >= 0, "not a trigonometric polynomial"
            A = _modes(i, n - 2)
            for d, j, m in _terms(G, u):
                assert m - j - 2 >= 0, "not a trigonometric polynomial"
                B = _modes(j, m - 2)
                for k, a in A.items():
                    for l, g_ in B.items():
                        w_ = c * d * a * g_
                        if l != 0:
                            # (e^{i l th} - e^{-i l pi/2})/(i l)
                            q = k + l
                            I1 = sp.pi if q == 0 else (E_(q, 1) - E_(q, -1)) / (sp.I * q)
                            I2 = sp.pi if k == 0 else (E_(k, 1) - E_(k, -1)) / (sp.I * k)
                            tot += w_ * (I1 - E_(l, -1) * I2) / (sp.I * l)
                        else:
                            # (theta + pi/2)
                            if k == 0:
                                tot += w_ * sp.pi**2 / 2
                            else:
                                I2 = (E_(k, 1) - E_(k, -1)) / (sp.I * k)
                                I3 = sp.pi / 2 * (E_(k, 1) + E_(k, -1)) / (sp.I * k) \
                                    - I2 / (sp.I * k)
                                tot += w_ * (I3 + sp.pi / 2 * I2)
    return sp.expand(sp.simplify(tot))


def bending(V, Qt):
    """Second-order Magnus term -(1/2) int int_{t>u} [{V(t),q(u)} + {q(t),V(u)}]
    for q = phat.grad Qt.  Because q(t) = d Qt/dt along the free ray, one time
    integral is trivial and the term equals - int dt {V, Qt} at equal times."""
    br = sum(D(V, a) * Dp(Qt, a) - Dp(V, a) * D(Qt, a) for a in R3)
    return -single(on(br, t))


def berry(A, B):
    """- (1/2) int int_{t>u} [ {A(t),B(u)} + {B(t),A(u)} ] with the Berry-monopole
    bracket {x_i,x_j} = - s eps_ijk p_k/p^3 (s = +1, p along x)."""
    def pairs(F, G):
        f1 = [on(D(F, a), t) for a in R3]
        g1 = [on(D(G, a), t).subs(t, u) for a in R3]
        return [(-f1[1] / om, g1[2] / om), (f1[2] / om, g1[1] / om)]
    P_ = [(sp.simplify(q), sp.simplify(k)) for q, k in pairs(A, B) + pairs(B, A)]
    return -Q(1, 2) * double([q for q in P_ if q[0] != 0 and q[1] != 0])


def split(e):
    e = sp.expand(e)
    return e.coeff(M, 2).coeff(J, 0), e.coeff(M, 1).coeff(J, 1)


if __name__ == '__main__':
    assert vanishes(d1)
    print('O(G): photon and scalar band Hamiltonians coincide at O(hbar^2)')
    V0 = v1 * pp + dot(w1, P)
    met = split(-single(on(d2, t)))
    ber = split(berry(V0, h1_1))
    print('coefficients of  M^2/(omega b^3)  and  M J/(omega b^4):')
    print('quantum metric (local)          :', met)
    print('Berry curvature x spin-vorticity:', ber)
    tot = [sp.simplify(met[k] + ber[k]) for k in (0, 1)]
    print('total                           :', tot)
    assert tot == [-3 * sp.pi / 8, 3 * sp.pi / 4]
