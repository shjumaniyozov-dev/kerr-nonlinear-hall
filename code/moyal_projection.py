"""Second-order (O(hbar^2)) band projection of the Maxwell Hamiltonian

        H = sqrt(M) (S.p) sqrt(M),   M = v(x) + S.w(x),

on the positive-helicity photon band, by Moyal (star-product) block
diagonalization, to first order in the frame-dragging velocity w and all
orders in v.  Everything is evaluated at x = 0, p = (0,0,1), v(0) = 1; the
general expression follows by covariance and scaling.

The effective Hamiltonian at that point is multilinear in the Taylor
coefficients of v and w.  Each coefficient is obtained exactly (Gaussian
rationals) by switching on one monomial at a time.
"""
from fractions import Fraction as Fr
from itertools import product
from sympy import LeviCivita

NV = 7                      # x1 x2 x3 q1 q2 q3 e ; p = (q1,q2,1+q3), e tracks w


class GQ:
    """Gaussian rational."""
    __slots__ = ("a", "b")

    def __init__(s, a, b=0):
        s.a = Fr(a)
        s.b = Fr(b)

    def __add__(s, o): return GQ(s.a + o.a, s.b + o.b)
    def __mul__(s, o): return GQ(s.a * o.a - s.b * o.b, s.a * o.b + s.b * o.a)
    def zero(s): return s.a == 0 and s.b == 0
    def __repr__(s): return "(%s%+si)" % (s.a, s.b)


def ok(m):
    return m[0] + m[1] + m[2] <= 2 and m[3] + m[4] + m[5] <= 2 and m[6] <= 1


def pmul(A, B):
    r = {}
    for m, c in A.items():
        for n, d in B.items():
            k = tuple(i + j for i, j in zip(m, n))
            if ok(k):
                t = c * d
                r[k] = r[k] + t if k in r else t
    return {k: c for k, c in r.items() if not c.zero()}


def padd(A, B):
    r = dict(A)
    for k, c in B.items():
        r[k] = r[k] + c if k in r else c
    return {k: c for k, c in r.items() if not c.zero()}


def pscale(A, c):
    return {k: d * c for k, d in A.items()} if not c.zero() else {}


def pdiff(A, i):
    r = {}
    for m, c in A.items():
        if m[i]:
            n = list(m)
            n[i] -= 1
            r[tuple(n)] = c * GQ(m[i])
    return r


def const(a, b=0):
    c = GQ(a, b)
    return {} if c.zero() else {(0,) * NV: c}


def var(i):
    m = [0] * NV
    m[i] = 1
    return {tuple(m): GQ(1)}


def ppow(f, al, n=4):
    """(1+u)^al, truncated."""
    u = padd(f, const(-1))
    res = const(1)
    term = const(1)
    c = Fr(1)
    for k in range(1, n + 1):
        term = pmul(term, u)
        c = c * (Fr(al) - k + 1) / k
        res = padd(res, pscale(term, GQ(c)))
    return res


R3 = range(3)


def mm(A, B):
    out = [[{} for _ in R3] for _ in R3]
    for i in R3:
        for j in R3:
            t = {}
            for k in R3:
                if A[i][k] and B[k][j]:
                    t = padd(t, pmul(A[i][k], B[k][j]))
            out[i][j] = t
    return out


def ma(A, B): return [[padd(A[i][j], B[i][j]) for j in R3] for i in R3]
def ms(A, c): return [[pscale(A[i][j], c) for j in R3] for i in R3]
def md(A, v): return [[pdiff(A[i][j], v) for j in R3] for i in R3]
def zero(): return [[{} for _ in R3] for _ in R3]
def isz(A): return not any(A[i][j] for i in R3 for j in R3)
def ident(f): return [[f if i == j else {} for j in R3] for i in R3]


def star0(A, B, nmax):
    """[order 0, 1, 2] of the matrix Moyal product."""
    out = [mm(A, B), zero(), zero()]
    if nmax >= 1:
        Ax = [md(A, a) for a in R3]
        Aq = [md(A, a + 3) for a in R3]
        Bx = [md(B, a) for a in R3]
        Bq = [md(B, a + 3) for a in R3]
        o = zero()
        for a in R3:
            o = ma(o, mm(Ax[a], Bq[a]))
            o = ma(o, ms(mm(Aq[a], Bx[a]), GQ(-1)))
        out[1] = ms(o, GQ(0, Fr(1, 2)))
        if nmax >= 2:
            o = zero()
            for a in R3:
                for b in R3:
                    o = ma(o, mm(md(Ax[a], b), md(Bq[a], b + 3)))
                    o = ma(o, ms(mm(md(Ax[a], b + 3), md(Bq[a], b)), GQ(-2)))
                    o = ma(o, mm(md(Aq[a], b + 3), md(Bx[a], b)))
            out[2] = ms(o, GQ(Fr(-1, 8)))
    return out


def star(A, B):
    out = [zero(), zero(), zero()]
    for a in range(3):
        if isz(A[a]):
            continue
        for b in range(3 - a):
            if isz(B[b]):
                continue
            s = star0(A[a], B[b], 2 - a - b)
            for c in range(3 - a - b):
                out[a + b + c] = ma(out[a + b + c], s[c])
    return out


def lin(A): return [A, zero(), zero()]


ONE = const(1)
P = [var(3), var(4), padd(ONE, var(5))]
S = [[[const(0, -int(LeviCivita(a, j, k))) for k in R3] for j in R3] for a in R3]


def smat(vec):
    out = zero()
    for a in R3:
        out = ma(out, [[pmul(S[a][j][k], vec[a]) for k in R3] for j in R3])
    return out


p2 = {}
for a in R3:
    p2 = padd(p2, pmul(P[a], P[a]))
ip = ppow(p2, Fr(-1, 2))
Sp = smat(P)
n = [pmul(P[a], ip) for a in R3]
c1 = pscale(ppow(pscale(padd(ONE, n[2]), GQ(Fr(1, 2))), -1), GQ(Fr(1, 2)))
kx, ky = pscale(n[1], GQ(-1)), n[0]
Kx = [[{}, {}, ky], [{}, {}, pscale(kx, GQ(-1))], [pscale(ky, GQ(-1)), kx, {}]]
Rot = ma(ma(ident(ONE), Kx), [[pmul(c, c1) for c in r] for r in mm(Kx, Kx)])
RotT = [[Rot[j][i] for j in R3] for i in R3]
C = [[ONE, ONE, {}], [const(0, 1), const(0, -1), {}], [{}, {}, ONE]]
h2_ = GQ(Fr(1, 2))
Ci = [[const(Fr(1, 2)), const(0, Fr(-1, 2)), {}],
      [const(Fr(1, 2)), const(0, Fr(1, 2)), {}], [{}, {}, ONE]]
V = mm(Rot, C)
Vi = mm(Ci, RotT)
LAM = [1, -1, 0]


def project(v, w):
    """v: polynomial (dict) with v(0)=1 ; w: list of three polynomials.
    Returns (h0, h1, h2) at the origin, each a dict {power of e: GQ}."""
    e = var(6)
    sv, isv, iv = ppow(v, Fr(1, 2)), ppow(v, Fr(-1, 2)), ppow(v, -1)
    half_w = [pscale(pmul(pmul(isv, w[a]), e), h2_) for a in R3]
    rootM = ma(ident(sv), smat(half_w))
    H = star(star(lin(rootM), lin(Sp)), lin(rootM))
    Hr = mm(Vi, mm(H[0], V))
    Km = zero()
    for i in R3:
        for j in R3:
            if i != j:
                Km[i][j] = pscale(pmul(pmul(Hr[i][j], iv), ip), GQ(Fr(1, LAM[j] - LAM[i])))
    U0 = mm(V, ma(ident(ONE), Km))
    U0d = mm(ma(ident(ONE), ms(Km, GQ(-1))), Vi)
    N = star(lin(U0d), lin(U0))
    u = [zero(), N[1], N[2]]
    uu = star(u, u)
    T = [ident(ONE), ms(u[1], GQ(Fr(-1, 2))),
         ma(ms(u[2], GQ(Fr(-1, 2))), ms(uu[2], GQ(Fr(3, 8))))]
    U = star(lin(U0), T)
    Ud = star(T, lin(U0d))
    Ht = star(star(Ud, H), U)

    def at0(f):
        return {k: f[(0,) * 6 + (k,)] for k in (0, 1) if (0,) * 6 + (k,) in f}

    def g(d, k): return d.get(k, GQ(0))
    h0 = at0(Ht[0][0][0])
    h1 = at0(Ht[1][0][0])
    h2 = at0(Ht[2][0][0])
    for j in (1, 2):
        A, B = at0(Ht[1][0][j]), at0(Ht[1][j][0])
        Ej = at0(Ht[0][j][j])
        d0 = g(h0, 0).a - g(Ej, 0).a
        d1 = g(h0, 1).a - g(Ej, 1).a
        t0 = g(A, 0) * g(B, 0)
        t1 = g(A, 0) * g(B, 1) + g(A, 1) * g(B, 0)
        h2[0] = g(h2, 0) + t0 * GQ(1 / d0)
        h2[1] = g(h2, 1) + t1 * GQ(1 / d0) + t0 * GQ(-d1 / d0 ** 2)
    return h0, h1, h2


def xpoly(c0, c1=None, c2=None):
    """c0 + c1_i x_i + (1/2) c2_ij x_i x_j (c2 symmetric)."""
    f = const(c0)
    if c1:
        for i in R3:
            f = padd(f, pscale(var(i), GQ(c1[i])))
    if c2:
        for i in R3:
            for j in R3:
                f = padd(f, pscale(pmul(var(i), var(j)), GQ(Fr(c2[i][j]) / 2)))
    return f


if __name__ == "__main__":
    # coefficient table of the O(hbar^2) band energy (p along z, v(0) = 1)
    z3 = [0, 0, 0]
    unit = lambda i: [1 if k == i else 0 for k in R3]
    sym = lambda i, j: [[1 if (a, b) in ((i, j), (j, i)) else 0 for b in R3] for a in R3]
    flat = [xpoly(0)] * 3
    print("static terms of h2 (units hbar^2/p):")
    for i, j in ((0, 0), (1, 1), (2, 2)):
        print("  d%d d%d v          :" % (i + 1, j + 1), project(xpoly(1, z3, sym(i, j)), flat)[2].get(0, GQ(0)).a)
    for i in R3:
        print("  (d%d v)^2 / v     :" % (i + 1), project(xpoly(1, unit(i)), flat)[2].get(0, GQ(0)).a)
    print("frame-dragging terms of h2 (units hbar^2/p):")
    for i in (0, 1):
        w = [xpoly(0)] * 3
        w[i] = xpoly(0, None, sym(i, 2))
        print("  d3 d%d w%d         :" % (i + 1, i + 1), project(xpoly(1), w)[2].get(1, GQ(0)).a)
        w = [xpoly(0)] * 3
        w[2] = xpoly(0, unit(i))
        print("  d%d v d%d w3       :" % (i + 1, i + 1), project(xpoly(1, unit(i)), w)[2].get(1, GQ(0)).a
              - project(xpoly(1), w)[2].get(1, GQ(0)).a)
        w = [xpoly(0)] * 3
        w[i] = xpoly(1)
        print("  w%d d%d d3 v       :" % (i + 1, i + 1),
              project(xpoly(1, z3, sym(i, 2)), w)[2].get(1, GQ(0)).a)
        w = [xpoly(0)] * 3
        w[2] = xpoly(1)
        print("  w3 (d%d v)^2      :" % (i + 1), project(xpoly(1, unit(i)), w)[2].get(1, GQ(0)).a)
