"""Check of the covariant O(hbar), O(hbar^2) band Hamiltonian, Eqs. (5)-(6) of the
Letter, against the exact Moyal projection for random Taylor coefficients of v
and w (all monomials switched on together).  p = zhat, v(0) = 1."""
import random
from fractions import Fraction as F
import moyal_projection as mp

random.seed(7)
R3 = range(3)
rnd = lambda: F(random.randint(-9, 9), random.randint(1, 7))


def sym():
    c = [[0] * 3 for _ in R3]
    for i in R3:
        for j in range(i, 3):
            c[i][j] = c[j][i] = rnd()
    return c


for trial in range(4):
    dv, ddv = [rnd() for _ in R3], sym()
    w0 = [rnd() for _ in R3]
    dw = [[rnd() for _ in R3] for _ in R3]           # dw[i][j] = d_j w_i
    ddw = [sym() for _ in R3]                         # ddw[i][j][k] = d_j d_k w_i
    dw[2][2] = -dw[0][0] - dw[1][1]                   # div w = 0 (and its gradient)
    for k in R3:
        ddw[2][2][k] = ddw[2][k][2] = -ddw[0][0][k] - ddw[1][1][k]
    v = mp.xpoly(1, dv, ddv)
    w = [mp.xpoly(w0[i], dw[i], ddw[i]) for i in R3]
    h0, h1, h2 = mp.project(v, w)
    P = [1, 1, 0]                                     # transverse projector = 2 p^2 g_ij
    stat = sum(P[i] * (ddv[i][i] + dv[i] * dv[i]) for i in R3) / F(8)
    W = sum(P[i] * (ddw[i][2][i] + dv[i] * dw[2][i] - w0[i] * ddv[2][i] - w0[2] * dv[i] ** 2)
            for i in R3) / F(8)
    c1 = (dw[1][0] - dw[0][1]) / F(2)
    z = mp.GQ(0)
    assert h0[0].a == 1 and h0[1].a == w0[2]
    assert h1.get(0, z).a == 0 and h1.get(1, z).a == c1 and h1.get(1, z).b == 0
    assert h2[0].a == stat and h2[1].a == W and h2[0].b == 0 == h2[1].b
    print("trial", trial, "exact agreement:  h1 =", c1, "  h2 =", stat, "+ e *", W)
