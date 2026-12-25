"""Static hole at order G^2 (units M^2/(omega b^3), G = c = hbar = 1): photon and
minimally coupled scalar, each measured from the Weyl-ordered Hamiltonian v|p|,
their difference (the spin-induced phase), and the c-number-force action

    -(1/2) int G_ij dp_i dp_j dt ,  G_ij = (delta-pp)/(v p^3) ,  dp = -p grad v .
"""
import sympy as sp
import eikonal_2pm as E

nJ = lambda e: e.subs(E.J, 0)
f = lambda e: sp.simplify(E.single(E.on(nJ(e), E.t)) / E.M**2)
lap = lambda g: sum(E.D(E.D(g, a), a) for a in E.R3)
V0 = E.v1 * E.pp
Q = -E.dph(E.v1) / (8 * E.pp)          # O(G): h2 = phat.grad Q for photon and scalar alike
assert E.vanishes(nJ(E.h2g_1) - E.dph(Q)) and E.vanishes(nJ(E.h2s_1) - E.dph(Q))
bend = sp.simplify(E.bending(V0, Q) / E.M**2)
photon, scalar = bend - f(E.h2g_2), bend - f(E.h2s_2)
print("photon - Weyl v|p|      :", photon)
print("  = -(1/8p) int lap v dt:", -f(lap(E.v2) / (8 * E.pp)))
print("scalar - Weyl v|p|      :", scalar)
spin = sp.simplify(photon - scalar)
print("spin-induced phase      :", spin)
perp2 = sum(E.Pr(i, j) * E.D(E.v1, i) * E.D(E.v1, j) for i in E.R3 for j in E.R3)
cnum = -f(perp2 / (2 * E.pp))
print("c-number-force action   :", cnum, "  ratio:", sp.simplify(cnum / spin))
assert spin == -3 * sp.pi / 8 and sp.simplify(cnum / spin) == 2
