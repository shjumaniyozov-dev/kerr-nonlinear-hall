"""Medium form of Maxwell's equations for ds^2 = -N^2 dt^2 + psi^4 (dx - w dt)^2.

With E_i = F_{i0}, B^i = eps_ijk F_jk/2, D^i = sqrt(-g) F^{0i}*(-1), H_i = eps_ijk sqrt(-g) F^{jk}/2
the covariant equations are curl E = -dB/dt, curl H = dD/dt, div B = div D = 0, and
the metric enters through  E = v D - w x B ,  H = v B + w x D ,  v = N/psi^2 .
Checked for arbitrary (not small) w.  Then F = D + iB gives
i dF/dt = curl(v F + i w x F) = (S.p)(v + S.w) F .
"""
import sympy as sp

N, psi = sp.symbols("N psi", positive=True)
w = sp.symbols("w1:4", real=True)
E = sp.symbols("E1:4", real=True)
B = sp.symbols("B1:4", real=True)
eps = sp.LeviCivita
R = range(3)
g = sp.zeros(4)
g[0, 0] = -N**2 + psi**4 * sum(q * q for q in w)
for i in R:
    g[0, i + 1] = g[i + 1, 0] = -psi**4 * w[i]
    g[i + 1, i + 1] = psi**4
sq = N * psi**6
assert sp.simplify(g.det() + sq**2) == 0
gi = g.inv()
F = sp.zeros(4)
for i in R:
    F[i + 1, 0], F[0, i + 1] = E[i], -E[i]
    for j in R:
        F[i + 1, j + 1] = sum(eps(i, j, k) * B[k] for k in R)
Fu = gi * F * gi.T
D = [sp.simplify(sq * Fu[0, i + 1]) for i in R]
H = [sp.simplify(sum(eps(i, j, k) * sq * Fu[j + 1, k + 1] for j in R for k in R) / 2) for i in R]
cross = lambda a, b: [sum(eps(i, j, k) * a[j] * b[k] for j in R for k in R) for i in R]
v = N / psi**2
r1 = [sp.simplify(E[i] - (v * D[i] - cross(w, B)[i])) for i in R]
r2 = [sp.simplify(H[i] - (v * B[i] + cross(w, D)[i])) for i in R]
print("E - (v D - w x B) =", r1, "   H - (v B + w x D) =", r2)
assert not any(r1) and not any(r2)
f = sp.symbols("f1:4")
Sw = [[-sp.I * sum(eps(a, j, k) * w[a] for a in R) for k in R] for j in R]
r3 = [sp.expand(sum(Sw[j][k] * f[k] for k in R) - sp.I * cross(w, f)[j]) for j in R]
assert not any(r3)
print("(S.w) F = i w x F : ok")
