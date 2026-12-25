"""lambda^2 coefficient of the exit-direction centroid at second order in G, first order in a (M=1).
Scalar: Kerr s=0 radial equation at O(a) -> WKB through O(hbar^2) -> Weyl symbol of C=-2delta(L,Lz).
Light : add spin-dependent eigenphase, spheroidal mixing and projected-calculus terms."""
import sympy as sp
from sympy import Rational as R, pi, gamma
eps,r,w,L,m,a,h=sp.symbols('epsilon r omega L m a h',positive=True)
# ---------- radial equation, s=0, O(a), M->eps
D=r**2-2*eps*r
lam=(L**2-R(1,4)*h**2)-2*a*m*w                # lambda=l(l+1)-2 a m w ; L=l+1/2
G=r**4*w**2-2*a*m*w*r**2-lam*D+2*a*m*w*0
G=sp.expand(r**4*w**2-2*a*m*w*r**2-lam*D)      # (r^2 w - a m)^2 at O(a)
# z: d/dz = D d/dr ; R_zz + G R = 0.  x=ln r : z'=r/D ;  Q=G z'^2 + h^2 {z,x}/2
zp=r/D; Dx=lambda f:r*sp.diff(f,r)
Sch=Dx(Dx(zp)/zp)-R(1,2)*(Dx(zp)/zp)**2
Q=G*zp**2+h**2*Sch/2
Q=sp.series(sp.series(sp.expand(sp.simplify(Q)),eps,0,3).removeO(),a,0,2).removeO()
Q=sp.expand(Q); Q0=w**2*r**2-L**2
print('Q0 check',sp.simplify(Q.subs({eps:0,a:0,h:0})-Q0))
dQ=sp.expand(Q-Q0)
q=sp.symbols('q',positive=True)                # q=Q0
def fp(n,p):
    """f.p. int_{rt}^inf r^n (w^2 r^2-L^2)^(-p) dr/r , p half-integer"""
    return R(1,2)*w**(-n)*L**(n-2*p)*gamma(1-p)*gamma(p-R(n)/2)/gamma(1-R(n)/2)
def integrate(expr_terms):
    s=0
    for (n,p),c in expr_terms.items(): s+=c*fp(n,p)
    return sp.simplify(s)
def trunc(e,ho):
    e=sp.expand(e); out=0
    for t in sp.Add.make_args(e):
        if sp.degree(t,eps)<=2 and sp.degree(t,a)<=1 and sp.degree(t,h)<=ho: out+=t
    return out
def collect(poly,p,acc):
    for t in sp.Add.make_args(sp.expand(poly)):
        c,n=t.as_coeff_exponent(r)
        acc[(n,p)]=acc.get((n,p),0)+c
acc={}
# int sqrt(Q) dx : binomial expansion in dQ
pw=1
for j in range(0,5):
    pw=trunc(pw*(dQ if j else 1),2)
    collect(sp.binomial(R(1,2),j)*pw,sp.Integer(j)-R(1,2),acc)
# second WKB order: phase correction = - f.p.int Q_xx/(48 Q^{3/2}) dx
Qc=trunc(Q,0); dq=trunc(dQ,0); Qxx=trunc(Dx(Dx(Qc)),0)
pw=1
for j in range(0,5):
    pw=trunc(pw*(dq if j else 1),0)
    collect(trunc(-h**2*R(1,48)*sp.binomial(-R(3,2),j)*pw*Qxx,2),sp.Integer(j)+R(3,2),acc)
def coeff(e_pow,a_pow,h_pow):
    s=0
    for (n,p),c in acc.items():
        cc=sp.expand(c).coeff(eps,e_pow).coeff(a,a_pow).coeff(h,h_pow)
        if cc!=0:
            s+=cc*fp(n,p)
    return sp.simplify(2*s)
res={}
for ap in (0,1):
    for hp in (0,2):
        res[(2,ap,hp)]=coeff(2,ap,hp); print('2delta at M^2 a^%d h^%d:'%(ap,hp),res[(2,ap,hp)])
print('O(M a):',coeff(1,1,0),coeff(1,1,2),' expected exact -4 a m w^2/(l(l+1)) -> h^2 term', -4*a*m*w**2/L**4/4)
