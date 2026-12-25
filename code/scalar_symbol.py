"""Weyl symbols through hbar^2 of C(L^,Lz^)k^p and the total scalar lambda^2 exit shift.  M=1."""
import sympy as sp, itertools
from sympy import Rational as R, pi
X=sp.symbols('x y z',real=True); K=sp.symbols('p q u',real=True); V=X+K
b,w,a,h=sp.symbols('b omega a h',positive=True)
k2=sum(t*t for t in K); L=sp.Matrix(X).cross(sp.Matrix(K)); L2=sp.expand(L.dot(L)); Lz=-L[2]
pt={X[0]:0,X[1]:b,X[2]:0,K[0]:w,K[1]:0,K[2]:0}
def lam(f,g,n):
    s=0
    for idx in itertools.product(range(6),repeat=n):
        F=f;G=g;sg=1
        for i in idx:
            if i<3: F=sp.diff(F,X[i]);G=sp.diff(G,K[i])
            else: F=sp.diff(F,K[i-3]);G=sp.diff(G,X[i-3]);sg=-sg
            if F==0 or G==0: break
        if F!=0 and G!=0: s+=sg*F*G
    return sp.expand(s)
def star2(f,g): return -R(1,8)*lam(f,g,2)     # hbar^2 part of symmetric (commuting) product
A0=L2; A2=-R(5,4)                             # symbol of L^2+1/4 is A0+h^2 A2
AA=star2(A0,A0)                               # (A*A)_2
AAA=sp.expand(star2(A0**2,A0)+AA*A0)-0        # (A*A*A)_2 without A2 pieces
# first-order (Poisson) terms vanish since everything commutes with A0
def fA(f):
    """hbar^2 part of the symbol of f(L^2_op) ; f(t) lambda"""
    t=sp.symbols('t',positive=True); f0=f(t)
    c2=AA; c3=sp.expand(AAA-3*A0*AA)
    return lambda:(sp.diff(f0,t).subs(t,A0)*A2+sp.diff(f0,t,2).subs(t,A0)/2*c2+sp.diff(f0,t,3).subs(t,A0)/6*c3)
def symbol(pk,f,withLz):
    """operator |k|^pk * [Lz] * f(L^2op): returns (leading, hbar^2) phase-space functions"""
    t=sp.symbols('t',positive=True)
    lead=f(A0); corr=fA(f)()
    if withLz:
        corr=Lz*corr+star2(Lz,lead); lead=Lz*lead
    if pk:
        kk=k2**R(pk,2); corr=kk*corr+star2(kk,lead); lead=kk*lead
    return lead,corr
at=lambda e:sp.simplify(sp.simplify(e.subs(pt)))
dy=lambda e:sp.diff(e,X[1])
# check at O(G): symbols of C1 have no hbar^2 part
half=R(1,2)
l1,c1=symbol(1,lambda t:4*half*sp.log(t),False)           # 4 k ln L ; exact phase psi(l+1)=ln L+1/(24 L^2)
c1x=c1+sp.diff(0,b)
l1b=symbol(1,lambda t:4*R(1,24)/t,False)[0]
print('O(M) symbol hbar^2 part:',at(c1+l1b))
lj,cj=symbol(2,lambda t:4*a/t,True); ljb=symbol(2,lambda t:a/t**2,True)[0]
print('O(Ma) symbol hbar^2 part:',at(cj+ljb))
# O(M^2)
C2l,C2c=symbol(2,lambda t:-R(15,4)*pi*t**(-half),False); C2b=symbol(2,lambda t:-pi/16*t**(-R(3,2)),False)[0]
C3l,C3c=symbol(3,lambda t:5*pi*a*t**(-R(3,2)),True); C3b=symbol(3,lambda t:2*pi*a*t**(-R(5,2)),True)[0]
s0=at(C2c+C2b); s1=at(C3c+C3b)
print('scalar generator hbar^2, M^2:',s0,' M^2 a:',s1)
# classical second-order kick as phase-space function, and the 1/k ordering term
PB=lambda f,g: sum(sp.diff(f,X[i])*sp.diff(g,K[i])-sp.diff(f,K[i])*sp.diff(g,X[i]) for i in range(3))
C1M=4*sp.sqrt(k2)*half*sp.log(L2/k2); C1J=4*a*k2*Lz/L2
g0=-dy(C2l)+half*PB(C1M,dy(C1M)); g1=-dy(C3l)+half*(PB(C1M,dy(C1J))+PB(C1J,dy(C1M)))
print('GO kick/omega:',at(g0/w),at(g1/w))
def lapl(e): return sum(sp.diff(e,q,2) for q in X)
o0=at(lapl(g0)/(8*w**3)); o1=at(lapl(g1)/(8*w**3))
print('ordering term (energy weight):',o0,o1)
dyn0=sp.simplify(-sp.diff(s0,b)/w);dyn1=sp.simplify(-sp.diff(s1,b)/w)
print('dynamic scalar:',dyn0,dyn1)
print('TOTAL scalar n_y shift:',sp.simplify(dyn0+o0),sp.simplify(dyn1+o1))
print('TOTAL light n_y shift :',sp.simplify(dyn0+o0+R(63,16)*pi/(w**2*b**4)),sp.simplify(dyn1+o1-18*pi*a/(w**2*b**5)))
