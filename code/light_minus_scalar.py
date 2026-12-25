"""Light minus scalar wave: second-order generator in the projected calculus and the resulting exit shift.
Inputs: exact eigenphase difference Delta (Teukolsky), spheroidal mixing, quantum metric.  M=1, h^2=1.
C = -2 delta.  For generators F(A,Lz), A=L^2, the projected calculus subtracts (1/2) g_ij d_i d_j-type terms:
 -(1/2)[F_AA g(dA,dA)+2 F_Az g(dA,dLz)], with g(dA,dA)=2A, g(dA,dLz)=Lz on an equatorial ray."""
import sympy as sp
from sympy import Rational as R, pi
A,z,w,a,b,x,y=sp.symbols('A z omega a b x y',positive=True)
eq=lambda e:sp.simplify(sp.expand(e.subs({A:(w*b)**2,z:w*b})))
def extra(F): return -R(1,2)*(sp.diff(F,A,2)*2*A+2*sp.diff(F,A,z)*z)
def mixing(C0): return a*w*z*(sp.diff(C0,A)*2)/A            # g(L)=C0'(L)/L=2 dC0/dA ;  a w Lz g/L^2
mu=sp.symbols('mu')
Delta=sp.series(2/(w*(b**2-a**2))*(1+3*pi/4*(sp.sqrt(b-a)/(b+a)**R(3,2))),a,0,2).removeO()   # +O(G^3)
D1=2/(w*b**2); D2=sp.simplify(sp.expand(Delta-D1))
C1=2*w*sp.log(A); C1a=4*a*w**2*z/A
C2=-R(15,4)*pi*w**2/sp.sqrt(A); C2a=5*pi*a*w**3*z/A**R(3,2)
print('O(G)     static:',sp.simplify(-D1+eq(extra(C1))),'  rotation:',sp.simplify(eq(mixing(C1)+extra(C1a))))
s=sp.simplify(-D2.subs(a,0)+eq(extra(C2)))
r=sp.simplify(-(D2-D2.subs(a,0))+eq(mixing(C2)+extra(C2a)))
print('O(G^2) generator: static',s,'  rotation',r)
print('exit shift light-scalar: static',sp.factor(-sp.diff(s,b)/w),'  rotation',sp.factor(-sp.diff(r,b)/w))
# split into dynamical phase Phi and profile term
Phi=-R(3,8)*pi/(w*b**3)*(1-2*a/b); dyn=sp.expand(sp.diff(Phi,b)/w)
rho=sp.sqrt(x**2+y**2)
c2=-R(15,4)*pi/rho+5*pi*a*y/rho**3; n2=-sp.diff(c2,y)
prof=sp.simplify((-R(1,4)/w**2*(sp.diff(n2,x,2)+sp.diff(n2,y,2))).subs(x,0).subs(y,b))
print('dynamical part:',dyn,'   profile part -(1/2)g_ij d_i d_j n_GO:',sp.expand(prof))
print('sum check:',sp.simplify(dyn+prof+sp.diff(s+r,b)/w))
