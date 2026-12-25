"""Second-order (lambda^2) shift of the exit-direction centroid, analytic route.
Weyl calculus on R^6 (scalar) and projected calculus Q(f)=P Op(f) P (light).
M=1, hbar=1, omega=k.  Ray: x=(0,b,0), k=(k,0,0); L_z=-kb<0 so spin J=+a z is COUNTER-rotating
for this ray; we use sigma=-L_z direction, i.e. set spin along -z so that a>0 corotates."""
import sympy as sp, itertools
X=sp.symbols('x y z',real=True); K=sp.symbols('kx ky kz',real=True)
b,w,A=sp.symbols('b omega a',positive=True)
k2=sum(q*q for q in K); k=sp.sqrt(k2)
Lv=sp.Matrix(X).cross(sp.Matrix(K)); L2=sp.expand(Lv.dot(Lv)); Lz=-Lv[2]     # >0 on the ray
pt={X[0]:0,X[1]:b,X[2]:0,K[0]:w,K[1]:0,K[2]:0}
pi=sp.pi
def bid(f,g,n):
    """f Lambda^n g at the point, Lambda = <-dx.dk-> - <-dk.dx->"""
    s=0
    memo={}
    def D(h,tag,vs):
        key=(tag,tuple(sorted(map(str,vs))))
        if key not in memo:
            e=h
            for v in sorted(vs,key=str): e=sp.diff(e,v)
            memo[key]=sp.simplify(e.subs(pt))
        return memo[key]
    for idx in itertools.product(range(6),repeat=n):
        sg=1; fv=[];gv=[]
        for i in idx:
            if i<3: fv.append(X[i]);gv.append(K[i])
            else: fv.append(K[i-3]);gv.append(X[i-3]);sg=-sg
        u=D(f,'f',fv)
        if u!=0: s+=sg*u*D(g,'g',gv)
    return sp.simplify(s)
# classical generators C=-2 delta : C1 (exact symbols, O(G)), spin along the orbital axis
C1M=4*k*sp.log(sp.sqrt(L2)/k)
C1J=4*A*k**2*Lz/L2
def check_sign():
    return [sp.simplify(-sp.diff(c,X[1]).subs(pt)) for c in (C1M,C1J)]
print('first-order kick (M, J):',check_sign())      # -4k/b , +4 a k/b^2
# ---- Moyal part of (1/2){C1,d_y C1}
def moy(f,g): return -sp.Rational(1,24)*bid(f,g,3)
dy=lambda f: sp.diff(f,X[1])
m0=sp.Rational(1,2)*moy(C1M,dy(C1M))
m1=sp.Rational(1,2)*(moy(C1M,dy(C1J))+moy(C1J,dy(C1M)))
print('Moyal kick  M^2:',m0,'  M^2 a:',m1)
# ---- X(f,g): helicity-even extra bracket of the projected calculus
I=sp.I
S=[sp.Matrix(3,3,lambda i,j:-I*sp.LeviCivita(q,i,j)) for q in range(3)]
Sk=sum((S[i]*K[i]/k for i in range(3)),sp.zeros(3)); P=(Sk*Sk+Sk)/2
ptk={K[0]:w,K[1]:0,K[2]:0}
ev=lambda M:M.subs(ptk).applyfunc(sp.simplify)
P0=ev(P);P1=[P.diff(q) for q in K];P1e=[ev(m) for m in P1]
P2e=[[ev(P1[i].diff(K[j])) for j in range(3)] for i in range(3)]
P3e=None
def Xbr(f,g):
    fi=[sp.diff(f,q) for q in X]; gi=[sp.diff(g,q) for q in X]
    e=lambda h:sp.simplify(h.subs(pt))
    F1=[e(q) for q in fi];G1=[e(q) for q in gi]
    Fx=[[e(sp.diff(q,r)) for r in X] for q in fi];Gx=[[e(sp.diff(q,r)) for r in X] for q in gi]
    Fk=[[e(sp.diff(q,r)) for r in K] for q in fi];Gk=[[e(sp.diff(q,r)) for r in K] for q in gi]
    Z=sp.zeros(3)
    def half(F1,Fx,Fk,G1,Gx,Gk):
        M=Z
        for l in range(3):
            ax=sum((P1e[i]*Fx[i][l] for i in range(3)),Z); ak=sum((P2e[i][l]*F1[i]+P1e[i]*Fk[i][l] for i in range(3)),Z)
            cx=sum((P1e[i]*Gx[i][l] for i in range(3)),Z); ck=sum((P2e[i][l]*G1[i]+P1e[i]*Gk[i][l] for i in range(3)),Z)
            M=M+(I/2)*(ax*ck-ak*cx)
        return M
    M=half(F1,Fx,Fk,G1,Gx,Gk)-half(G1,Gx,Gk,F1,Fx,Fk)
    t=(P0*M*P0).trace()
    # outer projector gradients acting on M0=[P_i,P_j] f_i g_j
    for l in range(3):
        dM0=sum(((P1e[i]*P1e[j]-P1e[j]*P1e[i])*(Fx[i][l]*G1[j]+F1[i]*Gx[j][l]) for i in range(3) for j in range(3)),Z)
        t+=(I/2)*((P0*dM0*P1e[l]).trace()-(P1e[l]*dM0*P0).trace())
    return sp.simplify(sp.expand(t)/I)        # [Qf,Qg] = i Q({f,g}+...+X)
x0=sp.Rational(1,2)*Xbr(C1M,dy(C1M))
x1=sp.Rational(1,2)*(Xbr(C1M,dy(C1J))+Xbr(C1J,dy(C1M)))
print('projected-bracket kick  M^2:',x0,'  M^2 a:',x1)
