"""First-order theorem with finite packets of light and a lens with mass, tilted spin, mass and current quadrupole.
wave : <F| i[C1,k_y/omega] |F> from the exact on-shell matrix element of Maxwell's equations, k', k on the sphere omega
rays : average of the first-order kick over the Wigner bundle in position space (independent quadrature)
Also: closed form of the remainder kernel for a point mass.  G=1, b=1."""
import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.polynomial.hermite import hermgauss
from rays import geometry,wigner,polarization
PI=np.pi;rng=np.random.default_rng(3)
M=1.;J=np.array([.3,-.2,.5]);t=rng.normal(size=(3,3));t=t+t.T;QM=.1*(t-np.eye(3)*np.trace(t)/3);t=rng.normal(size=(3,3));t=t+t.T;QJ=.1*(t-np.eye(3)*np.trace(t)/3)
S=np.zeros((3,3,3),complex)
for i,j,k in ((0,1,2),(1,2,0),(2,0,1)): S[i,j,k]=-1j;S[i,k,j]=1j
def fields(q):
    """Fourier transforms of  dv=-2[M/r+Q_ij d_i d_j(1/r)/2]  and  w=2 grad(1/r) x J + curl(QJ.grad(1/r)) ; q (...,3)"""
    q2=(q*q).sum(-1);g=4*PI/q2
    dv=-2*g*(M-.5*np.einsum('...i,ij,...j',q,QM,q))
    return dv,(g[...,None]*(2j*np.cross(q,J)-np.cross(q,q@QJ)))
def wave(om,wd,h,nK=10,nq=150,nph=300):
    g,WW,Kh,wK,c,t1,t2,x0=geometry(om,1.,wd,nK);T=0
    x,Wq=leggauss(nq);qm=min(9./(wd/np.sqrt(2)),2*om);q=qm*(x+1)/2;Wq=Wq*qm/2;ph=2*PI*np.arange(nph)/nph;Q,PH=np.meshgrid(q,ph,indexing='ij')
    for i in range(len(Kh)):
        v=Q[...,None]*(np.cos(PH)[...,None]*t1[i]+np.sin(PH)[...,None]*t2[i]);kp=np.sqrt(1-Q**2/4/om**2);K=om*kp[...,None]*Kh[i]
        out,inn=polarization((K+v/2)/om,h),polarization((K-v/2)/om,h)          # q=k'-k
        amp=np.exp(-2*(om*wd)**2*c[i]*(1-kp)+1j*(v@x0[i]))                      # f*(k') f(k), f ~ exp(-i k.x0)
        dv,w=fields(v);D=(out.conj()*inn).sum(-1)
        SW=np.einsum('...i,aij,...j,...a',out.conj(),S,inn,w)
        T+=wK[i]*(Wq[:,None]*Q*(-1j*v[...,1])*amp*(dv*D+h*SW)).sum()*2*PI/nph   # H1=h(S.k)(dv+h S.w), h S.k -> omega
    return np.real(T)/(2*PI)**2
def kick(x,Kh,t1,t2):
    """-d_y int dt (dv+K.w) along straight rays; derivatives of -2 ln rho in the transverse plane"""
    X1,X2=x@t1,x@t2;r2=X1**2+X2**2
    d1=-2*np.stack([X1,X2],-1)/r2[...,None]
    X=np.stack([X1,X2],-1);E=np.eye(2)
    d2=-2*(E/r2[...,None,None]-2*X[...,:,None]*X[...,None,:]/r2[...,None,None]**2)
    xE=np.einsum('...i,jk->...ijk',X,E)
    d3=-2*(-2*(xE+np.moveaxis(xE,-3,-2)+np.moveaxis(xE,-3,-1))/r2[...,None,None,None]**2+8*np.einsum('...i,...j,...k->...ijk',X,X,X)/r2[...,None,None,None]**3)
    B=np.stack([t1,t2]);qm=B@QM@B.T;qj=B@QJ;ey=B[:,1]
    # K.w = 2 K.(grad f x J) + eps K_i d_j d_l f QJ_kl  -> transverse derivatives only
    cJ=2*np.cross(J,Kh)@B.T                                       # K.(g x J) = g.(J x K)
    Kx=np.cross(Kh,B)                                             # K.(e_j x QJ.e_l) = (K x e_j).QJ.e_l
    cq=Kx@QJ@B.T
    return -(-2*(M*d1@ey+.5*np.einsum('...ijk,ij,k',d3,qm,ey))+np.einsum('...ij,i,j',d2,cJ,ey)+np.einsum('...ijk,ij,k',d3,cq,ey))
def rays(om,wd,h,nK=10,nx=14):
    _,_,Kh,wK,c,t1,t2,x0=geometry(om,1.,wd,nK);g,W=hermgauss(nx);sig=np.sqrt(c*wd**2/2+1/(2*om*om));w=wigner(om,wd,h,'energy',g,Kh,c,t1,t2,sig)
    G=np.exp(g[:,None]**2+g[None,:]**2)*np.outer(W,W);T=N=0
    for i in range(len(Kh)):
        x=x0[i]+np.sqrt(2)*sig[i]*(g[:,None,None]*t1[i]+g[None,:,None]*t2[i]);wt=w[i]*G*2*sig[i]**2*wK[i];ok=(x*x).sum(-1)>.05**2
        T+=(wt*ok*np.where(ok,kick(x,Kh[i],t1[i],t2[i]),0)).sum();N+=wt.sum()
    return T,N
if __name__=='__main__':
    import os
    TAB=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','tables','firstorder.tex');rows=[]
    X=lambda v:'%s\\times10^{%d}'%(('%.0e'%v).split('e')[0],int(('%.0e'%v).split('e')[1]))
    print('omega b  w/b   h   wave            rays            |wave/rays-1|   exp(-b^2/w^2)')
    for om in (30,100):
        for wd in (.25,.2,.17,.14,.1):
            if om*wd<4: continue
            for h in (1,-1):
                a=wave(om,wd,h);r,N=rays(om,wd,h);d=abs(a/r-1);print('%5d  %5.2f  %+d  %.12f  %.12f  %9.1e  %9.1e'%(om,wd,h,a,r,d,np.exp(-1/wd**2)),flush=True)
                rows.append((om,wd,h,a,r,d))
    with open(TAB,'w') as fh:
        fh.write('\\begin{tabular}{rrccc}\n\\hline\\hline\n$\\omega b$ & $w/b$ & wave & rays & relative difference\\\\\n\\hline\n')
        for om,wd,h,a,r,d in rows:
            if h==1: fh.write('$%d$ & $%.2f$ & $%.10f$ & $%.10f$ & $%s$\\\\\n'%(om,wd,a,r,X(d) if d>1e-12 else '<10^{-12}'))
        fh.write('\\hline\\hline\n\\end{tabular}\n')
    # remainder kernel of Eq. (14): int d^2s/(2 pi)^2 e^{is.u}/(1+sqrt(1+s^2)) = int_0^inf dt e^-t t(1+R)e^-R/(2 pi R^3), R^2=u^2+t^2
    from scipy.integrate import quad
    from scipy.special import j0
    ker=lambda u:quad(lambda t:np.exp(-t)*t*(1+np.hypot(u,t))*np.exp(-np.hypot(u,t))/(2*PI*np.hypot(u,t)**3),0,40,epsabs=1e-14,limit=200)[0]
    for u in (1.,2.,4.):          # Fourier side with a regulator exp(-e^2 s^2/2), extrapolated to e=0
        f=lambda e:quad(lambda s:s*j0(s*u)/(1+np.sqrt(1+s*s))*np.exp(-(e*s)**2/2),0,12/e,limit=4000,epsabs=1e-13)[0]/(2*PI)
        a,b_=f(.02),f(.01);print('u=%.1f  kernel %.8f  transform %.8f  bound (1+u)exp(-u)/(2 pi u^3) %.8f'%(u,ker(u),(4*b_-a)/3,(1+u)*np.exp(-u)/(2*PI*u**3)))
