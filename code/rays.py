"""Geometric-optics bundle with the energy-density Wigner function of the packet; Kerr null rays by Mino-time quadrature."""
import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
PI=np.pi
def scatter_ny(xp,Kh,a,NG=60,nst=600):
    """xp (N,3) transverse position, Kh (N,3) unit direction, spin a along +z ; returns (n_y,n_z)(out)"""
    lz=xp[:,0]*Kh[:,1]-xp[:,1]*Kh[:,0]; L2=(np.cross(xp,Kh)**2).sum(1); cz=Kh[:,2]
    Q=L2-lz**2-a*a*cz**2
    kap=Q+(lz-a)**2
    # R=(r^2+a^2-a lz)^2-(r^2-2r+a^2) kap ; largest root by Newton from outside
    c2=2*(a*a-a*lz)-kap; c1=2*kap; c0=(a*a-a*lz)**2-a*a*kap
    r=np.sqrt(L2)*1.02
    for _ in range(60):
        r=r-(r**4+c2*r*r+c1*r+c0)/(4*r**3+2*c2*r+c1)
    # R/(r-rt)= r^3+rt r^2+(c2+rt^2) r + (c1+c2 rt+rt^3)
    d1=r;d2=c2+r*r;d3=c1+c2*r+r**3
    t,W=leggauss(NG); t=(t+1)/2;W=W/2
    # u=rt/r=1-s^2 : dr/sqrt(R)
    s=t[None,:]; u=1-s*s; rr=r[:,None]/u
    cub=rr**3+d1[:,None]*rr**2+d2[:,None]*rr+d3[:,None]
    # r-rt = r s^2 -> sqrt = s sqrt(rr) ; dr = rt 2 s ds/u^2
    f=2*r[:,None]/u**2/np.sqrt(rr*cub)
    lam=2*(f*W).sum(1)
    Dl=rr*rr-2*rr+a*a
    phr=2*(f*a*(2*rr-a*lz[:,None])/Dl*W).sum(1)
    U=-Kh[:,2];V=xp[:,2].copy();c=(Q+lz**2-a*a)      # u=cos(theta), du/dlambda at past infinity
    ph=np.arctan2(-Kh[:,1],-Kh[:,0])
    F=lambda U:-c*U-2*a*a*U**3
    G=lambda U:lz/(1-U*U)
    # RK4 with one Richardson step
    def integ(n):
        U_,V_,p=U.copy(),V.copy(),np.zeros_like(U);h=lam/n
        for _ in range(n):
            k1u,k1v,k1p=V_,F(U_),G(U_)
            u2=U_+h/2*k1u;v2=V_+h/2*k1v;k2u,k2v,k2p=v2,F(u2),G(u2)
            u3=U_+h/2*k2u;v3=V_+h/2*k2v;k3u,k3v,k3p=v3,F(u3),G(u3)
            u4=U_+h*k3u;v4=V_+h*k3v;k4u,k4v,k4p=v4,F(u4),G(u4)
            U_=U_+h/6*(k1u+2*k2u+2*k3u+k4u);V_=V_+h/6*(k1v+2*k2v+2*k3v+k4v);p=p+h/6*(k1p+2*k2p+2*k3p+k4p)
        return U_,p
    A=integ(nst);B=integ(2*nst); Uf=B[0]+(B[0]-A[0])/15; pf=B[1]+(B[1]-A[1])/15
    phi=ph+pf+phr
    return np.stack([np.sqrt(1-Uf**2)*np.sin(phi),Uf])
def bundle(w,b,wd,h,a,n=10,scat=None):
    """energy-density bundle average of n_y out and in.  a>0 corotating -> spin along -z"""
    scat=scat or (lambda x,K:scatter_ny(x,K,-a))
    g,W=hermgauss(n); al=(w*wd)**2
    # intensity exp(-2 al (1-c)) on the sphere: n_y=sy, n_z=sz ; exact change of variables
    Y,Z=np.meshgrid(g,g,indexing='ij');WW=np.outer(W,W)
    q1=Y/np.sqrt(al);q2=Z/np.sqrt(al)       # Lambert equal-area: 1-c = rho^2/2
    rho2=q1**2+q2**2; c=1-rho2/2; sf=np.sqrt(1-rho2/4)
    Kh=np.stack([c,q1*sf,q2*sf],-1).reshape(-1,3);wK=WW.reshape(-1)/PI; c=c.reshape(-1)
    e0=np.array([0,1,1j*h])/np.sqrt(2)
    def Fv(k):
        kxe=np.cross(k,np.broadcast_to(e0,k.shape)); e0t=e0-k*(k@e0)[:,None]
        v=(e0t+1j*h*kxe)/2; return v/np.sqrt((np.abs(v)**2).sum(1))[:,None]
    # transverse frame
    ey=np.array([0,1.,0]);t1=ey-Kh*Kh[:,1:2];t1/=np.linalg.norm(t1,axis=1)[:,None];t2=np.cross(Kh,t1)
    x0=b*(ey-Kh*Kh[:,1:2])
    # log of polarization overlap: linear and quadratic coefficients in q
    S1=np.zeros((len(Kh),2));S2=np.zeros((len(Kh),2,2))
    if h:
        def lg(q):
            qv=q[0]*t1+q[1]*t2; kp=np.sqrt(1-(q[0]**2+q[1]**2)/4)
            A=Fv(kp*Kh+qv/2);B=Fv(kp*Kh-qv/2); return np.log((A.conj()*B).sum(1))
        d=2e-3
        E=[np.array([1.,0]),np.array([0,1.])]
        for i in range(2):
            S1[:,i]=np.imag(lg(d*E[i])-lg(-d*E[i]))/(2*d)/w
        for i in range(2):
            for j in range(2):
                S2[:,i,j]=np.real(lg(d*(E[i]+E[j]))-lg(d*(E[i]-E[j]))-lg(d*(E[j]-E[i]))+lg(-d*(E[i]+E[j])))/(4*d*d)/w**2
    # F(q)=exp(-c wd^2 q^2/4 - c wd^2 q^4/(64 w^2)) exp(i q.x0) * overlap ; W(x)=int d2q e^{-iqx}F -> x = x0+shift, cov
    # quartic term: factor 1 - beta (lap^2) , beta=c wd^2/(64 w^2)
    X1,X2=np.meshgrid(g,g,indexing='ij');X1=X1.ravel();X2=X2.ravel();Wx=WW.ravel()/PI
    out=0;inn=0
    pos=[];dirs=[];wt=[]
    for i in range(len(Kh)):
        # covariance (F=exp(-q C q/2)); 1/(4w^2) is the Jacobian |K|/omega=sqrt(1-q^2/4w^2) of the Wigner transform
        C=np.eye(2)*(c[i]*wd**2/2+1/(4*w*w))-S2[i]
        Lc=np.linalg.cholesky(C); xi=np.sqrt(2)*(Lc@np.stack([X1,X2]))
        r2=2*(X1**2+X2**2)*1.0                            # xi C^-1 xi
        s2=c[i]*wd**2/2; lap2=(r2**2-8*r2+8)/s2**2         # (lap^2 G)/G for 2D gaussian
        fac=1-c[i]*wd**2/(64*w*w)*lap2
        sh=-S1[i]
        p=x0[i]+(xi[0]+sh[0])[:,None]*t1[i]+(xi[1]+sh[1])[:,None]*t2[i]
        pos.append(p);dirs.append(np.broadcast_to(Kh[i],p.shape));wt.append(wK[i]*Wx*fac)
    pos=np.concatenate(pos);dirs=np.concatenate(dirs);wt=np.concatenate(wt)
    S=scat(pos,dirs);bundle.nz=(wt*S[1]).sum()/wt.sum()
    return (wt*S[0]).sum()/wt.sum(),(wt*dirs[:,1]).sum()/wt.sum(),wt.sum()
