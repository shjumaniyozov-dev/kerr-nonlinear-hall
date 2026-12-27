"""Geometric-optics reference: a bundle of Kerr null rays weighted with the Wigner function of the incident wave.  M=1.

Recipe (Eq. (2) of the Letter at fixed frequency).  k+- = kappa K +- q/(2 omega), kappa = sqrt(1-q^2/4omega^2), q.K=0:
  W(x,K) = int d^2q/(2 pi)^2  kappa  e^{i q.x}  F^dagger(k-).F(k+) ,      |q| < 2 omega ,
where F(k) is the complex incident amplitude on the sphere |k|=omega (phase and polarization included).
W is real, normalised to  int dOmega_K d^2x W = int dOmega |F|^2 , and may be negative.  The bundle average of a ray
quantity n is  sum_j W_j n_j / sum_j W_j ; it is linear in W and needs no positivity.
Reference 'energy': W as above (matched to the energy density).   Reference 'band': the overlap of the polarization
vectors is replaced by its phase, which gives the distribution of the photon position in the helicity band."""
import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy.special import ellipj,ellipkinc
PI=np.pi
def scatter_ny(xp,Kh,a,NG=60,NL=40):
    """xp (N,3) transverse position, Kh (N,3) unit direction, spin a along +z ; returns (n_y,n_z)(out).
    Kerr null geodesic from past to future infinity in Mino time: radial integrals by Gauss-Legendre quadrature after
    removal of the turning point, latitude u=cos(theta) by Jacobi functions, longitude by quadrature."""
    lz=xp[:,0]*Kh[:,1]-xp[:,1]*Kh[:,0]; L2=(np.cross(xp,Kh)**2).sum(1); cz=Kh[:,2]
    Q=L2-lz**2-a*a*cz**2
    kap=Q+(lz-a)**2
    # R=(r^2+a^2-a lz)^2-(r^2-2r+a^2) kap ; largest root by Newton from outside
    c2=2*(a*a-a*lz)-kap; c1=2*kap; c0=(a*a-a*lz)**2-a*a*kap
    r=np.sqrt(L2)*1.02
    for _ in range(60): r=r-(r**4+c2*r*r+c1*r+c0)/(4*r**3+2*c2*r+c1)
    d2=c2+r*r;d3=c1+c2*r+r**3                              # R/(r-rt)= r^3+rt r^2+d2 r+d3
    t,W=leggauss(NG); s=(t+1)[None,:]/2;W=W/2
    u=1-s*s; rr=r[:,None]/u                                # rt/r=1-s^2
    cub=rr**3+r[:,None]*rr**2+d2[:,None]*rr+d3[:,None]
    f=2*r[:,None]/u**2/np.sqrt(rr*cub)
    lam=2*(f*W).sum(1); Dl=rr*rr-2*rr+a*a
    phr=2*(f*a*(2*rr-a*lz[:,None])/Dl*W).sum(1)
    # latitude: (du/dlam)^2 = Q-(Q+lz^2-a^2)u^2-a^2u^4 ;  u = u0 cn(Om lam + F0 | k2)
    U=-Kh[:,2];V=xp[:,2];c=Q+lz**2-a*a; rt=np.sqrt(c*c+4*a*a*Q); u02=2*Q/(c+rt); Om=np.sqrt(rt); k2=a*a*u02/rt
    sn2=np.clip(1-U*U/u02,0,1); psi=np.arctan2(-V/(Om*np.sqrt(1-k2*sn2)),U); F0=ellipkinc(psi,k2)
    lat=lambda z:np.sqrt(u02)*ellipj(z,k2)[1]
    g,G=leggauss(NL); g=(g+1)/2;G=G/2; pf=0
    for gi,Gi in zip(g,G): pf=pf+Gi*lam*lz/(1-lat(Om*lam*gi+F0)**2)
    Uf=lat(Om*lam+F0); phi=np.arctan2(-Kh[:,1],-Kh[:,0])+pf+phr
    return np.stack([np.sqrt(1-Uf**2)*np.sin(phi),Uf])
def polarization(k,h):
    """normalised projection of (y + i h z)/sqrt2 on helicity h ; k (...,3) unit vectors"""
    e0=np.array([0,1,1j*h])/np.sqrt(2)
    v=e0-k*(k@e0)[...,None]+1j*h*np.cross(k,np.broadcast_to(e0,k.shape))
    return v/np.sqrt((np.abs(v)**2).sum(-1))[...,None]
def geometry(w,b,wd,n):
    """nodes: directions K (weights wK for exp[-2 w^2 wd^2 (1-K_x)]) and positions x = b y_perp + X1 t1 + X2 t2"""
    g,W=hermgauss(n); al=(w*wd)**2
    Y,Z=np.meshgrid(g,g,indexing='ij');WW=np.outer(W,W)
    q1=Y/np.sqrt(al);q2=Z/np.sqrt(al)                      # Lambert equal-area map: 1-c = rho^2/2
    rho2=q1**2+q2**2; c=1-rho2/2; sf=np.sqrt(1-rho2/4)
    Kh=np.stack([c,q1*sf,q2*sf],-1).reshape(-1,3);wK=WW.reshape(-1)/PI; c=c.reshape(-1)
    ey=np.array([0,1.,0]);t1=ey-Kh*Kh[:,1:2];t1/=np.linalg.norm(t1,axis=1)[:,None];t2=np.cross(Kh,t1)
    return g,WW,Kh,wK,c,t1,t2,b*(ey-Kh*Kh[:,1:2])
def wigner(w,wd,h,ref,g,Kh,c,t1,t2,sig,nq=44):
    """W(x,K) at x-x0 = sqrt2 sig_i (g_j t1 + g_l t2), for all K_i, in units of exp[-2 w^2 wd^2 (1-c)]"""
    y,Wq=hermgauss(nq); out=np.empty((len(Kh),len(g),len(g)))
    for i in range(len(Kh)):
        C0=c[i]*wd**2/2; q=y*np.sqrt(2/C0); Q1,Q2=np.meshgrid(q,q,indexing='ij'); s2=(Q1**2+Q2**2)/(4*w*w)
        ok=s2<1; kp=np.sqrt(np.where(ok,1-s2,0))
        amp=np.where(ok,kp*np.exp(-2*(w*wd)**2*c[i]*(1-kp)+C0*(Q1**2+Q2**2)/2),0).astype(complex)
        if h:
            hv=(Q1[...,None]*t1[i]+Q2[...,None]*t2[i])/(2*w); D=(polarization(kp[...,None]*Kh[i]-hv,h).conj()*polarization(kp[...,None]*Kh[i]+hv,h)).sum(-1)
            amp=amp*(D if ref=='energy' else D/np.where(ok,np.abs(D),1))
        E=np.exp(1j*np.sqrt(2)*sig[i]*np.outer(g,q))*Wq
        out[i]=np.real(E@amp@E.T)*(2/C0)/(2*PI)**2
    return out
def bundle(w,b,wd,a,cases=((0,'energy'),(1,'energy'),(1,'band')),n=12,nq=44,scat=None,info=False):
    """bundle averages {case: (n_y out, n_z out, n_y in, sum of |negative weights|)}.  a>0 corotating -> spin along -z"""
    scat=scat or (lambda x,K:scatter_ny(x,K,-a))
    g,WW,Kh,wK,c,t1,t2,x0=geometry(w,b,wd,n)
    sig=np.sqrt(c*wd**2/2+1/(2*w*w))
    pos=x0[:,None,None]+np.sqrt(2)*sig[:,None,None,None]*(g[None,:,None,None]*t1[:,None,None]+g[None,None,:,None]*t2[:,None,None])
    dirs=np.broadcast_to(Kh[:,None,None],pos.shape)
    S=scat(pos.reshape(-1,3),dirs.reshape(-1,3)).reshape(2,*pos.shape[:3]); G=np.exp(g[:,None]**2+g[None,:]**2)*WW
    res={}
    for h,ref in cases:
        wt=wigner(w,wd,h,ref,g,Kh,c,t1,t2,sig,nq)*G[None]*(2*sig**2*wK)[:,None,None]
        T=wt.sum();res[h,ref]=((wt*S[0]).sum()/T,(wt*S[1]).sum()/T,(wt*dirs[...,1]).sum()/T,-wt[wt<0].sum()/T)
    return res
