"""First-order theorem: the on-shell Maxwell matrix element of a stationary vacuum perturbation equals the
geometric-optics symbol times u'^dagger u, up to contact terms (no 1/q^2 pole).  Random multipoles."""
import numpy as np
rng=np.random.default_rng(1)
S=np.zeros((3,3,3),complex)
for i,j,k in ((0,1,2),(1,2,0),(2,0,1)): S[i,j,k]=-1j;S[i,k,j]=1j
def u(n,h):
    a=np.cross(n,[.3,.5,.8]);a/=np.linalg.norm(a);return (a+1j*h*np.cross(n,a))/np.sqrt(2)
w=3.0
A1=rng.normal(size=3);A2=rng.normal(size=(3,3));B2=rng.normal(size=(3,3));B2=B2+B2.T;B2-=np.eye(3)*np.trace(B2)/3
for h in (1,-1):
  for scale in (1e-1,1e-2,1e-3,1e-4):
    n=rng.normal(size=3);n/=np.linalg.norm(n);d=rng.normal(size=3);d-=n*(d@n);d/=np.linalg.norm(d)
    n2=np.cos(scale)*n+np.sin(scale)*d;k,k2=w*n,w*n2;q=k2-k;q2=q@q;K=(k+k2)/2
    D=np.vdot(u(n2,h),u(n,h));V=h*np.array([np.vdot(u(n2,h),S[i]@u(n,h)) for i in range(3)])
    dv=(1+q@B2@q)/q2                       # monopole + quadrupole mass moments
    Av=A1+1j*A2@q; W=1j*np.cross(q,Av)/q2   # current dipole + higher moments: q.W=0
    exact=w*(D*dv+V@W)*1.0
    go=(w*dv+(K@W))*D
    # identity: V.W = (K.W/w) D + (h/2w) V.(i q x W)
    idn=V@W-((K@W)/w*D+h/(2*w)*(V@(1j*np.cross(q,W))))
    print(h,'theta=%.0e  |matrix|=%.3e  remainder (finite as q->0) %.4f  identity %.1e'%(scale,abs(exact),abs(exact-go),abs(idn)))
