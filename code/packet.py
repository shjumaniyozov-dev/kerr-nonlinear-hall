"""Finite-packet test: exact wave centroid <n_y> on Kerr minus the centroid of the geometric-optics
ray bundle with the same energy-density Wigner function.  M=1; packet at y=+b moving along +x.
Spin 'a>0' = corotating with the ray (J along -z)."""
import numpy as np, sys
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy.special import digamma
PI=np.pi
# ---------------------------------------------------------------- wave side
def fit_phase(fn,w,L0,s):
    """smooth interpolant of the exact 2 delta(l,|m|); a>0 corotating"""
    d=np.load(fn);p=d['pts'];v=d['v%d'%s];a=float(d['a'])
    l,m=p[:,0].astype(float),p[:,1].astype(float)
    def ld(l,m):
        L=l+.5
        return (-4*w*digamma(l+1)+15*PI*w*w/(4*L)+128*w**3/(6*L*L)
                -a*(4*m*w*w/(l*(l+1))+5*PI*m*w**3/L**3))
    best=None
    for par in (0,1):
        r=v-ld(l,m)-par*PI*l
        o=np.lexsort((l-m,-l)); q=r[o].copy(); ll=l[o]
        # unwrap: first along n at the largest l, then inward in l at equal n-index
        nn=len(np.unique(ll)); q=q.reshape(nn,-1)
        q=np.unwrap(q,axis=1); q0=np.unwrap(q[:,0]); q=q+(q0-q[:,0])[:,None]
        jump=max(np.abs(np.diff(q[:6],axis=0)).max(),0)
        if best is None or jump<best[0]: best=(jump,par,o,q.ravel())
    jump,par,o,q=best
    X0,H=L0,0.56*L0
    x=(l[o]-X0)/H; y=(l[o]-m[o])/l[o]
    deg=[(i,0) for i in range(19)] if a==0 else [(i,j) for j in range(5) for i in range(19-3*j)]
    T=lambda x,y:np.stack([np.cos(i*np.arccos(np.clip(x,-1,1)))*y**j for i,j in deg],-1)
    A=T(x,y);c,*_=np.linalg.lstsq(A,q,rcond=1e-15)
    res=np.abs(A@c-q).max()
    return (lambda l,m:ld(l,m)+T((l-X0)/H,(l-m)/l)@c),res,jump
class Wave:
    def __init__(s,w,b,wd,h,nsig=8.0):
        """h=0,+1,-1 helicity; wd = packet width parameter"""
        s.w,s.b,s.wd,s.h=w,b,wd,h
        L0=w*b; dL=nsig*w*wd/np.sqrt(2)
        s.lmin=max(1,int(L0-dL)); s.lmax=int(L0+dL)+1
        sw=-h
        nth=2*s.lmax+60
        X,W=leggauss(nth); th=np.arccos(X)
        smax=min(1.4,nsig/(np.sqrt(2)*w*wd)*1.3)
        keep=np.abs(X)<np.sin(smax); X,W,th=X[keep],W[keep],th[keep]
        nph=4*s.lmax+64; ph=2*PI*np.arange(nph)/nph; 
        ph=(ph+PI)%(2*PI)-PI
        sel=np.abs(ph)<smax*1.0; phs=ph[sel]
        TH,PH=np.meshgrid(th,phs,indexing='ij')
        nx=np.sin(TH)*np.cos(PH);ny=np.sin(TH)*np.sin(PH);nz=np.cos(TH)
        g=np.exp(-(w*wd)**2*(1-nx)-1j*w*b*ny)
        if h:
            e0=np.array([0,1,1j*h])/np.sqrt(2)
            et=np.stack([np.cos(TH)*np.cos(PH),np.cos(TH)*np.sin(PH),-np.sin(TH)])
            ep=np.stack([-np.sin(PH),np.cos(PH),0*PH])
            eh=(et+1j*h*ep)/np.sqrt(2)          # helicity vector, n x e = -i h e
            ov=np.tensordot(e0,eh.conj(),axes=(0,0)); g=g*ov/np.abs(ov)
        s.norm=(np.abs(g)**2*W[:,None]).sum()*2*PI/nph
        s.ny0=(np.abs(g)**2*ny*W[:,None]).sum()*2*PI/nph/s.norm
        s.m=np.arange(-s.lmax,-max(1,int(s.lmin*0.62))+1)
        Fm=(g@np.exp(-1j*np.outer(phs,s.m)))*(2*PI/nph)       # (th,m)
        s.c={}
        for i,m in enumerate(s.m):
            l0=max(abs(m),abs(sw)); ls=np.arange(l0,s.lmax+1)
            al,be=abs(m+sw),abs(m-sw)
            f=al*np.log(np.sin(th/2))+be*np.log(np.cos(th/2)); 
            from scipy.special import gammaln
            # normalised lowest function: int f^2 dcos = 2^{..} B
            lognorm=np.log(2.)+gammaln(al+1)+gammaln(be+1)-gammaln(al+be+2)
            p0=np.exp(f-.5*lognorm)/np.sqrt(2*PI)
            P=[p0]; pm=0*p0
            d=lambda q:-m*sw/(q*(q+1.)) if q else 0.
            o=lambda q:np.sqrt(((q+1.)**2-m*m)*((q+1.)**2-sw*sw)/((2*q+1.)*(2*q+3)))/(q+1)
            for q in ls[:-1]:
                pn=((X-d(q))*P[-1]-(o(q-1)*pm if q>l0 else 0))/o(q); pm=P[-1];P.append(pn)
            P=np.array(P)
            # sign convention making n_x+-i n_y elements standard is absorbed numerically below
            s.c[m]=(l0,ls,P,(P*W)@Fm[:,i])
        s.X,s.W,s.th=X,W,th
        s.sw=sw
        s.complete=sum((np.abs(v[3])**2).sum() for v in s.c.values())/s.norm
    def out(s,phase,aw_code):
        """<n_y> after S = B exp(2i delta) B^T ; aw_code = a*omega with J along +z (code frame)"""
        sw=s.sw; O={}
        for m,(l0,ls,P,c) in s.c.items():
            if aw_code:
                ext=np.arange(l0,s.lmax+42); n=len(ext)
                d=np.where(ext>0,-m*sw/(ext*(ext+1.)),0); o=np.sqrt(((ext+1.)**2-m*m)*((ext+1.)**2-sw*sw)/((2*ext+1.)*(2*ext+3)))/(ext+1)
                C=np.diag(d)+np.diag(o[:-1],1)+np.diag(o[:-1],-1)
                H=np.diag(ext*(ext+1.))-aw_code**2*(C@C)+2*aw_code*sw*C
                ev,B=np.linalg.eigh(H); B=B*np.sign(np.diag(B))
                k=len(ls); cc=np.zeros(n,complex);cc[:k]=c
                y=B.T@cc; ph=np.zeros(n); lo=ext>=s.lmin*0.6
                ph[lo]=phase(np.minimum(ext[lo],s.lmax).astype(float),np.minimum(abs(m),s.lmax)*1.)
                ph[~lo]=0
                y=y*np.exp(1j*ph); z=B@y; O[m]=(l0,z[:k])
            else:
                ph=phase(ls.astype(float),abs(m)*1.); O[m]=(l0,c*np.exp(1j*ph))
        # <n_y>: evaluate i.e. sin(th)(e^{i phi}-e^{-i phi})/2i between m and m+1, exact in l via quadrature-free matrix
        tot=0; nrm=0
        ms=s.m
        for m in ms: nrm+=(np.abs(O[m][1])**2).sum()
        for m in ms[:-1]:
            l0,z=O[m]; l1,z1=O[m+1]
            tot+=np.imag(np.vdot(z1,s.raise_(m,z,l0,l1,len(z1))))
        # helicity-odd control: <n_z>, diagonal in m
        nz=0
        for m in ms:
            l0,z=O[m]; l=np.arange(l0,l0+len(z)).astype(float)
            d=np.where(l>0,-m*sw/(l*(l+1)),0); o=np.sqrt(((l+1)**2-m*m)*((l+1)**2-sw*sw)/((2*l+1)*(2*l+3)))/(l+1)
            nz+=(np.abs(z)**2*d).sum()+2*np.real(np.conj(z[1:])*z[:-1]*o[:-1]).sum()
        s.nz=nz/nrm
        return tot/nrm
    def raise_(s,m,z,l0,l1,n1):
        """matrix of sin(th) e^{i phi} from m to m+1 (signs of the P convention: all functions built
        with positive lowest function and positive off-diagonal cos elements)"""
        if not hasattr(s,'_r'): s._r={}
        if m not in s._r:
            P=s.c[m][2];Q=s.c[m+1][2]
            s._r[m]=s._rm(m,len(P),l0,len(Q),l1)
        a,b_,c_=s._r[m]                    # to l-1, l, l+1
        out=np.zeros(n1,complex); L=np.arange(l0,l0+len(z))
        for arr,dl in ((a,-1),(b_,0),(c_,1)):
            idx=L+dl-l1; ok=(idx>=0)&(idx<n1); np.add.at(out,idx[ok],arr[ok]*z[ok])
        return out
    def _rm(s,m,n,l0,n1,l1):
        sw=s.sw; l=np.arange(l0,l0+n).astype(float)
        r=lambda q:np.sqrt(np.maximum((q*q-sw*sw),0)/(np.maximum(4*q*q-1,1e-9)))/np.maximum(q,1e-9)
        up=-np.sqrt(np.maximum((l+m+1)*(l+m+2),0))*r(l+1)
        dn= np.sqrt(np.maximum((l-m)*(l-m-1),0))*r(l)
        md=-sw*np.sqrt(np.maximum((l-m)*(l+m+1),0))/(l*(l+1))
        return dn,md,up
