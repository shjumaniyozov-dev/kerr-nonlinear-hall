"""First-order theorem for sources of finite extent (Letter, Appendix A).  G=1, b=1.

Lens: off-centre blobs inside r<=RS.  sigma=-laplacian(dv) is a sum of s(1-r^2/R^2)^N, and w=curl(a) with -laplacian(a)=A,
A a sum of vector blobs of the same shape.  No multipole expansion is made.
Packet: F(k)=exp[-w^2|k-k0|^2/2-i b k_y] u(k), a pulse of light with a spread of frequencies.  It overlaps the lens, so
that the remainder is not small.  Three independent quadratures, all normalised by <W>:
  wave      : on-shell Maxwell matrix element h(S.k)(dv+h S.w), Fourier space, poles 1/q^2 included
  rays      : first-order kick of straight null rays, averaged over W(x,K) in position space
  remainder : Eqs. (13) and (14), convolution of the sources with the kernel in position space
The test is wave-rays=remainder.  Also: the explicit compactly supported vector potential A(x)=x cross int_1^inf t j(tx)dt."""
import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy.special import beta,gamma,jv
PI=np.pi;N=4;B=1.
MASS=((-1.,.30,(.10,.15,-.05)),(-.6,.25,(-.20,.05,.20)),(.4,.20,(.05,-.25,.10)))            # strength, radius, centre
SPIN=(((.5,-.3,.8),.30,(.05,.10,.10)),((-.4,.6,.2),.25,(-.10,.15,-.15)))
RS=max(np.linalg.norm(c)+R for _,R,c in MASS+SPIN)
S=np.zeros((3,3,3),complex)
for i,j,k in ((0,1,2),(1,2,0),(2,0,1)): S[i,j,k]=-1j;S[i,k,j]=1j
def ft(q,R,c):
    """Fourier transform of (1-|x-c|^2/R^2)^N on the ball"""
    z=np.sqrt((q*q).sum(-1))*R;nu=N+1.5;s=z<1e-3
    f=np.where(s,(1-z*z/(4*(nu+1)))/(2**nu*gamma(nu+1)),jv(nu,np.where(s,1,z))/np.where(s,1,z)**nu)
    return R**3*(2*PI)**1.5*2**N*gamma(N+1)*f*np.exp(-1j*(q@np.array(c)))
def u_vec(k,h):
    e0=np.array([0,1,1j*h])/np.sqrt(2);v=e0-k*(k@e0)[...,None]+1j*h*np.cross(k,np.broadcast_to(e0,k.shape))
    return v/np.sqrt((np.abs(v)**2).sum(-1))[...,None]
def frame(Kh):
    t1=np.array([0,1.,0])-Kh*Kh[1];t1/=np.linalg.norm(t1);return t1,np.cross(Kh,t1)
def radial(rho2,R):
    """for the blob (1-r^2/R^2)^N: line integral g, enclosed m/(2 pi rho^2), and g'/rho"""
    c=R*beta(.5,N+1);t=np.clip(1-rho2/R**2,0,None);g=c*t**(N+.5)
    m=c*R**2/(2*N+3)*np.where(rho2<1e-6*R*R,(N+1.5)/R**2*(1-(N+.5)*rho2/2/R**2),(1-t**(N+1.5))/np.where(rho2==0,1,rho2))
    return g,m,-c*(2*N+1)/R**2*t**(N-.5)
def ray_kick(X,Kh,T):
    """-grad_perp int dt (dv+K.w) at the transverse points X (...,2) in the frame T (2,3)"""
    out=np.zeros(X.shape)
    for s,R,c in MASS: d=X-T@np.array(c);out+=s*radial((d*d).sum(-1),R)[1][...,None]*d          # -grad psi=m/(2 pi rho^2) rho
    for a,R,c in SPIN:                                                                            # K.w=grad psi.(a x K)
        d=X-T@np.array(c);r2=(d*d).sum(-1);g,m,_=radial(r2,R);e=T@np.cross(a,Kh);de=d@e
        # Hessian of psi: -m delta_ij-(m'/rho) d_i d_j,  m'/rho=(g-2m)/rho^2
        mp=np.where(r2>1e-10,(g-2*m)/np.where(r2>1e-10,r2,1),0)
        out-=-m[...,None]*e-(mp*de)[...,None]*d
    return out
def grad_line(X,T,src):
    """gradient of the line integral of a source, list over components of its strength"""
    return [np.array(s)*(radial(((X-T@np.array(c))**2).sum(-1),R)[2][...,None]*(X-T@np.array(c)))[...,None] for s,R,c in src]
def kernel(u):
    x,W=np.polynomial.laguerre.laggauss(60);out=0          # int_0^inf dt t(1+r)e^{-t-r}/(2 pi r^3); t=u s for small u
    y,V=leggauss(80);t=(y+1)/2;s=t/(1-t);ds=V/2/(1-t)**2
    for si,di in zip(s,ds):
        t_=u*si;r=u*np.sqrt(1+si*si);out=out+di*u*t_*(1+r)*np.exp(-t_-r)/(2*PI*r**3)
    return out
def moments(k0w,k0b,h,nK=3,nq=100,nph=256,nx=200,npq=100,nz=60,na=32):
    """wave, rays and remainder (3-vectors).  The nodes in K are common to the three, so nK is no source of mismatch."""
    k0=k0b/B;wd=k0w/k0;g,W=hermgauss(nK);wave=np.zeros(3);rays=np.zeros(3);rem=np.zeros(3);norm=0
    y,V=leggauss(nq);qm=13./wd;q=qm*(y+1)/2;V=V*qm/2;ph=2*PI*np.arange(nph)/nph;Q,PH=np.meshgrid(q,ph,indexing='ij')
    Rg=7.2*wd;x=np.linspace(-Rg,Rg,nx,endpoint=False)+Rg/nx;dx=x[1]-x[0]                # trapezoidal grid in position, W is smooth
    z,Z=leggauss(nz);al=2*PI*np.arange(na)/na
    for i in range(nK):
        for j in range(nK):
            for l in range(nK):
                K=np.array([k0,0,0])+np.array([g[i],g[j],g[l]])/wd;Km=np.linalg.norm(K);Kh=K/Km;wt=W[i]*W[j]*W[l]
                t1,t2=frame(Kh);T=np.stack([t1,t2]);x0=T@np.array([0,B,0])
                def amplitude(q1,q2):
                    v=q1[...,None]*t1+q2[...,None]*t2;om=np.sqrt(Km**2+(q1**2+q2**2)/4)[...,None]
                    kp,km=(K+v/2)/om,(K-v/2)/om;return v,u_vec(kp,h),u_vec(km,h)
                # wave: W kick = -i q (omega/|K|) h u'^+(S.k'/omega)(dv+h S.w)u, S.k'u'=h omega u'
                v,uo,ui=amplitude(Q*np.cos(PH),Q*np.sin(PH));q2=Q**2;om=np.sqrt(Km**2+q2/4)
                dv=sum(s*ft(v,R,c) for s,R,c in MASS)/q2;Av=sum(np.array(a)*ft(v,R,c)[...,None] for a,R,c in SPIN);wv=1j*np.cross(v,Av)/q2[...,None]
                D=(uo.conj()*ui).sum(-1);Su=np.einsum('...i,aij,...j->...a',uo.conj(),S,ui)
                f=np.exp(-wd**2*q2/4+0j)*(om/Km)*(dv*D+h*(Su*wv).sum(-1))*np.exp(1j*(v@np.array([0,B,0])))
                wave+=wt*np.real((V[:,None]*Q*f)[...,None]*(-1j*v)).sum((0,1))*2*PI/nph/(2*PI)**2
                # bundle weights W and W_S on the position grid, by a discrete Fourier sum in q
                p,P_=leggauss(npq);p=p*qm;P_=P_*qm;q1,q2_=np.meshgrid(p,p,indexing='ij');vv,uo,ui=amplitude(q1,q2_)
                G=np.exp(-wd**2*(q1**2+q2_**2)/4)*np.outer(P_,P_)/(2*PI)**2;E=np.exp(-1j*np.outer(x,p))
                D=(uo.conj()*ui).sum(-1);Su=np.einsum('...i,aij,...j->...a',uo.conj(),S,ui)
                Wx=np.real(E@(G*D)@E.T);WS=np.real(np.stack([E@(G*Su[...,a])@E.T for a in range(3)],-1))
                X=x0+np.stack(np.meshgrid(x,x,indexing='ij'),-1)
                rays+=wt*((Wx[...,None]*ray_kick(X,Kh,T)).sum((0,1))*dx*dx)@T;norm+=wt*Wx.sum()*dx*dx
                # remainder: Delta=-int d^2s K(2|K|s) grad sigma(x+s), only near the source
                near=(X*X).sum(-1)<(RS+20/(2*Km))**2;Xn=X[near];sm=20/(2*Km);s=sm*(z+1)/2
                ks=kernel(2*Km*s)*s*Z*sm/2*2*PI/na;De=np.zeros(Xn.shape)
                for si,kk in zip(s,ks):
                    for a_ in al: De-=kk*sum(q_[...,0] if q_.ndim==3 else q_ for q_ in grad_line(Xn+si*np.array([np.cos(a_),np.sin(a_)]),T,MASS))
                gA=sum(grad_line(Xn,T,SPIN))                                                   # (...,2,3): d_j A_i
                r_=Wx[near][:,None]*De-np.einsum('na,nja->nj',WS[near],gA)/(2*Km)
                rem+=wt*(r_.sum(0)*dx*dx)@T
    return wave/norm,rays/norm,rem/norm
def potential_check():
    """A'(x)=x cross int_1^inf t j(tx) dt : curl A'=j, A'=0 outside the source ball"""
    j=lambda x:sum(np.cross(-2*N*np.clip(1-((x-np.array(c))**2).sum(-1)/R**2,0,None)[...,None]**(N-1)*(x-np.array(c))/R**2,a) for a,R,c in SPIN)
    y,V=leggauss(400)
    def Ap(x):
        r=np.linalg.norm(x);T_=max(RS/r,1.);t=1+(T_-1)*(y+1)/2;return np.cross(x,((V*(T_-1)/2*t)[:,None]*j(t[:,None]*x)).sum(0))
    rng=np.random.default_rng(5);worst=0
    for _ in range(12):                                   # fourth-order differences, step proportional to r (A~1/r at the origin)
        x=rng.normal(size=3);r=rng.uniform(.05,.4);x*=r/np.linalg.norm(x);e=.01*r
        J=np.array([(8*(Ap(x+e*d)-Ap(x-e*d))-(Ap(x+2*e*d)-Ap(x-2*e*d)))/(12*e) for d in np.eye(3)]);curl=np.array([J[1,2]-J[2,1],J[2,0]-J[0,2],J[0,1]-J[1,0]])
        worst=max(worst,np.abs(curl-j(x)).max())
    return worst,np.abs(Ap(np.array([0,RS*1.0001,0]))).max(),np.abs(j(np.array(SPIN[0][2])+.1)).max()
if __name__=='__main__':
    import os
    TAB=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','tables','firstcompact.tex')
    print('source radius r_s = %.3f b'%RS);print('vector potential: max|curl A-j| = %.1e, |A| outside = %.1e, |j| ~ %.1f'%potential_check())
    print(' k0 b  w/b   h  comp        wave             rays          (wave-rays)/kick  Eq. (14)/kick   mismatch/kick');rows=[]
    X=lambda v:'%s\\times10^{%d}'%(('%.3e'%v).split('e')[0],int(('%.3e'%v).split('e')[1]))
    for k0b,k0w in ((20,6.),(40,12.),(40,8.),(40,5.6),(40,4.)):
        for h in (1,-1):
            a,r,m=moments(k0w,k0b,h);n=np.linalg.norm(r);rows.append((k0b,k0w/k0b,h,(a[1]-r[1])/n,m[1]/n,np.linalg.norm(a-r-m)/n))
            for c,l in ((1,'y'),(2,'z')): print('%5g %5.2f  %+d   %s  %.12f  %.12f  %+.6e  %+.6e  %.1e'%(k0b,k0w/k0b,h,l,a[c],r[c],(a[c]-r[c])/n,m[c]/n,abs(a[c]-r[c]-m[c])/n),flush=True)
    with open(TAB,'w') as fh:
        fh.write('\\begin{tabular}{rrrccc}\n\\hline\\hline\n$\\omega_0b$ & $w/b$ & $h$ & wave minus rays & Eq.~(\\Lref{rem}) & mismatch\\\\\n\\hline\n')
        for k,f,h,d,m,e in rows: fh.write('$%d$ & $%.2f$ & $%+d$ & $%s$ & $%s$ & $%s$\\\\\n'%(k,f,h,X(d),X(m),'%s\\times10^{%d}'%(('%.0e'%e).split('e')[0],int(('%.0e'%e).split('e')[1]))))
        fh.write('\\hline\\hline\n\\end{tabular}\n')
