"""Properties of the bundle weights: normalisation, sign, marginals, and the two references (Letter, Appendix C)."""
import numpy as np
from rays import geometry,wigner
PI=np.pi
def study(om,wd,h,ref,N=241,X=9.):
    """W(x,K=x-axis) on a fine grid: total, negative part, second moments"""
    Kh=np.array([[1.,0,0]]);t1=np.array([[0,1.,0]]);t2=np.array([[0,0,1.]]);c=np.ones(1);sig=np.array([wd/np.sqrt(2)])
    g=np.linspace(-X,X,N)/np.sqrt(2);W=wigner(om,wd,h,ref,g,Kh,c,t1,t2,sig,nq=160)[0];x=np.sqrt(2)*sig[0]*g
    T=W.sum();return -W[W<0].sum()/T,(W*x[:,None]**2).sum()/T-((W*x[:,None]).sum()/T)**2,(W*x[None]**2).sum()/T-((W*x[None]).sum()/T)**2,((W*x[None]).sum()/T),T*(x[1]-x[0])**2
def hankel(ow,h,L=9,N=360,nq=150,dps=40):
    """Negative part at K=x-axis, eta(L)=int_{|x|<L w}|W_-|d^2x / int_{|x|<L w}W d^2x, from the one-dimensional form
    W(rho) ~ int q dq kappa^p e^{-2 (omega w)^2 (1-kappa)} J_0(q rho), p=3 (energy density) or 1 (scalar, band position),
    with dps digits.  No rounding floor.  Returns eta for L=4, 6, 9 and the smallest rho/w with W<0."""
    import mpmath as mp
    mp.mp.dps=dps;p=3 if h else 1;x,_=np.polynomial.legendre.leggauss(nq);T=[]
    for x0 in x:                                          # Gauss-Legendre nodes refined to dps digits
        z=mp.mpf(x0)
        for _ in range(5):
            a,b=mp.mpf(1),z
            for k in range(2,nq+1): a,b=b,((2*k-1)*z*b-(k-1)*a)/k
            d=nq*(z*b-a)/(z*z-1);z-=b/d
        t=(z+1)*mp.pi/4;q=2*mp.sin(t);k=mp.cos(t);T.append((q,2/((1-z*z)*d*d)*q*k**(p+1)*mp.exp(-2*mp.mpf(ow)**2*(1-k))))
    r=[mp.mpf(L*ow)*i/N for i in range(N+1)];W=[sum(c*mp.besselj(0,q*x) for q,c in T)*x for x in r]
    eta=[float(-sum(y for x,y in zip(r,W) if y<0 and x<=l*ow)/sum(y for x,y in zip(r,W) if x<=l*ow)) for l in (4,6,9)]
    first=next((float(x/ow) for x,y in zip(r,W) if y<0),None);return eta,first
def nodes(ow,h,ref,n=12,nq=44):
    """the weights as used in rays.bundle: n^4 nodes in direction and position, nq^2 points in q.
    sum|W_-|/sum W over the nodes, and the weights themselves"""
    from numpy.polynomial.hermite import hermgauss
    from rays import geometry
    g,WW,Kh,wK,c,t1,t2,x0=geometry(ow,0.,1.,n);sig=np.sqrt(c/2+1/(2*ow*ow))
    w=wigner(ow,1.,h,ref,g,Kh,c,t1,t2,sig,nq=nq)*(np.exp(g[:,None]**2+g[None,:]**2)*WW)[None]*(2*sig**2*wK)[:,None,None]
    return -w[w<0].sum()/w.sum(),w/w.sum()
if __name__=='__main__':
    print(' omega w  h  reference  negative part   var_y-w^2/2 [lb^2]   var_z-w^2/2 [lb^2]  <z>-shift [lb^2/w... ]  norm')
    for ow in (1.5,2.,3.,5.,8.):
        for h,ref in ((0,'energy'),(1,'energy'),(1,'band')):
            n,vy,vz,z,T=study(ow,1.,h,ref);print('%6.1f  %+d  %-8s %9.1e  %12.5f %12.5f  %10.2e  %.10f'%(ow,h,ref,n,(vy-.5)*ow**2,(vz-.5)*ow**2,z*ow,T))
    print('high precision, K=x-axis: omega w, wave, eta(L=4,6,9 w), first sign change of W in units of w')
    import os
    X=lambda v:'0' if v==0 else '%s\\times10^{%d}'%(('%.1e'%v).split('e')[0],int(('%.1e'%v).split('e')[1]))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','tables','eta.tex'),'w') as fh:
        fh.write('\\begin{tabular}{rlcccc}\n\\hline\\hline\n$\\omega w$ & wave & $\\eta(4)$ & $\\eta(6)$ & $\\eta(9)$ & $x_1/w$\\\\\n\\hline\n')
        for ow in (2,3,4,5,6):
            for h in (0,1):
                e,f=hankel(ow,h);print('%4.1f %s  %s  %.2f'%(ow,'light ' if h else 'scalar',' '.join('%9.1e'%x for x in e),f),flush=True)
                fh.write('%s & %s & %s & $%.2f$\\\\\n'%('$%d$'%ow if h==0 else '','light, energy density' if h else 'scalar',' & '.join('$%s$'%X(x) for x in e),f))
        fh.write('\\hline\\hline\n\\end{tabular}\n')
    print('weights at the 12^4 nodes of the bundle, double precision: negative part for nq=44,60,80 and change of the weights 44->80')
    for ow in (5.,6.,8.,12.,20.,36.):
        for h,ref in ((0,'energy'),(1,'energy'),(1,'band')):
            v=[nodes(ow,h,ref,nq=q) for q in (44,60,80)];print('%5.1f %+d %-7s'%(ow,h,ref),' '.join('%8.1e'%x[0] for x in v),'  %.1e'%np.abs(v[2][1]-v[0][1]).max(),'  nodes 10^4, 14^4: %.1e %.1e'%(nodes(ow,h,ref,n=10)[0],nodes(ow,h,ref,n=14)[0]))
