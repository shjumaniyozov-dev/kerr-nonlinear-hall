"""Properties of the bundle weights: normalisation, sign, marginals, and the two references (Letter, Appendix C)."""
import numpy as np
from rays import geometry,wigner
PI=np.pi
def study(om,wd,h,ref,N=241,X=9.):
    """W(x,K=x-axis) on a fine grid: total, negative part, second moments"""
    Kh=np.array([[1.,0,0]]);t1=np.array([[0,1.,0]]);t2=np.array([[0,0,1.]]);c=np.ones(1);sig=np.array([wd/np.sqrt(2)])
    g=np.linspace(-X,X,N)/np.sqrt(2);W=wigner(om,wd,h,ref,g,Kh,c,t1,t2,sig,nq=160)[0];x=np.sqrt(2)*sig[0]*g
    T=W.sum();return -W[W<0].sum()/T,(W*x[:,None]**2).sum()/T-((W*x[:,None]).sum()/T)**2,(W*x[None]**2).sum()/T-((W*x[None]).sum()/T)**2,((W*x[None]).sum()/T),T*(x[1]-x[0])**2
if __name__=='__main__':
    print(' omega w  h  reference  negative part   var_y-w^2/2 [lb^2]   var_z-w^2/2 [lb^2]  <z>-shift [lb^2/w... ]  norm')
    for ow in (1.5,2.,3.,5.,8.):
        for h,ref in ((0,'energy'),(1,'energy'),(1,'band')):
            n,vy,vz,z,T=study(ow,1.,h,ref);print('%6.1f  %+d  %-8s %9.1e  %12.5f %12.5f  %10.2e  %.10f'%(ow,h,ref,n,(vy-.5)*ow**2,(vz-.5)*ow**2,z*ow,T))
