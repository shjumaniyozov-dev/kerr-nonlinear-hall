"""Exact Teukolsky eigenphases on a tensor grid (l, n=l-|m|) for the packet test.  M=1.
usage: exact_phases.py omega b a [NL NN]   ->  data/phases/phases_<omega>_<b>_<a>.npz
Nodes are Chebyshev points in 1/L for l between 0.3 L0 and 1.72 L0 (L0=omega b) and in (l-|m|)/l from 0 to 0.36.
Ray at y=+b moves along +x, so m<0 on the packet; a>0 below means corotation (m*a_code>0).
Stored: v0, v1 = 2 delta mod 2 pi for spin 0 and 1; g0, g1 = remainder after the leading semiclassical terms.
The eigenphases come from teukolsky_fast.cpp; pass --slow to use the 140-bit solver teukolsky.py."""
import os,subprocess,sys,time
import numpy as np
from mpmath import mp,pi as mpi
mp.dps=34;PI=float(np.pi)
HERE=os.path.dirname(os.path.abspath(__file__));DIR=os.path.join(HERE,'..','data','phases')
def binary():
    exe=os.path.join(HERE,'teukolsky_fast');src=exe+'.cpp'
    if not os.path.exists(exe) or os.path.getmtime(exe)<os.path.getmtime(src):
        subprocess.run(['g++','-O3','-march=native','-ffp-contract=off','-o',exe,src,'-lquadmath'],check=True)
    return exe
def nodes(L0,a,NL=29,NN=6,lo=.3,hi=1.72):
    x=np.cos(np.pi*(np.arange(NL)+.5)/NL)*(1/lo-1/hi)/2+(1/lo+1/hi)/2
    ls=np.sort(np.round(L0/x-.5).astype(int))
    for i in range(1,NL): ls[i]=max(ls[i],ls[i-1]+1)          # distinct integers near the Chebyshev points
    f=.18*(1-np.cos(np.pi*np.arange(NN)/(NN-1))) if a else [0.]
    return [(int(l),int(l-round(q*l))) for l in ls for q in f]
def leading(l,m,w,a,psi):
    """leading semiclassical terms of 2 delta; psi = digamma(l+1) up to a constant"""
    L=l+.5; pi=PI if isinstance(w,float) else mpi+0
    return -4*w*psi+15*pi*w*w/(4*L)+128*w**3/(6*L*L)-a*(4*m*w*w/(l*(l+1))+5*pi*m*w**3/L**3)
def remainder(p,v,w,a):
    """2 delta minus leading terms, minus pi l or 0 (whichever is smooth), unwrapped and relative to the first node.
    Done with 34 digits, so that the small remainder keeps its full double precision."""
    from mpmath import mp,mpf,digamma,pi,nint
    mp.dps=34; f=lambda x:float(x); best=None
    r0=[mpf(x)-leading(mpf(l),mpf(m),mpf(w),mpf(a),digamma(l+1)) for (l,m),x in zip(p,v)]
    ls=np.array(p)[:,0]; nl=len(np.unique(ls)); o=np.lexsort((ls-np.array(p)[:,1],-ls))
    for par in (0,1):
        r=[r0[i]-par*pi*(int(ls[i])%2) for i in o]; r=[x-r[0] for x in r]
        q=np.array([f(x-2*pi*nint(x/(2*pi))) for x in r]).reshape(nl,-1)
        q=np.unwrap(q,axis=1); c=np.unwrap(q[:,0]); q=q+(c-q[:,0])[:,None]; jump=np.abs(np.diff(q,axis=0)).max()
        k=[int(nint((x-z)/(2*pi))) for x,z in zip(r,q.ravel())]
        if best is None or jump<best[0]: best=(jump,np.array([f(x-2*pi*n) for x,n in zip(r,k)]))
    g=np.empty(len(p)); g[o]=best[1]; return g
def run(w,b,a,out,NL=29,NN=6,slow=False):
    p=nodes(w*b,a,NL,NN)
    if slow:
        import teukolsky as T
        v=np.array([[str(T.eigenphase(-s,l,m,a,w)) for s in (0,1)] for l,m in p])
    else:
        inp=''.join('%d %d %d\n'%(-s,l,m) for l,m in p for s in (0,1))
        r=subprocess.run([binary(),repr(float(a)),repr(float(w))],input=inp,capture_output=True,text=True,check=True)
        if r.stderr.strip(): print('warning:',r.stderr.strip())
        v=np.array([q.split()[3] for q in r.stdout.splitlines()]).reshape(-1,2)
    np.savez(out,pts=np.array(p),v0=v[:,0].astype(float),v1=v[:,1].astype(float),g0=remainder(p,v[:,0],w,a),g1=remainder(p,v[:,1],w,a),w=w,b=b,a=a)
def name(w,b,a): return os.path.join(DIR,'phases_%.8g_%g_%g.npz'%(w,b,a))
if __name__=='__main__':
    arg=[q for q in sys.argv[1:] if q!='--slow'];w,b,a=map(float,arg[:3]);t=time.time();os.makedirs(DIR,exist_ok=True)
    run(w,b,a,name(w,b,a),*map(int,arg[3:5]),slow='--slow' in sys.argv);print(arg,'%.0f s'%(time.time()-t),flush=True)
