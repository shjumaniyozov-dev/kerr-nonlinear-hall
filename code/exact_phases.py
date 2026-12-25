"""Exact Teukolsky eigenphases on a tensor grid (l, n=l-|m|) for the packet test. M=1.
usage: exact_phases.py omega b a  -> phases_<omega>_<b>_<a>.npz
Ray at y=+b moves along +x, so m<0 on the packet; a>0 below means corotation (m*a_code>0)."""
import sys,numpy as np,time
from mpmath import mp,digamma
import teukolsky as T
def run(w,b,a,out,half=0.56,NL=21,NN=5):
    L0=w*b
    ls=np.unique(np.round(L0*(1+half*np.cos(np.pi*(np.arange(NL)+.5)/NL))).astype(int))
    frac=np.linspace(0,.42,NN) if a else [0.]
    pts=[];vals={0:[],1:[]}
    for l in ls:
        for f in frac:
            m=int(l-round(f*l)); pts.append((l,m))      # m>0 with spin a  == m<0 with spin -a
            for s in (0,1): vals[s].append(float(T.eigenphase(-s,int(l),m,a,w)))
    np.savez(out,pts=np.array(pts),v0=vals[0],v1=vals[1],w=w,b=b,a=a)
if __name__=='__main__':
    w,b,a=map(float,sys.argv[1:4]);t=time.time()
    import os;os.makedirs('../data/phases',exist_ok=True);run(w,b,a,'../data/phases/phases_%g_%g_%g.npz'%(w,b,a));print(sys.argv[1:],time.time()-t,flush=True)
