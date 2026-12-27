"""Size of the first-order remainder, Eq. (14) of the Letter, for a point lens (r_s -> 0) and the Gaussian packets of the
Letter at fixed frequency.  omega=1, k+-=kappa K+-q/2, q=2 sin(theta), kappa=cos(theta), q.K=0, alpha = angle of q to x.
Scalar wave: the integrals over the azimuths of q and K are Bessel functions,
   wave minus rays ~ int dq dalpha sin^2(alpha) J_1(b q sin(alpha)) I_0(2 w^2 kappa sin(alpha)) (1-kappa),
   rays            ~ the same with kappa in place of (1-kappa),
evaluated with 60 digits.  Light: first_order_tail.cpp (four-dimensional sum, 113-bit arithmetic).
usage: check_first_order_tail.py [light]   ; with 'light' the C++ program is run too (about 15 min on two cores)"""
import os,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import mpmath as mp
HERE=os.path.dirname(os.path.abspath(__file__));TAB=os.path.join(HERE,'..','tables','tail.tex');DAT=os.path.join(HERE,'..','data','data_tail_light.csv')
ROWS=((20,2),(20,3),(20,4),(20,5),(40,2),(40,3),(40,4),(50,5),(50,6),(100,5))
NODES={20:(50,40,100,60),40:(80,50,160,80),50:(90,56,200,120)}          # light is computed for these omega*b
def gauss(n,dps):
    mp.mp.dps=dps;X=[];W=[]
    for x in np.polynomial.legendre.leggauss(n)[0]:
        z=mp.mpf(x)
        for _ in range(6):
            a,b=mp.mpf(1),z
            for k in range(2,n+1): a,b=b,((2*k-1)*z*b-(k-1)*a)/k
            d=n*(z*b-a)/(z*z-1);z-=b/d
        X.append((z+1)*mp.pi/4);W.append(2/((1-z*z)*d*d)*mp.pi/4)
    return X,W
def scalar(ob,ow,n,dps=60):
    X,W=gauss(n,dps);R=G=mp.mpf(0);s=[mp.sin(x) for x in X]
    for t,wt in zip(X,W):
        q,k=2*mp.sin(t),mp.cos(t);f=sum(w*y*y*mp.besselj(1,ob*q*y)*mp.besseli(0,2*mp.mpf(ow)**2*k*y) for y,w in zip(s,W))*2*k*wt;R+=(1-k)*f;G+=k*f
    return R/G
def light():
    exe=os.path.join(HERE,'first_order_tail');subprocess.run(['g++','-O3','-march=native','-o',exe,exe+'.cpp','-lquadmath'],check=True)
    job=lambda r:subprocess.run([exe,*map(str,r),*map(str,NODES[r[0]])],capture_output=True,text=True,check=True).stdout.split()
    with ThreadPoolExecutor(2) as ex: out=list(ex.map(job,[r for r in ROWS if r[0] in NODES]))
    with open(DAT,'w') as fh:
        fh.write('omega_b,omega_w,scalar,light,spin_x,spin_y,spin_z\n')
        for o in out: fh.write(','.join([o[0],o[1],o[3],o[5],o[7],o[8],o[9]])+'\n')
if __name__=='__main__':
    if 'light' in sys.argv: light()
    L={}
    if os.path.exists(DAT): L={(int(float(r.split(',')[0])),int(float(r.split(',')[1]))):[mp.mpf(x) for x in r.split(',')[2:]] for r in open(DAT).read().split()[1:]}
    tex=lambda v:'--' if v is None else '$%s\\times10^{%d}$'%((lambda s:(s[0],int(s[1])))((lambda v:('%s'%mp.nstr(v/mp.mpf(10)**int(mp.floor(mp.log10(abs(v)))),2),int(mp.floor(mp.log10(abs(v))))))(v)))
    with open(TAB,'w') as fh:
        fh.write('\\begin{tabular}{rrccccc}\n\\hline\\hline\n$\\omega b$ & $\\omega w$ & scalar wave & light, mass and spin & $e^{-b^2/w^2}$ & $e^{-b/\\bar\\lambda}$ & $e^{-2w^2/\\bar\\lambda^2}$\\\\\n\\hline\n')
        for ob,ow in ROWS:
            r=scalar(ob,ow,{20:70,40:110,50:120,100:210}[ob]);l=L.get((ob,ow));B=(mp.exp(-(mp.mpf(ob)/ow)**2),mp.exp(-ob),mp.exp(-2*ow**2))
            tot=None if l is None else l[1]-l[4]*mp.mpf('.02')                       # J along -z, a>0 corotating
            print(ob,ow,'scalar',mp.nstr(r,5),'C++' if l else '',mp.nstr(l[0],5) if l else '','light',mp.nstr(tot,5) if l else '','(mass',mp.nstr(l[1],5) if l else '',' spin J=Mb',mp.nstr(l[4],5) if l else '',') bounds',*[mp.nstr(b,2) for b in B],flush=True)
            fh.write('$%d$ & $%d$ & '%(ob,ow)+' & '.join(tex(v) for v in (r,tot)+B)+'\\\\\n')
        fh.write('\\hline\\hline\n\\end{tabular}\n')
