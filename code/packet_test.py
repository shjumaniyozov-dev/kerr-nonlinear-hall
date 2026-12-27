"""Finite-packet test of the exit shift.  usage: packet_test.py compute [nproc] | budget
Needs data/phases/ from exact_phases.py.  M=1; a>0 corotating; |a|=0.8.  Analysis: extrapolate.py.
Units: static M^2/(omega^2 b^4), rotation a M^2/(omega^2 b^5), out of plane M^2/(omega b^3).
Columns: scalar and light refer to the energy-density bundle, light_band to the band-position bundle."""
import csv,os,sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from packet import Wave,fit_phase
from rays import bundle
from exact_phases import name
HERE=os.path.dirname(os.path.abspath(__file__));DATA=os.path.join(HERE,'..','data');OUT=os.path.join(DATA,'data_packet.csv')
A=0.8
BS=(40,60,80,120,160,240,320,640);WB=(50,70,100,140,200,300);FR=(.05,.06,.07,.08,.1,.12)
COL=('kind','omega_b','b','w_over_b','scalar','light','light_band','out_of_plane')
def shifts(w,b,wd,a,hs=(0,1),nsig=8.,fit=(25,6,0),n=12):
    """wave minus ray direction: {'scalar','light','band','nz'}"""
    G=bundle(w,b,wd,a,n=n) if hs==(0,1) else bundle(w,b,wd,a,cases=tuple((h,'energy') for h in hs),n=n)
    r={}
    for h in hs:
        f=fit_phase(name(w,b,a),w,w*b,abs(h),*fit)[0];W=Wave(w,b,wd,h,nsig=nsig);ny=W.out(f,-a*w)
        r[h]=ny-G[h,'energy'][0];r[h,'nz']=W.nz-G[h,'energy'][1]
        if (h,'band') in G: r['band']=ny-G[h,'band'][0]
    return r
def job(k):
    kind,wb,b,fr=k;w=wb/b
    if kind=='static':
        r=shifts(w,b,fr*b,0.);u=w*w*b**4
        return k+(r[0]*u,r[1]*u,r['band']*u,-r[1,'nz']*w*b**3)
    p,m=shifts(w,b,fr*b,A),shifts(w,b,fr*b,-A);u=w*w*b**5/A
    return k+tuple((p[q]-m[q])/2*u for q in (0,1,'band'))+(0.,)
def compute(nproc=2):
    ks=[(kind,wb,b,f) for wb in WB for b in BS for f in FR if wb*f>=4.99 for kind in ('static','rotation') if all(os.path.exists(name(wb/b,b,a)) for a in (0.,A,-A))]
    with ProcessPoolExecutor(nproc) as ex,open(OUT,'w',newline='') as fh:
        c=csv.writer(fh);c.writerow(COL)
        for r in ex.map(job,ks): c.writerow(r[:4]+tuple('%.10g'%x for x in r[4:]));fh.flush()
def budget():
    """effect of every numerical parameter on the scaled shift, b=40M and 320M"""
    base=dict(nsig=8.,fit=(25,6,0),n=12);rows=[]
    def scaled(wb,b,fr,**kw):
        w=wb/b;q={**base,**kw};s=shifts(w,b,fr*b,0.,**q);p,m=(shifts(w,b,fr*b,x,**q) for x in (A,-A))
        return np.array([s[0]*w*w*b**4,s[1]*w*w*b**4,(p[0]-m[0])/2*w*w*b**5/A,(p[1]-m[1])/2*w*w*b**5/A])
    for wb,b,fr in ((100,40,.08),(200,40,.08),(100,320,.08),(200,320,.08)):
        z=scaled(wb,b,fr)
        for lab,kw in (('partial waves, 7 widths',dict(nsig=7.)),('partial waves, 9 widths',dict(nsig=9.)),('phase fit (21,6)',dict(fit=(21,6,0))),
                       ('phase fit (25,6,1)',dict(fit=(25,6,1))),('phase fit (25,5)',dict(fit=(25,5,0))),('rays 10^4',dict(n=10)),('rays 14^4',dict(n=14))):
            d=scaled(wb,b,fr,**kw)-z;rows.append([wb,b,fr,lab]+['%.1e'%x for x in d]);print(rows[-1],flush=True)
        # helicity symmetry
        w=wb/b;s=shifts(w,b,fr*b,A,hs=(1,-1));rows.append([wb,b,fr,'h=+1 minus h=-1','','','','%.1e'%((s[1]-s[-1])*w*w*b**5/A)]);print(rows[-1],flush=True)
    with open(os.path.join(DATA,'data_budget.csv'),'w',newline='') as fh:
        c=csv.writer(fh);c.writerow(['omega_b','b','w_over_b','change','static_scalar','static_light','rotation_scalar','rotation_light']);c.writerows(rows)
    budget_table()
def budget_table():
    X=lambda v:'--' if v=='' else ('$0$' if float(v)==0 else '$%s\\times10^{%d}$'%(v.split('e')[0],int(v.split('e')[1])))
    lab={'partial waves, 7 widths':'partial waves within 7 widths','partial waves, 9 widths':'partial waves within 9 widths','phase fit (21,6)':'phase fit of degree $(20,5)$','phase fit (25,6,1)':'phase fit, reduced mixed terms','phase fit (25,5)':'phase fit of degree $(24,4)$',
         'rays 10^4':'$10^4$ rays','rays 14^4':'$14^4$ rays','h=+1 minus h=-1':'$h=+1$ minus $h=-1$'}
    with open(os.path.join(DATA,'data_budget.csv')) as fh: rows=list(csv.reader(fh))[1:]
    with open(os.path.join(HERE,'..','tables','budget.tex'),'w') as fh:
        fh.write('\\begin{tabular}{rrlcccc}\n\\hline\\hline\n$b/M$ & $\\omega b$ & change & static, scalar & static, light & rotation, scalar & rotation, light\\\\\n\\hline\n');last=None
        for r in rows: fh.write(('$%s$ & $%s$'%(r[1],r[0]) if (r[1],r[0])!=last else ' & ')+' & '+lab[r[3]]+' & '+' & '.join(X(v) for v in r[4:])+'\\\\\n');last=(r[1],r[0])
        fh.write('\\hline\\hline\n\\end{tabular}\n')
if __name__=='__main__':
    if sys.argv[1]=='compute': compute(*map(int,sys.argv[2:3]))
    if sys.argv[1]=='budget': budget()
