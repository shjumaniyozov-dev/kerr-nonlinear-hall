"""Finite-packet test of the exit shift.  usage: packet_test.py compute | analyse
Needs data/phases/phases_<omega>_<b>_<a>.npz from exact_phases.py.  M=1; a>0 corotating; |a|=0.8.
Units: static M^2/(omega^2 b^4), rotation a M^2/(omega^2 b^5), out of plane M^2/(omega b^3)."""
import sys,os,csv,numpy as np
from concurrent.futures import ProcessPoolExecutor
from packet import Wave,fit_phase
from rays import bundle
PI=np.pi; HERE=os.path.dirname(os.path.abspath(__file__)); DATA=os.path.join(HERE,'..','data'); TAB=os.path.join(HERE,'..','tables')
fn=lambda w,b,a:os.path.join(DATA,'phases','phases_%g_%g_%g.npz'%(w,b,a))
A=0.8
def shifts(w,b,wd,a,n=10):
    r={}
    for h in (0,1,-1):
        f,res,_=fit_phase(fn(w,b,a),w,w*b,abs(h)); W=Wave(w,b,wd,h)
        ny=W.out(f,-a*w); g=bundle(w,b,wd,h,a,n=n)[0]
        r[h]=(ny-g,W.nz-bundle.nz)
    return r
def job(k):
    kind,w,b,fr=k
    if kind=='static':
        r=shifts(w,b,fr*b,0.); u=w*w*b**4
        return k+(r[0][0]*u,(r[1][0]+r[-1][0])/2*u,(r[1][0]-r[-1][0])/2*u,-(r[1][1]-r[-1][1])/2*w*b**3)
    p,m=shifts(w,b,fr*b,A),shifts(w,b,fr*b,-A); u=w*w*b**5/A
    o=lambda h:(p[h][0]-m[h][0])/2
    return k+(o(0)*u,(o(1)+o(-1))/2*u,(o(1)-o(-1))/2*u,0.)
WEAK=[(100/b,b) for b in (20,40,80,160,320)]+[(2.5,80)]
FREQ=[(w,40) for w in (1.25,1.75,2.5,3.5,5)]
def compute():
    ks=[]
    for w,b in WEAK:
        for fr in (.07,.08,.09,.1,.11,.12):
            ks+=[('static',w,b,fr),('rotation',w,b,fr)]
    ks+=[(q,w,b,.1) for w,b in FREQ if w!=2.5 for q in ('static','rotation')]
    ks=[k for k in ks if os.path.exists(fn(k[1],k[2],0 if k[0]=='static' else A)) and os.path.exists(fn(k[1],k[2],0 if k[0]=='static' else -A))]
    with ProcessPoolExecutor(2) as ex: R=list(ex.map(job,ks))
    with open(os.path.join(DATA,'data_packet.csv'),'w',newline='') as fh:
        c=csv.writer(fh);c.writerow(['kind','omega','b','w_over_b','scalar','light_even','light_odd','out_of_plane']);c.writerows(R)
def load():
    return [(r['kind'],)+tuple(float(r[k]) for k in ('omega','b','w_over_b','scalar','light_even','light_odd','out_of_plane')) for r in csv.DictReader(open(os.path.join(DATA,'data_packet.csv')))]
PRED={('static',0):39*PI/32,('static',1):165*PI/32,('rotation',0):-12*PI,('rotation',1):-30*PI}
def extrap(R):
    out={}
    for kind in ('static','rotation'):
        for w,b in WEAK:
            q=[r for r in R if r[0]==kind and r[1]==w and r[2]==b]
            if len(q)<6: continue
            f=np.array([r[3] for r in q]); M=np.stack([0*f+1,f**2,f**4,1/(w*b*f)**2],-1)
            for i in (0,1):
                y=np.array([r[4+i] for r in q]); c=np.linalg.lstsq(M,y,rcond=None)[0]; out[kind,i,w*b,b]=(c[0],np.abs(M@c-y).max())
    return out
def limits(E):
    L={}
    for (kind,i),p in PRED.items():
        bs=[40,80,160,320]; y=[E[kind,i,100.,b][0] for b in bs]; L[kind,i]=np.polyfit(1/np.array(bs),y,3)
    return L
if __name__=='__main__':
    if sys.argv[1]=='compute': compute()
    R=load();E=extrap(R);L=limits(E)
    with open(os.path.join(TAB,'packet.tex'),'w') as fh:
        fh.write('\\begin{tabular}{rrcccc}\n\\hline\\hline\n$b/M$ & $\\omega b$ & static, scalar & static, light & rotation, scalar & rotation, light\\\\\n\\hline\n')
        for w,b in WEAK:
            s=lambda k,i:'%.3f'%E[k,i,w*b,b][0] if (k,i,w*b,b) in E and not (b==20 and k=='rotation') else '--'
            fh.write('$%d$ & $%d$ & $%s$ & $%s$ & $%s$ & $%s$\\\\\n'%(b,w*b,s('static',0),s('static',1),s('rotation',0),s('rotation',1)))
        fh.write('\\hline\nEqs.~(\\Lref{diff}), (\\Lref{main}), (\\Lref{mainD}) & & $%.3f$ & $%.3f$ & $%.3f$ & $%.3f$\\\\\n\\hline\\hline\n\\end{tabular}\n'%tuple(PRED[k] for k in (('static',0),('static',1),('rotation',0),('rotation',1))))
    with open(os.path.join(TAB,'extrap.tex'),'w') as fh:
        fh.write('\\begin{tabular}{lccc}\n\\hline\\hline\nshift & extrapolated & predicted & relative difference\\\\\n\\hline\n')
        for k,n in ((('static',0),'static, scalar'),(('static',1),'static, light'),(('rotation',0),'rotation, scalar'),(('rotation',1),'rotation, light')):
            v=L[k][-1];e='%.1e'%(v/PRED[k]-1);m_,x=e.split('e');fh.write('%s & $%.3f$ & $%.3f$ & $%s\\times10^{%d}$\\\\\n'%(n,v,PRED[k],m_,int(x)));print(n,v,PRED[k],e)
        fh.write('\\hline\\hline\n\\end{tabular}\n')
    with open(os.path.join(TAB,'freq.tex'),'w') as fh:
        fh.write('\\begin{tabular}{rccc}\n\\hline\\hline\n$M\\omega$ & static $\\delta n$ & $\\mathcal D_Y/R$ & out of plane\\\\\n\\hline\n')
        X=lambda v:'%s\\times10^{%d}'%(('%.4e'%v).split('e')[0],int(('%.4e'%v).split('e')[1]))
        for w,b in FREQ:
            s=[r for r in R if r[:4]==('static',w,b,.1)];o=[r for r in R if r[:4]==('rotation',w,b,.1)]
            if s and o: fh.write('$%g$ & $%s$ & $%s$ & $%s$\\\\\n'%(w,X(s[0][5]/(w*w*b**4)),X(o[0][5]*A/(w*w*b**5)),X(s[0][7]/(w*b**3))));print(w,s[0][4:],o[0][4:])
        fh.write('\\hline\\hline\n\\end{tabular}\n')
    for k,v in E.items(): print(k,'%.4f  fit residual %.1e'%v)
    print('max helicity-odd in-plane (static)',max(abs(r[6]) for r in R if r[0]=='static'),'(rotation)',max(abs(r[6]) for r in R if r[0]=='rotation'))
    for f in sorted(os.listdir(os.path.join(DATA,'phases'))):
        d=np.load(os.path.join(DATA,'phases',f));print(f,['%.0e'%fit_phase(os.path.join(DATA,'phases',f),float(d['w']),float(d['w']*d['b']),s)[1] for s in(0,1)])
