"""Limits of the packet data (data/data_packet.csv) and their uncertainty.
Step 1, fixed b: y = sum_{i+j<=D} c_ij (w/b)^{2i} (lambdabar/w)^{2j} over all frequencies and widths.  The term i=j=1 is
(lambdabar/b)^2 and is separated from c_00 only because several omega b are used.
Step 2: c_00(b) = polynomial in M/b, value at M/b=0.
Both fits are weighted with the rounding error of a direction, NOISE=2e-16 (the residuals at b=640M reach it), and a
truncation error TRUNC=2e-6 relative (the residuals of step 1 for b<=320M).  For the rotation part, a difference of two
runs, rounding matters at b=640M.
The central value uses D=3, lambdabar/w<=0.2, w/b<=0.12, b>=40M and degree 5.  The uncertainty is the propagated rounding
error plus the largest change under the variations listed in VAR, added linearly.  No theoretical coefficient enters."""
import csv,os,sys
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));DATA=os.path.join(HERE,'..','data');TAB=os.path.join(HERE,'..','tables')
PI=np.pi;NOISE=2e-16;TRUNC=2e-6;A=0.8
Q=(('static','scalar'),('static','light'),('static','light_band'),('rotation','scalar'),('rotation','light'),('rotation','light_band'))
PRED={Q[0]:39*PI/32,Q[1]:165*PI/32,Q[2]:75*PI/32,Q[3]:-12*PI,Q[4]:-30*PI,Q[5]:-15*PI}
def load():
    return [{k:(v if k=='kind' else float(v)) for k,v in r.items()} for r in csv.DictReader(open(os.path.join(DATA,'data_packet.csv')))]
def width(R,key,b,D=3,emax=.2,fmax=.12,fmin=0,wb=None,trunc=TRUNC):
    q=[r for r in R if r['kind']==key[0] and r['b']==b and 1/(r['omega_b']*r['w_over_b'])<=emax*1.001 and fmin<=r['w_over_b']<=fmax*1.001 and (wb is None or r['omega_b'] in wb)]
    f=np.array([r['w_over_b'] for r in q])**2;e=1/(np.array([r['omega_b'] for r in q])**2*f);y=np.array([r[key[1]] for r in q])
    unit=np.array([r['omega_b'] for r in q])**2*b**2*(1 if key[0]=='static' else b/A/np.sqrt(2))      # one over the unit of the shift
    sg=np.hypot(NOISE*unit,trunc*np.abs(y))
    T=[(i,j) for i in range(D+1) for j in range(D+1-i)];X=np.stack([(f/.01)**i*(e/.01)**j for i,j in T],-1)
    P=np.linalg.pinv(X/sg[:,None]);c=P@(y/sg)
    return c[0],np.linalg.norm(P[0]),np.abs(X@c-y).max(),dict(zip(T,c)),len(y)
def limit(R,key,bmin=40,bmax=640,deg=5,**kw):
    bs=[b for b in sorted({r['b'] for r in R}) if bmin<=b<=bmax];W=[width(R,key,b,**kw) for b in bs];y=np.array([w[0] for w in W]);s=np.array([w[1] for w in W])
    if len(bs)<deg+1: return None
    x=40/np.array(bs);X=np.stack([x**i for i in range(deg+1)],-1);P=np.linalg.pinv(X/s[:,None]);c=P@(y/s)
    return c[0],np.linalg.norm(P[0]),c*40.**np.arange(deg+1),np.abs(X@c-y).max()
VAR=(('order of the width fit, 2',dict(D=2,emax=.125,fmax=.1)),('order of the width fit, 4',dict(D=4)),('lambdabar/w<=1/7',dict(emax=1/7)),('w/b<=0.10',dict(fmax=.10)),('w/b>=0.06',dict(fmin=.0599)),
     ('without omega b=300',dict(wb=(50,70,100,140,200))),('degree in M/b, 3',dict(deg=3)),('degree in M/b, 4',dict(deg=4)),('degree in M/b, 6',dict(deg=6)),('b>=60M',dict(bmin=60)),('b<=320M',dict(bmax=320)),('weights, TRUNC=1e-5',dict(trunc=1e-5)))
def summary(R):
    """{key: (value, uncertainty, variations, polynomial coefficients in M/b, rounding part)}"""
    res={}
    for k in Q:
        v,e,c,r=limit(R,k);V=[(n,limit(R,k,**kw)) for n,kw in VAR];V=[(n,x[0]-v) for n,x in V if x]
        res[k]=(v,e+max(abs(d) for _,d in V),V,c,e)
    return res
def leave_out(R,key):
    """change of the limit when one impact parameter is omitted (degree 5 and 4) or the degree is lowered with all points"""
    v=limit(R,key)[0];f=lambda b,d:limit([r for r in R if r['b']!=b],key,deg=d)[0]-v;BS=sorted({r['b'] for r in R})
    return [('$b=%dM$ omitted'%b,f(b,5),f(b,4)) for b in BS]+[('all points, degree %d'%d,limit(R,key,deg=d)[0]-v,None) for d in (4,3)]
def single(R,key,b,wb):
    """fit at one frequency only: 1, (w/b)^2, (w/b)^4, (lambdabar/w)^2"""
    q=[r for r in R if r['kind']==key[0] and r['b']==b and r['omega_b']==wb and 1/(wb*r['w_over_b'])<=.2002]
    if len(q)<5: return None
    f=np.array([r['w_over_b'] for r in q])**2;X=np.stack([0*f+1,f/.01,(f/.01)**2,1/(wb**2*f)/.01],-1)
    return np.linalg.lstsq(X,np.array([r[key[1]] for r in q]),rcond=None)[0][0]
NAME={Q[0]:'static, scalar',Q[1]:'static, light',Q[2]:'static, light, band position',Q[3]:'rotation, scalar',Q[4]:'rotation, light',Q[5]:'rotation, light, band position'}
def tables(R,res):
    BS=sorted({r['b'] for r in R});head='\\hline\\hline\n';L=[]
    dec=lambda k:3 if k[0]=='static' else 2
    with open(os.path.join(TAB,'packet.tex'),'w') as fh:        # c_00(b)
        fh.write('\\begin{tabular}{r'+'c'*6+'}\n'+head+' & \\multicolumn{3}{c}{static} & \\multicolumn{3}{c}{rotation}\\\\\n$b/M$ & scalar & light, band & light, energy & scalar & light, band & light, energy\\\\\n\\hline\n')
        for b in BS: fh.write('$%d$ & '%b+' & '.join('$%.*f$'%(dec(k)+1,width(R,k,b)[0]) for k in (Q[0],Q[2],Q[1],Q[3],Q[5],Q[4]))+'\\\\\n')
        fh.write('\\hline\nlimit & '+' & '.join('$%.*f$'%(dec(k)+1,res[k][0]) for k in (Q[0],Q[2],Q[1],Q[3],Q[5],Q[4]))+'\\\\\n')
        fh.write('predicted & '+' & '.join('$%.*f$'%(dec(k)+1,PRED[k]) for k in (Q[0],Q[2],Q[1],Q[3],Q[5],Q[4]))+'\\\\\n'+head+'\\end{tabular}\n')
    with open(os.path.join(TAB,'variation.tex'),'w') as fh:
        ks=(Q[0],Q[2],Q[1],Q[3],Q[5],Q[4]);fh.write('\\begin{tabular}{l'+'r'*6+'}\n'+head+' & \\multicolumn{3}{c}{static, change in $10^{-4}$} & \\multicolumn{3}{c}{rotation, change in $10^{-3}$}\\\\\nvariation & scalar & band & energy & scalar & band & energy\\\\\n\\hline\n')
        tr={'lambdabar/w<=1/7':'$\\bar\\lambda/w\\le1/7$','w/b<=0.10':'$w/b\\le0.10$','w/b>=0.06':'$w/b\\ge0.06$','without omega b=300':'without $\\omega b=300$','degree in M/b, 3':'degree 3 in $M/b$','degree in M/b, 4':'degree 4 in $M/b$','degree in M/b, 6':'degree 6 in $M/b$','b>=60M':'$b\\ge60M$','b<=320M':'$b\\le320M$',
            'order of the width fit, 2':'$i+j\\le2$ ($\\bar\\lambda/w\\le1/8$, $w/b\\le0.1$)','order of the width fit, 4':'$i+j\\le4$','weights, TRUNC=1e-5':'truncation error $10^{-5}$ in the weights'}
        for i,(n,_) in enumerate(VAR): fh.write(tr[n]+' & '+' & '.join('$%+.1f$'%(res[k][2][i][1]*(1e4 if k[0]=='static' else 1e3)) for k in ks)+'\\\\\n')
        fh.write('\\hline\nrounding error & '+' & '.join('$%.1f$'%(res[k][4]*(1e4 if k[0]=='static' else 1e3)) for k in ks)+'\\\\\ntotal uncertainty & '+' & '.join('$%.1f$'%(res[k][1]*(1e4 if k[0]=='static' else 1e3)) for k in ks)+'\\\\\n'+head+'\\end{tabular}\n')
    with open(os.path.join(TAB,'leaveout.tex'),'w') as fh:      # leave-one-out in b
        ks=(Q[0],Q[2],Q[1],Q[3],Q[5],Q[4]);LO=[leave_out(R,k) for k in ks]
        fh.write('\\begin{tabular}{l'+'r'*6+'}\n'+head+' & \\multicolumn{3}{c}{static, change in $10^{-4}$} & \\multicolumn{3}{c}{rotation, change in $10^{-3}$}\\\\\nfit & scalar & band & energy & scalar & band & energy\\\\\n\\hline\n')
        for i in range(len(LO[0])): fh.write(LO[0][i][0]+' & '+' & '.join('$%+.1f$'%(L_[i][1]*(1e4 if k[0]=='static' else 1e3)) for k,L_ in zip(ks,LO))+'\\\\\n')
        fh.write('\\hline\ntotal uncertainty & '+' & '.join('$%.1f$'%(res[k][1]*(1e4 if k[0]=='static' else 1e3)) for k in ks)+'\\\\\n'+head+'\\end{tabular}\n')
    with open(os.path.join(TAB,'single.tex'),'w') as fh:        # one-frequency fits
        w=(100,140,200,300);fh.write('\\begin{tabular}{rl'+'c'*5+'}\n'+head+'$b/M$ & shift & $\\omega b=100$ & $140$ & $200$ & $300$ & all frequencies\\\\\n\\hline\n')
        for b in (40,80,160,320):
            for k in (Q[1],Q[4]): fh.write(('$%d$'%b if k==Q[1] else '')+' & '+NAME[k]+' & '+' & '.join('$%.*f$'%(dec(k),single(R,k,b,q)) for q in w)+' & $%.*f$\\\\\n'%(dec(k),width(R,k,b)[0]))
        fh.write(head+'\\end{tabular}\n')
    with open(os.path.join(TAB,'freq.tex'),'w') as fh:
        X=lambda v:'%s\\times10^{%d}'%(('%.4e'%v).split('e')[0],int(('%.4e'%v).split('e')[1]))
        fh.write('\\begin{tabular}{rccc}\n'+head+'$M\\omega$ & static $\\delta n$ & $\\mathcal D_Y/R$ & out of plane\\\\\n\\hline\n')
        S={(r['kind'],r['omega_b']):r for r in R if r['b']==40 and r['w_over_b']==.1}
        for q in sorted({r['omega_b'] for r in R}):
            w=q/40;s,o=S['static',q],S['rotation',q];fh.write('$%g$ & $%s$ & $%s$ & $%s$\\\\\n'%(w,X(s['light']/(w*w*40**4)),X(o['light']*A/(w*w*40.**5)),X(s['out_of_plane']/(w*40.**3))))
        fh.write(head+'\\end{tabular}\n')
def main():
    R=load();res=summary(R)
    for k in Q:
        v,s,V,c,e=res[k];print(k,'%.4f +- %.4f (rounding %.4f)  predicted %.4f  rel %.1e +- %.1e'%(v,s,e,PRED[k],v/PRED[k]-1,s/abs(v)),'  poly',np.round(c,1))
        for n,d in V: print('      %-28s %+.5f'%(n,d))
        print('      leave one b out, degree 5 (4):',' '.join('%s %+.1e (%+.1e)'%(n.split('=')[1].split('$')[0],x,y) for n,x,y in leave_out(R,k) if y is not None))
    for i,(p,q) in enumerate(((Q[2],Q[0]),(Q[5],Q[3]))): print(('static','rotation')[i],'band dynamics = band-position light minus scalar: %.4f'%(res[p][0]-res[q][0]),' predicted %.4f'%(PRED[p]-PRED[q]))
    for i,(p,q) in enumerate(((Q[1],Q[2]),(Q[4],Q[5]))): print(('static','rotation')[i],'metric of the packet = difference of the two bundles: %.4f'%(res[p][0]-res[q][0]),' predicted %.4f'%(PRED[p]-PRED[q]))
    for k in Q:
        for b in (40,80,320): c=width(R,k,b)[3];print(k,b,'relative (lambdabar/b)^2 coefficient c11/c00 = %.1f, (w/b)^2: %.2f, (lambdabar/w)^2: %.3f'%(c[1,1]*1e4/c[0,0],c[1,0]*100/c[0,0],c[0,1]*100/c[0,0]))
    tables(R,res)
if __name__=='__main__': main()
