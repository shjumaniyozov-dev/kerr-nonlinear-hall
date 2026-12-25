"""Figures of the Letter from data/data_packet.csv.  usage: make_figures.py [1|2|3]"""
import sys,os,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,Arc,Circle,Ellipse
HERE=os.path.dirname(os.path.abspath(__file__));OUT=os.path.join(HERE,'..','figures')
plt.rcParams.update({'font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'font.family':'serif','mathtext.fontset':'cm',
 'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'axes.linewidth':.7,'lines.linewidth':1.2})
C={'light':'#0B5CAD','scalar':'#8A5A00','odd':'#7A2A6B','grey':'#6B6B6B'}
def fig1():
    f,ax=plt.subplots(figsize=(3.4,2.15));ax.set_aspect('equal');ax.axis('off');ax.set_xlim(-5.3,5.0);ax.set_ylim(-1.75,4.35)
    ar=lambda p,q,**k:ax.add_patch(FancyArrowPatch(p,q,arrowstyle=k.pop('st','-|>'),mutation_scale=k.pop('ms',8),lw=k.pop('lw',1),shrinkA=0,shrinkB=0,**k))
    ax.add_patch(Circle((0,0),.42,color='#222222'))
    ax.add_patch(Arc((0,0),1.5,1.5,theta1=200,theta2=490,color=C['grey'],lw=1));ar((.753*np.cos(np.radians(-150)),.753*np.sin(np.radians(-150))),(-.76,-.18),color=C['grey'],ms=7,lw=.8)
    ax.text(-.98,-1.42,r'mass $M$, spin $\pm a$',fontsize=8)
    b=2.5;ax.plot([-5.1,0],[b,b],color=C['grey'],lw=.7,ls=(0,(4,3)))
    ax.plot([0,0],[.46,b],color=C['grey'],lw=.7);ax.text(.13,1.35,r'$b$',fontsize=9)
    ax.add_patch(Ellipse((-4.0,b),.75,.95,color=C['light'],alpha=.3,lw=0));ax.add_patch(Ellipse((-4.0,b),.38,.48,color=C['light'],alpha=.6,lw=0))
    ax.text(-5.2,3.28,r'packet, $h=\pm1$',fontsize=8,color=C['light'])
    ar((-4.62,b-.47),(-4.62,b+.47),st='<|-|>',ms=5,lw=.7,color='k');ax.text(-5.1,b-.38,r'$w$',fontsize=9)
    x=np.linspace(-3.5,4.1,200);g=lambda sl:b-sl*(np.sqrt(x*x+1.6)+x)/2
    ax.plot(x,g(.52),color=C['grey'],lw=1.1,ls=(0,(5,2)));ax.plot(x,g(.36),color=C['light'],lw=1.5)
    ax.plot([4.1,4.1],[-1.3,3.5],color='k',lw=1.8);ax.text(4.1,3.63,'screen',ha='center',fontsize=8)
    y1,y2=g(.36)[-1],g(.52)[-1]
    ar((4.42,y2),(4.42,y1),st='<|-|>',ms=5,lw=.8,color='k');ax.text(4.52,(y1+y2)/2,r'$\delta Y$',fontsize=8,va='center')
    ax.text(1.35,2.42,'wave centroid',fontsize=8,color=C['light']);ax.text(1.0,.62,'ray bundle',fontsize=8,color=C['grey'])
    ar((-4.9,-1.35),(-4.0,-1.35),color='k',lw=.8);ar((-4.9,-1.35),(-4.9,-.45),color='k',lw=.8);ax.text(-3.9,-1.45,r'$x$',fontsize=9);ax.text(-4.98,-.36,r'$y$',fontsize=9)
    ar((.5,-.35),(4.05,-.9),st='-|>',ms=7,lw=.7,color=C['grey']);ax.text(2.0,-1.02,r'$R$',fontsize=9)
    f.subplots_adjust(0,0,1,1);f.savefig(os.path.join(OUT,'fig1.pdf'));f.savefig('/tmp/fig1.png',dpi=300)
def fig2():
    from packet_test import load,FREQ,A
    R=load();W=[];s=[];o=[];z=[];sc=[]
    for w,b in FREQ:
        p=[r for r in R if r[:4]==('static',w,b,.1)];q=[r for r in R if r[:4]==('rotation',w,b,.1)]
        if p and q: W.append(w);s.append(p[0][5]/(w*w*b**4));z.append(p[0][7]/(w*b**3));o.append(-q[0][5]*A/(w*w*b**5));sc.append(p[0][4]/(w*w*b**4))
    W=np.array(W);f,ax=plt.subplots(figsize=(3.4,2.6));i=list(W).index(2.5);x=np.array([W[0]*.88,W[-1]*1.12])
    for y,n,c,m in ((z,-1,C['odd'],'D'),(s,-2,C['light'],'o'),(sc,-2,C['scalar'],'^'),(o,-2,C['light'],'s')):
        ax.loglog(x,y[i]*(x/2.5)**n,color=c,lw=1,ls='-' if m!='s' else (0,(4,2)));ax.loglog(W,y,m,color=c,ms=4.5,mfc='w' if m=='s' else c,mew=1.1)
    for px,py,t,c in ((1.95,1.12e-4,'out of plane, odd in $h$',C['odd']),(1.95,3.6e-6,'static, light',C['light']),(2.0,6.3e-7,'static, scalar',C['scalar']),(1.3,1.7e-7,r'$|\mathcal{D}_Y|/R$, light',C['light'])): ax.text(px,py,t,color=c,fontsize=7)
    ax.set_xlabel(r'frequency $M\omega$');ax.set_ylabel('shift of exit direction (rad)');ax.set_xlim(*x)
    ax.set_xticks([1.25,1.75,2.5,3.5,5][:len(W)]);ax.set_xticklabels(['1.25','1.75','2.5','3.5','5'][:len(W)]);ax.minorticks_off()
    f.tight_layout(pad=.4);f.savefig(os.path.join(OUT,'fig2.pdf'));f.savefig('/tmp/fig2.png',dpi=300)
def fig3():
    from packet_test import load,extrap,limits,PRED
    R=load();E=extrap(R);L=limits(E);f,ax=plt.subplots(1,2,figsize=(3.4,2.15),gridspec_kw={'width_ratios':[1.35,1],'wspace':.5})
    st={('static',0):(C['scalar'],'^',1),('static',1):(C['light'],'o',1),('rotation',0):(C['scalar'],'v',0),('rotation',1):(C['light'],'s',0)}
    ax[0].set_zorder(1);nm={('static',0):'static, scalar',('static',1):'static, light',('rotation',0):'rotation, scalar',('rotation',1):'rotation, light'}
    a=ax[0];x=np.linspace(0,.026,60)
    for k,(c,m,fill) in st.items():
        bs=[40,80,160,320];y=[E[k+(100.,b)][0]/PRED[k] for b in bs]
        a.plot(x,np.polyval(L[k],x)/PRED[k],color=c,lw=.9,ls='-' if fill else (0,(4,2)));a.plot(1/np.array(bs),y,m,color=c,ms=4 if k[1] else 8,mfc=c if (fill and k[1]) else 'w',mew=1,label=nm[k],zorder=3+k[1])
    a.axhline(1,color=C['grey'],lw=.7,ls=':');a.set_xlim(0,.0265);a.set_ylim(.96,1.62);a.set_xlabel(r'$M/b$');a.set_ylabel('exact / predicted');a.legend(loc='upper left',handlelength=1,borderpad=0,labelspacing=.35,handletextpad=.4)
    a.set_xticks([0,.01,.02]);a.set_title('(a)',loc='left',fontsize=8)
    a=ax[1]
    for k in (('static',1),('rotation',1)):
        c,m,fill=st[k];q=[r for r in R if r[0]==k[0] and r[1]==1.25 and r[2]==80];a.plot([r[3] for r in q],[r[5]/PRED[k] for r in q],m+'-',color=c,ms=4,mfc=c if fill else 'w',lw=.8,ls='-' if fill else (0,(4,2)))
    a.set_xlabel(r'$w/b$');a.set_xlim(.063,.127);a.set_xticks([.07,.09,.11]);a.set_title('(b)',loc='left',fontsize=8)
    f.subplots_adjust(.135,.18,.985,.92);f.savefig(os.path.join(OUT,'fig3.pdf'));f.savefig('/tmp/fig3.png',dpi=300)
if __name__=='__main__':
    for n in (sys.argv[1:] or ['1','2','3']): globals()['fig'+n]()
