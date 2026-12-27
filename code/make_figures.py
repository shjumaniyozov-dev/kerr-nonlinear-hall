"""Figures of the Letter from data/data_packet.csv.  usage: make_figures.py [1|2|3]   -> figures/fig<n>.pdf"""
import sys,os,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,Arc,Circle,Ellipse
HERE=os.path.dirname(os.path.abspath(__file__));OUT=os.path.join(HERE,'..','figures')
plt.rcParams.update({'font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'font.family':'serif','mathtext.fontset':'cm',
 'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'axes.linewidth':.7,'lines.linewidth':1.2})
C={'light':'#0B5CAD','scalar':'#8A5A00','odd':'#7A2A6B','grey':'#6B6B6B'}
A=0.8
def save(f,n): f.savefig(os.path.join(OUT,'fig%d.pdf'%n)); f.savefig('/tmp/fig%d.png'%n,dpi=300); return f
def fig1():
    f,ax=plt.subplots(figsize=(3.4,2.2));ax.set_aspect('equal');ax.axis('off');ax.set_xlim(-5.3,5.25);ax.set_ylim(-1.95,4.35)
    ar=lambda p,q,**k:ax.add_patch(FancyArrowPatch(p,q,arrowstyle=k.pop('st','-|>'),mutation_scale=k.pop('ms',8),lw=k.pop('lw',1),shrinkA=0,shrinkB=0,**k))
    ax.add_patch(Circle((0,0),.42,color='#222222'))
    th=np.radians(np.linspace(205,-40,80));ax.plot(.78*np.cos(th),.78*np.sin(th),color=C['grey'],lw=1);ar((.78*np.cos(th[-6]),.78*np.sin(th[-6])),(.78*np.cos(th[-1]+-.06),.78*np.sin(th[-1]-.06)),color=C['grey'],ms=8,lw=.8)
    ax.text(-2.55,.55,r'$a>0$',fontsize=8,color=C['grey']);ax.plot([-1.42,-.8],[.62,.32],color=C['grey'],lw=.5)
    ax.text(-.95,-1.35,r'$M$,',fontsize=8);ax.add_patch(Circle((-.1,-1.22),.17,fill=False,lw=.8))
    d=.17/np.sqrt(2);ax.plot([-.1-d,-.1+d],[-1.22-d,-1.22+d],'k',lw=.8);ax.plot([-.1-d,-.1+d],[-1.22+d,-1.22-d],'k',lw=.8);ax.text(.18,-1.35,r'$\mathbf{J}$ ($a>0$)',fontsize=8)
    b=2.5;ax.plot([-5.1,0],[b,b],color=C['grey'],lw=.7,ls=(0,(4,3)))
    ax.plot([0,0],[.46,b],color=C['grey'],lw=.7);ax.text(.13,1.4,r'$b$',fontsize=9)
    ax.add_patch(Ellipse((-4.0,b),.75,.95,color=C['light'],alpha=.3,lw=0));ax.add_patch(Ellipse((-4.0,b),.38,.48,color=C['light'],alpha=.6,lw=0))
    ax.text(-5.2,3.28,r'packet, $h=\pm1$',fontsize=8,color=C['light'])
    ar((-4.62,b-.47),(-4.62,b+.47),st='<|-|>',ms=5,lw=.7,color='k');ax.text(-5.15,b-.75,r'$w$',fontsize=9)
    x=np.linspace(-3.5,4.0,200);g=lambda sl:b-sl*(np.sqrt(x*x+1.6)+x)/2
    ax.plot(x,g(.52),color=C['grey'],lw=1.1,ls=(0,(5,2)));ax.plot(x,g(.36),color=C['light'],lw=1.5)
    ax.plot([4.0,4.0],[-1.3,3.5],color='k',lw=1.8);ax.text(4.0,3.66,'screen',ha='center',fontsize=8)
    ar((4.0,2.55),(4.85,2.55),color='k',ms=8,lw=.9);ax.text(4.5,2.75,r'$\hat{\mathbf{n}}$',fontsize=8)
    y1,y2=g(.36)[-1],g(.52)[-1]
    ar((4.3,y2),(4.3,y1),st='-|>',ms=7,lw=.9,color='k');ax.plot([4.05,4.4],[y2,y2],'k',lw=.6);ax.plot([4.05,4.4],[y1,y1],'k',lw=.6);ax.text(4.47,(y1+y2)/2,r'$\delta Y$',fontsize=8,va='center')
    ax.text(1.35,2.45,'wave centroid',fontsize=8,color=C['light']);ax.text(1.0,.32,'ray bundle',fontsize=8,color=C['grey'])
    ar((-4.9,-1.35),(-4.0,-1.35),color='k',lw=.8);ar((-4.9,-1.35),(-4.9,-.45),color='k',lw=.8);ax.text(-3.9,-1.45,r'$x$',fontsize=9);ax.text(-4.98,-.36,r'$y$',fontsize=9)
    ar((1.0,-.38),(3.95,-.85),st='-|>',ms=7,lw=.7,color=C['grey']);ax.text(2.3,-1.05,r'$R$',fontsize=9)
    f.subplots_adjust(0,0,1,1);return save(f,1)
def fig2():
    from extrapolate import load
    R=[r for r in load() if r['b']==40 and r['w_over_b']==.1];S=sorted((r for r in R if r['kind']=='static'),key=lambda r:r['omega_b']);O=sorted((r for r in R if r['kind']=='rotation'),key=lambda r:r['omega_b'])
    wb=np.array([r['omega_b'] for r in S]);W=wb/40;i=list(wb).index(100);x=np.array([W[0]*.88,W[-1]*1.12]);u=1/(W*W*40.**4)
    Y=[(np.array([r['out_of_plane'] for r in S])/(W*40.**3),-1,C['odd'],'D','out of plane, odd in $h$'),(np.array([r['light'] for r in S])*u,-2,C['light'],'o','static, light'),
       (np.array([r['scalar'] for r in S])*u,-2,C['scalar'],'^','static, scalar'),(-np.array([r['light'] for r in O])*u*A/40,-2,C['light'],'s',r'$|\mathcal{D}_Y|/R$, light')]
    f,(ax,az)=plt.subplots(2,1,figsize=(3.4,3.25),sharex=True,gridspec_kw={'height_ratios':[2.5,1],'hspace':.1})
    for y,n,c,m,t in Y:
        mf='w' if m=='s' else c
        ax.loglog(x,y[i]*(x/W[i])**n,color=c,lw=1,ls='-' if m!='s' else (0,(4,2)));ax.loglog(W,y,m,color=c,ms=4.5,mfc=mf,mew=1.1)
        az.semilogx(W,100*(y/(y[i]*(W/W[i])**n)-1),m,color=c,ms=4,mfc=mf,mew=1,ls='-' if m!='s' else (0,(4,2)),lw=.7)
    for px,py,t,c in ((2.1,1.1e-4,Y[0][4],C['odd']),(2.1,3.4e-6,Y[1][4],C['light']),(1.36,1.65e-6,'scalar',C['scalar']),(1.2,1.3e-7,Y[3][4],C['light'])): ax.text(px,py,t,color=c,fontsize=7)
    ax.set_ylabel('shift of exit direction (rad)');az.set_xlabel(r'frequency $M\omega$');az.set_ylabel('deviation (%)');az.axhline(0,color=C['grey'],lw=.7,ls=':');ax.set_xlim(*x);ax.set_ylim(1.2e-8,3e-4);az.set_ylim(-1.2,3.1)
    ax.minorticks_off();az.minorticks_off();az.set_xticks(W);az.set_xticklabels(['%g'%q for q in W])
    f.align_ylabels();f.subplots_adjust(.17,.12,.985,.985);return save(f,2)
def fig3():
    from extrapolate import load,width,single,summary,PRED,Q
    R=load();res=summary(R);BS=sorted({r['b'] for r in R})
    st={Q[0]:(C['scalar'],'^',1,'static, scalar'),Q[1]:(C['light'],'o',1,'static, light'),Q[3]:(C['scalar'],'v',0,'rotation, scalar'),Q[4]:(C['light'],'s',0,'rotation, light')}
    f=plt.figure(figsize=(3.4,3.55));a=f.add_axes([.135,.555,.845,.39]);x=np.linspace(0,.0262,80)
    for k,(c,m,fill,t) in st.items():
        co=res[k][3];y=[width(R,k,b)[0]/PRED[k] for b in BS]
        a.plot(x,np.polyval(co[::-1],x)/PRED[k],color=c,lw=.9,ls='-' if fill else (0,(4,2)),zorder=2);big=k[1]=='scalar'
        a.plot(1/np.array(BS),y,m,color=c,ms=7 if big else 3.6,mfc=c if (fill and not big) else 'w',mew=1,label=t,zorder=3+(not big))
    a.axhline(1,color=C['grey'],lw=.7,ls=':');a.set_xlim(0,.0262);a.set_ylim(.96,1.43);a.set_xlabel(r'$M/b$',labelpad=1);a.set_ylabel('exact / predicted');a.legend(loc='upper left',handlelength=1,borderpad=0,labelspacing=.3,handletextpad=.4)
    a.set_xticks([0,.005,.01,.015,.02,.025]);a.text(-.13,1.09,'(a)',transform=a.transAxes,fontsize=8,va='top',ha='left')
    # (b) single-frequency fits relative to the common fit
    a=f.add_axes([.165,.105,.345,.31]);w=np.array([100,140,200,300])
    for k in (Q[1],Q[4]):
        c,m,fill,t=st[k]
        for b,al,mk in ((80,1,m),(320,1,{'o':'D','s':'P'}[m])):
            ref=width(R,k,b)[0];a.plot(w,[100*(single(R,k,b,q)/ref-1) for q in w],mk,color=c,ms=4 if b==80 else 3.4,mfc=c if fill else 'w',mew=1,ls='-' if fill else (0,(4,2)),lw=.8,label=None)
    a.axhline(0,color=C['grey'],lw=.7,ls=':');a.set_xlabel(r'$\omega b$',labelpad=1);a.set_ylabel('difference (%)',labelpad=1);a.set_xlim(80,320);a.set_xticks([100,200,300]);a.set_ylim(-.36,.09);a.text(-.42,1.09,'(b)',transform=a.transAxes,fontsize=8,va='top')
    a=f.add_axes([.62,.105,.36,.31]);ks=(Q[1],Q[0],Q[4],Q[3])
    for i,k in enumerate(ks):
        c,m,fill,t=st[k];v,s=res[k][:2];a.errorbar(100*(v/PRED[k]-1),-i,xerr=100*s/abs(PRED[k]),fmt=m,color=c,ms=4,mfc=c if (fill and k[1]=='light') else 'w',mew=1,capsize=2,lw=.9)
    a.axvline(0,color=C['grey'],lw=.7,ls=':');a.set_yticks([]);a.spines['left'].set_visible(False);a.set_ylim(-3.6,.6);a.set_xlabel('limit vs predicted (%)',labelpad=1);a.set_xlim(-.115,.115);a.set_xticks([-.1,0,.1]);a.text(-.06,1.09,'(c)',transform=a.transAxes,fontsize=8,va='top')
    return save(f,3)
if __name__=='__main__':
    for n in (sys.argv[1:] or ['1','2','3']): globals()['fig'+n]()
