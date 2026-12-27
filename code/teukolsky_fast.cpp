// Double-double port of teukolsky.py (same algorithm: Frobenius start at the outer horizon, Taylor steps,
// asymptotic series).  M = 1.  About 100 times faster than the 140-bit Python version, which it reproduces
// to better than 1e-14 rad (check_fast_phases.py).
// build: g++ -O3 -march=native -ffp-contract=off -o teukolsky_fast teukolsky_fast.cpp -lquadmath
// usage: teukolsky_fast a omega < list of "s l m"   -> prints "s l m phase" with phase = arg(Bref/Binc)
#include <quadmath.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
struct dd{double h,l;dd(double a=0,double b=0):h(a),l(b){}};
static inline dd qs(double a,double b){double s=a+b;return dd(s,b-(s-a));}
static inline dd ts(double a,double b){double s=a+b,v=s-a;return dd(s,(a-(s-v))+(b-v));}
static inline dd tp(double a,double b){double p=a*b;return dd(p,__builtin_fma(a,b,-p));}
static inline dd operator+(dd a,dd b){dd s=ts(a.h,b.h),t=ts(a.l,b.l);s.l+=t.h;s=qs(s.h,s.l);s.l+=t.l;return qs(s.h,s.l);}
static inline dd operator-(dd a){return dd(-a.h,-a.l);}
static inline dd operator-(dd a,dd b){return a+(-b);}
static inline dd operator*(dd a,dd b){dd p=tp(a.h,b.h);p.l+=a.h*b.l+a.l*b.h;return qs(p.h,p.l);}
static inline dd operator/(dd a,dd b){double q=a.h/b.h;dd r=a-b*dd(q);double q2=r.h/b.h;r=r-b*dd(q2);double q3=r.h/b.h;return qs(q,q2)+dd(q3);}
static dd fromq(__float128 x){double h=(double)x;return dd(h,(double)(x-h));}
static __float128 toq(dd a){return (__float128)a.h+a.l;}
static dd ddsqrt(dd a){return fromq(sqrtq(toq(a)));}
struct C{dd r,i;C(dd a=dd(),dd b=dd()):r(a),i(b){}};
static inline C operator+(C a,C b){return C(a.r+b.r,a.i+b.i);}
static inline C operator-(C a,C b){return C(a.r-b.r,a.i-b.i);}
static inline C operator-(C a){return C(-a.r,-a.i);}
static inline C operator*(C a,C b){return C(a.r*b.r-a.i*b.i,a.r*b.i+a.i*b.r);}
static inline C operator*(dd a,C b){return C(a*b.r,a*b.i);}
static inline C operator/(C a,C b){dd n=b.r*b.r+b.i*b.i;C t=a*C(b.r,-b.i);return C(t.r/n,t.i/n);}
static inline C operator/(C a,dd b){return C(a.r/b,a.i/b);}
static inline double ab(C a){return std::hypot(a.r.h,a.i.h);}
typedef std::vector<C> VC;
// ---------------------------------------------------------------- angular eigenvalue in quad precision
typedef __float128 Q;
static Q eigen(int s,int l,int m,Q aw,int pad=40){
  if(aw==0) return (Q)(l*(l+1)-s*(s+1));
  int lmin=std::max(std::abs(m),std::abs(s)),lo=std::max(lmin,l-pad),hi=l+pad,n=hi-lo+1;
  auto d=[&](int q)->Q{return q>0?(Q)(-m*s)/((Q)q*(q+1)):(Q)0;};
  auto o=[&](int q)->Q{if(q<lmin)return 0;Q u=((Q)(q+1)*(q+1)-(Q)m*m)*((Q)(q+1)*(q+1)-s*s)/((Q)(2*q+1)*(2*q+3));return sqrtq(u)/(q+1);};
  std::vector<std::vector<Q>> H(n,std::vector<Q>(5,0));   // H[i][j-i+2]
  for(int i=0;i<n;i++){int q=lo+i;Q c2=d(q)*d(q)+o(q)*o(q)+(q-1>=lmin?o(q-1)*o(q-1):(Q)0);
    H[i][2]=(Q)q*(q+1)-s*(s+1)-aw*aw*c2+2*aw*s*d(q);
    if(i+1<n){Q v=-aw*aw*o(q)*(d(q)+d(q+1))+2*aw*s*o(q);H[i][3]=v;H[i+1][1]=v;}
    if(i+2<n){Q v=-aw*aw*o(q)*o(q+1);H[i][4]=v;H[i+2][0]=v;}}
  std::vector<Q> x(n,0);x[l-lo]=1;Q lam=H[l-lo][2];
  for(int it=0;it<40;it++){
    std::vector<std::vector<Q>> A(n,std::vector<Q>(n<9?n:9,0)); // dense small-band Gauss with partial pivoting, rows stored dense in band
    std::vector<std::vector<Q>> F(n,std::vector<Q>(n,0));
    for(int i=0;i<n;i++)for(int j=std::max(0,i-2);j<=std::min(n-1,i+2);j++)F[i][j]=H[i][j-i+2]-(i==j?lam:(Q)0);
    std::vector<Q> b=x;
    for(int i=0;i<n;i++){int p=i;for(int q=i;q<std::min(n,i+3);q++)if(fabsq(F[q][i])>fabsq(F[p][i]))p=q;
      std::swap(F[i],F[p]);std::swap(b[i],b[p]);if(F[i][i]==0)F[i][i]=1e-33Q;
      for(int q=i+1;q<std::min(n,i+3);q++){Q f=F[q][i]/F[i][i];if(f!=0){for(int j=i;j<std::min(n,i+5);j++)F[q][j]-=f*F[i][j];b[q]-=f*b[i];}}}
    for(int i=n-1;i>=0;i--){Q t=b[i];for(int j=i+1;j<std::min(n,i+5);j++)t-=F[i][j]*b[j];b[i]=t/F[i][i];}
    Q nr=0;for(auto t:b)nr+=t*t;nr=sqrtq(nr);for(int i=0;i<n;i++)x[i]=b[i]/nr;
    Q nw=0;for(int i=0;i<n;i++)for(int j=std::max(0,i-2);j<=std::min(n-1,i+2);j++)nw+=x[i]*H[i][j-i+2]*x[j];
    bool done=fabsq(nw-lam)<fabsq(nw)*1e-31Q;lam=nw;if(done)break;}
  return lam;}
// ---------------------------------------------------------------- radial equation
static void shift(const C*P,int n,dd r0,C*c){for(int i=0;i<n;i++)c[i]=P[i];
  for(int i=0;i<n-1;i++)for(int j=n-2;j>=i;j--)c[j]=c[j]+r0*c[j+1];}
struct Ode{C P2[5],P1[4],P0[5];};
static Ode polys(int s,int m,dd a,dd w,dd lam){Ode o;dd D[3]={a*a,dd(-2),dd(1)};
  for(auto&c:o.P2)c=C();for(auto&c:o.P1)c=C();for(auto&c:o.P0)c=C();
  for(int i=0;i<3;i++)for(int j=0;j<3;j++)o.P2[i+j]=o.P2[i+j]+C(D[i]*D[j]);
  dd e[2]={dd(-1),dd(1)};
  for(int i=0;i<2;i++)for(int j=0;j<3;j++)o.P1[i+j]=o.P1[i+j]+C(dd(2*(s+1))*e[i]*D[j]);
  dd K[3]={a*a*w-a*dd(m),dd(0),w};
  for(int i=0;i<3;i++)for(int j=0;j<3;j++)o.P0[i+j]=o.P0[i+j]+C(K[i]*K[j]);
  for(int i=0;i<2;i++)for(int j=0;j<3;j++)o.P0[i+j]=o.P0[i+j]+C(dd(0),dd(-2*s)*e[i]*K[j]);
  for(int j=0;j<3;j++){o.P0[j]=o.P0[j]+C(-(lam*D[j]));o.P0[j+1]=o.P0[j+1]+C(dd(0),dd(4*s)*w*D[j]);}
  return o;}
static const double TOL=2e-32;
static void step(const Ode&o,dd r0,dd h,C&R,C&dR){
  C A[5],B[4],G[5];shift(o.P2,5,r0,A);shift(o.P1,4,r0,B);shift(o.P0,5,r0,G);
  dd hp(1);for(int j=0;j<5;j++){A[j]=hp*A[j];hp=hp*h;} hp=h;for(int j=0;j<4;j++){B[j]=hp*B[j];hp=hp*h;} hp=h*h;for(int j=0;j<5;j++){G[j]=hp*G[j];hp=hp*h;}
  dd ia=dd(1)/A[0].r; static thread_local std::vector<C> c;c.clear();c.push_back(R);c.push_back(h*dR);
  C S=c[0]+c[1],T=c[1];int small=0;
  for(int k=0;;k++){C t;
    for(int j=1;j<std::min(5,k+1);j++)t=t+(dd((double)(k-j+2)*(k-j+1))*A[j].r)*c[k-j+2];
    for(int j=0;j<std::min(4,k+1);j++)t=t+(dd((double)(k-j+1))*B[j].r)*c[k-j+1];
    for(int j=0;j<std::min(5,k+1);j++)t=t+G[j]*c[k-j];
    dd f=-(ia/dd((double)(k+2)*(k+1)));C n=f*t;c.push_back(n);S=S+n;T=T+dd(k+2)*n;
    if(ab(n)<TOL*ab(S)&&k>8){if(++small>4)break;}else small=0;
    if(k>4000){fprintf(stderr,"no convergence\n");exit(1);}}
  R=S;dR=T/h;}
static void horizon(const Ode&o,int s,int m,dd a,dd w,dd x,dd&rp,C&S,C&dS){
  dd root=ddsqrt(dd(1)-a*a);rp=dd(1)+root;C A[5],B[4],G[5];shift(o.P2,5,rp,A);shift(o.P1,4,rp,B);shift(o.P0,5,rp,G);
  dd Kp=(rp*rp+a*a)*w-a*dd(m);C sig(dd(-s),-(Kp/(dd(2)*root)));C A2=A[2],B1=B[1],C0=G[0];
  VC c;c.push_back(C(dd(1)));S=C(dd(1));dS=sig/x;dd xp(1);
  for(int k=1;;k++){C e=sig+C(dd(k));C den=A2*e*(e-C(dd(1)))+B1*e+C0;C t;
    for(int j=1;j<=std::min(k,5);j++){C q=sig+C(dd(k-j));C u;if(j+2<5)u=u+A[j+2]*q*(q-C(dd(1)));if(j+1<4)u=u+B[j+1]*q;if(j<5)u=u+G[j];t=t+u*c[k-j];}
    c.push_back(-(t/den));xp=xp*x;C z=xp*c[k];S=S+z;dS=dS+z*(sig+C(dd(k)))/x;if(ab(z)<TOL*ab(S)&&k>10)break;if(k>3000)exit(2);}}
static double asym(const Ode&o,C kap,C al,dd r,C&S,C&dS){
  VC c;c.push_back(C(dd(1)));S=C(dd(1));dS=kap+al/r;double best=-1;dd rn(1);
  const C*P2=o.P2,*P1=o.P1,*P0=o.P0;C k2=kap*kap;
  for(int n=1;;n++){C t;for(int j=std::max(0,n-6);j<n;j++){C e=al-C(dd(j));int pw=3-n+j;C u;
      if(pw>=0&&pw<5)u=u+P2[pw]*k2; if(pw+1>=0&&pw+1<5)u=u+dd(2)*(P2[pw+1]*kap*e); if(pw+2>=0&&pw+2<5)u=u+P2[pw+2]*e*(e-C(dd(1)));
      if(pw>=0&&pw<4)u=u+P1[pw]*kap; if(pw+1>=0&&pw+1<4)u=u+P1[pw+1]*e; if(pw>=0&&pw<5)u=u+P0[pw]; t=t+u*c[j];}
    C e=al-C(dd(n));C u=P2[3]*k2+dd(2)*(P2[4]*kap*e)+P1[3]*kap+P0[3];c.push_back(-(t/u));rn=rn/r;C z=rn*c[n];double sz=ab(z);
    if(best>=0&&sz>best&&n>20)return best;best=sz;S=S+z;dS=dS+z*(kap+(al-C(dd(n)))/r);if(sz<TOL)return sz;}}
static double wmax=0;
static Q phase(int s,int l,int m,dd a,dd w){
  dd lam=fromq(eigen(s,l,m,toq(a*w)))+a*a*w*w-dd(2)*a*dd(m)*w;Ode o=polys(s,m,a,w,lam);
  dd root=ddsqrt(dd(1)-a*a),x=root*dd(0.4);dd rp;C R,dR;horizon(o,s,m,a,w,x,rp,R,dR);dd r=rp+x;
  double wd=w.h,rmax=std::max(std::max(60.,168./wd),std::max(1.5*l*(double)l/wd,6.*l/wd));
  while(r.h<rmax){double hh=std::min(std::min((r-rp).h*0.45,14./wd),rmax-r.h);if(hh<=0)break;step(o,r,dd(hh),R,dR);r=r+dd(hh);double n=ab(R);dd ni=dd(1)/dd(n);R=ni*R;dR=ni*dR;}
  C Si,dSi,So,dSo;C iw(dd(0),w);double e1=asym(o,-iw,C(dd(-1),dd(-2)*w),r,Si,dSi),e2=asym(o,iw,C(dd(-1-2*s),dd(2)*w),r,So,dSo);wmax=std::max(wmax,std::max(e1,e2));
  C Bi=R*dSo-So*dR,Br=Si*dR-R*dSi;C q=Br/Bi;Q ph=toq(w)*toq(r)+2*toq(w)*logq(toq(r));Q arg=atan2q(toq(q.i),toq(q.r))-2*ph;
  Q tp=2*M_PIq;arg-=tp*rintq(arg/tp);return arg;}
int main(int c,char**v){dd a=fromq(strtoflt128(v[1],0)),w=fromq(strtoflt128(v[2],0));int s,l,m;
  while(scanf("%d %d %d",&s,&l,&m)==3){Q p=phase(s,l,m,a,w);char b[64];quadmath_snprintf(b,64,"%.24Qe",p);printf("%d %d %d %s\n",s,l,m,b);fflush(stdout);}
  if(wmax>1e-24)fprintf(stderr,"asymptotic series: smallest term %.1e\n",wmax);}
