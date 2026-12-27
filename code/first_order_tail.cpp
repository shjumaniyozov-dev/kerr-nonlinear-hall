// Size of the first-order remainder, Eq. (14) of the Letter, for a point lens (r_s -> 0) and the packets of the Letter.
// usage: first_order_tail  omega*b  omega*w  n_theta n_alpha n_psi n_phi
// g++ -O3 -march=native -o first_order_tail first_order_tail.cpp -lquadmath
// Fixed frequency, omega=1, k+- = kappa K +- q/2, q=2 sin(theta), kappa=cos(theta), q.K=0.  113-bit arithmetic, since the
// remainder is smaller than the ray kick by 20 to 30 orders of magnitude.
// Output: remainder / ray kick of the mass, for the scalar wave, for light, and for the Faraday term of a spin J=M b along x,y,z.
#include <quadmath.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
typedef __float128 R;typedef std::vector<R> V;
static const R PI=M_PIq;
struct C{R r,i;};
static inline C operator*(C a,C b){return {a.r*b.r-a.i*b.i,a.r*b.i+a.i*b.r};}
static inline C operator+(C a,C b){return {a.r+b.r,a.i+b.i};}
static inline C operator-(C a,C b){return {a.r-b.r,a.i-b.i};}
static inline C cj(C a){return {a.r,-a.i};}
static void gl(int n,R lo,R hi,V&x,V&w){x.resize(n);w.resize(n);for(int i=0;i<n;i++){R z=cosq(PI*(i+0.75Q)/(n+0.5Q)),d=0;
  for(int it=0;it<100;it++){R a=1,b=z;for(int k=2;k<=n;k++){R c=((2*k-1)*z*b-(k-1)*a)/k;a=b;b=c;}d=n*(z*b-a)/(z*z-1);R s=b/d;z-=s;if(fabsq(s)<1e-32Q)break;}
  x[i]=(hi-lo)/2*z+(hi+lo)/2;w[i]=(hi-lo)/((1-z*z)*d*d);}}
// projection of e0=(y+i z)/sqrt2 on helicity +1, normalised: u=2 P e0/(1+k_x), P=(1-kk+i k x)/2
static inline void pol(const R*k,C*u){static const R s=1/sqrtq(2.0Q);R a=k[1]*s,b=k[2]*s,n=1/(1+k[0]);
  C ke={a,b};                                  // k.e0
  C e[3]={{0,0},{s,0},{0,s}};
  C x[3]={{-k[2]*s,k[1]*s},{0,-k[0]*s},{k[0]*s,0}};   // k x e0
  for(int j=0;j<3;j++){C ix={-x[j].i,x[j].r};u[j]=e[j]-C{k[j]*ke.r,k[j]*ke.i}+ix;u[j].r*=n;u[j].i*=n;}}
int main(int c,char**v){R b=strtoflt128(v[1],0),w2=strtoflt128(v[2],0);w2*=w2;int nt=atoi(v[3]),na=atoi(v[4]),np=atoi(v[5]),nf=atoi(v[6]);
  V t,wt,al,wa;gl(nt,0,PI/2,t,wt);gl(na,0,PI/2,al,wa);V cp(np),sp(np),cf(nf),sf(nf);
  for(int i=0;i<np;i++){cp[i]=cosq(2*PI*i/np);sp[i]=sinq(2*PI*i/np);}for(int i=0;i<nf;i++){cf[i]=cosq(2*PI*(i+0.5Q)/nf);sf[i]=sinq(2*PI*(i+0.5Q)/nf);}
  R rs=0,gs=0,rl=0,gl_=0,fa[3]={0,0,0},no=0;
  for(int i=0;i<nt;i++){R st=sinq(t[i]),k=cosq(t[i]),q=2*st;
   for(int j=0;j<na;j++){R sa=sinq(al[j]),ca=cosq(al[j]),m=wt[i]*2*k*q*wa[j]*sa;V ex(nf);for(int f=0;f<nf;f++)ex[f]=expq(-2*w2*(1-k*sa*cf[f]));
    for(int p=0;p<np;p++){R qh[3]={ca,sa*cp[p],sa*sp[p]},e1[3]={sa,-ca*cp[p],-ca*sp[p]},e2[3]={0,-sp[p],cp[p]},qy=q*qh[1];C E={cosq(b*qy),sinq(b*qy)};C mi={0,-qy};E=mi*E;   // -i q_y e^{i b q_y}
     C sD={0,0},sS[3]={{0,0},{0,0},{0,0}};R s0=0;
     for(int f=0;f<nf;f++){R a[3],d[3];for(int z=0;z<3;z++){R K=cf[f]*e1[z]+sf[f]*e2[z];a[z]=k*K+st*qh[z];d[z]=k*K-st*qh[z];}
      C o[3],n[3];pol(a,o);pol(d,n);C D={0,0};for(int z=0;z<3;z++)D=D+cj(o[z])*n[z];
      s0+=ex[f];sD.r+=ex[f]*D.r;sD.i+=ex[f]*D.i;
      for(int z=0;z<3;z++){int y=(z+1)%3,x=(z+2)%3;C X=cj(o[y])*n[x]-cj(o[x])*n[y];sS[z].r+=ex[f]*X.i;sS[z].i-=ex[f]*X.r;}}      // u'^+ S_z u = -i (u'* x u)_z
     R pot=-8*PI/(q*q);
     rs+=m*(1-k)*pot*E.r*s0;gs+=m*k*pot*E.r*s0;R x=(E*sD).r;rl+=m*(1-k)*pot*x;gl_+=m*k*pot*x;
     for(int z=0;z<3;z++)fa[z]+=m*4*PI*(E*sS[z]).r;}}}
  char s[5][40];R o[5]={rs/gs,rl/gl_,fa[0]*b/gl_,fa[1]*b/gl_,fa[2]*b/gl_};for(int i=0;i<5;i++)quadmath_snprintf(s[i],40,"%.4Qe",o[i]);
  printf("%s %s  scalar %s  light %s  spin(x,y,z) %s %s %s\n",v[1],v[2],s[0],s[1],s[2],s[3],s[4]);}
