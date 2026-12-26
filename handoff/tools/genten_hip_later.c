// 何でもない出来事が、あとで仲間に良いことが起きたとき 強まるか（撃ちの時刻を省いた計算。書き方は genten_hip_separate.c と同じ引き寄せ）
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
static uint64_t S; static inline uint64_t nx(){S^=S<<13;S^=S>>7;S^=S<<17;return S;} static inline float uf(){return (nx()>>40)*(1.f/16777216.f);}
static float gs(){float u=uf()+1e-7f,v=uf();return sqrtf(-2*logf(u))*cosf(6.2831853f*v);}
enum{R=17200,CO=1800,L=10};
static int T[1<<16]; static void pickn(int*o,int n,int N){for(int i=0;i<N;i++)T[i]=i;for(int i=0;i<n;i++){int j=i+nx()%(N-i);int x=T[i];T[i]=T[j];T[j]=x;o[i]=T[i];}}
static const float*KY; static int cmp(const void*a,const void*b){float x=KY[*(int*)a],y=KY[*(int*)b];return x<y?1:x>y?-1:0;}
static void topk(const float*d,int N,int k,int*o){for(int i=0;i<N;i++)T[i]=i;KY=d;qsort(T,N,4,cmp);memcpy(o,T,4*k);}
typedef struct{int n,c;int*q;float*w;}Lin;
static Lin mk(int n,int c,int N){Lin l={n,c,malloc(4l*n*c),malloc(4l*n*c)};for(int h=0;h<n;h++){pickn(l.q+(long)h*c,c,N);for(int i=0;i<c;i++)l.w[(long)h*c+i]=expf(.5f*gs())/c;}return l;}
static void fw(Lin*l,const float*p,float*o,float g){for(int h=0;h<l->n;h++){const int*q=l->q+(long)h*l->c;const float*w=l->w+(long)h*l->c;float v=0;for(int i=0;i<l->c;i++)v+=p[q[i]]*w[i];o[h]+=g*v;}}
static void wr(Lin*l,int h,const float*p,float b){const int*q=l->q+(long)h*l->c;float*w=l->w+(long)h*l->c;float s=1e-9f;for(int i=0;i<l->c;i++)s+=p[q[i]];if(s<1e-6f)return;for(int i=0;i<l->c;i++)w[i]+=b*(p[q[i]]/s-w[i]);}
static void fr(Lin*l){free(l->q);free(l->w);}

// 何でもない出来事 N0（X・Y 半分ずつ）⇒ あとの出来事 N1（X・Y 半分ずつ。X だけ 濃く書く gs）⇒ 流し直し NR 回（でたらめな始まりから 海馬どうしの線だけで続け、出てきた形へ gr で書き直す。gr<0 なら 流し直すだけ）
// cv 種類で共通の割合・ov 音で共通の割合 ／ out[8]：何でもない出来事の その回だけの中身（始めの2場面から残り8場面）X前 Y前 X後 Y後、流し直しで一番近かった出来事の数 何でもないX Y・あとのX Y
void later(int seed,int H,float a,float be,float pen,float cv,float ov,int N0,int N1,float gs,int NR,float gr,float*out){
  S=88172645463325252ull+7919ull*(seed+1);for(int i=0;i<50;i++)nx(); int k=a*H+.5f,kr=.05f*R,kc=cv*kr,ks=ov*kr,NS=40,EV=N0+N1,F=EV*L,CR=H<2800?H*5/14:1000;
  Lin I=mk(H,1800,R),Q=mk(H,CR,H),O=mk(H,CO,R);for(long i=0;i<(long)H*CO;i++)O.w[i]=.02f*uf();
  int*cs=malloc(8l*kr),*sy=malloc(4l*NS*kr),*P=malloc(4l*F*kr),*W=malloc(4l*F*k),*ct=malloc(4*EV),*tmp=malloc(4*R),*now=malloc(4*R);static uint8_t mu[R];pickn(cs,kr,R);pickn(cs+kr,kr,R);for(int s=0;s<NS;s++)pickn(sy+(long)s*kr,kr,R);
  int*pp=malloc(4*EV);pickn(pp,N0,N0);for(int e=0;e<N0;e++)ct[e]=pp[e]&1;pickn(pp,N1,N1);for(int e=0;e<N1;e++)ct[N0+e]=pp[e]&1;
  for(int f=0;f<F;f++){int s=nx()%NS;int*p=P+(long)f*kr;memset(mu,0,R);int c=0;for(int i=0;i<kc;i++){p[c]=cs[ct[f/L]*kr+i];mu[p[c++]]=1;}for(int i=0;i<kr&&c<kc+ks;i++){int j=sy[(long)s*kr+i];if(!mu[j]){mu[j]=1;p[c++]=j;}}while(c<kr){int j=nx()%R;if(!mu[j]){mu[j]=1;p[c++]=j;}}}
  float*x=malloc(4*R),*p=malloc(4*R),*d=malloc(4*(H>R?H:R)),*pv=calloc(H,4),*us=calloc(H,4);
  #define WRITE(b,fst) for(int j=0;j<k;j++){int h=now[j];us[h]+=1;wr(&I,h,p,b);if(!(fst))wr(&Q,h,pv,b);const int*q=O.q+(long)h*CO;float*w=O.w+(long)h*CO;for(int c=0;c<CO;c++)w[c]+=(b)*(p[q[c]]-w[c]);}
  #define STEP for(int h=0;h<H;h++)pv[h]*=.3f;for(int j=0;j<k;j++)pv[now[j]]=1;
  #define BACK memset(x,0,4*R);for(int j=0;j<k;j++){int h=now[j];const int*q=O.q+(long)h*CO;const float*w=O.w+(long)h*CO;for(int c=0;c<CO;c++)x[q[c]]+=w[c];} topk(x,R,kr,tmp);
  for(int e=0;e<EV;e++){memset(pv,0,4*H);float b=be*(e>=N0&&ct[e]==0?gs:1);if(b>.9f)b=.9f;for(int t=0;t<L;t++){int f=e*L+t;memset(p,0,4*R);for(int i=0;i<kr;i++)p[P[(long)f*kr+i]]=1;memset(d,0,4*H);fw(&I,p,d,1);for(int h=0;h<H;h++)d[h]+=1e-7f*uf()-pen*us[h]*.05f;topk(d,H,k,now);memcpy(W+(long)f*k,now,4*k);for(int h=0;h<H;h++)us[h]*=expf(-1/300.f);WRITE(b,t==0) STEP}}
  uint8_t*mh=calloc(H,1);
  for(int ps=0;ps<2;ps++){ float r[2]={0,0};int n[2]={0,0};
    for(int e=0;e<N0;e++){memset(pv,0,4*H);for(int t=0;t<L;t++){int*q0=P+(long)(e*L+t)*kr;memset(d,0,4*H);if(t<2){memset(p,0,4*R);for(int i=0;i<kr;i++)p[q0[i]]=1;fw(&I,p,d,1);}else fw(&Q,pv,d,1);for(int h=0;h<H;h++)d[h]+=1e-7f*uf();topk(d,H,k,now);if(t>=2){BACK memset(mu,0,R);for(int i=0;i<kr;i++)mu[tmp[i]]=1;int c=0;for(int i=kc+ks;i<kr;i++)c+=mu[q0[i]];r[ct[e]]+=(float)c/(kr-kc-ks)/(L-2);}STEP}n[ct[e]]++;}
    out[ps*2]=r[0]/n[0];out[ps*2+1]=r[1]/n[1]; if(ps)break; for(int i=4;i<8;i++)out[i]=0;
    for(int m=0;m<NR;m++){memset(pv,0,4*H);pickn(now,k,H);for(int j=0;j<k;j++)pv[now[j]]=1;int*vote=calloc(EV,4);for(int t=0;t<12;t++){memset(d,0,4*H);fw(&Q,pv,d,1);for(int h=0;h<H;h++)d[h]+=1e-7f*uf()-pen*us[h]*.05f*.05f/a/20;topk(d,H,k,now);for(int h=0;h<H;h++)us[h]*=expf(-1/300.f);
        if(t>=2){memset(mh,0,H);for(int j=0;j<k;j++)mh[now[j]]=1;int bf=0,bv=-1;for(int f=0;f<F;f++){int c=0;for(int j=0;j<k;j++)c+=mh[W[(long)f*k+j]];if(c>bv){bv=c;bf=f;}}vote[bf/L]+=bv;if(gr>=0){BACK memset(p,0,4*R);for(int i=0;i<kr;i++)p[tmp[i]]=1;WRITE(be*gr,t==2)}else for(int j=0;j<k;j++)us[now[j]]+=1;}STEP}
      int b=0;for(int e=1;e<EV;e++)if(vote[e]>vote[b])b=e;out[4+(b>=N0?2:0)+ct[b]]+=1;free(vote);} }
  fr(&I);fr(&Q);fr(&O);free(cs);free(sy);free(P);free(W);free(ct);free(tmp);free(now);free(pp);free(x);free(p);free(d);free(pv);free(us);free(mh);}
