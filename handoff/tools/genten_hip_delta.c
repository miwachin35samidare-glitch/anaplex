// 海馬の書き方を「今の形へ寄せる」から「実際 − 予測 の差」に替えると、似た記憶が残るか（撃ちの時刻を省いた計算。書き方は genten_hip_separate.c と同じ引き寄せ）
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


static float eta_(float b){return b>1?1:b;}
// 差で書く：受け手 h ごとに y ＝ Σ p w、目標 t。w += b (t − y) p ÷ Σp²（0 以上）
static void dl(Lin*l,int h,const float*p,float t,float b){const int*q=l->q+(long)h*l->c;float*w=l->w+(long)h*l->c;float y=0,s=1e-6f;for(int i=0;i<l->c;i++){float x=p[q[i]];y+=x*w[i];s+=x*x;}if(s<1e-3f)return;float g=b*(t-y)/s;for(int i=0;i<l->c;i++){float x=p[q[i]];if(x>0){w[i]+=g*x;if(w[i]<0)w[i]=0;}}}
// 出来事 EV（X・Y 半分ずつ、順はでたらめ。後ろの NL 個のうち X だけ gs 倍濃く書く）。mI・mQ・mO：0 寄せる・1 差 ／ nz 覚えるとき 入力に混ぜる乱れ（撃った体の入れ替え割合）
// out[EV]：新しい順でなく 番号順の その回だけの中身・kind[EV]：0 X
void delta(int seed,int H,float a,float be,float pen,float cv,float ov,int EV,int NL,float gs,int mI,int mQ,int mO,float nz,float*out,int*kind){
  S=88172645463325252ull+7919ull*(seed+1);for(int i=0;i<50;i++)nx();int k=a*H+.5f,kr=.05f*R,kc=cv*kr,ks=ov*kr,NS=40,F=EV*L,CR=H<2800?H*5/14:1000;
  Lin I=mk(H,1800,R),Q=mk(H,CR,H),O=mk(H,CO,R);for(long i=0;i<(long)H*CO;i++)O.w[i]=.02f*uf();
  int*cs=malloc(8l*kr),*sy=malloc(4l*NS*kr),*P=malloc(4l*F*kr),*tmp=malloc(4*R),*now=malloc(4*R),*pp=malloc(4*EV);static uint8_t mu[R];pickn(cs,kr,R);pickn(cs+kr,kr,R);for(int s=0;s<NS;s++)pickn(sy+(long)s*kr,kr,R);
  int N0=EV-NL;pickn(pp,N0,N0);for(int e=0;e<N0;e++)kind[e]=pp[e]&1;pickn(pp,NL,NL);for(int e=0;e<NL;e++)kind[N0+e]=pp[e]&1;
  for(int f=0;f<F;f++){int s=nx()%NS;int*p=P+(long)f*kr;memset(mu,0,R);int c=0;for(int i=0;i<kc;i++){p[c]=cs[kind[f/L]*kr+i];mu[p[c++]]=1;}for(int i=0;i<kr&&c<kc+ks;i++){int j=sy[(long)s*kr+i];if(!mu[j]){mu[j]=1;p[c++]=j;}}while(c<kr){int j=nx()%R;if(!mu[j]){mu[j]=1;p[c++]=j;}}}
  float*x=malloc(4*R),*p=malloc(4*R),*pn=malloc(4*R),*d=malloc(4*(H>R?H:R)),*pv=calloc(H,4),*us=calloc(H,4),*tg=calloc(H,4),*y=malloc(4*H);int*nc=malloc(4*R);
  #define STEP for(int h=0;h<H;h++)pv[h]*=.3f;for(int j=0;j<k;j++)pv[now[j]]=1;
  #define BACK memset(x,0,4*R);for(int j=0;j<k;j++){int h=now[j];const int*q=O.q+(long)h*CO;const float*w=O.w+(long)h*CO;for(int c=0;c<CO;c++)x[q[c]]+=w[c];}
  for(int e=0;e<EV;e++){memset(pv,0,4*H);float b=eta_(be*(e>=N0&&kind[e]==0?gs:1));if(b>.9f)b=.9f;for(int t=0;t<L;t++){int f=e*L+t;memset(p,0,4*R);for(int i=0;i<kr;i++)p[P[(long)f*kr+i]]=1;memcpy(pn,p,4*R);if(nz>0)for(int i=0;i<kr;i++)if(uf()<nz){pn[P[(long)f*kr+i]]=0;pn[nx()%R]=1;}
      memset(d,0,4*H);fw(&I,pn,d,1);memcpy(y,d,4*H);for(int h=0;h<H;h++)d[h]+=1e-7f*uf()-pen*us[h]*.05f*(mI?4:1);topk(d,H,k,now);for(int h=0;h<H;h++)us[h]*=expf(-1/300.f);memset(tg,0,4*H);for(int j=0;j<k;j++){tg[now[j]]=1;us[now[j]]+=1;}
      if(mI){for(int h=0;h<H;h++)if(tg[h]>0||y[h]>.3f)dl(&I,h,pn,tg[h],b);}else for(int j=0;j<k;j++)wr(&I,now[j],p,b);
      if(t>0){if(mQ){for(int h=0;h<H;h++)dl(&Q,h,pv,tg[h],b);}else for(int j=0;j<k;j++)wr(&Q,now[j],pv,b);}
      if(mO){BACK memset(nc,0,4*R);for(int j=0;j<k;j++){const int*q=O.q+(long)now[j]*CO;for(int c=0;c<CO;c++)nc[q[c]]++;}for(int j=0;j<k;j++){const int*q=O.q+(long)now[j]*CO;float*w=O.w+(long)now[j]*CO;for(int c=0;c<CO;c++){w[c]+=b*(p[q[c]]-x[q[c]])/nc[q[c]];if(w[c]<0)w[c]=0;}}}
      else for(int j=0;j<k;j++){const int*q=O.q+(long)now[j]*CO;float*w=O.w+(long)now[j]*CO;for(int c=0;c<CO;c++)w[c]+=b*(p[q[c]]-w[c]);}
      STEP}}
  for(int e=0;e<EV;e++){float r=0;memset(pv,0,4*H);for(int t=0;t<L;t++){int*q0=P+(long)(e*L+t)*kr;memset(d,0,4*H);if(t<2){memset(p,0,4*R);for(int i=0;i<kr;i++)p[q0[i]]=1;fw(&I,p,d,1);}else fw(&Q,pv,d,1);for(int h=0;h<H;h++)d[h]+=1e-7f*uf();topk(d,H,k,now);if(t>=2){BACK for(int i=0;i<R;i++)x[i]+=1e-7f*uf();topk(x,R,kr,tmp);memset(mu,0,R);for(int i=0;i<kr;i++)mu[tmp[i]]=1;int c=0;for(int i=kc+ks;i<kr;i++)c+=mu[q0[i]];r+=(float)c/(kr-kc-ks)/(L-2);}STEP}out[e]=r;}
  fr(&I);fr(&Q);fr(&O);free(cs);free(sy);free(P);free(tmp);free(now);free(pp);free(x);free(p);free(pn);free(d);free(pv);free(us);free(tg);free(y);free(nc);}
