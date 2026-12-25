// 似た出来事を海馬が分けて覚えられるか（撃ちの時刻を省いた計算。genten_hip_capacity.c と同じ問い・同じ書き方に、広げる段 D を挟める）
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
// H 海馬の興奮 a 撃つ割合 be 書く割合 pen 使ったばかりの体の選ばれにくさ lam 覚える間の海馬どうしの効き ／ ND 広げる段の体(0 なし) CD その線 aD 撃つ割合 bD その線の学び penD
// NS 音の種類 ov 同じ音で共通の割合 ／ 出力（いくつ前か順）：rec 中身 uni その回だけの中身 sym 音の種類の当たり、ovl 同じ音の別の回どうしの 海馬の撃ちの重なり
void sim(int seed,int H,float a,float be,float pen,float lam,int ND,int CD,float aD,float bD,float penD,int NS,float ov,int EV,float*rec,float*uni,float*sym,float*ovl){
  S=88172645463325252ull+7919ull*(seed+1);for(int i=0;i<50;i++)nx(); int k=a*H+.5f,kr=.05f*R,ks=ov*kr,kd=ND?(int)(aD*ND+.5f):0,ni=ND?ND:R; float ain=ND?aD:.05f; int CI=ND?(ND<1800?ND:1800):1800,CR=H<2800?H*5/14:1000;
  Lin I=mk(H,CI,ni),Q=mk(H,CR,H),O=mk(H,CO,R),D; for(long i=0;i<(long)H*CO;i++)O.w[i]=.02f*uf(); if(ND)D=mk(ND,CD,R);
  int F=EV*L; int*sy=malloc(4l*NS*kr),*st=malloc(4l*F),*P=malloc(4l*F*kr),*W=malloc(4l*F*k); for(int s=0;s<NS;s++)pickn(sy+(long)s*kr,kr,R);
  static uint8_t mu[R]; int*tmp=malloc(4l*R);
  for(int f=0;f<F;f++){int s=st[f]=nx()%NS;int*p=P+(long)f*kr;memset(mu,0,R);int c=0;pickn(tmp,kr,kr);for(int i=0;i<ks;i++){p[c]=sy[(long)s*kr+tmp[i]];mu[p[c++]]=1;}while(c<kr){int j=nx()%R;if(!mu[j]){mu[j]=1;p[c++]=j;}}}
  float*x=malloc(4*R),*p=malloc(4*R),*d=malloc(4*(H>R?H:R)),*pv=calloc(H,4),*us=calloc(H,4),*dv=malloc(4*(ND+1)),*dp=calloc(ND+1,4),*ud=calloc(ND+1,4);int*now=malloc(4*R),*nd=malloc(4*(ND+1));
  for(int ps=0;ps<2;ps++)for(int e=0;e<EV;e++){ if(ps)memset(pv,0,4*H); float r0=0,u0=0,s0=0;
    for(int t=0;t<L;t++){int f=e*L+t,*pp=P+(long)f*kr;int see=!ps||t<2;memset(d,0,4*H);
      if(see){memset(p,0,4*R);for(int i=0;i<kr;i++)p[pp[i]]=1;const float*in=p;
        if(ND){memset(dv,0,4*ND);fw(&D,p,dv,1);if(!ps&&penD>0)for(int i=0;i<ND;i++)dv[i]-=penD*ud[i]*.05f;for(int i=0;i<ND;i++)dv[i]+=1e-7f*uf();topk(dv,ND,kd,nd);memset(dp,0,4*ND);for(int i=0;i<kd;i++)dp[nd[i]]=1;in=dp;
          if(!ps){for(int i=0;i<ND;i++)ud[i]*=expf(-1/300.f);for(int i=0;i<kd;i++){ud[nd[i]]+=1;if(bD>0)wr(&D,nd[i],p,bD);}}}
        fw(&I,in,d,.05f/ain);}
      float g=ps?(t>=2?1.f:(t==1?lam:0)):(f?lam:0); if(g>0)fw(&Q,pv,d,g*.05f/a/1.4f);
      if(!ps&&pen>0)for(int h=0;h<H;h++)d[h]-=pen*us[h]*.05f; for(int h=0;h<H;h++)d[h]+=1e-7f*uf();
      topk(d,H,k,now);
      if(!ps){memcpy(W+(long)f*k,now,4*k);for(int h=0;h<H;h++)us[h]*=expf(-1/300.f);const float*in=ND?dp:p;
        for(int j=0;j<k;j++){int h=now[j];us[h]+=1;wr(&I,h,in,be);if(f)wr(&Q,h,pv,be);const int*q=O.q+(long)h*CO;float*w=O.w+(long)h*CO;for(int c=0;c<CO;c++)w[c]+=be*(p[q[c]]-w[c]);}}
      else if(t>=2){memset(x,0,4*R);for(int j=0;j<k;j++){int h=now[j];const int*q=O.q+(long)h*CO;const float*w=O.w+(long)h*CO;for(int c=0;c<CO;c++)x[q[c]]+=w[c];}
        topk(x,R,kr,tmp);memset(mu,0,R);for(int i=0;i<kr;i++)mu[tmp[i]]=1;int c1=0,c2=0;for(int i=0;i<kr;i++){c1+=mu[pp[i]];if(i>=ks)c2+=mu[pp[i]];}r0+=(float)c1/kr;u0+=ks<kr?(float)c2/(kr-ks):0;
        int bs=0;float bv=-1;for(int s=0;s<NS;s++){float v=0;for(int i=0;i<kr;i++)v+=x[sy[(long)s*kr+i]];if(v>bv){bv=v;bs=s;}}s0+=bs==st[f];}
      for(int h=0;h<H;h++)pv[h]*=.3f;for(int j=0;j<k;j++)pv[now[j]]=1;}
    if(ps){rec[EV-1-e]=r0/(L-2);uni[EV-1-e]=u0/(L-2);sym[EV-1-e]=s0/(L-2);}}
  uint8_t*mh=calloc(H,1);double so=0;long n=0;for(int f=1;f<F;f++)for(int b=f-1,c=0;b>=0&&c<1;b--)if(st[b]==st[f]){c++;memset(mh,0,H);for(int j=0;j<k;j++)mh[W[(long)b*k+j]]=1;int m=0;for(int j=0;j<k;j++)m+=mh[W[(long)f*k+j]];so+=(double)m/k;n++;}*ovl=so/(n?n:1);
  fr(&I);fr(&Q);fr(&O);if(ND)fr(&D);free(sy);free(st);free(P);free(W);free(tmp);free(x);free(p);free(d);free(pv);free(us);free(dv);free(dp);free(ud);free(now);free(nd);free(mh);
}
