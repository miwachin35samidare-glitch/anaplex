// 眠くなる元の計算（genten_hip_sleepy.py から呼ぶ）。cortex：一枚の代わりの 次の場面を見込む線（差で学ぶ）／ hip：海馬の書き込み（genten_hip_separate と同じ引き寄せ）を 出来事ごとの強さ g で
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
static uint64_t S; static inline uint64_t nx(){S^=S<<13;S^=S>>7;S^=S<<17;return S;} static inline float uf(){return (nx()>>40)*(1.f/16777216.f);}
// P[f][k] 場面ごとの撃った体 ／ e[f] 外れ ＝ 誤差の体が撃つ数（実際 − 見込み が 0.5 を越えた体。来た・来ない の両方）÷ k。何も見込めなければ 1
void cortex(int R,int k,int F,const int*P,float eta,const uint8_t*brk,float*e){ float*W=calloc((long)R*R,4),*p=malloc(4*R),*d=malloc(4*R);
  for(int f=0;f<F;f++){ memset(p,0,4*R); float nn=1e-6f; float g=1; int ok=1; for(int b=1;b<=3&&f-b>=0;b++,g*=.6f){const int*q=P+(long)(f-b)*k; for(int i=0;i<k;i++){const float*w=W+(long)q[i]*R;for(int r=0;r<R;r++)p[r]+=g*w[r];} nn+=g*g*k;}
    for(int r=0;r<R;r++){p[r]=p[r]<0?0:p[r]>1?1:p[r];d[r]=-p[r];} const int*a=P+(long)f*k; for(int i=0;i<k;i++)d[a[i]]+=1; int s=0;for(int r=0;r<R;r++)s+=fabsf(d[r])>.5f; e[f]=(float)s/k; 
    if(eta>0){g=1;for(int b=1;b<=3&&f-b>=0;b++,g*=.6f){const int*q=P+(long)(f-b)*k;float h=eta*g/nn;for(int i=0;i<k;i++){float*w=W+(long)q[i]*R;for(int r=0;r<R;r++)w[r]+=h*d[r];}}} }
  free(W);free(p);free(d);}
static int T[1<<15]; static void pickn(int*o,int n,int N){for(int i=0;i<N;i++)T[i]=i;for(int i=0;i<n;i++){int j=i+nx()%(N-i);int x=T[i];T[i]=T[j];T[j]=x;o[i]=T[i];}}
static const float*KY; static int cmp(const void*a,const void*b){float x=KY[*(int*)a],y=KY[*(int*)b];return x<y?1:x>y?-1:0;} static void topk(const float*d,int N,int k,int*o){for(int i=0;i<N;i++)T[i]=i;KY=d;qsort(T,N,4,cmp);memcpy(o,T,4*k);}
// g[ev] 書く強さ（1 ＝ 2割）・slp[ev] この出来事のあとに眠る ⇒ その時 前の眠りからの出来事 全部を 始めの2場面から思い出させる（rec 中身）。mv[ev] 海馬の線が動いた量（撃った体の 入る線の総量に対して）
void hip(int seed,int R,int k,int H,int kh,int CI,int CR,int CO,int L,int EV,const int*P,const float*g,const uint8_t*slp,float*mv,float*rec){ S=88172645463325252ull+7919ull*(seed+1);for(int i=0;i<50;i++)nx();
  int*I=malloc(4l*H*CI),*Q=malloc(4l*H*CR),*O=malloc(4l*H*CO);float*wi=malloc(4l*H*CI),*wr=malloc(4l*H*CR),*wo=malloc(4l*H*CO);
  for(int h=0;h<H;h++){pickn(I+(long)h*CI,CI,R);pickn(Q+(long)h*CR,CR,H);pickn(O+(long)h*CO,CO,R);float s=0;for(int c=0;c<CI;c++)s+=wi[(long)h*CI+c]=.5f+uf();for(int c=0;c<CI;c++)wi[(long)h*CI+c]/=s;for(int c=0;c<CR;c++)wr[(long)h*CR+c]=1.f/CR;for(int c=0;c<CO;c++)wo[(long)h*CO+c]=.02f*uf();}
  float*pv=calloc(H,4),*sv=malloc(4*H),*us=calloc(H,4),*p=malloc(4*R),*d=malloc(4*(R>H?R:H));int*now=malloc(4*R);uint8_t*mu=malloc(R);int last=0;
  #define FW for(int h=0;h<H;h++){const int*q=I+(long)h*CI;const float*w=wi+(long)h*CI;float v=0;for(int c=0;c<CI;c++)v+=p[q[c]]*w[c];d[h]=v*.05f*R/k;}
  for(int ev=0;ev<EV;ev++){ mv[ev]=0; float be=.2f*g[ev]; if(be>.9f)be=.9f; for(int t=0;t<L;t++){ const int*a=P+((long)ev*L+t)*k; memset(p,0,4*R);for(int i=0;i<k;i++)p[a[i]]=1; FW for(int h=0;h<H;h++)d[h]+=-2.f*us[h]*.05f+1e-7f*uf(); topk(d,H,kh,now); for(int h=0;h<H;h++)us[h]*=expf(-1/300.f);
      if(be>1e-4f)for(int j=0;j<kh;j++){int h=now[j];us[h]+=g[ev];int*q=I+(long)h*CI;float*w=wi+(long)h*CI;float s=1e-9f;for(int c=0;c<CI;c++)s+=p[q[c]];float m=0;for(int c=0;c<CI;c++){float z=be*(p[q[c]]/s-w[c]);w[c]+=z;m+=fabsf(z);}mv[ev]+=m/2;
        q=Q+(long)h*CR;w=wr+(long)h*CR;s=1e-9f;for(int c=0;c<CR;c++)s+=pv[q[c]];if(s>1e-6f)for(int c=0;c<CR;c++)w[c]+=be*(pv[q[c]]/s-w[c]); q=O+(long)h*CO;w=wo+(long)h*CO;for(int c=0;c<CO;c++)w[c]+=be*(p[q[c]]-w[c]);}
      for(int h=0;h<H;h++)pv[h]*=.3f;for(int j=0;j<kh;j++)pv[now[j]]=1;} mv[ev]/=kh*L*.2f;
    if(slp[ev]){ memcpy(sv,pv,4*H); for(int x=last;x<=ev;x++){ memset(pv,0,4*H); float r0=0; for(int t=0;t<L;t++){ const int*a=P+((long)x*L+t)*k; if(t<2){memset(p,0,4*R);for(int i=0;i<k;i++)p[a[i]]=1;FW} else for(int h=0;h<H;h++){const int*q=Q+(long)h*CR;const float*w=wr+(long)h*CR;float v=0;for(int c=0;c<CR;c++)v+=pv[q[c]]*w[c];d[h]=v;} for(int h=0;h<H;h++)d[h]+=1e-7f*uf(); topk(d,H,kh,now);
          if(t>=2){float*z=d;memset(z,0,4*R);for(int j=0;j<kh;j++){const int*q=O+(long)now[j]*CO;const float*w=wo+(long)now[j]*CO;for(int c=0;c<CO;c++)z[q[c]]+=w[c];} static int top[1<<15];static int sh[1<<15];memcpy(sh,now,4*kh);topk(z,R,k,top);memset(mu,0,R);for(int i=0;i<k;i++)mu[top[i]]=1;int c=0;for(int i=0;i<k;i++)c+=mu[a[i]];r0+=(float)c/k;memcpy(now,sh,4*kh);}
          for(int h=0;h<H;h++)pv[h]*=.3f;for(int j=0;j<kh;j++)pv[now[j]]=1;} rec[x]=r0/(L-2);} last=ev+1; memcpy(pv,sv,4*H);} }
  free(I);free(Q);free(O);free(wi);free(wr);free(wo);free(pv);free(sv);free(us);free(p);free(d);free(now);free(mu);}
