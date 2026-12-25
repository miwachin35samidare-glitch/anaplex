
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
static uint64_t S; static inline uint64_t nx(){S^=S<<13;S^=S>>7;S^=S<<17;return S;} static inline float uf(){return (nx()>>40)*(1.f/16777216.f);}
static float gs(){float u=uf()+1e-7f,v=uf();return sqrtf(-2*logf(u))*cosf(6.2831853f*v);}
enum{R=17200,H=2800,CI=1800,CR=1000,CO=1800,L=10};
static int *I,*Q,*O; static float *WI,*WR,*WO,*use; static float NI[H],NR[H]; static int *mark;
static void pickn(int*o,int n,int N){ static int t[R]; for(int i=0;i<N;i++)t[i]=i; for(int i=0;i<n;i++){int j=i+nx()%(N-i);int x=t[i];t[i]=t[j];t[j]=x;o[i]=t[i];} }
double same; double getsame(){return same;} static const float*KY; static int cmp(const void*a,const void*b){float x=KY[*(int*)a],y=KY[*(int*)b];return x<y?1:x>y?-1:0;}
static void topk(const float*d,int N,int k,int*o){ static int id[R]; for(int i=0;i<N;i++)id[i]=i; KY=d; qsort(id,N,4,cmp); memcpy(o,id,4*k); }
// kind 0 毎回ちがう中身・1 40種の音＋その回だけの3割 ／ rule 0 引き寄せ（β）・1 足して頭打ち（β を足し、撃った体の ほかの線は β×平均だけ引く） ／ pen 使ったばかりの体の選ばれにくさ
void sim(int seed,float a,float be,int kind,int rule,float pen,float tu,int EV,float lam,float beo,float ov,float *hov,float *rec){
  same=0;S=88172645463325252ull+7919ull*(seed+1); for(int i=0;i<50;i++)nx(); int k=a*H,kr=.05f*R;
  I=malloc(4l*H*CI);Q=malloc(4l*H*CR);O=malloc(4l*H*CO);WI=malloc(4l*H*CI);WR=malloc(4l*H*CR);WO=malloc(4l*H*CO);use=calloc(H,4);
  for(int h=0;h<H;h++){ pickn(I+(long)h*CI,CI,R);pickn(Q+(long)h*CR,CR,H);pickn(O+(long)h*CO,CO,R);
    for(int c=0;c<CI;c++)WI[(long)h*CI+c]=expf(.5f*gs())/CI; for(int c=0;c<CR;c++)WR[(long)h*CR+c]=expf(.5f*gs())/CR; for(int c=0;c<CO;c++)WO[(long)h*CO+c]=.02f*uf(); }
  int*sym=malloc(4l*40*kr); for(int s=0;s<40;s++)pickn(sym+(long)s*kr,kr,R);
  for(int h=0;h<H;h++){NI[h]=NR[h]=0;for(int c=0;c<CI;c++)NI[h]+=WI[(long)h*CI+c];for(int c=0;c<CR;c++)NR[h]+=WR[(long)h*CR+c];} uint8_t*P=calloc((long)EV*L,R); int*W=malloc(4l*EV*L*k); float*x=malloc(4*R),*pv=malloc(4*H),*d=malloc(4*R),*n=malloc(4*H);
  int*tmp=malloc(4*R);
  for(int e=0;e<EV;e++)for(int t=0;t<L;t++){ uint8_t*p=P+((long)e*L+t)*R; if(kind==0){pickn(tmp,kr,R);for(int i=0;i<kr;i++)p[tmp[i]]=1;} else {int*s=sym+(long)(nx()%40)*kr;for(int i=0;i<kr;i++) if(uf()<ov)p[s[i]]=1; pickn(tmp,(int)((1-ov)*kr),R);for(int i=0;i<(int)((1-ov)*kr);i++)p[tmp[i]]=1;} }
  for(int pass=0;pass<2;pass++) for(int e=0;e<EV;e++){ memset(pv,0,4*H); float ho=0,re=0; int any=0;
    for(int t=0;t<L;t++){ uint8_t*p=P+((long)e*L+t)*R; int see=pass==0||t<2; float md=0,sd=0;
      for(int h=0;h<H;h++){ float v=0; if(see){const int*q=I+(long)h*CI;const float*w=WI+(long)h*CI; for(int c=0;c<CI;c++)v+=p[q[c]]*w[c]; if(rule==2)v/=NI[h];} if(any&&(pass==0?lam>0:t>=2)){const int*q=Q+(long)h*CR;const float*w=WR+(long)h*CR;float z=0;for(int c=0;c<CR;c++)z+=pv[q[c]]*w[c]; if(rule==2)z/=NR[h]; v+=(pass?1.f:lam)*z*.05f/a/1.4f;} d[h]=v; md+=v; }
      if(pass==0&&pen>0) for(int h=0;h<H;h++) d[h]-=pen*use[h]*.05f;
      for(int h=0;h<H;h++) d[h]+=1e-7f*uf();
      int*w=W+((long)e*L+t)*k; static int now[H]; topk(d,H,k,now);
      if(pass==0){ memcpy(w,now,4*k); if(t){int c=0;for(int i=0;i<k;i++)for(int j=0;j<k;j++)c+=now[i]==w[j-k];same+=(double)c/k;} if(t&&e==EV-1)rec[0]=0;  for(int h=0;h<H;h++)use[h]*=expf(-1/tu); 
        for(int j=0;j<k;j++){ int h=now[j]; use[h]+=1; float*wi=WI+(long)h*CI,*wr=WR+(long)h*CR,*wo=WO+(long)h*CO; const int*q=I+(long)h*CI; float s=0; 
          if(rule==2){ for(int c=0;c<CI;c++)s+=p[q[c]]; float g=be/(1-be); for(int c=0;c<CI;c++)if(p[q[c]])wi[c]+=g/s; NI[h]+=g;
            if(any){q=Q+(long)h*CR;s=1e-9f;for(int c=0;c<CR;c++)s+=pv[q[c]];for(int c=0;c<CR;c++)wr[c]+=g*pv[q[c]]/s; NR[h]+=g;}
            q=O+(long)h*CO; for(int c=0;c<CO;c++)if(p[q[c]])wo[c]+=beo; }
          if(rule==0){ for(int c=0;c<CI;c++)s+=p[q[c]]; for(int c=0;c<CI;c++)wi[c]+=be*(p[q[c]]/s-wi[c]);
            if(any){q=Q+(long)h*CR;s=1e-9f;for(int c=0;c<CR;c++)s+=pv[q[c]];for(int c=0;c<CR;c++)wr[c]+=be*(pv[q[c]]/s-wr[c]);}
            q=O+(long)h*CO; for(int c=0;c<CO;c++)wo[c]+=beo*(p[q[c]]-wo[c]); }
        } 
        for(int h=0;h<H;h++)pv[h]*=.3f; for(int j=0;j<k;j++)pv[now[j]]=1; any=1; }
      else { if(t>=2){ int c0=0; for(int i=0;i<k;i++)for(int j=0;j<k;j++)c0+=now[i]==w[j]; ho+=(float)c0/k; memset(x,0,4*R); for(int j=0;j<k;j++){int h=now[j];for(int c=0;c<CO;c++)x[O[(long)h*CO+c]]+=WO[(long)h*CO+c];} int np=0;for(int i=0;i<R;i++)np+=p[i]; topk(x,R,np,tmp); int c1=0;for(int i=0;i<np;i++)c1+=p[tmp[i]]; re+=(float)c1/np; }
        for(int h=0;h<H;h++)pv[h]*=.3f; for(int j=0;j<k;j++)pv[now[j]]=1; any=1; } }
    if(pass){hov[EV-1-e]=ho/(L-2);rec[EV-1-e]=re/(L-2);} }
  free(I);free(Q);free(O);free(WI);free(WR);free(WO);free(use);free(sym);free(P);free(W);free(x);free(pv);free(d);free(n);free(tmp);
}