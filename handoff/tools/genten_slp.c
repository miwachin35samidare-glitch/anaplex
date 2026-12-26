// cl：眠ると 誤差が来なくなる分（÷(1 ＋ cl × 眠気の体の率)）
// 眠気を持つ体だけの試し（genten_slp.py から）。素子は焼いた v11 の式（genten_elem の _pre・_post と同じ）。n 眠気の体（興奮）・m その抑え
#include <math.h>
#include <stdint.h>
#include <string.h>
static uint64_t S;static inline uint64_t nx(){S^=S<<13;S^=S>>7;S^=S<<17;return S;}static inline float uf(){return (nx()>>40)*(1.f/16777216.f);}
static float gs(){float u=uf()+1e-7f,v=uf();return sqrtf(-2*logf(u))*cosf(6.2831853f*v);}
#define N 48
// W1[2][8][32] B1[2][32] W2[2][32] B2[2] dq[2] dth[2]：0 眠気の体の型・1 抑えの型。err[k] 誤差の体の率 Hz、s2[k] ②（1歩ごと）。out[k/47] 率・総量
void slp(int seed,int K,int n,int m,const float*W1,const float*B1,const float*W2,const float*B2,const float*dq,const float*dth,const float*err,const float*s2,float w0,float rec,float mask,float wake,float gi,float kap,float tgt,int both,float cl,float*rate,float*sum){
  S=88172645463325252ull+7919ull*(seed+1);for(int i=0;i<50;i++)nx();const float DT=1.067f,D5=expf(-DT/5),D10=expf(-DT/10),D2=expf(-DT/2),DR=expf(-DT/2000);
  float cur[N][2]={{0}},tr[N][7]={{0}},of[N],sm[N],rc[N],r2[N];uint8_t f[N]={0};int T=n+m;for(int i=0;i<T;i++){of[i]=.08f*gs();sm[i]=w0;rc[i]=rec;r2[i]=0;}
  for(int k=0;k<K;k++){int cnt=0;float e=err[k]*DT/1000/(1+cl*(k?rate[k-1]:0));for(int c=0;c<10;c++){float a=0,b=0;for(int i=0;i<n;i++)a+=f[i];for(int i=n;i<T;i++)b+=f[i];a/=n;b/=m;
      for(int i=0;i<T;i++){int t=i>=n;float x0=t?wake*s2[k]*.0035f+gi*a:sm[i]*fmaxf(0,e*(1+.3f*gs()))+rc[i]*a,x1=t?0:mask*b;cur[i][0]=cur[i][0]*D5+x0;cur[i][1]=cur[i][1]*D5+x1;tr[i][0]=tr[i][0]*D10+(1-D10)*cur[i][0];tr[i][1]=tr[i][1]*D10+(1-D10)*cur[i][1];tr[i][2]=0;tr[i][6]=tr[i][6]*dq[t]+(1-dq[t])*cur[i][0];
        float ft[8]={tr[i][0],tr[i][1],0,tr[i][3],tr[i][4],tr[i][5],tr[i][6],of[i]},lg=B2[t];const float*w1=W1+t*256,*b1=B1+t*32,*w2=W2+t*32;float h[32];for(int j=0;j<32;j++)h[j]=b1[j];for(int q=0;q<8;q++)for(int j=0;j<32;j++)h[j]+=ft[q]*w1[q*32+j];for(int j=0;j<32;j++)lg+=tanhf(h[j])*w2[j];
        int s=uf()<1/(1+expf(-lg));f[i]=s;tr[i][3]=tr[i][3]*D10+(1-D10)*s;tr[i][4]=tr[i][4]*dth[t]+(1-dth[t])*s;tr[i][5]=tr[i][5]*D2+(1-D2)*s;r2[i]=r2[i]*DR+(1-DR)*s*1000/DT;if(!t)cnt+=s;}}
    rate[k]=cnt/(float)n*1000/10.67f;float q=0;for(int i=0;i<n;i++)q+=sm[i];sum[k]=q/n/w0;
    if(k%40==39)for(int i=0;i<n;i++){float g=1+kap*(1-r2[i]/tgt);if(g<.7f)g=.7f;float z=sm[i]*g;z=fminf(fmaxf(z,.1f*w0),10*w0);g=z/sm[i];sm[i]=z;if(both)rc[i]*=g;}}}
