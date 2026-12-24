// genten_carve：線を掘らせる小さい一枚（12-24）。素子の 1周は genten_elem の block・4本口と同じ計算（genten_carve.py --check で 撃ちが一致するかを見る）
// 体の並び：表現 [0,nR) ・細胞体側の抑え [nR,r1) ・樹状突起側の抑え [r1,r2) ・来た [r2,r3) ・来ない [r3,n) ／ 送り手：一枚の n 体 ＋ 耳 nx 本
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef struct {
    int n, nR, r1, r2, r3, nx, late, split, rewire, learnW, learnP, learnI, nband, hasP; 
    float etaW, etaP, etaI, target, targetI, wimax, prune, pprune, newW, newP, newI, clip, smax, kap, sumx;
    // 素子（型ごと）と体ごとの値
    float *W1, *B1, *W2, *B2; int *typ; float *d0, *dq, *dth, *off;
    float *cur, *trk;            // n×4・n×7
    float *W; uint8_t *M; float *T;   // (n+nx)×n  興奮と耳は口0・抑えは口1／2
    float *P; uint8_t *MP; float *TP; // nR×(n-r2)  予測の口3
    float *CW, *CP;              // 受け手ごとの 送り手の引きやすさの積み上げ n×(n+nx)・(n-r2)×nR
    float *Sum, *Sum0;                  // 受け手ごとの 興奮の重さの総量（一定）
    float *rate, *yf, *amean, *srate; uint8_t *fired; int *q; int qn; // q: late × (nR+1)
    int64_t cyc; uint64_t rng; int64_t nrew; int teach; float *tv, *tth; uint8_t *tref; float *tdth, *tsl, *tdt; float *Fe; int plag; int64_t tick; uint8_t *G; int gate; float *EK, *ge, *gs, gconst, gref, gmax; double gsum; int64_t gn; int hold; float *H, htau, hconst; double hnum, hden;
} S;
#define QN 256
static inline uint64_t nx64(uint64_t *s){ uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; *s=x; return x; }
static inline float uf(uint64_t *s){ return (float)((nx64(s)>>40)*(1.0/16777216.0)); }
void elem(S *z, const float *restrict inp, const float *restrict u, uint8_t *restrict out){
    const float D5=expf(-1.067f/5), D10=expf(-1.067f/10), D2=expf(-1.067f/2);
    for(int i=0;i<z->n;i++){
        float *c=z->cur+4*i, *t=z->trk+7*i; int k=z->typ[i]; int er=k>=15;
        for(int j=0;j<4;j++) c[j]=c[j]*D5+inp[4*i+j];
        t[0]=t[0]*z->d0[i]+(1-z->d0[i])*c[0]; t[1]=t[1]*D10+(1-D10)*c[1]; t[2]=t[2]*D10+(1-D10)*c[2];
        t[6]=t[6]*z->dq[i]+(1-z->dq[i])*(er?c[3]:c[0]);
        if(z->teach){   // 手本の式そのもの（焼きの良し悪しと 網の振る舞いを分けるため）。樹状突起側の抑えは q も割る形
            float gam=(!er&&z->dq[i]>expf(-1.067f/11))?1.f:0.f, dr=er?(k==15?1:-1)*(t[0]-t[6]/(1+.2f*c[2])):(1-gam)*c[0]/(1+.2f*c[2])+gam*t[6]/(1+.2f*t[2]);
            float v=z->tv[i]*D10+(1-D10)*(dr-.2f*c[1]+z->off[i]), p=z->tref[i]?0:.5f/(1+expf(-(v-z->tth[i])/z->tsl[i])); int s=u[i]<p; out[i]=s;
            z->tv[i]=v-s; z->tth[i]=1+(z->tth[i]-1)*z->tdt[i]+z->tdth[i]*s; z->tref[i]=s?2:(z->tref[i]?z->tref[i]-1:0); continue; }
        float f[8]={t[0],t[1],t[2],t[3],t[4],t[5],t[6],z->off[i]}, h[32];
        const float *A=z->W1+256*k,*B=z->B1+32*k,*C=z->W2+32*k;
        for(int j=0;j<32;j++) h[j]=B[j];
        for(int a=0;a<8;a++){ float fa=f[a]; for(int j=0;j<32;j++) h[j]+=fa*A[32*a+j]; }
        float lg=z->B2[k];
        for(int j=0;j<32;j++) h[j]=tanhf(h[j]);
        for(int j=0;j<32;j++) lg+=h[j]*C[j];
        int s=u[i]<1.f/(1.f+expf(-lg)); out[i]=s;
        t[3]=t[3]*D10+(1-D10)*s; t[4]=t[4]*z->dth[i]+(1-z->dth[i])*s; t[5]=t[5]*D2+(1-D2)*s;
    }
}
static int pick(const float *C,int m,float u){ int lo=0,hi=m-1; float v=u*C[m-1]; while(lo<hi){int k=(lo+hi)/2; if(C[k]>v) hi=k; else lo=k+1;} return lo; }
static void round_(S *z){   // 40歩ごと：印を重さへ・総量を戻す・弱い線を付け替える
    int n=z->n, ns=n+z->nx, nE=n-z->r2; if(n<=0||n>8192) return;
    static float *sm=0,*sx=0; static int *ct=0; if(!sm){sm=malloc(4*8192);sx=malloc(4*8192);ct=malloc(4*8192);}
    // 抑え → 表現（口1・2）
    if(z->learnI) for(int s=z->nR;s<z->r2;s++){ float *w=z->W+(size_t)s*n,*t=z->T+(size_t)s*n; uint8_t *m=z->M+(size_t)s*n;
        for(int r=0;r<z->nR;r++){ float v=w[r]+z->etaI*t[r]; v=v<0?0:(v>z->wimax?z->wimax:v); w[r]=m[r]?v:0; t[r]=0; } }
    #define EXC(s) ((s)<z->nR||(s)>=n)
    if(z->learnW&&z->hold){   // 線1本ずつの落ち着き h（1 ＝ 今の速さ・0 に近いほど書き換わらない）。総量の取り合いも h に比べて削る（h が全部同じなら 今までの取り合いと同じ）
        static float *mw=0,*rho=0,*sh=0; if(!mw){mw=malloc(4*8192);rho=malloc(4*8192);sh=malloc(4*8192);}
        const float dT=0.4268f;   // 400周 ＝ 0.427秒
        for(int r=0;r<n;r++) rho[r]=1;
        if(z->kap>0) for(int r=0;r<z->r2;r++){ float tg=r<z->nR?z->target:z->targetI, o=z->Sum[r], v=o*fmaxf(.7f,1+z->kap*(1-z->rate[r]/tg)); z->Sum[r]=fminf(fmaxf(v,.25f*z->Sum0[r]),z->sumx*z->Sum0[r]); rho[r]=o>0?z->Sum[r]/o:1; }
        memset(ct,0,4*n); for(int s=0;s<ns;s++) if(EXC(s)){ uint8_t *m=z->M+(size_t)s*n; for(int r=0;r<n;r++) ct[r]+=m[r]; }
        for(int r=0;r<n;r++){ mw[r]=z->Sum[r]/(ct[r]+1)+1e-12f; sx[r]=z->etaW*mw[r]; }
        #define HH(w_,q_,r_) (z->hold==1?((w_)>mw[r_]?mw[r_]/(w_):1.f):z->hold==2?1.f/(1.f+(q_)):z->hconst)
        for(int g=0;g<2;g++){ int a=g?n:0,b=g?ns:z->nR; memset(sm,0,4*n); memset(sh,0,4*n);
            for(int s=a;s<b;s++){ float *w=z->W+(size_t)s*n,*t=z->T+(size_t)s*n,*q=z->H+(size_t)s*n; uint8_t *m=z->M+(size_t)s*n;
                for(int r=0;r<n;r++) if(m[r]){ float w0=w[r]*rho[r]; float h=HH(w0,q[r],r), d=sx[r]*t[r]; if(r<z->nR){ z->hnum+=fabsf(d)*h; z->hden+=fabsf(d); }
                    float v=w0+d*h; v=v<0?0:v; v=v>z->smax*z->Sum[r]?z->smax*z->Sum[r]:v; w[r]=v; sm[r]+=v; sh[r]+=v*h; t[r]=0; } else { w[r]=0; t[r]=0; } }
            for(int r=0;r<n;r++){ float f=g?z->Fe[r]:1-z->Fe[r]; sh[r]=sh[r]>0?(sm[r]-f*z->Sum[r])/sh[r]:0; }
            for(int s=a;s<b;s++){ float *w=z->W+(size_t)s*n,*q=z->H+(size_t)s*n; uint8_t *m=z->M+(size_t)s*n;
                for(int r=0;r<n;r++) if(m[r]){ float h=HH(w[r],q[r],r), k=1-sh[r]*h; w[r]*=k>0?k:0;
                    if(z->hold==2){ float y=q[r]+dT/z->htau*(w[r]/mw[r]-1); q[r]=y>0?y:0; } } } }
        if(z->rewire) for(int s=0;s<ns;s++) if(EXC(s)){ float *w=z->W+(size_t)s*n; uint8_t *m=z->M+(size_t)s*n;
            for(int r=0;r<n;r++) if(m[r]==1 && w[r]<z->prune*mw[r] && uf(&z->rng)<z->pprune){
                for(int k=0;k<12;k++){ int a=pick(z->CW+(size_t)r*ns,ns,uf(&z->rng)); if(a!=r&&!z->M[(size_t)a*n+r]){ m[r]=0; w[r]=0; z->H[(size_t)s*n+r]=0; z->M[(size_t)a*n+r]=1; z->W[(size_t)a*n+r]=z->newW*mw[r]; z->H[(size_t)a*n+r]=0; z->nrew++; break; } } } }
    } else if(z->learnW){
        if(z->kap>0) for(int r=0;r<z->r2;r++){ float tg=r<z->nR?z->target:z->targetI, v=z->Sum[r]*fmaxf(.7f,1+z->kap*(1-z->rate[r]/tg)); z->Sum[r]=fminf(fmaxf(v,.25f*z->Sum0[r]),z->sumx*z->Sum0[r]); }   // 恒常性：静かな体は 受ける総量を増やす
        memset(sm,0,4*n); memset(ct,0,4*n);
        for(int s=0;s<ns;s++) if(EXC(s)){ uint8_t *m=z->M+(size_t)s*n; for(int r=0;r<n;r++) ct[r]+=m[r]; }
        for(int r=0;r<n;r++) sx[r]=z->etaW*z->Sum[r]/(ct[r]+1);     // 速さは 1本の平均の重さを単位に
        for(int s=0;s<ns;s++) if(EXC(s)){ float *w=z->W+(size_t)s*n,*t=z->T+(size_t)s*n; uint8_t *m=z->M+(size_t)s*n;
            for(int r=0;r<n;r++){ float v=w[r]+sx[r]*t[r]; v=v<0?0:v; v=v>z->smax*z->Sum[r]?z->smax*z->Sum[r]:v; w[r]=m[r]?v:0; t[r]=0; sm[r]+=w[r]; } }
        if(z->split==2){ // 近くの体からの線と 外からの線（耳も 遠くの体も）を 別々の総量で取り合わせる。どの体にも同じ規則
            static float *s1=0; if(!s1) s1=malloc(4*8192);
            memset(sm,0,4*n); memset(s1,0,4*n);
            for(int s=0;s<ns;s++) if(EXC(s)){ float *w=z->W+(size_t)s*n; uint8_t *g=z->G+(size_t)s*n; for(int r=0;r<n;r++){ sm[r]+=g[r]?0:w[r]; s1[r]+=g[r]?w[r]:0; } }
            for(int r=0;r<n;r++){ float a=sm[r],b=s1[r],T=z->Sum[r],f=a>0?(b>0?z->Fe[r]:0):1; sx[r]=a>0?(1-f)*T/a:1; s1[r]=b>0?f*T/b:1; }
            for(int s=0;s<ns;s++) if(EXC(s)){ float *w=z->W+(size_t)s*n; uint8_t *g=z->G+(size_t)s*n; for(int r=0;r<n;r++) w[r]*=g[r]?s1[r]:sx[r]; }
        } else if(z->split){   // 耳の線と 一枚の中の線を 別々の総量で取り合わせる（耳の分は 始めの割合のまま）
            for(int g=0;g<2;g++){ int a=g?n:0,b=g?ns:z->nR; memset(sm,0,4*n);
                for(int s=a;s<b;s++){ float *w=z->W+(size_t)s*n; for(int r=0;r<n;r++) sm[r]+=w[r]; }
                for(int r=0;r<n;r++){ float f=g?z->Fe[r]:1-z->Fe[r]; sx[r]=sm[r]>0?f*z->Sum[r]/sm[r]:1; }
                for(int s=a;s<b;s++){ float *w=z->W+(size_t)s*n; for(int r=0;r<n;r++) w[r]*=sx[r]; } }
        } else {
        for(int r=0;r<n;r++) sx[r]=sm[r]>0?z->Sum[r]/sm[r]:1;
        for(int s=0;s<ns;s++) if(EXC(s)){ float *w=z->W+(size_t)s*n; for(int r=0;r<n;r++) w[r]*=sx[r]; } }
        if(z->rewire) for(int s=0;s<ns;s++) if(EXC(s)){ float *w=z->W+(size_t)s*n; uint8_t *m=z->M+(size_t)s*n;
            for(int r=0;r<n;r++) if(m[r]==1 && w[r]<z->prune*z->Sum[r]/(ct[r]+1) && uf(&z->rng)<z->pprune){
                for(int k=0;k<12;k++){ int a=pick(z->CW+(size_t)r*ns,ns,uf(&z->rng)); if(a!=r&&!z->M[(size_t)a*n+r]&&(z->split!=2||z->G[(size_t)a*n+r]==z->G[(size_t)s*n+r])){ m[r]=0; w[r]=0; z->M[(size_t)a*n+r]=1; z->W[(size_t)a*n+r]=z->newW*z->Sum[r]/(ct[r]+1); z->nrew++; break; } } } }
    }
    if(z->learnP&&z->hasP){
        memset(sm,0,4*nE); memset(ct,0,4*nE);
        for(int s=0;s<z->nR;s++){ float *w=z->P+(size_t)s*nE,*t=z->TP+(size_t)s*nE; uint8_t *m=z->MP+(size_t)s*nE;
            for(int r=0;r<nE;r++){ float v=w[r]+z->etaP*t[r]; w[r]=(m[r]&&v>0)?v:0; t[r]=0; sm[r]+=w[r]; ct[r]+=m[r]; } }
        if(z->rewire) for(int s=0;s<z->nR;s++){ float *w=z->P+(size_t)s*nE; uint8_t *m=z->MP+(size_t)s*nE;
            for(int r=0;r<nE;r++) if(m[r]&&w[r]<z->prune*sm[r]/(ct[r]+1)&&uf(&z->rng)<z->pprune){
                for(int k=0;k<6;k++){ int a=pick(z->CP+(size_t)r*z->nR,z->nR,uf(&z->rng)); if(!z->MP[(size_t)a*nE+r]){ m[r]=0; w[r]=0; z->MP[(size_t)a*nE+r]=1; z->P[(size_t)a*nE+r]=z->newP; z->nrew++; break; } } } }
    }
}
// bands：周 × 帯 の 0/1（鳴っているか）。耳の i 番の帯は i*nband/nx
void run(S *z,int T,const uint8_t *bands,float hzon,float hzoff,int learn,uint8_t *So,float *ao,float *po){
    int n=z->n,nR=z->nR,nE=n-z->r2,nx=z->nx; const float DT=1.067f;
    float *I0=aligned_alloc(64,4*(n+16)),*I1=aligned_alloc(64,4*(n+16)),*I2=aligned_alloc(64,4*(n+16)),*I3=aligned_alloc(64,4*(nE+16)),*in=malloc(16*n),*u=malloc(4*n),*rel=malloc(4*n),*d=malloc(4*nE);
    uint8_t *xf=malloc(nx); const float D30=expf(-DT/30),DR=expf(-DT/2000.f);
    for(int t=0;t<T;t++){
        const uint8_t *b=bands+(size_t)t*z->nband;
        for(int i=0;i<nx;i++) xf[i]=uf(&z->rng)<(b[i*z->nband/nx]?hzon:hzoff)*DT/1000;
        memset(I0,0,4*n);memset(I1,0,4*n);memset(I2,0,4*n);memset(I3,0,4*nE);
        for(int s=0;s<n+nx;s++) if(s<n?z->fired[s]:xf[s-n]){ const float *w=z->W+(size_t)s*n;
            if(EXC(s)){ for(int r=0;r<n;r++) I0[r]+=w[r]; if(s<nR&&z->hasP&&!z->plag){ const float *p=z->P+(size_t)s*nE; for(int r=0;r<nE;r++) I3[r]+=p[r]; } }
            else if(s<z->r1){ for(int r=0;r<nR;r++) I1[r]+=w[r]; } else if(s<z->r2) for(int r=0;r<nR;r++) I2[r]+=w[r]; }
        { int *q=z->q+(z->tick%QN)*(nR+1),c=0; for(int s=0;s<nR;s++) if(z->fired[s]) q[++c]=s; q[0]=c; }      // 撃った送り手の控え（予測の線を遅らせて届ける・あとで印を付ける）
        if(z->hasP&&z->plag&&z->tick>=z->plag){ int *q=z->q+((z->tick-z->plag)%QN)*(nR+1); for(int k=0;k<q[0];k++){ const float *p=z->P+(size_t)q[1+k]*nE; for(int r=0;r<nE;r++) I3[r]+=p[r]; } }
        for(int i=0;i<n;i++){ in[4*i]=I0[i]; in[4*i+1]=I1[i]; in[4*i+2]=I2[i]; in[4*i+3]=i>=z->r2?I3[i-z->r2]:0; u[i]=uf(&z->rng); }
        uint8_t *pf=z->fired; 
        // 学び：この周に着いた線（送り手は 1周前に撃った）へ 受け手のいまを付ける
        elem(z,in,u,(uint8_t*)rel);           // rel を撃ちの置き場に借りる
        uint8_t *nf=(uint8_t*)rel;
        if(learn){
            static uint8_t tmp[8192]; memcpy(tmp,nf,n);
            for(int i=0;i<z->r2;i++){ z->rate[i]=z->rate[i]*DR+(1-DR)*tmp[i]*1000/DT; z->yf[i]=z->yf[i]*D30+(1-D30)*tmp[i]*1000/DT; float v=z->yf[i]/fmaxf(z->rate[i],0.3f); rel[i]=(fminf(v,z->clip)-1)*fminf(1,z->rate[i]/(i<nR?z->target:z->targetI)); }   // 控え：撃たない受け手では動かさない
            for(int i=z->r2;i<n;i++){ float a=z->trk[7*i]; z->amean[i-z->r2]=z->amean[i-z->r2]*DR+(1-DR)*a; rel[i]=fminf(a/fmaxf(z->amean[i-z->r2],1e-4f),z->clip)-1; d[i-z->r2]=a-z->trk[7*i+6]; }
            if(z->gate){   // 学ぶ強さ g：誤差の体の撃ち（30ms の跡）÷ gref。1 近くの誤差の体から・2 全部の誤差の体の平均・3 一定（gconst）
                float D=expf(-DT/30); for(int i=0;i<nE;i++) z->ge[i]=z->ge[i]*D+(1-D)*tmp[i+z->r2]*1000/DT;
                if(z->gate==1){ memset(z->gs,0,4*n); for(int i=0;i<nE;i++) if(z->ge[i]>1e-3f){ const float *k=z->EK+(size_t)i*n; float v=z->ge[i]/z->gref; for(int r=0;r<n;r++) z->gs[r]+=v*k[r]; } }
                else { float v=z->gconst; if(z->gate==2){ v=0; for(int i=0;i<nE;i++) v+=z->ge[i]; v/=nE*z->gref; } for(int r=0;r<n;r++) z->gs[r]=v; }
                double q=0; for(int r=0;r<n;r++){ if(z->gs[r]>z->gmax) z->gs[r]=z->gmax; rel[r]*=z->gs[r]; if(r<nR) q+=z->gs[r]; } z->gsum+=q/nR; z->gn++; }
            for(int s=0;s<n+nx;s++){ int f=s<n?pf[s]:xf[s-n]; z->srate[s]=z->srate[s]*DR+(1-DR)*f*1000/DT; if(!f) continue; float *tt=z->T+(size_t)s*n;
                if(EXC(s)){ float g=z->target/fmaxf(z->srate[s],0.5f); for(int r=0;r<n;r++) tt[r]+=g*rel[r]; }
                else if(s<z->r2) for(int r=0;r<nR;r++) tt[r]+=z->rate[r]/z->target-1; }
            if(z->hasP&&z->tick>=z->late){ int *q=z->q+((z->tick-z->late)%QN)*(nR+1); for(int k=0;k<q[0];k++){ float *tp=z->TP+(size_t)q[1+k]*nE; for(int r=0;r<nE;r++) tp[r]+=d[r]; } }
            memcpy(z->fired,tmp,n); z->cyc++; if(z->cyc%400==0) round_(z);
        } else memcpy(z->fired,nf,n);
        z->tick++;
        if(So) memcpy(So+(size_t)t*n,z->fired,n);
        if(ao) for(int i=0;i<nE;i++){ ao[(size_t)t*nE+i]=z->trk[7*(i+z->r2)]; po[(size_t)t*nE+i]=z->trk[7*(i+z->r2)+6]; }
    }
    free(I0);free(I1);free(I2);free(I3);free(in);free(u);free(rel);free(d);free(xf);
}
