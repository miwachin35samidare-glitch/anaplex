// genten_room.c — 部屋を 目の点の数だけ 光をたどって描く（GPU は使わない）。genten_room.py が 使う時に gcc で作る
#include <math.h>
#define TW 128
#define TH 160   // アバター1人の絵の大きさ（スキン 64×64 の 2倍 ＋ 下に 足した部品の色）
typedef struct{float lo[3],hi[3],c[3];int tex;} Box;   // tex 0 色・1 モニター
typedef struct{float p[3],r,c[3];} Sph;
typedef struct{float c[3],R[9],h[3];int uv[6][4];int skin,flag;} Part;   // 向きのある箱（アバターの部品）。R の行 ＝ 前・左・上。uv の面 ＝ 前・後・左・右・上・下。flag 1 ＝ 自分の頭（鏡の中でだけ見える）・上の桁（÷256）＝ 自分で光る強さ 0〜255
typedef struct{float c[3],r;int i0,i1;} Grp;                              // アバター1人を包む玉（光が当たらなければ 中は見ない）
static inline float hb(const Box*b,const float*o,const float*iv,int*ax){float t0=1e-4f,t1=1e9f;int a=0;for(int k=0;k<3;k++){float x=(b->lo[k]-o[k])*iv[k],y=(b->hi[k]-o[k])*iv[k];if(x>y){float q=x;x=y;y=q;}if(x>t0){t0=x;a=k;}if(y<t1)t1=y;}*ax=a;return t0<=t1&&t0>1e-3f?t0:1e9f;}
static inline float hs(const Sph*s,const float*o,const float*d){float x=o[0]-s->p[0],y=o[1]-s->p[1],z=o[2]-s->p[2],b=x*d[0]+y*d[1]+z*d[2],c=x*x+y*y+z*z-s->r*s->r,q=b*b-c;if(q<0)return 1e9f;q=-b-sqrtf(q);return q>1e-3f?q:1e9f;}
static int shadeP(const float*o,const float*d,float L);
static int shade(const float*o,const float*d,float L,const Box*B,int nb,const Sph*S,int ns){float iv[3]={1/(d[0]+1e-9f),1/(d[1]+1e-9f),1/(d[2]+1e-9f)};int a;for(int i=0;i<nb;i++)if(hb(B+i,o,iv,&a)<L)return 1;for(int i=0;i<ns;i++)if(hs(S+i,o,d)<L)return 1;return shadeP(o,d,L);}
// 箱に当たった所の 面と 絵の色。すけている所は通り抜ける
static float hp(const Part*q,const float*o,const float*d,const unsigned char*K,int inner,float best,float*N,float*col){float a[3],b[3],t0=1e-3f,t1=best;int ax=-1;for(int k=0;k<3;k++){const float*r=q->R+3*k;a[k]=(o[0]-q->c[0])*r[0]+(o[1]-q->c[1])*r[1]+(o[2]-q->c[2])*r[2];b[k]=d[0]*r[0]+d[1]*r[1]+d[2]*r[2];}
 int out=-1,ok=1;for(int k=0;k<3;k++){float iv=1/(fabsf(b[k])<1e-9f?1e-9f:b[k]),x=(-q->h[k]-a[k])*iv,y=(q->h[k]-a[k])*iv;if(x>y){float z=x;x=y;y=z;}if(x>t0){t0=x;ax=k;}if(y<t1){t1=y;out=k;}if(t0>t1){ok=0;break;}}
 if(!ok||ax<0)return 1e9f;
 for(int pass=0;pass<2;pass++){float t=pass?t1:t0;int k=pass?out:ax;if(k<0||t>=best)return 1e9f;float p[3];for(int j=0;j<3;j++)p[j]=a[j]+t*b[j];int pos=p[k]>0;int f=k*2+!pos;float H0=q->h[0],H1=q->h[1],H2=q->h[2],s,v;   // 0 前 1 後 2 左 3 右 4 上 5 下
  if(f==0)s=(p[1]+H1)/(2*H1);else if(f==1)s=(H1-p[1])/(2*H1);else if(f==2)s=(H0-p[0])/(2*H0);else if(f==3)s=(p[0]+H0)/(2*H0);else s=(p[1]+H1)/(2*H1);
  v=k==2?(p[0]+H0)/(2*H0):(H2-p[2])/(2*H2);const int*u=q->uv[f];int x=u[0]+(int)(s*u[2]*.9999f),y=u[1]+(int)(v*u[3]*.9999f);if(x<0)x=0;if(y<0)y=0;if(x>=TW)x=TW-1;if(y>=TH)y=TH-1;const unsigned char*c=K+4*(TW*TH*q->skin+y*TW+x);
  if(c[3]>100){if(col)for(int j=0;j<3;j++){float q=c[j]/255.f;col[j]=q*q*(.9f+.1f*q);}if(N)for(int j=0;j<3;j++)N[j]=q->R[3*k+j]*(pos?1:-1)*(pass?-1:1);return t;}
  if(!inner)return 1e9f;}
 return 1e9f;}
static inline int hg(const Grp*g,const float*o,const float*d,float best){float x=o[0]-g->c[0],y=o[1]-g->c[1],z=o[2]-g->c[2],b=x*d[0]+y*d[1]+z*d[2],c=x*x+y*y+z*z-g->r*g->r;if(c<0)return 1;float q=b*b-c;return q>0&&b<0&&-b-sqrtf(q)<best;}
static __thread const Part*gP;static __thread const Grp*gG;static __thread int gN;static __thread const unsigned char*gK;      // 糸ごとに別（同時に 2つの絵を描く）
static int shadeP(const float*o,const float*d,float L){for(int g=0;g<gN;g++)if(hg(gG+g,o,d,L))for(int i=gG[g].i0;i<gG[g].i1;i++)if(hp(gP+i,o,d,gK,0,L,0,0)<L)return 1;return 0;}
static inline float fr(float x){return x-floorf(x);}
static inline float ha(float x){return fr(sinf(x*127.1f+3.7f)*4375.85f);}
static inline float mn(float a,float b){return a<b?a:b;}
static inline float mx(float a,float b){return a>b?a:b;}
// w 窓 x0 x1 z0 z1 ／ sun 向き3・強さ ／ e 空の色3・雲・雨・風で傾く向き・時刻(秒)・外の明るさ ／ lamp 場所3・強さ ／ O 窓の外の玉（木・鳥）／ T モニターの絵
void cast(int n,const float*dir,const float*eye,const float*R,const float*w,const float*sun,const float*e,const float*lamp,const Box*B,int nb,const Sph*S,int ns,const Sph*O,int no,const unsigned char*T,int tw,int th,float mon,const Part*P,const Grp*G,int ng,const unsigned char*K,const float*mir,float*out){
 gP=P;gG=G;gN=ng;gK=K;
 for(int i=0;i<n;i++){float d[3]={dir[3*i],dir[3*i+1],dir[3*i+2]},org[3]={eye[0],eye[1],eye[2]},tint=1;int seen=0;
 again:;float iv[3]={1/(d[0]+1e-9f),1/(d[1]+1e-9f),1/(d[2]+1e-9f)},t=1e9f,N[3]={0},c[3]={0},p[3];int em=0,wall=-1,jb=-1,js=-1,ax=0,jp=-1;float pn[3]={0},pc[3]={0};
  for(int k=0;k<3;k++){float q=((d[k]>0?R[k]:0)-org[k])*iv[k];if(q>1e-4f&&q<t){t=q;wall=k*2+(d[k]>0);}}
  for(int j=0;j<nb;j++){int a;float q=hb(B+j,org,iv,&a);if(q<t){t=q;jb=j;ax=a;}}
  for(int j=0;j<ns;j++){float q=hs(S+j,org,d);if(q<t){t=q;js=j;}}
  for(int g=0;g<ng;g++)if(hg(G+g,org,d,t))for(int j=G[g].i0;j<G[g].i1;j++){if((P[j].flag&1)&&!seen)continue;float q=hp(P+j,org,d,K,1,t,pn,pc);if(q<t){t=q;jp=j;for(int k=0;k<3;k++){N[k]=pn[k];c[k]=pc[k];}}}
  for(int k=0;k<3;k++)p[k]=org[k]+t*d[k];
  if(jp>=0){}
  else if(js>=0){for(int k=0;k<3;k++){N[k]=(p[k]-S[js].p[k])/S[js].r;c[k]=S[js].c[k];}}
  else if(jb>=0){const Box*b=B+jb;N[ax]=d[ax]>0?-1:1;for(int k=0;k<3;k++)c[k]=b->c[k];
   if(b->tex==1&&ax==0){float u=(b->hi[1]-p[1])/(b->hi[1]-b->lo[1]),v=(b->hi[2]-p[2])/(b->hi[2]-b->lo[2]);if(u>.03f&&u<.97f&&v>.05f&&v<.95f){int x=(u-.03f)/.94f*tw,y=(v-.05f)/.9f*th;const unsigned char*q=T+3*((y<th?y:th-1)*tw+(x<tw?x:tw-1));for(int k=0;k<3;k++)c[k]=q[k]/255.f*mon;em=1;}}}
  else{int k=wall/2;N[k]=wall&1?-1:1;c[0]=.86f;c[1]=.83f;c[2]=.76f;
   if(wall==4){int m=(int)(p[1]*5);float g=.9f+.1f*sinf(m*12.9f)+.03f*sinf(p[0]*9+m*4);c[0]=.62f*g;c[1]=.44f*g;c[2]=.28f*g;if(p[0]>1.3f&&p[0]<3.3f&&p[1]>1.2f&&p[1]<2.9f){c[0]=.32f;c[1]=.42f;c[2]=.5f;}}
   if(wall==2&&!seen&&p[0]>mir[0]&&p[0]<mir[1]&&p[2]>mir[2]&&p[2]<mir[3]){seen=1;tint=.92f;d[1]=-d[1];org[0]=p[0];org[1]=1e-3f;org[2]=p[2];goto again;}
   if(wall==5)c[0]=c[1]=c[2]=.92f;
   if(wall==3&&p[0]>w[0]&&p[0]<w[1]&&p[2]>w[2]&&p[2]<w[3]){em=1;
    if(fabsf(p[0]-(w[0]+w[1])/2)<.025f||fabsf(p[2]-(w[2]+w[3])/2)<.02f){float g=.25f+.6f*e[7];c[0]=c[1]=c[2]=g*.8f;}
    else{float h=d[2]/(d[1]+1e-6f),q=d[0]/(d[1]+1e-6f),L=e[7],hill=-.02f+.05f*sinf(q*3+1)+.03f*sinf(q*7);
     if(h>hill){float g=mn(1,mx(0,h*1.6f+.3f)),gr=(.35f+.5f*L);for(int k=0;k<3;k++)c[k]=e[k]*(1.15f-.45f*g);
      float cl=.5f+.5f*sinf(q*5+e[6]*.02f)*sinf(h*9+q*2+1)+.25f*sinf(q*11-e[6]*.03f+h*4);float m=mn(1,mx(0,(cl-(1.05f-e[3]*1.6f))*4));for(int k=0;k<3;k++)c[k]=c[k]*(1-m)+m*mn(.95f,gr)*L*(e[4]>.1f?.72f:1);
      if(L<.12f&&m<.3f&&ha(floorf(q*90)+floorf(h*90)*57)>.996f)c[0]=c[1]=c[2]=.8f;}
     else{float g=.8f+.2f*sinf(q*60)*sinf(h*140);c[0]=(.22f*g)*L+.01f;c[1]=(.42f*g)*L+.015f;c[2]=(.16f*g)*L+.02f;}
     float to=1e9f;int jo=-1;for(int j=0;j<no;j++){float z=hs(O+j,org,d);if(z>t&&z<to){to=z;jo=j;}}
     if(jo>=0){const Sph*s=O+jo;float nz=(org[2]+to*d[2]-s->p[2])/s->r,nx=(org[0]+to*d[0]-s->p[0])/s->r,g=(.55f+.3f*nz+.12f*nx)*(.08f+.92f*L);for(int k=0;k<3;k++)c[k]=s->c[k]*g*1.25f;}
     if(e[4]>.02f){float x=(q+h*e[5]*.25f)*70,a=ha(floorf(x)),y=fr(h*(1.5f+a)+e[6]*(5+3*a)+a*7);if(a<e[4]*.9f&&y<.22f){float g=.35f*(1-fabsf(fr(x)*2-1));for(int k=0;k<3;k++)c[k]=c[k]*(1-g)+g*(.35f+.55f*L);}
      float gx=floorf(p[0]*22),gz=floorf(p[2]*22+e[6]*.15f*ha(gx)),b=ha(gx*3.1f+gz*17.3f);if(b<e[4]*.25f){float ux=fr(p[0]*22)-.5f,uz=fr(p[2]*22+e[6]*.15f*ha(gx))-.5f;if(ux*ux+uz*uz<.05f)for(int k=0;k<3;k++)c[k]=mn(1,c[k]*1.25f+.08f*L);}}}}}
  if(!em){float a=.05f+.62f*e[7]*(1-.35f*e[3]),I[3]={a+.05f*e[0],a+.04f*e[1],a+.05f*e[2]},o[3];for(int k=0;k<3;k++)o[k]=p[k]+N[k]*2e-3f;
   float nl=N[0]*sun[0]+N[1]*sun[1]+N[2]*sun[2];if(nl>0&&sun[3]>.02f&&sun[1]>0){float q=(R[1]-o[1])/sun[1],x=o[0]+q*sun[0],z=o[2]+q*sun[2];if(x>w[0]&&x<w[1]&&z>w[2]&&z<w[3]&&fabsf(x-(w[0]+w[1])/2)>.025f&&!shade(o,sun,q,B,nb,S,ns)){I[0]+=sun[3]*nl;I[1]+=sun[3]*nl*.92f;I[2]+=sun[3]*nl*.75f;}}
   if(lamp[3]>.01f){float L[3],r2=0;for(int k=0;k<3;k++){L[k]=lamp[k]-o[k];r2+=L[k]*L[k];}float r=sqrtf(r2);nl=0;for(int k=0;k<3;k++){L[k]/=r;nl+=N[k]*L[k];}if(nl>0&&!shade(o,L,r,B,nb,S,ns)){float g=lamp[3]*nl/(1+.35f*r2);I[0]+=g;I[1]+=g*.93f;I[2]+=g*.8f;}}
   if(jp>=0){float g=(P[jp].flag>>8)/255.f;for(int k=0;k<3;k++)I[k]+=1.15f*g;}
   for(int k=0;k<3;k++)c[k]=mn(1,c[k]*I[k]);}
  for(int k=0;k<3;k++)out[3*i+k]=c[k]*tint;}}
