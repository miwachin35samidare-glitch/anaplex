// genten_room.c — 部屋を 目の点の数だけ 光をたどって描く（GPU は使わない）。genten_room.py が 使う時に gcc で作る
#include <math.h>
typedef struct{float lo[3],hi[3],c[3];int tex;} Box;   // tex 0 色・1 モニター
typedef struct{float p[3],r,c[3];} Sph;
static inline float hb(const Box*b,const float*o,const float*iv,int*ax){float t0=1e-4f,t1=1e9f;int a=0;for(int k=0;k<3;k++){float x=(b->lo[k]-o[k])*iv[k],y=(b->hi[k]-o[k])*iv[k];if(x>y){float q=x;x=y;y=q;}if(x>t0){t0=x;a=k;}if(y<t1)t1=y;}*ax=a;return t0<=t1&&t0>1e-3f?t0:1e9f;}
static inline float hs(const Sph*s,const float*o,const float*d){float x=o[0]-s->p[0],y=o[1]-s->p[1],z=o[2]-s->p[2],b=x*d[0]+y*d[1]+z*d[2],c=x*x+y*y+z*z-s->r*s->r,q=b*b-c;if(q<0)return 1e9f;q=-b-sqrtf(q);return q>1e-3f?q:1e9f;}
static int shade(const float*o,const float*d,float L,const Box*B,int nb,const Sph*S,int ns){float iv[3]={1/(d[0]+1e-9f),1/(d[1]+1e-9f),1/(d[2]+1e-9f)};int a;for(int i=0;i<nb;i++)if(hb(B+i,o,iv,&a)<L)return 1;for(int i=0;i<ns;i++)if(hs(S+i,o,d)<L)return 1;return 0;}
static inline float fr(float x){return x-floorf(x);}
static inline float ha(float x){return fr(sinf(x*127.1f+3.7f)*4375.85f);}
static inline float mn(float a,float b){return a<b?a:b;}
static inline float mx(float a,float b){return a>b?a:b;}
// w 窓 x0 x1 z0 z1 ／ sun 向き3・強さ ／ e 空の色3・雲・雨・風で傾く向き・時刻(秒)・外の明るさ ／ lamp 場所3・強さ ／ O 窓の外の玉（木・鳥）／ T モニターの絵
void cast(int n,const float*dir,const float*org,const float*R,const float*w,const float*sun,const float*e,const float*lamp,const Box*B,int nb,const Sph*S,int ns,const Sph*O,int no,const unsigned char*T,int tw,int th,float mon,float*out){
 for(int i=0;i<n;i++){const float*d=dir+3*i;float iv[3]={1/(d[0]+1e-9f),1/(d[1]+1e-9f),1/(d[2]+1e-9f)},t=1e9f,N[3]={0},c[3]={0},p[3];int em=0,wall=-1,jb=-1,js=-1,ax=0;
  for(int k=0;k<3;k++){float q=((d[k]>0?R[k]:0)-org[k])*iv[k];if(q>1e-4f&&q<t){t=q;wall=k*2+(d[k]>0);}}
  for(int j=0;j<nb;j++){int a;float q=hb(B+j,org,iv,&a);if(q<t){t=q;jb=j;ax=a;}}
  for(int j=0;j<ns;j++){float q=hs(S+j,org,d);if(q<t){t=q;js=j;}}
  for(int k=0;k<3;k++)p[k]=org[k]+t*d[k];
  if(js>=0){for(int k=0;k<3;k++){N[k]=(p[k]-S[js].p[k])/S[js].r;c[k]=S[js].c[k];}}
  else if(jb>=0){const Box*b=B+jb;N[ax]=d[ax]>0?-1:1;for(int k=0;k<3;k++)c[k]=b->c[k];
   if(b->tex==1&&ax==0){float u=(b->hi[1]-p[1])/(b->hi[1]-b->lo[1]),v=(b->hi[2]-p[2])/(b->hi[2]-b->lo[2]);if(u>.03f&&u<.97f&&v>.05f&&v<.95f){int x=(u-.03f)/.94f*tw,y=(v-.05f)/.9f*th;const unsigned char*q=T+3*((y<th?y:th-1)*tw+(x<tw?x:tw-1));for(int k=0;k<3;k++)c[k]=q[k]/255.f*mon;em=1;}}}
  else{int k=wall/2;N[k]=wall&1?-1:1;c[0]=.86f;c[1]=.83f;c[2]=.76f;
   if(wall==4){int m=(int)(p[1]*5);float g=.9f+.1f*sinf(m*12.9f)+.03f*sinf(p[0]*9+m*4);c[0]=.62f*g;c[1]=.44f*g;c[2]=.28f*g;if(p[0]>1.3f&&p[0]<3.3f&&p[1]>1.2f&&p[1]<2.9f){c[0]=.32f;c[1]=.42f;c[2]=.5f;}}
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
   for(int k=0;k<3;k++)c[k]*=I[k];}
  for(int k=0;k<3;k++)out[3*i+k]=c[k];}}
