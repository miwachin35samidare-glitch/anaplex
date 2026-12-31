
#include <math.h>
typedef struct{float lo[3],hi[3],c[3];int tex;} Box;   // tex 0 色・1 モニター・2 床の板・3 壁紙・4 じゅうたん
typedef struct{float p[3],r,c[3];} Sph;
static inline float hitbox(const Box*b,const float*o,const float*iv,int*ax){float t0=1e-4f,t1=1e9f;int a=0;for(int k=0;k<3;k++){float x=(b->lo[k]-o[k])*iv[k],y=(b->hi[k]-o[k])*iv[k];if(x>y){float q=x;x=y;y=q;}if(x>t0){t0=x;a=k;}if(y<t1)t1=y;}*ax=a;return t0<=t1&&t0>1e-3f?t0:1e9f;}
static inline float hits(const Sph*s,const float*o,const float*d){float x=o[0]-s->p[0],y=o[1]-s->p[1],z=o[2]-s->p[2],b=x*d[0]+y*d[1]+z*d[2],c=x*x+y*y+z*z-s->r*s->r,q=b*b-c;if(q<0)return 1e9f;q=-b-sqrtf(q);return q>1e-3f?q:1e9f;}
static int shadow(const float*o,const float*d,float L,const Box*B,int nb,const Sph*S,int ns){float iv[3]={1/d[0],1/d[1],1/d[2]};int a;for(int i=0;i<nb;i++)if(hitbox(B+i,o,iv,&a)<L)return 1;for(int i=0;i<ns;i++)if(hits(S+i,o,d)<L)return 1;return 0;}
// 部屋 [0,R0]x[0,R1]x[0,R2]（z 上）。窓は y=R1 の壁の W0..W1 x Z0..Z1
void cast(int n,const float*dir,const float*org,const float*R,const float*win,const float*sun,const float*sky,const float*lamp,const Box*B,int nb,const Sph*S,int ns,const unsigned char*T,int tw,int th,float*out){
 for(int i=0;i<n;i++){const float*d=dir+3*i;float iv[3]={1/(d[0]+1e-9f),1/(d[1]+1e-9f),1/(d[2]+1e-9f)};float t=1e9f,N[3]={0},c[3]={0};int e=0,wall=-1;
  for(int k=0;k<3;k++){float q=((d[k]>0?R[k]:0)-org[k])*iv[k];if(q>1e-4f&&q<t){t=q;wall=k*2+(d[k]>0);}}
  float p[3];int hb=-1,ax=0,hs=-1;for(int j=0;j<nb;j++){int a;float q=hitbox(B+j,org,iv,&a);if(q<t){t=q;hb=j;ax=a;}}for(int j=0;j<ns;j++){float q=hits(S+j,org,d);if(q<t){t=q;hs=j;}}
  for(int k=0;k<3;k++)p[k]=org[k]+t*d[k];
  if(hs>=0){for(int k=0;k<3;k++){N[k]=(p[k]-S[hs].p[k])/S[hs].r;c[k]=S[hs].c[k];}}
  else if(hb>=0){const Box*b=B+hb;N[ax]=d[ax]>0?-1:1;for(int k=0;k<3;k++)c[k]=b->c[k];if(b->tex==1&&ax==0){float u=(p[1]-b->lo[1])/(b->hi[1]-b->lo[1]),v=1-(p[2]-b->lo[2])/(b->hi[2]-b->lo[2]);u=1-u;if(u>.03f&&u<.97f&&v>.05f&&v<.95f){int x=(u-.03f)/.94f*tw,y=(v-.05f)/.9f*th;const unsigned char*q=T+3*((y<th?y:th-1)*tw+(x<tw?x:tw-1));for(int k=0;k<3;k++)c[k]=q[k]/255.f;e=1;}}}
  else{int k=wall/2;N[k]=wall&1?-1:1;c[0]=.86f;c[1]=.83f;c[2]=.76f;
   if(wall==4){int m=(int)(p[1]*5);float g=.9f+.1f*sinf(m*12.9f)+.03f*sinf(p[0]*9+m*4);c[0]=.62f*g;c[1]=.44f*g;c[2]=.28f*g;if(p[0]>1.3f&&p[0]<3.3f&&p[1]>1.2f&&p[1]<2.9f){c[0]=.32f;c[1]=.42f;c[2]=.5f;}}
   if(wall==5){c[0]=c[1]=c[2]=.92f;}
   if(wall==3&&p[0]>win[0]&&p[0]<win[1]&&p[2]>win[2]&&p[2]<win[3]){float mx=fabsf(p[0]-(win[0]+win[1])/2);if(mx<.025f||fabsf(p[2]-(win[2]+win[3])/2)<.02f){c[0]=c[1]=c[2]=.8f;}else{float h=d[2]/(d[1]+1e-6f),q=d[0]/(d[1]+1e-6f);e=1;float hill=-.02f+.05f*sinf(q*3+1)+.03f*sinf(q*7);if(h>hill){float g=fminf(1,fmaxf(0,h*1.6f+.3f));for(int k=0;k<3;k++)c[k]=sky[k]*(1.15f-.45f*g);float cl=sinf(q*5+sky[3])*sinf(h*9+q*2);if(cl>.55f)for(int k=0;k<3;k++)c[k]=c[k]*.5f+.5f*(sky[0]+.1f);}else{c[0]=.25f*sky[1]+.05f;c[1]=.45f*sky[1]+.05f;c[2]=.2f*sky[1]+.03f;}}}}
  if(!e){float day=fminf(1,sky[2]),I[3]={.16f+.52f*day,.16f+.52f*day,.17f+.54f*day},nl=0,o[3];for(int k=0;k<3;k++)o[k]=p[k]+N[k]*2e-3f;
   nl=N[0]*sun[0]+N[1]*sun[1]+N[2]*sun[2];if(nl>0&&sun[3]>0&&sun[1]>0){float q=(R[1]-o[1])/sun[1],x=o[0]+q*sun[0],z=o[2]+q*sun[2];if(x>win[0]&&x<win[1]&&z>win[2]&&z<win[3]&&fabsf(x-(win[0]+win[1])/2)>.025f&&!shadow(o,sun,q,B,nb,S,ns)){I[0]+=sun[3]*nl;I[1]+=sun[3]*nl*.92f;I[2]+=sun[3]*nl*.75f;}}
   float L[3],r2=0;for(int k=0;k<3;k++){L[k]=lamp[k]-o[k];r2+=L[k]*L[k];}float r=sqrtf(r2);nl=0;for(int k=0;k<3;k++){L[k]/=r;nl+=N[k]*L[k];}if(nl>0&&lamp[3]>0&&!shadow(o,L,r,B,nb,S,ns)){float g=lamp[3]*nl/(1+.35f*r2);I[0]+=g;I[1]+=g*.93f;I[2]+=g*.8f;}
   for(int k=0;k<3;k++)c[k]*=I[k];}
  for(int k=0;k<3;k++)out[3*i+k]=c[k];}}
