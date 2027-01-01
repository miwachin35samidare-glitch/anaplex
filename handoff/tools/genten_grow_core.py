# 絵音Aの時に左を見ると「良い」（信号①を2倍）、Bの時に右を見ても何も無い。この合図が続いたら、一枚→核の線は どの速さで育つか
import sys,time; sys.path.insert(0,'/home/claude/anaplex/handoff/tools'); import numpy as np, torch, genten_net_try as G, genten_net_gpu as B
torch.set_num_threads(1); G.Net.kap*=1/30; sd=int(sys.argv[1]); good=float(sys.argv[2]); SEC=float(sys.argv[3]); st=1000/G.STEP
OUT=(("声",840),("見る点",64),("まぶた",16),("首",64),("キーとマウス",136),("視線の核",256))
N=G.Net(G.small(seed=sd,try_=("r0","tg","lf","s1","gz"),nearP=3,toI=1,entI=0,hipK=20,outs=OUT)); g=np.random.default_rng(sd); b=B.Big(N,"cpu",compile=False,room=5); b.put(N); a,e=b.outs["視線の核"]
PA,PB=B.pins(N,np.random.default_rng(11)),B.pins(N,np.random.default_rng(12)); L,R=8*8+3,0*8+3; bd={"左":torch.arange(a+2*L-2,a+2*L+4),"右":torch.arange(a+2*R-2,a+2*R+4)}; other=torch.tensor([i for i in range(a,e) if i not in set(bd["左"].tolist()+bd["右"].tolist())])
S=[]; force=[None]; post=b.post
def post2(learn):
    post(learn); S.append(float(b.S1))
    if force[0]: b.S1.fill_(force[0])
b.post=post2; n=int(SEC*st); T=70; ctx=0
def test():
    o=[]; b.c["learn"]=0; k=b.state(); f=force[0]; force[0]=None
    for P in (PA,PB):
        b.push.zero_(); c=[]
        for i in range(70):
            y=b.step(P)
            if i>=10: c.append([float(y[bd[q]].mean())/.01067 for q in ("左","右")])
        o+=[np.mean(c,0).round(1).tolist()]
    b.restore(k); b.c["learn"]=1; force[0]=f; return o
for i in range(n+1):
    if i%(n//5)==0:
        r=(b.Sum[a:e,0]/b.S0[a:e,0]); f=lambda ix:float((b.Sum[ix,0]/b.S0[ix,0]).mean()); print(f"種{sd} 良い{good} {i/st:4.0f}秒 総量 左 {f(bd['左']):.2f} 右 {f(bd['右']):.2f} ほか {f(other):.2f}（{float(r.min()):.2f}〜{float(r.max()):.2f}） 押さずに Aで[左,右]・Bで[左,右] {test()}",flush=True)
    if i%T==0: ctx=int(g.integers(2)); t0=int(g.integers(5,25))
    j=i%T; b.push.zero_()
    if t0<=j<t0+8: b.push[bd["右" if ctx else "左"]]=.8
    force[0]=(good if ctx==0 and t0+3<=j<t0+40 else 1.) if good>0 else None
    b.step(PB if ctx else PA)
if good<=0: print("ふだんの信号① 10/50/90%",np.percentile(S[500:],[10,50,90]).round(2))
