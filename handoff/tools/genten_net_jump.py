"""genten_net_jump — 本番の網（小さい大きさ）が跳ねるか・跳ねる境目がどこか（12-25）
  引数：形（new＝今の形・nolearn・noinh・nohip・cut・ii＝抑えどうしの線あり・up）乱数 名前 秒。環境変数 KEEP＝記録を置く所・SETTLE＝始めの総量の倍率（json、new では使わない）
  出すもの：30秒ごとの率・跳ね（表現が20Hzを越えた所）・総量の移り変わり・学びを止めて抑えを弱めたときの率"""
import sys,time,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import numpy as np, torch, genten_net as G
torch.set_num_threads(1); mode,seed=sys.argv[1],int(sys.argv[2]); sc=sys.argv[3]; import json; ST=json.loads(os.environ.get("SETTLE","null")); ST={int(k):v for k,v in ST.items()} if ST else None; N=G.Net(G.small(seed=seed,learn=int(mode!="nolearn"),**({} if mode=="new" else dict(settle=ST,errinh="up" if "up" in mode else "both",ii=int("ii" in mode)))))
if mode=="noinh": N.etaI=0.
if mode=="nohip": N.beta=0.
if mode=="cut":
    j=N.names.index("海馬 → 表現"); k=N.bun==j; N.w[k]=0; f=N.hippo
    def h(): f(); N.w[N.bun==j]=0
    N.hippo=h
g=np.random.default_rng(seed+10); sym=g.random((8,40))<.25; b=np.zeros(40); im=np.zeros(400); ne=0; K=[]; SE=[]; T=int(float(sys.argv[4])*93.75); cl=[G.REP,G.EP,G.EM,G.INS,G.IND,G.HE,G.HS,G.HD,G.OUT]; ix=[torch.as_tensor(np.flatnonzero(N.cls==c)) for c in cl]; L=np.zeros((T,len(cl)))
for t in range(T):
    if t%9==0: b=sym[g.integers(8)]*(g.random()>.3)
    if t>=ne: im=g.random(400)<.2; ne=t+g.integers(30,140)
    q=N.step(torch.tensor(np.r_[2+58*np.repeat(b,5),1+25*im]*1.067/1000,dtype=torch.float32)); L[t]=[float(q[i].mean())*93.72 for i in ix]
    if t%469==468 and t>T*.75: SE.append(np.array([N.settled()[q] for q in range(15)]))
    if t%469==0:
        A=torch.zeros(N.n,5).index_put_((((N.recv>>2).long()),N.bco[N.bun.long()]),N.w,accumulate=True); K.append([float(A[i][:,j].mean()) for i in (ix[0],ix[1],ix[3]) for j in (0,1,2,3,4)]+[float(N.S2)])
s=93; hz=L[:T//s*s].reshape(-1,s,len(cl)).mean(1); bad=np.flatnonzero(L[:,0]>20)
print(mode,"乱数",seed,"強さ",sc,"抑細 %.1f"%L[-900:,3].mean(),"誤差 %.1f %.1f"%(L[-900:,1].mean(),L[-900:,2].mean()),"｜30秒ごとの率 表現",np.round(L[:,0].reshape(4,-1).mean(1),2) if T%4==0 else np.round([x.mean() for x in np.array_split(L[:,0],4)],2),"海馬",np.round([x.mean() for x in np.array_split(L[:,5],4)],2),"｜表現が20Hzを越えた歩",len(bad),"最大 %.0f"%L[:,0].max(),"海馬の1歩の最大 %.0f"%L[:,5].max())
if len(bad):
    a=bad[0]; print("  初めの跳ね %.1f秒。前後（歩：表現 来た 来ない 抑細 抑樹 海馬 海抑細 海抑樹 出口）"%(a*.01067))
    for t in range(max(0,a-12),min(T,a+8),2): print("  ",t-a,np.round(L[t],0).astype(int))

d=os.environ.get("KEEP","."); np.savez(d+"/trace_%s_%d_%s.npz"%(mode,seed,sys.argv[3]),L=L.astype(np.float32),K=np.array(K))
ev=[]; 
for a in bad:
    if not ev or a-ev[-1][1]>94: ev.append([a,a])
    else: ev[-1][1]=a
print("  跳ね（始まり秒・長さ秒・最大）",[(round(a*.01067,1),round((b-a+1)*.01067,1),int(L[a:b+1,0].max())) for a,b in ev])
print("  秒 ：表現の率 抑細の率 海馬｜表現の総量 下 横 抑細 抑樹｜抑えの総量 下 横 抑細 抑樹")
for j,k in enumerate(K):
    if j%4==0: a=j*469; m=L[a:a+469].mean(0); print("  %3d："%round(a*.01067),np.round([m[0],m[3],m[5]],1),"｜",np.round(k[:4],0).astype(int),"｜",np.round(k[10:14],0).astype(int))

m=np.mean(SE,0); np.save(d+"/settle_%s_%d_%s.npy"%(mode,seed,sc),m); print("SETTLE",json.dumps({q:[round(float(x),2) for x in m[q]] for q in range(15)}))
E=(N.cls==G.EP)|(N.cls==G.EM); print("  誤差の率（後ろ60秒）来た %.2f 来ない %.2f"%(L[-5600:,1].mean(),L[-5600:,2].mean()),"海馬 %.2f 出口 %.1f"%(L[-5600:,5].mean(),L[-5600:,8].mean()))

# 学びを止めて 表現への抑えを 弱めていく：率がなめらかに上がるか 飛ぶか（各 4秒・後ろ3秒の平均。状態は毎回 同じ所から）
import copy
N.c["learn"]=0; r_=(N.recv>>2).long(); q_=N.bco[N.bun.long()]; ex=((q_==2)|(q_==3))&N.is_rep[r_]; w0=N.w.clone(); keep=[x.clone() for x in (N.el.cur,N.el.trk,N.fired,N.ring)]; o=[]
for f in (1.,.9,.8,.7,.6,.5,.4,.3):
    N.w=torch.where(ex,w0*f,w0); N.el.cur.copy_(keep[0]); N.el.trk.copy_(keep[1]); N.fired=keep[2].clone(); N.ring.copy_(keep[3]); M=np.zeros((375,4)); g2=np.random.default_rng(5)
    for t in range(375):
        if t%9==0: b=sym[g2.integers(8)]*(g2.random()>.3)
        q=N.step(torch.tensor(np.r_[2+58*np.repeat(b,5),1+25*im]*1.067/1000,dtype=torch.float32)); M[t]=[float(q[ix[c]].mean())*93.72 for c in (0,3,1,2)]
    o.append((f,*np.round(M[94:].mean(0),1).tolist(),int(M[:,0].max())))
    if M[94:,0].mean()>40: break
print("  境目（抑えの倍率：表現・抑細・来た・来ない の率・表現の1歩の最大）",o)
