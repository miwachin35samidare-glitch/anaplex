"""genten_carve_drift — 上の所の「前の音の記憶」が減る間に、上の体が誰の線を聞いているか・下の体の偏りがどう変わるかを 60秒ごとに見る（12-25）。引数は genten_carve.py と同じ
  列：秒・上の読み・送り手の型ごとの重さの割合（10・50・300・2000ms・一人で撃つ）・届く線の偏りの重さ平均・下の体の偏り・上の選り好み・下の偏り（型ごと）・上が まん中の音で撃つ割合"""
import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, genten_carve as C
K,n,nR=C.K,C.n,C.nR; low=C.ly[:nR]>0; U=np.nonzero(~low)[0]; rg=np.random.default_rng(100+C.A.seed); ty=C.typ[:nR]; out=[]
go=lambda s:C.go(C.bands(C.words(s,rg)[2],rg),True); go(3)
for t in range(0,721,60):
    if t: go(60)
    r=C.test(120); h,w=r["_x"]; a,b=h[w==0].mean(0),h[w==1].mean(0); d=np.abs(a-b)/(a+b+1)
    rt=r["_m"].mean(0); Wu=K["W"][:nR][:,U]; drv=Wu*np.maximum(rt,0)[:,None]; tot=Wu.sum(); 
    x=h[:,U]; tr=np.arange(len(x))%2==1; m0,m1=x[tr&(w==0)].mean(0),x[tr&(w==1)].mean(0); v=.5*(x[tr&(w==0)].var(0)+x[tr&(w==1)].var(0))+1; g=(m0-m1)/v
    rd=(((x[~tr]-.5*(m0+m1))@g>0)==(w[~tr]==0)).mean()
    out.append([t,float(rd)]+[float(Wu[ty==k].sum()/tot) for k in (0,1,2,3,12)]+[float((Wu*d[:,None]).sum()/tot), float(d[low].mean()), float(r["上 選り好み"])]+[float(d[low&(ty==k)].mean()) for k in (0,1,2,3,12)]+[float(np.mean((r["_m"][1][U]/(r["_m"][:,U].sum(0)+1e-9))))])
print("JSON",json.dumps(out))
