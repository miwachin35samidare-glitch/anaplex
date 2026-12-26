"""② を 0.5〜3 に固めて、同じ状態から 付け替えの本数を数える（37_足りないもの の 1）"""
import sys,copy; import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, genten_net_try as B
torch.set_num_threads(1)
for sd in (0,1,2):
    N=B.Net(B.small(seed=sd,try_=('a1',))); g=np.random.default_rng(5)
    for i in range(int(25*93.7)): N.step(torch.tensor(g.random(N.nx)*.03,dtype=torch.float32))
    o=[]
    for z in (.5,1.,2.,3.):
        M=copy.deepcopy(N); a=float(M.nswap.sum())
        for k in range(200): M.S2=torch.tensor(z); M.nstep+=1; M.sweep()
        o.append(round(float(M.nswap.sum())-a))
    print('乱数',sd,'② 0.5・1・2・3 のときの付け替え（同じ状態から 200歩ぶんの回り）',o,flush=True)
