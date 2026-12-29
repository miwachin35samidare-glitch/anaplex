"""genten_net_try_keep — 学びの式の印を 総量の決まり（受け手ごとに 決まった総量へ戻す）まで通すと 何が残るか（37 の 12-30。写しだけ・学びは止める）
  使い方：（姿を残したときと同じ環境変数で）python3 genten_net_try_keep.py 乱数 姿.pt
  出すもの：近くの線で、式ごとに 受け手ごとの 太る力の和・細る力の和（細る力が勝つ式は、総量を戻す掛け算で 引いた分が 戻される）・残る線の「効く本数」（1 ÷ 割合の2乗の和、体の中央）
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, genten_net_try as G, genten_net_try_heard as H, genten_net_fast as F
from scipy.signal import lfilter; from scipy.sparse import csr_matrix
sd, src = int(sys.argv[1]), sys.argv[2]; torch.set_num_threads(1); G.Net.kap *= 1 / 30; st = 1000 / G.STEP; T0 = int(5 * st)
N = H.make(sd); F.load(N, torch.load(src)); N.c["learn"] = 0; E, V = N.c["ears"], N.c["eyes"]; W = H.words(sd); g = np.random.default_rng(3); rep = np.flatnonzero(N.cls == G.REP); nR = len(rep); R = []
pin = lambda q: torch.tensor(np.r_[2 + 58 * np.repeat(q, E // 40), np.ones(V)] * G.DT / 1000, dtype=torch.float32)
for k in range(int(155 * st)):
    if k % int(1.5 * st) == 0: cur = (k, W[int(g.integers(3))])
    R.append(N.step(pin(cur[1][k - cur[0]] if k - cur[0] < 54 else np.zeros(40))).numpy().astype(np.float32).copy())
S = np.array(R).T; b, w = N.bun.numpy(), N.w.numpy(); sn = np.repeat(np.arange(len(N.deg)), N.deg.numpy()); rc = N.recv.numpy() >> 2; ix = np.full(S.shape[0], -1); ix[rep] = np.arange(nR)
lp = lambda X, tau: lfilter([1 - np.exp(-G.STEP / tau)], [1, -np.exp(-G.STEP / tau)], X, axis=1); m = np.isin(b, [2, 3, 4, 5]) & (ix[rc] >= 0); raw = csr_matrix((w[m], (ix[rc[m]], sn[m])), (nR, S.shape[0])) @ S
rt = lp(S[rep], 2000) * st; a = np.minimum(lp(S[rep], 30) * st / np.maximum(rt, .3), 6)[:, T0:]; p = np.minimum(lp(raw, 30) / np.maximum(lp(raw, 2000), 1e-6), 6)[:, T0:]; gate = np.minimum(rt / N.tg.numpy()[rep][:, None], 1)[:, T0:]; X = S[rep][:, T0:]      # 印は 本物の式のとおり（切り 6・ふだん 2秒・率 ÷ 目標）
m = (b == 2) & (ix[rc] >= 0); i_, j_, ww = ix[rc[m]], ix[sn[m]], w[m]; print(sd, os.path.basename(src), "近くの線", len(ww), "本")
for l, v in (("いまの太さ", None), ("いまの式", a - 1), ("案1", a - p)):
    c = ww if v is None else ((v * gate) @ X.T / X.shape[1])[i_, j_] / np.maximum(X.mean(1)[j_] * st, .5); u, d = np.bincount(i_, np.maximum(c, 0), nR), np.bincount(i_, np.maximum(-c, 0), nR); s = np.maximum(c, 0) / np.maximum(u[i_], 1e-12); q = np.bincount(i_, s * s, nR)
    print(f"   {l:<6} 効く本数 {np.median(1 / q[q > 1e-9]):.1f}" + ("" if v is None else f"・太る力 {u.mean():.3f}・細る力 {d.mean():.3f}"), flush=True)
