"""genten_net_try_rules — 学びの式の候補を 組む前に、残しておいた網の姿の上で数える（37 の 12-29 夜。写しだけ・学びは止める）
  使い方：（姿を残したときと同じ環境変数で）python3 genten_net_try_rules.py 乱数 姿.pt 近くを切った測り.npz（genten_net_try_same.py を NEARX=0 で回した書き先。音の好みの答えに使う）
  出すもの：立て続けに撃っている時の 入りの内訳（近く・遠く・下から・抑え）／ 一枚どうしの線が 各式で太る向きか（太い5%・同じ音どうし・違う音どうし）と、好みの近さとの相関
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, genten_net_try as G, genten_net_try_heard as H, genten_net_fast as F
from scipy.signal import lfilter; from scipy.sparse import csr_matrix
sd, src, ans = int(sys.argv[1]), sys.argv[2], sys.argv[3]; torch.set_num_threads(1); G.Net.kap *= 1 / 30; st = 1000 / G.STEP
N = H.make(sd); F.load(N, torch.load(src)); N.c["learn"] = 0; E, V = N.c["ears"], N.c["eyes"]; W = H.words(sd); g = np.random.default_rng(3); rep = np.flatnonzero(N.cls == G.REP); nR = len(rep); R = []
pin = lambda q: torch.tensor(np.r_[2 + 58 * np.repeat(q, E // 40), np.ones(V)] * G.DT / 1000, dtype=torch.float32)
for k in range(int(155 * st)):
    if k % int(1.5 * st) == 0: cur = (k, W[int(g.integers(3))])
    R.append(N.step(pin(cur[1][k - cur[0]] if k - cur[0] < 54 else np.zeros(40))).numpy().astype(np.float32).copy())
S = np.array(R).T[:, int(5 * st):]; b, w = N.bun.numpy(), N.w.numpy(); sn = np.repeat(np.arange(len(N.deg)), N.deg.numpy()); rc = N.recv.numpy() >> 2; NN, Tn = S.shape; ix = np.full(NN, -1); ix[rep] = np.arange(nR); a = np.exp(-G.STEP / 30)
fl = lambda X: lfilter([1 - a], [1, -a], X, axis=1); n1 = lambda X: X / np.maximum(X.mean(1, keepdims=True), 1e-9)


def cu(bs): m = np.isin(b, bs) & (ix[rc] >= 0); return fl(csr_matrix((w[m], (ix[rc[m]], sn[m])), (nR, NN)) @ S)      # 束の入り（太さ × 送り手の撃ち、30ms でならす）


near, far, low, inh, al = cu([2]), cu([3, 4, 5]), cu([0, 1]), cu([12, 13]), cu([2, 3, 4, 5]); y = fl(S[rep]); ok = y.mean(1) * st > .3; bur, qui = (y * st > 15) & ok[:, None], (y * st < 1) & ok[:, None]
print(sd, os.path.basename(src), "入り 近く・遠く・下から・抑え：立て続け中", " ".join("%.2f" % X[bur].mean() for X in (near, far, low, inh)), "／静か", " ".join("%.2f" % X[qui].mean() for X in (near, far, low, inh)))
z = np.load(ans); Q = z["S"].astype(float)[:, 0]; od = z["od"]; tu = np.stack([Q[od == k].mean(0) for k in range(6)]); tu = tu - tu.mean(0); nt = np.linalg.norm(tu, axis=0)
for lb, bs in (("近く", [2]), ("遠く", [3])):
    m = np.isin(b, bs) & (ix[rc] >= 0) & (sn < Q.shape[1]); i_, j_ = rc[m], sn[m]; k = (nt[i_] > 1) & (nt[j_] > 1); i_, j_, ww = i_[k], j_[k], w[m][k]; sim = (tu[:, i_] * tu[:, j_]).sum(0) / (nt[i_] * nt[j_]); same, opp, top = sim > .7, sim < 0, ww >= np.quantile(ww, .95)
    for l, Z in (("いま", n1(y) - 1), ("自分の撃ち−一枚から", n1(y) - n1(al)), ("下から−一枚から", n1(low) - n1(al)), ("下から＋遠く−近く", n1(low + far) - n1(near))):
        c = (Z @ S[rep].T / Tn)[ix[i_], ix[j_]] / np.maximum(S[rep].mean(1)[ix[j_]], 1e-9)
        print(f"   {lb} {l:<12} 太る向きの割合：太い5% {np.mean(c[top] > 0):.2f}・同じ音どうし {np.mean(c[same] > 0):.2f}・違う音どうし {np.mean(c[opp] > 0):.2f}｜好みの近さとの相関 {np.corrcoef(c, sim)[0, 1]:+.2f}・太さとの相関 {np.corrcoef(c, ww)[0, 1]:+.2f}", flush=True)
