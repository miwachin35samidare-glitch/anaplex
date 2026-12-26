"""genten_net_try_dig — 一様な一枚から 上下・音の選り好みが掘られるか（u1）、海馬を差で書いたとき 同じ言葉で同じ体が撃つか（h1）。小さい大きさ・CPU（37_足りないもの、12-26）
  使い方：python3 genten_net_try_dig.py 項目（- か u1 か h1） 乱数 秒
"""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import genten_net_try as G
torch.set_num_threads(1); it = tuple(x for x in sys.argv[1].split(",") if x != "-"); sd = int(sys.argv[2]); T = float(sys.argv[3]); t0 = time.time()
N = G.Net(G.small(seed=sd, try_=it, learn=int(os.environ.get("LEARN", 1)))); st = 1000 / G.STEP; g = np.random.default_rng(sd + 50); E, V = N.c["ears"], N.c["eyes"]; sym = g.random((8, 40)) < .25; seq = g.integers(8, size=(6, 6)); K = int(T * st); R0 = K - int(min(40, T / 2) * st)
def lines():
    """上下：重さのうち 下（入口に近い側）の誤差から・上（遠い側）の表現から の割合（本数の割合も）"""
    b = N.bun.numpy(); r = N.recv.numpy() >> 2; s = np.repeat(np.arange(N.N), N.deg.numpy()); w = N.w.numpy(); o = []
    for nm, sg in (("誤差（下）→ 表現（上）", -1), ("表現（上）→ 誤差（予測）", 1)):
        k = b == N.names.index(nm); d = (N.depth[s[k]] - N.depth[r[k]]) * sg; o.append((float(w[k][d > .5].sum() / w[k].sum()), float((d > .5).mean())))
    return o
def who():
    """だれがだれへ（一枚の中の 実際の口の興奮の線）：受け手の種類ごとに 表現から来る重さの割合、と 入口に近い側から来る重さの割合"""
    b = N.bun.numpy(); r = N.recv.numpy() >> 2; p = N.recv.numpy() & 3; s = np.repeat(np.arange(N.N), N.deg.numpy()); w = N.w.numpy(); cs = np.r_[N.cls, np.full(N.N - len(N.cls), -1)]; o = []
    for nm, R in (("表現", (G.REP,)), ("抑え", (G.INS, G.IND)), ("誤差", (G.EP, G.EM))):
        k = np.isin(cs[r], R) & np.isin(cs[s], (G.REP, G.EP, G.EM)) & (p == 0); d = N.depth[s[k]] - N.depth[r[k]]; W_ = w[k].sum(); o.append("%s %.2f/%.2f" % (nm, w[k][cs[s[k]] == G.REP].sum() / W_, w[k][d < -.5].sum() / W_))
    return "・".join(o)
L0 = lines() if "u2" not in it else None; Q0 = who(); im = np.zeros(V); ne = 0; w = 0; rep = np.flatnonzero(N.cls == G.REP); he = np.flatnonzero(N.cls == G.HE); C = []; lab = []; H = []; hl = []; cur = None; cnt = np.zeros(N.N); mx = 0.; er = np.flatnonzero(np.isin(N.cls, (G.EP, G.EM))); acc = np.zeros(len(rep)); ea = 0.
for k in range(K):
    j = (k // 9) % 8; new = k % 9 == 0
    if new and j == 0: w = g.integers(6)
    b = sym[seq[w][j]].astype(float) if j < 6 else np.zeros(40)
    if k >= ne: im = g.random(V) < .2; ne = k + g.integers(30, 140)
    p = N.step(torch.tensor(np.r_[2 + 58 * np.repeat(b, E // 40), 1 + 25 * im] * G.DT / 1000, dtype=torch.float32)).numpy(); mx = max(mx, p[rep].mean() * st)
    if k >= R0:
        cnt += p; acc += p[rep]
        if k % 9 == 8:
            if j < 6: C.append(acc.copy()); lab.append(seq[w][j])
            acc[:] = 0
        if new and j == 0: H.append(np.zeros(len(he))); hl.append(w)
        if H and j < 6: H[-1] += p[he]
C, lab = np.array(C), np.array(lab); hz = cnt / (K - R0) * st
def sel(l):
    m = C.mean(0); v = C.var(0) + 1e-9; return sum((l == q).mean() * (C[l == q].mean(0) - m) ** 2 for q in range(8) if (l == q).any()) / v
s = sel(lab) - np.mean([sel(np.random.default_rng(q).permutation(lab)) for q in range(8)], 0); s[C.sum(0) < 5] = np.nan
X, W = N.X[rep] / (N.c["W"] - 1), N.c["W"]; z = [("耳を差した所", X <= .1), ("耳のとなり", (X > .1) & (X <= .3)), ("まん中", (X > .3) & (X <= .6)), ("目を差した所", X >= .65)]
H, hl = np.array(H[1:-1]), np.array(hl[1:-1]); U = H - H.mean(0); U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-9; S = U @ U.T; same = hl[:, None] == hl[None]; off = ~np.eye(len(hl), dtype=bool); L1 = lines() if L0 else None
print(f"項目 {it}・乱数 {sd}・{T:.0f}秒（{time.time() - t0:.0f}秒で計算）：表現 {hz[rep].mean():.2f}Hz（1歩の最大 {mx:.0f}）・黙る表現 {(hz[rep] < .1).mean() * 100:.0f}%・誤差 {hz[er].mean():.2f}・海馬 {hz[he].mean():.2f}Hz")
print("  音の選り好み（0 ＝ でたらめ並み）：" + "・".join(f"{n} {np.nanmean(s[m]):.3f}" for n, m in z))
if L0: print("  上下（重さの割合 始め → 終わり／本数の割合 終わり）：下の誤差 → 表現 %.2f → %.2f／%.2f・上の表現 → 誤差 %.2f → %.2f／%.2f" % (L0[0][0], L1[0][0], L1[0][1], L0[1][0], L1[1][0], L1[1][1]))
print(f"  海馬の撃ちの似かた（言葉ごと、平均を引いた相関）：同じ言葉 {S[same & off].mean():.3f}・違う言葉 {S[~same].mean():.3f}（{len(hl)}回）")
print(f"  受け手ごと 表現から／入口に近い側から の重さの割合：始め {Q0} ⇒ 終わり {who()}")
