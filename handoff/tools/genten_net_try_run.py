"""genten_net_try_run — 写し（genten_net_try）に 部品を入れて、いつもの物差しで比べる（37_足りないもの。小さい大きさ・CPU。できる・できないは言わない）
  使い方：python3 genten_net_try_run.py 項目（a1,a9,a7 をカンマで。空は -） 乱数 秒 [kap] [w0] [入力：両方・耳・目・止まった絵・なし]
  a1：言葉の並びが総替えになった前後で ② と 付け替えの本数 ／ a9・a7：眠気の体の率・眠っている間に 音と絵が 一枚へどれだけ届くか・声
"""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import genten_net_try as G
torch.set_num_threads(1); it = tuple(x for x in sys.argv[1].split(",") if x != "-"); sd = int(sys.argv[2]); T = float(sys.argv[3]); kap = float(sys.argv[4]) if len(sys.argv) > 4 else .01; w0 = float(sys.argv[5]) if len(sys.argv) > 5 else 1.; md = sys.argv[6] if len(sys.argv) > 6 else "両方"
N = G.Net(G.small(seed=sd, try_=it, slp=dict(rec=4., mask=20., wake=28., gi=8., tgt=8., kap=kap, w0=w0))); st = 1000 / G.STEP; g = np.random.default_rng(sd + 10); E, V = N.c["ears"], N.c["eyes"]
sym = [g.random((8, 40)) < .25 for _ in range(2)]; seq = [g.integers(8, size=(6, 6)) for _ in range(2)]; K = int(T * st); b = np.zeros(40); im = np.zeros(V); ne = 0
c = lambda *k: torch.as_tensor(np.flatnonzero(np.isin(N.cls, k))); R = c(G.REP); rin = torch.as_tensor(np.flatnonzero((N.cls == G.REP)[:N.ns] & N.reach)); vo = torch.arange(*N.outs["声"]); er = c(G.EP, G.EM); z = c(G.SLP) if "a9" in it else None
L = []; w = 0; sw0 = 0.; mx = 0.
for k in range(K):
    q = int(k >= K // 2) if "a1" in it or not it else 0                      # 半ばで 音も並びも総替え
    if k % 9 == 0: j = (k // 9) % 8; w = g.integers(6) if j == 0 else w; b = sym[q][seq[q][w][j]].astype(float) if j < 6 else np.zeros(40)
    if k >= ne and not (md == "止まった絵" and k): im = g.random(V) < .2; ne = k + g.integers(30, 140)
    if md in ("目", "止まった絵", "なし"): b = np.zeros(40)
    if md in ("耳", "なし"): im = np.zeros(V)
    p = N.step(torch.tensor(np.r_[2 + 58 * np.repeat(b, E // 40), 1 + 25 * im] * G.DT / 1000, dtype=torch.float32)); f = p.float(); hz = lambda i: float(f[i].mean()) * st
    # 音が 入口の所へ届いているか：音のある帯の近くの体と 無い帯の近くの体の率の差は くじで揺れるので、入口の所の率と 音との相関を 1秒ごとに
    L.append((hz(R), hz(rin), hz(er), float(N.S2), hz(vo), hz(z) if z is not None else 0., float(b.sum()), float(N.nswap.sum()))); mx = max(mx, L[-1][0])
L = np.array(L); s = int(st); m = L[:len(L) // s * s].reshape(-1, s, 8); np.save(os.path.join(os.environ.get("OUT", "/tmp"), f"try_{sys.argv[1].replace(',', '')}_{sd}_{kap}_{w0}_{md}.npy"), L)
print(f"項目 {it}・乱数 {sd}・{T:.0f}秒：表現 {L[:, 0].mean():.2f}Hz（1歩の最大 {mx:.0f}）・黙る表現 {float((N.rate[R] < .1).float().mean()) * 100:.0f}%・声 {L[:, 4].mean():.2f}Hz・線 {N.E:,}")
if z is None:
    a = len(L) // 2; sw = np.diff(L[:, 7], prepend=0); r = lambda x, y: float(sw[x:y].sum() / ((y - x) / st)); n = int(10 * st)
    print(f"  ② 総替えの前10秒 {L[a - n:a, 3].mean():.2f}・後10秒 {L[a:a + n, 3].mean():.2f}・後10〜20秒 {L[a + n:a + 2 * n, 3].mean():.2f} ／ 付け替え（本/秒） {r(a - n, a):.0f}・{r(a, a + n):.0f}・{r(a + n, a + 2 * n):.0f}・全部で {L[-1, 7]:.0f}")
else:
    on = m[:, :, 5].mean(1) > 5; x = np.arange(len(on)); sp = []; e = np.r_[0, np.flatnonzero(np.diff(on.astype(int))) + 1, len(on)]
    for a, b_ in zip(e[:-1], e[1:]): sp.append(("眠" if on[a] else "起") + str(b_ - a))
    u = np.repeat(on, s); D = L[:len(u)]; cc = lambda k: float(np.corrcoef(D[k, 1], D[k, 6])[0, 1]) if k.sum() > 50 else float("nan"); o = [np.roll(D[:, 1], -h) for h in range(1)]
    print("  起き・眠りの並び（秒）：" + " ".join(sp)); W = [m[b_:b_ + 10].mean(1)[:, [0, 1, 4]].max(0) for a, b_ in zip(e[:-1], e[1:]) if on[a] and b_ < len(on)]; print("  眠気の体の最大 %.0fHz・目が覚めて10秒の 1秒ごとの最大（表現・入口の所・声）" % m[:, :, 5].mean(1).max() + " ".join("/".join(f"{v:.0f}" for v in w_) for w_ in W)); print("  起きている／眠っている：" + "・".join(f"{nm} {D[~u, i].mean():.2f}／{D[u, i].mean():.2f}" for nm, i in (("表現", 0), ("入口の所の表現", 1), ("誤差", 2), ("②", 3), ("声", 4), ("眠気", 5)) if u.any()) + f"・音と入口の所の相関 {cc(~u):.2f}／{cc(u):.2f}")
