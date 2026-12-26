"""genten_net_try_carve — 一枚が掘れるかを 長く学ばせて見る（みわ 12-26 14:44「いいよ」：海馬より先に。37_足りないもの）。小さい大きさ・CPU（genten_net_fast）
  使い方：python3 genten_net_try_carve.py 形（genten_net_try の項目。- 今の形・u2・r0・r1・r2・tg、点でつなぐ） 乱数 学ばせる秒 材料（word 6つの言葉 ／ rand 同じ量で 中身が毎回でたらめな音）
  環境変数 OFF：止める学び（E 興奮・P 予測・I 抑え・H 総量の上下・S 付け替え・M 海馬の書き、続けて書く）。KH：総量の上下の速さの倍率。AT：測る時刻（秒、点で区切る。始めの測りは 0）
  測り方：決めた時刻ごとに 学びを止めて 25秒、いつも同じ8つの音（6つの言葉）を聞かせ、入口からの遠さごとに
    選り好み（撃ちの散らばりのうち どの音かで決まる割合 − でたらめに並べ替えた値）・当て（その所の体の撃ちから 今の音を当てる割合。8択 ＝ 0.125。音の始まりから数えた窓と 43ms 遅らせた窓の 良いほう）
"""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import genten_net_try as G, genten_net_fast as F
torch.set_num_threads(1); it = tuple(x for x in sys.argv[1].split(",") if x != "-"); sd = int(sys.argv[2]); T = float(sys.argv[3]); mat = sys.argv[4]; t0 = time.time(); st = 1000 / G.STEP
OFF = os.environ.get("OFF", ""); G.Net.etaW *= "E" not in OFF; G.Net.etaP *= "P" not in OFF; G.Net.etaI *= "I" not in OFF; KH = float(os.environ.get("KH", 1)); G.Net.kap *= KH * ("H" not in OFF); G.Net.pprune *= "S" not in OFF
if "M" in OFF: G.Net.hippo = lambda s: None
N = F.Fast(G.small(seed=sd, try_=it)); E, V = N.c["ears"], N.c["eyes"]; q_ = np.random.default_rng(sd + 50); sym = q_.random((8, 40)) < .25; seq = q_.integers(8, size=(6, 6)); rep = np.flatnonzero(N.cls == G.REP); er = np.flatnonzero(np.isin(N.cls, (G.EP, G.EM)))
dp = N.depth[rep]; X = N.X[rep] / (N.c["W"] - 1); L_ = X < .375; Z = [("耳", L_ & (dp <= .5)), ("下", L_ & (dp > .5) & (dp <= 6)), ("中", L_ & (dp > 6) & (dp <= 11.5)), ("上", dp > 11.5), ("目側の中", ~L_ & (dp > .5) & (dp <= 11.5))]; SV = os.environ.get("SAVE"); keep = dict(x=N.X[rep], y=N.Y[rep], depth=dp, sym=sym, seq=seq)
b = lambda: N.bun.numpy(); snd = np.repeat(np.arange(N.N), N.deg.numpy())


class Play:
    def __init__(s, seed, mat): s.g = np.random.default_rng(seed); s.k = 0; s.ne = 0; s.mat = mat; s.w = 0
    def __call__(s):
        j = (s.k // 9) % 8
        if s.k % 72 == 0: s.w = s.g.integers(6)
        if s.k % 9 == 0: s.b = np.zeros(40) if j >= 6 else (s.g.random(40) < .25).astype(float) if s.mat == "rand" else sym[seq[s.w][j]].astype(float)
        if s.k >= s.ne: s.im = s.g.random(V) < .2; s.ne = s.k + s.g.integers(30, 140)
        s.lab = seq[s.w][j] if j < 6 else -1; s.k += 1; return torch.tensor(np.r_[2 + 58 * np.repeat(s.b, E // 40), 1 + 25 * s.im] * G.DT / 1000, dtype=torch.float32)


def sel(C, l):
    m = C.mean(0); v = C.var(0) + 1e-9; return sum((l == q).mean() * (C[l == q].mean(0) - m) ** 2 for q in range(8) if (l == q).any()) / v


def dec(C, l):
    """10分けの当て（平均の形との 向きの近さ。並びは かたまりで分ける）"""
    f = np.arange(len(l)) * 10 // len(l); ok = 0
    for k in range(10):
        a, t = f != k, f == k; m = C[a].mean(0); s_ = C[a].std(0) + .3; q = [i for i in range(8) if (l[a] == i).sum() > 1]; M = np.stack([((C[a][l[a] == i] - m) / s_).mean(0) for i in q]); M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
        ok += (np.array(q)[(((C[t] - m) / s_) @ M.T).argmax(1)] == l[t]).sum()
    return ok / len(l)


def test(tag):
    N.c["learn"] = 0; p = Play(999, "word"); R = []; L = []
    for _ in range(int(25 * st)): x = N.step(p()).numpy(); R.append(x[rep].copy()); L.append(p.lab)
    N.c["learn"] = 1; R, L = np.array(R), np.array(L); n = (len(L) - 9) // 9; lab = L[::9][:n]; k = lab >= 0; hz = R.mean(0) * st; best = None
    for sh in (0, 4):
        C = np.stack([R[i * 9 + sh:i * 9 + sh + 9].sum(0) for i in range(n)])[k]; l = lab[k]; s = sel(C, l) - np.mean([sel(C, np.random.default_rng(q).permutation(l)) for q in range(6)], 0); s[C.sum(0) < 5] = np.nan; T_ = int(float(tag)); keep[f"sel{sh}_{T_}"] = s.astype(np.float32); keep[f"tun{sh}_{T_}"] = np.stack([C[l == q].mean(0) if (l == q).any() else np.zeros(C.shape[1]) for q in range(8)]).astype(np.float32)
        o = [(np.nanmean(s[z]), dec(C[:, z].astype(float), l)) for _, z in Z]; best = o if best is None else [max(a, b_) if a[1] == b_[1] else (a if a[1] > b_[1] else b_) for a, b_ in zip(best, o)]
    keep[f"ras_{T_}"] = R[:int(9 * st)].astype(np.uint8); keep[f"lab_{T_}"] = L[:int(9 * st)]; keep[f"zone_{T_}"] = np.array(best)
    r = N.recv.numpy() >> 2; pt = N.recv.numpy() & 3; w = N.w.numpy(); m = (pt == 0) & (snd < N.ns); m &= np.isin(r, rep); d = N.depth[snd[m]] - N.depth[r[m]]; e_ = np.isin(N.cls[snd[m]], (G.EP, G.EM)); W = w[m]
    print(f"  {tag:>4}秒 " + "　".join(f"{n_} {a:.3f}/{c:.2f}" for (n_, _), (a, c) in zip(Z, best)) + f"　| 表現 {hz.mean():.2f}Hz 黙る {(hz < .1).mean() * 100:.0f}% 1歩の最大 {R.mean(1).max() * st:.0f} | 表現へ：下から {W[d < -.5].sum() / W.sum():.2f} 誤差から {W[e_].sum() / W.sum():.2f}", flush=True)


print(f"== 形 {sys.argv[1]}・乱数 {sd}・材料 {mat}・止めた学び {OFF or "なし"}・総量の上下の速さ {KH:.3g}倍（所ごとに 選り好み/当て。でたらめ 0/0.13）", flush=True); p = Play(sd + 7, mat); a = 0.; AT = [float(x) for x in os.environ.get("AT", "0,60,180,360,600,1200,2400").split(",")]; test(0) if 0 in AT else None
for c in [x for x in AT if 0 < x <= T]:
    for _ in range(int((c - a) * st)): N.step(p())
    a = c; test(c)
print(f"  （{time.time() - t0:.0f}秒で計算）", flush=True)
if SV: np.savez_compressed(SV, **keep)
