"""genten_carve_swap — 掘れた形が消えるとき 何が変わったかを 部品を戻して分ける（12-24【み】23:13「やってみて」の続き）
  180秒の網と 360秒の網を取っておき、360秒の網へ 180秒の部品を 1つずつ戻して（学びは止めて）前の音で撃ち分ける体を数え直す。逆向き（180秒の網へ 360秒の部品）もする
  30秒ごとに：同じ体が同じ音を選び続けているか（音5つの撃ち方の相関）・撃ち分ける体の入れ替わり・太い線が太いままか
  引数は genten_carve.py と同じ
"""
import json, os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import genten_carve as C
z, K, n, nR, r2 = C.z, C.K, C.n, C.nR, C.r2; EX = np.r_[0:nR, n:n + C.NX]; EAR = np.r_[n:n + C.NX]; low = C.ly > 0; rg = np.random.default_rng(100 + C.A.seed)
keys = ("W", "M", "Sum", "P", "MP", "rate", "yf", "amean", "srate", "cur", "trk", "tv", "tth", "tref", "fired")
snap = lambda: {k: K[k].copy() for k in keys}
def load(s):
    for k in keys: K[k][...] = s[k]
def T(): r = C.test(120); return r, r["_tell"], r["_m"]
go = lambda sec: C.go(C.bands(C.words(sec, rg)[2], rg), True)
go(3); S = {}; R = {}; up = np.nonzero(~low[:nR])[0]
for t in range(30, 361, 30):
    go(30); s = snap(); r, tell, m = T(); load(s)
    S[t], R[t] = s, (tell, m, float(r["抑えHz"]), float(r["上Hz"]), float(r["言い分け"]))
pc = lambda a, b, ix: float(np.median([np.corrcoef(a[:, i], b[:, i])[0, 1] for i in ix if a[:, i].max() > .5 and b[:, i].max() > .5 and a[:, i].std() > 0 and b[:, i].std() > 0]))
print(f"乱{C.A.seed}  秒｜上 撃ち分け・下 撃ち分け｜30秒前と同じ撃ち分ける体｜選り好みの相関（30秒前）上・下｜180秒と 上・下｜太い線（平均の2倍超）が 30秒後も太い割合｜抑えHz｜上Hz")
def fat(s): W = s["W"][EX][:, :nR]; mw = s["Sum"][:nR] / (s["M"][EX][:, :nR].sum(0) + 1); return W > 2 * mw
for t in range(30, 361, 30):
    te, m, ih, uh, _ = R[t]; o = R.get(t - 30); lo = np.nonzero(low[:nR])[0]
    print(f"乱{C.A.seed} {t:4d}｜{np.isin(te, up).sum():3d} {np.isin(te, lo).sum():3d}｜" + (f"{len(np.intersect1d(te, o[0])):3d}｜{pc(m, o[1], up):.2f} {pc(m, o[1], lo):.2f}｜{pc(m, R[180][1], up) if t >= 180 else 0:.2f} {pc(m, R[180][1], lo) if t >= 180 else 0:.2f}｜{(fat(S[t]) & fat(S[t - 30])).sum() / fat(S[t - 30]).sum():.2f}" if o else "－｜－｜－｜－") + f"｜{ih:.1f}｜{uh:.1f}", flush=True)
A, B = S[180], S[360]
def swap(base, src, what):
    s = {k: v.copy() for k, v in base.items()}; lo_c, up_c = np.nonzero(low)[0], np.nonzero(~low)[0]
    def cp(rows, cols):
        ix = np.ix_(rows, cols)
        for k in ("W", "M"): s[k][ix] = src[k][ix]
    if what == "興奮の線 全部": cp(EX, np.arange(n))
    if what == "興奮 耳から": cp(EAR, np.arange(n))
    if what == "興奮 下の体へ": cp(EX, lo_c)
    if what == "興奮 上の体へ": cp(EX, up_c)
    if what == "興奮 → 表現だけ": cp(EX, np.arange(nR))
    if what == "興奮 → 抑えの体だけ": cp(EX, np.arange(nR, r2))
    if what == "抑え → 表現": cp(np.arange(nR, r2), np.arange(nR))
    if what == "興奮 → 表現 ＋ 抑え → 表現": cp(np.r_[EX, nR:r2], np.arange(nR))
    if what == "線 全部": cp(np.arange(n + C.NX), np.arange(n))
    if what in ("興奮 太い線だけ", "興奮 細い線だけ"):
        mw = src["Sum"] / (src["M"][EX].sum(0) + 1); f = src["W"][EX] > 2 * mw; f = f if what == "興奮 太い線だけ" else (~f & (src["M"][EX] > 0))
        W, M = s["W"][EX], s["M"][EX]; W[f] = src["W"][EX][f]; M[f] = 1; s["W"][EX] = W; s["M"][EX] = M
    return s
res = {}
for nm, base, src in (("360秒の網へ 180秒の部品を戻す", B, A), ("180秒の網へ 360秒の部品を入れる", A, B)):
    for w in ("何もしない", "線 全部", "興奮の線 全部", "興奮 → 表現だけ", "興奮 → 抑えの体だけ", "抑え → 表現", "興奮 → 表現 ＋ 抑え → 表現", "興奮 下の体へ", "興奮 上の体へ", "興奮 耳から", "興奮 太い線だけ", "興奮 細い線だけ"):
        load(swap(base, src, w)); C.go(C.bands(C.words(5, rg)[2], rg), False); r, te, m = T(); a = int(np.isin(te, up).sum()); res[nm + "・" + w] = [a, len(te) - a, float(r["表現Hz"])]
        print(f"乱{C.A.seed} {nm}・{w}｜上 {a}・下 {len(te) - a}｜{r['表現Hz']:.1f}Hz", flush=True)
print("JSON", json.dumps(res, ensure_ascii=False))
