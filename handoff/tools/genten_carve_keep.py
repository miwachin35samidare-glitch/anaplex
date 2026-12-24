"""genten_carve_keep — 掘れた形が本当に消えるのかを、線引きの無い測り方で見る（12-24【み】23:13「やってみて」の続き）
  60秒ごとに 学びを止めて 120秒ぶん測る：
    数え：前の音で撃ち分ける体（今までの物差し。偏り 0.5 超・t 5 超の線引き）
    読み：まん中の音 B の後ろ半分の撃ちから 前の音（A か D か）を当てる割合。奇数番の試しで重みを決め 偶数番で採点（でたらめ 0.5）
    偏りの相関：体ごとの偏り (A のあと − D のあと) ÷ (和 ＋ 1Hz) が 60秒前・180秒の時と どれだけ同じか
    選り好みの相関：音5つへの撃ち方が 60秒前・180秒の時と どれだけ同じか（体ごとの相関の中央値）
  もう1つ：同じ網を 学びを止めたまま もう1回測ったときの 数え と 相関（物差しそのものの揺れ）
"""
import json, os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import genten_carve as C
K, n, nR = C.K, C.n, C.nR; low = C.ly[:nR] > 0; U, L = np.nonzero(~low)[0], np.nonzero(low)[0]; rg = np.random.default_rng(100 + C.A.seed)
def meas(seed=900):
    r = C.test(120, seed); h, w = r["_x"]; a, b = h[w == 0].mean(0), h[w == 1].mean(0); o = {"m": r["_m"], "d": (a - b) / (a + b + 1), "tell": r["_tell"], "hz": float(r["上Hz"]), "ih": float(r["抑えHz"]), "say": float(r["言い分け"])}
    for nm, ix in (("U", U), ("L", L)):
        x = h[:, ix]; tr, te = np.arange(len(x)) % 2 == 1, np.arange(len(x)) % 2 == 0; m0, m1 = x[tr & (w == 0)].mean(0), x[tr & (w == 1)].mean(0); v = .5 * (x[tr & (w == 0)].var(0) + x[tr & (w == 1)].var(0)) + 1; g = (m0 - m1) / v
        o["read" + nm] = float((((x[te] - .5 * (m0 + m1)) @ g > 0) == (w[te] == 0)).mean()); o["n" + nm] = int(np.isin(r["_tell"], ix).sum())
    return o
def cor(p, q, ix):
    ok = [i for i in ix if p["m"][:, i].max() > .5 and q["m"][:, i].max() > .5 and p["m"][:, i].std() > 0 and q["m"][:, i].std() > 0]
    return float(np.median([np.corrcoef(p["m"][:, i], q["m"][:, i])[0, 1] for i in ok])) if len(ok) > 5 else float("nan"), float(np.corrcoef(p["d"][ix], q["d"][ix])[0, 1])
go = lambda sec: C.go(C.bands(C.words(sec, rg)[2], rg), True); go(3); R = {0: meas()}; again = {}; out = []
hy = json.loads([l for l in open(C.A.hfrom) if l.startswith("JSON")][0][5:])["h"] if C.A.hfrom else None      # 一様に弱めた対照：前に回した --hold 2 の 90秒ごとの値を 時刻で合わせて使う
for t in range(60, int(C.A.sec) + 1, 60):
    if hy: C.z.hconst = float(np.interp(t - 30, np.arange(8) * 90 + 45, hy[1:9]))
    go(60); R[t] = meas(); again[t] = meas(901) if t in (180, 360, 720) else None
for t in R:
    a = R[t]; o = [t, a["nU"], a["nL"], a["readU"], a["readL"], a["hz"], a["ih"], a["say"]]
    for ix in (U, L): o += [*(cor(a, R[t - 60], ix) if t else (np.nan,) * 2), *(cor(a, R[180], ix) if t >= 180 else (np.nan,) * 2)]
    out.append(o); f = lambda v: f"{v:.2f}"
    print(f"乱{C.A.seed} {t:3d}秒｜数え 上 {a['nU']:3d} 下 {a['nL']:3d}｜読み 上 {f(a['readU'])} 下 {f(a['readL'])}｜上 選り好み 前 {f(o[8])} 180 {f(o[10])}・偏り 前 {f(o[9])} 180 {f(o[11])}｜下 選り好み 前 {f(o[12])} 180 {f(o[14])}・偏り 前 {f(o[13])} 180 {f(o[15])}｜{a['hz']:.1f}Hz｜言い分け {f(a['say'])}", flush=True)
    if again.get(t): b = again[t]; c = cor(a, b, U); print(f"乱{C.A.seed} {t:3d}秒 同じ網をもう1回｜数え 上 {b['nU']:3d} 下 {b['nL']:3d}｜読み 上 {f(b['readU'])} 下 {f(b['readL'])}｜上 選り好み {f(c[0])}・偏り {f(c[1])}", flush=True)
print("JSON", json.dumps(out))
