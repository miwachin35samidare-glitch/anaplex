"""genten_carve_freeze — 掘れた形が消える元を分ける（12-24【み】21:17「いいよ」）
  同じ網を --cut 秒まで掘らせ、そこから枝分かれ：学ぶ線を 1種類ずつ止めて --more 秒 続ける。どの枝も 同じ音・同じ乱数で始める
  枝：all 止めない ／ none 全部止める ／ W 興奮の線の強さと付け替え ／ I 抑えの線 ／ rew 付け替えだけ ／ kap 総量の上下（恒常性）だけ
      slow3 など：興奮の線の学びを 1/3 の速さで 3倍の時間（速さのせいか・向きのせいかを分ける）
      low 下の体（耳が直に入る所）が受ける興奮の線だけ ／ up 上の体が受ける興奮の線だけ
  予測の線は 表現の体へ何も返していない（誤差の体 → 表現 の線がまだ無い）ので 元になり得ず、枝に入れない
  ほかの引数は genten_carve.py と同じ。例：--teach 1 --earS 0.12 --pfrom up --plag 9 --even 1 --split 1 --uplow 1
"""
import argparse, copy, json, os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
p = argparse.ArgumentParser(add_help=False); p.add_argument("--cut", type=float, default=180); p.add_argument("--more", type=float, default=180); p.add_argument("--arms", default="all,none,W,I,rew,kap,low,up"); p.add_argument("--out", default="")
F, rest = p.parse_known_args(); sys.argv = [sys.argv[0]] + rest
import genten_carve as C
z, K, n, nR = C.z, C.K, C.n, C.nR; EX = np.r_[0:nR, n:n + C.NX]
sc = [f for f, t in C.S._fields_ if isinstance(getattr(z, f), (int, float))]
def snap(): return {k: v.copy() for k, v in K.items()}, {f: getattr(z, f) for f in sc}
def back(s):
    for k, v in s[0].items(): K[k][...] = v
    for f, v in s[1].items(): setattr(z, f, v)
def learn(B, cols=None):
    """cols：この体が受ける興奮の線は 40歩ごとの更新のあと 元へ戻す（＝止める）"""
    if cols is None: return C.go(B, True)
    W0, M0, S0 = K["W"][:, cols][EX], K["M"][:, cols][EX], K["Sum"][cols].copy(); ix = np.ix_(EX, cols); t = 0
    while t < len(B):
        q = min(400 - z.cyc % 400, len(B) - t); C.go(B[t:t + q], True); t += q
        if z.cyc % 400 == 0: K["W"][ix] = W0; K["M"][ix] = M0; K["Sum"][cols] = S0
t0 = time.time(); rg = np.random.default_rng(100 + C.A.seed); res = []
C.go(C.bands(C.words(3, rg)[2], rg), True)
def rec(arm, t):
    r = C.test(); res.append([arm, t, {k: float(v) for k, v in r.items() if k[0] != "_"}, r["_tell"].tolist()])
    print(f"乱{C.A.seed} {arm:5s} {t:4.0f}秒 上：撃ち分け {r['上 撃ち分ける体']:3d}・選り好み {r['上 選り好み']:.2f}・{r['上Hz']:.2f}Hz・黙り {r['上 黙り%']:.0f}% ／ 下：撃ち分け {r['撃ち分ける体'] - r['上 撃ち分ける体']:3d} ／ 全体 {r['表現Hz']:.2f}Hz・抑え {r['抑えHz']:.2f}Hz・言い分け {r['言い分け']:.2f} （{time.time() - t0:.0f}秒）", flush=True)
C.go(C.bands(C.words(F.cut / 2, rg)[2], rg), True); rec("共通", F.cut / 2); C.go(C.bands(C.words(F.cut / 2, rg)[2], rg), True); rec("共通", F.cut)
s0, g0 = snap(), copy.deepcopy(rg); upc = np.nonzero(C.ly == 0)[0]; loc = np.nonzero(C.ly > 0)[0]
for arm in F.arms.split(","):
    back(s0); rg = copy.deepcopy(g0)
    if arm == "none": z.learnW = z.learnI = z.learnP = 0
    if arm == "W": z.learnW = 0
    if arm == "I": z.learnI = 0
    if arm == "rew": z.rewire = 0
    if arm == "kap": z.kap = 0
    m = 1.
    if arm.startswith("slow"): m = float(arm[4:]); z.etaW = C.A.etaW / m                # 興奮の線の速さを 1/m に・続ける時間は m 倍（学びの量は同じ）
    for h in (1, 2): learn(C.bands(C.words(F.more * m / 2, rg)[2], rg), {"low": loc, "up": upc}.get(arm)); rec(arm, F.cut + h * F.more * m / 2)
if F.out: json.dump(res, open(F.out, "w"), ensure_ascii=False)
