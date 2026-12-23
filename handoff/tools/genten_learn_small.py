"""genten_learn_small — 学びの式を 小さい網で先に回す（組み表_原点の形_案 §9-4、12-24。CPU）
  素子は 焼いた v8（genten_elem）。配線だけが学ぶ。網：耳のような入口（帯）→ 表現の体（時定数 4段）→ 誤差の体（来た・来ない）へ予測。抑え 2種は表現の体を止める
  見ること：① 次に来る音を見込めるようになるか（いつもの平均を言うだけの見込みに勝った割合）② 順をでたらめにすると外れるか ③ 音を抜くと「来ない」が撃つか ④ 暴走・黙りが起きないか
  比べること：予測の線の印を いつ付けるか  --mark spike（送り手が撃った瞬間。いまの届ける核の中で付く、ただ）／ late（撃った --late 周あとに もう一度訪ねる。値段がかかる）／ full（毎周 送り手の跡 × 外れ。値段の上で本番では無理、上限を見る）
  学びの式（【C】。印 ＝ 線ごと、受け手の体の中にある値だけを使う）
    予測の線（表現 → 誤差の体）：印 += 実際の跡 − 予測の跡（受け手の体の中の 2つ。誤差の体が撃つかどうかでなく 差そのもの。足りなければ強め 多すぎれば弱める）
    抑えの線：印 += 受け手の率 ÷ 目標 − 1（撃ちすぎたら強め・静かすぎたら弱める）
    重さ ← 重さ ＋ 速さ × 印 を 40歩で1回り。興奮も抑えも 0 以上
"""
import argparse, math, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import genten_elem as GE
torch.set_num_threads(1)
ap = argparse.ArgumentParser()
ap.add_argument("--npz", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/genten_elem_v8.npz"))
ap.add_argument("--mark", default="spike", choices=["spike", "late", "full", "none"])
ap.add_argument("--late", type=int, default=20)
ap.add_argument("--sec", type=float, default=60)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--eta", type=float, default=0.01)
ap.add_argument("--eta-inh", type=float, default=0.02)
ap.add_argument("--nsym", type=int, default=6)
ap.add_argument("--dur", type=float, default=100.0)
ap.add_argument("--NE", type=int, default=800)
ap.add_argument("--hist", default="")
A = ap.parse_args()
DT = 1.067
g = np.random.default_rng(A.seed)
NB, PB = 40, 20                                     # 帯 40 × 20本
NX, NE, NI, NC = NB * PB, A.NE, 100, 80            # 入口・表現・抑え（種類ごと）・誤差（来た／来ない ごと）
n = NE + 2 * NI + 2 * NC
E_, I1, I2, C1, C2 = slice(0, NE), slice(NE, NE + NI), slice(NE + NI, NE + 2 * NI), slice(NE + 2 * NI, NE + 2 * NI + NC), slice(NE + 2 * NI + NC, n)
ERR = slice(NE + 2 * NI, n)
kind = np.zeros(n, int); kind[I1] = 1; kind[I2] = 2
err = np.zeros(n, int); err[C1] = 1; err[C2] = 2
typ = GE.assign_types(kind, g.integers(0, 4, n), np.zeros(n, bool), err)
el = GE.Elements(A.npz, typ, "cpu", seed=A.seed, compile=False, form="block", layout="inter", seg=64, ports=4)

ln = lambda shape, cv=0.5: np.exp(g.normal(-0.5 * math.log(1 + cv * cv), math.sqrt(math.log(1 + cv * cv)), shape))
def wire(ns, nt, k, w):                              # 送り手 × 受け手。受け手ごとに 平均 k 本
    return ((g.random((ns, nt)) < k / ns) * ln((ns, nt)) * w).astype(np.float32)
# 入口 → 表現・抑え（口 0、止めておく）。入口 → 誤差の体：1つの帯だけを見る
Wx = np.zeros((NX, n), np.float32)
Wx[:, :NE + 2 * NI] = wire(NX, NE + 2 * NI, 40, 0.30)
band = np.concatenate([np.arange(NC) % NB, np.arange(NC) % NB])
for j in range(2 * NC):
    Wx[band[j] * PB:(band[j] + 1) * PB, NE + 2 * NI + j] = 0.25 * ln(PB, 0.3)
Wl = np.zeros((NE, NE + 2 * NI), np.float32)         # 表現 → 表現・抑え（口 0、この試しでは止めておく）
Wl[:, :NE] = wire(NE, NE, 80, 0.05); Wl[:, NE:] = wire(NE, 2 * NI, 80, 0.10); np.fill_diagonal(Wl[:, :NE], 0)
Wi = wire(2 * NI, NE, 60, 0.05)                      # 抑え → 表現（口 1・2、学ぶ）
Mi = Wi > 0
Wp = (g.random((NE, 2 * NC)) * 0.02).astype(np.float32)   # 表現 → 誤差の体（口 3、学ぶ）
TARGET = 3.3

sym = np.stack([np.isin(np.arange(NB), g.choice(NB, NB // 4, replace=False)) for _ in range(A.nsym)])
order = g.permutation(A.nsym)
CYC = int(round(A.dur / DT))

def stream(mode, T, rg):
    """周ごとの 音の番号（−1 ＝ 無音）。order：決まった順の繰り返し ／ rand：同じ音を でたらめな順 ／ omit：決まった順で 8回に1回 音を抜く"""
    k = T // CYC + 2
    s = order[np.arange(k) % A.nsym].copy()
    if mode == "rand":
        s = rg.integers(0, A.nsym, k)
    if mode == "omit":
        s[rg.random(k) < 0.125] = -1
    return np.repeat(s, CYC)[:T]

fired = np.zeros(n, bool)
rate = np.full(n, TARGET, np.float64); D_R = math.exp(-DT / 1000.0)
Tp, Ti = np.zeros_like(Wp), np.zeros_like(Wi)
pre = np.zeros(NE); D30 = math.exp(-DT / 30.0)
queue = []
cyc = 0
SPL = 40

def run(mode, sec, learn, rg, log=None):
    """返す：誤差の体の 実際・予測の跡（周 × 体）・撃ち（周 × 体）"""
    global cyc, fired, pre
    T = int(sec * 1000 / DT); s = stream(mode, T, rg)
    a_, p_, S = np.empty((T, 2 * NC), np.float32), np.empty((T, 2 * NC), np.float32), np.empty((T, n), bool)
    out = torch.zeros(n, dtype=torch.bool); inp = np.zeros((n, 4), np.float32)
    for t in range(T):
        hz = np.full(NB, 2.0)
        if s[t] >= 0:
            hz[sym[s[t]]] = 60.0
        x = np.nonzero(rg.random(NX) < np.repeat(hz, PB) * DT / 1000)[0]
        fe = np.nonzero(fired[:NE])[0]; fi = np.nonzero(fired[NE:NE + 2 * NI])[0]
        inp[:] = 0
        inp[:, 0] = Wx[x].sum(0); inp[:NE + 2 * NI, 0] += Wl[fe].sum(0)
        inp[:NE, 1] = Wi[fi[fi < NI]].sum(0); inp[:NE, 2] = Wi[fi[fi >= NI]].sum(0)
        inp[ERR, 3] = Wp[fe].sum(0)
        el.step(torch.from_numpy(inp).reshape(-1), torch.from_numpy(rg.random(n)), out)
        fired = out.numpy().copy()
        tk = el.trk.numpy(); a, p = tk[ERR, 0], tk[ERR, 6]
        a_[t], p_[t], S[t] = a, p, fired
        rate[:] = rate * D_R + fired * (1 - D_R) * 1000 / DT
        if learn:
            d = a - p
            if A.mark == "spike":
                Tp[fe] += d
            elif A.mark == "late":
                queue.append(fe)
                if len(queue) > A.late:
                    Tp[queue.pop(0)] += d
            elif A.mark == "full":
                pre = pre * D30; pre[fe] += 1 - D30
                Tp[:] += np.outer(pre, d)
            Ti[fi] += (rate[:NE] / TARGET - 1)
            cyc += 1
            if cyc % 10 == 0:                        # 1歩に 送り手の 1/40 ずつ
                k = (cyc // 10) % SPL
                Wp[k::SPL] = np.maximum(0, Wp[k::SPL] + A.eta * Tp[k::SPL]); Tp[k::SPL] = 0
                Wi[k::SPL] = np.clip(Wi[k::SPL] + A.eta_inh * 0.05 * Ti[k::SPL], 0, 2.0) * Mi[k::SPL]; Ti[k::SPL] = 0
        if log is not None and (t + 1) % int(5000 / DT) == 0:
            q = slice(t + 1 - int(5000 / DT), t + 1); log(t, a_[q], p_[q], S[q])
    return a_, p_, S, s

def win(a, p, base):
    """いつもの平均（base）を言うだけの見込みに勝った割合。1 ＝ 全部当たり・0 ＝ 平均と同じ・負 ＝ 平均より悪い"""
    return 1 - ((a - p) ** 2).sum() / ((a - base) ** 2).sum()
hz = lambda S, k: S[:, k].mean() * 1000 / DT
t0 = time.time()
print(f"小さい網：入口 {NX}・表現 {NE}・抑え {2 * NI}・誤差 {2 * NC} ／ 音 {A.nsym}種 × {A.dur:g}ms ／ 印 {A.mark}{A.late if A.mark == 'late' else ''} ／ 速さ {A.eta:g} ／ くじ {A.seed}", flush=True)
H = []
def log(t, a, p, S):
    H.append((t * DT / 1000, win(a, p, a.mean(0)), hz(S, E_), hz(S, I1), hz(S, I2), hz(S, C1), hz(S, C2), Wp.mean(), Wi[Mi].mean()))
run("order", A.sec, True, np.random.default_rng(100 + A.seed), log)
for h in H[:: max(1, len(H) // 6)] + [H[-1]]:
    print("  {:5.0f}秒 勝った割合 {:+.2f} ／ 率Hz 表現 {:.1f}・抑え {:.1f}・{:.1f}・来た {:.1f}・来ない {:.1f} ／ 重さ 予測 {:.4f}・抑え {:.3f}".format(*h), flush=True)
W_keep = Wp.copy()
res = {}
for m in ("order", "rand", "omit"):                  # 学びを止めて 同じ網で比べる
    a, p, S, s = run(m, 15, False, np.random.default_rng(200 + A.seed))
    base = a.mean(0)
    on = np.concatenate([[False], s[1:] != s[:-1]])      # 音の変わり目から 50ms まで（見込みが要る所。持続の所は 今の入力の写しでも当たる）
    ag = np.arange(len(on)) - np.maximum.accumulate(np.where(on, np.arange(len(on)), 0))      # 変わり目からの周
    o1, o2 = ag < 20 / DT, (ag >= 20 / DT) & (ag < 50 / DT)
    res[m] = (win(a, p, base), win(a[o1], p[o1], base), win(a[o2], p[o2], base), hz(S, C1), hz(S, C2), hz(S, E_), S[o1][:, C1].mean() * 1000 / DT)
    if m == "omit":
        off = s < 0; exp_ = np.repeat(order[np.arange(len(s) // CYC + 2) % A.nsym], CYC)[:len(s)]
        want = sym[exp_][:, band]                       # 抜けた音で 鳴るはずだった帯
        z = S[:, ERR]
        r = lambda c, w: z[off][:, c][want[off][:, c] == w].mean() * 1000 / DT
        c2 = slice(NC, 2 * NC)
        res["抜き"] = (r(c2, True), r(c2, False))
for m, nm in (("order", "決まった順"), ("rand", "でたらめな順"), ("omit", "ときどき抜く")):
    print("  学びを止めて {}：勝った割合 全体 {:+.2f}・変わり目 0〜20ms {:+.2f}・20〜50ms {:+.2f} ／ 率Hz 来た {:.1f}・来ない {:.1f}・表現 {:.1f} ／ 変わり目 0〜20ms の来た {:.1f}".format(nm, *res[m]), flush=True)
r_ = rate[:NE]
print(f"  抜けた音のあいだの「来ない」：鳴るはずだった帯 {res['抜き'][0]:.1f}Hz・ほかの帯 {res['抜き'][1]:.1f}Hz ／ 表現の体の率 10%〜90% {np.percentile(r_, 10):.1f}〜{np.percentile(r_, 90):.1f}Hz・0.1Hz 未満 {(r_ < 0.1).mean() * 100:.0f}% ／ {time.time() - t0:.0f}秒", flush=True)
print("RES", A.mark, A.late, A.seed, A.eta, *[f"{v:.4f}" for m in ("order", "rand", "omit") for v in res[m]], *[f"{v:.3f}" for v in res["抜き"]])
