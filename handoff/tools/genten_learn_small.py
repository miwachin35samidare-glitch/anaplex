"""genten_learn_small — 学びの式を 小さい網で先に回す（組み表_原点の形_案 §9-4、12-24。CPU）
  素子は 焼いた v8（genten_elem）。配線だけが学ぶ。網：耳のような入口（帯）→ 表現の体（時定数 4段）→ 誤差の体（来た・来ない）へ予測。抑え 2種は表現の体を止める
  見ること：① 次に来る音を見込めるようになるか（いつもの平均を言うだけの見込みに勝った割合）② 順をでたらめにすると外れるか ③ 音を抜くと「来ない」が撃つか ④ 暴走・黙りが起きないか
  比べること：予測の線の印を いつ付けるか  --mark spike（送り手が撃った瞬間。いまの届ける核の中で付く、ただ）／ late（撃った --late 周あとに もう一度訪ねる。値段がかかる）／ full（毎周 送り手の跡 × 外れ。値段の上で本番では無理、上限を見る）
  学びの式（【C】。印 ＝ 線ごと、受け手の体の中にある値だけを使う）
    予測の線（表現 → 誤差の体）：印 += 実際の跡 − 予測の跡（受け手の体の中の 2つ。誤差の体が撃つかどうかでなく 差そのもの。足りなければ強め 多すぎれば弱める）
    抑えの線：印 += 受け手の率 ÷ 目標 − 1（撃ちすぎたら強め・静かすぎたら弱める）
    表現 → 表現 の線（--lat）：印 += 控え × (受け手のいまの撃ち具合 ÷ 受け手の普段 − 重さ ÷ 元の重さ)。控え ＝ min(1, 普段 ÷ 目標)
      ⇒ 重さは「送り手が撃ったとき 受け手が普段の何倍撃っているか」へ寄る（伸び続けない・撃たない受け手では何も動かない）
      spike：送り手が撃った瞬間に付ける ＝ 受け手が先の組を強める（人の切片 Verhoog 2013 と同じ向き）／ late：--late 周あとに付ける ＝ 送り手が先の組を強める【人と違う】
    重さ ← 重さ ＋ 速さ × 印 を 40歩で1回り。興奮も抑えも 0 以上
  【人と違う】予測の線を 送り手が撃った 40周あとに強める（人の切片では 送り手が先なら弱まる、Verhoog 2013）
  【人では未確認】予測の線を 撃ちでなく「実際 − 予測」の差で動かす・抑えの線を 受け手の率で動かす・来た／来ない の体
  --task words：まん中が同じ 2つの言葉（0-1-2 と 3-1-4）。1 のあとを 前の音で言い分けられるか（統語の手前の物差し）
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
ap.add_argument("--hist", default="")              # words：学んだあとの撃ちを npz に残す（学び用 240秒 ＋ 抜きのある 60秒）
ap.add_argument("--task", default="order", choices=["order", "words"])
ap.add_argument("--lat", default="fixed", choices=["fixed", "spike", "late"])
ap.add_argument("--inp", default="fixed", choices=["fixed", "spike"])   # 入口 → 表現 の線も 同じ式で学ぶか
ap.add_argument("--wl", type=float, default=0.05)     # 表現 → 表現 の1本の重さの平均。0.05 だと 表現どうしから来る入力は 撃つのに要る量の約7%しかない（本番の網は大半が一枚の中から来る）
ap.add_argument("--wei", type=float, default=0.10)    # 表現 → 抑え の1本の平均（80本）
ap.add_argument("--wxi", type=float, default=0.30)    # 入口 → 抑え の1本の平均（40本）
ap.add_argument("--wi0", type=float, default=0.05)    # 抑え → 表現 の始めの重さの平均（60本）
ap.add_argument("--wi-max", type=float, default=2.0)
ap.add_argument("--probe", action="store_true")       # 始めの重さが止まるかだけを見て終わる（1秒ごとの率・そろい）
ap.add_argument("--hist-sec", type=float, default=240)
ap.add_argument("--eta-lat", type=float, default=0.02)
A = ap.parse_args()
if A.task == "words":
    A.nsym = 5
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
Wx[:, NE:NE + 2 * NI] *= A.wxi / 0.30
band = np.concatenate([np.arange(NC) % NB, np.arange(NC) % NB])
for j in range(2 * NC):
    Wx[band[j] * PB:(band[j] + 1) * PB, NE + 2 * NI + j] = 0.25 * ln(PB, 0.3)
Wl = np.zeros((NE, NE + 2 * NI), np.float32)         # 表現 → 表現・抑え（口 0、この試しでは止めておく）
Wl[:, :NE] = wire(NE, NE, 80, A.wl); Wl[:, NE:] = wire(NE, 2 * NI, 80, A.wei); np.fill_diagonal(Wl[:, :NE], 0)
Wi = wire(2 * NI, NE, 60, A.wi0)                      # 抑え → 表現（口 1・2、学ぶ）
Mi = Wi > 0
Wp = (g.random((NE, 2 * NC)) * 0.02).astype(np.float32)   # 表現 → 誤差の体（口 3、学ぶ）
TARGET = 3.3
# 線の表（00 §4 の点検 6、12-24）：誰が相手を選んだか・重さが学ぶか・付け替わるか。固めた線がある試しから「仕組みが足りない」と言わない
WIRES = [("入口 → 表現", "くじ", A.inp != "fixed", False), ("入口 → 抑え", "くじ", False, False), ("入口 → 誤差の体", "手（1体に1つの帯）", False, False),
         ("表現 → 表現", "くじ", A.lat != "fixed", False), ("表現 → 抑え", "くじ", False, False), ("抑え → 表現", "くじ", True, False), ("表現 → 誤差の体", "全部つなぐ", A.mark != "none", False)]
HELD = [w[0] for w in WIRES if not w[2] or (not w[3] and w[1] != "全部つなぐ")]
import atexit
atexit.register(lambda: HELD and print(f"⚠️ 掘られない線がある（{'・'.join(HELD)}）⇒ この結果から「仕組みが足りない」と言わない", flush=True))
print("線の表：" + " ／ ".join(f"{a} 相手 {b}・重さ {'学ぶ' if c else '固定'}・付け替え {'あり' if d else 'なし'}" for a, b, c, d in WIRES), flush=True)

sym = np.stack([np.isin(np.arange(NB), g.choice(NB, NB // 4, replace=False)) for _ in range(A.nsym)])
order = g.permutation(A.nsym)
CYC = int(round(A.dur / DT))

WORDS = [[0, 1, 2], [3, 1, 4]]
def stream_words(mode, T, rg):
    """言葉を でたらめな順に。間に 1つ無音。omit：3つ目を 4回に1回 抜く。返す：音・来るはずの音（3つ目だけ、ほかは −1）・取り違えの音"""
    k = T // (4 * CYC) + 2; w = rg.integers(0, 2, k)
    s = np.array([WORDS[i] + [-1] for i in w]); e = np.full_like(s, -1); e[:, 2] = s[:, 2]
    o = np.full_like(s, -1); o[:, 2] = np.array([WORDS[1 - i][2] for i in w])
    if mode == "omit":
        s[rg.random(k) < 0.25, 2] = -1
    return tuple(np.repeat(x.reshape(-1), CYC)[:T] for x in (s, e, o))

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
queue, queue_l = [], []
Wl0, Ml = Wl[:, :NE].copy(), Wl[:, :NE] > 0; Tl = np.zeros((NE, NE), np.float32)
Wx0, Mx = Wx[:, :NE].copy(), Wx[:, :NE] > 0; Tx = np.zeros((NX, NE), np.float32)
iWl0, iWx0 = 1 / np.where(Ml, Wl0, 1), 1 / np.where(Mx, Wx0, 1)
yf = np.zeros(NE)                                       # 受け手のいまの撃ち具合（30ms、Hz）
cyc = 0
SPL = 40

def run(mode, sec, learn, rg, log=None):
    """返す：誤差の体の 実際・予測の跡（周 × 体）・撃ち（周 × 体）"""
    global cyc, fired, pre
    T = int(sec * 1000 / DT)
    if A.task == "words":
        s, e_, o_ = stream_words(mode, T, rg)
    else:
        s = stream(mode, T, rg)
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
            yf[:] = yf * D30 + fired[:NE] * (1 - D30) * 1000 / DT
            if A.lat != "fixed" or A.inp != "fixed":
                rel = yf / np.maximum(rate[:NE], 0.1); hold = np.minimum(1, rate[:NE] / TARGET)
                if A.lat != "fixed":
                    if A.lat == "late":
                        queue_l.append(fe); fl = queue_l.pop(0) if len(queue_l) > A.late else fe[:0]
                    else:
                        fl = fe
                    Tl[fl] += (hold * (rel - Wl[fl, :NE] * iWl0[fl])).astype(np.float32)
                if A.inp != "fixed":
                    Tx[x] += (hold * (rel - Wx[x, :NE] * iWx0[x])).astype(np.float32)
            cyc += 1
            if cyc % 10 == 0:                        # 1歩に 送り手の 1/40 ずつ
                k = (cyc // 10) % SPL
                Wp[k::SPL] = np.maximum(0, Wp[k::SPL] + A.eta * Tp[k::SPL]); Tp[k::SPL] = 0
                Wi[k::SPL] = np.clip(Wi[k::SPL] + A.eta_inh * 0.05 * Ti[k::SPL], 0, A.wi_max) * Mi[k::SPL]; Ti[k::SPL] = 0
                if A.lat != "fixed":
                    Wl[k::SPL, :NE] = np.maximum(0, Wl[k::SPL, :NE] + A.eta_lat * Wl0[k::SPL] * Tl[k::SPL]); Tl[k::SPL] = 0
                if A.inp != "fixed":
                    Wx[k::SPL, :NE] = np.maximum(0, Wx[k::SPL, :NE] + 0.1 * A.eta_lat * Wx0[k::SPL] * Tx[k::SPL]); Tx[k::SPL] = 0
        if log is not None and (t + 1) % int(5000 / DT) == 0:
            q = slice(t + 1 - int(5000 / DT), t + 1); log(t, a_[q], p_[q], S[q])
    return (a_, p_, S, (s, e_, o_)) if A.task == "words" else (a_, p_, S, s)

def win(a, p, base):
    """いつもの平均（base）を言うだけの見込みに勝った割合。1 ＝ 全部当たり・0 ＝ 平均と同じ・負 ＝ 平均より悪い"""
    return 1 - ((a - p) ** 2).sum() / ((a - base) ** 2).sum()
hz = lambda S, k: S[:, k].mean() * 1000 / DT
t0 = time.time()
print(f"小さい網：入口 {NX}・表現 {NE}・抑え {2 * NI}・誤差 {2 * NC} ／ 音 {A.nsym}種 × {A.dur:g}ms ／ 印 {A.mark}{A.late if A.mark == 'late' else ''} ／ 表現どうし {A.lat}・入口 {A.inp}・課題 {A.task} ／ 速さ {A.eta:g} ／ くじ {A.seed}", flush=True)
if A.probe:
    def sync(S):                                        # そろい：5周ごとの 全体の率の ばらつき ÷ 独立に撃ったときのばらつき（1 ＝ ばらばら）
        q = S[:, E_][: len(S) // 5 * 5].reshape(-1, 5, NE).sum((1, 2)); return q.std() / math.sqrt(max(q.mean(), 1e-9))
    o_ = []
    for k in range(int(A.sec)):
        a, p, S, _ = run("order", 1, True, np.random.default_rng(100 + A.seed + k))
        o_.append((hz(S, E_), hz(S, I1), hz(S, I2), sync(S), Wi[Mi].mean()))
        if o_[-1][0] > 150:
            break
    f = lambda q: " ".join(f"{x:.1f}" for x in q)
    r_ = rate[:NE]
    print(f"PROBE wl {A.wl} wei {A.wei} wxi {A.wxi} wi0 {A.wi0} s{A.seed} ⇒ {'✗ 暴走' if o_[-1][0] > 150 else '○'} {len(o_)}秒 ／ 表現Hz 1秒目 {o_[0][0]:.1f} 3秒目 {o_[min(2, len(o_) - 1)][0]:.1f} 終わり {o_[-1][0]:.1f}（10〜90% {np.percentile(r_, 10):.1f}〜{np.percentile(r_, 90):.1f}・0.1Hz未満 {(r_ < .1).mean() * 100:.0f}%） ／ 抑え {o_[-1][1]:.0f}・{o_[-1][2]:.0f} ／ そろい {o_[0][3]:.1f}→{o_[-1][3]:.1f} ／ 抑えの重さ {o_[-1][4]:.2f}", flush=True)
    sys.exit(0)
H = []
def log(t, a, p, S):
    H.append((t * DT / 1000, win(a, p, a.mean(0)), hz(S, E_), hz(S, I1), hz(S, I2), hz(S, C1), hz(S, C2), Wp.mean(), Wi[Mi].mean()))
run("order", A.sec, True, np.random.default_rng(100 + A.seed), log)
for h in H[:: max(1, len(H) // 6)] + [H[-1]]:
    print("  {:5.0f}秒 勝った割合 {:+.2f} ／ 率Hz 表現 {:.1f}・抑え {:.1f}・{:.1f}・来た {:.1f}・来ない {:.1f} ／ 重さ 予測 {:.4f}・抑え {:.3f}".format(*h), flush=True)
if A.task == "words":
    a, p, S, (s, e, o) = run("omit", 20 if A.hist else 40, False, np.random.default_rng(200 + A.seed))
    ce, co = np.where(e[:, None] >= 0, sym[e][:, band[:NC]], False), np.where(o[:, None] >= 0, sym[o][:, band[:NC]], False)
    only_e, only_o = ce & ~co, co & ~ce                 # 来るはずの音だけの帯・取り違えの音だけの帯
    ag = np.arange(len(e)) % CYC
    pr = p[:, :NC]                                       # 来た の体の 予測の跡
    third = e >= 0
    def sel(m, X):
        x, y = X[m][only_e[m]].mean(), X[m][only_o[m]].mean()
        return x, y
    early = third & (ag >= 15 / DT) & (ag < 50 / DT)
    absent = third & (s < 0)
    p1, p2 = sel(early & absent, pr)                     # 3つ目が抜けた所の 変わり目 15〜50ms：音は来ていないので 見込みだけが見える
    z1, z2 = sel(absent, S[:, C2].astype(np.float32) * 1000 / DT)
    w3 = win(a[early & ~absent], p[early & ~absent], a.mean(0))
    r_ = rate[:NE]
    print(f"  抜けた 3つ目（変わり目 15〜50ms）の予測の跡：正しい続き {p1:.3f}・取り違え {p2:.3f} ⇒ 言い分け {(p1 - p2) / (p1 + p2):+.2f}", flush=True)
    print(f"  抜けた 3つ目の「来ない」：正しい続きの帯 {z1:.1f}Hz・取り違えの帯 {z2:.1f}Hz ⇒ 言い分け {(z1 - z2) / max(1e-9, z1 + z2):+.2f} ／ 鳴った 3つ目の勝った割合 {w3:+.2f}", flush=True)
    lw = Wl[:, :NE][Ml] / Wl0[Ml]
    print(f"  表現 → 表現 の重さ（元の何倍）：10% {np.percentile(lw, 10):.2f}・中央 {np.median(lw):.2f}・90% {np.percentile(lw, 90):.2f}・最大 {lw.max():.1f} ／ 表現の率 10%〜90% {np.percentile(r_, 10):.1f}〜{np.percentile(r_, 90):.1f}Hz・最大 {r_.max():.0f}・0.1Hz 未満 {(r_ < 0.1).mean() * 100:.0f}% ／ {time.time() - t0:.0f}秒", flush=True)
    if A.hist:                                           # 予測の線は表現の体へ戻らないので、撃ちを1度録れば 予測の学びだけを別に何通りも試せる（genten_pred_replay）
        out = {}
        for nm, m_, sec_, sd_ in (("train", "order", A.hist_sec, 300), ("omit", "omit", 60, 400)):
            a, p, S, (s, e, o) = run(m_, sec_, False, np.random.default_rng(sd_ + A.seed))
            out |= {f"{nm}_S": np.packbits(S[:, :NE + 2 * NI], axis=1), f"{nm}_a": a[:, :NB].astype(np.float32), f"{nm}_s": s.astype(np.int8), f"{nm}_e": e.astype(np.int8), f"{nm}_o": o.astype(np.int8)}
        np.savez(A.hist, **out, sym=sym, typ=typ[:NE], cyc=CYC, NE=NE, NI=NI)
    print("RESW", A.lat, A.inp, A.seed, f"{(p1 - p2) / (p1 + p2):.4f} {(z1 - z2) / max(1e-9, z1 + z2):.4f} {w3:.4f} {hz(S, E_):.2f} {lw.max():.2f} {np.percentile(lw, 90):.2f} {z1:.2f} {z2:.2f}")
    sys.exit(0)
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
