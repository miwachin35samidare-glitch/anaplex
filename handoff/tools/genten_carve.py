"""genten_carve — 線を掘らせる小さい一枚（組み表_原点の形_案 §1 の 8・§9-4・4b、12-24。CPU、中身は genten_carve.c）
  手で決めるのは：耳をどこへ差すか（音の高さの順。人と同じ 高・低・高 の鏡写し 2枚 --maps 2）・口の向き（実際は口0・予測は口3）・抑えは表現の体を止める まで。
  どの体が何を見るかは決めない：線の相手は 近い所と遠い所から くじで始め、全部の線が 重さを学び、弱い線は付け替わる
  学びの式【C】（受け手の体の中にある値だけを使う）
    興奮の線（耳・表現 → 表現・抑え・誤差の体の口0）：印 += 送り手の珍しさ × (受け手のいまの撃ち具合 ÷ 普段 − 1)。誤差の体は 撃ちでなく 実際の跡で。
      40歩ごとに 重さ += 速さ × 印、そのあと 受け手ごとの総量を元へ戻す（取り合い）⇒ 伸び続けない
    予測の線（表現 → 誤差の体の口3）：40周あとに 実際 − 予測【人と違う】（genten_learn_small と同じ）
    抑えの線：受け手の率 ÷ 目標 − 1
    恒常性：受け手の率が目標より低ければ 受ける総量を少しずつ増やし、高ければ減らす（始めの 1/4〜--sumx 倍）
    付け替え：総量の平均の --prune 倍より弱い線を くじで切り、同じ受け手へ 別の送り手から1本生やす（本数は一定）
  【人と違う】予測の線を40周あとに強める ／【人では未確認】差で学ぶ・来た／来ない の体 ／ 人は未調べ：総量一定の取り合い
  --pfrom up/low/all：予測の線を どこの体から引くか（上＝耳の線が直に入らない所）・--plag 周：予測の線が着くまでの遅れ
  --teach 1：素子を 焼く前の手本の式に替える（暴走が素子の焼きのせいかを分ける）
  --split 0 同じ総量・1 耳だけ別枠・2 近くと外を別枠 ・ --even 1：どの体も3分の1を外（耳・2σ より遠い体）から【人は未調べ】
  --uplow 0〜1：元を分ける対照だけ（上の体を名指しして 下からの割合を決める。形の案には使わない）
  --check N は 焼いた素子で回す（--teach 1 と一緒だと 手本の式と焼いた素子を比べることになり 食い違って当たり前）
  --hold 線1本ずつの落ち着き【人では未確認】：0 なし・1 平均より太い線は 太さの倍率だけ書き換わりにくい・2 太いままでいた時間（(太さ÷平均−1) の積み上げ ÷ --htau 秒）だけ書き換わりにくい・3 全部の線を一様に --hconst（同じ量だけ弱めた対照。--hfrom で前の回の値を使う）
  --gate 0 いつも同じ強さで学ぶ・1 興奮の線の印に「近くの誤差の体の撃ち ÷ --gref」を掛ける（外れたときだけ強く学ぶ）・2 全部の誤差の体の平均で（組み表 §3-3 の信号②の道）・3 一定 --gconst（同じ量だけ弱めた対照）【人では未確認：線の学びが予測誤差で決まるか】
  --eye 0 目なし・1 目の入口はあるが 何も映さない・2 音と関わりのない 動く絵・3 音ごとの口の形（音と同時）・4 口の形 ＋ 背景に動く絵。目は一枚の 耳と反対の端に差す。測るときは いつも目に何も映さない（音だけで言い分けられるか）
  --extra N：学ぶ間の言葉の半分を 別の音 3つずつの言葉 N 個に替える（音の中身を増やす。測るのは同じ2つの言葉）
  --learn none/i/p/all：学ぶ線を選ぶ対照 ・ --rewire 0/1 ・ --control 1：帯ごとの鳴る量は同じで 並びと組み合わせを壊した音で学ばせる対照
"""
import argparse, ctypes as ct, math, os, subprocess, sys, tempfile, time, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser()
for k, v in dict(npz=os.path.join(HERE, "../data/genten_elem_v9.npz"), learn="all", pfrom="all", save="", tag="", gfrom="", hfrom="").items(): ap.add_argument("--" + k, default=v)
for k, v in dict(seed=0, W=50, H=32, maps=2, rewire=1, control=0, check=0, k=120, kp=200, ki=60, late=40, plag=0, report=0, teach=0, split=1, ceil=0, even=0, eye=0, extra=0, gate=0, hold=0).items(): ap.add_argument("--" + k, type=int, default=v)
for k, v in dict(sec=120, dur=100, etaW=0.01, etaP=0.01, etaI=0.02, prune=0.2, pprune=0.1, near=5, wrec=0.2, far=0.1, farsend=0.22, wear=0.3, wei=0.3, wi0=3.0, werr=0.15, wimax=20, clip=6, smax=0.03, kap=0.01, sumx=10, selfp=0.1, hzon=60, hzoff=2, earY=0.3, earS=0.6, xs=2.0, uplow=-1, gconst=1, gref=3.3, gmax=5, htau=90, hconst=1).items(): ap.add_argument("--" + k, type=float, default=v)
A = ap.parse_args()
DT = 1.067; NB = 40; NX = 800 * (2 if A.eye else 1); NBT = NB * (2 if A.eye else 1)   # 耳 800 ＋ 目 800（目も 40枠 × 20本）
so = os.path.join(tempfile.gettempdir(), f"gcarve_{os.getpid()}.so")
subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-o", so, os.path.join(HERE, "genten_carve.c"), "-lm"], check=True)
lib = ct.CDLL(so); os.unlink(so)
FP = ct.POINTER(ct.c_float); U8 = ct.POINTER(ct.c_uint8); IP = ct.POINTER(ct.c_int)
class S(ct.Structure):
    _fields_ = [(k, ct.c_int) for k in "n nR r1 r2 r3 nx late split rewire learnW learnP learnI nband hasP".split()] + [(k, ct.c_float) for k in "etaW etaP etaI target targetI wimax prune pprune newW newP newI clip smax kap sumx".split()] + \
        [(k, FP) for k in "W1 B1 W2 B2".split()] + [("typ", IP)] + [(k, FP) for k in "d0 dq dth off cur trk W".split()] + [("M", U8), ("T", FP), ("P", FP), ("MP", U8), ("TP", FP), ("CW", FP), ("CP", FP), ("Sum", FP), ("Sum0", FP)] + \
        [(k, FP) for k in "rate yf amean srate".split()] + [("fired", U8), ("q", IP), ("qn", ct.c_int), ("cyc", ct.c_int64), ("rng", ct.c_uint64), ("nrew", ct.c_int64), ("teach", ct.c_int), ("tv", FP), ("tth", FP), ("tref", U8), ("tdth", FP), ("tsl", FP), ("tdt", FP), ("Fe", FP), ("plag", ct.c_int), ("tick", ct.c_int64), ("G", U8), ("gate", ct.c_int)] + [(k, FP) for k in "EK ge gs".split()] + [("gconst", ct.c_float), ("gref", ct.c_float), ("gmax", ct.c_float), ("gsum", ct.c_double), ("gn", ct.c_int64), ("hold", ct.c_int), ("H", FP), ("htau", ct.c_float), ("hconst", ct.c_float), ("hnum", ct.c_double), ("hden", ct.c_double)]
g = np.random.default_rng(A.seed)
n = A.W * A.H; nR = int(n * .6); n1 = n2 = int(n * .1); nE = n - nR - n1 - n2; r1, r2 = nR + n1, nR + n1 + n2; r3 = r2 + nE // 2
pos = g.permutation(n); X, Y = pos % A.W, pos // A.W                       # 型は 一枚の上に でたらめに散らす
ti = g.integers(0, 4, n)
typ = np.concatenate([np.where(g.random(nR) < A.selfp, 12, ti[:nR]), 4 + ti[nR:r1], 8 + ti[r1:r2], np.full(r3 - r2, 15), np.full(n - r3, 16)])
D = np.load(A.npz); NT = D["W1"].shape[0]
W1 = D["W1"].astype(float) / D["sd"].astype(float)[:, :, None]; B1 = D["B1"] - np.einsum("ti,tij->tj", D["mu"].astype(float), W1)
f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
K = {}                                                                     # C へ渡す配列を持っておく
def ptr(name, a):
    K[name] = a
    return a.ctypes.data_as({np.dtype("float32"): FP, np.dtype("uint8"): U8, np.dtype("int32"): IP}[a.dtype])
z = S(); z.n, z.nR, z.r1, z.r2, z.r3, z.nx, z.nband = n, nR, r1, r2, r3, NX, NBT
z.late = A.late; z.plag = A.plag; assert max(A.late, A.plag) < 256; z.rewire = A.rewire; z.hasP = 1
z.learnW = A.learn in ("all",); z.learnP = A.learn in ("all", "p"); z.learnI = A.learn != "none"
for k in "etaW etaP etaI wimax prune pprune clip smax kap sumx".split(): setattr(z, k, getattr(A, k))
z.target = 3.3; z.targetI = 4.7; z.newW = 0.5; z.newP = 0.005
for nm, a in (("W1", W1), ("B1", B1), ("W2", D["W2"].reshape(NT, 32)), ("B2", D["B2"].reshape(NT))): setattr(z, nm, ptr(nm, f32(a)))
z.typ = ptr("typ", typ.astype(np.int32)); z.d0 = ptr("d0", f32(np.exp(-1.067 / D["tc"])[typ])); z.dq = ptr("dq", f32(np.exp(-1.067 / D["tq"])[typ])); z.dth = ptr("dth", f32(np.exp(-1.067 / D["tth"])[typ]))
z.off = ptr("off", f32(np.random.default_rng(A.seed).normal(0, .08, n) + 1.1 * D["self_type"][typ]))
z.cur = ptr("cur", np.zeros((n, 4), np.float32)); z.trk = ptr("trk", np.zeros((n, 7), np.float32))

ln = lambda sh, cv=.5: np.exp(g.normal(-.5 * math.log(1 + cv * cv), math.sqrt(math.log(1 + cv * cv)), sh))
# 耳の i 番（帯 i//20）が どこに着きやすいか：x は音の高さの順（鏡写し 2枚は 低い音の境を まん中で共有）、y は一枚の一部だけ（残りは音から遠い所）
b = np.arange(800) * NB // 800 / (NB - 1); dx2 = lambda a: np.exp(-a * a / (2 * A.xs ** 2))
cx = [0.5 * (A.W - 1) * (1 - .9 * b), 0.5 * (A.W - 1) * (1 + .9 * b)] if A.maps == 2 else [(A.W - 1) * (.05 + .9 * b)]
lx = sum(dx2(X[None] - c[:, None]) for c in cx); ly = np.exp(-(Y / (A.H - 1) - A.earY) ** 2 / (2 * A.earS ** 2)); ly[ly < .1] = 0
Qe = lx * ly[None]; Qe *= A.k / 3 / np.quantile(Qe.sum(0), .8)              # 耳に近い体で 約 k/3 本
ly2 = np.zeros(n)
if A.eye:                                                                   # 目：反対の端の 約5行。横の並びは 絵の横の並びのまま
    ly2 = np.exp(-(Y / (A.H - 1) - 1) ** 2 / (2 * .07 ** 2)); ly2[ly2 < .1] = 0; ex = (np.arange(800) // 20 % 8 + .5) / 8 * (A.W - 1)
    Q2 = dx2((X[None] - ex[:, None]) / 2) * ly2[None]; Q2 *= A.k / 3 / np.quantile(Q2.sum(0)[ly2 > .5], .5); Qe = np.vstack([Qe, Q2])
r2d = (X[:, None] - X[None]) ** 2 + (Y[:, None] - Y[None]) ** 2
near = np.exp(-r2d / (2 * A.near ** 2)); np.fill_diagonal(near, 0)
fs = g.permutation(nR) < A.farsend * nR                                     # 遠くへ線を出す体（--farsend の割合だけ）
FQ = np.where(fs, 1. / max(1, fs.sum()), 0.)[:, None]
Qs = near[:nR] / near[:nR].sum(0) * (1 - A.far) + A.far * FQ                  # 表現の体から：--far は どこからでも・残りは近く
Qw = np.zeros((n + NX, n)); Qw[:nR] = Qs * A.k * 2 / 3; Qw[n:] = Qe
OUT = np.ones((n + NX, n), bool); OUT[:n] = r2d >= (2 * A.near) ** 2         # 外からの線：耳 と 2σ より遠い体
if A.even:                                                                  # どの体も同じ：近くから k×2/3 本・外から k/3 本（耳が届く所は耳で、届かない所は 遠くの体で埋める）
    nq = np.where(OUT[:nR], 0, near[:nR]); fq = np.where(OUT[:nR], 1., 0.) * fs[:, None]
    Qw[:nR] = nq / nq.sum(0) * A.k * 2 / 3 + fq / fq.sum(0) * np.maximum(A.k / 3 - Qe.sum(0), 0)
if A.uplow >= 0:                                                            # 元を分ける対照：上の体が受ける線の この割合を 下の体から・残りは近くの上から
    lw = (ly + ly2)[:nR] > 0; uq = (ly + ly2) == 0; a_ = np.where(lw[:, None], 1., 0.) * np.ones((1, n)); b_ = np.where(lw[:, None], 0., near[:nR]); Qu = a_ / a_.sum(0) * A.k * A.uplow + b_ / np.maximum(b_.sum(0), 1e-9) * A.k * (1 - A.uplow)
    Qw[:nR, uq] = Qu[:, uq]
Qw = np.minimum(Qw, .95)
Qw *= np.exp(g.normal(-.02, .2, n))[None]; np.fill_diagonal(Qw[:n], 0)       # 相手の数は体ごとにばらす
M = g.random(Qw.shape) < Qw
W = np.zeros(Qw.shape); W[:nR] = A.wrec; W[n:] = A.wear
W[:nR, nR:r2] = A.wei; W[n:, nR:r2] = A.wear * .3
W[:nR, r2:] = A.werr; W[n:, r2:] = A.werr
W = W * M * ln(Qw.shape)
Sum = W.sum(0); Qi = near[nR:r2, :nR] / near[nR:r2, :nR].sum(0) * A.ki     # 抑えは近くへ
Mi = g.random(Qi.shape) < Qi; W[nR:r2, :nR] = A.wi0 * Mi * ln(Qi.shape); M[nR:r2, :nR] = Mi
low = ly > 0                                                               # 耳の線が直に入りうる所（下）。残りは 耳から何段か経た所（上）
up = ~(low | (ly2 > 0))[:nR]                                              # 上 ＝ 耳も目も直に入らない所
if A.pfrom == "all": Qp = near[:nR, r2:] / near[:nR, r2:].sum(0) * (1 - A.far) + A.far * FQ      # 前の形：同じ所の体から
else:                                                                       # 予測の線を出せる体を 上だけ／下だけ に限る（向きだけを決める。どの体と結ぶかは 乱数から学ぶ）
    al = up if A.pfrom == "up" else ~up; Qp = np.repeat((al / al.sum())[:, None], nE, 1)
Qp = np.minimum(Qp, 1 / A.kp); MP = g.random(Qp.shape) < Qp * A.kp
z.W = ptr("W", f32(W)); z.M = ptr("M", M.astype(np.uint8)); z.T = ptr("T", np.zeros_like(K["W"]))
z.P = ptr("P", f32(MP * g.random(Qp.shape) * .02)); z.MP = ptr("MP", MP.astype(np.uint8)); z.TP = ptr("TP", np.zeros_like(K["P"]))
z.CW = ptr("CW", f32(np.cumsum(Qw.T, 1))); z.CP = ptr("CP", f32(np.cumsum(Qp.T, 1))); z.split = A.split; z.G = ptr("G", OUT.astype(np.uint8)); SR = np.r_[0:nR, n:n + NX]; Wo = (W * OUT)[SR].sum(0) if A.split == 2 else W[n:].sum(0); z.Fe = ptr("Fe", f32(Wo / np.maximum(W[SR].sum(0), 1e-9))); Sum = np.maximum(Sum, .3 * np.median(Sum)); z.Sum = ptr("Sum", f32(Sum)); z.Sum0 = ptr("Sum0", f32(Sum))
z.rate = ptr("rate", np.full(n, 3.3, np.float32)); z.yf = ptr("yf", np.zeros(n, np.float32)); z.amean = ptr("amean", np.full(nE, .3, np.float32)); z.srate = ptr("srate", np.full(n + NX, 3.3, np.float32)); K["srate"][n:] = 15
EK = near[r2:] / near[r2:].sum(0); z.gate = A.gate; z.EK = ptr("EK", f32(EK)); z.ge = ptr("ge", np.zeros(nE, np.float32)); z.gs = ptr("gs", np.ones(n, np.float32)); z.gconst, z.gref, z.gmax = A.gconst, A.gref, A.gmax
z.hold = A.hold; z.htau = A.htau; z.hconst = A.hconst; z.H = ptr("H", np.zeros_like(K["W"])); assert not A.hold or A.split == 1
z.fired = ptr("fired", np.zeros(n, np.uint8)); z.q = ptr("q", np.zeros((256, nR + 1), np.int32)); z.rng = 88172645463325252 + 7919 * (A.seed + 1)

z.teach = A.teach; kd = D["kind_of"][typ]; sf = D["self_type"][typ].astype(bool)
z.tv = ptr("tv", np.zeros(n, np.float32)); z.tth = ptr("tth", np.ones(n, np.float32)); z.tref = ptr("tref", np.zeros(n, np.uint8))
z.tdth = ptr("tdth", f32(np.where(sf, 1., np.array([.4, .15, .25])[kd]))); z.tsl = ptr("tsl", f32(np.array([.06, .04, .05])[kd])); z.tdt = ptr("tdt", f32(np.exp(-1.067 / D["tth"][typ])))
if A.check:                                                                # 素子の 1周が genten_elem と 1つずつ一致するか
    import torch, genten_elem as GE
    el = GE.Elements(A.npz, typ, "cpu", seed=A.seed, compile=False, form="block", layout="inter", seg=64, ports=4)
    rg = np.random.default_rng(5); bad = tot = 0; o = torch.zeros(n, dtype=torch.bool); oc = np.zeros(n, np.uint8)
    for t in range(A.check):
        i4 = f32((rg.random((n, 4)) < .3) * rg.random((n, 4)) * np.array([1., .4, .4, 1.])); u = f32(rg.random(n))
        el.step(torch.from_numpy(i4).reshape(-1), torch.from_numpy(u), o); lib.elem(ct.byref(z), i4.ctypes.data_as(FP), u.ctypes.data_as(FP), oc.ctypes.data_as(U8))
        bad += (o.numpy() != oc.astype(bool)).sum(); tot += oc.sum()
    print(f"確かめ：{A.check}周 × {n}体、撃ち {tot:,}、食い違い {bad}"); sys.exit(0)

NSYM = 5; sym = np.stack([np.isin(np.arange(NB), g.choice(NB, NB // 4, replace=False)) for _ in range(NSYM)]); CYC = int(round(A.dur / DT))
WORDS = np.array([[0, 1, 2, -1], [3, 1, 4, -1]])
if A.extra:
    ge = np.random.default_rng(4000 + A.seed); sym = np.vstack([sym, np.stack([np.isin(np.arange(NB), ge.choice(NB, NB // 4, replace=False)) for _ in range(3 * A.extra)])])
    WORDS = np.vstack([WORDS, np.c_[5 + ge.permutation(3 * A.extra).reshape(-1, 3), np.full(A.extra, -1)]])
def words(sec, rg, omit=0., test=False):
    k = int(sec * 1000 / DT / (4 * CYC)); w = rg.integers(0, 2, k)
    if A.extra and not test: w = np.where(rg.random(k) < .5, w, rg.integers(2, 2 + A.extra, k))
    s = WORDS[w].copy(); om = rg.random(k) < omit; s[om, 2] = -1
    return w, om, np.repeat(s.reshape(-1), CYC)
if A.eye: MOUTH = np.vstack([np.stack([np.isin(np.arange(NB), h.choice(NB, NB // 4, replace=False)) for h in [np.random.default_rng(5000 + A.seed)] for _ in range(len(sym))]), np.zeros((1, NB), bool)])
def movie(T, rg):
    """動く絵（作りもの）：8×5 の枠を 3つの明るい塊が動く。0.3〜1.5秒ごとに 場面が替わる。周ごとの 0/1"""
    o = np.zeros((T, NB), np.uint8); gy, gx = np.divmod(np.arange(NB), 8); t = 0
    while t < T:
        L = min(int(rg.uniform(300, 1500) / DT), T - t); tt = np.arange(L)[:, None] * DT / 1000; v = np.zeros((L, NB))
        for _ in range(3):
            x0, y0, vx, vy, q = rg.uniform(0, 8), rg.uniform(0, 5), rg.normal(0, 3), rg.normal(0, 2), rg.uniform(.6, 1.3); v = np.maximum(v, np.exp(-(((gx - x0 - vx * tt + 4) % 8 - 4) ** 2 + ((gy - y0 - vy * tt + 2.5) % 5 - 2.5) ** 2) / (2 * q * q)))
        o[t:t + L] = v > .5; t += L
    return o
def bands(s, rg, see=True):
    B = bands_(s, rg)
    if not A.eye: return B
    E = np.zeros_like(B)
    if see and A.eye in (2, 4): E = movie(len(B), rg)
    if see and A.eye in (3, 4): E = np.maximum(E, MOUTH[s].astype(np.uint8))
    return np.ascontiguousarray(np.hstack([B, E]))
def bands_(s, rg):
    B = np.vstack([sym, np.zeros((1, NB), bool)])[s].astype(np.uint8)
    if A.control:                                                          # 帯ごとに 別々に 区切りの順を混ぜる：帯の鳴る量は同じ・音の組と並びは無い
        q = B[::CYC]
        B = np.repeat(np.stack([q[rg.permutation(len(q)), j] for j in range(NB)], 1), CYC, 0)
    return np.ascontiguousarray(B)
def go(B, learn, rec=False):
    T = len(B); So = np.zeros((T, n), np.uint8) if rec else None; a, p = (np.zeros((T, nE), np.float32), np.zeros((T, nE), np.float32)) if rec else (None, None)
    P_ = lambda x, t: x.ctypes.data_as(t) if x is not None else None
    lib.run(ct.byref(z), T, P_(B, U8), ct.c_float(A.hzon), ct.c_float(A.hzoff), int(learn), P_(So, U8), P_(a, FP), P_(p, FP))
    return So, a, p
def test(sec=60, seed=900):
    """学びを止めて測る。本物の言葉（3つ目を 1/4 で抜く）"""
    rg = np.random.default_rng(seed + A.seed); w, om, s = words(sec, rg, .25, True)
    c, A.control = A.control, 0; B = bands(s, rg, False); A.control = c
    keep = {k: K[k].copy() for k in ("rate", "yf", "amean", "srate")}
    S_, a, p = go(B, False, True); k = len(w); sh = lambda x: x[: k * 4 * CYC].reshape(k, 4, CYC, -1)
    S4, a4, p4 = sh(S_), sh(a), sh(p); R = S4.mean(2) * 1000 / DT          # 言葉 × 4つの区間 × 体
    r = {}
    rep = R[..., :nR]; r["表現Hz"] = rep.mean(); r["抑えHz"] = R[..., nR:r2].mean(); r["来たHz"] = R[..., r2:r3].mean(); r["来ないHz"] = R[..., r3:].mean(); r["黙り%"] = (rep.mean((0, 1)) < .1).mean() * 100; r["最大Hz"] = rep.mean((0, 1)).max()
    ok = ~om; m = np.stack([rep[w == 0, 0].mean(0), rep[:, 1].mean(0), rep[(w == 0) & ok, 2].mean(0), rep[w == 1, 0].mean(0), rep[(w == 1) & ok, 2].mean(0)])   # 音5つ × 体
    alive = m.mean(0) > .3; q = m[:, alive]; r["音の選り好み"] = np.mean((1 - q.mean(0) ** 2 / (q ** 2).mean(0)) / (1 - 1 / 5))      # 0 どの音にも同じ・1 1つの音だけ
    # まん中の音 B の後ろ半分で 前の音を撃ち分ける体
    h = S4[:, 1, CYC // 2:, :nR].mean(1) * 1000 / DT; x0, x1 = h[w == 0], h[w == 1]; d = x0.mean(0) - x1.mean(0); se = np.sqrt(x0.var(0) / len(x0) + x1.var(0) / len(x1)) + 1e-9
    idx = np.abs(d) / (x0.mean(0) + x1.mean(0) + 1e-9); tell = (np.abs(d / se) > 5) & (idx > .5)
    pref = np.where(d > 0, m[0], m[3]); r["撃ち分ける体"] = int(tell.sum()); r["うちBでだけ"] = int((tell & (np.maximum(x0.mean(0), x1.mean(0)) > 1.5 * pref)).sum())
    # 3つ目が抜けた所の 変わり目 15〜50ms の予測の跡：続きの音（C か E）を選ぶ誤差の体で
    e = slice(int(20 / DT), CYC); aC, aE = a4[(w == 0) & ok, 2][:, e].mean((0, 1)), a4[(w == 1) & ok, 2][:, e].mean((0, 1)); pi = (aC - aE) / (aC + aE + 1e-6) * low[r2:]
    es = slice(int(15 / DT), int(50 / DT)); pp = p4[:, 2][:, es].mean(1); sC, sE = pi > .3, pi < -.3
    good = [pp[(w == 0) & om][:, sC].mean(), pp[(w == 1) & om][:, sE].mean()]; badp = [pp[(w == 1) & om][:, sC].mean(), pp[(w == 0) & om][:, sE].mean()]
    r["言い分け"] = (sum(good) - sum(badp)) / (sum(good) + sum(badp) + 1e-9); r["続きを選ぶ誤差の体"] = int(sC.sum() + sE.sum())
    lo_ = low[r2:]; r["勝った割合"] = 1 - ((a - p)[:, lo_] ** 2).sum() / ((a - a.mean(0))[:, lo_] ** 2).sum()
    if up.any():
        Wr = K["W"][:nR, :nR]; r["上が下から受ける割合"] = float((Wr[~up][:, up].sum(0) / np.maximum(Wr[:, up].sum(0), 1e-9)).mean())
        r["上Hz"] = rep[..., up].mean(); r["上 黙り%"] = (rep[..., up].mean((0, 1)) < .1).mean() * 100; r["上 撃ち分ける体"] = int((tell & up).sum()); q = m[:, up & alive]; r["上 選り好み"] = np.mean((1 - q.mean(0) ** 2 / (q ** 2).mean(0)) / (1 - 1 / 5)) if q.size else 0.
    z3 = S4[:, 2, :, r3:].mean(1) * 1000 / DT; k3 = r3 - r2; r["抜けの来ない 正"] = np.mean([z3[(w == 0) & om][:, sC[k3:]].mean(), z3[(w == 1) & om][:, sE[k3:]].mean()]); r["抜けの来ない 誤"] = np.mean([z3[(w == 1) & om][:, sC[k3:]].mean(), z3[(w == 0) & om][:, sE[k3:]].mean()])
    # 線の形：耳の線を 帯ごとに足した重さが 何帯ぶんに広がっているか・山の帯が 差した所の順に並ぶか
    We = K["W"][n:n + 800, :nR].reshape(NB, -1, nR).sum(1); tot = We.sum(0); near_e = tot > .15 * K["Sum"][:nR]; w_ = We[:, near_e] / tot[near_e]
    r["耳の帯の広がり"] = (1 / (w_ ** 2).sum(0)).mean(); r["耳の割合"] = float(tot.sum() / K["Sum"][:nR].sum())
    cb = (w_ * np.arange(NB)[:, None]).sum(0); xx = np.abs(X[:nR][near_e] - (A.W - 1) / 2) if A.maps == 2 else X[:nR][near_e]; r["高さの並び"] = np.corrcoef(cb, xx)[0, 1]
    for kk, v in keep.items(): K[kk][:] = v
    if A.ceil:                                                             # 言い分けの天井：いまの表現の撃ちから 0以上の重さだけで どこまで言い分けられるか（別の60秒で合わせ、抜けの所で採点）
        from scipy.optimize import nnls
        al = np.nonzero(MP.any(1) if A.pfrom != "all" else np.ones(nR, bool))[0]; L_ = A.plag      # 予測の線を出せる体・着くまでの遅れ は網と同じ。的は 誤差の体の本物の跡（続きの音をよく選ぶ 24体）
        def ft(Sx):
            x = Sx[:, al].astype(np.float32); c = np.zeros(len(al), np.float32); q = c.copy(); d5, d30 = math.exp(-DT / 5), math.exp(-DT / 30); o = np.zeros((len(x) // 8, len(al)), np.float32)
            for t in range(len(o) * 8):
                c = c * d5 + (x[t - L_] if t >= L_ else 0); q = q * d30 + (1 - d30) * c
                if t % 8 == 0: o[t // 8] = q
            return o
        rg2 = np.random.default_rng(seed + 50 + A.seed); _, _, s2 = words(sec * 2, rg2, 0., True); c, A.control = A.control, 0; B2 = bands(s2, rg2, False); A.control = c
        S2, aa, _ = go(B2, False, True); ids = np.r_[np.argsort(-pi * np.sqrt(aC))[:12], np.argsort(pi * np.sqrt(aE))[:12]]
        X1 = ft(S2).astype(float); G = np.vstack([X1, np.sqrt(3.) * np.eye(len(al))]); L = np.linalg.cholesky(G.T @ G + 1e-6 * np.eye(len(al))).T; Yy = aa[::8][: len(X1), ids]
        F = np.stack([nnls(L, np.linalg.solve(L.T, X1.T @ Yy[:, j]), maxiter=20000)[0] for j in range(24)], 1); P2 = ft(S_) @ F; Yt = a[::8][: len(P2), ids]
        ix = (((np.arange(k) * 4 + 2) * CYC)[:, None] + np.arange(int(15 / DT), int(50 / DT), 8)) // 8; Pw = P2[ix].mean(1); i0, i1 = (w == 0) & om, (w == 1) & om
        gd = Pw[i0][:, :12].mean() + Pw[i1][:, 12:].mean(); bd = Pw[i1][:, :12].mean() + Pw[i0][:, 12:].mean(); r["限界"] = (gd - bd) / (gd + bd + 1e-9); r["限界の当たり"] = 1 - ((Yt - P2) ** 2).sum() / ((Yt - Yt.mean(0)) ** 2).sum()
        for kk, v in keep.items(): K[kk][:] = v
    r["_tell"] = np.nonzero(tell)[0]; r["_m"] = m; r["_h"] = np.stack([x0.mean(0), x1.mean(0)]); r["_x"] = (h, w)
    return r
def show(t, r): print(f"{t:6.0f}秒 " + "・".join(f"{k} {v:.3g}" if not isinstance(v, int) else f"{k} {v}" for k, v in r.items() if k[0] != "_"), flush=True)
if __name__ == "__main__":
    t0 = time.time(); cnt = M[:nR].sum() + M[n:].sum()
    print(f"一枚 {A.W}×{A.H}＝{n}（表現 {nR}・抑え {n1}+{n2}・誤差 {nE}）・耳 {NX}・興奮の線 {cnt:,}（1体 {M[:nR, :nR].sum(0).mean() + M[n:, :nR].sum(0).mean():.0f}、うち耳 {M[n:, :nR].sum(0).mean():.0f}）／ 学ぶ {A.learn}・付け替え {A.rewire}・対照の音 {A.control}・くじ {A.seed} {A.tag}", flush=True)
    KD = {"耳・目": slice(n, n + NX), "表現": slice(0, nR), "細胞体側の抑え": slice(nR, r1), "樹状突起側の抑え": slice(r1, r2), "誤差": slice(r2, n)}      # 組み表 §9c：決めてある線・部品のうち この網に無いものを 毎回書く
    no = [f"{x} → {y}" for x, y in (("誤差", "表現"), ("樹状突起側の抑え", "誤差"), ("細胞体側の抑え", "誤差")) if not M[KD[x], KD[y]].any()]
    print("⚠️ 決めてあるが この網に無い：線 " + "・".join(no) + " ／ 部品 海馬・学びの信号①〜③・覚醒・出口と写し" + ("" if A.eye else "・目") + " ／ 代わり " + ("素子は手本の式・" if A.teach else "") + "音は作りもの ⇒ この結果から「この形は効かない」と決めない", flush=True)
    rg = np.random.default_rng(100 + A.seed)
    HS = []; hy = json.loads([l for l in open(A.hfrom) if l.startswith("JSON")][0][5:])["h"] if A.hfrom else None      # --hold 3 --hfrom：前に回した形の h の平均を 同じ区切りで全部の線に
    GS = []; gy = json.loads([l for l in open(A.gfrom) if l.startswith("JSON")][0][5:])["g"] if A.gfrom else None      # --gate 3 --gfrom：前に回した --gate 1 の g の平均を 同じ区切りで使う
    def seg(x):
        if gy: z.gconst = gy[len(GS)]
        if hy: z.hconst = hy[len(HS)]
        z.hnum = z.hden = 0.; z.gsum = 0.; z.gn = 0; go(x, True); HS.append(z.hnum / z.hden if z.hden else 1.); GS.append(z.gsum / z.gn if z.gn else 1.)
    seg(bands(words(3, rg)[2], rg)); out = [(0, test())]; show(*out[0])
    step = A.sec / max(1, int(A.report) or 4); t = 0
    while t < A.sec - 1e-6:
        seg(bands(words(step, rg)[2], rg)); t += step; out.append((t, test())); out[-1][1]["学ぶ強さ"] = GS[-1]; out[-1][1]["書き換わりやすさ"] = HS[-1]; show(*out[-1])
    print(f"付け替えた線 {z.nrew:,}（興奮と予測の線の {z.nrew / (cnt + MP.sum()):.1f} 倍）・{time.time() - t0:.0f}秒", flush=True)
    print("JSON", json.dumps({"tag": A.tag, "seed": A.seed, "learn": A.learn, "rewire": A.rewire, "control": A.control, "g": GS, "h": HS, "rows": [[t, {k: float(v) for k, v in r.items() if k[0] != "_"}] for t, r in out]}, ensure_ascii=False))
    if A.save: np.savez(A.save, W=K["W"], P=K["P"], X=X, Y=Y, sym=sym, m=out[-1][1]["_m"], h=out[-1][1]["_h"], tell=out[-1][1]["_tell"], nR=nR, n=n, r2=r2, r3=r3)
