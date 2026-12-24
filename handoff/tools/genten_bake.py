"""genten_bake — 原点の形（genten の枝）の素子を「手本 → 録る → 焼く → 確かめる」（12-21【み】23:08「やってみて」）
  手本（要求から。人の値は使わない、組み表_原点の形_案 §9-1）：
    v5（12-21）：録る入力に 強さの急な切り替えを足す（速い跡と q を ばらばらに動かす）
    v4（12-21）：一人で撃つ体は 型を分けて 3型（興奮・2つの抑え）を足す ⇒ 15型
    v3（12-21）：持っておく長さの型（50・300・2000ms）は γ ＝ 1（駆動は q だけ ⇒ 上がりも落ちも その τ）。一人で撃つ体は 約4Hz で規則的に
    v2（12-21）：膜 v は どの型も速い（10ms）。型の時定数（10・50・300・2000ms）は「持っておく長さ」として ゆっくりした変数 q（入力の τ の跡）が受け持ち、
      駆動 ＝（1−γ）× 今の入力 ＋ γ × q（γ：10ms の型 0・ほか 0.6）。⟲ v1 は膜そのものを τ にして、2秒の型が 撃ったあと 2秒戻らない作りになり 焼けなかった
    （以下 v1 の書き方：）漏れのある膜 v（時定数 τm ＝ 型の時定数 10・50・300・2000ms）
    撃つ見込み ＝ 0.5 × sigmoid((v − 閾) ／ 傾き)・撃ったら v から 1 を引き、閾が上がって τ閾 で戻る・不応 2周
    入力：興奮（樹状突起側の抑えで割られる）− 細胞体側の抑え ＋ 体ごとのずれ ＋（一人で撃つ体だけ）持ち上げ 1.3（単体なら周期的に撃つ）
    型 12 ＝ 時定数 4段 × 興奮／細胞体側の抑え／樹状突起側の抑え（抑えは傾きが急・閾の上がりが小さい）
  素子に入れる 8つ（網で毎周持つ跡）：興奮の跡 τm・細胞体側の抑えの跡 τm・樹状突起側の抑えの跡 τm・自分の撃ちの跡 τm・自分の撃ちの跡 τ閾・
    自分の撃ちの跡 2ms・興奮 5ms（そのまま）・体ごとのずれ（持ち上げ込み）
  焼く：型ごとに 8 → 32 → 1（tanh）・交差エントロピー。入力は型ごとに標準化（平均と幅を一緒に保存）
  録る入力：興奮・2つの抑えの くじの入力。強さは体ごとに 0.25〜4倍（対数で一様）、ゆっくり揺らす（50ms・500ms・3秒）
  確かめ：焼くのに使っていない くじ・強さ 0.15〜6倍 で、手本と焼いた素子を同じ入力で回して 率・間隔のばらつき・3ms 未満の間隔・
    入力を上げたときの立ち上がり（63% まで）・一人で撃つ体の率と規則性 を並べる
  使い方：python3 genten_bake.py [--cells 32] [--T 30000] [--out genten_elem_v1.npz]   （CPU で回る）
"""
import sys, math, time, argparse
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--cells", type=int, default=32)
ap.add_argument("--T", type=int, default=30000)
ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--out", default="genten_elem_v5.npz")
ap.add_argument("--self-frac", type=float, default=0.1)
ap.add_argument("--lo", type=float, default=0.25)        # 録る強さの幅
ap.add_argument("--hi", type=float, default=4.0)
ap.add_argument("--dwell", default="300,3000")       # 強さの切り替えの とどまる長さ（ms、対数で一様）
ap.add_argument("--check", default="")              # 焼いた npz を読んで 確かめだけ（焼かない）
ap.add_argument("--seed", type=int, default=0)       # 確かめのくじをずらす（12-22：ずれが測りの揺れか見る）
ap.add_argument("--slow-mult", type=int, default=1)    # 2秒の型だけ 体を何倍にするか（12-22：撃つ数が少なく 学ぶ材料が足りない）
ap.add_argument("--reps", type=int, default=10)      # 立ち上がり・落ち方を 上げ下げ何回の平均で測るか
ap.add_argument("--wide", type=float, default=0)     # v9（12-24）：録る強さの上を 興奮 この倍まで・抑えは その5倍まで、口ごとに別々に。1本の重さも体ごとに 0.03〜1。0 なら前のまま
ap.add_argument("--dend", type=int, default=0)       # v9：1 で 樹状突起側の抑えが 持っておく跡 q も割る（v3〜v8 は 50ms・300ms・2秒の型に まったく効いていなかった）
A = ap.parse_args()
torch.set_num_threads(max(1, torch.get_num_threads()))
torch.manual_seed(1000 + A.seed)       # 12-22：焼きの初めの重み・混ぜる順も くじを決める（前は決めておらず、同じ指定でも同じ素子にならなかった）
DT = 10.67 / 10                      # 1周 ms
TAUS = [10.0, 50.0, 300.0, 2000.0]
KIND = ["興奮", "細胞体側の抑え", "樹状突起側の抑え"]
SLOPE = [0.06, 0.04, 0.05]
DTH = [0.4, 0.15, 0.25]

def type_params():
    P = []
    for k in range(3):
        for j, tm in enumerate(TAUS):
            tth = [30.0, 15.0, 20.0][k]
            P.append(dict(kind=k, tm=10.0, tq=tm, gam=(0.0 if tm <= 10.0 else 1.0), tth=tth, slope=SLOPE[k], dth=DTH[k], self=False))
    for k in range(3):   # v4：一人で撃つ体は型を分ける（軸④。v3 で 1割を型の中に混ぜたら 規則性が焼けなかった：ばらつき 0.1 台 → 0.7〜1.2）
        P.append(dict(kind=k, tm=10.0, tq=10.0, gam=0.0, tth=150.0, slope=SLOPE[k], dth=1.0, self=True))
    return P
P = type_params()
NT = len(P)

def make_inputs(n, T, seed, lo, hi, jumps=False):
    """体ごとの 興奮・細胞体側の抑え・樹状突起側の抑え の くじの入力（周ごとの数）。強さは体ごとに lo〜hi 倍（対数で一様）・ゆっくり揺らす
    jumps（v5）：さらに 強さを急に 0.2倍 ⇄ 1.8倍 に切り替える（とどまる長さ 平均 0.3〜3秒）⇒ 速い入力の跡と 持っておく長さの跡 q を ばらばらに動かす
      （v4 で 興奮の持っておく型の落ち方が 手本より速く焼けた：q と速い跡が いつも一緒に動く録りでは 焼いた網が速い跡に頼る）"""
    g = torch.Generator().manual_seed(seed)
    scale = torch.exp(torch.empty(n).uniform_(math.log(lo), math.log(hi), generator=g))
    wide = A.wide > 0 and jumps
    if wide:                                                          # 口ごとに別々の強さ。興奮は半分の体を ふだんの範囲（lo〜hi）に残す
        top = torch.tensor([A.wide, A.wide * 5, A.wide * 5])
        s3 = torch.exp(torch.rand(n, 3, generator=g) * (torch.log(top) - math.log(lo)) + math.log(lo))
        half = torch.rand(n, generator=g) < 0.5
        s3[half, 0] = scale[half]
        gw = torch.exp(torch.empty(n).uniform_(math.log(0.03), 0, generator=g))[:, None]
    tau_ou = torch.tensor([50.0, 500.0, 3000.0])[torch.randint(0, 3, (n,), generator=g)]
    a = torch.exp(-DT / tau_ou)
    base = torch.tensor([0.24, 0.08, 0.08])          # 1ms あたりの数（興奮・細胞体側・樹状突起側）
    z = torch.zeros(n, 3)
    out = torch.empty(T, n, 3)
    d_lo, d_hi = (float(x) for x in A.dwell.split(","))
    dwell = torch.exp(torch.empty(n).uniform_(math.log(d_lo), math.log(d_hi), generator=g))
    p_sw = DT / dwell
    hi_lo = torch.rand(n, generator=g) < 0.5
    for t in range(T):
        eps = torch.randn(n, 3, generator=g)
        shared = torch.randn(n, 1, generator=g)
        z = z * a[:, None] + torch.sqrt(1 - a[:, None] ** 2) * (0.6 * eps + 0.8 * shared) * 0.7
        lam = base[None, :] * (s3 if wide else scale[:, None]) * torch.exp(z - 0.245) * DT
        if jumps:
            hi_lo = hi_lo ^ (torch.rand(n, generator=g) < p_sw)
            lam = lam * torch.where(hi_lo, 1.8, 0.2)[:, None]
        out[t] = torch.poisson(lam / gw, generator=g) * gw if wide else torch.poisson(lam, generator=g)
    return out, scale

class Cells:
    """手本と特徴の跡（型ごとに n 体ずつ、全部の型をまとめて回す）"""
    def __init__(self, n, seed, self_frac):
        g = torch.Generator().manual_seed(seed + 7)
        self.n = n
        cnt = torch.tensor([n * (A.slow_mult if P[t]["tq"] >= 2000 and not P[t]["self"] else 1) for t in range(NT)])
        N = int(cnt.sum())
        self.N = N
        self.typ = torch.arange(NT).repeat_interleave(cnt)
        f = lambda key: torch.tensor([P[t][key] for t in self.typ.tolist()], dtype=torch.float32)
        self.tm, self.tth, self.slope, self.dth = f("tm"), f("tth"), f("slope"), f("dth")
        self.tq, self.gam = f("tq"), f("gam")
        self.dq = torch.exp(-DT / self.tq)
        self.kind = torch.tensor([P[t]["kind"] for t in self.typ.tolist()])
        self.dm, self.dthd = torch.exp(-DT / self.tm), torch.exp(-DT / self.tth)
        self.d5, self.d2 = math.exp(-DT / 5.0), math.exp(-DT / 2.0)
        selfm = torch.tensor([P[t]["self"] for t in self.typ.tolist()])
        self.selfm = selfm
        # 一人で撃つ型：持ち上げ 1.1・閾の上がり 1.0・戻り 150ms ⇒ 入力なしで 約4Hz・間隔のばらつき 0.1 台（12-21 に手本だけで確かめた）
        self.offset = torch.randn(N, generator=g) * 0.08 + selfm.float() * 1.1
        self.reset()

    def reset(self):
        N = self.N
        z = lambda: torch.zeros(N)
        self.v, self.th, self.ref = z(), torch.ones(N), torch.zeros(N)
        self.ie, self.is_, self.id_ = z(), z(), z()
        self.tr = torch.zeros(N, 7)

    def feats(self):
        return torch.cat([self.tr, self.offset[:, None]], 1)

    def step_inputs(self, cnt):
        """cnt [N,3]：この周に着いた入力の数 ⇒ 5ms の電流（興奮・2つの抑え）・その膜の τ の跡・持っておく長さ τ の跡 q"""
        self.ie = self.ie * self.d5 + cnt[:, 0]
        self.is_ = self.is_ * self.d5 + cnt[:, 1]
        self.id_ = self.id_ * self.d5 + cnt[:, 2]
        for j, x in enumerate((self.ie, self.is_, self.id_)):
            self.tr[:, j] = self.tr[:, j] * self.dm + (1 - self.dm) * x
        self.tr[:, 6] = self.tr[:, 6] * self.dq + (1 - self.dq) * self.ie        # q：持っておく長さの跡

    def teacher_p(self, cnt):
        self.step_inputs(cnt)
        now = self.ie / (1.0 + self.id_ * 0.2)
        drive = (1 - self.gam) * now + self.gam * self.tr[:, 6] / (1.0 + (self.tr[:, 2] * 0.2 if A.dend else 0.0)) - self.is_ * 0.2 + self.offset
        self.v = self.v * self.dm + (1 - self.dm) * drive
        p = 0.5 * torch.sigmoid((self.v - self.th) / self.slope)
        return torch.where(self.ref > 0, torch.zeros_like(p), p)

    def after(self, s, teacher=True):
        s = s.float()
        if teacher:
            self.v = self.v - s
            self.th = 1.0 + (self.th - 1.0) * self.dthd + s * self.dth
        self.ref = torch.where(s > 0, torch.full_like(self.ref, 2.0), (self.ref - 1).clamp(min=0))
        self.tr[:, 3] = self.tr[:, 3] * self.dm + (1 - self.dm) * s
        self.tr[:, 4] = self.tr[:, 4] * self.dthd + (1 - self.dthd) * s
        self.tr[:, 5] = self.tr[:, 5] * self.d2 + (1 - self.d2) * s

def record(n, T, seed, lo, hi):
    c = Cells(n, seed, A.self_frac)
    inp, _ = make_inputs(c.N, T, seed, lo, hi, jumps=True)
    g = torch.Generator().manual_seed(seed + 99)
    X = torch.empty(T, c.N, 8); Y = torch.empty(T, c.N)
    for t in range(T):
        p = c.teacher_p(inp[t])
        X[t] = c.feats()
        s = torch.rand(c.N, generator=g) < p
        Y[t] = s.float()
        c.after(s)
    return X, Y, c

class Elem(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(8, 32); self.l2 = torch.nn.Linear(32, 1)
    def forward(self, x):
        return self.l2(torch.tanh(self.l1(x)))[..., 0]

def bake(X, Y, c):
    nets, mus, sds, rep = [], [], [], []
    for t in range(NT):
        m = c.typ == t
        x = X[:, m].reshape(-1, 8); y = Y[:, m].reshape(-1)
        mu, sd = x.mean(0), x.std(0).clamp(min=1e-6)
        xn = (x - mu) / sd
        net = Elem()
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        nb = 8192
        idx = torch.randperm(len(y))
        cut = int(len(y) * 0.8)
        tr_i, va_i = idx[:cut], idx[cut:]
        for ep in range(A.epochs):
            perm = tr_i[torch.randperm(len(tr_i))]
            for b in range(0, len(perm), nb):
                bi = perm[b:b + nb]
                loss = torch.nn.functional.binary_cross_entropy_with_logits(net(xn[bi]), y[bi])
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            lv = torch.nn.functional.binary_cross_entropy_with_logits(net(xn[va_i]), y[va_i]).item()
            r = y[va_i].mean().clamp(1e-6, 1 - 1e-6).item()
            l0 = -(r * math.log(r) + (1 - r) * math.log(1 - r))
        nets.append(net); mus.append(mu); sds.append(sd)
        rep.append((l0 - lv) / l0 * 100)
    return nets, torch.stack(mus), torch.stack(sds), rep

def run(c, inp, nets=None, mus=None, sds=None, seed=5):
    """手本（nets=None）か焼いた素子で回す ⇒ 撃った [T,N]"""
    c.reset()
    g = torch.Generator().manual_seed(seed)
    T = inp.shape[0]; N = c.N
    S = torch.zeros(T, N, dtype=torch.bool)
    for t in range(T):
        if nets is None:
            p = c.teacher_p(inp[t])
        else:
            c.step_inputs(inp[t])
            f = c.feats()
            p = torch.empty(N)
            with torch.no_grad():
                for k in range(NT):
                    m = c.typ == k
                    p[m] = torch.sigmoid(nets[k]((f[m] - mus[k]) / sds[k]))
            # 不応は外から足さない（撃ち方の型は素子に焼く。自分の撃ちの跡 2ms から 焼いた網が出す）
        s = torch.rand(N, generator=g) < p
        S[t] = s
        c.after(s, teacher=(nets is None))
    return S

def stats(S, m):
    T = S.shape[0]
    rate = S[:, m].float().mean(0) / (DT / 1000)
    cvs, short = [], []
    for i in torch.nonzero(m)[:, 0].tolist():
        ts = torch.nonzero(S[:, i])[:, 0].float() * DT
        if len(ts) > 5:
            isi = ts[1:] - ts[:-1]
            cvs.append((isi.std() / isi.mean()).item()); short.append((isi < 3.0).float().mean().item())
    md = lambda a: float(np.median(a)) if len(a) else float("nan")
    return float(rate.median()), md(cvs), md(short) * 100

def step_tau(S, m, t0):
    """入力を上げた t0 からの 平均の率の立ち上がり（63% までの ms）"""
    r = S[:, m].float().mean(1)
    k = max(1, int(round(5.0 / DT)))
    r = torch.nn.functional.avg_pool1d(r[None, None], k, 1, padding=k // 2)[0, 0][: S.shape[0]]
    pre = r[t0 - 400:t0].mean(); post = r[-1500:].mean()
    if post - pre <= 1e-6:
        return float("nan")
    hit = torch.nonzero(r[t0:] >= pre + 0.63 * (post - pre))
    return float(hit[0, 0]) * DT if len(hit) else float("nan")

def _down_tau(S, m, t0):
    r = S[:, m].float().mean(1)
    k = max(1, int(round(5.0 / DT)))
    r = torch.nn.functional.avg_pool1d(r[None, None], k, 1, padding=k // 2)[0, 0][: S.shape[0]]
    pre = r[t0 - 400:t0].mean(); post = r[-1500:].mean()
    if pre - post <= 1e-6:
        return float("nan")
    hit = torch.nonzero(r[t0:] <= pre - 0.63 * (pre - post))
    return float(hit[0, 0]) * DT if len(hit) else float("nan")

t0 = time.time()
print(f"genten の素子を焼く：2秒の型は体 {A.slow_mult}倍・立ち上がりと落ち方は 上げ下げ {A.reps}回の平均 ／ 型 {NT}（時定数 {'・'.join(f'{x:g}' for x in TAUS)}ms × {'・'.join(KIND)} ＋ 一人で撃つ型 3）・型ごと {A.cells}体 × {A.T:,}周（{A.T * DT / 1000:.0f}秒）", flush=True)
if A.check:
    d = np.load(A.check)
    nets = []
    for k in range(NT):
        e = Elem()
        e.l1.weight.data = torch.tensor(d["W1"][k]).T.contiguous(); e.l1.bias.data = torch.tensor(d["B1"][k])
        e.l2.weight.data = torch.tensor(d["W2"][k]).T.contiguous(); e.l2.bias.data = torch.tensor(d["B2"][k])
        nets.append(e)
    MU, SD = torch.tensor(d["mu"]), torch.tensor(d["sd"])
    cells = Cells(A.cells, 0, A.self_frac)
    rep = [float("nan")] * NT
    print(f"確かめだけ：{A.check}・くじ {A.seed}・型ごと {A.cells}体", flush=True)
else:
    X, Y, cells = record(A.cells, A.T, 0, A.lo, A.hi)
    print(f"録った：{time.time() - t0:.0f}秒・撃った割合 {Y.mean().item() * 100:.3f}%／周", flush=True)
    nets, MU, SD, rep = bake(X, Y, cells)
    del X, Y
    print(f"焼いた：{time.time() - t0:.0f}秒", flush=True)

# 確かめ：焼くのに使っていない くじ・強さ 0.15〜6倍
Tv = min(A.T, 20000)
inp_v, _ = make_inputs(cells.N, Tv, 11 + 100 * A.seed, A.lo * 0.6, A.hi * 1.5)
S_t = run(cells, inp_v, seed=21 + 100 * A.seed)
S_b = run(cells, inp_v, nets, MU, SD, seed=21 + 100 * A.seed)
# 立ち上がり：入力の強さを 0.5倍 → 2倍 に上げる
# 立ち上がり・落ち方（12-22）：入力を 低い ⇄ 高い に 3秒ずつ、reps 回くり返し、切り替えのたびに揃えて 平均した率から 63% までの ms を測る
lo_s, hi_s = max(A.lo, 0.1), min(A.hi, 2.0)
HALF = int(round(3000 / DT))
Tr = 2 * HALF * A.reps + HALF
lev = torch.full((Tr, 1, 1), lo_s)
for r_ in range(A.reps):
    lev[HALF + 2 * HALF * r_: 2 * HALF + 2 * HALF * r_] = hi_s
inp_r = torch.poisson((torch.tensor([0.24, 0.08, 0.08]) * DT)[None, None, :].expand(Tr, cells.N, 3) * lev,
                      generator=torch.Generator().manual_seed(31 + 100 * A.seed))
St_r = run(cells, inp_r, seed=41 + 100 * A.seed)
Sb_r = run(cells, inp_r, nets, MU, SD, seed=41 + 100 * A.seed)
del inp_r

def rep_tau(S, m, up=True):
    """切り替えの前後を reps 回ぶん揃えて平均 ⇒ 63% までの ms（up：立ち上がり、else 落ち方）"""
    r = S[:, m].float().mean(1)
    segs = []
    for r_ in range(A.reps):
        t0_ = HALF + 2 * HALF * r_ + (0 if up else HALF)
        segs.append(r[t0_ - HALF // 2: t0_ + HALF])
    a_ = torch.stack(segs).mean(0)
    k = max(1, int(round(5.0 / DT)))
    a_ = torch.nn.functional.avg_pool1d(a_[None, None], k, 1, padding=k // 2)[0, 0][: len(segs[0])]
    pre, post = a_[HALF // 4: HALF // 2].mean(), a_[-HALF // 4:].mean()
    d_ = post - pre
    if abs(float(d_)) <= 1e-7:
        return float("nan")
    tail = a_[HALF // 2:]
    hit = torch.nonzero((tail - pre) / d_ >= 0.63)
    return float(hit[0, 0]) * DT if len(hit) else float("nan")

# 一人で撃つ体：入力なし
inp0 = torch.zeros(4000, cells.N, 3)
St_0 = run(cells, inp0, seed=51)
Sb_0 = run(cells, inp0, nets, MU, SD, seed=51)

print(f"確かめ（手本 ／ 焼いた素子。焼くのに使っていない くじ・強さ {A.lo * 0.6:g}〜{A.hi * 1.5:g}倍）", flush=True)
print("  型                        当たり   率Hz（中央）     間隔のばらつき   3ms未満%      立ち上がり ms      落ち方 ms          一人で撃つ体 Hz・ばらつき", flush=True)
for k in range(NT):
    m = (cells.typ == k)
    a, b = stats(S_t, m), stats(S_b, m)
    sa, sb = rep_tau(St_r, m, True), rep_tau(Sb_r, m, True)
    da, db = rep_tau(St_r, m, False), rep_tau(Sb_r, m, False)
    ms = m & cells.selfm
    if ms.any():
        za, zb = stats(St_0, ms), stats(Sb_0, ms)
        selfs = f"{za[0]:5.1f}・{za[1]:.2f} ／ {zb[0]:5.1f}・{zb[1]:.2f}"
    else:
        selfs = "（この型に無し）"
    nm = f"{KIND[P[k]['kind']]} {'一人で撃つ' if P[k]['self'] else str(int(P[k]['tq'])) + 'ms'}"
    print(f"  {nm:<20s} {rep[k]:5.1f}%   {a[0]:5.2f} ／ {b[0]:5.2f}   {a[1]:.2f} ／ {b[1]:.2f}   {a[2]:4.1f} ／ {b[2]:4.1f}   {sa:6.1f} ／ {sb:6.1f}   {da:6.1f} ／ {db:6.1f}   {selfs}", flush=True)

if A.check:
    sys.exit(0)
W1 = torch.stack([n.l1.weight.detach().T for n in nets]).numpy()          # [12, 8, 32]
B1 = torch.stack([n.l1.bias.detach() for n in nets]).numpy()
W2 = torch.stack([n.l2.weight.detach().T for n in nets]).numpy()          # [12, 32, 1]
B2 = torch.stack([n.l2.bias.detach() for n in nets]).numpy()
np.savez(A.out, W1=W1, B1=B1, W2=W2, B2=B2, mu=MU.numpy(), sd=SD.numpy(),
         taus=np.array(TAUS), kinds=np.array(KIND), tth=np.array([p["tth"] for p in P]), self_type=np.array([p["self"] for p in P]), kind_of=np.array([p["kind"] for p in P]), tq=np.array([p["tq"] for p in P]),
         note="genten 素子（焼いた指定：" + " ".join(a for a in sys.argv[1:] if not a.endswith(".npz")) + "。15型：12型 ＋ 一人で撃つ型 3・持っておく長さの型は γ=1）：手本＝速い膜10ms＋持っておく長さ q（型の τ）＋上がって戻る閾＋不応2周（組み表_原点の形_案 §9-1）。入力8＝興奮10ms・細胞体側の抑え10ms・樹状突起側の抑え10ms・自分10ms・自分τ閾・自分2ms・q（興奮の型τの跡）・ずれ")
print(f"保存：{A.out}（{time.time() - t0:.0f}秒）", flush=True)
