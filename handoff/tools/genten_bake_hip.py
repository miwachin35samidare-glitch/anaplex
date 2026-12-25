"""genten_bake_hip — 海馬の体の型（17）を1つ焼いて v9 に足す ⇒ 18型の v11（組み表_本番の網 §4-3、12-25【み】10:05「海馬も足していいけど、音専用になってないよね？」「なら進めていい」）
  口：0 一枚からの入力（どの感覚の体からでも。型の中に感覚の区別は無い）・1 細胞体側の抑え・2 樹状突起側の抑え・3 海馬どうし
  手本：駆動 ＝ 一枚から ＋ 海馬どうし ÷（1 ＋ 0.2×樹状突起側の抑え）− 0.2×細胞体側の抑え ＋ ずれ。膜・閾・不応は ほかの興奮の型と同じ（膜 10ms・閾の上がり 0.4・戻り 30ms・不応 2周）
    ⇒ 見ている間（樹状突起側の抑えが強い）は 一枚からの入力で撃ち、静かな間は 海馬どうしの線で撃てる
  人では：想起のときも同じ体が また撃つ・1回の学習でも起きる（台帳_人の値）。抑えで 覚える／思い出す が切り替わるかは【人では未確認】
  焼く的は 撃った／撃たない のくじでなく 手本の撃つ見込みそのもの（くじの揺れが的に混ざらない。初めの焼き（くじを的）は 見ている間の漏れが 手本 0.0 ／ 焼いた 3.2Hz 残った、12-25）
  素子に入れる 8つの席は 誤差の型と同じ（q の席 ＝ 海馬どうしの跡 10ms）⇒ 1歩の値段は同じ。0〜16 の型は 1つも動かさない
  抑えは --wide 倍（3000）まで見せる：100倍までの焼き（v10）は その先で「抑えるほど撃つ」に化け、網で海馬が7秒 止まらなくなった。外から上限を付けず 焼き直した【み】12-25 17:13「焼き直して」
  使い方：python3 genten_bake_hip.py [--out genten_elem_v11.npz] ／ --check genten_elem_v11.npz --seed 1
"""
import argparse, math, os, sys, time
import numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
ap = argparse.ArgumentParser()
for k, v in dict(base=os.path.join(H, "../data/genten_elem_v9.npz"), out="genten_elem_v11.npz", check="").items(): ap.add_argument("--" + k, default=v)
for k, v in dict(cells=96, T=100000, epochs=180, seed=0, wide=3000).items(): ap.add_argument("--" + k, type=int, default=v)
ap.add_argument("--wfrac", type=float, default=.3); A = ap.parse_args(); torch.manual_seed(2000 + A.seed); N = A.cells; DT = 1.067
BASE = np.array([.24, .08, .08, .24]) * DT; dec = lambda t: math.exp(-DT / t); D5, D2, D10, D30 = dec(5), dec(2), dec(10), dec(30)


class Cells:
    def __init__(s, seed):
        s.off = np.random.default_rng(seed + 7).normal(0, .08, N); s.c = np.zeros((N, 4)); s.x = np.zeros((N, 8)); s.x[:, 7] = s.off; s.v, s.th, s.ref = np.zeros(N), np.ones(N), np.zeros(N)
    def feed(s, i):
        s.c = s.c * D5 + i
        for a, b in ((0, 0), (1, 1), (2, 2), (6, 3)): s.x[:, a] = s.x[:, a] * D10 + (1 - D10) * s.c[:, b]
    def p(s):
        d = s.x[:, 0] + s.x[:, 6] / (1 + .2 * s.c[:, 2]) - .2 * s.c[:, 1] + s.off; s.v = s.v * D10 + (1 - D10) * d
        return np.where(s.ref > 0, 0., .5 / (1 + np.exp(np.clip(-(s.v - s.th) / .06, -60, 60))))
    def after(s, f):
        f = f.astype(float); s.v -= f; s.th = 1 + (s.th - 1) * D30 + .4 * f; s.ref = np.where(f > 0, 2., np.maximum(s.ref - 1, 0))
        for j, d in ((3, D10), (4, D30), (5, D2)): s.x[:, j] = s.x[:, j] * d + (1 - d) * f


def run(inp, seed, net=None, rec=False):
    c = Cells(A.seed * 100); g = np.random.default_rng(seed); T, f = inp; S = np.zeros((T, N), bool); X = np.empty((T, N, 8), np.float32) if rec else None; Q = np.empty((T, N), np.float32) if rec else None
    for t in range(T):
        c.feed(f(t))
        if net is None: p = c.p()
        else: p = 1 / (1 + np.exp(np.clip(-((np.tanh((c.x - net["mu"]) / net["sd"] @ net["W1"] + net["B1"]) @ net["W2"] + net["B2"])[:, 0]), -60, 60)))
        if rec: X[t] = c.x; Q[t] = p
        S[t] = g.random(N) < p; c.after(S[t])
    return (S, X, Q) if rec else S


def mix(T, seed, wide=100):
    """録る入力：一枚から・海馬どうし（0・0.03〜20倍）と 抑え（0.03〜100倍）を 0.1〜2秒ごとに切り替える。見ている間／静かな間 の両方が入る"""
    g = np.random.default_rng(seed); w = np.exp(g.uniform(math.log(.03), 0, N))[:, None]; psw = DT / np.exp(g.uniform(math.log(100), math.log(2000), N)); L = np.zeros((N, 4)); z = np.zeros((N, 4)); a = np.exp(-DT / np.array([50., 500., 3000.])[g.integers(0, 3, N)])[:, None]
    def draw(k):
        q = lambda hi: np.exp(g.uniform(math.log(.03), math.log(hi), k)); m = g.integers(0, 6, k); hi = np.where(g.random(k) < .3, 20., 4.); e = lambda: np.exp(g.uniform(math.log(.03), np.log(hi)))
        ff = np.where(np.isin(m, (0, 1)), 0, e()); rc = np.where(np.isin(m, (0, 2)), 0, e()); i1, i2 = q(100), q(100)
        if wide > 100: i1, i2 = (np.where(g.random(k) < A.wfrac, np.exp(g.uniform(math.log(100), math.log(wide), k)), v) for v in (i1, i2))      # --wfrac の割合だけ 100〜wide 倍。ふだんの強さの濃さは残す
        return np.stack([ff, i1, i2, rc], 1)
    L[:] = draw(N)
    def f(t):
        nonlocal z
        s = g.random(N) < psw
        if s.any(): L[s] = draw(int(s.sum()))
        z = z * a + np.sqrt(1 - a * a) * g.normal(size=(N, 4)) * .3
        return g.poisson(L * BASE * np.exp(z - .045) / w) * w
    return T, f


def flat(lv, T=8000, w=.03): return lambda s: (T, (lambda g: lambda t: g.poisson(np.broadcast_to(np.array(lv) * BASE / w, (N, 4))) * w)(np.random.default_rng(s)))
def check(net):
    print("確かめ（手本 ／ 焼いた素子）　率 Hz　入力は 一枚から・細胞体側の抑え・樹状突起側の抑え・海馬どうし の倍率")
    for nm, lv in (("何も来ない", (0, 1, 1, 0)), ("一枚から 1倍", (1, 1, 1, 0)), ("一枚から 3倍", (3, 1, 1, 0)), ("静か：海馬どうし 1倍", (0, 1, 1, 1)), ("静か：海馬どうし 2倍", (0, 1, 1, 2)), ("静か：海馬どうし 3倍", (0, 1, 1, 3)),
                   ("見ている：海馬どうし 2倍だけ・樹 50倍", (0, 1, 50, 2)), ("見ている：海馬どうし 2倍だけ・樹 100倍", (0, 1, 100, 2)), ("見ている：一枚から 1倍・樹 100倍", (1, 1, 100, 0)), ("見ている：一枚から 1倍 ＋ 海馬どうし 2倍・樹 100倍", (1, 1, 100, 2)), ("一枚から 3倍・細胞体側 20倍", (3, 20, 1, 0))):
        a, b = (run(flat(lv)(700 + A.seed), 5, q)[400:].mean() / DT * 1000 for q in (None, net)); print(f"  {nm}：{a:6.2f} ／ {b:6.2f}", flush=True)


SW = (0, 1, 10, 100, 300, 1000, 3000, 10000)
def grid(net):
    """録った強さの中と外で「抑えるほど撃つ」にならないか（v8 までの誤り）"""
    up = 0.; df = 0.
    for ff, rc in ((0, 2), (1, 0), (1, 2), (4, 0), (4, 8), (12, 24)):
        for port in (1, 2):
            v = []
            for x in SW: lv = [ff, 1, 1, rc]; lv[port] = x; v.append([run(flat(lv, 2500)(900), 6, q)[400:].mean() / DT * 1000 for q in (None, net)])
            v = np.array(v); up = max(up, np.diff(v[:, 1]).max()); df = max(df, np.abs(v[:, 0] - v[:, 1]).max())
            print(f"  一枚 {ff}・海馬どうし {rc}・口{port} を 0,1,10,100,300,1000,3000,10000倍：手本 " + " ".join(f"{q:.0f}" for q in v[:, 0]) + " ／ 焼いた " + " ".join(f"{q:.0f}" for q in v[:, 1]), flush=True)
    print(f"抑えて増える いちばん {up:.1f}Hz・手本との差 最大 {df:.1f}Hz", flush=True)


t0 = time.time()
if A.check:
    d = np.load(A.check); net = {k: d[k][17].astype(float) for k in ("W1", "B1", "W2", "B2", "mu", "sd")}
    import genten_elem as GE
    T, f = mix(6000, 500 + A.seed); I = np.stack([f(t) for t in range(T)]); a = run((T, lambda t: I[t]), 77, net); el = GE.Elements(A.check, np.full(N, 17), "cpu", offset=Cells(A.seed * 100).off, compile=False, form="block", layout="inter", seg=48, ports=4)
    g = np.random.default_rng(77); o = torch.zeros(N, dtype=torch.bool); bad = 0
    for t in range(T): el.step(torch.tensor(I[t], dtype=torch.float32).reshape(-1), torch.tensor(g.random(N)), o); bad += int((o.numpy() ^ a[t]).sum())
    print(f"網の部品と同じか：違う撃ち {bad:,}／{int(a.sum()):,}"); check(net); grid(net); sys.exit(0)
S, X, Q = run(mix(A.T, 1 + A.seed, A.wide), 99 + A.seed, rec=True); print(f"録った：{time.time() - t0:.0f}秒・撃った率 {S.mean() / DT * 1000:.1f}Hz", flush=True)
x = torch.tensor(X.reshape(-1, 8)); y = torch.tensor(Q.reshape(-1)); mu, sd = x.mean(0), x.std(0).clamp(min=1e-6)
if A.wide > 100: k = (x[:, 1] < 45) & (x[:, 2] < 45); mu, sd = x[k].mean(0), x[k].std(0).clamp(min=1e-6)                                      # 物差しは ふだんの強さの側で取る（広い側で取ると ふだんの差がつぶれる）
x = (x - mu) / sd
l1, l2 = torch.nn.Linear(8, 32), torch.nn.Linear(32, 1)
L = torch.nn.functional.binary_cross_entropy_with_logits; opt = torch.optim.Adam([*l1.parameters(), *l2.parameters()], lr=3e-3); idx = torch.randperm(len(y)); cut = int(len(y) * .8); tr, va = idx[:cut], idx[cut:]
for ep in range(A.epochs):
    for q in opt.param_groups: q["lr"] = 3e-5 + (3e-3 - 3e-5) * .5 * (1 + math.cos(math.pi * ep / A.epochs))
    pr = tr[torch.randperm(len(tr))]
    for b in range(0, len(pr), 8192): i = pr[b:b + 8192]; loss = L(l2(torch.tanh(l1(x[i])))[:, 0], y[i]); opt.zero_grad(); loss.backward(); opt.step()
    if ep % 30 == 29: print(f"  {ep + 1}回 {time.time() - t0:.0f}秒 {float(loss.detach()):.4f}", flush=True)
with torch.no_grad(): r = float(y[va].mean()); l0 = -(r * math.log(r) + (1 - r) * math.log(1 - r)); print(f"焼いた：当たり {(1 - float(L(l2(torch.tanh(l1(x[va])))[:, 0], y[va])) / l0) * 100:.1f}%・{time.time() - t0:.0f}秒", flush=True)
net = dict(zip(("W1", "B1", "W2", "B2", "mu", "sd"), (v.detach().numpy() for v in (l1.weight.T, l1.bias, l2.weight.T, l2.bias, mu, sd)))); b = np.load(A.base); assert b["W1"].shape == (17, 8, 32)
o = {k: np.concatenate([b[k], net[k][None].astype(b[k].dtype)]) for k in net}
np.savez(A.out, **o, taus=b["taus"], kinds=b["kinds"], tth=np.r_[b["tth"], 30.], self_type=np.r_[b["self_type"], False], kind_of=np.r_[b["kind_of"], 0], tq=np.r_[b["tq"], 10.], tc=np.r_[b["tc"], 10.], pred=np.r_[b["pred"], True], note=str(b["note"]) + f" ／ v11：海馬の型（17、口3 ＝ 海馬どうし・樹状突起側の抑えで割る）を genten_bake_hip で足した（--epochs {A.epochs} --wide {A.wide} --wfrac {A.wfrac} --T {A.T} --seed {A.seed}）。0〜16 は v9 のまま")
check({k: v.astype(float) for k, v in net.items()})
