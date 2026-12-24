"""genten_bake_err — 誤差の体の型（来た・来ない）を焼いて、今の素子 v7b に足す（組み表_原点の形_案 §9-1 の「抜け」、12-24）
  v7b の 15型は 1つも動かさない（数をそのまま写す）。足すのは 2型だけ ⇒ 17型
  口は 4本：0 下からの実際（細胞体への興奮）・1 細胞体側の抑え・2 樹状突起側の抑え・3 上からの予測（樹状突起への興奮）
  手本：来た ＝ 実際 − 予測、来ない ＝ 予測 − 実際 が 閾を越えたら撃つ。予測は 樹状突起側の抑えで割られる（予測の通し止め）
    比べる跡は 実際も予測も 同じ速さ（--tc）。膜 10ms・閾の上がり 0.4・戻り 30ms・傾き 0.06・不応 2周 は 興奮の型と同じ
    比べる的は 0.5 の線引きでなく、表現の体と同じ閾 1（入力 1倍の実際だけで 撃つ強さ）
  素子に入れる 8つ（形 8 → 32 → 1 のまま ⇒ 1歩の時間は変わらない）：実際の跡 tc・細胞体側の抑え 10ms・樹状突起側の抑え 10ms・自分 10ms・自分 30ms・自分 2ms・
    予測の跡 tc（ほかの型で「持っておく跡 q」が座る席）・体ごとのずれ
  録る入力：実際と予測の強さを 急に切り替える（両方なし・実際だけ・予測だけ・見込みどおり・見込みが半分／1.5倍・ばらばら）。1本の重さは体ごとに 0.03〜1（対数で一様）
    ⟸ 差で撃つ体は 入力の粒の粗さがそのまま誤りの撃ちになるので、網の細い線の粒も録る
  使い方：python3 genten_bake_err.py --base genten_elem_v7b.npz --out genten_elem_v8.npz   ／ 確かめだけ --check genten_elem_v8.npz --seed 1
"""
import argparse, math, os, sys, time
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="genten_elem_v7b.npz")
ap.add_argument("--out", default="genten_elem_v8.npz")
ap.add_argument("--check", default="")
ap.add_argument("--cells", type=int, default=64)
ap.add_argument("--T", type=int, default=120000)
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--tc", type=float, default=30.0)   # 【測】手本だけで 12-24：予測の 10ms のずれで 撃つ率 10ms 3.4Hz・30ms 0.4Hz・50ms 0.02Hz、20ms のずれで 9.5・5〜6・2〜3Hz

ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--wide", type=float, default=4)     # 録る強さの上（実際・予測）。抑えは 4 なら 4倍まで・それより広ければ その5倍まで（v9、12-24）
A = ap.parse_args()
torch.manual_seed(1000 + A.seed)
DT = 10.67 / 10
NAME = ["来た", "来ない"]
BASE = np.array([0.24, 0.08, 0.08, 0.24]) * DT          # 1周あたりの量（口 0〜3、強さ 1倍）
dec = lambda t: math.exp(-DT / t)
D5, D2, D10, DTH = dec(5.0), dec(2.0), dec(10.0), dec(30.0)


class Cells:
    """2型 × n 体。順は genten_bake と同じ：着いた入力 → 5ms の電流 → 跡 → 撃つ → 自分の跡"""
    def __init__(self, n, seed, tc):
        self.N = 2 * n
        self.sgn = np.repeat([1.0, -1.0], n)
        self.off = np.random.default_rng(seed + 7).normal(0, 0.08, self.N)
        self.dc = dec(tc)
        self.cur = np.zeros((self.N, 4)); self.x = np.zeros((self.N, 8), np.float64); self.x[:, 7] = self.off
        self.v, self.th, self.ref = np.zeros(self.N), np.ones(self.N), np.zeros(self.N)

    def feed(self, inp):
        self.cur = self.cur * D5 + inp
        x, c = self.x, self.cur
        x[:, 0] = x[:, 0] * self.dc + (1 - self.dc) * c[:, 0]
        x[:, 1:3] = x[:, 1:3] * D10 + (1 - D10) * c[:, 1:3]
        x[:, 6] = x[:, 6] * self.dc + (1 - self.dc) * c[:, 3]

    def teacher_p(self):
        x, c = self.x, self.cur
        drive = self.sgn * (x[:, 0] - x[:, 6] / (1 + 0.2 * c[:, 2])) - 0.2 * c[:, 1] + self.off
        self.v = self.v * D10 + (1 - D10) * drive
        p = 0.5 / (1 + np.exp(np.clip(-(self.v - self.th) / 0.06, -60, 60)))
        return np.where(self.ref > 0, 0.0, p)

    def after(self, s):
        s = s.astype(np.float64); x = self.x
        self.v = self.v - s
        self.th = 1 + (self.th - 1) * DTH + 0.4 * s
        self.ref = np.where(s > 0, 2.0, np.maximum(self.ref - 1, 0))
        for j, d in ((3, D10), (4, DTH), (5, D2)):
            x[:, j] = x[:, j] * d + (1 - d) * s


def run(inp, seed, nets=None, record=False):
    """inp：t → [N,4]。撃った [T,N]（record なら 素子に入れる 8つも）"""
    c = Cells(A.cells, A.seed * 100, A.tc)
    g = np.random.default_rng(seed)
    T = inp[0]; S = np.zeros((T, c.N), bool)
    X = np.empty((T, c.N, 8), np.float32) if record else None
    for t in range(T):
        c.feed(inp[1](t))
        if nets is None:
            p = c.teacher_p()
        else:
            f = (c.x.reshape(2, -1, 8) - nets["mu"][:, None]) / nets["sd"][:, None]
            lg = np.tanh(f @ nets["W1"] + nets["B1"][:, None]) @ nets["W2"] + nets["B2"][:, None]
            p = 1 / (1 + np.exp(np.clip(-lg.reshape(-1), -60, 60)))
        if record:
            X[t] = c.x
        S[t] = g.random(c.N) < p
        c.after(S[t])
    return (S, X) if record else S


def train_inputs(T, seed):
    g = np.random.default_rng(seed); N = 2 * A.cells
    w = np.exp(g.uniform(math.log(0.03), 0, N))[:, None]
    inh = np.exp(g.uniform(math.log(0.03), math.log(A.wide * (5 if A.wide > 4 else 1)), (N, 2)))
    a_ou = np.exp(-DT / np.array([50.0, 500.0, 3000.0])[g.integers(0, 3, N)])
    st = dict(z=np.zeros((N, 4)), a=np.zeros(N), p=np.zeros(N), i=np.ones((N, 2)))
    p_sw = DT / np.exp(g.uniform(math.log(100), math.log(2000), N))

    def draw(k):
        lv = lambda m: np.exp(g.uniform(math.log(0.03), math.log(A.wide), m))
        a, p, mode = lv(k), lv(k), g.integers(0, 7, k)
        p = np.choose(mode, [np.zeros(k), np.zeros(k), p, a, a * 0.5, a * 1.5, p])
        a = np.where((mode == 0) | (mode == 2), 0.0, a)
        return a, p
    st["a"], st["p"] = draw(N)

    def f(t):
        sw = g.random(N) < p_sw
        if sw.any():
            st["a"][sw], st["p"][sw] = draw(int(sw.sum()))
            st["i"][sw] = np.where(g.random((int(sw.sum()), 2)) < 0.5, 1.8, 0.2)
        st["z"] = st["z"] * a_ou[:, None] + np.sqrt(1 - a_ou[:, None] ** 2) * g.normal(size=(N, 4)) * 0.3
        lam = np.concatenate([st["a"][:, None], inh * st["i"], st["p"][:, None]], 1) * BASE * np.exp(st["z"] - 0.045)
        return g.poisson(lam / w) * w
    return T, f


def bake(X, Y):
    out = {k: [] for k in ("W1", "B1", "W2", "B2", "mu", "sd")}
    for k in range(2):
        sl = slice(k * A.cells, (k + 1) * A.cells)
        x = torch.tensor(X[:, sl].reshape(-1, 8)); y = torch.tensor(Y[:, sl].reshape(-1), dtype=torch.float32)
        mu, sd = x.mean(0), x.std(0).clamp(min=1e-6)
        x = (x - mu) / sd
        l1, l2 = torch.nn.Linear(8, 32), torch.nn.Linear(32, 1)
        net = lambda q: l2(torch.tanh(l1(q)))[:, 0]
        lossf = torch.nn.functional.binary_cross_entropy_with_logits
        opt = torch.optim.Adam([*l1.parameters(), *l2.parameters()], lr=3e-3)
        idx = torch.randperm(len(y)); cut = int(len(y) * 0.8); tr, va = idx[:cut], idx[cut:]
        for ep in range(A.epochs):
            for q in opt.param_groups:
                q["lr"] = 3e-3 if ep < A.epochs * 2 // 3 else 5e-4      # 終わりの 1/3 は 小さく動かす
            pr = tr[torch.randperm(len(tr))]
            for b in range(0, len(pr), 8192):
                i = pr[b:b + 8192]
                loss = lossf(net(x[i]), y[i]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            r = float(y[va].mean()); l0 = -(r * math.log(r) + (1 - r) * math.log(1 - r)); lv = float(lossf(net(x[va]), y[va]))
        print(f"  焼いた {NAME[k]}：当たり {(l0 - lv) / l0 * 100:.1f}%・撃った率 {r / DT * 1000:.1f}Hz", flush=True)
        for nm, v in zip(out, (l1.weight.T, l1.bias, l2.weight.T, l2.bias, mu, sd)):
            out[nm].append(v.detach().numpy())
    return {k: np.stack(v) for k, v in out.items()}


def level(a, p, i=(1.0, 1.0), w=0.03, T=8000):
    """決まった強さの入力。a・p は 数か t → 数。くじの種を渡すと 毎回同じ入力ができる"""
    fa, fp = (q if callable(q) else (lambda t, q=q: q) for q in (a, p))

    def mk(seed):
        g = np.random.default_rng(seed)
        return T, lambda t: g.poisson(np.broadcast_to(np.array([fa(t), i[0], i[1], fp(t)]) * BASE / w, (2 * A.cells, 4))) * w
    return mk


def stat(S, k):
    s = S[400:, k * A.cells:(k + 1) * A.cells]
    isi = [np.diff(np.nonzero(s[:, j])[0]) * DT for j in range(s.shape[1])]
    isi = [q for q in isi if len(q) > 5]
    cv = np.median([q.std() / q.mean() for q in isi]) if isi else float("nan")
    sh = np.mean(np.concatenate(isi) < 3.0) * 100 if isi else float("nan")
    return s.mean() / DT * 1000, cv, sh


def check(nets):
    burst = lambda lag: (lambda t: 3.0 * (((t * DT - lag) % 300) < 100))
    C = [("何も来ない", level(0, 0)), ("実際だけ 1倍", level(1, 0)), ("実際だけ 3倍", level(3, 0)), ("予測だけ 1倍", level(0, 1)), ("予測だけ 3倍", level(0, 3)),
         ("見込みどおり 1倍", level(1, 1)), ("見込みどおり 3倍", level(3, 3)), ("見込みどおり 3倍・粒 0.3", level(3, 3, w=0.3)),
         ("見込みが半分（3 と 1.5）", level(3, 1.5)), ("見込みすぎ（1.5 と 3）", level(1.5, 3)),
         ("見込みどおり 3倍・予測を止める抑え 10倍", level(3, 3, i=(1, 10))), ("実際だけ 3倍・細胞体側の抑え 5倍", level(3, 0, i=(5, 1))),
         ("山 100ms・見込みどおり", level(burst(0), burst(0))), ("山・予測が 20ms 早い", level(burst(0), burst(-20))), ("山・予測が 20ms 遅い", level(burst(0), burst(20))),
         ("山・予測なし", level(burst(0), 0)), ("山・来ない", level(0, burst(0)))]
    print(f"確かめ（くじ {A.seed}。手本 ／ 焼いた素子）　　率 Hz ・ 間隔のばらつき ・ 3ms 未満 %", flush=True)
    for j, (nm, mk) in enumerate(C):
        a, b = (run(mk(7000 + 100 * A.seed + j), 31 + j, q) for q in (None, nets))
        t = []
        for k in range(2):
            x, y = stat(a, k), stat(b, k)
            t.append(f"{NAME[k]} {x[0]:6.2f} ／ {y[0]:6.2f} ・ {x[1]:.2f} ／ {y[1]:.2f} ・ {x[2]:.1f} ／ {y[2]:.1f}")
        print(f"  {nm}： " + "  ｜  ".join(t), flush=True)


t0 = time.time()
if A.check:
    d = np.load(A.check); A.tc = float(d["tc"][-1])
    nets = {k: d[k][15:17].astype(np.float64) for k in ("W1", "B1", "W2", "B2", "mu", "sd")}
    # 網に入れる部品（genten_elem）に 同じ入力・同じくじ を入れて、撃ちが 1つずつ一致するか（網での回し方。誤りの多い 混ぜた入力で）
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import genten_elem as GE
    T, f = train_inputs(8000, 500 + A.seed); I = np.stack([f(t) for t in range(T)])
    a = run((T, lambda t: I[t]), 77, nets)
    typ = np.repeat([15, 16], A.cells); off = Cells(A.cells, A.seed * 100, A.tc).off
    for form in ("block", "fused"):
        for lay in ("block", "inter"):
            el = GE.Elements(A.check, typ, "cpu", offset=off, compile=False, form=form, layout=lay, seg=50, ports=4)
            g = np.random.default_rng(77); o = torch.zeros(len(typ), dtype=torch.bool); bad = 0
            for t in range(T):
                x = torch.tensor(I[t] if lay == "inter" else I[t].T.copy(), dtype=torch.float32).reshape(-1)
                el.step(x, torch.tensor(g.random(len(typ)), dtype=torch.float64), o); bad += int((o.numpy() ^ a[t]).sum())
            print(f"網の部品と同じか（{form}・{lay}）：違う撃ち {bad:,}／{int(a.sum()):,}", flush=True)
    check(nets)
    sys.exit(0)
print(f"誤差の体を焼く：比べる跡 {A.tc:g}ms・型ごと {A.cells}体 × {A.T * DT / 1000:.0f}秒・学び {A.epochs}回", flush=True)
S, X = run(train_inputs(A.T, 1 + A.seed), 99 + A.seed, record=True)
print(f"録った：{time.time() - t0:.0f}秒", flush=True)
nets = bake(X, S); del X
print(f"焼いた：{time.time() - t0:.0f}秒", flush=True)
b = np.load(A.base)
assert b["W1"].shape == (15, 8, 32)
o = {k: np.concatenate([b[k], nets[k].astype(b[k].dtype)]) for k in ("W1", "B1", "W2", "B2", "mu", "sd")}
np.savez(A.out, **o, taus=b["taus"], kinds=b["kinds"], tth=np.concatenate([b["tth"], [30.0, 30.0]]), self_type=np.concatenate([b["self_type"], [False, False]]),
         kind_of=np.concatenate([b["kind_of"], [0, 0]]), tq=np.concatenate([b["tq"], [A.tc, A.tc]]), tc=np.concatenate([np.full(15, 10.0), [A.tc, A.tc]]),
         pred=np.array([False] * 15 + [True, True]),
         note=str(b["note"]) + f" ／ v8：誤差の体 2型（15 来た・16 来ない、比べる跡 {A.tc:g}ms）を genten_bake_err で足した。0〜14 は {os.path.basename(A.base)} のまま")
print(f"保存：{A.out}（{time.time() - t0:.0f}秒）", flush=True)
check({k: v.astype(np.float64) for k, v in nets.items()})
