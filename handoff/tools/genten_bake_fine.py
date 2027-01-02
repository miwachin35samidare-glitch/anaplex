"""genten_bake_fine — 素子を、育った網が実際に使う強さで 手本どおりになるまで 焼き直す（v12。01-02 22時。組み表_部屋_案 §33）
  なぜ：v9〜v11 は 録る強さを 興奮20倍・抑え100倍まで広げた代わりに、ふだんの弱い所が粗くなった。育った本番の網で 誤差・来ない の撃ちの 9割・来た の半分が「手本なら撃たない時」、抑え（細）300ms は 入力に応えていなかった（data/arkhe_genten_read_elem_0102.txt）
  変えた所（手本の式・8→32→1 の形・素子に入れる 8つ は 前のまま ⇒ 1歩の時間は同じ）
    ① 的を 撃った／撃たない のくじでなく 手本の見込みそのもの（v11 の海馬の型と同じ） ② 録る入力：7割は 網の中と同じ帯（抑えの強さは体ごとに広く、興奮は 率が 0.05〜20Hz になるよう 自動で合わせる。揺れの速さ 20ms〜1秒・急な切り替え・粒 .01〜.3）、3割は 広い帯（興奮 20倍・抑え 100倍。そのうち 35% は 興奮 70倍・抑え 14000倍まで。強い抑えの先で 逆に撃つ型 12 の穴を ふさぐ） ③ 長く学ぶ・弱く撃つ体ほど重く見る（√(3Hz ÷ 目標)）
  海馬の型（17）は v11 のまま
  python3 genten_bake_fine.py [型 カンマ区切り。無ければ 0〜16] [--out …npz] [--ep 60]"""
import argparse, math, os, sys, time
import numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); DT = 10.67 / 10; dc = lambda t: np.exp(-DT / np.asarray(t, float)); SL, DTH = [.06, .04, .05], [.4, .15, .25]


class Cells:
    """1つの型の体 n 個。本物の手本（膜・閾・不応）と 素子に入れる 8つ"""
    def __init__(s, d, tp, n, g):
        k = int(d["kind_of"][tp]); s.tp, s.n, s.slf = tp, n, bool(d["self_type"][tp]); tq = float(d["tq"][tp]); s.sl, s.dth = SL[k], 1. if s.slf else DTH[k]; s.fast = (tq <= 10 or s.slf) and tp < 15; s.tth = dc(d["tth"][tp]); s.d0, s.dq = dc(d["tc"][tp]), dc(tq); s.off = g.normal(0, .08, n) + 1.1 * s.slf
        s.c = np.zeros((n, 4)); s.x = np.zeros((n, 8)); s.x[:, 7] = s.off; s.v, s.th, s.ref = np.zeros(n), np.ones(n), np.zeros(n)
    def feed(s, i):
        s.c = s.c * dc(5) + i; x, c = s.x, s.c; x[:, 0] = x[:, 0] * s.d0 + (1 - s.d0) * c[:, 0]; x[:, 1:3] = x[:, 1:3] * dc(10) + (1 - dc(10)) * c[:, 1:3]; x[:, 6] = x[:, 6] * s.dq + (1 - s.dq) * c[:, 3 if s.tp >= 15 else 0]
    def p(s):
        x, c = s.x, s.c; dr = (1 if s.tp == 15 else -1) * (x[:, 0] - x[:, 6] / (1 + .2 * c[:, 2])) if s.tp >= 15 else c[:, 0] / (1 + .2 * c[:, 2]) if s.fast else x[:, 6] / (1 + .2 * x[:, 2])
        s.v = s.v * dc(10) + (1 - dc(10)) * (dr - .2 * c[:, 1] + s.off); return np.where(s.ref > 0, 0., .5 / (1 + np.exp(np.clip(-(s.v - s.th) / s.sl, -60, 60))))
    def after(s, f):
        f = f.astype(float); s.v -= f; s.th = 1 + (s.th - 1) * s.tth + s.dth * f; s.ref = np.where(f > 0, 2., np.maximum(s.ref - 1, 0)); x = s.x
        for j, q in ((3, dc(10)), (4, s.tth), (5, dc(2))): x[:, j] = x[:, j] * q + (1 - q) * f


class Life:
    """網の中と同じ帯の入力。興奮は 率が 体ごとの目標に寄るように ゆっくり合わせる（網の中の 総量の上下と同じ役）"""
    def __init__(s, tp, n, g, wide):
        lu = lambda a, b, *q: np.exp(g.uniform(math.log(a), math.log(b), q or n)); s.tp, s.n, s.g, s.wide = tp, n, g, wide; inh = tp in range(4, 12) or tp in (13, 14)
        s.w = lu(.01, .3)[:, None]; s.a = dc(lu(20, 1000, n, 4)); s.amp = g.uniform(.1, 1., (n, 1)); s.z = g.normal(size=(n, 4)); s.psw = DT / lu(100, 2000); s.k = np.ones((n, 4)); s.goal = lu(.05, 20); s.r = s.goal.copy()
        s.lv = np.stack([np.full(n, .3), np.where(inh & (g.random(n) < .7), 0, lu(.05, 20)), np.where(inh & (g.random(n) < .7), 0, lu(.05, 20)), lu(.1, 1.5) * .3], 1) * .2; s.drive = 3 if tp == 16 else 0
        if tp >= 15: s.lv[:, 3 - s.drive] = lu(.02, 2.) * .2
    def __call__(s, t):
        g = s.g; s.z = s.z * s.a + np.sqrt(1 - s.a ** 2) * g.normal(size=(s.n, 4)); sw = g.random(s.n) < s.psw
        if sw.any():
            m = int(sw.sum()); s.k[sw] = np.where(g.random((m, 4)) < .25, 0., np.exp(g.normal(0, .7, (m, 4))))
            if s.wide: hi = np.where(g.random((m, 4)) < .35, [70., 14000., 14000., 70.], [20., 100., 100., 20.]); s.lv[sw] = np.exp(g.uniform(np.log([.03, .03, .03, .03]), np.log(hi))) * np.array([.24, .08, .08, .24])
        lam = s.lv * np.exp(s.amp * s.z - s.amp ** 2 / 2) * (1 if s.wide else s.k); return g.poisson(np.minimum(lam * DT / s.w, 1e6)) * s.w
    def after(s, f, t, T):
        if s.wide: return
        s.r += (f * 1000 / DT - s.r) * DT / 1500; s.lv[:, s.drive] *= np.exp(np.clip((s.goal - s.r) / s.goal, -1, 1) * (.006 if t < T / 3 else .0008)); np.clip(s.lv[:, s.drive], .002, 8, out=s.lv[:, s.drive])


def record(d, tp, n, T, seed, wide, net=None):
    """⇒ 8つ・手本の見込み（始めの 1/3 は捨て、5周ごと）。net を渡すと その素子の撃ちで回す（手本は横に並べる）"""
    g = np.random.default_rng(seed); c = Cells(d, tp, n, g); L = Life(tp, n, g, wide); X, Y, Z = [], [], []
    for t in range(T):
        c.feed(L(t)); p = c.p(); b = p if net is None else net(c.x); f = g.random(n) < b
        if t > T // 3 and t % 5 == 0: X.append(c.x.astype(np.float32)); Y.append(p.astype(np.float32)); Z.append(b.astype(np.float32))
        c.after(f); L.after(f, t, T)
    X = np.stack(X); return (X, np.stack(Y), np.stack(Z)) if net is not None else (X, np.stack(Y), np.broadcast_to(np.clip(np.sqrt(3 / L.goal), .4, 5), X.shape[:2]))


def asnet(W1, B1, W2, B2, mu, sd): return lambda x: 1 / (1 + np.exp(np.clip(-((np.tanh((x - mu) / sd @ W1 + B1) @ W2)[:, 0] + B2.reshape(-1)[0]), -60, 60)))


def score(p, b):
    """手本 p・素子 b の見込み ⇒ 率・相関・もれ・足りない（手本が撃つ所で 出なかった分）"""
    h = 1000 / DT; return f"手本 {p.mean() * h:5.2f}Hz・素子 {b.mean() * h:5.2f}Hz・相関 {np.corrcoef(p.ravel(), b.ravel())[0, 1]:.2f}・もれ {b[p * h < .3].sum() / max(b.sum(), 1e-9):.0%}"


def bake(d, tp, a, seed=0):
    t0 = time.time(); q = [record(d, tp, a.n, a.T, 1000 * tp + seed + j, w) for j, w in ((0, False), (1, False), (2, True))]; X = np.concatenate([x[0].reshape(-1, 8) for x in q]); Y = np.concatenate([x[1].reshape(-1) for x in q]); m = len(X) * 2 // 3
    W = np.r_[np.concatenate([x[2].reshape(-1) for x in q[:2]]), np.full(len(X) - m, .15)]; mu = X[:m].mean(0); sd = X[:m].std(0).clip(1e-3); torch.manual_seed(tp + seed); x = torch.from_numpy(((X - mu) / sd).astype(np.float32)); y = torch.from_numpy(Y); w = torch.from_numpy(W.astype(np.float32))
    W1 = torch.nn.Parameter(torch.randn(8, 32) * .6); B1 = torch.nn.Parameter(torch.randn(32) * 1.); W2 = torch.nn.Parameter(torch.randn(32, 1) * .3); B2 = torch.nn.Parameter(torch.tensor([-5.])); P_ = [W1, B1, W2, B2]; B = 16384; nb = len(x) // B; opt = torch.optim.Adam(P_, lr=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-2, total_steps=a.ep * nb, pct_start=.1, final_div_factor=300)
    for ep in range(a.ep):
        o = torch.randperm(len(x))
        for i in range(nb):
            k = o[i * B: (i + 1) * B]; l = (torch.nn.functional.binary_cross_entropy_with_logits((torch.tanh(x[k] @ W1 + B1) @ W2)[:, 0] + B2, y[k], reduction="none") * w[k]).mean(); opt.zero_grad(); l.backward(); opt.step(); sch.step()
    N = dict(W1=W1, B1=B1, W2=W2, B2=B2); N = {k: v.detach().numpy().astype(np.float64) for k, v in N.items()}; N.update(mu=mu.astype(np.float64), sd=sd.astype(np.float64)); return N, time.time() - t0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("types", nargs="?", default=",".join(map(str, range(17)))); ap.add_argument("--base", default=f"{H}/../data/genten_elem_v11.npz"); ap.add_argument("--out", default=f"{H}/../data/genten_elem_v12.npz"); ap.add_argument("--ep", type=int, default=60); ap.add_argument("--n", type=int, default=200); ap.add_argument("--T", type=int, default=24000); a = ap.parse_args(); d = {k: v.copy() for k, v in np.load(a.base).items()}; torch.set_num_threads(2)
    for tp in map(int, a.types.split(",")):
        old = asnet(*(d[k][tp].astype(np.float64) for k in ("W1", "B1", "W2", "B2", "mu", "sd"))); N, sec = bake(d, tp, a); new = asnet(*(N[k] for k in ("W1", "B1", "W2", "B2", "mu", "sd")))
        (_, p0, b0), (_, p1, b1) = (record(d, tp, 200, 15000, 77 + tp, False, q) for q in (old, new)); print(f"型{tp:2d}（{sec:.0f}秒）｜前 {score(p0, b0)} ｜ 新 {score(p1, b1)}", flush=True)
        for k in ("W1", "B1", "W2", "B2", "mu", "sd"): d[k][tp] = N[k].reshape(d[k][tp].shape)
        d["note"] = np.array(str(np.load(a.base)["note"]) + " ／ v12：0〜16 を genten_bake_fine で焼き直し（的は手本の見込み・網の中の帯を厚く）。17 は v11 のまま"); np.savez(a.out, **d)


if __name__ == "__main__": main()
