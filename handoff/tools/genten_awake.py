"""genten_awake — 網の動きが「眠っているとき」か「起きているとき」かを見る物差し（12-25【み】10:05「眠っているときの動きでなく、覚醒時の動きが出ているなら置かなくていいよ」）
  眠り（徐波）の印 ＝ 広い範囲の体が そろって黙る間（50ms〜）が くり返し来て、間に そろって撃つ【ヒト】Nir 2011 10.1016/j.neuron.2011.02.043（要旨）
  出すもの（全体と、一枚を 4×4 に分けた所ごと）：
    黙る間%   10ms ごとの撃ちの数が 平均の1割未満の間が 50ms 以上続いた時間の割合
    回/秒     その間が来る回数
    揺れ      10ms ごとの撃ちの数の ばらつき（分散÷平均）を、体ごとに時刻をずらした（そろいだけ壊した）列で割ったもの。1 ＝ ばらばら
    山        0.3〜1.5Hz の揺れの強さが 全部（0.3〜45Hz）に占める割合 ÷ ずらした列の同じ値
    静まり方  音を止めた直後の 0.5秒と、そのあとの率（起きているなら 0 に落ちない）
  物差しそのものの確かめ：--self で 作りものの「起きている列」と「眠りの列（1秒に約1回 300ms 黙る）」を分けられるか
  使い方：python3 genten_awake.py --self ／ python3 genten_awake.py --teach 1 --sec 240 --seed 0 …（引数は genten_carve と同じ）
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
DT = 1.067


def _runs(b, m):
    e = np.flatnonzero(np.diff(np.r_[0, b.astype(int), 0])); a, z = e[::2], e[1::2]; k = z - a >= m
    return int((z - a)[k].sum()), int(k.sum())


def awake(S, X, Y, seed=0, grid=4):
    """S [周, 体] 0/1、X・Y は住所（0〜1）"""
    T = len(S) // 9 * 9; C = S[:T].reshape(-1, 9, S.shape[1]).sum(1).astype(np.float32); g = np.random.default_rng(seed)   # 9周 ＝ 9.6ms
    Z = np.stack([np.roll(C[:, i], g.integers(len(C))) for i in range(C.shape[1])], 1); bs = 9 * DT / 1000; m = int(np.ceil(.05 / bs))
    def one(q, z):
        off, k = _runs(q < .1 * q.mean(), m); f = np.fft.rfftfreq(len(q), bs); P = lambda v: np.abs(np.fft.rfft(v - v.mean())) ** 2; lo, al = (f >= .3) & (f <= 1.5), (f >= .3) & (f <= 45)
        a, b = P(q), P(z)
        return off / len(q) * 100, k / (len(q) * bs), (q.var() / q.mean()) / (z.var() / z.mean()), (a[lo].sum() / a[al].sum()) / (b[lo].sum() / b[al].sum())
    o = {"率": float(C.mean() / bs)}; w = one(C.sum(1), Z.sum(1)); cell = np.minimum((X * grid).astype(int), grid - 1) + grid * np.minimum((Y * grid).astype(int), grid - 1); L = []
    for c in range(grid * grid):
        i = np.flatnonzero(cell == c)
        if len(i) >= 20 and C[:, i].sum(1).mean() > 1: L.append(one(C[:, i].sum(1), Z[:, i].sum(1)) + (one(Z[:, i].sum(1), Z[:, i].sum(1))[0],))
    L = np.array(L) if L else np.full((1, 5), np.nan)
    for j, k in enumerate(("黙る間%", "回/秒", "揺れ", "山")): o["全体 " + k] = float(w[j]); o["所 " + k] = float(L[:, j].mean())
    o["所 黙る間%（ずらした列）"] = float(L[:, 4].mean()); o["測れた所"] = len(L)
    return o


show = lambda nm, o: print(f"{nm}：" + "・".join(f"{k} {v:.3g}" for k, v in o.items()), flush=True)
if __name__ == "__main__":
    if "--self" in sys.argv:
        g = np.random.default_rng(0); n, T = 960, 56000; X, Y = g.random(n), g.random(n); p = np.exp(g.normal(-.5, 1, n)); p *= 3.3 * DT / 1000 / p.mean(); t = np.arange(T) * DT / 1000
        show("作りもの 起きている（ばらばら）", awake(g.random((T, n)) < p, X, Y))
        up = np.sin(2 * np.pi * np.cumsum(.8 + .2 * np.sin(t)) * DT / 1000) > -.6
        show("作りもの 眠り（約1Hz で そろって黙る）", awake(g.random((T, n)) < p * up[:, None] / up.mean(), X, Y))
        sys.exit(0)
    import genten_carve as C
    A = C.A; nR = C.nR; X, Y = C.X[:nR] / A.W, C.Y[:nR] / A.H; rg = np.random.default_rng(100 + A.seed); k = int(60000 / DT / C.CYC) * C.CYC
    def look(nm):
        keep = {q: C.K[q].copy() for q in ("rate", "yf", "amean", "srate")}
        _, _, s = C.words(60, rg, 0., True); a = C.go(C.bands(s, rg, False), False, True)[0]; b = C.go(np.zeros((56000, C.NBT), np.uint8), False, True)[0]
        for q, v in keep.items(): C.K[q][:] = v
        h = int(500 / DT); r = lambda x: x[:, :nR].mean() / DT * 1000
        show(f"乱数{A.seed} {nm} 音あり", awake(a[:, :nR], X, Y)); show(f"乱数{A.seed} {nm} 音なし", awake(b[2 * h:, :nR], X, Y)); print(f"乱数{A.seed} {nm} 音を止めて 0〜0.5秒 {r(b[:h]):.2f}Hz・30〜60秒 {r(b[28000:]):.2f}Hz", flush=True)
    C.go(C.bands(C.words(3, rg)[2], rg), True); look("学ぶ前"); C.go(C.bands(C.words(A.sec, rg)[2], rg), True); look(f"{A.sec:.0f}秒 学んだあと")
