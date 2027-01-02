"""genten_measure — 奥の中身を測る物差し（01-02 20:33【み】「どう測るのがいいのか、調べて確認してみてね」。組み表_部屋_案 §29）
  同じ1分（窓 0.77秒ずつ）を 1つの網へ 2回ずつ流した 撃ちの数 (窓, 体) から、別々に出す。どれも 2回の間で掛け合わせるので、くじ は 足し上がらない
  強さ strength ：撃ちの揺れのうち 2回で同じに動く分（0〜1）＝ 場面に応えている分。残りは くじ と 網が自分で起こした波
  形 form       ：前と後で 同じ体が 同じ場面に応えるか（1 ＝ 同じ・0 ＝ 別の体）
  関係 relation ：場面どうしの似方の表が 前と後で同じか（1 ＝ 同じ）。体が入れ替わっても、似た場面を似た形で・違う場面を違う形で 表していれば 残る。人の V1 は 応え方が数か月で替わっても 表は替わらない（Roth 2023 10.1038/s41467-023-40144-w【本文】）
    base に 育つ前の網を渡すと、入ってくる絵と音だけで もともと出る分を引いた「学びの関係」になる
  網が自分で起こした波が大きいと 表が乱れて 関係が低く出る（作り物で 本当は1が .45）⇒ 2回で食い違う揺れの大きい向きを くじの大きさまで縮めてから 表を作る（whiten。Guggenmos 2018・Walther 2016 の すすめる「揺れのならし」）⇒ .98"""
import numpy as np

SKIP, NEAR = 6, 3


def prep(x): x = np.sqrt(np.asarray(x)[min(SKIP, len(x) // 4):].astype(np.float64)); return x - x.mean(0)


def strength(A): a, b = prep(A[0]), prep(A[1]); return (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())


def form(A, B):
    """A・B は (1回目, 2回目)。⇒ 値・ゆれ（窓を 6つの塊に分け 1つずつ抜く）"""
    A, B = [prep(x) for x in A], [prep(x) for x in B]; r = lambda x, y: (x * y).sum(1); ab = np.mean([r(a, b) for a in A for b in B], 0); aa, bb = r(*A), r(*B)
    return jack(lambda k: ab[k].sum() / np.sqrt(max(aa[k].sum() * bb[k].sum(), 1e-12)), len(ab))


def jack(f, n, k=6):
    v = f(np.arange(n)); L = [f(np.setdiff1d(np.arange(n), b)) for b in np.array_split(np.arange(n), k)]; return v, np.sqrt((k - 1) / k * np.sum((np.array(L) - np.mean(L)) ** 2))


def whiten(X):
    R = [prep(x) for x in X]; mu = np.mean(R, 0); D = np.concatenate([r - mu for r in R]) * np.sqrt(len(R) / (len(R) - 1)); _, s, V = np.linalg.svd(D, full_matrices=False); lam = s ** 2 / ((len(R) - 1) * len(mu)); base = np.median(lam[lam > lam.max() * 1e-9]); f = np.sqrt(base / np.maximum(lam, base)); return [r - ((r @ V.T) * (1 - f)) @ V for r in R]


def gram(R, q=slice(None)): G = R[0][:, q] @ R[1][:, q].T; return (G + G.T) / 2


def tri(G, k=None, near=NEAR): k = np.arange(len(G)) if k is None else k; i, j = np.triu_indices(len(k), 1); i, j = k[i], k[j]; m = j - i >= near; v = G[i[m], j[m]]; return v - v.mean()


def corr(x, y): return (x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-30)


def out(v, Z):
    """表 v から 表の組 Z で言い当てられる分を引く"""
    return v if not Z else v - np.stack(Z, 1) @ np.linalg.lstsq(np.stack(Z, 1), v, rcond=None)[0]


class Net:
    """1つの網の 2回分 ⇒ 体を半分ずつに分けた 表（4通り）"""
    def __init__(s, X, rep=4):
        W = whiten(X); g = np.random.default_rng(0); m = W[0].shape[1]; s.X, s.H, s.G = X, [], gram(W)
        for _ in range(rep): o = g.permutation(m); s.H.append((gram(W, o[: m // 2]), gram(W, o[m // 2:])))


def relation(a, b, base=None):
    """⇒ 値・ゆれ・表のそろい（前・後。低いと 値は読めない）"""
    def f(k):
        Z = [] if base is None else [tri(base, k)]; t = [[out(tri(G, k), Z) for G in h] for n in (a, b) for h in n.H]; r = len(a.H); A, B = t[:r], t[r:]; nu = np.mean([corr(x[0], y[1]) + corr(x[1], y[0]) for x, y in zip(A, B)]) / 2; return nu, np.mean([corr(*x) for x in A]), np.mean([corr(*y) for y in B])
    n = len(a.G); _, ca, cb = f(np.arange(n)); v, e = jack(lambda k: (lambda q: q[0] / np.sqrt(max(q[1] * q[2], 1e-12)))(f(k)), n); return v, e, ca, cb


def learned(a, base):
    """表のうち 育つ前の網の表では 言い当てられない分の割合（くじの分は除く）"""
    z = [tri(base)]; n = np.mean([(out(tri(x), z) * out(tri(y), z)).sum() for x, y in a.H]); d = np.mean([(tri(x) * tri(y)).sum() for x, y in a.H]); return n / max(d, 1e-12)


def parts(a, T):
    """表が 手本の表 T（名前 → 表）の どれに似るか（ほかの手本で言える分を引いた相関、表のそろいで割る）"""
    K = list(T); v = {}; c = np.sqrt(max(np.mean([corr(tri(x), tri(y)) for x, y in a.H]), 1e-9)); g = np.mean([tri(h[0]) + tri(h[1]) for h in a.H], 0)
    for k in K: Z = [tri(T[q]) for q in K if q != k]; v[k] = corr(out(g, Z), out(tri(T[k]), Z)) / min(c, 1)
    return v
