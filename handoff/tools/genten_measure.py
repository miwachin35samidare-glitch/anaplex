"""genten_measure — 奥の中身を測る物差し（01-02 20:33【み】「どう測るのがいいのか、調べて確認してみてね」。組み表_部屋_案 §29）
  同じ1分（窓 0.77秒ずつ）を 1つの網へ 2回ずつ流した 撃ちの数 (窓, 体) から、別々に出す。どれも 2回の間で掛け合わせるので、くじ は 足し上がらない
  強さ strength ：撃ちの揺れのうち 2回で同じに動く分（0〜1）＝ 場面に応えている分。残りは くじ と 網が自分で起こした波
  形 form       ：前と後で 同じ体が 同じ場面に応えるか（1 ＝ 同じ・0 ＝ 別の体）
  関係 relation ：場面どうしの似方の表が 前と後で同じか（1 ＝ 同じ）。体が入れ替わっても、似た場面を似た形で・違う場面を違う形で 表していれば 残る。大人の V1 は 応え方が数か月で替わっても 表は替わらない（Roth 2023 10.1038/s41467-023-40144-w【本文】）
    表は 1回目×2回目 で作る。本当の似方は 右上と左下で同じになるので、**食い違った分が くじと波の分** ⇒ それを引いて 上の限り（表のそろい）を出す
    base に 育つ前の網を渡すと、入ってくる絵と音だけで もともと出る分を引いた「学びの関係」になる
  ⟲ 01-02 21時：はじめの版は「2回で食い違う揺れの向きを縮めて」から表を作っていた。自分の波が 場面の中身と同じ向きに乗ると 中身まで縮み、本当は 1 の関係が .40 と出る（作り物）⇒ 縮めない形へ直した"""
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


def table(X):
    """⇒ 窓どうしの 1回目×2回目 の掛け合わせ（ならさない）"""
    a, b = prep(X[0]), prep(X[1]); return a @ b.T


def split(G, k=None, near=NEAR):
    """⇒ 似方の表（右上と左下の平均）・食い違い（くじと波の分）"""
    k = np.arange(len(G)) if k is None else k; i, j = np.triu_indices(len(k), 1); i, j = k[i], k[j]; m = j - i >= near; i, j = i[m], j[m]; s, d = (G[i, j] + G[j, i]) / 2, (G[i, j] - G[j, i]) / 2; return s - s.mean(), d


def corr(x, y): return (x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-30)


def out(v, Z):
    """表 v から 表の組 Z で言い当てられる分を引く"""
    return v if not Z else v - np.stack(Z, 1) @ np.linalg.lstsq(np.stack(Z, 1), v, rcond=None)[0]


def rel(s, d): return 1 - (d * d).sum() / max((s * s).sum(), 1e-30)


def relation(G, H, base=None):
    """G・H・base は table() の表 ⇒ 値・ゆれ・表のそろい（前・後。低いと 値は読めない）"""
    def f(k):
        (a, da), (b, db) = split(G, k), split(H, k); Z = [] if base is None else [split(base, k)[0]]; a, b = out(a, Z), out(b, Z); return corr(a, b), rel(a, da), rel(b, db)
    n = len(G); _, ca, cb = f(np.arange(n)); v, e = jack(lambda k: (lambda q: q[0] / np.sqrt(max(q[1], .02) * max(q[2], .02)))(f(k)), n); return v, e, ca, cb


def learned(G, base):
    """表のうち 育つ前の網の表では 言い当てられない分の割合（くじと波の分は除く）"""
    s, d = split(G); r = out(s, [split(base)[0]]); dd = (d * d).sum(); return ((r * r).sum() - dd) / max((s * s).sum() - dd, 1e-30)


def parts(G, T):
    """表が 手本の表 T（名前 → 表）の どれに似るか（ほかの手本で言える分を引いた相関、表のそろいで割る）"""
    s, d = split(G); v = {}; c = np.sqrt(max(rel(s, d), .02))
    for k in T: Z = [split(T[q])[0] for q in T if q != k]; v[k] = corr(out(s, Z), out(split(T[k])[0], Z)) / c
    return v
