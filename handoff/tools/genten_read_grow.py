"""genten_read_grow — genten_grow_same の残した物を読むだけ（01-02 20:24。組み表_部屋_案 §28）。GPU は使わない・1分かからない
  python3 genten_read_grow.py [乱数 1]
  撃ちの揺れを 3つに分ける（体ごとの窓の数の分散。同じ1分を2回流した物から）：くり返す分 ＝ 2回で同じに動く（場面への応え）／ くじの分 ＝ ばらばらに撃つだけで出る揺れ（平均と同じ）／ 残り ＝ くり返さないのに くじより大きい揺れ（網が自分で起こした波。負なら くじより そろった間で撃っている）
  ① どの網で どれが増えたか・地域の平均の波が 2回で同じか ② 散らした網：目標の高い・低い × 育つ前に もともと撃つ・撃たない で分ける（目標を でたらめに配ったのが元なら「もともと撃たないのに 目標が高い体」だけ くり返す分が 小さい）"""
import os, sys
SD = int(sys.argv[1]) if len(sys.argv) > 1 else 1; sys.argv = ["x"]
for k_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k_] = "4"
import numpy as np
from genten_keep_like import like
SMALL = "SMALL" in os.environ; H = os.path.join(os.path.expanduser("~"), "genten_out", f"same_{'small' if SMALL else 'big'}_{SD}"); LOG = open(f"{H}_散/育ち_読み.txt", "w")
def P(*a): x = " ".join(map(str, a)); print(x, flush=True); LOG.write(x + "\n"); LOG.flush()


def parts(a, b, skip=6):
    """⇒ くり返す分・くじの分・残り（体で足した分散の割合）・平均Hz"""
    a, b = (x[min(skip, len(x) // 4):].astype(np.float64) for x in (a, b)); m = (a.mean(0) + b.mean(0)) / 2; v = (a.var(0, ddof=1) + b.var(0, ddof=1)) / 2; c = ((a - a.mean(0)) * (b - b.mean(0))).sum(0) / (len(a) - 1); V = v.sum(); return c.sum() / V, m.sum() / V, 1 - (c.sum() + m.sum()) / V, m.mean() / .768


def say(nm, a, b, sync=True):
    r, p, q, hz = parts(a, b); s = ""
    if sync: k = min(6, len(a) // 4); A, B = a[k:].mean(1) / .768, b[k:].mean(1) / .768; s = f" ｜ 全体の波 {A.std():.2f}Hz・2回で同じ度 {np.corrcoef(A, B)[0, 1]:+.2f} ｜ そろい {like(a, b).mean():.3f}"
    P(f"  {nm}：くり返す {r:.0%}・くじ {p:.0%}・残り {q:.0%} ｜ {hz:.2f}Hz{s}")


def main():
    z = np.load(f"{H}_散/育ち.npz"); c = np.r_[0, z["cut"]]; g = lambda t, n: [z[f"{t}|{n}|{i}"] for i in (0, 1)]; U, S = "そろえた網の1分", "散らした網の1分"; R = [(f"育つ前（散らした目標）", *g(U, "育つ前（散らした目標）")), ("そろえて育てた網", *g(U, "そろえて育てた網")), ("散らして育てた網", *g(U, "散らして育てた網")), ("散らして育てた網（自分の1分）", *g(S, "散らして育てた網"))]
    f = f"{H}/変えた形_散らし.npz"
    if os.path.exists(f): X = np.load(f)["X"]; R += [("途中で散らした網・10分後", X[0], X[1]), ("途中で散らした網・30分後", X[2], X[3])]
    for j, gn in enumerate(("奥", "耳側", "目側")):
        P(f"■ ① {gn}：撃ちの揺れの中身")
        for nm, a, b in R: say(nm, a[:, c[j]:c[j + 1]], b[:, c[j]:c[j + 1]])
    P("■ ② 散らして育てた網：目標 × 育つ前に もともと撃っていたか（中央で2つずつ）"); y = g(U, "育つ前（そろえた目標）"); a, b = g(U, "散らして育てた網"); sa, sb = g(S, "散らして育てた網"); hz = (a.mean(0) + b.mean(0) + sa.mean(0) + sb.mean(0)) / 4 / .768; r0 = (y[0].mean(0) + y[1].mean(0)) / 2
    for j, gn in enumerate(("奥", "耳側", "目側")):
        q = slice(c[j], c[j + 1]); T, n0 = hz[q], r0[q]; hi = T > np.median(T); na = n0 > np.median(n0); P(f"  {gn}（撃ちの高さと もともとの撃ちの 順位の相関 {np.corrcoef(np.argsort(np.argsort(T)), np.argsort(np.argsort(n0)))[0, 1]:+.2f}。でたらめに配ったので 0 に近いはず）")
        for nm, m in (("目標が高い・もともと撃つ", hi & na), ("目標が高い・もともと撃たない", hi & ~na), ("目標が低い・もともと撃つ", ~hi & na), ("目標が低い・もともと撃たない", ~hi & ~na)): say(f"  {nm}（{m.sum():,}体）", a[:, q][:, m], b[:, q][:, m], sync=False)
    P(f"おわり。書き先 {H}_散/育ち_読み.txt")


if __name__ == "__main__": main()
