"""genten_read_same — genten_same_room の残した物を読むだけ（01-02 11:29【み】「撃ちが増えすぎてるんじゃないの？」）。GPU は使わない・何も上書きしない
  python3 genten_read_same.py [乱数 1]     CPU 4本まで・RAM 山 約10GB・2〜4分（網の線の名前を知るために 始めの網を組む）
  ① 撃ちの散らばり（60秒）：平均でなく 体ごと。人は 大半が静かで 一部がよく撃つ（台帳：皮質 939体・Chung 2022 の 中央 .91Hz）
  ② どの体の形が 先に替わるか：よく撃つ体／静かな体、場面を選ぶ体／いつも撃つ体 に分けて 残った割合
  ③ 線の束ごとに 前の重さが どれだけ残っているか：相手が同じままの線の 本数・重さ ／ 重なり ＝ Σ min(前, 後)（相手が同じ線だけ）÷ Σ 前"""
import os, sys
SD = int(sys.argv[1]) if len(sys.argv) > 1 else 1; sys.argv = ["x", "0", str(SD)]
for k_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k_] = "4"
import numpy as np
from genten_keep_like import like
SMALL = "SMALL" in os.environ; H = os.path.join(os.path.expanduser("~"), "genten_out"); O = f"{H}/same_{'small' if SMALL else 'big'}_{SD}"; LOG = open(f"{O}/読み.txt", "w")
def P(*a): x = " ".join(map(str, a)); print(x, flush=True); LOG.write(x + "\n"); LOG.flush()


def spread(x): q = np.percentile(x, [10, 50, 90]); return f"平均 {x.mean():.2f}・まん中 {q[1]:.2f}（下から1割 {q[0]:.2f}・上から1割 {q[2]:.2f}）｜1Hz未満 {(x < 1).mean():.0%}・1〜5 {((x >= 1) & (x < 5)).mean():.0%}・5〜10 {((x >= 5) & (x < 10)).mean():.0%}・10以上 {(x >= 10).mean():.0%}"


def kept(Y, i, a=("前", "前（もう一度）"), b=("後", "後（もう一度）")):
    m = lambda p, q: like(Y[p][:, i], Y[q][:, i]).mean(); aa, bb = m(*a), m(*b); ab = np.mean([m(p, q) for p in a for q in b]); return (f"{ab / np.sqrt(aa * bb):.2f}" if min(aa, bb) > .03 else "読めない") + f"（前どうし {aa:.2f}・後どうし {bb:.2f}）"


def shots():
    z = np.load(f"{O}/似かた.npz"); X = {str(k): x for k, x in zip(z["names"], z["X"])}; c = np.r_[0, z["cut"]]; T = 72 * 10.667e-3
    P("■ ① 撃ちの散らばり（体ごとの Hz）"); P("  人の皮質（台帳、939体）：1Hz未満 29%・1〜5 54%・5〜10 14%・10以上 3% ／ Chung 2022（596体）まん中 .91（.50〜1.69）")
    for j, nm in enumerate(("奥", "耳側", "目側")):
        for k in ("前", "半ば", "後"): P(f"  {nm}・{k}：{spread(X[k][:, c[j]:c[j + 1]].mean(0) / T)}")
        for k in ("前", "後"): Q = X[k][:, c[j]:c[j + 1]]; P(f"    {k}：0.77秒ごとに 1発でも撃つ体 {(Q > 0).mean():.0%}")
    P("■ ② どの体の形が 先に替わるか（残った割合。体を3つに分ける。偶数番目の窓で分けて 奇数番目の窓で読む）")
    for j, nm in enumerate(("奥", "耳側", "目側")):
        Y = {k: x[:, c[j]:c[j + 1]] for k, x in X.items()}; a, a2 = Y["前"][::2], Y["前（もう一度）"][::2]; r = (a.mean(0) + a2.mean(0)) / 2; R = np.sqrt(a.astype(np.float32)); R2 = np.sqrt(a2.astype(np.float32)); Y = {k: y[1::2] for k, y in Y.items()}; s = ((R - R.mean(0)) * (R2 - R2.mean(0))).mean(0)      # 2回とも同じ場面で上がる分 ＝ 場面を選ぶ強さ
        for w, v in (("撃ちの少ない → 多い", r), ("場面を選ばない → 選ぶ", s)): o = np.argsort(v, kind="stable"); P(f"  {nm}・{w}：" + " ｜ ".join(kept(Y, i) for i in np.array_split(o, 3)))


def lines():
    import torch; import genten_run_room as RR, genten_net_try as G
    P("■ ③ 線の束ごと：相手が同じままの線（本数・前の重さで）／ 前の重さの重なり ⇒ 1 ＝ 変わらない・0 ＝ すっかり替わった"); N = G.Net((G.small if SMALL else G.full)(seed=SD, dev="cpu", **RR.FORM, **({} if SMALL else dict(lean=1, dz=3.5)))); E = len(N.bun); bun = N.bun.numpy().astype(np.uint8); S0 = ((N.recv.numpy() >> 2).astype(np.int32), N.w.numpy().astype(np.float32).copy()); names = list(N.names); del N
    L = lambda f: torch.load(f, weights_only=False, mmap=True); g = lambda d: ((d["recv"][:E].numpy() >> 3).astype(np.int32), d["w"][:E].numpy())
    z = L(f"{O}/写し.pt"); half = g(z["half"]); late = g(L(f"{O}/後.pt")["net"]); pt = f"{RR.O}/net.pt"; old = S0
    if os.path.exists(pt): d = L(pt); assert d["sec"] == z["sec"], "net.pt が 流し直しの時と 違う長さになっている"; old = g(d["net"])
    n = len(names); J = [("始め→前", S0, old), ("前→半ば", old, half), ("前→後", old, late)]; C = 20_000_000; T = np.zeros((len(J), 4, n))
    for a in range(0, E, C):
        q = slice(a, min(E, a + C)); b = bun[q]
        for i, (_, p, r) in enumerate(J): same = p[0][q] == r[0][q]; f = lambda v: np.bincount(b, v, n); T[i] += f(np.ones(len(b))), f(same), f(p[1][q]), f(np.where(same, np.minimum(p[1][q], r[1][q]), 0))
        print(f"\r  {min(E, a + C) / E:.0%}", end="", flush=True)
    print("\r", end="")
    for k in range(n):
        if T[0, 0, k] and T[1, 2, k] > 0: P(f"  {names[k]}（{T[0, 0, k] / 1e6:.2f}百万本）：" + " ｜ ".join(f"{J[i][0]} 本数 {T[i, 1, k] / T[i, 0, k]:.2f}・重なり {T[i, 3, k] / max(T[i, 2, k], 1e-9):.2f}" for i in range(len(J))))


if __name__ == "__main__": shots(); lines(); P(f"おわり。書き先 {O}/読み.txt")
