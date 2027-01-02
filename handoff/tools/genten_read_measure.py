"""genten_read_measure — 今日の記録を 新しい物差し（genten_measure）で測り直す（01-02。組み表_部屋_案 §29）。GPU は使わない・何も回さない・1〜2分
  python3 genten_read_measure.py [乱数 1]     要る物：same_big_乱数/（似かた.npz・変えた形_*.npz・写し.pt）・same_big_乱数_散/育ち.npz。どれも 同じ1分を 2回ずつ流した物
  ① 網ごと：応えの強さ・学んだ分・何の似方を表しているか（耳に入った音の似方／目に入った絵の似方） ② 20分の前と後：形・関係・学びの関係（±は窓の塊を抜いた時のゆれ）"""
import os, sys
SD = int(sys.argv[1]) if len(sys.argv) > 1 else 1
for k_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k_] = "4"
import numpy as np, genten_measure as M
H = os.path.join(os.path.expanduser("~"), "genten_out", f"same_{'small' if 'SMALL' in os.environ else 'big'}_{SD}"); LOG = open(f"{H}_散/物差し.txt", "w"); W = 72
def P(*a): x = " ".join(map(str, a)); print(x, flush=True); LOG.write(x + "\n"); LOG.flush()


def inputs():
    """1分の間に入った 音と絵の 場面どうしの似方"""
    import torch; t = torch.load(f"{H}/写し.pt", weights_only=False, mmap=True)["tape"]; n = len(t) // W; T = {}
    for nm, c, st in (("音", 1, 1), ("絵", 0, 4)): x = np.stack([np.mean([np.asarray(t[k][c], np.float32) for k in range(i * W, i * W + W, st)], 0) for i in range(n)])[min(M.SKIP, n // 4):]; x = x - x.mean(0); T[nm] = (x @ x.T).astype(np.float64)
    return T


def rel(q): return f"{q[0]:+.2f}±{q[1]:.2f}" if min(q[2], q[3]) > .2 else "読めない"


def main():
    f = np.load(f"{H}/似かた.npz"); S = {str(k): x for k, x in zip(f["names"], f["X"])}; c = np.r_[0, f["cut"]]; z = np.load(f"{H}_散/育ち.npz"); g = lambda n: [z[f"そろえた網の1分|{n}|{i}"] for i in (0, 1)]; T = inputs()
    N = {"育つ前": g("育つ前（そろえた目標）"), "そろえ 32分": [S["前"], S["前（もう一度）"]], "そろえ 52分": [S["後"], S["後（もう一度）"]]}
    if os.path.exists(p := f"{H}/変えた形_付け替え.npz"): X = np.load(p)["X"]; N["付け替え止め 52分"] = [X[2], X[3]]
    if os.path.exists(p := f"{H}/変えた形_散らし.npz"): X = np.load(p)["X"]; N["途中で散らし 42分"] = [X[0], X[1]]; N["途中で散らし 62分"] = [X[2], X[3]]
    N["始めから散らし 30分"] = g("散らして育てた網")
    for j, nm in enumerate(("奥", "耳側", "目側")):
        Q = {k: M.Net([x[:, c[j]:c[j + 1]] for x in v]) for k, v in N.items()}; b = Q["育つ前"].G; P(f"■ {nm}"); P("  ① 応えの強さ・学んだ分（育つ前の表で言えない分）・音の似方／絵の似方")
        for k, a in Q.items():
            ok = np.mean([M.corr(M.tri(x), M.tri(y)) for x, y in a.H]); p = M.parts(a, T)
            if ok < .2: P(f"    {k}：強さ {M.strength(a.X):.2f}・表が 定まらないので ほかは読めない（そろい {ok:.2f}）"); continue
            P(f"    {k}：強さ {M.strength(a.X):.2f}・学んだ分 {'-' if k == '育つ前' else f'{M.learned(a, b):.0%}'}・音 {p['音']:+.2f}／絵 {p['絵']:+.2f}")
        P("  ② 20分の前と後：形・関係・学びの関係")
        for x, y in (("そろえ 32分", "そろえ 52分"), ("そろえ 32分", "付け替え止め 52分"), ("途中で散らし 42分", "途中で散らし 62分"), ("そろえ 32分", "始めから散らし 30分"), ("育つ前", "そろえ 32分")):
            if x in Q and y in Q: f0, r, l = M.form(Q[x].X, Q[y].X), M.relation(Q[x], Q[y]), M.relation(Q[x], Q[y], b) if x != "育つ前" else None; P(f"    {x} → {y}：形 {f0[0]:+.2f}±{f0[1]:.2f}・関係 {rel(r)}" + (f"・学びの関係 {rel(l)}（表のそろい {l[2]:.2f}・{l[3]:.2f}）" if l else f"（表のそろい {r[2]:.2f}・{r[3]:.2f}）"))
    P(f"おわり。書き先 {H}_散/物差し.txt")


if __name__ == "__main__": main()
