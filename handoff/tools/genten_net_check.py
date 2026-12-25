"""genten_net_check — 本番の網のコードの確かめ（小さい大きさ・CPU）。見るのは「式どおりか・束が全部動いているか・暴走しないか・起きている動きか」だけ。できる・できないは言わない（00 §4 の 7）
  1 束の表：本数・動いた重さ・付け替え。0 の束があれば止まる
  2 答え合わせ：届いた量・着いた線の印・40周あとの印を、全部の線を1本ずつ見る素朴な計算と比べる
  3 付け替えで 受け手ごとの本数が変わらないか・総量が戻っているか
  4 海馬は音専用でないか：耳だけ・目だけを鳴らして 海馬が撃つか
  5 起きている動きか（genten_awake）：音・絵あり／なし
  使い方：python3 genten_net_check.py [--sec 60] [--seed 0]
"""
import argparse, os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import genten_net as G, genten_awake as AW
ap = argparse.ArgumentParser(); ap.add_argument("--sec", type=float, default=60); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--learn", type=int, default=1); ap.add_argument("--quick", type=int, default=0); A = ap.parse_args(); torch.set_num_threads(1)
t0 = time.time(); N = G.Net(G.small(seed=A.seed, learn=A.learn)); g = np.random.default_rng(A.seed); n = N.n
print(f"体 {n:,}（" + "・".join(f"{G.CLASS[c]} {int((N.cls == c).sum()):,}" for c in range(15)) + f"）・入口 " + "・".join(f"{k} {b - a:,}" for k, (a, b) in N.ents.items()) + f"・線 {N.E:,}（{time.time() - t0:.0f}秒）", flush=True)


class World:
    """作りものの音と絵（撃ちの見込み）：音は 100ms ごとに 40帯のうち 10帯・3割は静か。絵は 0.3〜1.5秒ごとに替わる明暗"""
    def __init__(s, seed): s.g = np.random.default_rng(seed); s.sym = s.g.random((8, 40)) < .25; s.b = np.zeros(40); s.im = np.zeros(N.c["eyes"]); s.ne = 0; s.t = 0; s.h = np.random.default_rng(3).random((30, 40, 2))
    def __call__(s, ear=1, eye=1):
        if s.t % 9 == 0: s.b = s.sym[s.g.integers(8)] * (s.g.random() > .3)
        if s.t >= s.ne: s.im = s.g.random(N.c["eyes"]) < .2; s.ne = s.t + s.g.integers(30, 140)
        s.t += 1; e = np.repeat(s.b, N.c["ears"] // 40) if ear else np.zeros(N.c["ears"]); v = s.im if eye else np.zeros(N.c["eyes"]); return torch.tensor(np.r_[2 + 58 * e, 1 + 25 * v] * G.DT / 1000, dtype=torch.float32)


wd = World(A.seed + 10)
# ---- 2 答え合わせ ----
snd = np.repeat(np.arange(N.N), N.deg.numpy()); hist = {}; worst = [0., 0., 0.]
for c in range(70):
    rv = N.recv.numpy(); p3 = (rv & 3) == 3; tag0, w0, mk, pg = N.tag.numpy().copy(), N.w.numpy().copy(), N.mark.numpy().copy(), N.pre_g.numpy().copy(); z = np.zeros(N.N, bool); a, b, d = hist.get(c - 1, z), hist.get(c - N.LAG, z), hist.get(c - N.LATE, z)
    act = np.where(p3, b[snd], a[snd]); I = np.bincount(rv, w0 * act, 4 * n); keep = {}; dl = N.deliver
    def spy(): keep["I"] = dl(); return keep["I"]
    N.deliver = spy; N.cycle(wd()); N.deliver = dl; hist[c] = N.fired.numpy().copy(); worst[0] = max(worst[0], np.abs(keep["I"].numpy() - I).max() / max(1e-9, np.abs(I).max()))
    if A.learn: dd = ((N.el.trk[:, 0] - N.el.trk[:, 6]) * N.is_err * N.S2).numpy(); t = tag0 + act * pg[snd] * mk[rv] + (p3 & d[snd]) * dd[rv >> 2]; worst[1] = max(worst[1], np.abs(N.tag.numpy() - t).max()); worst[2] = max(worst[2], np.abs(t).max())
print(f"答え合わせ（70周・全部の線を1本ずつ）：届いた量の差 最大 {worst[0]:.1e}（いちばん大きい値に対して）・印の差 最大 {worst[1]:.1e}（印の最大 {worst[2]:.1f}）")
inn = np.bincount(N.recv.numpy(), minlength=4 * n)
# ---- 回す ----
rep = np.flatnonzero(N.cls == G.REP); X, Y = N.X[rep] / N.c["W"], N.Y[rep] / N.c["H"]; T = int(A.sec * 1000 / G.STEP)
def run(k, ear=1, eye=1, rec=False):
    c = np.zeros(N.N); R = np.zeros((k * 10, len(rep)), np.uint8) if rec else None; m = 0.
    if rec:
        cy = N.cycle; j = [0]
        def f(p): cy(p); R[j[0]] = N.fired.numpy()[rep]; j[0] += 1
        N.cycle = f
    for i in range(k): q = N.step(wd(ear, eye)).numpy(); c += q; m = max(m, q[rep].mean() * 1000 / G.STEP)
    if rec: N.cycle = cy
    return c / (k * G.STEP / 1000), m, R
def line(nm, hz, m): print(f"{nm}：" + "・".join(f"{G.CLASS[c]} {hz[:n][N.cls == c].mean():.2f}" for c in (G.REP, G.EP, G.EM, G.INS, G.IND, G.HE, G.HS, G.HD, G.S1E, G.S2E, G.S3E, G.OUT)) + f" Hz｜黙る表現 {(hz[rep] < .1).mean() * 100:.0f}%・1歩の最大 {m:.0f}Hz｜驚き {float(N.S2):.2f}・良し悪し {float(N.S1):.2f}", flush=True)
for part in range(4): t1 = time.time(); hz, m, _ = run(T // 4); line(f"{(part + 1) * A.sec / 4:.0f}秒", hz, m)
print(f"1歩 {(time.time() - t1) / (T // 4) * 1000:.0f}ms（この容器の CPU）")
if A.learn:
    print(f"受け手ごとの本数が変わらないか：違い {int(np.abs(np.bincount(N.recv.numpy(), minlength=4 * n) - inn).sum())}本")
    co = N.bco[N.bun.long()]; r = (N.recv >> 2).long(); q = torch.zeros(n, 5).index_put_((r, co), N.w, accumulate=True); k = N.Sum[:, :2] > 0; print(f"総量のずれ（今 ÷ 決めた量）：中央 {float((q[:, :2][k] / N.Sum[:, :2][k]).median()):.3f}・5% {float(torch.quantile(q[:, :2][k] / N.Sum[:, :2][k], .05)):.3f}・95% {float(torch.quantile(q[:, :2][k] / N.Sum[:, :2][k], .95)):.3f}")
bad = []
print("束（本数・動いた重さ ÷ いまの重さ・付け替えた本数）：")
for nm, k, mv, sw in N.report():
    print(f"  {nm}：{k:,}・{mv:.3f}・{sw:,}")
    if k == 0 or (A.learn and mv == 0): bad.append(nm)
s_ = 10 * 1000 / G.STEP
if A.quick: print(f"ここまで（--quick：耳だけ・目だけ・起きているか は 飛ばした） {time.time() - t0:.0f}秒"); sys.exit(0)
for nm, a in (("耳だけ", (1, 0)), ("目だけ", (0, 1)), ("どちらも無し", (0, 0))): run(100, *a); hz, m, _ = run(int(s_), *a); line(nm, hz, m)
for nm, a in (("音と絵あり", (1, 1)), ("何も無し", (0, 0))): run(100, *a); _, _, R = run(int(30 * 1000 / G.STEP), *a, rec=True); AW.show("起きている動きか " + nm, AW.awake(R, X, Y))
print("⚠️ 動いていない束：" + "・".join(bad) if bad else "束は全部動いている"); print(f"{time.time() - t0:.0f}秒")
sys.exit(bool(bad))
