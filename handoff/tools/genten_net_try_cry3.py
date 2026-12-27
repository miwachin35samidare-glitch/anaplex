"""genten_net_try_cry3 — 補助輪無しの泣き・笑い（e3）を 小さい網の写しで回し、1歩ごとに録る（みわ 12-27 17:02「まぁやってみて」。組み表_泣き笑い §9）。本体は変えない
  使い方：python3 genten_net_try_cry3.py 乱数 秒 決まり(N/O/X) 書き先.npz [泣きの emD=30 笑いの emDl=45 抑えの emDi=1]　環境変数 POS=1 ＝ emPos
  録るもの（1歩ごと）：泣き・笑いの撃った割合・抑え2つの撃ち・表現の撃ち・①・学ぶ2束×2 の1体あたりの総量・いまの名前・音が鳴っているか
  暮らしは genten_net_try_cry の cue と同じ（名前 0〜2 にだけ いつも絵が付く）。口・耳へは返していない
"""
import os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, torch
import genten_net_try as G, genten_net_fast as F
torch.set_num_threads(1); sd, sec, R, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4]; D = [float(x) for x in sys.argv[5:]] + [30., 45., 1.][len(sys.argv) - 5:]; st = 1000 / G.STEP; t0 = time.time(); G.Net.kap *= 1 / 30
N = F.Fast(G.small(seed=sd, try_=("r0", "tg", "e3"), outs=(("声", 60), ("見る点", 64)), emR=R, emD=D[0], emDl=D[1], emDi=D[2], emPos=int(os.environ.get("POS", 0)))); E, V = N.c["ears"], N.c["eyes"]
q = np.random.default_rng(sd + 50); sym = (q.random((8, 40)) < .25).astype(float); seq = q.integers(8, size=(6, 6)); pic = (q.random((6, V)) < .2).astype(float); g = np.random.default_rng(sd + 7); Z, V0 = np.zeros(40), np.zeros(V)
pin = lambda b, im: torch.tensor(np.r_[2 + 58 * np.repeat(np.clip(b, 0, 1), E // 40), 1 + 25 * im] * G.DT / 1000, dtype=torch.float32)
I = [np.flatnonzero(N.cls == k) for k in (G.CRY, G.LAU, G.CRI, G.LAI, G.REP)]; b = N.bun.numpy()
def tot(): w = N.w.numpy(); rc = N.recv.numpy() >> 2; m = np.flatnonzero(np.isin(b, [j for j, n in enumerate(N.names) if n in ("表現 → 泣き・笑い", "表現 → 泣き・笑いの抑え")])); a = np.bincount(rc[m], w[m], N.n); return [a[i].mean() for i in I[:4]]
LOG, n, tt = [], int(sec * st), tot(); print("始めの総量", [round(x, 1) for x in tt], flush=True)
for k in range(n):
    j = (k // 9) % 8; on = (k // 72) % 2 == 0
    if k % 144 == 0: w = int(g.integers(6)); im = pic[w] if w < 3 else V0
    sp = N.step(pin(sym[seq[w][j]] if on and j < 6 else Z, im if on else V0)).numpy()
    if k % 94 == 0: tt = tot()
    LOG.append([np.minimum(sp[i], 1).mean() for i in I[:2]] + [sp[i].mean() * st for i in I[2:]] + [float(N.S1)] + tt + [w, float(on)])
np.savez(out, L=np.array(LOG, np.float32), D=D, R=R, seed=sd); print(f"{sd} {R} {sec:.0f}秒ぶん・計算 {time.time() - t0:.0f}秒", flush=True)
