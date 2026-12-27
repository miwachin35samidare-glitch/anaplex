"""genten_net_try_reply — 泣き・笑い（e3、補助輪無し）に 自分の声の返りと 返し手をつないで、①（良し悪し）と 集まりへの線がどう動くかを見る（みわ 12-27 18:07「いいが…返事がないからとかじゃなくて？」）。写しだけ・本体は変えない
  暮らし：ふだんは音も絵も無い。集まりの声が出たら（読みの筋が .20 を越えたら。genten_cry_alone の bouts と同じ .10 まで）その間 自分の耳に 決まった音（泣き・笑いで1つずつ。本物の声ではなく 40帯の仮の型【C】）
  返事 REPLY：0 無し ／ 1 声の始まりから 0.5秒後に いつも（言葉3つから くじ ＋ 顔の代わりの絵1つ。0.77秒）／ 2 同じ回数を 声と関わりなく（1 の記録 YOKE の時刻を 37秒ずらす）。⚠️ 人の割合（5秒以内 36%）ではなく 一番 学びやすい形【C】
     3 前に決めた返し手【み】09-27 の割合と遅れ：1秒以内 24% ⇒ 5秒以内 36%（秒ごとの間は まっすぐ引いた【C】）／ 4 遅れの散らばりは 3 と同じで いつも返す（間隔だけを崩す）
  使い方：REPLY=1 POS=1 python3 genten_net_try_reply.py 乱数 秒 決まり(N/O) 書き先.npz
"""
import os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, torch
import genten_net_try as G, genten_net_fast as F
from genten_cry_alone import muscle
torch.set_num_threads(1); sd, sec, R, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4]; RP, PO = int(os.environ.get("REPLY", 0)), int(os.environ.get("POS", 0)); st = 1000 / G.STEP; t0 = time.time(); G.Net.kap *= 1 / 30
N = F.Fast(G.small(seed=sd, try_=("r0", "tg", "e3"), outs=(("声", 60), ("見る点", 64)), emR=R, emD=30., emDl=45., emDi=1., emPos=PO)); E, V = N.c["ears"], N.c["eyes"]
q = np.random.default_rng(sd + 50); sym = (q.random((8, 40)) < .25).astype(float); seq = q.integers(8, size=(6, 6)); face = (q.random(V) < .2).astype(float); own = (q.random((2, 40)) < .25).astype(float); g = np.random.default_rng(sd + 9); Z, V0 = np.zeros(40), np.zeros(V)
pin = lambda b, im: torch.tensor(np.r_[2 + 58 * np.repeat(np.clip(b, 0, 1), E // 40), 1 + 25 * im] * G.DT / 1000, dtype=torch.float32)
I = [np.flatnonzero(N.cls == k) for k in (G.CRY, G.LAU, G.CRI, G.LAI, G.REP, G.EP, G.EM)]; b = N.bun.numpy()
def tot(): w = N.w.numpy(); rc = N.recv.numpy() >> 2; m = np.flatnonzero(np.isin(b, [j for j, n in enumerate(N.names) if n in ("表現 → 泣き・笑い", "表現 → 泣き・笑いの抑え")])); a = np.bincount(rc[m], w[m], N.n); return [a[i].mean() for i in I[:4]]
M = muscle(); y, v, u = np.zeros(2), np.zeros(2), np.zeros(2); on = np.zeros(2, bool); LOG, n, tt, rep, rw = [], int(sec * st), tot(), -999, 0; due = set(); gr = np.random.default_rng(sd + 90)
CUM = (.24, .30, .33, .35, .36)      # 前の枝の返し手 voice.REPLY_CUM と同じ形
def lag(always):
    x = gr.random() * (CUM[-1] if always else 1.); return None if x >= CUM[-1] else next(i for i, c in enumerate(CUM) if x < c) + gr.random()
D, W = int(.5 * st), 72; when = []
yk = set(((np.load(os.environ["YOKE"])["when"] + int(37 * st)) % n).tolist()) if RP == 2 else set()
for k in range(n):
    if (RP == 1 and k in when[-3:]) or k in yk or k in due:
        if k - rep >= W: rep, rw = k, int(g.integers(3))
    r = k - rep; a = sym[seq[rw][r // 9]] if 0 <= r < 54 else Z; a = np.maximum(a, (own * on[:, None]).max(0)); sp = N.step(pin(a, face if 0 <= r < W else V0)).numpy()
    y, v = M[0, 0] * y + M[0, 1] * v + M[0, 2] * u, M[1, 0] * y + M[1, 1] * v + M[1, 2] * u; u = np.array([np.minimum(sp[i], 1).mean() for i in I[:2]]); new = np.where(on, y >= .10, y >= .20)
    if (new & ~on).any():
        when.append(k + D); x_ = lag(RP == 4) if RP in (3, 4) else None
        if x_ is not None: due.add(k + max(1, int(x_ * st)))
    on = new
    if k % 94 == 0: tt = tot()
    LOG.append([*u, *on, *[sp[i].mean() * st for i in I[2:]], float(N.S1), *tt, float(0 <= r < W)])
np.savez(out, L=np.array(LOG, np.float32), when=np.array(when, int)); print(f"{sd} {R} 返事{RP} {sec:.0f}秒ぶん・計算 {time.time() - t0:.0f}秒", flush=True)
