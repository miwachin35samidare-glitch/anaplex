"""genten_net_try_cry — 泣き・笑いの道の試し（みわ 12-26 23:37「それでやってみよう」。37_足りないもの の 23時50分）。小さい大きさ・CPU・写しだけ（本体は変えない）
  暮らし cue：6つの名前のうち A の3つには いつも同じ絵が付く・B の3つには 絵が来ない（目は開いたまま 何も見えない）。1つ 0.77秒＋間 0.77秒
  当て方（学びを止めて。32回ずつ くじ順）：A だけ（来るはずの絵が来ない）／ B だけ（いつも通り 絵は無い）／ A＋絵（いつも通り）／ B＋絵（来ないはずの絵が来た）
    A だけ と B だけ は 音だけで 入力の量は同じ ⇒ 差は 見込みの差。どの音が A かは 乱数ごとに違う
  使い方：python3 genten_net_try_cry.py 乱数 学ばせる秒   環境変数 FORM（既定 r0,tg）・E1（空 ＝ 集まり無し ／ e1 ／ e1r ＝ 送り手だけ でたらめ）・LIFE cue ／ half（どの名前にも 半分の割合で絵が来る ＝ 見込みに差が無い対照）
"""
import os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, torch
import genten_net_try as G, genten_net_fast as F
torch.set_num_threads(1); sd, T = int(sys.argv[1]), float(sys.argv[2]); st = 1000 / G.STEP; t0 = time.time(); G.Net.kap *= 1 / 30; E1 = os.environ.get("E1", ""); it = tuple(x for x in os.environ.get("FORM", "r0,tg").split(",") + [E1] if x); LIFE = os.environ.get("LIFE", "cue")
N = F.Fast(G.small(seed=sd, try_=it)); E, V = N.c["ears"], N.c["eyes"]; q_ = np.random.default_rng(sd + 50); sym = (q_.random((8, 40)) < .25).astype(float); seq = q_.integers(8, size=(6, 6)); pic = (q_.random((6, V)) < .2).astype(float)
pin = lambda b, im: torch.tensor(np.r_[2 + 58 * np.repeat(np.clip(b, 0, 1), E // 40), 1 + 25 * im] * G.DT / 1000, dtype=torch.float32); x = np.r_[N.X / (N.c["W"] - 1), np.full(N.n - N.ns, -1.)]; Z0, V0 = np.zeros(40), np.zeros(V)
P = {"来た": (N.cls == G.EP), "来ない": (N.cls == G.EM), "来た目": (N.cls == G.EP) & (x > .6), "来ない目": (N.cls == G.EM) & (x > .6), "表現": N.cls == G.REP}
if E1: P.update({"泣き": N.cls == G.CRY, "笑い": N.cls == G.LAU})
KS = ("A だけ", "B だけ", "A＋絵", "B＋絵"); emo = np.flatnonzero(np.isin(N.cls, (18, 19))) if E1 else None


class Route:
    """泣き・笑いの道 → 口：集まりの半分ずつの撃ちの平均を 筋の形でならし READ_TH を越えたら その決まった声（口の読みと同じ筋・同じ敷居）"""
    def __init__(s):
        import math
        w = 2 * math.pi * 6.1; h = G.STEP / 1000 / 20; M = np.eye(3)
        for _ in range(20): S = np.array([[1, 0, 0], [-w * w * h, 1 - 2 * .69 * w * h, w * w * h], [0, 0, 1.]]); S[0] = S[0] + h * S[1]; M = S @ M
        s.M, s.y, s.v, s.u, s.t, s.end, s.log = M, np.zeros(2), np.zeros(2), np.zeros(2), 0, 0, []
    def __call__(s, sp):
        u, s.u = s.u, np.array([np.minimum(sp[:N.n][N.cls == k], 1).mean() for k in (18, 19)]); M = s.M; s.y, s.v = M[0, 0] * s.y + M[0, 1] * s.v + M[0, 2] * u, M[1, 0] * s.y + M[1, 1] * s.v + M[1, 2] * u; s.t += 1
        if s.t >= s.end and s.y.max() >= .20: k = int(s.y.argmax()); s.log.append((s.t, k)); s.end = s.t + (50, 79)[k]      # 泣き 0.53秒・笑い 0.84秒（4つ）
        return s.y


def life(sec, g, ro):
    r = {k: 0. for k in P}; n = int(sec * st)
    for k in range(n):
        j = (k // 9) % 8; on = (k // 72) % 2 == 0
        if k % 144 == 0: w = int(g.integers(6)); im = pic[w] if (w < 3 if LIFE == "cue" else g.random() < .5) else V0
        sp = N.step(pin(sym[seq[w][j]] if on and j < 6 else Z0, im if on else V0)).numpy()
        if ro: ro(sp)
        for q in P: r[q] += sp[:N.n][P[q]].mean() / n * st
    return r


def test(tag):
    N.c["learn"] = 0; g = np.random.default_rng(999); R = {k: [] for k in range(4)}; vo = np.zeros((4, 2)); tr = {k: np.zeros((2, 16)) for k in range(4)}
    for kd in np.concatenate([g.permutation(4) for _ in range(32)]):
        kd = int(kd); w = int(g.integers(3)) + 3 * (kd % 2); a = {k: 0. for k in P}; ro = Route() if E1 else None
        for k in range(144):
            on = k >= 72; j = (k - 72) // 9; sp = N.step(pin(sym[seq[w][j]] if on and j < 6 else Z0, pic[w] if on and kd >= 2 else V0)).numpy()
            if ro: ro(sp)
            if on:
                for q in P: a[q] += sp[:N.n][P[q]].mean() * st / 72
        R[kd].append(list(a.values()) + [float(N.S1)])
        if ro:
            for t_, c in ro.log: vo[kd, c] += t_ > 72
    print(f"  {tag:>4.0f}秒 " + "・".join(P) + "・①")
    for k, nm in enumerate(KS): v = np.array(R[k]); print(f"        {nm}：" + " ".join(f"{a:.3f}±{b:.3f}" for a, b in zip(v.mean(0), v.std(0) / np.sqrt(len(v)))) + (f"　声（32回中）泣き {vo[k, 0]:.0f} 笑い {vo[k, 1]:.0f}" if E1 else ""), flush=True)
    a, b = (np.array(R[k])[:, list(P).index("来ない")] for k in (0, 1)); e = np.sqrt(a.var() / len(a) + b.var() / len(b)); print(f"        来ない：A だけ ÷ B だけ {a.mean() / b.mean():.2f}（差 {(a.mean() - b.mean()) / e:+.1f} 標準誤差）", flush=True); N.c["learn"] = 1


print(f"== 乱数 {sd}・形 {it}・暮らし {LIFE}", flush=True); g = np.random.default_rng(sd + 7); test(0)
for i in range(4):
    if E1: N.kz = .01 if i < 2 else .01 / 30
    ro = Route() if E1 else None; r = life(T / 4, g, ro); print(f"  学ぶ間 {(i + 1) * T / 4:.0f}秒まで：" + " ".join(f"{k} {v:.2f}Hz" for k, v in r.items()) + (f"・声 1分に 泣き {sum(c == 0 for _, c in ro.log) / (T / 4) * 60:.1f} 笑い {sum(c == 1 for _, c in ro.log) / (T / 4) * 60:.1f}・入る総量の倍率 {float((N.Sum[emo, 0] / N.S0[emo, 0]).mean()):.2f}" if E1 else ""), flush=True)
test(T); print(f"  （{time.time() - t0:.0f}秒で計算）", flush=True)
