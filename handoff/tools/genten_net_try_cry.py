"""genten_net_try_cry — 泣き・笑いの道の試し（みわ 12-26 23:37「それでやってみよう」。37_足りないもの の 23時50分）。小さい大きさ・CPU・写しだけ（本体は変えない）
  暮らし cue：6つの名前のうち A の3つには いつも同じ絵が付く・B の3つには 絵が来ない（目は開いたまま 何も見えない）。1つ 0.77秒＋間 0.77秒
  当て方（学びを止めて。32回ずつ くじ順）：A だけ（来るはずの絵が来ない）／ B だけ（いつも通り 絵は無い）／ A＋絵（いつも通り）／ B＋絵（来ないはずの絵が来た）
    A だけ と B だけ は 音だけで 入力の量は同じ ⇒ 差は 見込みの差。どの音が A かは 乱数ごとに違う
  使い方：python3 genten_net_try_cry.py 乱数 学ばせる秒   環境変数 FORM（既定 r0,tg）・E1（空 ＝ 集まり無し ／ e2 始めから自分で出る形 ／ e1 ／ e1r ＝ 送り手だけ でたらめ）・EMJ 集まりの中の線の始めの総量・EMX 一枚からの線の始めの倍率（genten_net_try の emJ・emX）・SAVE 1歩ごとの記録の置き場所・LIFE cue ／ half（どの名前にも 半分の割合で絵が来る ＝ 見込みに差が無い対照）
"""
import os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, torch
import genten_net_try as G, genten_net_fast as F
torch.set_num_threads(1); sd, T = int(sys.argv[1]), float(sys.argv[2]); st = 1000 / G.STEP; t0 = time.time(); G.Net.kap *= 1 / 30; E1 = os.environ.get("E1", ""); it = tuple(x for x in os.environ.get("FORM", "r0,tg").split(",") + [E1] if x); LIFE = os.environ.get("LIFE", "cue")
EMJ, EMX = float(os.environ.get("EMJ", 0)), float(os.environ.get("EMX", 1)); N = F.Fast(G.small(seed=sd, try_=it, emJ=EMJ, emX=EMX, **(dict(outs=(("声", 60), ("見る点", 64))) if E1 == "e2" else {}))); E, V = N.c["ears"], N.c["eyes"]; q_ = np.random.default_rng(sd + 50); sym = (q_.random((8, 40)) < .25).astype(float); seq = q_.integers(8, size=(6, 6)); pic = (q_.random((6, V)) < .2).astype(float)
pin = lambda b, im: torch.tensor(np.r_[2 + 58 * np.repeat(np.clip(b, 0, 1), E // 40), 1 + 25 * im] * G.DT / 1000, dtype=torch.float32); x = np.r_[N.X / (N.c["W"] - 1), np.full(N.n - N.ns, -1.)]; Z0, V0 = np.zeros(40), np.zeros(V)
P = {"来た": (N.cls == G.EP), "来ない": (N.cls == G.EM), "来た目": (N.cls == G.EP) & (x > .6), "来ない目": (N.cls == G.EM) & (x > .6), "表現": N.cls == G.REP}
if E1: P.update({"泣き": N.cls == G.CRY, "笑い": N.cls == G.LAU})
INL = torch.as_tensor(np.flatnonzero(np.isin(N.bun.numpy(), [j for j, q in enumerate(N.names) if q in ("泣きどうし", "笑いどうし")]))) if E1 == "e2" else None; LOG = [] if os.environ.get("SAVE") else None      # SAVE=ファイル：1歩ごとに 泣き・笑いの撃った割合・撃ち・表現の撃ち・集まりの中の線の いまの総量（1体あたり）
KS = ("A だけ", "B だけ", "A＋絵", "B＋絵"); emo = np.flatnonzero(np.isin(N.cls, (18, 19))) if E1 else None


class Route:
    """泣き・笑いの道 → 口：集まりの半分ずつの撃ちの平均を 筋の形でならし READ_TH を越えたら その決まった声（口の読みと同じ筋・同じ敷居）"""
    def __init__(s):
        import math
        w = 2 * math.pi * 6.1; h = G.STEP / 1000 / 20; M = np.eye(3)
        for _ in range(20): S = np.array([[1, 0, 0], [-w * w * h, 1 - 2 * .69 * w * h, w * w * h], [0, 0, 1.]]); S[0] = S[0] + h * S[1]; M = S @ M
        s.M, s.y, s.v, s.u, s.t, s.end, s.log = M, np.zeros(2), np.zeros(2), np.zeros(2), 0, 0, []; s.r = np.zeros(2); s.mx = np.zeros(2)
    def __call__(s, sp):
        if LOG is not None: LOG.append([np.minimum(sp[:N.n][N.cls == k], 1).mean() for k in (18, 19)] + [sp[:N.n][N.cls == k].mean() for k in (18, 19)] + [sp[:N.n][P["表現"]].mean(), float(N.w[INL].sum()) / 40 if INL is not None else 0.])
        u, s.u = s.u, np.array([np.minimum(sp[:N.n][N.cls == k], 1).mean() for k in (18, 19)]); M = s.M; s.y, s.v = M[0, 0] * s.y + M[0, 1] * s.v + M[0, 2] * u, M[1, 0] * s.y + M[1, 1] * s.v + M[1, 2] * u; s.t += 1; s.r += [sp[:N.n][N.cls == k].mean() for k in (18, 19)]; s.mx = np.maximum(s.mx, s.y)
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


def alone(sec):
    """音も絵も無しで放っておく（学びは止めずに）：泣き・笑いの回数と、見る点の体が 自分から撃つか・目が動くか（読み方は【C】：縦横 32体ずつ、撃った体の番号の平均を 声と同じ筋の形でならす。0〜1）"""
    ro = Route(); a, b = N.outs["見る点"]; yk = np.linspace(0, 1, 32); num = np.zeros((2, 2)); M = ro.M; z = np.zeros((2, 4)); vz = np.zeros((2, 4)); tr = []; R = np.zeros(b - a); c = []
    for k in range(int(sec * st)):
        sp = N.step(pin(Z0, V0)).numpy(); ro(sp); q = np.minimum(sp[a:b], 1).reshape(2, 32); R += sp[a:b]; c.append(sp[a:b].sum()); u = np.stack([(q * yk).sum(1), q.sum(1)]).reshape(-1); y = z.reshape(-1)[:4]; v = vz.reshape(-1)[:4]; y, v = M[0, 0] * y + M[0, 1] * v + M[0, 2] * u, M[1, 0] * y + M[1, 1] * v + M[1, 2] * u; z[0], vz[0] = y, v; tr.append(np.where(y[2:] > .3, y[:2] / np.maximum(y[2:], .3), np.nan))
    tr = np.array(tr); ok = ~np.isnan(tr).any(1); d = np.hypot(*np.diff(tr, axis=0)[ok[1:] & ok[:-1]].T); c = np.array(c); m = c[:len(c) // 10 * 10].reshape(-1, 10).sum(1); jump = np.hypot(*(tr[5:] - tr[:-5]).T); jump = jump[~np.isnan(jump)]
    print(f"        放っておく {sec:.0f}秒：泣き {sum(c_ == 0 for _, c_ in ro.log) / sec * 60:.1f}・笑い {sum(c_ == 1 for _, c_ in ro.log) / sec * 60:.1f}（1分に）・集まりの率 {ro.r[0] / sec:.2f}/{ro.r[1] / sec:.2f}Hz・山 {ro.mx[0]:.2f}/{ro.mx[1]:.2f}（敷居 .20）　見る点の体 {R.mean() / sec:.2f}Hz・そろい {m.var() / max(m.mean(), 1e-9):.1f}・目の位置の散らばり 横 {np.nanstd(tr[:, 0]):.2f} 縦 {np.nanstd(tr[:, 1]):.2f}・53ms で 0.1 より動いた割合 {(jump > .1).mean():.2f}", flush=True)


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


print(f"== 乱数 {sd}・形 {it}・暮らし {LIFE}", flush=True); g = np.random.default_rng(sd + 7); QUICK = os.environ.get("QUICK") == "1"      # QUICK=1：絵を抜く試しを省き、放っておくのだけ見る
KZ = float(os.environ.get("KZ", N.kap))      # 泣き・笑いの集まりの 率を戻す速さ（既定は 一枚と同じ）
if not QUICK: test(0)
if E1 == 'e2': N.kz = KZ; alone(60)
for i in range(4):
    if E1: N.kz = KZ if E1 == 'e2' else .01 if i < 2 else .01 / 30
    ro = Route() if E1 else None; r = life(T / 4, g, ro); print(f"  学ぶ間 {(i + 1) * T / 4:.0f}秒まで：" + " ".join(f"{k} {v:.2f}Hz" for k, v in r.items()) + (f"・声 1分に 泣き {sum(c == 0 for _, c in ro.log) / (T / 4) * 60:.1f} 笑い {sum(c == 1 for _, c in ro.log) / (T / 4) * 60:.1f}・入る総量の倍率 {float((N.Sum[emo, 0] / N.S0[emo, 0]).mean()):.2f}" if E1 else ""), flush=True)

if E1 == 'e2': alone(60)
if not QUICK: test(T)
if LOG: np.save(os.environ["SAVE"], np.array(LOG, np.float32))
print(f"  （{time.time() - t0:.0f}秒で計算）", flush=True)
