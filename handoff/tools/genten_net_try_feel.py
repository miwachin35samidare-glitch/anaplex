"""genten_net_try_feel — ① 前の枝の口（tree/mouth.py・筋・作り物の声）を小さい網につなぐと 鳴るか・黙っていられるか ② 「来るはずの物が来ない」「違う物が来る」で 信号と誤差の体が動くか（泣き・笑いの元になる状態が 網の中にもうあるか）。小さい大きさ・CPU
  使い方：python3 genten_net_try_feel.py 乱数 学ばせる秒   環境変数 FORM（例 "r0,tg"）・LIFE pair／shuf（組が毎回くじ ＝ 見込みが立たない対照）
  暮らし：名前 6音 ＋ 無音（0.77秒）と、その間ずっと 絵。6つの物を でたらめな順に。声が出たら 自分の耳に返る
  当て方（学びを止めて・口は読まない）：いつもの組 ／ 名前だけ（絵が来ない）／ 違う絵 ／ 絵だけ を くじで各 24回、間に 0.77秒の何も無い時間
"""
import os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "../tree"), H]
import numpy as np, torch
import life as LF, mouth as MO, babble; sys.path.remove(os.path.join(H, "../tree"))      # tree と tools に同じ名前の部品がある
import genten_net_try as G, genten_net_fast as F
torch.set_num_threads(1); sd, T = int(sys.argv[1]), float(sys.argv[2]); st = 1000 / G.STEP; t0 = time.time(); G.Net.kap *= 1 / 30; it = tuple(x for x in os.environ.get("FORM", "").split(",") if x); LIFE = os.environ.get("LIFE", "pair")
N = F.Fast(G.small(seed=sd, try_=it, outs=(("声", 840), ("見る点", 12)))); E, V = N.c["ears"], N.c["eyes"]; q_ = np.random.default_rng(sd + 50); sym = (q_.random((8, 40)) < .25).astype(float); seq = q_.integers(8, size=(6, 6)); pic = (q_.random((6, V)) < .2).astype(float)
pin = lambda b, im: torch.tensor(np.r_[2 + 58 * np.repeat(np.clip(b, 0, 1), E // 40), 1 + 25 * im] * G.DT / 1000, dtype=torch.float32); va, vb = N.outs["声"]; x = N.X / (N.c["W"] - 1); eye = np.zeros(N.n, bool); eye[:N.ns] = x > .6
P = {"来た（目の側）": (N.cls == G.EP) & eye, "来ない（目の側）": (N.cls == G.EM) & eye, "信号①の体": N.cls == G.S1E, "信号②の体": N.cls == G.S2E}


class Voice:                                                                   # 前の枝の口：筋の形でならし READ_TH を越えた体の型を読む（life._mouth と同じ）。声は作り物（VOICEVOX は容器に無い）
    def __init__(s): s.mo, s.mus, s.vo, s.end, s.q, s.log, s.t, s.said = MO.Mouth(), LF.Muscle(840, "cpu"), LF.FakeVoice(0), 0, None, [], 0, []
    def __call__(s, spk):
        f = s.mus.step(torch.as_tensor(np.minimum(spk[va:vb], 1))); s.t += 1
        if s.t >= s.end and bool((f[:512] >= MO.READ_TH).any()):
            said, v = s.mo.decode((f >= MO.READ_TH).float().numpy()[None])
            if said: m = s.vo.sound(said, v); s.q = s.vo.encode(m).reshape(len(m), 40, 10).mean(2); s.i = 0; s.end = s.t + len(m) - 20; s.log.append(s.t); s.said.append([k for k, *_ in said])
        if s.q is None: return None
        if s.i >= len(s.q): s.q = None; return None
        s.i += 1; return s.q[s.i - 1]


W_ = []                                                                       # 歩ごとの 表現の体・声の体の 撃ち（そろって撃つかを見る）
rep_ = N.cls[:N.n] == G.REP


def wave(nm):
    a = np.array(W_); W_.clear(); o = []
    for j, (q, n) in enumerate((("表現", rep_.sum()), ("声の体", vb - va))):
        y = a[:, j]; m = y[:len(y) // 10 * 10].reshape(-1, 10).sum(1); o.append(f"{q} {y.mean() * st / n:.2f}Hz・そろい {m.var() / m.mean():.1f}（ばらばらなら 1）・静まる間 {(m < .2 * m.mean()).mean():.2f}")
    print(f"        {nm}：" + "　".join(o) + f"　表現と声の体の連れ動き {np.corrcoef(a[:, 0], a[:, 1])[0, 1]:.2f}", flush=True)


def run(sec, g, vo):
    b_ = None; r = np.zeros(840)
    for k in range(int(sec * st)):
        j = (k // 9) % 8
        if k % 72 == 0: w = int(g.integers(6)); im = pic[w if LIFE == "pair" else int(g.integers(6))]
        b = sym[seq[w][j]] if j < 6 else np.zeros(40)
        if b_ is not None: b = np.maximum(b, b_)
        sp = N.step(pin(b, im)).numpy(); r += sp[va:vb]; b_ = vo(sp); W_.append((sp[:N.n][rep_].sum(), sp[va:vb].sum()))
    return r / sec


def dice(r, sec, g):                                                          # 対照：体ごとの率は同じで 撃つ時だけでたらめ にしたら 1分に何回鳴るか
    vo = Voice(); p = r / st; z = np.zeros(vb)
    for k in range(int(sec * st)): z[va:vb] = g.random(840) < p; vo(z)
    return len(vo.log) / sec * 60


def quiet(sec, vo):                                                            # 何も聞かせず見せずに 放っておく
    b_ = None; r = np.zeros(840)
    for k in range(int(sec * st)): sp = N.step(pin(b_ if b_ is not None else np.zeros(40), np.zeros(V))).numpy(); r += sp[va:vb]; b_ = vo(sp); W_.append((sp[:N.n][rep_].sum(), sp[va:vb].sum()))
    return r / sec


def test(tag):
    N.c["learn"] = 0; g = np.random.default_rng(999); kinds = np.concatenate([g.permutation(4) for _ in range(24)]); R = {k: [] for k in range(4)}
    for kd in kinds:
        w = int(g.integers(6)); im = {0: pic[w], 1: np.zeros(V), 2: pic[(w + 1 + int(g.integers(5))) % 6], 3: pic[w]}[int(kd)]; a = {k: 0. for k in P}; s = []
        for k in range(144):
            on = k >= 72; j = (k - 72) // 9; sp = N.step(pin(sym[seq[w][j]] if on and j < 6 and kd != 3 else np.zeros(40), im if on else np.zeros(V))).numpy()
            if on:
                for q in P: a[q] += sp[:N.n][P[q]].mean() * st / 72
                s.append((float(N.S1), float(N.S2)))
        R[int(kd)].append([*a.values(), *np.mean(s, 0)])
    print(f"  {tag:>4.0f}秒 " + "・".join(P) + "・①・②")
    for k, nm in enumerate(("いつもの組", "絵が来ない", "違う絵", "絵だけ")): v = np.array(R[k]); print(f"        {nm}：" + " ".join(f"{a:.2f}±{b:.2f}" for a, b in zip(v.mean(0), v.std(0) / np.sqrt(len(v)))), flush=True)
    N.c["learn"] = 1


print(f"== 乱数 {sd}・形 {it or 'いまの形'}・暮らし {LIFE}・口は前の枝のもの", flush=True); g = np.random.default_rng(sd + 7); test(0)
for i in range(4):
    vo = Voice(); r = run(T / 4, g, vo); print(f"  学ぶ間 {(i + 1) * T / 4:.0f}秒まで：声 1分に {len(vo.log) / (T / 4) * 60:.1f}回（同じ率のでたらめなら {dice(r, 150, np.random.default_rng(5)):.1f}回）・声の体の率 {r.mean():.2f}Hz（多い1割 {np.sort(r)[-84:].mean():.1f}Hz）・音の種類 {len({m for z in vo.said for m in z})}", flush=True); wave('暮らし')
vo = Voice(); r = quiet(30, vo); print(f"  放っておく30秒：声 1分に {len(vo.log) * 2}回・声の体の率 {r.mean():.2f}Hz", flush=True); wave('放っておく'); test(T); print(f"  （{time.time() - t0:.0f}秒で計算）", flush=True)
