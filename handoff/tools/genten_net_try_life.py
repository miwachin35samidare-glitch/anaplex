"""genten_net_try_life — 見る・聞く・声を出す を揃えた暮らしで 一枚が掘れるか（みわ 12-26 17:10「目に色を見せながら色の名前を聞かせる、同時に発声も許す」「発声はどうなってる？」。37_足りないもの）。小さい大きさ・CPU
  使い方：python3 genten_net_try_life.py 暮らし 乱数 学ばせる秒（600,1800,7200 のように並べると 途中でも測る）
    暮らし：pair 物ごとに 決まった絵と名前が揃う ／ shuf 同じ6つの絵と6つの名前だが 組が毎回くじ（対照）／ shut 目は閉じたまま ／ voice pair ＋ 声の輪（口の体 → 音 → 自分の耳）／ mute voice と同じ声を出すが 自分の耳に返らない
  声（ハーネスの代わりの とても簡単な口。網の外）：声の体 60 を 8つの音に 7〜8体ずつ。53ms の撃ちが 他より多く 敷居を越えた音を 96ms 鳴らし、96ms 休む。鳴る音は 名前に使う8つの音と同じ形
  NEARP・TOI・ENTI：genten_net_try_wheel と同じ意味（案7 ＝ NEARP=3・案8 ＝ さらに TOI=1）／FORM に lf：耳と目を どちらも左に差す（LFY：耳の縦の割合）・sp：手前と中を 感覚ごとに分ける・s1：手前だけ分ける・eq：中と奥が受ける線の本数を 耳の側と目の側で半々に／EYER 左,右,上,下：目を差す四角（書かなければ .65,1,0,1）
  測り方（学びを止めて）：名前だけ・絵だけ を 6つ × 10回ずつ。所ごとに 物を当てる割合（6択 ＝ .17）：聞いて・見て・聞いた形で覚えて見た形を当てる（結びつき）
    声：自分で出した声への「来た」の体の撃ち と、同じ声を あとで録音として聞かせたときの撃ち（録音 ÷ 自分 ＞ 1 なら 自分の声を見込めている）
"""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import genten_net_try as G, genten_net_fast as F
torch.set_num_threads(1); life, sd, TT = sys.argv[1], int(sys.argv[2]), [float(x) for x in sys.argv[3].split(",")]; T = TT[-1]; t0 = time.time(); st = 1000 / G.STEP; KH = float(os.environ.get("KH", 1 / 30)); G.Net.kap *= KH; TH = float(os.environ.get("TH", 4))
it = tuple(x for x in os.environ.get("FORM", "").split(",") if x); N = F.Fast(G.small(seed=sd, try_=it, **{k_: int(os.environ[v_]) for k_, v_ in (("nearP", "NEARP"), ("toI", "TOI"), ("entI", "ENTI")) if v_ in os.environ}, **({"eyeRect": tuple(float(x) for x in os.environ["EYER"].split(","))} if "EYER" in os.environ else {}), **({"lfY": float(os.environ["LFY"])} if "LFY" in os.environ else {}))); E, V = N.c["ears"], N.c["eyes"]; q_ = np.random.default_rng(sd + 50); sym = (q_.random((8, 40)) < .25).astype(float); seq = q_.integers(8, size=(6, 6)); pic = (q_.random((6, V)) < .2).astype(float)
rep = np.flatnonzero(N.cls == G.REP); dp = N.depth[rep]; X = N.X[rep] / (N.c["W"] - 1); L_ = N.side[rep] == 0; Z = [("耳", L_ & (dp <= .5)), ("下", L_ & (dp > .5) & (dp <= 6)), ("中", L_ & (dp > 6) & (dp <= 11.5)), ("上", dp > 11.5), ("目側の中", ~L_ & (dp > 6) & (dp <= 11.5)), ("目側の下", ~L_ & (dp > .5) & (dp <= 6)), ("目", ~L_ & (dp <= .5))]
ep = np.flatnonzero(N.cls == G.EP); epe = ep[(N.X[ep] / (N.c["W"] - 1) < .2)]; va, vb = N.outs["声"]; gr = np.arange(vb - va) * 8 // (vb - va); one = np.eye(8)[gr]
pin = lambda b, im: torch.tensor(np.r_[2 + 58 * np.repeat(np.clip(b, 0, 1), E // 40), 1 + 25 * im] * G.DT / 1000, dtype=torch.float32)


class Mouth:
    def __init__(s): s.h = np.zeros((5, 8)); s.on = -1; s.left = 0; s.n = np.zeros(8, int); s.log = []
    def __call__(s, spk):
        s.h = np.r_[s.h[1:], (spk[va:vb] @ one)[None]]
        if s.left > -9: s.left -= 1
        if s.left <= 0: s.on = -1
        if s.left <= -9:
            c = s.h.sum(0); j = int(c.argmax())
            if c[j] >= TH: s.on, s.left = j, 9; s.n[j] += 1
        s.log.append(s.on); return s.on


PG = [os.environ["PROG"], 0.] if "PROG" in os.environ else None


def run(sec, g, mouth, words=True):
    """暮らし：1つの物 ＝ 名前 6音 ＋ 無音 2音ぶん（0.77秒）。絵は その間ずっと"""
    sp = np.zeros(N.N); on = -1
    for k in range(int(sec * st)):
        if PG and k % 5000 == 0: PG[1] += k > 0 and 5000 / st / 60; open(PG[0], "w").write(f"{PG[1]:.0f}")
        j = (k // 9) % 8
        if k % 72 == 0: w = int(g.integers(6)); v = w if life in ("pair", "voice", "mute") else int(g.integers(6)); im = np.zeros(V) if life == "shut" else pic[v]
        b = sym[seq[w][j]] if j < 6 and words else np.zeros(40)
        if on >= 0 and life == "voice": b = b + sym[on]
        sp = N.step(pin(b, im)).numpy()
        if mouth: on = mouth(sp)


def show(kind, g):
    C, lab = [], []; o = np.concatenate([g.permutation(6) for _ in range(10)])
    for w in o:
        a = np.zeros(len(rep))
        for k in range(72):
            j = k // 9; a += N.step(pin(sym[seq[w][j]] if kind == "聞く" and j < 6 else np.zeros(40), pic[w] if kind == "見る" else np.zeros(V))).numpy()[rep]
        C.append(a); lab.append(w)
    return np.array(C), np.array(lab)


def cen(C, l, m, s_): M = np.stack([((C[l == q] - m) / s_).mean(0) for q in range(6)]); return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)


def dec(C, l):
    ok = 0
    for k in range(10):
        t = np.arange(len(l)) // 6 == k; a = ~t; m, s_ = C[a].mean(0), C[a].std(0) + .5; ok += (((C[t] - m) / s_ @ cen(C[a], l[a], m, s_).T).argmax(1) == l[t]).sum()
    return ok / len(l)


def cross(A, la, B, lb):
    r = []
    for P, p, Q, q in ((A, la, B, lb), (B, lb, A, la)): r.append((((Q - Q.mean(0)) / (Q.std(0) + .5) @ cen(P, p, P.mean(0), P.std(0) + .5).T).argmax(1) == q).mean())
    return float(np.mean(r))


def test(tag):
    N.c["learn"] = 0; g = np.random.default_rng(999); A, la = show("聞く", g); B, lb = show("見る", g); D = [(dec(A[:, z], la), dec(B[:, z], lb), cross(A[:, z], la, B[:, z], lb)) for _, z in Z]
    if SV: keep.update({f"A{tag:.0f}": A.astype(np.uint16), f"B{tag:.0f}": B.astype(np.uint16), f"la{tag:.0f}": la, f"lb{tag:.0f}": lb})
    print(f"  {tag:>4.0f}秒 聞いて/見て/結びつき " + "　".join(f"{n_} {a:.2f}/{b:.2f}/{c:.2f}" for (n_, _), (a, b, c) in zip(Z, D)) + f"　| 表現 {A.sum(0).mean() / (60 * 72 / st):.2f}Hz", flush=True)
    if life in ("voice", "mute"):                                             # 無言で放っておき、自分の声 → 同じ声を録音で
        M = Mouth(); own = []; on = -1; O = []
        for k in range(int(50 * st)): sp = N.step(pin(sym[on] if on >= 0 else np.zeros(40), np.zeros(V))).numpy(); O.append(on); own.append(sp[epe].mean() * st); on = M(sp)
        re = [N.step(pin(sym[o] if o >= 0 else np.zeros(40), np.zeros(V))).numpy()[epe].mean() * st for o in O]; O, own, re = np.array(O), np.array(own), np.array(re); s_ = np.flatnonzero((O >= 0) & (np.r_[-1, O[:-1]] < 0)); s_ = s_[(s_ > 5) & (s_ < len(O) - 14)]; f = lambda y: np.mean([y[i:i + 12].mean() for i in s_]) if len(s_) else np.nan
        q = O < 0; print(f"        声 {len(s_) / 50:.2f}回/秒・音の種類ごと {M.n.tolist()}・来た（耳のそば）自分 {f(own):.2f} 録音 {f(re):.2f} 録音÷自分 {f(re) / f(own):.2f}（黙っている間 {own[q].mean():.2f}/{re[q].mean():.2f}Hz）", flush=True)
    N.c["learn"] = 1


print(f"== 暮らし {life}・乱数 {sd}・形 {it}（6択のでたらめ .17）", flush=True); g = np.random.default_rng(sd + 7); SV = os.environ.get("SAVE"); keep = dict(x=N.X[rep], y=N.Y[rep], depth=dp); mouth = Mouth() if life in ("voice", "mute") else None; test(0)
for a_, b_ in zip([0] + TT[:-1], TT): run(b_ - a_, g, mouth); test(b_)
if mouth: a = np.array(mouth.log); n = len(a) // 4; print("        学ぶ間の声（回/秒、4つに分けて）", [round(float(((a[i * n:(i + 1) * n] >= 0) & (np.r_[-1, a[i * n:(i + 1) * n - 1]] < 0)).sum() / (n / st)), 2) for i in range(4)], "音ごと", mouth.n.tolist())
print(f"  （{time.time() - t0:.0f}秒で計算）", flush=True)
if SV: np.savez_compressed(SV, **keep)
