"""genten_net_try_heard — 返事の音が 網のどこで消えるか（入口 → 来た → 信号①）を、残しておいた網の姿で見る（組み表_泣き笑い §21。写しだけ・学びは止めて測る）
  使い方：OUTE=1 OUTH=0 OUTI=0 python3 genten_net_try_heard.py 乱数 姿.pt|0 書き先.npz（0 ＝ 学ぶ前）。環境変数は 姿を残したときと同じに
  静けさ 5秒 ⇒ 音 0.58秒（9歩×6つ）・間 2.5秒 を くり返す：暮らしで聞いてきた言葉3つ × 8回・初めての言葉3つ × 8回（でたらめな順）
  CUT=all・ins・ind：測るときだけ 入口 → 抑え の線を切る（どこで消えるかの切り分け）／REPN くり返し（8）
  録るもの：1歩ごとに 耳のそばの 種類ごとの率・①と②・種類（来た・来ない・表現・抑え2種）ごと 束ごとの 入り（太さ × 送り手の撃ち。減り・遅れは入れない）
"""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "../tree"), H]
import numpy as np, torch, mouth as MO
sys.path.remove(os.path.join(H, "../tree"))
import genten_net_try as G, genten_net_fast as F
ev = os.environ.get; torch.set_num_threads(1); st = 1000 / G.STEP


def make(sd):
    mo = MO.Mouth(); TYPE = [([(0, .001, .35, float(np.log(450)))], 2.0), ([(1, .02, .08, float(np.log(320)))], 1.0)]; pat = np.stack([mo.encode(*t)[0] for t in TYPE])
    return F.Fast(G.small(seed=sd, try_=("r0", "tg", "e3", "e4"), outs=(("声", 840), ("見る点", 64)), emR=ev("EMR", "N"), emD=float(ev("EMD", 30)), emDl=float(ev("EMDL", 45)), emDi=1., emPat=pat, emOut=float(ev("OUTW", 30)), emCopy=int(ev("COPY", 1)), outE=int(ev("OUTE", 0)), outH=int(ev("OUTH", 1)), outI=int(ev("OUTI", 1)), entI=int(ev("ENTI", 1)), **(eval(ev("CFG", "{}")))))


def words(sd):
    q = np.random.default_rng(sd + 50); sym = (q.random((8, 40)) < .25).astype(float); seq = q.integers(8, size=(3, 6)); q2 = np.random.default_rng(sd + 777); s2 = (q2.random((8, 40)) < .25).astype(float)
    f = lambda S, j: np.concatenate([np.repeat(S[k][None], 9, 0) for k in seq[j]]); return [f(sym, j) for j in range(3)] + [f(s2, j) for j in range(3)]


if __name__ == "__main__":
    sd, src, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]; G.Net.kap *= 1 / 30; N = make(sd)
    if src != "0": F.load(N, torch.load(src))
    N.c["learn"] = 0; E, V = N.c["ears"], N.c["eyes"]; W = words(sd); g = np.random.default_rng(5); od = np.concatenate([g.permutation(6) for _ in range(int(ev('REPN', 8)))]); gap = int(2.5 * st); T0 = int(5 * st)
    if ev("CUT"):                                                         # 測るときだけ：入口 → 抑え を切る（all 両方・ins 細胞体側・ind 樹状突起側）
        b_, c_ = N.bun.numpy(), N.cls[N.recv.numpy() >> 2]; N.w[torch.as_tensor((b_ == N.names.index("入口 → 抑え")) & np.isin(c_, {"all": (G.INS, G.IND), "ins": (G.INS,), "ind": (G.IND,)}[ev("CUT")]))] = 0.
    pin = lambda b: torch.tensor(np.r_[2 + 58 * np.repeat(np.clip(b, 0, 1), E // 40), np.ones(V)] * G.DT / 1000, dtype=torch.float32)
    x = np.r_[N.X / (N.c["W"] - 1), np.full(N.n - N.ns, 9.)]; ear = x < .25; Q = [("来た耳", (N.cls == G.EP) & ear), ("来ない耳", (N.cls == G.EM) & ear), ("表現耳", (N.cls == G.REP) & ear), ("抑え細耳", (N.cls == G.INS) & ear), ("抑え樹耳", (N.cls == G.IND) & ear), ("来た他", (N.cls == G.EP) & ~ear), ("来ない他", (N.cls == G.EM) & ~ear), ("表現他", (N.cls == G.REP) & ~ear), ("①体", N.cls == G.S1E), ("①抑え", N.cls == G.S1I)]
    r = N.recv.numpy(); rb = r >> 2; bun = N.bun.numpy(); w = N.w.numpy(); L = []; I = []; sel = []
    for j, (_, m) in enumerate(Q): e = np.flatnonzero(m[rb]); sel.append((e, N.p_snd[e], bun[e], m.sum()))
    ids = [np.flatnonzero(m) for _, m in Q]; nb = len(N.names); on = []; per = []; seq = [(None, T0)] + [z for w_ in od for z in ((w_, 54), (None, gap))]
    sndear = None
    for q, ln in seq:
        if q is not None: on.append((len(L), q))
        for k in range(ln):
            sp = N.step(pin(W[q][k] if q is not None else np.zeros(40))).numpy(); L.append([sp[i].mean() * st for i in ids] + [float(N.S1), float(N.S2)]); I.append([np.bincount(b, w[e] * sp[p], nb) / m for e, p, b, m in sel]); per.append(sp[np.r_[ids[0], ids[2]]].astype(np.uint8))
    np.savez_compressed(out, L=np.array(L, np.float32), I=np.array(I, np.float32), on=np.array(on), names=N.names, Q=[a for a, _ in Q], per=np.array(per), n0=len(ids[0])); print(sd, src[-14:], "済み", flush=True)
