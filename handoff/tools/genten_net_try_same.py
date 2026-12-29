"""genten_net_try_same — 同じ音を聞いたら 一枚が同じ様子になるか・見込みが中身を運ぶかを、残しておいた網の姿で所ごとに測る（37 の順の2つ目。写しだけ・学びは止めて測る）
  使い方：（姿を残したときと同じ環境変数で）python3 genten_net_try_same.py 乱数 姿.pt|0 書き先.npz（0 ＝ 学ぶ前）
  NEARX 倍：測るときだけ 近くの一枚どうしの線を その倍の太さにする
  聞かせる物（0.58秒・間 0.64秒・REPN 12回ずつ でたらめな順）：0〜2 暮らしで聞いた言葉／3〜5 初めての言葉／6〜8 聞いた言葉の 前半と 別の聞いた言葉の 後半を つないだ物（後半の音は 0〜2 と同じ・前からの続きだけ違う）
  所：入口からの遠さ（耳 ≤.5・下 ≤6・中 ≤11.5・上）。出すもの 所ごとに：
    似かた ＝ 同じ言葉どうし − 違う言葉どうし（撃ちの数、平均を引いた相関）／半分 ＝ 半分ずつの平均の様子が合うか／当て ＝ 3択（でたらめ .33。1回を抜いて 平均の様子と比べる）／後 ＝ 音が終わって 0.1〜0.5秒の 当て（覚えているか）
    見込み ＝ 後半の「来た」の撃ち：続きが違う時 ÷ いつもの続き（1 より上 ＝ 中身を見込んでいる）・「来ない」も同じ
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
if os.environ.get("NOGPU"): torch.cuda.is_available = lambda: False
import genten_net_try_heard as H, genten_net_try as G, genten_net_fast as F
sd, src, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]; G.Net.kap *= 1 / 30; N = H.make(sd)
if src != "0": F.load(N, torch.load(src))
if os.environ.get("NEARX"): N.w[torch.as_tensor(N.bun.numpy() == N.names.index("表現 → 表現（近く）"))] *= float(os.environ["NEARX"])      # 測るときだけ：近くの一枚どうしの線の太さの倍（0 で切る）
N.c["learn"] = 0; E, V = N.c["ears"], N.c["eyes"]; W = H.words(sd); W += [np.concatenate([W[j][:27], W[(j + 1) % 3][27:]]) for j in range(3)]; g = np.random.default_rng(5); od = np.concatenate([g.permutation(9) for _ in range(int(os.environ.get("REPN", 12)))])
pin = lambda b: torch.tensor(np.r_[2 + 58 * np.repeat(b, E // 40), np.ones(V)] * G.DT / 1000, dtype=torch.float32); X = N.X / (N.c["W"] - 1); dp = N.depth[:N.ns]; L_ = X[:N.ns] < .375
Z = [("耳", L_ & (dp <= .5)), ("下", L_ & (dp > .5) & (dp <= 6)), ("中", L_ & (dp > 6) & (dp <= 11.5)), ("上", dp > 11.5)]; cl = N.cls[:N.ns]; S = []
for _ in range(280): N.step(pin(np.zeros(40)))
for w in od:
    R = np.stack([N.step(pin(W[w][k] if k < 54 else np.zeros(40))).numpy()[:N.ns].astype(np.uint8) for k in range(114)]); S.append(np.stack([R[8:54].sum(0), R[64:107].sum(0), R[31:58].sum(0)]))
S = np.array(S, float); ro = np.random.default_rng(1)


def zs(Y): Y = Y - Y.mean(0); return Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-9)


def meas(Y, l):
    Q = zs(Y); C = Q @ Q.T; iu = np.triu(np.ones_like(C, bool), 1); sm = l[:, None] == l[None]; u = np.unique(l); ok = 0; h = []
    for i in range(len(l)):
        t = np.arange(len(l)) != i; m = Y[t].mean(0); M = np.stack([Y[t & (l == a)].mean(0) - m for a in u]); ok += u[np.argmax([np.dot(Y[i] - m, q) / (np.linalg.norm(q) + 1e-9) for q in M])] == l[i]
    for _ in range(40):
        s = ro.random(len(l)) < .5; P = []
        for q in (s, ~s): p = np.stack([Y[q & (l == a)].mean(0) if (q & (l == a)).any() else np.zeros(Y.shape[1]) for a in u]); P.append(p - p.mean(0))
        h.append(np.mean([np.corrcoef(P[0][i], P[1][i])[0, 1] for i in range(len(u))]))
    return C[iu & sm].mean() - C[iu & ~sm].mean(), np.nanmean(h), ok / len(l)


T = {}
for nm, z in Z:
    r = z & (cl == G.REP); a, b = od < 3, (od >= 3) & (od < 6); T[nm] = [*meas(S[a][:, 0][:, r], od[a]), meas(S[b][:, 0][:, r], od[b])[2], meas(S[a][:, 1][:, r], od[a])[2]]
    for k in (G.EP, G.EM):
        e = z & (cl == k); n_ = S[a][:, 2][:, e].mean(1); d_ = S[od >= 6][:, 2][:, e].mean(1); T[nm] += [d_.mean() / max(n_.mean(), 1e-9), np.sqrt(n_.var() / len(n_) + d_.var() / len(d_)) / max(n_.mean(), 1e-9)]
    print(f"{sd} {os.path.basename(src)[-16:]:>16} {nm} {int(r.sum()):4d}体 似かた {T[nm][0]:+.3f} 半分 {T[nm][1]:+.2f} 当て 聞いた {T[nm][2]:.2f} 初めて {T[nm][3]:.2f} 後 {T[nm][4]:.2f}｜見込み 来た {T[nm][5]:.2f}±{T[nm][6]:.2f} 来ない {T[nm][7]:.2f}±{T[nm][8]:.2f}", flush=True)
np.savez(out, T=np.array([T[n] for n, _ in Z]), od=od, S=S.astype(np.uint8), Z=np.stack([z for _, z in Z]), cl=cl)
