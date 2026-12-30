"""genten_net_drift — 長く回す間に 一枚の線の何がずれたか：前の網と 後の網で、束ごとの線の太さの付き方を比べる（38 の A。写しだけ・残してある網と 入れ替えの測りを読むだけで 何も回さない）
  使い方：python3 genten_net_drift.py [乱数 2,3,4,5,6,7] [案 案7]（genten_run_swap.py が終わったあと。前後の網の選び方は そちらと同じ）。書き先 ~/genten_out/swap/ずれ.txt
  出す量（受け手は 表現の体。乱数ごと）：
    効く本数 ＝ (太さの和)² ÷ 太さの2乗の和 ÷ 本数（1 なら全部同じ太さ・小さいほど 少ない線に寄る）
    偏り ＝ その束の太さのうち、いちばん多く出している送り手 5% が持つ割合
    言葉 ＝ 送り手と受け手の「9つの音への答え方」の似かた（相関）を 太さで重み付けした平均 − ただの平均（上がる ＝ 同じ音に答える相手へ太い）
    騒ぎ ＝ 同じく「同じ音の時の 毎回のずれ」の相関で（上がる ＝ 音と関わりなく 一緒に揺れる相手へ太い）。答え方・ずれは その網じしんの測りから。撃ちが少ないので 1本ずつは粗い
"""
import os, sys, numpy as np
sd = sys.argv[1] if len(sys.argv) > 1 else "2,3,4,5,6,7"; arm = sys.argv[2] if len(sys.argv) > 2 else "案7"; os.environ["SWARM"] = arm; sys.argv = ["x", "6", sd]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import genten_run_swap as S, torch
B = (("縦・入口から", (0,)), ("縦・下から", (1,)), ("近く", (2,)), ("遠く", (3,)), ("表現 → 抑え", (7,)), ("抑え →", (12, 13)))


def one(net, meas):
    s = torch.load(net, map_location="cpu")["net"]; z = np.load(meas); X = z["S"][:, 0].astype(float); od = z["od"]; ns = X.shape[1]; wd = np.stack([X[od == a].mean(0) for a in range(9)]); u = lambda A: (lambda c: c / (np.linalg.norm(c, axis=0) + 1e-9))(A - A.mean(0)); T, V = u(wd), u(X - wd[od])
    b, w, rc, dg, rep = s["bun"].numpy(), s["w"].numpy().astype(float), s["recv"].numpy() >> 2, s["deg"].numpy(), s["is_rep"].numpy(); sn = np.repeat(np.arange(len(dg)), dg); o = {}
    for nm, q in B:
        m = np.isin(b, q) & (rc < ns); m &= ~rep[np.minimum(rc, len(rep) - 1)] if nm == "表現 → 抑え" else rep[np.minimum(rc, len(rep) - 1)]; W, r, n_ = w[m], rc[m], sn[m]; k = np.bincount(r, minlength=ns); k_ = k > 0; ne = (np.bincount(r, W, ns)[k_] ** 2 / np.maximum(np.bincount(r, W * W, ns)[k_], 1e-12) / k[k_]).mean()
        O = np.bincount(n_, W); O = np.sort(O[np.bincount(n_) > 0])[::-1]; v = [ne, O[:max(1, len(O) // 20)].sum() / O.sum()]; ok = n_ < ns; i, j, W = n_[ok], r[ok], W[ok]
        for A in (T, V):
            if not ok.any(): v.append(np.nan); continue
            c = np.concatenate([np.einsum("ti,ti->i", A[:, i[a:a + 200000]], A[:, j[a:a + 200000]]) for a in range(0, len(i), 200000)]); v.append((c * W).sum() / W.sum() - c.mean())
        o[nm] = v
    return o


if __name__ == "__main__":
    out = []; P = lambda *x: (print(*x), out.append(" ".join(map(str, x)))); R = []; a = arm
    for s in S.SD: p, q = S.pair(a, s); R.append((one(p, S.res(a, s, "fwd", "none")), one(q, S.res(a, s, "back", "none"))))
    P(f"線の付き方のずれ・{a}・小さい網の写し（前 ⇒ 後、乱数 {sd} の順。前後は 結果.txt と同じ網）")
    for nm, _ in B:
        for k, l in enumerate(("効く本数", "偏り", "言葉", "騒ぎ")):
            x = np.array([[e[nm][k] for e in r] for r in R])
            if not np.isnan(x).any(): P(f"  {nm}｜{l}｜平均 {x[:, 0].mean():.3f} ⇒ {x[:, 1].mean():.3f}｜前 " + " ".join(f"{v:.3f}" for v in x[:, 0]) + "｜後 " + " ".join(f"{v:.3f}" for v in x[:, 1]) + f"｜上がった {(x[:, 1] > x[:, 0]).sum()}/{len(x)}")
    open(f"{S.O}/ずれ.txt", "w").write("\n".join(out) + "\n")
