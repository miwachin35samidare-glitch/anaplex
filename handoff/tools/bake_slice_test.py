"""焼けるかの試し（試し台だけ・網は変えない）12-01【み】「進めて」（01 の次の仕事 1）

型3 の切片（人の値：閾値 13.3／10.4・0.35・戻り先 0.35／0.76）を bench_slice --rec-io で録った
周ごとの「届いた興奮・届いた抑制・撃ったか」から、素子の形の小さな網を焼き、焼いた網で撃つ切片（bench_slice --baked）と並べる。
  入れる：届いた興奮の跡・届いた抑制の跡（τ 1.1〜35ms の6本ずつ）・自分の発火の跡（τ 1.1〜141ms の8本）【C】
  出す  ：この周に撃つ見込み（交差エントロピー）。形 20 → 32 → 1・tanh（いまの素子 8 → 32 → 1 と同じ1層）
  型ごと（表現 E・抑制の体 I）に1つずつ。分けは時間の前 70% で焼き、後ろ 30% で当たりを見る
⚠️ 膜の式（型3）は焼く的にだけ使う（50 §11）。入力の跡の τ・形の大きさは【C】
使い方：python3 bake_slice_test.py 出力.npz 録り1.npz [録り2.npz …] [--cell]（入力の強さの違う回を混ぜる・--cell 体ごとの性質も入れる）
"""
import sys, math
import numpy as np
import torch

CYC_MS = 10.67 / 10
TAUS_IN = np.array([1.1, 2.2, 4.4, 8.8, 17.6, 35.2], dtype=np.float32)
TAUS_OWN = np.array([1.1, 2.2, 4.4, 8.8, 17.6, 35.2, 70.4, 140.8], dtype=np.float32)


def traces(x, taus, lag):
    """x [周, 体] → [周, 体, τ]。lag=0：その周の入力まで入れる ／ lag=1：前の周まで（自分の発火）"""
    d = np.exp(-CYC_MS / taus).astype(np.float32)
    T_, n = x.shape
    out = np.empty((T_, n, len(taus)), np.float32)
    tr = np.zeros((n, len(taus)), np.float32)
    for t in range(T_):
        if lag == 0:
            tr = tr * d + x[t][:, None]
            out[t] = tr
        else:
            out[t] = tr
            tr = tr * d + x[t][:, None]
    return out


def feats(dex, ih, f):
    return np.concatenate([traces(dex, TAUS_IN, 0), traces(ih, TAUS_IN, 0), traces(f, TAUS_OWN, 1)], 2)


def bake(X, Y, cut, name, seed=0):
    torch.manual_seed(seed)
    Xtr, Ytr = torch.from_numpy(X[:cut].reshape(-1, X.shape[2])), torch.from_numpy(Y[:cut].reshape(-1))
    Xte, Yte = torch.from_numpy(X[cut:].reshape(-1, X.shape[2])), torch.from_numpy(Y[cut:].reshape(-1))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    rate = float(Ytr.mean())
    k = X.shape[2]
    W1 = (torch.randn(k, 32) / k ** 0.5).requires_grad_(); b1 = torch.zeros(32, requires_grad=True)
    W2 = (torch.randn(32, 1) / 32 ** 0.5).requires_grad_(); b2 = torch.tensor([math.log(rate / (1 - rate))], requires_grad=True)
    opt = torch.optim.Adam([W1, b1, W2, b2], lr=3e-3)
    lf = torch.nn.BCEWithLogitsLoss()
    f_ = lambda x: (torch.tanh(x @ W1 + b1) @ W2 + b2).squeeze(-1)
    n = len(Ytr)
    N_EP = 30
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, N_EP)
    for ep in range(N_EP):
        perm = torch.randperm(n)
        for i in range(0, n, 16384):
            j = perm[i:i + 16384]
            loss = lf(f_(Xtr[j]), Ytr[j])
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
        if (ep + 1) % 10 == 0:
            with torch.no_grad():
                lt = float(lf(f_(Xte), Yte))
            print(f"  [{name}] 回 {ep + 1}：後ろ 30% の交差エントロピー {lt:.5f}", flush=True)
    with torch.no_grad():
        pte = torch.sigmoid(f_(Xte))
        r0 = float(Yte.mean())
        base = float(-(Yte * math.log(rate) + (1 - Yte) * math.log(1 - rate)).mean())
        lt = float(lf(f_(Xte), Yte))
    print(f"[{name}] 的の率（周ごと）{r0:.5f}・見込みの平均 {float(pte.mean()):.5f}・交差エントロピー {lt:.5f}（率だけ {base:.5f}・"
          f"当たりの分 {1 - lt / base:.1%}）", flush=True)
    return {name + "_W1": W1.detach().numpy(), name + "_b1": b1.detach().numpy(), name + "_W2": W2.detach().numpy(),
            name + "_b2": b2.detach().numpy(), name + "_mu": mu.numpy(), name + "_sd": sd.numpy()}


def selftest():
    # 跡の向き：lag 0 はその周の入力を入れる・lag 1 は入れない
    x = np.zeros((3, 1), np.float32); x[1, 0] = 1
    a = traces(x, np.array([1.1], np.float32), 0); b = traces(x, np.array([1.1], np.float32), 1)
    assert a[1, 0, 0] == 1 and b[1, 0, 0] == 0 and b[2, 0, 0] == 1
    print("selftest ✓")


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest(); sys.exit()
    # 録った列を幾つでも（入力の強さの違う回を混ぜて焼く）：python3 bake_slice_test.py 出力.npz 録り1.npz 録り2.npz …
    use_cell = "--cell" in sys.argv          # --cell：体ごとの性質（閾値・シナプスの倍・τ）を網に入れる【C】
    argv = [a for a in sys.argv if a != "--cell"]
    outp, recs = argv[1], argv[2:]
    if outp.startswith("rec_io"):                         # 前の形（録り 出力）も受ける
        outp, recs = argv[2], [argv[1]]
    skip = 2500                                         # 始めの 250歩を除く（bench_slice の skip と同じ）
    out = {"taus_in": TAUS_IN, "taus_own": TAUS_OWN, "use_cell": np.array(use_cell)}
    for nm in ("E", "I"):
        Xa, Ya, Xb, Yb = [], [], [], []
        for rp in recs:
            z = np.load(rp)
            n_ch, n_r = int(z["n_ch"]), int(z["n_r"])
            sl = slice(0, n_ch) if nm == "E" else slice(n_ch, n_r)
            f = np.unpackbits(z["f"], axis=-1)[:, :n_r].astype(np.float32)[skip:, sl]
            X = feats(z["dex"].astype(np.float32)[skip:, sl], z["ih"].astype(np.float32)[skip:, sl], f)
            if use_cell:
                c_ = z["cell"][sl].astype(np.float32)
                X = np.concatenate([X, np.broadcast_to(c_[None], (X.shape[0],) + c_.shape)], 2)
            cut = int(len(f) * 0.7)
            Xa.append(X[:cut]); Ya.append(f[:cut]); Xb.append(X[cut:]); Yb.append(f[cut:])
        X = np.concatenate([np.concatenate(Xa, 1), np.concatenate(Xb, 1)], 0)   # 回を体の向きに並べる（時間の前 70% ／ 後ろ 30% は保つ）
        Y = np.concatenate([np.concatenate(Ya, 1), np.concatenate(Yb, 1)], 0)
        out.update(bake(X, Y, Xa[0].shape[0], nm))
    np.savez(outp, **out)
    print(f"焼いた：{outp}（録り {len(recs)}）")
