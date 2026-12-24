"""genten_check_range — 焼いた素子が 強い入力でも手本どおりか（12-24。v8 までは 録った強さの外で「抑えるほど撃つ」になっていた）
  一定の入力（興奮 × 抑え の格子）で 手本と 焼いた素子の率を並べる。手本は genten_bake・genten_bake_err と同じ式（--dend 1 で 樹状突起側の抑えが q も割る形）
  使い方：python3 genten_check_range.py genten_elem_v9.npz [--dend 1] [--full]"""
import argparse, math, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import genten_elem as GE
ap = argparse.ArgumentParser(); ap.add_argument("npz"); ap.add_argument("--dend", type=int, default=1); ap.add_argument("--full", action="store_true"); A = ap.parse_args()
torch.set_num_threads(1)
Es = [.12, .24, .5, 1, 2, 4]; Is = [0, .08, .24, 1, 4, 16]; M = 32; T0, T1 = 400, 1400; DT = GE.DT; dc = lambda t: math.exp(-DT / t)
d = np.load(A.npz); NT = len(d["tq"]); SL = [.06, .04, .05]; DTH = [.4, .15, .25]
def teacher(tp, I, off, U):
    k, slf, err = int(d["kind_of"][tp]), bool(d["self_type"][tp]), tp >= 15; tq = float(d["tq"][tp]); gam = 0. if (tq <= 10 or slf) else 1.
    tth, dth = float(d["tth"][tp]), 1. if slf else DTH[k]; n = len(I); c = np.zeros((n, 4)); q0 = np.zeros(n); q = np.zeros(n); t2 = np.zeros(n); v = np.zeros(n); th = np.ones(n); ref = np.zeros(n); R = np.zeros(n)
    for t in range(T1):
        c = c * dc(5) + I; t2 = t2 * dc(10) + (1 - dc(10)) * c[:, 2]
        if err:
            q0 = q0 * dc(tq) + (1 - dc(tq)) * c[:, 0]; q = q * dc(tq) + (1 - dc(tq)) * c[:, 3]; dr = (1 if tp == 15 else -1) * (q0 - q / (1 + .2 * c[:, 2]))
        else:
            q = q * dc(tq) + (1 - dc(tq)) * c[:, 0]; dr = (1 - gam) * c[:, 0] / (1 + .2 * c[:, 2]) + gam * q / (1 + (.2 * t2 if A.dend else 0))
        v = v * dc(10) + (1 - dc(10)) * (dr - .2 * c[:, 1] + off); s = U[t] < np.where(ref > 0, 0, .5 / (1 + np.exp(np.clip(-(v - th) / SL[k], -60, 60))))
        v -= s; th = 1 + (th - 1) * dc(tth) + dth * s; ref = np.where(s, 2, np.maximum(ref - 1, 0)); R += s * (t >= T0)
    return R
worst = []
for tp in range(NT):
    exc = 3 if tp == 16 else 0
    for port in (1, 2) + ((3,) if tp == 15 else (0,) if tp == 16 else ()):
        G = [(e, i) for e in Es for i in Is]; n = len(G) * M; I = np.zeros((n, 4)); I[:, exc] = np.repeat([e for e, _ in G], M) * DT; I[:, port] += np.repeat([i for _, i in G], M) * DT
        rg = np.random.default_rng(tp * 10 + port); U = rg.random((T1, n)); off = rg.normal(0, .08, n) + 1.1 * bool(d["self_type"][tp])
        a = teacher(tp, I, off, U); el = GE.Elements(A.npz, np.full(n, tp), "cpu", offset=off, compile=False, form="block", layout="inter", seg=n, ports=4); o = torch.zeros(n, dtype=torch.bool); b = np.zeros(n); x = torch.tensor(I, dtype=torch.float32).reshape(-1)
        for t in range(T1):
            el.step(x, torch.from_numpy(U[t]), o); b += o.numpy() * (t >= T0)
        hz = lambda r: r.reshape(len(Es), len(Is), M).mean(2) / (T1 - T0) / DT * 1000
        a, b = hz(a), hz(b); D = b - a; up = np.diff(b, axis=1).max(); lo = np.abs(D[:3, :4]).max(); w = np.abs(D).max(); worst.append((w, lo, up))
        print(f"型{tp:2d} 口{port}：手本との差 最大 {w:4.0f}Hz（ふだんの強さ 0.5・1/ms 以下では {lo:3.0f}Hz）・抑えて増える いちばん {up:4.0f}Hz・焼いた 最大 {b.max():4.0f}（手本 {a.max():.0f}）", flush=True)
        if A.full:
            for e, x_, y_ in zip(Es, a, b): print(f"   興奮 {e:4.2f}/ms  手本 " + " ".join(f"{v:4.0f}" for v in x_) + "  ／ 焼いた " + " ".join(f"{v:4.0f}" for v in y_))
w = np.array(worst); print(f"まとめ：差の最大 {w[:, 0].max():.0f}Hz・ふだんの強さで {w[:, 1].max():.0f}Hz・抑えて増える {w[:, 2].max():.0f}Hz")
