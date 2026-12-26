"""保存の確かめ（小さい網 64×64・声の体 840・入口はでたらめ）：全部の数を1つに保存 → 組み直して読む → 続きが同じか。口の数を替えると 一枚の中の線がどれだけ同じか"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, genten_net as G
O = (("声", 840), ("見る点", 12)); T = lambda o: {k: v.clone() for k, v in vars(o).items() if torch.is_tensor(v)}
def state(N): return dict(net=T(N), el=T(N.el), gen=N.gen.get_state().clone(), t=N.t, nstep=N.nstep)
def put(N, d):
    for k, v in d["net"].items(): setattr(N, k, v.clone())
    for k, v in d["el"].items(): getattr(N.el, k).copy_(v)
    N.gen.set_state(d["gen"]); N.t, N.nstep = d["t"], d["nstep"]
def go(N, a, b): return torch.stack([N.step(torch.as_tensor((np.random.default_rng(1000 + k // 20).random(N.nx) < .2) * .06 + .005, dtype=torch.float32)).clone() for k in range(a, b)])
def lines(N):
    s = torch.searchsorted(N.start, torch.arange(N.E), right=True) - 1; r = (N.recv >> 2).long(); k = (s < N.ns) & (r < N.ns); return set((s[k] * 100000 + r[k]).tolist())
if __name__ == "__main__":
    A = G.Net(G.small(outs=O)); F = lines(A); go(A, 0, 300); S = state(A); ra = go(A, 300, 500); B = G.Net(G.small(outs=O)); put(B, S); rb = go(B, 300, 500); print("続きの撃ちが同じ", bool((ra == rb).all()), "重さのずれ", float((A.w - B.w).abs().max()))
    p = lines(G.Net(G.small())); print("声 60 と 840 で 一枚の中の線が同じ割合", round(len(p & F) / len(p), 3))
