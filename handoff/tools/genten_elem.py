"""genten_elem — 焼いた素子（genten_bake の npz）を網の中で 1周ぶん回す部品（原点の形、12-22）
  入力は 3本の口：興奮・細胞体側の抑え・樹状突起側の抑え（その周に着いた重みの和、どれも 0 以上）
  体ごとに持つもの：口ごとの 5ms の電流 3つ ＋ 素子に入れる跡 7つ（興奮10ms・細胞体側10ms・樹状突起側10ms・自分10ms・自分τ閾・自分2ms・q＝興奮の型τ）＋ ずれ
  1周の順は genten_bake の run と同じ：着いた入力を足す → 跡 → 焼いた網 → くじ → 自分の撃ちの跡。不応も外から足さない（素子に焼いてある）
  確かめ：check_genten_elem.py（genten_bake と同じ入力・同じくじで 撃ちが 1つずつ一致するか）
"""
import math
import numpy as np
import torch

DT = 10.67 / 10


def assign_types(kind, tau_i, is_self):
    """向き（0 興奮・1 細胞体側の抑え・2 樹状突起側の抑え）・時定数の段・一人で撃つか ⇒ npz の型の番号（12型 ＋ 一人で撃つ型 3）"""
    return np.where(is_self, 12 + kind, kind * 4 + tau_i)


class Elements:
    def __init__(self, npz, typ, dev, seed=0, offset=None, compile=True):
        d = np.load(npz)
        assert d["W1"].shape == (15, 8, 32), "genten_bake v4 以降の 15型の npz が要る"
        typ = np.asarray(typ)
        self.n, self.dev = len(typ), dev
        f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)
        # 入力の標準化（平均と幅）は 1段目の重みへ畳み込む ⇒ 毎周の掛け算が増えない
        W1 = d["W1"].astype(np.float64) / d["sd"].astype(np.float64)[:, :, None]
        B1 = d["B1"].astype(np.float64) - np.einsum("ti,tij->tj", d["mu"].astype(np.float64), W1)
        # 詰め：同じ向きの 4型ずつ ＋ 一人で撃つ興奮 ＋ 一人で撃つ抑え 2型（数の近い型どうしで詰めて無駄を減らす）
        self.groups = []
        for ts in ([0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12], [13, 14]):
            its = [np.nonzero(typ == t)[0] for t in ts]
            m = max(len(i) for i in its)
            if m == 0:
                continue
            pad = np.full((len(ts), m), self.n, dtype=np.int64)
            for j, i in enumerate(its):
                pad[j, :len(i)] = i
            self.groups.append((torch.tensor(pad, device=dev), f(W1[ts]), f(B1[ts])[:, None, :], f(d["W2"][ts]), f(d["B2"][ts])[:, None, :]))
        self.dq = f(np.exp(-DT / d["tq"])[typ])
        self.dth = f(np.exp(-DT / d["tth"])[typ])
        if offset is None:                                   # 体ごとのずれ（genten_bake と同じ：SD 0.08、一人で撃つ型は ＋1.1）
            offset = np.random.default_rng(seed).normal(0, 0.08, self.n) + 1.1 * d["self_type"][typ]
        self.offset = f(offset)
        self.cur = torch.zeros(self.n, 3, device=dev)
        self.trk = torch.zeros(self.n, 7, device=dev)
        self._core = torch.compile(_core, dynamic=False) if compile else _core

    def step(self, inp3, u, fired_out):
        """inp3 [3n]：口ごとに n 体ずつ並べた この周の入力 ／ u [n]：0〜1 のくじ ／ fired_out [n] bool に書く"""
        cur, trk, s = self._core(inp3, u, self.cur, self.trk, self.offset, self.dq, self.dth, self.groups)
        self.cur.copy_(cur); self.trk.copy_(trk); fired_out.copy_(s)

    def padded(self):
        return sum(int(g[0].numel()) for g in self.groups)


_D10, _D5, _D2 = (math.exp(-DT / t) for t in (10.0, 5.0, 2.0))


def _core(inp3, u, cur, trk, offset, dq, dth, groups):
    n = offset.shape[0]
    cur = cur * _D5 + inp3.view(3, n).t()
    a = trk[:, :3] * _D10 + (1 - _D10) * cur
    q = trk[:, 6] * dq + (1 - dq) * cur[:, 0]
    feat = torch.cat([a, trk[:, 3:6], q[:, None], offset[:, None]], 1)
    feat = torch.cat([feat, torch.zeros(1, 8, device=feat.device)], 0)
    lg = torch.zeros(n + 1, device=feat.device)
    for pad, W1, B1, W2, B2 in groups:
        h = torch.tanh(torch.bmm(feat[pad], W1) + B1)
        lg = lg.index_put((pad.reshape(-1),), (torch.bmm(h, W2) + B2).reshape(-1))
    s = u < torch.sigmoid(lg[:-1])
    sf = s.float()
    trk = torch.stack([a[:, 0], a[:, 1], a[:, 2], trk[:, 3] * _D10 + (1 - _D10) * sf, trk[:, 4] * dth + (1 - dth) * sf,
                       trk[:, 5] * _D2 + (1 - _D2) * sf, q], 1)
    return cur, trk, s
