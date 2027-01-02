"""genten_elem_teacher — 網の中の体の いまの状態（素子に入る跡 8つ）から、焼いた素子と 焼く前の手本が その瞬間に撃つ見込みを 並べて出す（01-02 21:46【み】「素子は問題ない？」。組み表_部屋_案 §32）
  手本の膜と閾は 跡から戻せる：閾 ＝ 1 ＋ 上がり×自分の跡（τ閾）÷(1−減り)・膜 ＝ 駆動を10ms でならした物 − 自分の跡（10ms）÷(1−減り)
  ずれる所（genten_read_elem の確かめで量る）：割り算のならし（÷(1＋.2×樹状突起側の抑え)）を 跡どうしの割り算で代える・持っておく跡を もう一度 10ms でならす分"""
import math, torch, numpy as np
DT = 10.67 / 10
SL, DTH = [.06, .04, .05], [.4, .15, .25]


class Pair:
    def __init__(s, npz, typ, offset, dev):
        d = np.load(npz); typ = np.asarray(typ); f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev); k, slf = d["kind_of"][typ], d["self_type"][typ].astype(bool); s.off = offset.to(dev); s.typ = typ; s.dev = dev
        s.sl, s.dth = f(np.array(SL)[k]), f(np.where(slf, 1., np.array(DTH)[k])); s.dc = f(np.exp(-DT / d["tth"][typ])); s.fast = torch.as_tensor((d["tq"][typ] <= 10) | slf, device=dev) & torch.as_tensor(typ < 15, device=dev); s.sg = f(np.where(typ == 15, 1., np.where(typ == 16, -1., 0.))); s.hip = torch.as_tensor(typ == 17, device=dev)
        W1 = d["W1"] / d["sd"][:, :, None]; B1 = d["B1"] - np.einsum("ti,tij->tj", d["mu"], W1); s.g = [(torch.as_tensor(np.flatnonzero(typ == t), device=dev), f(W1[t]), f(B1[t]), f(d["W2"][t])[:, 0], f(d["B2"][t]).reshape(-1)[0]) for t in range(len(W1)) if (typ == t).any()]

    def __call__(s, k):
        """k [体, 7] の跡 ⇒ 焼いた素子の見込み・手本の見込み・手本の膜 − 閾"""
        x = torch.cat([k, s.off[:, None]], 1); b = torch.zeros(len(x), device=s.dev)
        for i, W1, B1, W2, B2 in s.g: b[i] = torch.sigmoid(torch.tanh(x[i] @ W1 + B1) @ W2 + B2)
        g = 1 + .2 * k[:, 2]; d10 = math.exp(-DT / 10); d2 = math.exp(-DT / 2); dr = torch.where(s.hip, k[:, 0] + k[:, 6] / g, torch.where(s.sg != 0, s.sg * (k[:, 0] - k[:, 6] / g), torch.where(s.fast, k[:, 0] / g, k[:, 6] / g)))
        m = dr - .2 * k[:, 1] + s.off - k[:, 3] / (1 - d10) - 1 - s.dth * k[:, 4] / (1 - s.dc); return b, torch.where(k[:, 5] > (1 - d2) * d2 * .99, 0., .5 * torch.sigmoid(m / s.sl)), m
