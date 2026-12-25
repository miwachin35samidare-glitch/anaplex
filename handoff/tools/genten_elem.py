"""genten_elem — 焼いた素子（genten_bake の npz）を網の中で 1周ぶん回す部品（原点の形、12-22）
  入力は 3本の口：興奮・細胞体側の抑え・樹状突起側の抑え（その周に着いた重みの和、どれも 0 以上）
  体ごとに持つもの：口ごとの 5ms の電流 3つ ＋ 素子に入れる跡 7つ（興奮10ms・細胞体側10ms・樹状突起側10ms・自分10ms・自分τ閾・自分2ms・q＝興奮の型τ）＋ ずれ
  v8（12-24）：誤差の体 2型（15 来た・16 来ない）が足された 17型の npz では 口は 4本（3 ＝ 上からの予測）。誤差の体は 1つ目の跡と q の席を 実際・予測の跡（どちらも tc ms）に使う。
    ほかの型は 4本目の口を読まない。ports=3 なら 前と同じ計算
    【人では未確認】実際と予測を1つの体の中で引き算して撃つ・起きたことを運ぶ体と外れで撃つ体を分ける（組み表_原点の形_案 §7b）
  1周の順は genten_bake の run と同じ：着いた入力を足す → 跡 → 焼いた網 → くじ → 自分の撃ちの跡。不応も外から足さない（素子に焼いてある）
  確かめ：check_genten_elem.py（genten_bake と同じ入力・同じくじで 撃ちが 1つずつ一致するか）
"""
import math
import numpy as np
import torch

DT = 10.67 / 10
CAP = 45.0                                                   # 素子に見せる抑えの跡の上限 ＝ 焼くときに録った所（99%点）まで。その先は焼いていないので「抑えるほど撃つ」に化ける（12-25：海馬の型で 1000倍の抑えに 手本 0Hz ／ 素子 16Hz ⇒ 上限を付けて 0Hz）


def assign_types(kind, tau_i, is_self, err=None):
    """向き（0 興奮・1 細胞体側の抑え・2 樹状突起側の抑え）・時定数の段・一人で撃つか ⇒ npz の型の番号（12型 ＋ 一人で撃つ型 3）
    err：0 誤差の体でない・1 来た・2 来ない ⇒ 15・16"""
    t = np.where(is_self, 12 + kind, kind * 4 + tau_i)
    return t if err is None else np.where(np.asarray(err) > 0, 14 + np.asarray(err), t)


class Elements:
    """form：groups（12-22 昼の形。5組に詰めて bmm を 5回ずつ）／ block（全部の型を 同じ長さの段に切って bmm 1回ずつ）／ fused（block と同じ並びで、掛け算を bmm に出さず 1つの核に）
       layout：block（口ごとに n 体ずつ）／ inter（体ごとに 3口ずつ）。どの形も 計算の中身は同じ"""
    def __init__(self, npz, typ, dev, seed=0, offset=None, compile=True, form="groups", layout="block", seg=512, ports=3):
        d = np.load(npz)
        NT = d["W1"].shape[0]
        assert d["W1"].shape[1:] == (8, 32) and NT in (15, 17, 18), "15型（v4〜v7b）か 17型（v8・v9）か 18型（v10）の npz が要る"
        typ = np.asarray(typ)
        assert typ.max() < NT and (ports == 4 or typ.max() < 15) and (ports == 3 or form != "groups"), "誤差の体は 口 4本・block か fused で"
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
        self.ports = ports
        self.cur = torch.zeros(self.n, ports, device=dev)
        err = typ >= 15
        self.err = torch.tensor(err, device=dev)
        self.d0 = f(np.exp(-DT / d["tc"])[typ]) if "tc" in d.files else torch.full((self.n,), _D10, device=dev)
        self.trk = torch.zeros(self.n, 7, device=dev)
        self.form, self.layout = form, layout
        if form != "groups":
            rows, rt = [], []
            for t in range(NT):
                it = np.nonzero(typ == t)[0]
                for a in range(0, len(it), seg):
                    r = np.zeros(seg, dtype=np.int64)            # 余りは 0番の体で埋める（その出力は読まない）
                    r[:len(it[a:a + seg])] = it[a:a + seg]
                    rows.append((r, len(it[a:a + seg]))); rt.append(t)
            pad = np.stack([r for r, _ in rows])
            inv = np.zeros(self.n, dtype=np.int64)
            for j, (r, m_) in enumerate(rows):
                inv[r[:m_]] = j * seg + np.arange(m_)
            self.groups = (torch.tensor(pad, device=dev), torch.tensor(inv, device=dev), f(W1[rt]), f(B1[rt])[:, None, :], f(d["W2"][rt]), f(d["B2"][rt])[:, None, :])
        core = {"groups": _core, "block": _core_block, "fused": _core_fused}[form]
        self._core = torch.compile(core, dynamic=False) if compile else core

    def step(self, inp3, u, fired_out):
        """inp3 [ports × n]：口ごとに n 体ずつ並べた この周の入力 ／ u [n]：0〜1 のくじ ／ fired_out [n] bool に書く"""
        cur, trk, s = self._core(inp3, u, self.cur, self.trk, self.offset, self.dq, self.dth, self.groups, self.layout == "inter", *((self.d0, self.err) if self.ports == 4 else ()))
        self.cur.copy_(cur); self.trk.copy_(trk); fired_out.copy_(s)

    def padded(self):
        return int(self.groups[0].numel()) if self.form != "groups" else sum(int(g[0].numel()) for g in self.groups)


_D10, _D5, _D2 = (math.exp(-DT / t) for t in (10.0, 5.0, 2.0))


def _pre(inp3, cur, trk, offset, dq, inter, d0=None, err=None):
    n = offset.shape[0]
    if d0 is None:
        cur = cur * _D5 + (inp3.view(n, 3) if inter else inp3.view(3, n).t())
        a = trk[:, :3] * _D10 + (1 - _D10) * cur
        q = trk[:, 6] * dq + (1 - dq) * cur[:, 0]
    else:
        cur = cur * _D5 + (inp3.view(n, 4) if inter else inp3.view(4, n).t())
        a = torch.cat([(trk[:, 0] * d0 + (1 - d0) * cur[:, 0])[:, None], trk[:, 1:3] * _D10 + (1 - _D10) * cur[:, 1:3]], 1)
        q = trk[:, 6] * dq + (1 - dq) * torch.where(err, cur[:, 3], cur[:, 0])
    return cur, a, q, torch.cat([a[:, :1], a[:, 1:3].clamp(max=CAP), trk[:, 3:6], q[:, None], offset[:, None]], 1)


def _post(lg, u, a, q, trk, dth):
    s = u < torch.sigmoid(lg)
    sf = s.float()
    return torch.stack([a[:, 0], a[:, 1], a[:, 2], trk[:, 3] * _D10 + (1 - _D10) * sf, trk[:, 4] * dth + (1 - dth) * sf,
                        trk[:, 5] * _D2 + (1 - _D2) * sf, q], 1), s


def _core_block(inp3, u, cur, trk, offset, dq, dth, groups, inter: bool, d0=None, err=None):
    pad, inv, W1, B1, W2, B2 = groups
    cur, a, q, feat = _pre(inp3, cur, trk, offset, dq, inter, d0, err)
    h = torch.tanh(torch.bmm(feat[pad], W1) + B1)
    lg = (torch.bmm(h, W2) + B2).reshape(-1)[inv]
    trk, s = _post(lg, u, a, q, trk, dth)
    return cur, trk, s


def _core_fused(inp3, u, cur, trk, offset, dq, dth, groups, inter: bool, d0=None, err=None):
    pad, inv, W1, B1, W2, B2 = groups
    cur, a, q, feat = _pre(inp3, cur, trk, offset, dq, inter, d0, err)
    h = torch.tanh((feat[pad][:, :, :, None] * W1[:, None, :, :]).sum(2) + B1)
    lg = ((h * W2[:, None, :, 0]).sum(2) + B2[:, :, 0]).reshape(-1)[inv]
    trk, s = _post(lg, u, a, q, trk, dth)
    return cur, trk, s


def _core(inp3, u, cur, trk, offset, dq, dth, groups, inter: bool):
    n = offset.shape[0]
    cur = cur * _D5 + (inp3.view(n, 3) if inter else inp3.view(3, n).t())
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
