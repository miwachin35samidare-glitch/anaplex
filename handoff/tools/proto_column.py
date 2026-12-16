"""皮質の柱の大きさを振って、撃ち方の移り変わり（相転移）を探す試作（計画 Doc 4b188525・【み】12-16「見てみよう」）

網（Group2）とは別の、学ばない柱だけの台。網には入れない。
  素子：型3 の膜（torch_group2 の _cx3_core・CX3_P・CX3T の値そのまま）
  体：興奮 70%・抑制 30%（抑制の4型 PVALB 26・SST 30・VIP 31・LAMP5 13%【ヒト】Fang 2022）
  相手（受け手ごとに別々の体から一様に、重なりなし）【ヒト】H01（bench_slice と同じ数）
    錐体 ← 興奮 min(7,644, 興奮の数−1)・錐体 ← 抑制 min(1,456, 抑制の数)
    抑制の体 ← 興奮 min(470, 興奮の数)・抑制の体 ← 抑制 min(420, 抑制の数−1)
  1組の強さ（盛らない）：錐体 → 錐体 ln_w（中央 0.46・平均 1.12mV【ヒト】Planert・Hunt）
    錐体 → 抑制の体 inh_w（1.65 ± 1.59mV【ヒト】Wilbers 2023）
    抑制 → 全部 g/g_input 0.02648（【ヒト】MTG 18組）× 型の倍 CX3T_GAIN。全部 細胞体へ【C、計画の決め】
  短期の減り：人の表（synapse_model_human.json、172行・放出部位の二項くじ）
    状態は「送り手 × 表の行」ごとに1つ（同じ送り手・同じ行の辺は状態が同じ ⇒ 1本ずつと同じ値。放出のくじは辺ごと）
    ⚠️ 小胞の枯渇の行（抑圧量 −1）は 時間で戻す（avail ← 1 − (1−avail)·exp(−dt/τd)、表の「式」どおり）。
       網の torch_area._rel_pre は この行を戻していない（12-16 に見つけた。網は直していない）
  届くのは次の周（1.067ms ≒ 人の局所の潜時 1.102ms）
  ミニ【ヒト】：興奮 1.7Hz・8.6pA（−90mV、L2/3、Bocchio 2018）・抑制 0.55Hz・45pA（0mV、L5、Martinello 2025【仮】）
    コンダクタンスへ：入力抵抗 錐体 110MΩ（Berg 2021）・抑制の体 151MΩ（PVALB、Lee・Dalley 2023。全部の型に【C】）
  撃ち始め：初めの1周だけ 体の kick 割合を撃たせる（【み】12-16「両方」の1つ目）。あとは ミニだけ
1本に持つもの 7B：受け手 int32・強さ fp16（山のコンダクタンス、漏れの倍）・表の行 uint8

使い方：python3 proto_column.py 体の数 [--steps 3000] [--seed 0] [--kick 0.05] [--dev cuda] [--out data.npz]
        python3 proto_column.py selftest
環境：ANAPLEX_DUTY（休みの割合、既定 0.5 ＝ 動いた時間と同じだけ休む）・ANAPLEX_TREE（網の木の場所）
守り：GPU の1つの塊 0.5秒・1歩 2秒（ANAPLEX_STEP_LIM で変える）・VRAM 予約 12GB を越えたら止める
"""
import sys, os, math, time, json
import numpy as np
import torch

TREE = os.environ.get("ANAPLEX_TREE", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TREE)
import torch_area as T          # noqa: E402
import torch_group2 as G        # noqa: E402

DT = T.DT_MS
RECUR = T.RECUR
DTC = DT / RECUR
P_REP, P_INH = G.CX3_P["rep"], G.CX3_P["inh"]
TYPE_FRAC = (0.26, 0.30, 0.31, 0.13)            # PVALB・SST・VIP・LAMP5【ヒト】Fang 2022（台帳）
K_EE, K_EI, K_IE, K_II = 7644, 1456, 470, 420   # 受け手 ← 送り手（錐体←興奮・錐体←抑制・抑制←興奮・抑制←抑制）【ヒト】H01
G_INH = 4.0 * T.W_INH                           # 0.02648（1組）
MINI_E_HZ, MINI_I_HZ = 1.7, 0.55
G_MINI_E_NS = 8.6 / 90.0                        # nS（pA ÷ mV）
G_MINI_I_NS = 45.0 / 74.0                       # 駆動 0 − E_GABA（≈ 静止 −74mV【ヒト】Liu 2022）
RIN_REP, RIN_INH = 110.0, 151.0                 # MΩ
DUTY = float(os.environ.get("ANAPLEX_DUTY", "0.5"))
SEG_LIM, VRAM_LIM = 0.5, 12.0 * 2 ** 30
STEP_LIM = float(os.environ.get("ANAPLEX_STEP_LIM", "2.0"))   # 1歩の守り（秒、休みを除く）。塊ごとの 0.5秒・VRAM 12GB は変えない
EDGE_CHUNK = 1 << 24
W_MED, W_MEAN, W_LO, W_HI = 0.46 / 1.12, 1.0, 0.1 / 1.12, 6.0 / 1.12   # bench_slice と同じ


def ln_w(n, gen, dev):
    sig = math.sqrt(2.0 * math.log(W_MEAN / W_MED))
    w = torch.exp(math.log(W_MED) + sig * torch.randn(n, generator=gen, device=dev))
    for _ in range(64):
        bad = (w < W_LO) | (w > W_HI)
        nb = int(bad.sum())
        if nb == 0:
            break
        w[bad] = torch.exp(math.log(W_MED) + sig * torch.randn(nb, generator=gen, device=dev))
    return w.clamp_(W_LO, W_HI)


def inh_w(n, gen, dev):
    z = torch.randn(n, generator=gen, device=dev)
    return torch.exp(T.INH_W_MU + T.INH_W_SIG * z) * T.INH_W_MEAN


class Guard:
    """休み（DUTY）と守り。sync してから測る"""

    def __init__(self, dev):
        self.dev, self.t0 = dev, None

    def beat(self, what=""):
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
            if torch.cuda.memory_reserved() > VRAM_LIM:
                raise SystemExit(f"⛔ VRAM 予約 {torch.cuda.memory_reserved() / 2 ** 30:.2f}GB > 12GB（{what}）")
        t = time.perf_counter()
        if self.t0 is not None:
            el = t - self.t0
            if el > SEG_LIM and self.dev.type == "cuda":
                raise SystemExit(f"⛔ GPU の1つの塊 {el:.2f}秒 > {SEG_LIM}秒（{what}）")
            if DUTY > 0 and self.dev.type == "cuda":
                time.sleep(el * DUTY / max(1e-6, 1.0 - DUTY))
        self.t0 = time.perf_counter()


class Column:
    def __init__(self, n, seed=0, dev="cpu", stp=True, verbose=True):
        dev = torch.device(dev)
        self.dev, self.n, self.seed = dev, n, seed
        self.guard = Guard(dev)
        nE = int(round(0.7 * n))
        nI = n - nE
        self.nE, self.nI = nE, nI
        cnt = [int(round(f * nI)) for f in TYPE_FRAC]
        cnt[2] += nI - sum(cnt)
        self.itype = torch.cat([torch.full((c,), k, dtype=torch.long) for k, c in enumerate(cnt)]).to(dev)
        self.kee, self.kei = min(K_EE, nE - 1), min(K_EI, nI)
        self.kie, self.kii = min(K_IE, nE), min(K_II, nI - 1)
        # 膜の値（体ごと）
        f = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)[self.itype]
        self.tm = torch.cat([torch.full((nE,), P_REP["tm"], device=dev), f(G.CX3T_TM)])
        self.th = torch.cat([torch.full((nE,), P_REP["th"], device=dev), f(G.CX3T_TH)])
        rf = torch.cat([torch.full((nE,), P_REP["rf"], device=dev), f(G.CX3T_RF)])
        self.vres = self.th * (1.0 - rf)
        self.adapt = "--adapt" in sys.argv
        self.dth = torch.zeros(n, device=dev); self.ath = torch.zeros(n, device=dev)
        if self.adapt:
            # 試し（12-17）：素子の撃ち方を 人の電流 → 発火 に合わせる【Allen の公開データ、合わせは proto の外の計算】
            #   谷：本物の mV で閾値から引く（hero の速い谷）錐体 11.44（Berg 2021 283体）・PVALB 20.08・SST 17.54・VIP 14.54・LAMP5 11.99mV（Lee・Dalley 2023 急性）
            #   撃つたびに閾値が上がって戻る（GLIF の形）：錐体 3.25mV・500ms ／ PVALB 0.75・1000 ／ SST 1.25・1000 ／ VIP 1.5・1000 ／ LAMP5 2.25・750
            #   ⇒ 基電流 ＋50pA の1秒で 錐体 6Hz（人 6）・初めの間隔 24.7Hz（人 24.6）・傾き 0.10Hz/pA（人 0.11）
            trE, dE, tE = 11.44, 3.25, 500.0
            trI = torch.tensor((20.08, 17.54, 14.54, 11.99), device=dev)[self.itype]
            dI = torch.tensor((0.75, 1.25, 1.5, 2.25), device=dev)[self.itype]
            tI = torch.tensor((1000.0, 1000.0, 1000.0, 750.0), device=dev)[self.itype]
            self.vres = self.th - torch.cat([torch.full((nE,), trE, device=dev), trI])
            self.dth = torch.cat([torch.full((nE,), dE, device=dev), dI])
            self.ath = torch.exp(-DTC / torch.cat([torch.full((nE,), tE, device=dev), tI]))
        if "--reset-abs" in sys.argv:
            # 試し：撃ったあとの谷を 本物の mV のまま閾値から引く（網は 静止→閾値 32.4mV に対する割合 0.35 を 13.3mV に掛けている）
            #   錐体 11.4mV 下（Berg 2021 283体）・PVALB 23.4（Lee・Dalley 2023）・SST・VIP・LAMP5 ＝ 割合 × 電位の差（23.9・23.0・26.1mV、同）
            tr = torch.tensor((23.4, 0.70 * 23.9, 0.64 * 23.0, 0.55 * 26.1), device=dev)[self.itype]
            self.vres = self.th - torch.cat([torch.full((nE,), 11.4, device=dev), tr])
        tse = torch.cat([torch.full((nE,), P_REP["tse"], device=dev), torch.full((nI,), P_INH["tse"], device=dev)])
        tsi = torch.cat([torch.full((nE,), P_REP["tsi"], device=dev), torch.full((nI,), P_INH["tsi"], device=dev)])
        self.de, self.di = torch.exp(-DTC / tse), torch.exp(-DTC / tsi)
        kap = torch.tensor([G._cx3_kappa(float(a), float(b)) for a, b in zip(self.tm.cpu(), tse.cpu())], device=dev)
        self.conv_mv = 1.0 / (G.CX3_EREV * kap)          # 静止から 1mV の山 → 山のコンダクタンス（漏れの倍）
        gl = torch.cat([torch.full((nE,), 1.0 / RIN_REP, device=dev), torch.full((nI,), 1.0 / RIN_INH, device=dev)])  # 1/MΩ ＝ μS
        self.g_me = G_MINI_E_NS / (gl * 1e3)             # nS ÷ 漏れ（nS）
        self.g_mi = G_MINI_I_NS / (gl * 1e3)
        self.p_me, self.p_mi = MINI_E_HZ * DTC / 1000.0, MINI_I_HZ * DTC / 1000.0
        # 短期の減りの表
        self.stp = stp
        d = json.load(open(os.path.join(TREE, "synapse_model_human.json"), encoding="utf-8"))
        tb = {k: torch.tensor([list(map(float, r)) for r in d["行"][k]], dtype=torch.float32, device=dev)
              for k in ("ex2ex", "ex2in", "in2ex", "in2in")}
        self.tbE = torch.cat([tb["ex2ex"], tb["ex2in"]])         # 興奮の送り手の行（0..116 錐体へ・117.. 抑制の体へ）
        self.tbI = torch.cat([tb["in2ex"], tb["in2in"]])
        self.offE, self.offI = (0, len(tb["ex2ex"])), (0, len(tb["in2ex"]))
        self.lenE, self.lenI = (len(tb["ex2ex"]), len(tb["ex2in"])), (len(tb["in2ex"]), len(tb["in2in"]))
        self._build(verbose)
        self.reset_state()

    # ── 配線 ──
    def _recv_spec(self):
        """受け手の塊ごとの（受け手の範囲, 送り手の池の先頭, 池の大きさ, K, 自分を除く印, 送り手の種）"""
        nE, nI = self.nE, self.nI
        return [((0, nE), 0, nE, self.kee, True, "E"), ((0, nE), nE, nI, self.kei, False, "I"),
                ((nE, nE + nI), 0, nE, self.kie, False, "E"), ((nE, nE + nI), nE, nI, self.kii, True, "I")]

    def _gen_chunks(self, with_w):
        dev = self.dev
        for si, (rr, p0, pn, K, noself, sk) in enumerate(self._recv_spec()):
            if K <= 0:
                continue
            R = max(1, min(rr[1] - rr[0], (EDGE_CHUNK * 2) // max(pn, 1), EDGE_CHUNK // K))
            if 2 * K > pn:                 # 池のほとんどを取る topk は遅い（arkhe 1万体で 0.76秒、12-17）⇒ 塊を 1/8 に
                R = max(1, R // 8)
            for ci, r0 in enumerate(range(rr[0], rr[1], R)):
                r1 = min(rr[1], r0 + R)
                g = torch.Generator(device=dev); g.manual_seed(self.seed * 1000003 + si * 100003 + ci)
                keys = torch.rand(r1 - r0, pn, generator=g, device=dev)
                if noself:
                    loc = torch.arange(r0, r1, device=dev) - p0
                    keys[torch.arange(r1 - r0, device=dev), loc] = -1.0
                src = keys.topk(K, dim=1).indices.to(torch.int32) + p0
                del keys
                recv = torch.arange(r0, r1, device=dev, dtype=torch.int32).repeat_interleave(K)
                src = src.reshape(-1)
                if not with_w:
                    yield src, None, None, None
                    continue
                gw = torch.Generator(device=dev); gw.manual_seed(self.seed * 7919 + si * 104729 + ci + 17)
                m = src.numel()
                to_E = r0 < self.nE
                if sk == "E":
                    if to_E:
                        w = ln_w(m, gw, dev) * 1.12 * self.conv_mv[recv.long()]
                        row = torch.randint(0, self.lenE[0], (m,), generator=gw, device=dev)
                    else:
                        w = inh_w(m, gw, dev) / T.K_MV * self.conv_mv[recv.long()]
                        row = self.lenE[0] + torch.randint(0, self.lenE[1], (m,), generator=gw, device=dev)
                else:
                    gain = torch.tensor(G.CX3T_GAIN, device=dev)[self.itype[(src - self.nE).long()]]
                    w = G_INH * gain
                    if to_E:
                        row = torch.randint(0, self.lenI[0], (m,), generator=gw, device=dev)
                    else:
                        row = self.lenI[0] + torch.randint(0, self.lenI[1], (m,), generator=gw, device=dev)
                yield src, recv, w, row
                self.guard.beat("配線")

    def _build(self, verbose):
        dev, n = self.dev, self.n
        t0 = time.time()
        deg = torch.zeros(n, dtype=torch.long, device=dev)
        for src, _, _, _ in self._gen_chunks(False):
            deg += torch.bincount(src.long(), minlength=n)
            self.guard.beat("配線の数え")
        self.n_edge = int(deg.sum())
        self.start = torch.zeros(n + 1, dtype=torch.long, device=dev)
        self.start[1:] = deg.cumsum(0)
        self.e_recv = torch.empty(self.n_edge, dtype=torch.int32, device=dev)
        self.e_w = torch.empty(self.n_edge, dtype=torch.float16, device=dev)
        self.e_row = torch.empty(self.n_edge, dtype=torch.uint8, device=dev)
        cur = self.start[:-1].clone()
        for src, recv, w, row in self._gen_chunks(True):
            s = src.long()
            o = torch.argsort(s, stable=True)
            s, recv, w, row = s[o], recv[o], w[o], row[o]
            c = torch.bincount(s, minlength=n)
            first = torch.cumsum(c, 0) - c
            rank = torch.arange(len(s), device=dev) - first[s]
            pos = cur[s] + rank
            self.e_recv[pos] = recv
            self.e_w[pos] = w.to(torch.float16)
            self.e_row[pos] = row.to(torch.uint8)
            cur += c
            del o, s, recv, w, row, pos, rank
        if verbose:
            gb = self.n_edge * 7 / 2 ** 30
            print(f"配線 {n:,}体（興奮 {self.nE:,}・抑制 {self.nI:,}）辺 {self.n_edge:,}（{gb:.2f}GB）"
                  f"・相手 {self.kee}/{self.kei}/{self.kie}/{self.kii}・{time.time() - t0:.1f}秒", flush=True)

    # ── 状態 ──
    def reset_state(self):
        dev, n = self.dev, self.n
        z = lambda: torch.zeros(n, device=dev)
        self.v, self.Ge, self.Gi = z(), z(), z()
        self.refr = torch.full((n,), 99, dtype=torch.long, device=dev)
        self.ae, self.ai = z(), z()
        # 送り手 × 行 の状態
        def tab(nn, tb):
            dep = tb[:, 1] < 0
            st = torch.where(dep, torch.ones(len(tb), device=dev), torch.zeros(len(tb), device=dev))
            return st.expand(nn, -1).clone(), torch.zeros(nn, len(tb), device=dev), dep
        self.stE, self.fcE, self.depE = tab(self.nE, self.tbE)
        self.stI, self.fcI, self.depI = tab(self.nI, self.tbI)
        self.last = torch.zeros(n, dtype=torch.long, device=dev)
        self.theta = torch.zeros(n, device=dev)
        self.cyc = 0
        self.g = torch.Generator(device=dev); self.g.manual_seed(self.seed + 555)

    def _binom(self, cn, P):
        """二項くじ（逆累積、cn は小さい整数）"""
        u = torch.rand(cn.shape, generator=self.g, device=self.dev)
        P = P.clamp(1e-7, 1 - 1e-7)
        q = 1 - P
        pmf = q ** cn
        cdf = pmf.clone()
        k = torch.zeros_like(cn)
        nmax = int(cn.max()) if cn.numel() else 0
        for i in range(nmax):
            more = (u > cdf) & (k < cn)
            if not bool(more.any()):
                break
            pmf = pmf * (cn - i) / (i + 1) * P / q
            cdf = cdf + pmf
            k = k + more.float()
        return k

    def _release(self, s_idx, is_inh):
        """撃った送り手の行を進めて、辺ごとの放出の量（1発目 ＝ 1 の平均）を返す。状態は「送り手 × 行」"""
        if is_inh:
            loc = s_idx - self.nE
            st, fc, dep, tb = self.stI, self.fcI, self.depI, self.tbI
        else:
            loc = s_idx
            st, fc, dep, tb = self.stE, self.fcE, self.depE, self.tbE
        n_el = (self.cyc - self.last[s_idx]).float().unsqueeze(1) * (DTC / 1000.0)
        dd = torch.exp(-n_el / tb[:, 2].clamp(min=1e-4))
        dfc = torch.exp(-n_el / tb[:, 4].clamp(min=1e-4))
        s0, f0 = st[loc], fc[loc]
        s1 = torch.where(dep, 1 - (1 - s0) * dd, s0 * dd)           # 枯渇の行は avail が 1 へ戻る・抑圧の行は減りが 0 へ
        f1 = f0 * dfc
        Pr0 = tb[:, 0]
        P = (Pr0 + (1 - Pr0) * f1).clamp(0, 1)
        Nt = tb[:, 5].round().clamp(min=1)
        avail = torch.where(dep, s1, 1 - s1)
        cn = (Nt * avail).round().clamp(min=0)
        k = torch.where(dep, P, tb[:, 1])
        st[loc] = torch.where(dep, s1 * (1 - k), s1 + (1 - s1) * k)
        fc[loc] = f1 + (1 - f1) * tb[:, 3]
        return cn, P, Nt * Pr0

    def cycle(self, fired_prev, kick=None):
        """1周。fired_prev（前の周に撃った体）の届きを足して、膜を進める"""
        dev = self.dev
        ae = torch.zeros(self.n, device=dev)
        ai = torch.zeros(self.n, device=dev)
        idx = torch.nonzero(fired_prev).squeeze(1)
        if idx.numel():
            for is_inh in (False, True):
                sel = idx[(idx >= self.nE)] if is_inh else idx[idx < self.nE]
                if sel.numel() == 0:
                    continue
                if self.stp:
                    cn, P, norm = self._release(sel, is_inh)
                deg = self.start[sel + 1] - self.start[sel]
                # 送り手を塊に分けて（1塊の辺 ≤ EDGE_CHUNK）
                cs = torch.cumsum(deg, 0)
                b0 = 0
                while b0 < sel.numel():
                    base = int(cs[b0 - 1]) if b0 else 0
                    b1 = int(torch.searchsorted(cs, torch.tensor(base + EDGE_CHUNK, device=dev), right=True))
                    b1 = max(b1, b0 + 1)
                    d_ = deg[b0:b1]
                    j = torch.repeat_interleave(torch.arange(b0, b1, device=dev), d_)
                    off = torch.arange(int(d_.sum()), device=dev) - torch.repeat_interleave(torch.cumsum(d_, 0) - d_, d_)
                    e = self.start[sel[j]] + off
                    w = self.e_w[e].float()
                    if self.stp:
                        r = self.e_row[e].long()
                        cnt = self._binom(cn[j, r], P[j, r])
                        w = w * cnt / norm[r].clamp(min=1e-6)
                    (ai if is_inh else ae).index_add_(0, self.e_recv[e].long(), w)
                    b0 = b1
                    self.guard.beat("届き")
            self.last[idx] = self.cyc
        # ミニ
        ae += (torch.rand(self.n, generator=self.g, device=dev) < self.p_me).float() * self.g_me
        ai += (torch.rand(self.n, generator=self.g, device=dev) < self.p_mi).float() * self.g_mi
        th = self.th
        if self.adapt:
            self.theta = self.theta * self.ath
            th = self.th + self.theta
        self.v, self.Ge, self.Gi, self.refr, f = G._cx3_core(self.v, self.Ge, self.Gi, self.refr, ae, ai, self.de, self.di,
                                                            self.tm, th, self.vres, P_REP["r"], DTC)
        f = f.bool()
        if self.adapt:
            self.theta = self.theta + self.dth * f.float()
        if kick is not None:
            f = f | kick
            self.v = torch.where(kick, self.vres, self.v)
            self.refr = torch.where(kick, torch.zeros_like(self.refr), self.refr)
        self.cyc += 1
        return f


def run(n, steps=3000, seed=0, kick=0.05, dev="cpu", out=None, n_sample=200, verbose=True):
    col = Column(n, seed=seed, dev=dev, verbose=verbose)
    d = col.dev
    nE = col.nE
    pop = torch.zeros(steps * RECUR, 5, dtype=torch.int32, device=d)     # 周ごとの 錐体・PVALB・SST・VIP・LAMP5
    cnt = torch.zeros(n, dtype=torch.int32, device=d)
    lastsp = torch.full((n,), -1, dtype=torch.long, device=d)
    isi_s = torch.zeros(n, dtype=torch.float64, device=d)
    isi_s2 = torch.zeros(n, dtype=torch.float64, device=d)
    isi_n = torch.zeros(n, dtype=torch.int32, device=d)
    isi_sh = torch.zeros(n, dtype=torch.int32, device=d)        # 3.4ms 未満（3周以下）
    gs = torch.Generator(device="cpu"); gs.manual_seed(seed + 99)
    samp = torch.randperm(nE, generator=gs)[:min(n_sample, nE)].to(d)
    raster = torch.zeros(steps, len(samp), dtype=torch.bool, device=d)
    tmask = torch.cat([torch.zeros(nE, dtype=torch.long, device=d), col.itype + 1])
    fired = torch.zeros(n, dtype=torch.bool, device=d)
    gk = torch.Generator(device=d); gk.manual_seed(seed + 31)
    kick_m = torch.rand(n, generator=gk, device=d) < kick
    t_step = []
    stop = None
    t_run = time.time()
    try:
        for s in range(steps):
            t0 = time.perf_counter()
            rs = torch.zeros(len(samp), dtype=torch.bool, device=d)
            for c in range(RECUR):
                fired = col.cycle(fired, kick=kick_m if (s == 0 and c == 0) else None)
                k = s * RECUR + c
                pop[k] = torch.bincount(tmask[fired], minlength=5).to(torch.int32)
                fi = torch.nonzero(fired).squeeze(1)
                if fi.numel():
                    lp = lastsp[fi]
                    ok = lp >= 0
                    isi = (k - lp[ok]).double()
                    f2 = fi[ok]
                    isi_s.index_add_(0, f2, isi); isi_s2.index_add_(0, f2, isi * isi)
                    isi_n.index_add_(0, f2, torch.ones_like(f2, dtype=torch.int32))
                    isi_sh.index_add_(0, f2, (isi <= 3).to(torch.int32))
                    lastsp[fi] = k
                    cnt.index_add_(0, fi, torch.ones_like(fi, dtype=torch.int32))
                rs |= fired[samp]
            raster[s] = rs
            col.guard.beat("歩の終わり")
            el = time.perf_counter() - t0
            t_step.append(el)
            if el > STEP_LIM * (1.0 / max(1e-6, 1.0 - DUTY)) and d.type == "cuda":
                stop = f"1歩 {el:.2f}秒（休みこみ）> {STEP_LIM}秒の守り"
                break
            if verbose and (s % 500 == 0 or s == steps - 1 or el > 1.0):
                pe = int(pop[s * RECUR:(s + 1) * RECUR, 0].sum())
                print(f"  歩 {s:5d}  錐体の撃ち {pe:7d}  1歩 {el * 1000:6.1f}ms（休みこみ）", flush=True)
    except SystemExit as e_:
        stop = str(e_)
    n_done = len(t_step)
    res = dict(n=n, nE=nE, nI=col.nI, seed=seed, kick=kick, steps=n_done, n_edge=col.n_edge,
               partners=(col.kee, col.kei, col.kie, col.kii), stop=stop or "",
               pop=pop[:n_done * RECUR].cpu().numpy(), cnt=cnt.cpu().numpy(), itype=col.itype.cpu().numpy(),
               isi_s=isi_s.cpu().numpy(), isi_s2=isi_s2.cpu().numpy(), isi_n=isi_n.cpu().numpy(),
               isi_sh=isi_sh.cpu().numpy(), raster=raster[:n_done].cpu().numpy(), t_step=np.array(t_step),
               wall=time.time() - t_run, duty=DUTY)
    if out:
        np.savez_compressed(out, **{k: np.asarray(v) for k, v in res.items()})
    summ = summarize(res)
    if verbose:
        print(fmt(summ), flush=True)
    return res, summ


def summarize(r):
    n_done = int(r["steps"])
    nE = int(r["nE"])
    T_s = n_done * DT / 1000.0
    pop = np.asarray(r["pop"]).reshape(n_done, RECUR, 5).sum(1)        # 歩ごと
    cnt = np.asarray(r["cnt"])
    hzE = cnt[:nE] / max(T_s, 1e-9)
    hzI = cnt[nE:] / max(T_s, 1e-9)
    isi_n = np.asarray(r["isi_n"])[:nE]
    m = isi_n >= 5
    mu = np.asarray(r["isi_s"])[:nE][m] / isi_n[m]
    var = np.asarray(r["isi_s2"])[:nE][m] / isi_n[m] - mu ** 2
    cv = np.sqrt(np.clip(var, 0, None)) / np.maximum(mu, 1e-9)
    sh = np.asarray(r["isi_sh"])[:nE].sum() / max(isi_n.sum(), 1)
    fracE = pop[:, 0] / nE
    sync20 = float((fracE >= 0.2).mean())
    # 活動が最後にあった歩（錐体）
    act = np.nonzero(pop[:, 0])[0]
    last_act = int(act[-1]) if len(act) else -1
    # Up：錐体の撃ちが 1歩に「1Hz 相当」（nE × 1Hz × 10.67ms）を越える歩【C】
    th_up = max(3.0, nE * DT / 1000.0)
    up = pop[:, 0] > th_up
    runs = []
    if n_done:
        x = np.concatenate([[0], up.astype(int), [0]])
        dx = np.diff(x)
        st, en = np.nonzero(dx == 1)[0], np.nonzero(dx == -1)[0]
        runs = list(zip(st, en))
    up_len = [(e - s) * DT / 1000.0 for s, e in runs]
    dn_len = [(runs[i + 1][0] - runs[i][1]) * DT / 1000.0 for i in range(len(runs) - 1)]
    ras = np.asarray(r["raster"]).astype(float)
    cc = np.nan
    if ras.shape[0] > 10 and ras.shape[1] > 2:
        a = ras - ras.mean(0)
        sd = a.std(0)
        ok = sd > 0
        if ok.sum() > 2:
            c = np.corrcoef(ras[:, ok].T)
            iu = np.triu_indices(c.shape[0], 1)
            cc = float(np.nanmean(c[iu]))
    ts = np.asarray(r["t_step"])
    return dict(n=int(r["n"]), steps=n_done, stop=str(r["stop"]), edges=int(r["n_edge"]),
                hzE_med=float(np.median(hzE)) if len(hzE) else np.nan, hzE_mean=float(hzE.mean()) if len(hzE) else np.nan,
                hzE_lt1=float((hzE < 1).mean()) if len(hzE) else np.nan, hzI_mean=float(hzI.mean()) if len(hzI) else np.nan,
                cv_med=float(np.median(cv)) if len(cv) else np.nan, n_cv=int(m.sum()), isi_short=float(sh),
                sync20=sync20, corr=cc, last_act_s=last_act * DT / 1000.0, n_up=len(runs),
                up_med=float(np.median(up_len)) if up_len else np.nan, dn_med=float(np.median(dn_len)) if dn_len else np.nan,
                step_ms_med=float(np.median(ts) * 1000) if len(ts) else np.nan, wall=float(r["wall"]))


def fmt(s):
    return (f"体 {s['n']:>8,}  歩 {s['steps']}  辺 {s['edges']:,}\n"
            f"  錐体 率 中央 {s['hzE_med']:.3f}Hz・平均 {s['hzE_mean']:.3f}Hz・1Hz 未満 {s['hzE_lt1'] * 100:.1f}%  抑制の体 平均 {s['hzI_mean']:.3f}Hz\n"
            f"  間隔 CV 中央 {s['cv_med']:.2f}（{s['n_cv']}体）・3.4ms 未満 {s['isi_short'] * 100:.2f}%・揃い（1歩に 20% 以上）{s['sync20'] * 100:.2f}%・体どうしの相関 {s['corr']:.3f}\n"
            f"  最後に錐体が撃った時刻 {s['last_act_s']:.2f}秒・Up {s['n_up']}回（中央 {s['up_med']:.2f}秒）・Down 中央 {s['dn_med']:.2f}秒\n"
            f"  1歩 中央 {s['step_ms_med']:.1f}ms（休みこみ）・全部 {s['wall']:.0f}秒" + (f"\n  ⛔ 止めた：{s['stop']}" if s['stop'] else ""))


# ── selftest ──
def selftest():
    ok = True
    def chk(name, cond):
        nonlocal ok
        print(("✓ " if cond else "✗ ") + name)
        ok &= bool(cond)
    col = Column(1200, seed=3, dev="cpu", verbose=True)
    nE, nI = col.nE, col.nI
    # 1. 相手の数・重なり・自分なし
    src_of = torch.repeat_interleave(torch.arange(col.n), col.start[1:] - col.start[:-1])
    rec = col.e_recv.long()
    isE_s = src_of < nE
    for r_name, rmask, smask, K in (("錐体←興奮", rec < nE, isE_s, col.kee), ("錐体←抑制", rec < nE, ~isE_s, col.kei),
                                    ("抑制←興奮", rec >= nE, isE_s, col.kie), ("抑制←抑制", rec >= nE, ~isE_s, col.kii)):
        m = rmask & smask
        c = torch.bincount(rec[m], minlength=col.n)
        rr = torch.arange(col.n)
        want = (rr < nE) if r_name.startswith("錐体") else (rr >= nE)
        chk(f"{r_name} 受け手ごとに {K} 本", bool((c[want] == K).all()))
    key = src_of * col.n + rec
    chk("重なりなし", key.unique().numel() == key.numel())
    chk("自分への辺なし", bool((src_of != rec).all()))
    # 2. 強さの中央（錐体 → 錐体 の mV に戻して）
    m = isE_s & (rec < nE)
    mv = col.e_w[m].float() / col.conv_mv[rec[m]]
    import bench_slice as B
    ref = B.ln_w(400000, torch.Generator().manual_seed(1)) * 1.12
    chk(f"錐体→錐体 中央 {mv.median():.3f}・平均 {mv.mean():.3f}mV（bench_slice の ln_w：{ref.median():.3f}・{ref.mean():.3f}）",
        abs(float(mv.median()) - float(ref.median())) < 0.03 and abs(float(mv.mean()) - float(ref.mean())) < 0.05)
    m = ~isE_s
    chk(f"抑制 → 全部 の強さ（PV 0.02648）", abs(float(col.e_w[m & (col.itype[(src_of.clamp(min=nE) - nE)] == 0)].float().mean()) - 0.02648) < 1e-4)
    # 3. 膜：網の _cx3_core と同じ値（1体に 1発）
    v = torch.zeros(1); Ge = torch.zeros(1); Gi = torch.zeros(1); refr = torch.full((1,), 99)
    peak = 0.0
    a1 = float(col.conv_mv[0]) * 1.0
    for i in range(80):
        v, Ge, Gi, refr, f = G._cx3_core(v, Ge, Gi, refr, torch.tensor([a1 if i == 0 else 0.0]), torch.zeros(1),
                                         col.de[:1], col.di[:1], col.tm[:1], torch.tensor([99.0]), col.vres[:1], 2, DTC)
        peak = max(peak, float(v))
    chk(f"1mV の山 → 膜の山 {peak:.3f}mV（周の刻みで 1 前後）", 0.8 < peak < 1.1)
    # 4. 短期の減り：送り手 × 行 の状態が、1本ずつ持つのと同じ値（抑圧の行は網の torch_area の式と同じ）
    tb = col.tbE
    dep = col.depE
    rows = torch.arange(len(tb))
    st_e = torch.where(dep, torch.ones(len(tb)), torch.zeros(len(tb)))
    fc_e = torch.zeros(len(tb))
    last_e = 0
    col.reset_state()
    times = [0, 3, 4, 20, 21, 22, 200, 2000]
    good = True
    for t in times:
        col.cyc = t
        cn, P, norm = col._release(torch.tensor([5]), False)
        col.last[5] = t
        n_el = (t - last_e) * DTC / 1000.0
        dd = torch.exp(-torch.tensor(n_el) / tb[:, 2].clamp(min=1e-4))
        s1 = torch.where(dep, 1 - (1 - st_e) * dd, st_e * dd)
        f1 = fc_e * torch.exp(-torch.tensor(n_el) / tb[:, 4].clamp(min=1e-4))
        P_e = (tb[:, 0] + (1 - tb[:, 0]) * f1).clamp(0, 1)
        cn_e = (tb[:, 5].round().clamp(min=1) * torch.where(dep, s1, 1 - s1)).round()
        good &= bool(torch.allclose(P[0], P_e)) and bool(torch.equal(cn[0], cn_e))
        k = torch.where(dep, P_e, tb[:, 1])
        st_e = torch.where(dep, s1 * (1 - k), s1 + (1 - s1) * k)
        fc_e = f1 + (1 - f1) * tb[:, 3]
        last_e = t
    chk("短期の減り：送り手 × 行 ＝ 1本ずつの式", good)
    # 抑圧の行は torch_area._rel_pre/_rel_post（網）と同じ値か
    col.reset_state()
    nd = ~dep
    e = torch.arange(len(tb))[nd]
    last = torch.zeros(len(tb), dtype=torch.int32)
    stA = torch.zeros(len(tb)); fcA = torch.zeros(len(tb))
    dec_d = torch.exp(-DT / 1000.0 / tb[:, 2].clamp(min=1e-4)); dec_f = torch.exp(-DT / 1000.0 / tb[:, 4].clamp(min=1e-4))
    same = True
    for t_step_ in (0, 1, 3, 10):
        r_, dep_, st_, fc_, Pr0_, P_, N_, cn_ = T._rel_pre(e, rows, last, dep, stA, fcA, dec_d, dec_f, tb,
                                                           tb[:, 5].round().clamp(min=1), t_step_)
        col.cyc = t_step_ * RECUR
        cn, P, _ = col._release(torch.tensor([7]), False)
        col.last[7] = col.cyc
        same &= bool(torch.allclose(P[0][nd], P_, atol=1e-5)) and bool(torch.equal(cn[0][nd], cn_))
        _, st2, fc2 = T._rel_post(cn_ * 0, r_, dep_, st_, fc_, Pr0_, P_, N_, tb)
        stA[e] = st2; fcA[e] = fc2; last[e] = t_step_
    chk("抑圧の行は網（torch_area）と同じ値（歩の刻みで比べて）", same)
    # 5. 二項くじの平均
    cnt = col._binom(torch.full((200000,), 8.0), torch.full((200000,), 0.3))
    chk(f"二項くじ 平均 {cnt.mean():.3f}（2.4）・分散 {cnt.var():.3f}（1.68）", abs(float(cnt.mean()) - 2.4) < 0.02 and abs(float(cnt.var()) - 1.68) < 0.03)
    # 6. ミニの大きさ
    chk(f"ミニ 興奮 Ge {float(col.g_me[0]):.4f}（≈0.0105）・抑制 Gi {float(col.g_mi[0]):.4f}（≈0.0669）",
        abs(float(col.g_me[0]) - 0.01051) < 2e-4 and abs(float(col.g_mi[0]) - 0.0669) < 1e-3)
    # 7. 短く回す
    r, s = run(1200, steps=60, seed=3, kick=0.05, dev="cpu", verbose=False)
    print(fmt(s))
    chk("回った（止まらず）", s["steps"] == 60 and not s["stop"])
    print("selftest:", "全部 ✓" if ok else "✗ あり")
    return ok


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] == "selftest":
        sys.exit(0 if selftest() else 1)
    def opt(k, d_, tp=float):
        return tp(a[a.index(k) + 1]) if k in a else d_
    n = int(a[0])
    dev = opt("--dev", "cuda" if torch.cuda.is_available() else "cpu", str)
    run(n, steps=opt("--steps", 3000, int), seed=opt("--seed", 0, int), kick=opt("--kick", 0.05),
        dev=dev, out=opt("--out", None, str))
