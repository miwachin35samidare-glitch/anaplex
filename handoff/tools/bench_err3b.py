"""誤差の体の型3・(c) を 下の領野 A → 上の領野 B の2段で回す最小の試し台（組み表_網の型3_案 §4c の続き、12-12【み】13:36「その順でいいよ」）

見ること：上の領野の抑制の体の下がりが、1段（bench_err3、−22〜−31%）より Chan 2014 の −44%【ヒト】に近づくか
  ＝ 上の領野へ入る下からの線は 下の領野の誤差の体の発火（10 §7）で、それも予測で下がる ⇒ 上の表現の体も下がり、局所を通して抑制の体が下がるか

作り（体・膜・局所・抑制の量は bench_err3 と同じ。そちらを読み込む）：
  A：bench_err3 の領野（帯 C・下からの線 帯ごと 10本）
  A → B：B の帯 j の表現・誤差は A の誤差の体のうち |帯 − j| ≤ 5 から1本ずつ（10 ERB、網の聴覚 → 連合の最も狭い幅 10〜27 ERB【ヒト】Besle 2022・torch_brain _belt）
         1本の重さは人の幅（ln_mv）・遅れ 9周（9.6ms【ヒト】F-TRACT 聴覚 → 連合、40 §3）
         B の抑制の体は下からの線を受けない（網と同じ：下からの線の受け手は帯の行だけ、torch_brain _BUSyn）
  ⚠️ 網では上への線の送り手の半分は来ない体（負の誤差、版101）。来ない体の型3・(c) の形はまだ無い ⇒ ここでは正の誤差の体だけ
  音：A の帯 10〜29（続いた 20帯）を 100ms。写し：A は音の帯の誤差の体・B は窓が音の帯にかかる誤差の体（--copyB 0 で B に予測なし）
  背景のくじ：興奮と抑制を交互に二分（片方を止めて もう片方）を 4巡。⟲ bench_err3 の同時の二分は 0.40〜0.49 の急な上がり（2.9 → 5.8Hz）を飛び越えて 0.500 に張り付いた（12-12）
使い方：python3 bench_err3b.py [--trials 150] [--C 40] [--pmax 0.8] [--gate all|bu] [--copyB 1] [--seed 0]
⚠️ 測るためだけ。網には入れない（くじの背景・決めた p の並び・学びなし）
"""
import sys, math, time, os, importlib.util
import numpy as np

_spec = importlib.util.spec_from_file_location("bench_err3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_err3.py"))
B3 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(B3)

C, TRIALS, PMAX, GATE, SEED = B3.C, B3.TRIALS, B3.PMAX, B3.GATE, B3.SEED
COPYB = B3.arg("--copyB", 1, int)
CYC, R, DT = B3.CYC, B3.R, B3.DT
HALF_W = 5
DELAY = 9
EV_CH = np.arange(10, 30)
STEPS, ON, EVS, PRE = B3.STEPS_TRIAL, B3.ON, B3.EV_STEPS, B3.PRE_STEPS
P0 = 1 / (1 + math.exp(4))


class AreaB(B3.Area):
    """下からの線が A の誤差の体の発火から来る領野"""
    def __init__(self, seed):
        super().__init__(seed)
        g = self.g
        W = np.zeros((self.nE, C))
        for i in range(self.nE):
            j = self.ch[i]
            src = np.arange(max(0, j - HALF_W), min(C, j + HALF_W + 1))
            W[i, src] = B3.ln_mv(len(src), g)
        self.W_ff = W                       # 受け手（B の表現・誤差）× A の帯の誤差の体

    def cycle_ext(self, a_err_spk, p):
        e_bu = np.zeros(self.n); e_bu[:self.nE] = self.W_ff @ a_err_spk
        return self._core(e_bu, p)

    def _core(self, e_bu, p):
        g = self.g
        self.pc += 1
        nbg = g.poisson(self.lam_bg)
        tot = int(nbg.sum())
        e_bg = np.zeros(self.n)
        if tot:
            np.add.at(e_bg, np.repeat(np.arange(self.n), nbg), self.pool[g.integers(0, len(self.pool), tot)])
        e_loc = self.WE @ self.prev[:self.nE]
        i_loc = self.WI @ self.prev[self.nE:]
        gate = np.where(self.is_err, 1.0 - p, 1.0)
        dex = (e_bu + e_bg + e_loc) * gate if GATE == "all" else e_bu * gate + e_bg + e_loc
        self.Ge = self.Ge * self.de + dex * self.conv
        self.Gi = self.Gi * self.di + i_loc
        gt = 1.0 + self.Ge + self.Gi
        vinf = B3.E_REV * self.Ge / gt
        self.v = vinf + (self.v - vinf) * np.exp(-CYC * gt / self.tau)
        f = (self.v > self.th) & ((self.pc - self.lf) >= B3.REFR)
        self.v = np.where(f, self.vres, self.v)
        self.lf = np.where(f, self.pc, self.lf)
        self.prev = f
        self.e_parts = (e_bu, e_bg, e_loc)
        return f


class Pair:
    def __init__(self, seed):
        self.A = B3.Area(seed)
        self.B = AreaB(seed + 1000)
        self.buf = np.zeros((DELAY, C))
        self.bi = 0

    def reset(self):
        self.A.reset(); self.B.reset(); self.buf[:] = 0; self.bi = 0

    def cycle(self, bu, pA, pB):
        fA = self.A.cycle(bu, pA)
        src = self.buf[self.bi].copy()                 # 9周前の A の誤差の体
        self.buf[self.bi] = fA[C:2 * C]; self.bi = (self.bi + 1) % DELAY
        fB = self.B.cycle_ext(src, pB)
        return fA, fB


def pair_rates(pr, n_cyc):
    pr.reset()
    bu = np.full(C, B3.BU_SP); pA = np.zeros(pr.A.n); pB = np.zeros(pr.B.n)
    cA = np.zeros(pr.A.n); cB = np.zeros(pr.B.n)
    for _ in range(200):
        pr.cycle(bu, pA, pB)
    for _ in range(n_cyc):
        fA, fB = pr.cycle(bu, pA, pB); cA += fA; cB += fB
    s = n_cyc * CYC / 1000.0
    return cA / s, cB / s


def bisect(f, lo, hi, target, it=14):
    for _ in range(it):
        m = (lo + hi) / 2
        if f(m) > target: hi = m
        else: lo = m
    return (lo + hi) / 2


def calib(area, rate_fn, n_cyc=6000, rounds=4):
    """興奮の体 3.3Hz・抑制の体 4.7Hz【ヒト】Verzhbinsky 2024 へ、片方を止めて もう片方を二分、を交互に"""
    le, li = 0.5, 1.0
    for _ in range(rounds):
        def fe(x):
            area.lam_bg = np.where(area.is_inh, li, x); return rate_fn(n_cyc)[:area.nE].mean()
        le = bisect(fe, 0.0, 4.0, 3.3)
        def fi(y):
            area.lam_bg = np.where(area.is_inh, y, le); return rate_fn(n_cyc)[area.nE:].mean()
        li = bisect(fi, 0.0, 40.0, 4.7)
    area.lam_bg = np.where(area.is_inh, li, le)
    r = rate_fn(2 * n_cyc)
    return le, li, r[:area.nE].mean(), r[area.nE:].mean()


def trial(pr, cond, maskA, maskB):
    oA = np.zeros((STEPS, pr.A.n)); oB = np.zeros((STEPS, pr.B.n))
    pA = np.full(pr.A.n, P0); pB = np.full(pr.B.n, P0)
    pr.reset()
    for _ in range(200):
        pr.cycle(np.full(C, B3.BU_SP), pA, pB)
    a_tau = math.exp(-CYC / 20.0)
    for s in range(STEPS):
        bu = np.full(C, B3.BU_SP)
        if cond in ("rec", "self") and ON <= s < ON + EVS:
            bu[EV_CH] = B3.BU_EV
        on = cond in ("self", "copy") and ON - PRE <= s < ON + EVS
        tA = np.where(maskA & on, PMAX, P0)
        tB = np.where(maskB & on & bool(COPYB), PMAX, P0)
        for _ in range(R):
            pA = tA + (pA - tA) * a_tau
            pB = tB + (pB - tB) * a_tau
            fA, fB = pr.cycle(bu, pA, pB)
            oA[s] += fA; oB[s] += fB
    return oA, oB


def main():
    t0 = time.time()
    pr = Pair(SEED)
    A, B = pr.A, pr.B
    leA, liA, rEA, rIA = calib(A, lambda n: B3.rates(A, n))
    leB, liB, rEB, rIB = calib(B, lambda n: pair_rates(pr, n)[1])
    print(f"C {C}・gate {GATE}・p_max {PMAX}・B の写し {'あり' if COPYB else 'なし'}・回 {TRIALS}・種 {SEED}")
    print(f"背景（1周あたり 興奮／抑制）A {leA:.3f}／{liA:.3f} ⇒ 興奮 {rEA:.2f}・抑制 {rIA:.2f}Hz ／ B {leB:.3f}／{liB:.3f} ⇒ 興奮 {rEB:.2f}・抑制 {rIB:.2f}Hz（的 3.3・4.7）")
    pr.reset()
    bu = np.full(C, B3.BU_SP); acc = np.zeros((3, B.n))
    for _ in range(3000):
        pr.cycle(bu, np.zeros(A.n), np.zeros(B.n)); acc += np.array(B.e_parts)
    sh = acc[:, B.nE:].sum(1) / acc[:, B.nE:].sum()
    shE = acc[:, :B.nE].sum(1) / acc[:, :B.nE].sum()
    print(f"B のふだんの興奮の入り：抑制の体 局所の錐体 {sh[2]:.1%}・背景 {sh[1]:.1%} ／ 表現・誤差 下からの線 {shE[0]:.1%}・背景 {shE[1]:.1%}")
    idx = np.arange(A.n)
    maskA = A.is_err & np.isin(idx - C, EV_CH)
    chB = np.concatenate([np.arange(C), np.arange(C), -np.ones(B.nI, int)])
    inwin = np.array([(c >= 0) and bool(np.isin(np.arange(c - HALF_W, c + HALF_W + 1), EV_CH).any()) for c in chB])
    maskB = B.is_err & inwin
    res = {}
    for cond in ("rec", "self", "copy"):
        sA = np.zeros((STEPS, A.n)); sB = np.zeros((STEPS, B.n))
        for _ in range(TRIALS):
            oA, oB = trial(pr, cond, maskA, maskB); sA += oA; sB += oB
        res[cond] = (sA / TRIALS, sB / TRIALS)
    sec = DT / 1000.0
    win = {"ふだん": slice(0, ON - PRE), "写しの前": slice(ON - PRE, ON), "音": slice(ON, ON + EVS), "音の後100ms": slice(ON + EVS, ON + 2 * EVS)}
    isrepA = idx < C
    gA = {"A 誤差・音の帯": maskA, "A 表現・音の帯": isrepA & np.isin(idx, EV_CH), "A 抑制": A.is_inh}
    idb = np.arange(B.n)
    gB = {"B 誤差・窓が音": maskB, "B 誤差・窓の外": B.is_err & ~inwin, "B 表現・窓が音": (idb < C) & inwin, "B 抑制": B.is_inh}
    names = {"rec": "録音", "self": "自分の声", "copy": "写しだけ"}
    print("Hz（回の平均・体の平均。窓：ふだん −500〜−200ms・写しの前 −200〜0・音 0〜100・音の後 100〜200）")
    for k_, (gs, side) in enumerate(((gA, 0), (gB, 1))):
        for gname, m in gs.items():
            print(f" {gname}（{int(m.sum())}体）")
            for cond in ("rec", "self", "copy"):
                x = res[cond][side]
                print(f"   {names[cond]:5s} " + "  ".join(f"{wn} {x[sl][:, m].mean() / sec:6.2f}" for wn, sl in win.items()))
    for side, lab, m in ((0, "A", A.is_inh), (1, "B", B.is_inh)):
        r_ = [res["rec"][side][sl][:, m].mean() for sl in (win["写しの前"], win["音"])]
        s_ = [res["self"][side][sl][:, m].mean() for sl in (win["写しの前"], win["音"])]
        print(f"{lab} 抑制の体 自分の声 ÷ 録音：写しの前 {s_[0] / r_[0] - 1:+.0%}・音 {s_[1] / r_[1] - 1:+.0%}（Chan 2014：話す 2.36 → 1.32Hz ＝ −44%）")
    np.savez_compressed(f"bench_err3b_{GATE}_copyB{COPYB}_s{SEED}.npz",
                        **{f"{c}_{s}": res[c][i].astype(np.float32) for c in res for i, s in enumerate("AB")},
                        maskA=maskA, maskB=maskB, inhA=A.is_inh, inhB=B.is_inh)
    print(f"{time.time() - t0:.0f}秒")


if __name__ == "__main__":
    main()
