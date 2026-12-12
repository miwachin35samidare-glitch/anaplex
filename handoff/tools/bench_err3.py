"""誤差の体を型3・(c) で回す最小の試し台（組み表_網の型3_案 §4c、12-12【み】13:16「c.でいいよ」・13:22「進めて」）

領野1つ：帯 C ごとに 表現の体1・誤差の体1、抑制の体は興奮の体の 16%（10 §5【ヒト】）。学びなし・最小構成。
  膜は型3（bench_slice の cond=1 と同じ式）：τm 表現・誤差 15ms・抑制 6.8ms、閾値 16・20.9mV、戻り先 閾値の下 0.35・0.76【ヒト】Berg 2021・Lee/Dalley 2023、不応 2周
  興奮の1本は 人の幅（中央 0.46・平均 1.12mV、0.1〜6mV、Hunt 2023 を当てた網の値）・EPSC 6.35ms・錐体 → 速い抑制 1.46ms
  抑制の1本は 漏れの 0.02648 倍（10 §3【ヒト】Campagnola 2022）・IPSC 8.5ms・抑制どうし 3.9ms
  局所：興奮 → 抑制 23%【ヒト】Allen synphys・抑制 → 興奮 23%【ヒト】Jiang 2012・抑制どうし 23%（周の次の周に届く）
  抑制の量の合計は人の数（表現・誤差 ← 1,456本・抑制の体 ← 420本）を 23% の組に重さで盛る（bench_slice の --dens-mult auto と同じ）
  下からの線：帯ごとに 10本（視床 → 聴覚の帯の10本、10 §8）を 表現と誤差の両方へ。ふだん 3.3Hz、音のあいだ 60Hz を 100ms【C】
  背景：体ごとのくじの興奮（切片の外の送り手の代わり。⚠️ 見えない入力 10-16 にあたる形 ⇒ 測るためだけ）。率は ふだん 表現・誤差 3.3Hz・抑制 4.7Hz【ヒト】Verzhbinsky 2024 になる量を二分で
  予測 p（誤差の体の樹状突起の側）：指令の写しのある回だけ、音の帯の誤差の体で 音の 200ms 前【ヒト】Creutzfeldt 1989・【マーモセット】Eliades & Wang 2003 から 音の終わりまで p_max へ τ 20ms で寄り、そのあと戻る【C】。ふだん p 0.018（logit −4）
  (c)：誤差の体の細胞体へ入る興奮の入りに (1 − p) を掛ける。--gate bu は 下からの線だけに掛ける比べ
条件：録音（音だけ）・自分の声（写し ＋ 音）・写しだけ（音なし）
使い方：python3 bench_err3.py [--trials 40] [--C 40] [--pmax 0.8] [--gate all|bu] [--seed 0]
⚠️ 測るためだけ。網には入れない（くじの背景・決めた p の並び）
⚠️ calibrate の同時の二分は 背景 0.40〜0.49 の急な上がり（興奮の体 2.9 → 5.8Hz）を飛び越えて 0.500 に張り付き、ふだん 6.1〜6.3Hz になった（12-12）⇒ 交互の二分は bench_err3b の calib
⚠️ C 200 では 局所の興奮（錐体どうし 63本・抑制の体へ 92本）で 約47Hz に張り付く2つの状態になり、背景の二分が決まらない（12-12）⇒ 既定 C 40（最小構成）・錐体どうしの局所の興奮は外す（C 40 でも 約90Hz に張り付いた。--ee で入れる）。張り付きは 40 §7 の切片の暴走と同じ型で、この試しの的ではない
"""
import sys, math, time
import numpy as np

def arg(name, d, f=float):
    return f(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else d

C = arg("--C", 40, int); TRIALS = arg("--trials", 40, int); PMAX = arg("--pmax", 0.8)
GATE = sys.argv[sys.argv.index("--gate") + 1] if "--gate" in sys.argv else "all"
SEED = arg("--seed", 0, int)
DT, R = 10.67, 10
CYC = DT / R
E_REV = 74.0
TH_E, TH_I = 16.0, 20.9
TAU_E, TAU_I = 15.0, 6.8
VRES_E, VRES_I = TH_E * (1 - 0.35), TH_I * (1 - 0.76)
REFR = 2
W_IH = 0.02648
N_BU = 10
BU_SP, BU_EV = 3.3, 60.0
STEPS_TRIAL = 94                     # 約1秒
ON = 47                              # 音の始まりの歩
EV_STEPS = int(round(100 / DT))      # 100ms
PRE_STEPS = int(round(200 / DT))     # 200ms


def kappa(tm, ts):
    t_ = tm * ts / (tm - ts) * math.log(tm / ts)
    return ts / (tm - ts) * (math.exp(-t_ / tm) - math.exp(-t_ / ts))


def ln_mv(n, g):
    med, mean = 0.46, 1.12
    sig = math.sqrt(2 * math.log(mean / med))
    w = np.exp(math.log(med) + sig * g.standard_normal(n))
    for _ in range(64):
        bad = (w < 0.1) | (w > 6.0)
        if not bad.any():
            break
        w[bad] = np.exp(math.log(med) + sig * g.standard_normal(bad.sum()))
    return np.clip(w, 0.1, 6.0)


class Area:
    def __init__(self, seed):
        g = np.random.default_rng(seed)
        self.g = g
        nE = 2 * C
        nI = int(round(0.16 / 0.84 * nE))
        self.nE, self.nI, self.n = nE, nI, nE + nI
        n = self.n
        self.is_err = np.zeros(n, bool); self.is_err[C:2 * C] = True
        self.is_inh = np.zeros(n, bool); self.is_inh[nE:] = True
        self.tau = np.where(self.is_inh, TAU_I, TAU_E)
        self.th = np.where(self.is_inh, TH_I, TH_E)
        self.vres = np.where(self.is_inh, VRES_I, VRES_E)
        ce = 1.0 / (E_REV * kappa(TAU_E, 6.35)); ci = 1.0 / (E_REV * kappa(TAU_I, 1.46))
        self.conv = np.where(self.is_inh, ci, ce)                       # mV の山 → 漏れの何倍
        self.de = np.exp(-CYC / np.where(self.is_inh, 1.46, 6.35))
        self.di = np.exp(-CYC / np.where(self.is_inh, 3.9, 8.5))
        # 局所の繋がり（受け手 × 送り手）
        WE = np.zeros((n, nE)); WI = np.zeros((n, nI))
        mE = g.random((n, nE)) < 0.23
        mE[:nE] = g.random((nE, nE)) < 0.158                            # 錐体どうし 15.8%（網の rr、Planert 2025）
        np.fill_diagonal(mE[:nE], False)
        if "--ee" not in sys.argv:                                     # 既定は錐体どうしを外す（割り算の抑制だけでは 約47〜90Hz に張り付く、12-12）
            mE[:nE] = False
        WE[mE] = ln_mv(int(mE.sum()), g)
        mI = g.random((n, nI)) < 0.23
        np.fill_diagonal(mI[nE:], False)
        WI[mI] = W_IH
        # 抑制の量の合計を人の数に（bench_slice の --dens-mult auto と同じ形）：表現・誤差 ← 抑制 1,456本【ヒト】・抑制の体 ← 抑制 420本（H01 344〜501 の中ほど）
        #   を 切片の抑制の体の 23% の組に割る（1組を重さで盛る形。⚠️ 人の数の別々の送り手ではない）
        k_ = max(1.0, 0.23 * nI)
        WI[:nE] *= 1456.0 / k_
        WI[nE:] *= 420.0 / k_
        self.WE, self.WI = WE, WI
        # 下からの線（帯ごと 10本）→ 表現・誤差
        self.bu_w = np.zeros((nE, N_BU))
        self.bu_w[:] = ln_mv(nE * N_BU, g).reshape(nE, N_BU)
        self.ch = np.concatenate([np.arange(C), np.arange(C)])
        self.lam_bg = np.zeros(n)
        self.pool = ln_mv(200000, g)
        self.reset()

    def reset(self):
        n = self.n
        self.v = np.zeros(n); self.Ge = np.zeros(n); self.Gi = np.zeros(n)
        self.lf = np.full(n, -10 ** 6); self.pc = 0
        self.prev = np.zeros(n, bool)

    def cycle(self, bu_hz, p):
        """bu_hz：帯ごとの下からの線の率 [C]・p：体ごとの予測（誤差の体だけ使う）。返す：撃ったか"""
        g = self.g
        self.pc += 1
        k_bu = g.random((self.nE, N_BU)) < (bu_hz[self.ch] * CYC / 1000.0)[:, None]
        e_bu = np.zeros(self.n); e_bu[:self.nE] = (self.bu_w * k_bu).sum(1)
        nbg = g.poisson(self.lam_bg)
        tot = int(nbg.sum())
        e_bg = np.zeros(self.n)
        if tot:
            w_ = self.pool[g.integers(0, len(self.pool), tot)]
            np.add.at(e_bg, np.repeat(np.arange(self.n), nbg), w_)
        e_loc = self.WE @ self.prev[:self.nE]
        i_loc = self.WI @ self.prev[self.nE:]
        gate = np.where(self.is_err, 1.0 - p, 1.0)
        if GATE == "all":
            dex = (e_bu + e_bg + e_loc) * gate
        else:
            dex = e_bu * gate + e_bg + e_loc
        self.Ge = self.Ge * self.de + dex * self.conv
        self.Gi = self.Gi * self.di + i_loc
        gt = 1.0 + self.Ge + self.Gi
        vinf = E_REV * self.Ge / gt
        self.v = vinf + (self.v - vinf) * np.exp(-CYC * gt / self.tau)
        f = (self.v > self.th) & ((self.pc - self.lf) >= REFR)
        self.v = np.where(f, self.vres, self.v)
        self.lf = np.where(f, self.pc, self.lf)
        self.prev = f
        self.e_parts = (e_bu, e_bg, e_loc)
        return f


def rates(a, n_cyc, p=None):
    a.reset()
    cnt = np.zeros(a.n)
    bu = np.full(C, BU_SP)
    p = np.zeros(a.n) if p is None else p
    for _ in range(200):
        a.cycle(bu, p)
    for _ in range(n_cyc):
        cnt += a.cycle(bu, p)
    return cnt / (n_cyc * CYC / 1000.0)


def calibrate(a):
    """背景のくじの量を、ふだん 表現・誤差 3.3Hz・抑制 4.7Hz になるよう二分で（興奮と抑制を交互に）"""
    lo_e, hi_e, lo_i, hi_i = 0.0, 4.0, 0.0, 40.0
    for it in range(18):
        le, li = (lo_e + hi_e) / 2, (lo_i + hi_i) / 2
        a.lam_bg = np.where(a.is_inh, li, le)
        r = rates(a, 3000)
        re_, ri_ = r[:a.nE].mean(), r[a.nE:].mean()
        if re_ > 3.3: hi_e = le
        else: lo_e = le
        if ri_ > 4.7: hi_i = li
        else: lo_i = li
    a.lam_bg = np.where(a.is_inh, (lo_i + hi_i) / 2, (lo_e + hi_e) / 2)
    r = rates(a, 6000)
    return r[:a.nE].mean(), r[a.nE:].mean(), a.lam_bg[0], a.lam_bg[-1]


def trial(a, ev_ch, cond):
    """1回（約1秒）。cond：rec（録音）・self（写し＋音）・copy（写しだけ）。返す：歩 × 体 の撃った数"""
    out = np.zeros((STEPS_TRIAL, a.n))
    p = np.full(a.n, 1 / (1 + math.exp(4)))
    a.reset()                                  # 回ごとに頭から（温め 200周）
    for _ in range(200):
        a.cycle(np.full(C, BU_SP), p)
    p_base = p.copy()
    target = np.zeros(a.n)
    is_ev_err = a.is_err & np.isin(np.arange(a.n) - C, ev_ch)
    a_tau = math.exp(-CYC / 20.0)
    for s in range(STEPS_TRIAL):
        bu = np.full(C, BU_SP)
        if cond in ("rec", "self") and ON <= s < ON + EV_STEPS:
            bu[ev_ch] = BU_EV
        copy_on = cond in ("self", "copy") and ON - PRE_STEPS <= s < ON + EV_STEPS
        target = np.where(is_ev_err & copy_on, PMAX, p_base)
        for _ in range(R):
            p = target + (p - target) * a_tau
            out[s] += a.cycle(bu, p)
    return out


def main():
    t0 = time.time()
    a = Area(SEED)
    re_, ri_, le, li = calibrate(a)
    print(f"C {C}（表現 {C}・誤差 {C}・抑制 {a.nI}）・gate {GATE}・p_max {PMAX}・回 {TRIALS}")
    print(f"背景のくじ 1周あたり：興奮の体 {le:.3f}本・抑制の体 {li:.3f}本 ⇒ ふだん 興奮 {re_:.2f}Hz・抑制 {ri_:.2f}Hz（的 3.3・4.7）")
    # ふだんの興奮の入りの内訳（抑制の体：局所の錐体 ÷ 全部）
    bu = np.full(C, BU_SP); p0 = np.zeros(a.n); acc = np.zeros((3, a.n))
    a.reset()
    for _ in range(3000):
        a.cycle(bu, p0); acc += np.array(a.e_parts)
    sh_i = acc[2, a.nE:].sum() / acc[:, a.nE:].sum(); sh_e = acc[2, :a.nE].sum() / acc[:, :a.nE].sum()
    print(f"ふだんの興奮の入りのうち 局所の錐体の分：抑制の体 {sh_i:.1%}・誤差の体 {sh_e:.1%}（残りは 下からの線と背景）")
    ev_ch = np.arange(0, C, 2)
    sec = DT / 1000.0
    win = {"ふだん(−500〜−200ms)": slice(0, ON - PRE_STEPS), "写しの前(−200〜0)": slice(ON - PRE_STEPS, ON),
           "音(0〜100)": slice(ON, ON + EV_STEPS)}
    groups = {"誤差・音の帯": a.is_err & np.isin(np.arange(a.n) - C, ev_ch),
              "誤差・ほかの帯": a.is_err & ~np.isin(np.arange(a.n) - C, ev_ch),
              "表現・音の帯": (np.arange(a.n) < C) & np.isin(np.arange(a.n), ev_ch),
              "抑制の体": a.is_inh}
    res = {}
    for cond in ("rec", "self", "copy"):
        acc = np.zeros((STEPS_TRIAL, a.n))
        for k in range(TRIALS):
            acc += trial(a, ev_ch, cond)
        res[cond] = acc / TRIALS
    names = {"rec": "録音", "self": "自分の声", "copy": "写しだけ"}
    print("Hz（回の平均・体の平均）")
    for gname, m in groups.items():
        print(f" {gname}")
        for cond in ("rec", "self", "copy"):
            row = "  ".join(f"{wn} {res[cond][sl][:, m].mean() / sec:6.2f}" for wn, sl in win.items())
            print(f"   {names[cond]:5s} {row}")
    np.savez_compressed(f"bench_err3_{GATE}_p{PMAX}_s{SEED}.npz", **{k: v.astype(np.float32) for k, v in res.items()},
                        is_err=a.is_err, is_inh=a.is_inh, ev_ch=ev_ch)
    print(f"{time.time() - t0:.0f}秒")


if __name__ == "__main__":
    main()
