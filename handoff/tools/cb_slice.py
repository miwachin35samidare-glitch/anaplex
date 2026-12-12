"""cb_slice.py — 小脳の切片（試し台 bench_cb --mode mammal --elem3 の形）を網の中で回す組（版117、組み表_小脳の周_案 §5）

試し台（handoff/tools/bench_cb.py）の 12-01〜12-09 の作りを、引数の旗をやめて値で持つ形に写した（【み選】12-10「試し台の小脳を全部」・10 §10b）。
  値は cb27 の組（--mode mammal --io-osc --io-stp-off --w-io 0.6 --w-io-cv 0.2 --dcn-hz 120 --golgi-hz 9 --golgi-mf 8 --grgo-n 400 --grgo-div 36
  --gogr-n 6 --gogr-w 0.1 --win 9,23 --pf-fast-tau 3 --pf-per-pc 13900 --mli-hz 10 --pfmli-n 100 --pfmli-div 10 --pf-max 2.5 --pc-alone-hz 40
  --mlipc-x 0.7 --cyc 10 --elem3 --pf-x 1.9 --ecb 0.42）。ノブは 網全体で一度に合わせる段で（10 §1）
  - 小脳の皮質（顆粒・ゴルジ・分子層・プルキンエ）：型3 の素子・周 10（1周 1.067ms）。中の線は周ごと（撃った周の次の周から、線ごとの減り）
  - 小脳核・小脳核の抑制・下オリーブ：版117h から 型3 の素子・周 10（⟲ 版117〜117g は試し台と同じ 1歩の形）。部品は哺乳類（【み】12-12 00:10、10 §10b・30 §2）
    小脳核：膜 4.0ms【計算】・閾値は谷の 12mV 上・不応 2周・入力なしで dcn_hz（ノブ）／ 小脳核の抑制：膜 8.3ms【計算】・不応 13周（最大 72Hz）・入力なしで 19Hz
    下オリーブ：膜 10.0ms【マカク】・閾値 16mV【C、ノブ】・撃ったあと 10周 撃たない（後脱分極 最大 10ms）・過分極の電流 12mV・τ 83ms・揺れ ±3mV 1.8Hz（電流で）
    小脳核・小脳核の抑制 の NMDA：電荷で AMPA の 3.2倍（−60mV・Mg 1mM）・減り 30ms・Mg の外れ a 5.3mM δ 0.69（Woodhull）
    遅れ：プルキンエ → 小脳核・小脳核の抑制 は組の中（次の周から）。下オリーブ・小脳核の抑制 → 外（登上線維・→ 小脳核・→ 下オリーブ）は 橋核と同じく 1歩遅れの同じ周【C】
    版117i：登上線維のはじけ（下オリーブ1発で軸索に 1〜3発・数は揺れの位相で、Mathy 2009）・プルキンエ → 小脳核・小脳核の抑制 の短期の減り（Telgkamp & Raman 2002）
    ⚠️ はじけの数が平行線維の学びを変えること（Mathy 2009 図8）は入れていない（学びは 下オリーブが撃った歩で数える）
  - 外から：橋核（苔状線維・その側枝）・赤核（→ 下オリーブ）の 1歩前の 撃った周の印（周ごとのビット、網の Group2._cmark）。
    撃った周と同じ周に 1歩遅れて届く（遅れ 10.67ms ≒ 領野どうしの人の遅れ F-TRACT 中央 10.2ms）
    版117c：受け手で周をくじで置く形はやめた【み】12-10 20:12「3はダメ」（10 §4）
    ⚠️ 今の網の橋核・赤核は 今の素子（越えたら 4周ごとに撃ち続ける）⇒ 撃った最初の周だけ渡す（FIRST_ONLY【C】。送り手が型3 になったら全部の周）
  - 外へ：この歩に撃った数（B）。網の線（小脳核 → VLp・赤核・CM）へは 網が 0／1 で渡す
  - 学び：平行線維 → プルキンエ（登上線維の窓・速く消える分・頭打ち・内因性カンナビノイドの一時の抑え）は 試し台と同じ
    ⚠️ 網の小脳の残りの線の学び（皮質の下からの線と同じ学び、10 §3【み】10-12「全体をシナプスに」）はまだ（版117 で足す。30 §4）
  - 誤差の体は置かない（10 §10b、人の小脳の皮質に 表現と誤差に分かれた種類は無い）
  ⚠️ 試し台との違い：送り手は 網の橋核・赤核（試し台は 自分の中のくじ）。乱数の流れが違うので 値は同じにならない（率の桁で確かめる）
"""
import math
import torch
import torch_area as T

DT = 10.67
TH = 16.0 / 1.12
X_NEW = 16.0 / 1.12 / 2.0
W_INH_BU = T.W_INH * 4.0
K_NUC, K_MF = 64, 4
TAU_NUC, TAU_X = 40.0, 15.0
PF_WIN = 12
LN_LTD, LN_LTP = math.log(0.80) / 50.0, math.log(1.05) / 50.0
RATIO = {"顆粒": 2991.0, "ゴルジ": 1.5, "分子層": 50.1, "小脳核": 1.0 / 17.4, "下オリーブ": 1.0 / 22.3}
CELLS = ("顆粒", "ゴルジ", "分子層", "プルキンエ", "小脳核", "小脳核の抑制", "下オリーブ")
GROUP = ("顆粒", "ゴルジ", "分子層", "プルキンエ", "小脳核", "小脳核の抑制", "下オリーブ")   # 版117h：核も周で
SRC = ("橋核", "赤核")
INNER = {"顆粒→ゴルジ", "顆粒→分子層", "平行線維", "分子層→プルキンエ", "ゴルジ→顆粒", "プルキンエ→小脳核", "プルキンエ→小脳核の抑制"}
# 値（cb27 の組）
P = dict(w_io=0.6, w_io_cv=0.2, dcn_hz=120.0, golgi_hz=9.0, golgi_mf=8, grgo_n=400, grgo_div=36.0, gogr_n=6, gogr_w=0.1,
         win=(9, 23), pf_fast_tau=3.0, pf_per_pc=13900.0, mli_hz=10.0, pfmli_n=100, pfmli_div=10.0, pf_max=2.5, pc_alone_hz=40.0,
         mlipc_x=0.7, cyc=10, pf_x=1.9, ecb=0.42, ecb_tau=3.0, ecb_n=1, e3_nmda=0.35, e3_golgi_ahp_tau=75.0,
         dcn_inh_hz=19.0, io_ahp=12.0, io_ahp_tau=83.0, pcn_U=0.289, pcn_f=0.576, pcn_tf=35.0, pcn_ts=9000.0, nuc_nmda_q=3.2, nuc_nmda_tau=30.0, nuc_mg=1.0)   # 版117h
PARTS = {"顆粒": dict(tm=2.0, th=42.1, reset=42.1 - 23.4, r=2, erev=78.6),
         "ゴルジ": dict(tm=12.2, th=25.0, reset=0.0, r=3, erev=80.0),
         "分子層": dict(tm=8.7, th=10.9, reset=10.9 - 16.7, r=3, erev=50.6),
         "プルキンエ": dict(tm=60.0, th=25.1, reset=25.1 - 12.2, r=3, erev=70.0),
         # 版117h（30 §2）。v は撃つ間の谷（小脳核 −60mV）・静止（下オリーブ −54.5mV）からの mV
         #   小脳核【マウス 33〜34℃】Najac & Raman 2015：119MΩ × 34pF ⇒ 4.0ms・最大 415Hz ⇒ 不応 2周 ／【ラット 33〜35℃】Tadayonnejad 2010：閾値 −48・谷 −60mV
         #   小脳核の抑制【マウス】Najac & Raman 2015：1.3GΩ × 6.4pF ⇒ 8.3ms・最大 72Hz ⇒ 13周【計算】・閾値は小脳核と同じ【C】
         #   下オリーブ【マカク】Turecek 2016 膜 10.0ms ／【マウス】Loyola 2023 静止 −54.5mV ／【ラット】Mathy 2009 後脱分極 最大 10ms ⇒ 10周 ／ 閾値 16mV【C、ノブ】
         "小脳核": dict(tm=4.0, th=12.0, reset=0.0, r=2, erev=60.0),
         "小脳核の抑制": dict(tm=8.3, th=12.0, reset=0.0, r=13, erev=60.0),
         "下オリーブ": dict(tm=10.0, th=16.0, reset=0.0, r=10, erev=54.5)}
TAU_SYN = {"苔状線維": [(0.43, 0.914 * 0.94), (4.38, 0.086 * 0.94), (12.1, 0.06)], "橋核→ゴルジ": [(0.6, 0.79), (4.4, 0.21)],
           "顆粒→ゴルジ": [(1.3, 1.0)], "顆粒→分子層": [(0.7, 1.0)], "平行線維": [(11.1, 1.0)], "登上線維": [(4.5, 1.0)],
           "分子層→プルキンエ": [(1.9, 1.0)], "ゴルジ→顆粒": [(15.6, 1.0)],
           # 版117h（30 §2）：登上線維の側枝 → 小脳核 0.9ms【マウス 33〜34℃】Najac & Raman 2017（苔状線維の側枝も同じ受け手の AMPA として【見】）
           #   プルキンエ → 小脳核 2.0ms・→ 小脳核の抑制 29ms（−50mV）【マウス】Najac & Raman 2015 ／ 小脳核の抑制 → 下オリーブ 68ms（10Hz 以上の放出の減り）【ラット】Best & Regehr 2009
           #   赤核 → 下オリーブ 2ms【C、哺乳類にも値なし】
           "橋核→小脳核": [(0.9, 1.0)], "橋核→小脳核の抑制": [(0.9, 1.0)], "下オリーブ→小脳核": [(0.9, 1.0)], "下オリーブ→小脳核の抑制": [(0.9, 1.0)],
           "プルキンエ→小脳核": [(2.0, 1.0)], "プルキンエ→小脳核の抑制": [(29.0, 1.0)], "小脳核の抑制→下オリーブ": [(68.0, 1.0)],
           "赤核→下オリーブ": [(2.0, 1.0)]}
GO_CAL = {75.0: (3.25, 13.682), 40.0: (3.94, 18.018), 20.0: (3.38, 49.424)}   # calib_golgi_e3（τa → σ mV・A）
IO_F, IO_AMP = 1.8, 3.0 / 1.12
FIRST_ONLY = True
import os as _os
COMPILE = _os.environ.get("ANAPLEX_CB_COMPILE", "1") != "0"   # 版117e：0 なら束ねずに回す（式は同じ。測り比べる用）


def _call(fn, *a):
    if COMPILE:
        from torch_group2 import _run
        return _run(fn, *a)
    return fn(*a)
_MF_LAG = [0.0819, 0.3333, 0.4582, 0.5639, 0.6488, 0.7229, 0.7970, 0.8704, 0.9393, 1.0]


# 版117d：周ごとの小さい命令を torch.compile で束ねる（網の _run と同じ形。式・くじの分布は同じ、くじは一様乱数1つで二項分布の累積を引く形 T._binom_core）
#   【測】arkhe 版117c：組 1歩 42.9ms（周 10 × 線 9本の短期の増減 約30命令・型ごとの膜 約40命令 ⇒ 1歩 数千命令）


def _line_core(w, v, ends):
    a = w * v
    cs = torch.cat([torch.zeros(1, dtype=torch.float64, device=a.device), a.double().cumsum(0)])
    starts = torch.cat([torch.zeros(1, dtype=ends.dtype, device=ends.device), ends[:-1]])
    return (cs[ends] - cs[starts]).to(a.dtype)


def _line_stp_core(w, v, ends, all_e, row, last, deplete, state, fac, dec_d, dec_f, tbl, Nt, t, u):
    m = v > 0
    r, dep, s0, fc, Pr0, P, Nn, cn = T._rel_pre(all_e, row, last, deplete, state, fac, dec_d, dec_f, tbl, Nt, t)
    cnt = T._binom_core(cn * m, P, u)
    out, st2, fc2 = T._rel_post(cnt, r, dep, s0, fc, Pr0, P, Nn, tbl)
    a = w * v * out
    cs = torch.cat([torch.zeros(1, dtype=torch.float64, device=a.device), a.double().cumsum(0)])
    starts = torch.cat([torch.zeros(1, dtype=ends.dtype, device=ends.device), ends[:-1]])
    kick = (cs[ends] - cs[starts]).to(a.dtype)
    return kick, torch.where(m, st2, state), torch.where(m, fc2, fac), torch.where(m, torch.full_like(last, t), last)


def _elem_core(v, refr, Gs, kicks, decs, avgs, inh, i0, erev, tm, th, reset, rr, dtc, sig, noise, ahp, ahp_d, go_ahp,
               Ns, n_kick, ndecs, navgs, zeta, mgw=None, ahc=None, ahc_d=1.0, ahc_add=0.0):
    """型3 の素子 1周（試し台 bench_cb --elem3 と同じ式）。Gs・kicks は (線, 成分) ごと
    版117h：mgw ＝ (a mM, δ, 基準の電位 mV, Mg mM) なら NMDA の Mg の外れを Woodhull の形で（小脳核）。None なら顆粒の形（Schwartz 2012）
            ahc ＝ 撃ったあとの過分極の電流（mV、下オリーブ）。撃つたびに ahc_add 足し ahc_d で減る"""
    ge = torch.zeros_like(v)
    gi = torch.zeros_like(v)
    G2 = []
    for G, k, d, a, ih in zip(Gs, kicks, decs, avgs, inh):
        g_ = G * d + k
        G2.append(g_)
        if ih:
            gi = gi + g_ * a
        else:
            ge = ge + g_ * a
    N2 = []
    if Ns is not None:
        nsum = torch.zeros_like(v)
        for x, d, av in zip(Ns, ndecs, navgs):
            x2 = x * d + n_kick
            N2.append(x2)
            nsum = nsum + x2 * av
        if mgw is None:
            mgv = v - erev
            a_ = 3.70 * torch.exp(0.34 * zeta * mgv); b_ = 0.033 * torch.exp(-0.47 * zeta * mgv); c_ = 1.5 * torch.exp(-0.34 * zeta * mgv)
            ge = ge + nsum * (a_ + b_) / (a_ + b_ + c_)
        else:
            kd = mgw[0] * torch.exp(mgw[1] * zeta * (v - mgw[2]))
            ge = ge + nsum / (1.0 + mgw[3] / kd)
    if ahp is not None:
        gi = gi + ahp
    gt = 1.0 + ge + gi
    vinf = (erev * ge + i0 - (ahc if ahc is not None else 0.0)) / gt
    e = torch.exp(-dtc * gt / tm)
    v2 = vinf + (v - vinf) * e
    if noise is not None:
        v2 = v2 + sig * torch.sqrt(1 - e * e) * noise
    f = (v2 > th) & (refr >= rr)
    v2 = torch.where(f, torch.full_like(v2, reset), v2)
    refr2 = torch.where(f, torch.zeros_like(refr), refr + 1)
    ff = f.float()
    ahp2 = ahp * ahp_d + go_ahp * ff if ahp is not None else None
    ahc2 = ahc * ahc_d + ahc_add * ff if ahc is not None else None
    return v2, refr2, G2, ff, ahp2, N2, ahc2


def _segsum(v, ends):
    """受け手の順に並んだ線の値を受け手ごとに合計（累積和の差。網の torch_brain._segsum と同じ手。index_add の渋滞を避ける）"""
    cs = torch.cat([torch.zeros(1, dtype=torch.float64, device=v.device), v.double().cumsum(0)])
    starts = torch.cat([torch.zeros(1, dtype=ends.dtype, device=ends.device), ends[:-1]])
    return (cs[ends] - cs[starts]).to(v.dtype)


class _Line:
    """版117：線の足し込みは 全部の線で（撃っていない線は 0）。GPU を待つ所（nonzero・合計の確かめ）を作らない
    短期の増減は 撃った線だけ状態を進める（torch_area.STP.release_at と同じ式・くじ。触る線を 撃った線の印で選ぶ形にした）"""

    def __init__(self, name, src, tgt, n_tgt, w, inh=False, stp=None):
        self.name, self.src, self.tgt, self.n_tgt, self.w, self.inh, self.stp = name, src, tgt, n_tgt, w, inh, stp
        self.t = 0
        assert len(tgt) < 2 or bool((tgt[1:] >= tgt[:-1]).all()), f"{name}：線が受け手の順に並んでいない"
        self.ends = torch.searchsorted(tgt, torch.arange(n_tgt, device=tgt.device, dtype=tgt.dtype), right=True)
        self.all_e = torch.arange(len(src), device=src.device)
        self.sparse = False                                 # 版117f：CBSlice が 顆粒からの短期の増減ありの線に立てる

    def _release(self, m):
        st = self.stp
        r, dep, s0, fc, Pr0, P, Nn, cn = T._rel_pre(self.all_e, st.row, st.last, st.deplete, st.state, st.fac,
                                                    st.dec_d, st.dec_f, st.tbl, st.N, self.t)
        cnt = T.binom(cn * m, P, st.gen)
        out, st2, fc2 = T._rel_post(cnt, r, dep, s0, fc, Pr0, P, Nn, st.tbl)
        st.state = torch.where(m, st2, st.state)
        st.fac = torch.where(m, fc2, st.fac)
        st.last = torch.where(m, torch.full_like(st.last, self.t), st.last)
        return out

    def drive(self, fired_src):
        v = fired_src[self.src]
        if self.sparse:                                    # 版117f：撃った送り手の線だけ（平行線維 44.5万本・顆粒 → ゴルジ）
            e = torch.nonzero(v > 0).squeeze(1)             # 1周に 1回 GPU を待つ（撃った顆粒は 1周に 百体ほど）
            out = torch.zeros(self.n_tgt, device=v.device)
            if len(e):
                out.index_add_(0, self.tgt[e], self.w[e] * v[e] * self.stp.release_at(e, self.t))
            self.t += 1
            return out
        if self.stp is None:
            out = _call(_line_core, self.w, v, self.ends)
        else:
            st = self.stp
            u = torch.rand(len(v), device=v.device, generator=st.gen)
            out, st.state, st.fac, st.last = _call(_line_stp_core, self.w, v, self.ends, self.all_e, st.row, st.last, st.deplete,
                                                  st.state, st.fac, st.dec_d, st.dec_f, st.tbl, st.N, self.t, u)
        self.t += 1
        return out


class CBSlice:
    def __init__(self, N, dev, seed=0, stp_path="synapse_model_human.json"):
        """N：体数（顆粒・ゴルジ・分子層・プルキンエ・小脳核・小脳核の抑制・下オリーブ・橋核・赤核）"""
        self.N, self.dev = dict(N), dev
        g = torch.Generator().manual_seed(seed)
        self.gd = torch.Generator(device=dev).manual_seed(seed + 1)
        R = P["cyc"]; self.R = R; DTC = DT / R; self.DTC = DTC

        def ln_cv(n, mean, cv):
            s2 = math.log(1 + cv * cv)
            return torch.exp(math.log(mean) - s2 / 2 + math.sqrt(s2) * torch.randn(n, generator=g))

        def ln_w(n, med=0.46 / 1.12, mean=1.0, lo=0.1 / 1.12, hi=6.0 / 1.12):
            sig = math.sqrt(2.0 * math.log(mean / med))
            w = torch.exp(math.log(med) + sig * torch.randn(n, generator=g))
            for _ in range(64):
                bad = (w < lo) | (w > hi)
                if not bad.any():
                    break
                w[bad] = torch.exp(math.log(med) + sig * torch.randn(int(bad.sum()), generator=g))
            return w.clamp(lo, hi)

        def pick(ns, nt, k):
            k = min(k, ns)
            src = torch.stack([torch.randperm(ns, generator=g)[:k].clone() for _ in range(nt)]).reshape(-1)
            return src, torch.arange(nt).repeat_interleave(k)

        def stp(n):
            z = torch.zeros(n, dtype=torch.bool, device=dev)
            return T.STP(n, z, z, stp_path, dev, self.gd)

        mv = lambda s, t: (s.to(dev), t.to(dev))
        L = []
        s, t = pick(N["橋核"], N["顆粒"], K_MF)
        L.append(_Line("苔状線維", *mv(s, t), N["顆粒"], ln_cv(len(s), TH / 3.5, 0.24).to(dev)))
        s, t = pick(N["橋核"], N["ゴルジ"], min(P["golgi_mf"], N["橋核"]))
        L.append(_Line("橋核→ゴルジ", *mv(s, t), N["ゴルジ"], ln_cv(len(s), TH / 4.0, 0.26).to(dev), stp=stp(len(s))))
        s, t = pick(N["顆粒"], N["ゴルジ"], P["grgo_n"])
        L.append(_Line("顆粒→ゴルジ", *mv(s, t), N["ゴルジ"], ln_cv(len(s), TH / P["grgo_div"], 0.6).to(dev), stp=stp(len(s))))
        s, t = pick(N["顆粒"], N["分子層"], P["pfmli_n"])
        L.append(_Line("顆粒→分子層", *mv(s, t), N["分子層"], ln_cv(len(s), TH / P["pfmli_div"], 0.5).to(dev)))
        gm = torch.rand((N["プルキンエ"], N["顆粒"]), generator=g) < P["pf_per_pc"] / N["顆粒"]
        t_pf, s_pf = torch.nonzero(gm, as_tuple=True)
        w = ln_cv(len(s_pf), TH / 150.0, 0.85) * (torch.rand(len(s_pf), generator=g) < 0.15).float()
        self.PF = _Line("平行線維", *mv(s_pf, t_pf), N["プルキンエ"], w.to(dev), stp=stp(len(s_pf)))
        L.append(self.PF)
        s, t = pick(N["下オリーブ"], N["プルキンエ"], 1)
        self.CF = _Line("登上線維", *mv(s, t), N["プルキンエ"], torch.full((len(s),), 2.0 * TH, device=dev), stp=stp(len(s)))
        L.append(self.CF)
        for nm in ("小脳核", "小脳核の抑制"):
            s, t = pick(N["橋核"], N[nm], K_NUC)
            L.append(_Line(f"橋核→{nm}", *mv(s, t), N[nm], ln_w(len(s)).to(dev), stp=stp(len(s))))
            s, t = pick(N["下オリーブ"], N[nm], K_NUC)
            L.append(_Line(f"下オリーブ→{nm}", *mv(s, t), N[nm], ln_w(len(s)).to(dev), stp=stp(len(s))))
        s, t = pick(N["赤核"], N["下オリーブ"], K_NUC)
        L.append(_Line("赤核→下オリーブ", *mv(s, t), N["下オリーブ"], ln_cv(len(s), P["w_io"] / 1.12, P["w_io_cv"]).to(dev)))
        for nm, (a, b) in {"プルキンエ→小脳核": ("プルキンエ", "小脳核"), "プルキンエ→小脳核の抑制": ("プルキンエ", "小脳核の抑制"),
                           "分子層→プルキンエ": ("分子層", "プルキンエ"), "小脳核の抑制→下オリーブ": ("小脳核の抑制", "下オリーブ"),
                           "ゴルジ→顆粒": ("ゴルジ", "顆粒")}.items():
            k, wi = K_NUC, W_INH_BU
            if nm == "ゴルジ→顆粒":
                k, wi = P["gogr_n"], P["gogr_w"]
            if nm == "分子層→プルキンエ":
                wi = W_INH_BU * P["mlipc_x"]
            s, t = pick(N[a], N[b], k)
            L.append(_Line(nm, *mv(s, t), N[b], torch.full((len(s),), wi, device=dev), inh=True))
        self.L = L
        for l_ in L:                                        # 版117f【測】prof_cb117：組 1歩 106ms のうち 短期の増減ありの線（全部の線で くじ）106ms
            if l_.stp is not None and l_.name in ("平行線維", "顆粒→ゴルジ"):
                l_.sparse = True
        self.SRC_OF = {ln.name: ln.name.split("→")[0] for ln in L}
        self.SRC_OF.update({"苔状線維": "橋核", "平行線維": "顆粒", "登上線維": "下オリーブ"})
        self.TGT_OF = {ln.name: (ln.name.split("→")[1] if "→" in ln.name else None) for ln in L}
        self.TGT_OF.update({"苔状線維": "顆粒", "平行線維": "プルキンエ", "登上線維": "プルキンエ"})
        # ⟲ 版117〜117g：小脳核・小脳核の抑制・下オリーブは 1歩の形の体（self.dec・self.i0）。版117h で型3 に
        # 型3 の部品
        self.E3_IN = [l for l in L if self.TGT_OF[l.name] in GROUP]
        self.E3_EXT = [l for l in self.E3_IN if l.name not in INNER]
        self.E3_CONV, self.E3_DEC, self.E3_AVG = {}, {}, {}

        def _peak_mv(p, comps, g_unit=1e-4):
            G = [g_unit * fr for _, fr in comps]; v = 0.0; pk = 0.0
            for _ in range(int(200.0 / DTC)):
                ge = sum(Gk * ts / DTC * (1.0 - math.exp(-DTC / ts)) for Gk, (ts, _) in zip(G, comps))
                gt = 1.0 + ge; vi = p["erev"] * ge / gt
                v = vi + (v - vi) * math.exp(-DTC * gt / p["tm"])
                pk = max(pk, v)
                G = [Gk * math.exp(-DTC / ts) for Gk, (ts, _) in zip(G, comps)]
            return pk / g_unit

        for l in self.E3_IN:
            p = PARTS[self.TGT_OF[l.name]]; comps = TAU_SYN[l.name]
            for k, (ts, fr) in enumerate(comps):
                self.E3_DEC[(l.name, k)] = math.exp(-DTC / ts)
                self.E3_AVG[(l.name, k)] = fr * ts / DTC * (1.0 - math.exp(-DTC / ts))
            self.E3_CONV[l.name] = (DT / sum(fr * ts for ts, fr in comps)) if l.inh else (p["th"] / TH / _peak_mv(p, comps))
        self.E3_KEYS = {nm: [(l.name, k) for l in self.E3_IN if self.TGT_OF[l.name] == nm for k in range(len(TAU_SYN[l.name]))] for nm in GROUP}
        self.INH_OF = {l.name: l.inh for l in self.L}
        self.AHP_D = math.exp(-DTC / P["e3_golgi_ahp_tau"])
        sig, self.GO_AHP = GO_CAL[float(P["e3_golgi_ahp_tau"])]
        self.SIG = {nm: 0.0 for nm in GROUP}; self.SIG["ゴルジ"] = sig

        def _rate(nm, i0v, ahp=0.0, n_ms=4000.0):
            p = PARTS[nm]; v = 0.0; a = 0.0; last = -10 ** 9; n = 0; nst = int(n_ms / DTC)
            for k in range(nst):
                gt = 1.0 + a; vi = i0v / gt
                v = vi + (v - vi) * math.exp(-DTC * gt / p["tm"])
                a *= self.AHP_D
                if v > p["th"] and k - last >= p["r"]:
                    v = p["reset"]; last = k; n += 1; a += ahp
            return n * 1000.0 / (nst * DTC)

        def _rate_v(nm, i0v, ahp, sg, n=200, n_ms=3000.0):
            p = PARTS[nm]; v = torch.zeros(n); a = torch.zeros(n); age = torch.full((n,), 99, dtype=torch.long); cnt = 0.0
            gen = torch.Generator().manual_seed(1); nst = int(n_ms / DTC)
            for k in range(nst):
                gt = 1.0 + a; vi = i0v / gt; e = torch.exp(-DTC * gt / p["tm"])
                v = vi + (v - vi) * e + sg * torch.sqrt(1 - e * e) * torch.randn(n, generator=gen)
                a = a * self.AHP_D; age += 1
                f = (v > p["th"]) & (age >= p["r"])
                v = torch.where(f, torch.full_like(v, p["reset"]), v); a = a + ahp * f.float(); age = torch.where(f, torch.zeros_like(age), age)
                if k * DTC >= 500.0:
                    cnt += float(f.sum())
            return cnt * 1000.0 / (n * (n_ms - 500.0))

        def _i0_for(nm, hz, ah):
            if self.SIG[nm] > 0:
                lo_, hi_ = 0.0, PARTS[nm]["th"] * 20.0
                for _ in range(18):
                    mid = 0.5 * (lo_ + hi_)
                    lo_, hi_ = (mid, hi_) if _rate_v(nm, mid, ah, self.SIG[nm]) < hz else (lo_, mid)
                return 0.5 * (lo_ + hi_)
            lo_, hi_ = PARTS[nm]["th"] * 0.5, PARTS[nm]["th"] * 200.0
            for _ in range(50):
                mid = 0.5 * (lo_ + hi_)
                lo_, hi_ = (mid, hi_) if _rate(nm, mid, ah) < hz else (lo_, mid)
            return 0.5 * (lo_ + hi_)

        self.E3_I0 = {nm: 0.0 for nm in GROUP}
        for nm, hz in (("プルキンエ", P["pc_alone_hz"]), ("分子層", P["mli_hz"]), ("ゴルジ", P["golgi_hz"]),
                       ("小脳核", P["dcn_hz"]), ("小脳核の抑制", P["dcn_inh_hz"])):   # 版117h：核も入力なしの率から
            self.E3_I0[nm] = _i0_for(nm, hz, self.GO_AHP if nm == "ゴルジ" else 0.0)
        # 苔状線維 → 顆粒 の NMDA（Schwartz 2012、試し台と同じ）
        nd = [(8.10, 0.6412), (37.0, 0.3588)]
        self._zeta = 2 * 96485.0 / (8.314 * (273.15 + 33.0)) / 1000.0
        qa = sum(fr * ts for ts, fr in TAU_SYN["苔状線維"]); qn1 = sum(d * tdd for tdd, d in nd) * float(self._mg(torch.tensor(-82.0)))
        self.N_AMP = P["e3_nmda"] / (1.0 - P["e3_nmda"]) * qa / qn1 * self.E3_CONV["苔状線維"]
        self.N_DEC = [math.exp(-DTC / tdd) for tdd, _ in nd]
        self.N_AVG = [d * tdd / DTC * (1.0 - math.exp(-DTC / tdd)) for tdd, d in nd]
        # 版117h：小脳核・小脳核の抑制 の NMDA（Anchisi 2001：−60mV・Mg 1mM・Mg の外れ a 5.3mM δ 0.69 ／ 減り 30ms Najac & Raman 2017）
        #   大きさは 電荷の比で：100ms の電荷 NMDA 11.2pC ⇔ AMPA 3.5pC（Anchisi の例の1体）⇒ 3.2【見】。平均から（山 83% × 重みつき減り 55ms ÷ AMPA の減り 7.1ms）なら 6.4【計算・立ち上がりを無視】
        #   ⚠️ 山の比 83% を そのまま使うと 室温の AMPA（7.1ms）と 体温の AMPA（0.9ms）の違いで 電荷 28倍 になる（容器で 小脳核 312Hz）⇒ 電荷の比に
        self.MGW = (5.3, 0.69, 60.0, P["nuc_mg"])          # 基準の電位：撃つ間の谷 −60mV を 0 とした v から 絶対の電位へ
        _ub = 1.0 / (1.0 + P["nuc_mg"] / (5.3 * math.exp(0.69 * self._zeta * (-60.0))))
        self.NUC_NAMP = P["nuc_nmda_q"] * sum(fr * ts for ts, fr in TAU_SYN["橋核→小脳核"]) / P["nuc_nmda_tau"] / _ub
        self.NUC_NDEC = [math.exp(-DTC / P["nuc_nmda_tau"])]
        self.NUC_NAVG = [P["nuc_nmda_tau"] / DTC * (1.0 - math.exp(-DTC / P["nuc_nmda_tau"]))]
        self.IO_AHC_D = math.exp(-DTC / P["io_ahp_tau"])
        # 状態
        z = lambda nm: torch.zeros(N[nm], device=dev)
        self.e3_v = {nm: z(nm) for nm in GROUP}
        self.e3_G = {(l.name, k): torch.zeros(l.n_tgt, device=dev) for l in self.E3_IN for k in range(len(TAU_SYN[l.name]))}
        self.e3_prev = {nm: z(nm) for nm in GROUP}
        self.e3_N = [z("顆粒") for _ in nd]
        self.e3_ahp = z("ゴルジ")
        self.refr = {nm: torch.full((N[nm],), 99, dtype=torch.long, device=dev) for nm in GROUP}
        self.e3_ND = {nm: [z(nm)] for nm in ("小脳核", "小脳核の抑制")}   # 版117h
        self.io_ahc = z("下オリーブ")
        self.io_ph = torch.zeros((), dtype=torch.float64, device=dev)
        # 版117i：登上線維のはじけ【ラット P18〜25・34℃】Mathy 2009（doi 10.1016/j.neuron.2009.03.023、PMC の本文）
        #   下オリーブ1発 ⇒ 軸索に はじけ。揺れの中で 0〜3発（平均 2.40）・揺れなしで 2.07（CV 0.17）・数は揺れの位相で変わる（図4B は未読）
        #   最初の間 2発 3.98ms・3発 3.53ms ／ 生体の2つ目の間 4.17ms ⇒ 2発：+4周 ／ 3発：+3・+7周【計算、1周 1.067ms で丸め】
        #   数と位相の形【C】：揺れの sin が +1/3 より上で 3発・−1/3 より下で 1発・間で 2発（山で多い向きは 著者の「位相の合う入力を強める」から【見】）
        #   1歩の終わりを越える分は 次の歩へ持ち越す
        self.io_carry = torch.zeros(N["下オリーブ"], dtype=torch.long, device=dev)
        # 版117i：プルキンエ → 小脳核の短期の減り【マウス P13〜15・31℃】Telgkamp & Raman 2002（doi 10.1523/JNEUROSCI.22-19-08447.2002）
        #   1秒の列の終わり 10Hz 60%・50Hz 42%・100Hz 31% が残る・戻り 速い 20〜50ms・遅い 約8〜10秒
        #   ⇒ 2つの溜まり（速く戻る 35ms・遅く戻る 9秒）の使い切りの形で 使う割合 U 0.289・速い溜まり 57.6%【計算：3点に合わせた、予測 59.9・42.2・30.9%】
        #   体ごと（送り手のプルキンエごと）・最初の1発は重さのまま
        self.pcn_xf = torch.ones(N["プルキンエ"], device=dev); self.pcn_xs = torch.ones(N["プルキンエ"], device=dev)
        self.PCN_DF, self.PCN_DS = math.exp(-DTC / P["pcn_tf"]), math.exp(-DTC / P["pcn_ts"])
        self.IO_DPH = 2 * math.pi * IO_F * DTC / 1000.0
        self.bits_prev = {nm: torch.zeros(N[nm], dtype=torch.int32, device=dev) for nm in ("下オリーブ", "小脳核の抑制")}
        # ⟲ 版117〜117g：self.carry（1歩の形の体の膜）
        self.fired = {nm: z(nm) for nm in CELLS + SRC}
        self.step_n = 0
        # 平行線維の学び（試し台と同じ）
        self.WIN_LO, self.WIN_HI = P["win"]
        self.gr_cnt_hist = torch.zeros((self.WIN_HI + 1, N["顆粒"]), dtype=torch.int16, device=dev)
        self.gr_hist = torch.zeros(N["顆粒"], dtype=torch.long, device=dev)
        self.WIN_MASK = ((1 << (self.WIN_HI - self.WIN_LO + 1)) - 1) << self.WIN_LO
        self.cf_age = torch.full((N["プルキンエ"],), 10 ** 6, dtype=torch.long, device=dev)
        self.PF.w = self.PF.w * P["pf_x"]
        self.PF_W0 = self.PF.w.clone()
        self.pf_u = torch.zeros_like(self.PF.w)
        self.pf_e = torch.zeros_like(self.PF.w)
        self.ECB_LN = math.log(1.0 - P["ecb"])
        self.ECB_D = math.exp(-DT / (P["ecb_tau"] * 1000.0))
        self.PF_FD = math.exp(-DT / (P["pf_fast_tau"] * 1000.0))

    def _mg(self, v_abs, mg=1.5, c1=3.70, c2=0.033, db=0.34, dp=0.47):
        a_ = c1 * torch.exp(db * self._zeta * v_abs); b_ = c2 * torch.exp(-dp * self._zeta * v_abs); c_ = mg * torch.exp(-db * self._zeta * v_abs)
        return (a_ + b_) / (a_ + b_ + c_)

    @torch.no_grad()
    def step(self, pn, rn, learn=True):
        """pn・rn：橋核・赤核の 1歩前の 撃った周の印（int32、ビット c ＝ c 周目に撃った）。返す：この歩に撃った数（体ごと、CELLS）"""
        pn, rn = pn.to(torch.int32), rn.to(torch.int32)
        if FIRST_ONLY:                                      # 撃った最初の周だけ
            pn, rn = pn & (-pn), rn & (-rn)
        bits = {"橋核": pn, "赤核": rn}
        # 版117h：下オリーブ・小脳核の抑制（脳幹 ⇄ 小脳の線の送り手）は 1歩前に撃った周の印（橋核と同じく 1歩遅れの同じ周）
        #   ⟲ 版117c〜117g：下オリーブは 1歩の形の体で 1周目に届く【C】
        bits["下オリーブ"], bits["小脳核の抑制"] = self.bits_prev["下オリーブ"], self.bits_prev["小脳核の抑制"]
        N, dev, R = self.N, self.dev, self.R
        fired = self.fired
        self.fired_prev = {k: v for k, v in fired.items()}      # 学び（網の _BUSyn.learn）の送り手：1歩前の発火
        fired["橋核"], fired["赤核"] = (pn != 0).float(), (rn != 0).float()   # 1歩の形の線（→ 小脳核・下オリーブ）へは 撃ったか
        self.fired_prev["橋核"], self.fired_prev["赤核"] = fired["橋核"], fired["赤核"]
        new = {}
        nbits = {nm: torch.zeros(N[nm], dtype=torch.int32, device=dev) for nm in self.bits_prev}
        # 小脳の皮質（型3・周）
        spk = {nm: torch.zeros(N[nm], device=dev) for nm in GROUP}
        e3_G, e3_v = self.e3_G, self.e3_v
        zero = {nm: torch.zeros(N[nm], device=dev) for nm in GROUP}
        io_ax = torch.zeros(N["下オリーブ"], dtype=torch.long, device=dev)
        for c in range(R):
            kick = {}
            pc_s = self.e3_prev["プルキンエ"]
            pcn_fac = P["pcn_f"] * self.pcn_xf + (1.0 - P["pcn_f"]) * self.pcn_xs     # 版117i：プルキンエ → 核 の減り（最初の1発 ＝ 1）
            for l in self.E3_IN:
                sp = self.SRC_OF[l.name]
                if l.name in ("プルキンエ→小脳核", "プルキンエ→小脳核の抑制"):
                    src = pc_s * pcn_fac
                elif l.name in INNER:
                    src = self.e3_prev[sp]
                else:
                    src = torch.bitwise_and(torch.bitwise_right_shift(bits[sp], c), 1).float()   # 撃った周と同じ周に（1歩遅れ）
                t_keep = l.t
                kick[l.name] = l.drive(src)
                l.t = t_keep
            self.pcn_xf = 1.0 - (1.0 - self.pcn_xf * (1.0 - P["pcn_U"] * pc_s)) * self.PCN_DF
            self.pcn_xs = 1.0 - (1.0 - self.pcn_xs * (1.0 - P["pcn_U"] * pc_s)) * self.PCN_DS
            for nm in GROUP:
                p = PARTS[nm]
                keys = self.E3_KEYS[nm]
                Gs = [e3_G[k] for k in keys]
                ks = [kick[k[0]] * self.E3_CONV[k[0]] for k in keys]
                is_gr, is_go, is_io = nm == "顆粒", nm == "ゴルジ", nm == "下オリーブ"
                is_nuc = nm in self.e3_ND
                noise = torch.randn(N[nm], generator=self.gd, device=dev) if self.SIG[nm] > 0 else None
                i0 = self.E3_I0[nm]
                if is_io:                                   # 下オリーブの揺れ ±3mV・1.8Hz（電流で。膜 10ms では 1.8Hz の減りは 0.6%【計算】）
                    io_sv = torch.sin(self.io_ph).float()
                    i0 = (IO_AMP * 1.12) * io_sv                    # 版117h：位相は GPU の上で進める（周ごとに CPU から写すと GPU を待つ）
                    self.io_ph = torch.remainder(self.io_ph + self.IO_DPH, 2 * math.pi)
                if is_gr:
                    nst, nk, nd_, na_, mgw = self.e3_N, kick["苔状線維"] * self.N_AMP, self.N_DEC, self.N_AVG, None
                elif is_nuc:
                    nk = sum(kick[f"{s_}→{nm}"] * self.E3_CONV[f"{s_}→{nm}"] for s_ in ("橋核", "下オリーブ")) * self.NUC_NAMP
                    nst, nd_, na_, mgw = self.e3_ND[nm], self.NUC_NDEC, self.NUC_NAVG, self.MGW
                else:
                    nst, nk, nd_, na_, mgw = None, zero[nm], self.N_DEC, self.N_AVG, None
                v2, r2, G2, ff, ahp2, N2, ahc2 = _call(
                    _elem_core, e3_v[nm], self.refr[nm], Gs, ks, [self.E3_DEC[k] for k in keys], [self.E3_AVG[k] for k in keys],
                    [self.INH_OF[k[0]] for k in keys], i0, p["erev"], p["tm"], p["th"], p["reset"], p["r"], self.DTC,
                    self.SIG[nm], noise, self.e3_ahp if is_go else None, self.AHP_D, self.GO_AHP,
                    nst, nk, nd_, na_, self._zeta, mgw, self.io_ahc if is_io else None, self.IO_AHC_D, P["io_ahp"])
                e3_v[nm], self.refr[nm] = v2, r2
                for k, g_ in zip(keys, G2):
                    e3_G[k] = g_
                if is_go:
                    self.e3_ahp = ahp2
                if is_gr:
                    self.e3_N = list(N2)
                if is_nuc:
                    self.e3_ND[nm] = list(N2)
                if is_io:
                    self.io_ahc = ahc2
                if is_io:                                   # 版117i：登上線維のはじけ（上の作りの注）
                    fl = ff.long(); m3 = (io_sv > 1.0 / 3.0).long(); m2 = (io_sv >= -1.0 / 3.0).long() - m3
                    io_ax = io_ax | (fl << c) | ((fl * m2) << (c + 4)) | ((fl * m3) << (c + 3)) | ((fl * m3) << (c + 7))
                elif nm in nbits:
                    nbits[nm] = nbits[nm] | (ff.to(torch.int32) << c)
                spk[nm] += ff
                self.e3_prev[nm] = ff
        for l in self.E3_IN:
            l.t += 1
        for nm in GROUP:
            new[nm] = spk[nm]
        nbits["下オリーブ"] = ((io_ax | self.io_carry) & 1023).to(torch.int32)   # 版117i：はじけの 1歩を越えた分は次の歩へ
        self.io_carry = io_ax >> 10
        self.bits_prev = nbits
        if learn:                                           # 平行線維 → プルキンエ（試し台と同じ。1歩前の顆粒・下オリーブ）
            pf_now = fired["顆粒"] > 0
            cf_now = torch.zeros(N["プルキンエ"], dtype=torch.bool, device=dev)
            cf_now[self.CF.tgt] = fired["下オリーブ"][self.CF.src] > 0
            self.gr_hist = ((self.gr_hist << 1) | pf_now.long()) & ((1 << 62) - 1)
            self.cf_age = torch.where(cf_now, torch.zeros_like(self.cf_age), self.cf_age + 1)
            PF = self.PF
            ltd = cf_now[PF.tgt] & ((self.gr_hist[PF.src] & self.WIN_MASK) != 0)
            ltp = pf_now[PF.src] & (self.cf_age[PF.tgt] > PF_WIN)
            _ltp_g = (1.0 - torch.exp(self.pf_u) / P["pf_max"]).clamp(min=0.0)
            self.pf_u = (self.pf_u + LN_LTD * ltd.float() + LN_LTP * ltp.float() * _ltp_g) * self.PF_FD
            pf_l = self.PF_W0 * torch.exp(self.pf_u)
            self.gr_cnt_hist = torch.roll(self.gr_cnt_hist, 1, 0); self.gr_cnt_hist[0] = fired["顆粒"].to(torch.int16)
            g_cnt = self.gr_cnt_hist[self.WIN_LO:self.WIN_HI + 1].sum(0)
            ecb_hit = cf_now[PF.tgt] & (g_cnt[PF.src] >= P["ecb_n"])
            self.pf_e = (self.pf_e + self.ECB_LN * ecb_hit.float()) * self.ECB_D
            PF.w = pf_l * torch.exp(self.pf_e)
        for nm in CELLS:
            fired[nm] = new[nm]
        self.step_n += 1
        return new
