"""切片の試し台（段2、36_仕組みの棚卸し）【み】11-28 05:55「組織になると撃ち方が変わるんじゃないの？」・07:07「まぁやってみて」

皮質の領野1つ（既定 前頭前野：表現 318・ext 661・抑制の体 61）を、網と同じ作りで1つだけ回す。
  繋がり：torch_area.Area をそのまま組む（相手 9,100・抑制の相手は切片の見方 23%・表現 → 表現 rr 15.8%・抑制の体の興奮の相手 180）
  重さ：網と同じ（rr ＝ 人の1本の幅 ÷ 接触・時間細胞の遅れの体 → 表現 ＝ 人の幅 × 0.35 ÷ 接触・錐体 → 抑制の体 ＝ Wilbers の幅 ÷ 接触・抑制 4 × W_INH）
  版116：抑制の代わり 1,456本（抑制の行の遅れの体 → 表現の分母）・版116c：抑制の体へ切片の外の錐体の代わり 290本（× 0.35）
  1歩の中：10周。周で撃った表現・抑制の体は次の周から届く（版63）。持ち越し 15ms・6.8ms・不応期 3周。短期の増減（人の表）あり
入れないもの（網にはある）：学び・恒常性の倍率（1 のまま）・CL・下からの入口・誤差の体・ほかの領野
  ext の行（ほかの領野の表現）：くじで ext_hz（既定 3.3Hz【ヒト】Verma 2024）
型（--mode）
  net      網と同じ：自分の行の遅れの体は自分の発火の写し（写しの輪あり）
  poisson  切片の中は網と同じ・切片の外の遅れの体を、ばらばらのくじ（自分の行も ext_hz）に差し替え
  alone    切片の中の繋がり（rr・抑制の体 ⇄ 表現）を外し、外はくじ ＝ 組織なしの素子の集まり（段1 と同じ段）
⚠️ 測るためだけ。くじの入力は網に入れない（【み】10-16）
使い方：python3 bench_slice.py [歩 2000] [--mode net|poisson|alone] [--ext-hz 3.3] [--no-stp] [--area 前頭前野 318 661] [--seed 0]
         python3 bench_slice.py selftest
"""
import sys, os, math, time
import numpy as np
import torch

TREE = os.environ.get("ANAPLEX_TREE", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TREE)
import torch_area as T   # noqa: E402

torch.set_num_threads(max(1, os.cpu_count() or 1))
DEV = "cpu"
DT = T.DT_MS
RECUR = T.RECUR
REFR = 3
TH_REP = 16.0 / 1.12
INH_TH = T.INH_TH
W_INH = T.W_INH
W_INH_BU = W_INH * 4.0
TC_W_DIST = 14.3 / (134.0 / 3.3)
N_TC_INH = int(round(9100 * 0.16))
N_TC_EI = 470 - T.INH_N_EXC
VD_REP = math.exp(-DT / 15.0)
VD_INH = math.exp(-DT / 6.8)
W_MED, W_MEAN = 0.46 / 1.12, 1.0
W_LO, W_HI = 0.1 / 1.12, 6.0 / 1.12
C_EXC = 3.3
# 撃ったあとの撃ちやすさの倍率【ヒト】Kyzar 2024（kyzar_glm 模型 B・体ごとの中央、台帳_人の値）。速い群 皮質 5Hz 以上 163体 ／ 遅い群 5Hz 未満 637体
KERN_MS = [0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 21.0, 1e6]
KERN_FAST = [0.0, 0.01, 0.57, 0.69, 0.75, 0.84, 0.94, 1.0, 1.0]
KERN_SLOW = [0.0, 0.00, 0.72, 0.90, 0.97, 1.0, 1.0, 1.0, 1.0]
if "--w-allen" in sys.argv:          # 試しだけ：錐体 → 錐体の1組を Allen の人（1.3mM Ca・32°C、125組）平均 0.550・中央 0.382mV に（data/arkhe_synphys_amp_1130.txt）
    W_MED, W_MEAN = 0.382 / 1.12, 0.550 / 1.12

# ── 素子の型2（膜を周ごとに・撃ったら戻す・頭打ち・撃ったあとの抑え）11-28【み】00:54「先に素子の方がいいのなら」──
#   膜 v（静止からの mV ÷ 1.12、抑制の体は K_MV 単位）は周ごとに exp(−1.102 ×(1＋抑制)/τm) で減る（τm は今の持ち越しと同じ 15ms・6.8ms【ヒト】）
#     ⇒ 入力も撃ちも無ければ 1歩で 0.49倍 ＝ 今の持ち越しと同じ
#   入力：届いた周に 1本の高さ × (1 − v ÷ 逆転) を足す（逆転 ＝ 静止 −74mV から AMPA 0mV まで 74mV【ヒト】静止 −72〜−76mV・逆転 0mV）
#   抑制：今と同じ「漏れの何倍」（1本 0.02648）を、その歩のあいだ漏れに足す（E_GABA ≈ 静止【ヒト】Liu 2022 ⇒ 静止へ引く）
#   撃ったら v ＝ V_RESET。撃つたびに 速い抑え a_f・遅い抑え a_s を閾値に足し、τ で戻る（大きさ・長さは人の自然な状態の値が無い ⇒ ノブ）
#   不応期 R2 周
E_REV_MV = 74.0
NEURON2 = dict(r2=2, v_reset=0.0, af=0.0, tf=5.0, as_=0.0, ts=100.0,   # af・as_ は閾値に対する割合
               cond=0, tse=6.35, tsei=1.46, tsi=8.5, tsii=3.9)
# ── 型3（cond=1、届き方 cycle だけ）：興奮もコンダクタンス 11-30【み】00:45「すすめて」──
#   膜 v（静止からの mV）：τm dv/dt ＝ −v − Ge (v − 74) − Gi v（E_GABA ≈ 静止【ヒト】Liu 2022・逆転 74mV【ヒト】）
#   周ごとに Ge・Gi を一定として解く：v∞ ＝ 74 Ge ÷ (1＋Ge＋Gi)、v ← v∞ ＋ (v − v∞) exp(−dt (1＋Ge＋Gi) ÷ τm)
#   1発で Ge・Gi に山を足し、τ で減る【ヒト】錐体の EPSC 6.35ms（Yin 2018）・錐体 → 速い抑制 1.46ms（Molnár 2016）・
#     速い抑制 → 錐体 IPSC 8.5ms・速い抑制どうし 3.9ms（PMC3348166、てんかんの組織）
#   興奮の山の大きさ：静止から1本で人の EPSP の高さ（網の重さ × 1.12mV、抑制の体は K_MV の単位を mV へ）になるよう、
#     τm・τ から差の指数の山で割り戻す【計算】。抑制の山は今の 1本 4 × W_INH（漏れの何倍）をそのまま山に
#   閾値は mV：錐体 16mV（Hunt 2023）・抑制の体 20.9mV（Wilbers 2023）


def ln_w(n, gen):
    sig = math.sqrt(2.0 * math.log(W_MEAN / W_MED))
    w = torch.exp(math.log(W_MED) + sig * torch.randn(n, generator=gen))
    for _ in range(64):
        bad = (w < W_LO) | (w > W_HI)
        nb = int(bad.sum())
        if nb == 0:
            break
        w[bad] = torch.exp(math.log(W_MED) + sig * torch.randn(nb, generator=gen))
    return w.clamp_(W_LO, W_HI)


def inh_w(n, gen):
    z = torch.randn(n, generator=gen)
    return torch.exp(T.INH_W_MU + T.INH_W_SIG * z) * T.INH_W_MEAN


class Slice:
    def __init__(self, n_ch, n_ext, mode="net", ext_hz=3.3, stp=True, seed=0, n_partner=9100, ei_slice=0.0, neuron=None,
                 arrive="head", inh_local=False, inh_inh=0, tc_scale=1.0, density=None, n_inh=None):
        self.mode, self.ext_p = mode, ext_hz * DT / 1000.0
        # --ext-ln 平均Hz,σ（試しだけ）：ext の行（ほかの領野の表現）を行ごとに違う率で撃たせる。率は対数正規（平均・σ）、行ごとに固定
        #   【ヒト】記録された体は 中央 0.9〜1.9Hz・1Hz 未満 25〜54%・平均 2.1〜3.3Hz（Kyzar 2024、組み表_版116 §19）⇒ σ 1.15（平均 ÷ 中央 ≒ 1.9）
        #   代謝からの平均 約0.16Hz・1Hz を大きく越えにくい（Lennie 2003【ヒト・計算】）⇒ 平均を振る
        self.ext_pv = None
        if "--ext-ln" in sys.argv:
            m_, sg = (float(x) for x in sys.argv[sys.argv.index("--ext-ln") + 1].split(","))
            g0 = torch.Generator(); g0.manual_seed(seed + 991)
            hz = torch.exp(math.log(m_) - sg * sg / 2 + sg * torch.randn(n_ext, generator=g0)).clamp(max=200.0)
            self.ext_hz_rows = hz
            self.ext_pv = (hz * DT / 1000.0).clamp(max=1.0)
        g = torch.Generator(); g.manual_seed(seed + 7)
        self.gen = g
        rr_k = int(round(0.158 * (n_ch - 1)))
        stp_path = os.path.join(TREE, "synapse_model_human.json") if stp else None
        inh_frac = 0.16 if n_inh is None else n_inh / (n_ch + n_inh)          # --dens-inh N（試し）：切片の抑制の体の数
        a = T.Area(n_ch, prior=None, n_ext=n_ext, n_partner=n_partner, inh_frac=inh_frac, stp_path=stp_path,
                   spont_hz=0.0, dev=DEV, seed=seed, fire_th=TH_REP, contacts_exc=C_EXC,
                   inh_n_exc=T.INH_N_EXC, inh_slice=0.23, rr_k=rr_k, rr_seed=seed + 113000,
                   rr_w=lambda n_, g_: ln_w(n_, g_))
        self.a = a
        self.n_ch, self.n_ext, self.n_inh = n_ch, n_ext, a.n_inh
        self.n_src = a.n_src
        self.per = a.ch.n_cell + a.ch.n_ramp
        self.nc = a.ch.n_cell
        self.n_cells = a.ch.n_cells
        n_exc_rows = n_ch + n_ext
        src = a.e_src_sorted.long()
        recv = a.e_recv.long()
        e_inh = a.e_inh.clone()
        w = a.w.clone()
        is_rep_r = (recv >= n_ch) & (recv < 2 * n_ch)
        is_inh_r = (recv >= 2 * n_ch) & (recv < 2 * n_ch + a.n_inh)
        in_tc = src < self.n_cells
        row = torch.where(in_tc, src // self.per, src - self.n_cells)          # D ＝ 1
        cell = torch.where(in_tc, src % self.per, torch.full_like(src, -1))
        is_delay = in_tc & (cell < self.nc)
        is_ramp = in_tc & (cell >= self.nc)
        exc_row = row < n_exc_rows
        own_col = (~in_tc) & (row < n_ch)
        inh_col = (~in_tc) & (row >= n_exc_rows)
        # 重さ（網と同じ）
        m_ei = is_inh_r & ~e_inh                                    # 錐体 → 抑制の体：全部の興奮の相手（Group2 と同じ）
        w[m_ei] = inh_w(int(m_ei.sum()), g) / C_EXC
        m_tc = is_rep_r & is_delay & exc_row & ~e_inh               # 版116 B：遅れの体 → 表現
        w[m_tc] = ln_w(int(m_tc.sum()), g) * TC_W_DIST * tc_scale / C_EXC      # --tc-scale：0.35 のノブに掛ける（試し）
        # 調整する側（傾きの体の興奮の行）は撃たせない ⇒ 落とす。誤差の行も落とす
        keep = (is_rep_r | is_inh_r) & ~(is_ramp & exc_row)
        if mode == "alone":                                          # 切片の中の繋がりを外す（外の代わりだけ残す）
            keep &= ~(own_col | inh_col)
        # --ei-slice p：抑制の体の興奮の相手のうち round(p × 表現の数) 本を、自分の領野の表現の列（1歩前＋周の中）に差し替える
        #   網（torch_area）は抑制の体の興奮の相手を興奮の池（ほぼ時間細胞）から引く ⇒ 自分の切片の錐体は 平均 0.5本
        #   【ヒト】Allen synphys の局所 錐体 → 抑制 20〜23%（組み表_版112 §17）。試しのためだけ（網は変えない）
        self.ei_slice = ei_slice
        if ei_slice > 0 and mode != "alone":
            k_ei = int(round(ei_slice * n_ch))
            cand = is_inh_r & ~e_inh & is_delay & exc_row
            for r in range(2 * n_ch, 2 * n_ch + a.n_inh):
                idx = torch.nonzero(cand & (recv == r)).squeeze(1)
                kk = min(k_ei, len(idx))                 # 大きい切片では「切片 180」の中の時間細胞の辺が足りない ⇒ ある分だけ（⚠️ 割合は下がる）
                pick = idx[torch.randperm(len(idx), generator=g)[:kk]]
                src[pick] = a.ch.n_cells + torch.randperm(n_ch, generator=g)[:kk]
                self.ei_used = getattr(self, "ei_used", []) + [kk]
        amp = torch.where(e_inh, torch.full_like(w, 4.0), torch.full_like(w, C_EXC)) * w
        keep &= amp != 0
        self.k_idx = torch.nonzero(keep).squeeze(1)                  # 元の辺の番号（短期の増減の状態を引く）
        self.src, self.amp, self.e_inh = src[self.k_idx], amp[self.k_idx], e_inh[self.k_idx]
        r_ = recv[self.k_idx]
        self.rr = torch.where(r_ < 2 * n_ch, r_ - n_ch, r_ - 2 * n_ch + n_ch)   # 0..n_ch−1 表現・n_ch.. 抑制の体
        self.n_r = n_ch + a.n_inh
        self.stp = a.stp
        # 送り手ごとの辺の範囲（周の中で新しく撃った送り手の分を足す）
        o = torch.argsort(self.src, stable=True)
        self.src, self.amp, self.e_inh, self.rr, self.k_idx = self.src[o], self.amp[o], self.e_inh[o], self.rr[o], self.k_idx[o]
        n_send = self.n_cells + self.n_src
        self.start = torch.zeros(n_send + 1, dtype=torch.long)
        self.start[1:] = torch.bincount(self.src, minlength=n_send).cumsum(0)
        # 版116 C：表現 ← 抑制の行の遅れの体 1,456本 ／ 版116c：抑制の体 ← 興奮の行の遅れの体 290本
        k_ = torch.arange(self.nc)
        ih_rows = torch.arange(n_exc_rows, self.n_src)
        ih_cells = (ih_rows.unsqueeze(1) * self.per + k_).reshape(-1)
        ex_cells = (torch.arange(n_exc_rows).unsqueeze(1) * self.per + k_).reshape(-1)
        self.tci = ih_cells[torch.randint(0, len(ih_cells), (n_ch, N_TC_INH), generator=g)]
        self.eii = ex_cells[torch.randint(0, len(ex_cells), (a.n_inh, N_TC_EI), generator=g)]
        self.eiw = inh_w(a.n_inh * N_TC_EI, g).view(a.n_inh, N_TC_EI) * TC_W_DIST * tc_scale
        self.delay_mask = torch.zeros(self.n_cells, dtype=torch.bool)
        self.delay_mask[(torch.arange(self.n_src).unsqueeze(1) * self.per + k_).reshape(-1)] = True
        # 状態
        self.buf = torch.zeros(self.n_src)
        self.carry = torch.zeros(n_ch)
        self.carry_i = torch.zeros(a.n_inh)
        self.lf = torch.full((self.n_r,), -10 ** 6, dtype=torch.long)
        self.pc = 0
        self.t = 0
        self.nr = None if neuron is None else dict(NEURON2, **neuron)
        if self.nr is not None:
            th = torch.cat([torch.full((n_ch,), TH_REP), torch.full((a.n_inh,), INH_TH)])
            self.th = th
            self.erev = torch.cat([torch.full((n_ch,), E_REV_MV / 1.12), torch.full((a.n_inh,), E_REV_MV * T.K_MV)])
            self.tau = torch.cat([torch.full((n_ch,), 15.0), torch.full((a.n_inh,), 6.8)])
            self.v = torch.zeros(self.n_r)
            if self.nr["cond"]:
                def kappa(tm, tsyn):
                    t_ = tm * tsyn / (tm - tsyn) * math.log(tm / tsyn)
                    return tsyn / (tm - tsyn) * (math.exp(-t_ / tm) - math.exp(-t_ / tsyn))
                k_rep = kappa(15.0, self.nr["tse"]); k_inh = kappa(6.8, self.nr["tsei"])
                # 網の興奮の単位 → 山のコンダクタンス（漏れの何倍）
                self.conv_e = torch.cat([torch.full((n_ch,), 1.12 / (E_REV_MV * k_rep)),
                                         torch.full((a.n_inh,), 1.0 / T.K_MV / (E_REV_MV * k_inh))])
                cyc_ = DT / RECUR
                self.de = torch.cat([torch.full((n_ch,), math.exp(-cyc_ / self.nr["tse"])), torch.full((a.n_inh,), math.exp(-cyc_ / self.nr["tsei"]))])
                self.di = torch.cat([torch.full((n_ch,), math.exp(-cyc_ / self.nr["tsi"])), torch.full((a.n_inh,), math.exp(-cyc_ / self.nr["tsii"]))])
                self.Ge = torch.zeros(self.n_r); self.Gi = torch.zeros(self.n_r)
                # --th r,i（試しだけ）：表現・抑制の体の閾値 mV。同じ測り方の人の値：基電流 × 入力抵抗 錐体 L2/3 13.3（Berg 2021、283体）・
                #   PVALB 10.4（Lee・Dalley 2023、急性の切片 117体）。電位の差なら 32.4・30.1。網は 16（出どころ不明）・20.9（Wilbers 2023 の電位の差）
                th_r, th_i = (float(x) for x in sys.argv[sys.argv.index("--th") + 1].split(",")) if "--th" in sys.argv else (16.0, 20.9)
                self.th = torch.cat([torch.full((n_ch,), th_r), torch.full((a.n_inh,), th_i)])
                self.erev = torch.full((self.n_r,), E_REV_MV)
                # --reset-frac r,i（試しだけ）：撃ったあとの膜の戻り先を、閾値から「静止 → 閾値 の距離 × 割合」だけ下に
                #   【ヒト】錐体 L2/3：速い谷は閾値の 11.4mV 下 ＝ 距離の 0.35（0.29〜0.42、Berg 2021 の 283体）
                #   【ヒト】PVALB：速い谷は閾値の 23.4mV 下 ＝ 距離の 0.76（0.64〜0.89、Lee・Dalley 2023 の急性 117体）
                #   網・試し台の今：静止（0）へ戻す ＝ 距離の 1.0
                self.vres_frac = tuple(float(x) for x in sys.argv[sys.argv.index("--reset-frac") + 1].split(",")) if "--reset-frac" in sys.argv else None
                # --hetero（試しだけ）：表現の体ごとに 静止 → 閾値・入力抵抗・膜時定数 を人の細胞の組で（Berg 2021 の人の L2/3 錐体 283体、
                #   data/human_L23_berg2021_dist_rin_tau.csv。3つは同じ細胞の組のまま引く ⇒ 細胞の中の結びつきも人のまま）
                #   平均で割った比を掛ける：閾値 16mV × 比・シナプスのコンダクタンス（漏れの倍）× 入力抵抗の比・τ × τ の比
                #   ⚠️ Berg の液は Ca 2mM・Mg 2mM・伝達を止めた液。使うのは体どうしのばらつき（比）だけ
                self.gs = torch.ones(self.n_r)
                if "--hetero" in sys.argv:
                    import csv
                    rows_ = list(csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "human_L23_berg2021_dist_rin_tau.csv"))))
                    D_ = torch.tensor([float(r["dist_mv"]) for r in rows_]); Rn = torch.tensor([float(r["rin_mohm"]) for r in rows_]); Tu = torch.tensor([float(r["tau_s"]) for r in rows_])
                    gh = torch.Generator(); gh.manual_seed(seed + 77)
                    pick = torch.randint(0, len(rows_), (n_ch,), generator=gh)
                    if "--hetero-irv" in sys.argv:   # 閾値を体ごとに 基電流 × 入力抵抗（受動の足し算で閾値に届く電位、人の値そのもの・中央 13.3mV）
                        IR = torch.tensor([float(r["rheo_x_rin_mv"]) for r in rows_])
                        self.th[:n_ch] = IR[pick]
                    elif "--hetero-th" in sys.argv:   # --hetero-th：閾値の基を --th の値に（人の同じ測り方 13.3mV × 体ごとの比）。無ければ前のまま 16mV × 比
                        self.th[:n_ch] = th_r * D_[pick] / D_.mean()
                    else:
                        self.th[:n_ch] = 16.0 * D_[pick] / D_.mean()
                    if "--hetero-nog" not in sys.argv:   # --hetero-nog：シナプスの大きさは体ごとに掛けない（1組の重さの幅に受け手のばらつきが入っている見込み）
                        self.gs[:n_ch] = Rn[pick] / Rn.mean()
                    self.tau[:n_ch] = 15.0 * Tu[pick] / Tu.mean()
            self.a_f = torch.zeros(self.n_r)
            self.a_s = torch.zeros(self.n_r)
            cyc_ms = DT / RECUR      # 1.067ms（1歩の減りを今の持ち越し 0.49 にそろえる。⚠️ 周の遅れは 1.102ms × 10 ＝ 11.02ms で 1歩より 3% 長い、網のまま）
            self.df = math.exp(-cyc_ms / self.nr["tf"])
            self.ds = math.exp(-cyc_ms / self.nr["ts"])
            self.cyc_ms = cyc_ms
        # --arrive cycle（型2 だけ）：前の歩の送り手は、撃った周と同じ周に届く（1歩の遅れ）。網は今「歩の頭に一度に」（0-1）
        #   自分の領野の表現・抑制の体の列 ＝ 前の歩に初めて撃った周 ／ 時間細胞・ext の行 ＝ くじの周（元の発火の周を網が持たないため【C】）
        #   抑制：届いた周から 10周（1歩ぶん）漏れに足す（今の「その歩のあいだ」と同じ長さ）
        self.arrive = arrive
        assert arrive == "head" or self.nr is not None
        # --inh-local（試しだけ）：表現の抑制の代わり 1,456本を、切片の中の抑制の体から引く（周の中で届く）
        #   人の錐体が受ける抑制は局所の介在の細胞から（数百 µm の中）で、錐体の発火に ms で応える。網は代わりを遅れた写し・くじで置く（6-4）
        #   ⚠️ 切片の抑制の体は 61 ⇒ 1つの体から 1体の表現へ 約24本ずつ届く形になる（素子1個 ＝ ニューロン1個から外れる。測るためだけ）
        self.inh_local = inh_local
        if inh_local:
            if inh_local == "p23":                      # 1体の表現は切片の抑制の体の 23%【ヒト】からだけ受ける（2体の重なり ＝ 23%、人の局所の割合と同じ）
                k = max(1, int(round(0.23 * a.n_inh)))
                sub = torch.stack([torch.randperm(a.n_inh, generator=g)[:k] for _ in range(n_ch)])
                idx = sub.gather(1, torch.randint(0, k, (n_ch, N_TC_INH), generator=g))
            else:
                idx = torch.randint(0, a.n_inh, (n_ch, N_TC_INH), generator=g)
            M = torch.zeros(n_ch, a.n_inh)
            M.scatter_add_(1, idx, torch.ones(n_ch, N_TC_INH))
            self.M_loc = M * W_INH_BU
        # --inh-inh N（試しだけ）：抑制の体どうしの抑制を、切片の抑制の体（23% の体から）N本、周の中で届く形で足す
        #   【ヒト】H01：介在の細胞の入りは興奮 48% ⇒ 抑制の入りは興奮とほぼ同じ数。興奮 約1,270〜1,850個【計算】× 52/48 ÷ 接触 4.0 ≒ 344〜501本
        #   網の抑制の体の抑制の相手は 34本（ほぼ時間細胞の写しで応えない）
        self.M_ii = None
        if inh_inh > 0:
            k = max(1, int(round(0.23 * a.n_inh)))
            sub = torch.stack([torch.randperm(a.n_inh, generator=g)[:k] for _ in range(a.n_inh)])
            idx = sub.gather(1, torch.randint(0, k, (a.n_inh, inh_inh), generator=g))
            M = torch.zeros(a.n_inh, a.n_inh)
            M.scatter_add_(1, idx, torch.ones(a.n_inh, inh_inh))
            self.M_ii = M * W_INH_BU
        # --density p_ext（試しだけ、型3・届き方 cycle）：密度の形 ＝ 1体は別々の送り手と1組ずつ（時間細胞の写し・代わりの 1,456・290 を全部外す）【み】11-30 03:25「まぁいいよそれで」
        #   表現 ← 切片の表現 15.8%【ヒト】Planert 2025（1組 ＝ 人の1組の幅）・ext の行（ほかの領野の表現）を p_ext で1組ずつ・切片の抑制の体 23%（1組 4 × W_INH）
        #   抑制の体 ← 切片の表現 23%【ヒト】Allen synphys（Wilbers の幅）・ext の行 p_ext・切片の抑制の体 23%
        #   切片の中の体は撃った周の次の周から届く（1歩に1回・次の歩の頭にもう一度は届けない）。ext は前の歩のくじを周ごとに
        #   ⚠️ p_ext（遠くの領野から1体へ繋がる割合）は人の値が無い ⇒ 振る。1.0 は「届く送り手を全部使う」上限
        self.kern = True if "--kernel" in sys.argv else None
        self.vres = None
        if getattr(self, "vres_frac", None) is not None:
            fr_r, fr_i = self.vres_frac
            self.vres = self.th * (1.0 - torch.cat([torch.full((n_ch,), fr_r), torch.full((self.n_r - n_ch,), fr_i)]))
        self.rate_ema = torch.full((n_ch + a.n_inh,), 3.3)
        # --rec-io PATH（試しだけ、型3・cycle）：周ごとに 届いた興奮・届いた抑制・撃ったか を録る（焼けるかの試し、bake_slice_test.py）
        # --baked PATH（試しだけ）：撃つかを、焼いた小さな網（届いた入力の跡 ＋ 自分の跡 → 撃つ見込み）のくじで決める。膜の式は撃つかに使わない
        self.rec_io = [] if "--rec-io" in sys.argv else None
        self.baked = None
        if "--baked" in sys.argv:
            z = np.load(sys.argv[sys.argv.index("--baked") + 1])
            self.baked = {k: torch.from_numpy(z[k]).float() for k in z.files if k not in ("taus_in", "taus_own", "use_cell")}
            self.bk_cell = bool(z["use_cell"]) if "use_cell" in z.files else False
            self.bk_din = torch.exp(-T.SYN_DELAY_MS / torch.from_numpy(z["taus_in"]).float())
            self.bk_down = torch.exp(-T.SYN_DELAY_MS / torch.from_numpy(z["taus_own"]).float())
            self.bk_te = torch.zeros(n_ch + a.n_inh, len(self.bk_din)); self.bk_ti = torch.zeros_like(self.bk_te)
            self.bk_to = torch.zeros(n_ch + a.n_inh, len(self.bk_down))
        self.density = density
        if isinstance(density, tuple):
            density, self._dens_mult = density[0], density[1]
            self.density = density
        if density is not None:
            assert self.nr is not None and self.nr["cond"] and arrive == "cycle"
            ni = a.n_inh
            col = self.n_cells
            S, R_, W, I_ = [], [], [], []
            def add(src_idx, recv_idx, w_, inh_):
                S.append(src_idx); R_.append(recv_idx); W.append(w_); I_.append(torch.full((len(src_idx),), inh_, dtype=torch.bool))
            for r in range(n_ch + ni):
                is_rep = r < n_ch
                pr = 0.158 if is_rep else 0.23
                own = torch.nonzero(torch.rand(n_ch, generator=g) < pr).squeeze(1)
                if is_rep:
                    own = own[own != r]
                ex = torch.nonzero(torch.rand(n_ext, generator=g) < density).squeeze(1)
                ih = torch.nonzero(torch.rand(ni, generator=g) < 0.23).squeeze(1)
                if not is_rep:
                    ih = ih[ih != r - n_ch]
                wfun = ln_w if is_rep else inh_w
                es = torch.cat([col + own, col + n_ch + ex])
                add(es, torch.full((len(es),), r), wfun(len(es), g), False)
                add(col + n_ch + n_ext + ih, torch.full((len(ih),), r), torch.full((len(ih),), W_INH_BU), True)
            src_d, rr_d, amp_d, ei_d = torch.cat(S).long(), torch.cat(R_).long(), torch.cat(W).float(), torch.cat(I_)
            #   --dens-mult me,mi（試し）：1組の重さに掛ける（人の数との差を重さで盛る形。表現・抑制の体とも同じ倍）
            me, mi = getattr(self, "_dens_mult", (1.0, 1.0))
            if mi == "auto":
                #   抑制の量の合計を人の数に：表現 ← 抑制 1,456本【ヒト】・抑制の体 ← 抑制 420本（H01 344〜501 の中ほど）を、切片の抑制の体の 23% の組に割る
                k_ = 0.23 * ni
                m_ri, m_ii = 1456.0 / k_, 420.0 / k_
                self._dens_mult = (me, f"auto（表現 ← 抑制 ×{m_ri:.1f}・抑制の体どうし ×{m_ii:.1f}）")
                mi = torch.where(rr_d < n_ch, torch.full_like(amp_d, m_ri), torch.full_like(amp_d, m_ii))
            if me == "auto":
                #   興奮の量の合計も人の数に：表現 ← 興奮 7,644本【ヒト】・抑制の体 ← 興奮 1,560本（H01 1,270〜1,850 の中ほど）を、ある組に割る
                #   ⟲ 11-30 09:0x は抑制の体を 1,560（シナプスの数）にしていた。組みの数は 380〜560（組み表_版116 §33、H01 ÷ 接触 3.3）⇒ 中ほど 470
                #   ⟲ 11-30 10:5x まで：切片の中の組（表現どうし 15.8%・表現 → 抑制の体 23%）にも同じ倍を掛けていた ⇒ 切片の1体が 10倍の束で届く形
                #   直した形：倍は切片の外の組（ext の行）だけ。人の数 − 切片の中の組 を ext の組に割る
                is_ext_ = (src_d >= col + n_ch) & (src_d < col + n_ch + n_ext)
                n_in = torch.bincount(rr_d[~ei_d & ~is_ext_], minlength=n_ch + ni).float()
                n_ex = torch.bincount(rr_d[~ei_d & is_ext_], minlength=n_ch + ni).float()
                m_er = (7644.0 - float(n_in[:n_ch].mean())) / float(n_ex[:n_ch].mean())
                m_ei = (470.0 - float(n_in[n_ch:].mean())) / float(n_ex[n_ch:].mean())
                self._dens_mult = (f"auto（切片の外の組だけ：表現 ← 興奮 ×{m_er:.2f}・抑制の体 ← 興奮 ×{m_ei:.2f}）", self._dens_mult[1])
                me = torch.where(is_ext_, torch.where(rr_d < n_ch, torch.full_like(amp_d, m_er), torch.full_like(amp_d, m_ei)),
                                 torch.ones_like(amp_d))
            amp_d = torch.where(ei_d, amp_d * mi, amp_d * me)
            #   切片の外（ext の行）の組は散らばった入力の効き 0.35（TC_W_DIST、組み表_版116 §20・網の時間細胞と同じ。抑制の体にも同じ値【C】§26）
            #   ⟲ 11-30 03:3x〜09:0x はこれを掛けずに人の近い対の強さで足していた
            is_ext = (src_d >= col + n_ch) & (src_d < col + n_ch + n_ext)
            amp_d = torch.where(is_ext, amp_d * TC_W_DIST, amp_d)
            #   --ext-indep（試しだけ・測るため）：切片の外を「人の数の、別々に撃つ送り手」で置く ⇒ 1組を重さで盛る形（1発が ×11.5 の塊）をやめる
            #   受け手ごとに K ＝ 人の数 − 切片の中の組（表現 7,644・抑制の体 470）の送り手を、外の率の分布（--ext-ln）から引き、周ごとにポアソンで届ける
            #   ⚠️ 見えない入力（10-16）にあたる形。網には入れない。続け撃ちが塊から来るかを分けるためだけ
            self.indep = None
            if "--ext-indep" in sys.argv:
                amp_d = torch.where(is_ext, torch.zeros_like(amp_d), amp_d)
                m_, sg = (float(x) for x in sys.argv[sys.argv.index("--ext-ln") + 1].split(","))
                n_in_ = torch.bincount(rr_d[~ei_d & ~is_ext], minlength=n_ch + ni).float()
                K = torch.cat([7644.0 - n_in_[:n_ch], 470.0 - n_in_[n_ch:]]).clamp(min=0).long()
                gi = torch.Generator(); gi.manual_seed(seed + 4242)
                lam = torch.zeros(n_ch + ni)
                for r_ in range(n_ch + ni):
                    hz = torch.exp(math.log(m_) - sg * sg / 2 + sg * torch.randn(int(K[r_]), generator=gi)).clamp(max=200.0)
                    lam[r_] = hz.sum() * (DT / RECUR) / 1000.0
                inh_k = 1.0 if "--inh-nodist" in sys.argv else TC_W_DIST   # --inh-nodist：抑制の体の外の入力に 0.35 を掛けない（速い抑制の細胞は樹状突起が短い。0.35 を抑制の体に当てたのは【C】§26）
                self.indep = (lam, ln_w(200000, gi) * TC_W_DIST, inh_w(200000, gi) * inh_k, gi)
                self.indep_info = (float(K[:n_ch].float().mean()), float(lam[:n_ch].mean()), float(K[n_ch:].float().mean()))
            #   --inh-indep N（試しだけ・測るため、12-16【み】03:45「両方平行で」）：表現が受ける 切片の中の抑制の辺（138組 × 盛り）を外し、
            #   人の数 N（既定 1,456）の別々に撃つ抑制の送り手に置き換える。1本の重さ ＝ 受け手ごとの元の重さの和 ÷ N（平均は同じ）・率 ＝ 切片の抑制の体の率（周ごと・移動平均）
            #   ⇒ 抑制が塊で届く分（盛り ×10.6・抑制の体どうしの揃い）を外す。短期の増減は掛けない。抑制の体が受ける抑制はそのまま
            self.iind = None
            if "--inh-indep" in sys.argv:
                Kh = float(sys.argv[sys.argv.index("--inh-indep") + 1])
                mI = ei_d & (rr_d < n_ch)
                Wr = torch.zeros(n_ch).index_add_(0, rr_d[mI], amp_d[mI])
                amp_d = torch.where(mI, torch.zeros_like(amp_d), amp_d)
                self.iind = (Kh, Wr / Kh)
                self.pI_cyc = 5.9 * (DT / RECUR) / 1000.0
                if "--inh-indep-fix" in sys.argv:         # --inh-indep-fix Hz：送り手の率を一定に（抑制の体の率の揺れも外す）
                    self.pI_cyc = float(sys.argv[sys.argv.index("--inh-indep-fix") + 1]) * (DT / RECUR) / 1000.0
                self.iind_gen = torch.Generator(); self.iind_gen.manual_seed(seed + 9191)
            o = torch.argsort(src_d, stable=True)
            self.src, self.rr, self.amp, self.e_inh = src_d[o], rr_d[o], amp_d[o], ei_d[o]
            self.k_idx = torch.arange(len(self.src))
            send_inh = self.src >= col + n_ch + n_ext
            self.stp = T.STP(len(self.src), send_inh, self.rr >= n_ch, stp_path, dev=DEV, gen=g) if stp else None
            self.start = torch.zeros(self.n_cells + self.n_src + 1, dtype=torch.long)
            self.start[1:] = torch.bincount(self.src, minlength=self.n_cells + self.n_src).cumsum(0)
            self.tci = torch.zeros((n_ch, 0), dtype=torch.long)
            self.eii = torch.zeros((ni, 0), dtype=torch.long)
            self.eiw = torch.zeros((ni, 0))
            self.inh_local, self.M_ii = False, None
            cnt = torch.bincount(self.rr, minlength=self.n_r)
            cnt_i = torch.bincount(self.rr[self.e_inh], minlength=self.n_r)
            self.dens_info = (float((cnt - cnt_i)[:n_ch].float().mean()), float(cnt_i[:n_ch].float().mean()),
                              float((cnt - cnt_i)[n_ch:].float().mean()), float(cnt_i[n_ch:].float().mean()))
        if arrive == "cycle":
            self.prev_cyc = torch.randint(0, RECUR, (self.n_src,), generator=g)
            self.ih_ring = torch.zeros(RECUR, self.n_r)
            self.pend_e = torch.zeros(self.n_r)
            self.pend_i = torch.zeros(self.n_r)

    def tc_spikes(self):
        s = self.a.ch.spikes().clone()
        if self.mode in ("poisson", "alone"):                       # 切片の外の遅れの体を、ばらばらのくじに
            p = torch.rand(self.n_cells, generator=self.gen) < self.ext_p
            s = torch.where(self.delay_mask, p.float(), s)
        return s

    def step_cyc(self):
        n_ch, nr, R = self.n_ch, self.nr, RECUR
        spk = self.tc_spikes()
        base = torch.cat([spk, self.buf])
        on = base > 0
        cyc_tc = torch.randint(0, R, (self.n_cells,), generator=self.gen)
        cyc_send = torch.cat([cyc_tc, self.prev_cyc])
        e = torch.nonzero(on[self.src]).squeeze(1)
        amp = self.amp[e]
        if self.stp is not None:
            amp = amp * self.stp.release_at(self.k_idx[e], self.t)
        ie = self.e_inh[e]
        slot = cyc_send[self.src[e]] * self.n_r + self.rr[e]
        exc_c = torch.zeros(R * self.n_r).index_add_(0, slot, torch.where(ie, torch.zeros_like(amp), amp)).view(R, self.n_r)
        ihn_c = torch.zeros(R * self.n_r).index_add_(0, slot, torch.where(ie, amp, torch.zeros_like(amp))).view(R, self.n_r)
        # 版116 C・版116c の代わりの分も周ごとに
        if not self.inh_local:
            v_ = spk[self.tci] * W_INH_BU
            ihn_c[:, :n_ch] += torch.zeros(n_ch, R).scatter_add_(1, cyc_tc[self.tci], v_).t()
        v2 = spk[self.eii] * self.eiw
        exc_c[:, n_ch:] += torch.zeros(self.n_inh, R).scatter_add_(1, cyc_tc[self.eii], v2).t()
        sent = on.clone()
        cyc = torch.zeros((R, self.n_r), dtype=torch.bool)
        first = torch.full((self.n_r,), -1, dtype=torch.long)
        col_off = self.n_cells
        for c in range(R):
            self.pc += 1
            dex = exc_c[c] + self.pend_e
            if getattr(self, "indep", None) is not None:
                lam, pr_, pi_, gi = self.indep
                nev = torch.poisson(lam, generator=gi)
                mx = int(nev.max())
                if mx > 0:
                    idx = torch.randint(0, pr_.numel(), (self.n_r, mx), generator=gi)
                    wr = torch.where(torch.arange(self.n_r).unsqueeze(1) < n_ch, pr_[idx], pi_[idx])
                    dex = dex + (wr * (torch.arange(mx).unsqueeze(0) < nev.unsqueeze(1))).sum(1)
            self.ih_ring[self.pc % R] = ihn_c[c] + self.pend_i
            if getattr(self, "iind", None) is not None:      # --inh-indep：別々に撃つ抑制の送り手（周ごとにポアソン）
                Kh, wI = self.iind
                nev = torch.poisson(torch.full((n_ch,), Kh * self.pI_cyc), generator=self.iind_gen)
                self.ih_ring[self.pc % R][:n_ch] += nev * wI
            self.pend_e = torch.zeros(self.n_r); self.pend_i = torch.zeros(self.n_r)
            if nr["cond"]:
                self.Ge = self.Ge * self.de + dex * self.conv_e * self.gs
                self.Gi = self.Gi * self.di + self.ih_ring[self.pc % R] * self.gs
                gt = 1.0 + self.Ge + self.Gi
                vinf = E_REV_MV * self.Ge / gt
                self.v = vinf + (self.v - vinf) * torch.exp(-self.cyc_ms * gt / self.tau)
            else:
                g_i = self.ih_ring.sum(0)
                self.v = self.v * torch.exp(-self.cyc_ms * (1.0 + g_i) / self.tau) + dex * (1.0 - self.v / self.erev)
            th_eff = self.th * (1.0 + self.a_f + self.a_s)
            f = (self.v > th_eff) & ((self.pc - self.lf) >= nr["r2"])
            ih_now = self.ih_ring[self.pc % R]
            if self.baked is not None:
                bk = self.baked
                self.bk_te = self.bk_te * self.bk_din + dex.unsqueeze(1)
                self.bk_ti = self.bk_ti * self.bk_din + ih_now.unsqueeze(1)
                x = torch.cat([self.bk_te, self.bk_ti, self.bk_to], 1)
                if self.bk_cell:          # 体ごとの性質（閾値・シナプスの倍・τ）を入れる形【C】
                    x = torch.cat([x, torch.stack([self.th, self.gs, self.tau]).t()], 1)
                pr = torch.empty(self.n_r)
                for nm, sl in (("E", slice(0, n_ch)), ("I", slice(n_ch, None))):
                    xx = (x[sl] - bk[nm + "_mu"]) / bk[nm + "_sd"]
                    lg = (torch.tanh(xx @ bk[nm + "_W1"] + bk[nm + "_b1"]) @ bk[nm + "_W2"] + bk[nm + "_b2"]).squeeze(-1)
                    pr[sl] = torch.sigmoid(lg)
                f = torch.rand(self.n_r, generator=self.gen) < pr
                self.bk_to = self.bk_to * self.bk_down + f.float().unsqueeze(1)
            if self.rec_io is not None:
                self.rec_io.append((dex.half().numpy().copy(), ih_now.half().numpy().copy(), None))
            if self.kern is not None:
                #   --kernel：表現の体が撃ったあとの撃ちやすさの倍率【ヒト】Kyzar 2024（kyzar_glm、台帳）を、閾値を越えた周で撃つ確かさとして掛ける
                #   体の今の率（1秒ほどの移動平均）が 5Hz 以上なら速い群の倍率、未満なら遅い群。1 より上（遅い群 10ms 以降）は 1 で止める（台帳の ⚠️）
                t_ms = (self.pc - self.lf).float() * self.cyc_ms
                kf = torch.from_numpy(np.interp(t_ms.numpy(), KERN_MS, KERN_FAST)).float()
                ks = torch.from_numpy(np.interp(t_ms.numpy(), KERN_MS, KERN_SLOW)).float()
                kk = torch.where(self.rate_ema >= 5.0, kf, ks)
                kk[n_ch:] = 1.0
                f = f & (torch.rand(self.n_r, generator=self.gen) < kk)
            self.v = torch.where(f, self.vres if self.vres is not None else torch.full_like(self.v, nr["v_reset"]), self.v)
            self.a_f = self.a_f * self.df + nr["af"] * f.float()
            self.a_s = self.a_s * self.ds + nr["as_"] * f.float()
            self.lf = torch.where(f, torch.full_like(self.lf, self.pc), self.lf)
            first = torch.where(f & (first < 0), torch.full_like(first, c), first)
            cyc[c] = f
            if getattr(self, "iind", None) is not None and "--inh-indep-fix" not in sys.argv:   # 抑制の体の率（周ごと・約 100周の移動平均）
                self.pI_cyc = 0.99 * self.pI_cyc + 0.01 * float(f[n_ch:].float().mean())
            if self.rec_io is not None:
                d_, i_, _ = self.rec_io[-1]; self.rec_io[-1] = (d_, i_, f.numpy().copy())
            if self.inh_local:
                self.pend_i[:n_ch] += self.M_loc @ f[n_ch:].float()
            if self.M_ii is not None:
                self.pend_i[n_ch:] += self.M_ii @ f[n_ch:].float()
            if self.mode != "alone":
                sid = torch.cat([col_off + torch.nonzero(f[:n_ch]).squeeze(1),
                                 col_off + self.n_ch + self.n_ext + torch.nonzero(f[n_ch:]).squeeze(1)])
                sid = sid[~sent[sid]]
                if len(sid):
                    sent[sid] = True
                    idx = torch.cat([torch.arange(int(l), int(h)) for l, h in zip(self.start[sid], self.start[sid + 1])])
                    if len(idx):
                        am, ii = self.amp[idx], self.e_inh[idx]
                        self.pend_e.index_add_(0, self.rr[idx], torch.where(ii, torch.zeros_like(am), am))
                        self.pend_i.index_add_(0, self.rr[idx], torch.where(ii, am, torch.zeros_like(am)))
        any_ = first >= 0
        rep_any, inh_any = any_[:n_ch], any_[n_ch:]
        ext = (torch.rand(self.n_ext, generator=self.gen) < (self.ext_p if self.ext_pv is None else self.ext_pv)).float()
        src_now = torch.cat([rep_any.float(), ext, inh_any.float()])
        self.prev_cyc = torch.cat([first[:n_ch].clamp(min=0), torch.randint(0, R, (self.n_ext,), generator=self.gen),
                                   first[n_ch:].clamp(min=0)])
        self.a.ch.step(src_now)
        self.buf = src_now
        if self.density is not None:                  # 切片の中の体は撃った歩の中で届け済み ⇒ 次の歩の頭には届けない
            self.buf = torch.cat([torch.zeros(n_ch), ext, torch.zeros(self.n_inh)])
        self.t += 1
        if nr["cond"]:
            self.last_g = (float(self.Ge[:n_ch].mean()), float(self.Gi[:n_ch].mean()), float(self.v[:n_ch].mean()),
                           float(self.Ge[n_ch:].mean()), float(self.Gi[n_ch:].mean()), float(self.v[n_ch:].mean()))
        if self.kern is not None:      # 体ごとの率（約1秒の移動平均、Hz）
            self.rate_ema = self.rate_ema * (1.0 - 1.0 / 94.0) + cyc.sum(0).float() * (1000.0 / DT) / 94.0
        return cyc, self.v[:n_ch] * (TH_REP / 16.0 if nr["cond"] else 1.0)

    def step(self):
        if self.arrive == "cycle":
            return self.step_cyc()
        n_ch, ni = self.n_ch, self.n_inh
        spk = self.tc_spikes()
        base = torch.cat([spk, self.buf])
        on = base > 0
        e = torch.nonzero(on[self.src]).squeeze(1)
        amp = self.amp[e]
        if self.stp is not None:
            amp = amp * self.stp.release_at(self.k_idx[e], self.t)
        ie = self.e_inh[e]
        exc = torch.zeros(self.n_r).index_add_(0, self.rr[e], torch.where(ie, torch.zeros_like(amp), amp))
        ihn = torch.zeros(self.n_r).index_add_(0, self.rr[e], torch.where(ie, amp, torch.zeros_like(amp)))
        ihn[:n_ch] += spk[self.tci].sum(1) * W_INH_BU                       # 版116 C
        exc[n_ch:] += (spk[self.eii] * self.eiw).sum(1)                       # 版116c
        sent = on.clone()
        cyc = torch.zeros((RECUR, self.n_r), dtype=torch.bool)
        any_ = torch.zeros(self.n_r, dtype=torch.bool)
        col_off = self.n_cells
        exc_seen = torch.zeros(self.n_r)
        for c in range(RECUR):
            self.pc += 1
            if self.nr is None:
                d_rep = exc[:n_ch] / (1.0 + ihn[:n_ch]) + self.carry
                d_inh = exc[n_ch:] / (1.0 + ihn[n_ch:]) + self.carry_i
                f = torch.cat([d_rep > TH_REP, d_inh > INH_TH]) & ((self.pc - self.lf) >= REFR)
            else:
                nr = self.nr
                dex = exc - exc_seen                                   # この周に届いた分
                exc_seen = exc.clone()
                self.v = self.v * torch.exp(-self.cyc_ms * (1.0 + ihn) / self.tau) + dex * (1.0 - self.v / self.erev)
                th_eff = self.th * (1.0 + self.a_f + self.a_s)
                f = (self.v > th_eff) & ((self.pc - self.lf) >= nr["r2"])
                self.v = torch.where(f, torch.full_like(self.v, nr["v_reset"]), self.v)
                self.a_f = self.a_f * self.df + nr["af"] * f.float()
                self.a_s = self.a_s * self.ds + nr["as_"] * f.float()
                d_rep = self.v[:n_ch]
            self.lf = torch.where(f, torch.full_like(self.lf, self.pc), self.lf)
            cyc[c] = f
            any_ |= f
            if self.mode != "alone":                                       # 周で撃った表現・抑制の体は次の周から届く（1歩に1回）
                sid = torch.cat([col_off + torch.nonzero(f[:n_ch]).squeeze(1),
                                 col_off + self.n_ch + self.n_ext + torch.nonzero(f[n_ch:]).squeeze(1)])
                sid = sid[~sent[sid]]
                if len(sid):
                    sent[sid] = True
                    lo, hi = self.start[sid], self.start[sid + 1]
                    idx = torch.cat([torch.arange(int(l), int(h)) for l, h in zip(lo, hi)]) if len(sid) else None
                    if idx is not None and len(idx):
                        am, ii = self.amp[idx], self.e_inh[idx]
                        exc.index_add_(0, self.rr[idx], torch.where(ii, torch.zeros_like(am), am))
                        ihn.index_add_(0, self.rr[idx], torch.where(ii, am, torch.zeros_like(am)))
        rep_any, inh_any = any_[:n_ch], any_[n_ch:]
        if self.nr is None:
            self.carry = VD_REP * d_rep * (~rep_any).float()
            self.carry_i = VD_INH * d_inh * (~inh_any).float()
        ext = (torch.rand(self.n_ext, generator=self.gen) < self.ext_p).float()
        src_now = torch.cat([rep_any.float(), ext, inh_any.float()])
        self.a.ch.step(src_now)
        self.buf = src_now
        self.t += 1
        return cyc, d_rep


def run(n_step, **kw):
    s = Slice(**kw)
    n_ch = s.n_ch
    cyc_all = np.zeros((n_step, RECUR, s.n_r), dtype=bool)
    dr = np.zeros(n_step)
    t0 = time.time()
    gs = []
    for t in range(n_step):
        cyc, d_rep = s.step()
        cyc_all[t] = cyc.numpy()
        dr[t] = float(d_rep.mean()) / TH_REP
        if getattr(s, "last_g", None) is not None:
            gs.append(s.last_g)
        if (t + 1) % 200 == 0:
            print(f"  {t + 1}歩 {time.time() - t0:.0f}秒", flush=True)
    s.glog = np.array(gs) if gs else None
    if getattr(s, "rec_io", None):
        pth = sys.argv[sys.argv.index("--rec-io") + 1]
        np.savez_compressed(pth, dex=np.stack([r[0] for r in s.rec_io]), ih=np.stack([r[1] for r in s.rec_io]),
                            f=np.packbits(np.stack([r[2] for r in s.rec_io]), axis=-1), n_ch=s.n_ch, n_r=s.n_r,
                            cell=torch.stack([s.th, s.gs, s.tau]).t().numpy())
        print(f"録った：{pth}（周 {len(s.rec_io)}）", flush=True)
    return s, cyc_all, dr


def stats(cyc_all, n_ch, skip):
    c = cyc_all[skip:]
    n_step = c.shape[0]
    sec = n_step * DT / 1000.0
    out = {}
    for nm, sl in (("表現", slice(0, n_ch)), ("抑制の体", slice(n_ch, None))):
        x = c[:, :, sl]                                   # 歩 × 周 × 体
        n_b = x.shape[2]
        spikes = x.sum()
        per_step = x.sum(1)                               # 歩 × 体
        on = per_step > 0
        r = {"率Hz": spikes / sec / n_b, "網が見る率Hz": on.sum() / sec / n_b}
        r["撃った歩のうち2発以上"] = float((per_step[on] >= 2).mean()) if on.any() else float("nan")
        isis = []
        flat = x.transpose(2, 0, 1).reshape(n_b, -1)
        for b in range(n_b):
            pos = np.nonzero(flat[b])[0]
            if len(pos) > 1:
                isis.append(np.diff(pos))
        if isis:
            isi = np.concatenate(isis) * T.SYN_DELAY_MS
            for ms in (3.4, DT, 2 * DT):
                r[f"間隔<{ms:.1f}ms"] = float((isi < ms).mean())
            r["CV"] = float(isi.std() / isi.mean())
        frac = on.mean(1)                                 # 歩ごとの撃った体の割合
        r["揃う歩(20%以上)の発火の割合"] = float(on[frac >= 0.2].sum() / max(1, on.sum()))
        r["黙った歩"] = float((frac == 0).mean())
        out[nm] = r
    return out


def selftest():
    # 小さい切片で：作りが組めて回る・alone は周の中で届かない・持ち越し0 の体は撃ったら次の歩は持ち越しなし
    s = Slice(40, 60, mode="net", seed=1, n_partner=600)
    for _ in range(30):
        cyc, d = s.step()
    assert s.n_inh == 8 and s.n_r == 48
    assert (s.amp > 0).all()
    # 興奮の辺の重さの上限（6mV ÷ 1.12 × 接触の人の幅の上・抑制の体の幅の上）を越えない
    assert float(s.amp[~s.e_inh].max()) < 10.0
    sa = Slice(40, 60, mode="alone", seed=1, n_partner=600)
    col_row = sa.src[sa.src >= sa.n_cells] - sa.n_cells
    assert not bool(((col_row < sa.n_ch) | (col_row >= sa.n_ch + sa.n_ext)).any()), "alone に切片の中の列の辺が残っている"
    s_net_cols = s.src[s.src >= s.n_cells] - s.n_cells
    assert bool((s_net_cols < s.n_ch).any()) and bool((s_net_cols >= s.n_ch + s.n_ext).any()), "net に切片の中の列の辺が無い"
    for _ in range(10):
        sa.step()
    s2 = Slice(40, 60, mode="alone", seed=1, n_partner=600, neuron={})
    assert abs(math.exp(-s2.cyc_ms * RECUR / 15.0) - VD_REP) < 0.01        # 1歩の減り ＝ 今の持ち越し
    v = torch.zeros(1); er = E_REV_MV / 1.12
    for _ in range(2000):
        v = v + 5.0 * (1.0 - v / er)
    assert float(v) <= er + 1e-4                                          # 逆転の上へは行かない
    for _ in range(20):
        s2.step()
    s3 = Slice(40, 60, mode="poisson", seed=1, n_partner=600, neuron={}, arrive="cycle")
    for _ in range(30):
        cyc3, _v = s3.step()
    assert float(s3.ih_ring.min()) >= 0
    s4 = Slice(40, 60, mode="poisson", seed=1, n_partner=600, neuron={"cond": 1, "r2": 1}, arrive="cycle")
    # 1本（網の重さ 1 ＝ 1.12mV）の山：静止の体に1回だけ Ge を入れて、周ごとに膜の山を見る
    Ge, v, vmax = float(s4.conv_e[0]), 0.0, 0.0
    for _ in range(60):
        gt = 1.0 + Ge
        vinf = E_REV_MV * Ge / gt
        v = vinf + (v - vinf) * math.exp(-s4.cyc_ms * gt / 15.0)
        Ge *= float(s4.de[0]); vmax = max(vmax, v)
    assert abs(vmax - 1.12) < 0.12, vmax
    for _ in range(20):
        s4.step()
    se = Slice(40, 60, mode="net", seed=1, n_partner=600, ei_slice=0.23)
    colr = se.src - se.n_cells
    m = (se.src >= se.n_cells) & (colr < se.n_ch) & (se.rr >= se.n_ch) & ~se.e_inh
    cnt = torch.bincount(se.rr[m] - se.n_ch, minlength=se.n_inh)
    assert int(cnt.min()) >= int(round(0.23 * 40)), cnt
    for _ in range(5):
        se.step()
    print("selftest ✓")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest(); sys.exit()
    args = sys.argv[1:]
    n_step = int(args[0]) if args and args[0].isdigit() else 2000
    mode = args[args.index("--mode") + 1] if "--mode" in args else "net"
    ext_hz = float(args[args.index("--ext-hz") + 1]) if "--ext-hz" in args else 3.3
    seed = int(args[args.index("--seed") + 1]) if "--seed" in args else 0
    if "--area" in args:
        i = args.index("--area"); name, n_ch, n_ext = args[i + 1], int(args[i + 2]), int(args[i + 3])
    else:
        name, n_ch, n_ext = "前頭前野", 318, 661
    stp = "--no-stp" not in args
    ei_slice = float(args[args.index("--ei-slice") + 1]) if "--ei-slice" in args else 0.0
    arrive = args[args.index("--arrive") + 1] if "--arrive" in args else "head"
    inh_inh = int(args[args.index("--inh-inh") + 1]) if "--inh-inh" in args else 0
    tc_scale = float(args[args.index("--tc-scale") + 1]) if "--tc-scale" in args else 1.0
    density = float(args[args.index("--density") + 1]) if "--density" in args else None
    if density is not None and "--dens-mult" in args:
        me_, mi_ = args[args.index("--dens-mult") + 1].split(",")
        density = (density, (me_ if me_ == "auto" else float(me_), mi_ if mi_ == "auto" else float(mi_)))
    n_inh = int(args[args.index("--dens-inh") + 1]) if "--dens-inh" in args else None
    inh_local = ("p23" if "--inh-local-p23" in args else True) if ("--inh-local" in args or "--inh-local-p23" in args) else False
    neuron = None
    if "--neuron2" in args:                     # --neuron2 r2=2,af=0.5,tf=5,as_=0.3,ts=100,v_reset=0
        neuron = {}
        spec = args[args.index("--neuron2") + 1]
        for kv in spec.split(","):
            if kv:
                k, v = kv.split("=")
                neuron[k] = int(v) if k == "r2" else float(v)
    print(f"切片 {name}（表現 {n_ch}・ext {n_ext}）型 {mode}・ext {ext_hz}Hz・短期の増減 {'あり' if stp else 'なし'}・抑制の体 ← 切片の錐体 {ei_slice}・{n_step}歩{'・表現の抑制の代わりを切片の抑制の体から（試し' + ('・1体あたり抑制の体の 23% から' if inh_local == 'p23' else '・全部の抑制の体から') + '）' if inh_local else ''}{f'・抑制の体どうし {inh_inh}本（試し）' if inh_inh else ''}{f'・切片の外の代わりの重さ × {tc_scale}（0.35 に掛ける）' if tc_scale != 1.0 else ''}")
    if neuron is not None:
        print("素子の型2：" + ", ".join(f"{k}={v}" for k, v in dict(NEURON2, **neuron).items()) + f"・届き方 {arrive}")
    s, cyc_all, dr = run(n_step, n_ch=n_ch, n_ext=n_ext, mode=mode, ext_hz=ext_hz, stp=stp, seed=seed, ei_slice=ei_slice, neuron=neuron, arrive=arrive, inh_local=inh_local, inh_inh=inh_inh, tc_scale=tc_scale, density=density, n_inh=n_inh)
    skip = min(500, n_step // 4)
    if getattr(s, "dens_info", None):
        d_ = s.dens_info
        print(f"密度の形 p_ext {s.density}・重さの倍 {getattr(s, '_dens_mult', (1.0, 1.0))}：表現の相手 興奮 {d_[0]:.0f}・抑制 {d_[1]:.0f} ／ 抑制の体の相手 興奮 {d_[2]:.0f}・抑制 {d_[3]:.0f}（人の錐体 興奮 7,644・抑制 1,456）")
    st = stats(cyc_all, n_ch, skip)
    print(f"（始めの {skip}歩を除く）表現の駆動の平均 ÷ 閾値（最後の周）：中央 {np.median(dr[skip:]):.2f}")
    if s.glog is not None:
        g = s.glog[skip:]
        print(f"型3 表現（歩の終わり）：Ge 平均 {g[:, 0].mean():.2f}・Gi 平均 {g[:, 1].mean():.2f}（漏れの倍）・膜 平均 {g[:, 2].mean():.1f}mV（閾値 16mV）")
        print(f"型3 抑制の体（歩の終わり）：Ge 平均 {g[:, 3].mean():.2f}・Gi 平均 {g[:, 4].mean():.2f}・膜 平均 {g[:, 5].mean():.1f}mV（閾値 20.9mV）"
              f"・v∞ ＝ 74Ge÷(1＋Ge＋Gi) {np.mean(74 * g[:, 3] / (1 + g[:, 3] + g[:, 4])):.1f}mV")
    for nm, r in st.items():
        print(nm + "：" + "・".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v:.2f}" for k, v in r.items()))
    rr_ = st["抑制の体"]["率Hz"] / max(1e-9, st["表現"]["率Hz"])
    print(f"抑制の体 ÷ 表現 の率：{rr_:.2f}")
    print("人（組織の中・作るのに使っていない）：皮質 3ms 未満 0.3〜0.8%・10.7ms 未満 2.1〜5.7%・21.3ms 未満 5.2〜13.1%（Kyzar 2024）"
          "／ 10ms 未満 17〜25%（Ison 2011、定義が違う）／ 揃い RS 9%・FS 13%【ヒト】／ 抑制 ÷ 錐体 1.4〜2.5倍")
    tag = os.environ.get("BENCH_TAG", "")
    if True:
        c_ = cyc_all[skip:]
        hz_cell = c_.sum(axis=(0, 1)) / (c_.shape[0] * DT / 1000.0)
        r_ = hz_cell[:n_ch]
        print(f"表現の体ごとの率：平均 {r_.mean():.2f}・中央 {np.median(r_):.2f}Hz・1Hz 未満 {np.mean(r_ < 1):.0%}・"
              f"0.1Hz 未満 {np.mean(r_ < 0.1):.0%}・90% {np.percentile(r_, 90):.1f}Hz（人 中央 0.9〜1.9・1Hz 未満 25〜54%・平均 2.1〜3.3、Kyzar 2024）")
        if getattr(s, "ext_hz_rows", None) is not None:
            e_ = s.ext_hz_rows.numpy()
            print(f"ext の行の率（置いた値）：平均 {e_.mean():.2f}・中央 {np.median(e_):.2f}Hz・1Hz 未満 {np.mean(e_ < 1):.0%}")
    np.savez_compressed(f"bench_slice_{tag}{mode}_ei{ei_slice:g}_hz{ext_hz:g}{'_n2' if neuron is not None else ''}{'_cyc' if arrive == 'cycle' else ''}.npz", cyc=np.packbits(cyc_all, axis=-1), n_ch=n_ch, dr=dr)
