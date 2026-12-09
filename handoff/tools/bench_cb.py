"""小脳の切片の試し台（段2。網は使わない。学びは平行線維の登上線維の学びだけ）

網（版116c）の小脳の作りを、網と同じ式で小脳だけ取り出して回す。下オリーブ 43Hz の元を分け、
線ごとの1本の強さを置き直したとき・切片の大きさ K を変えたときに、物差しが保たれるかを見る（30 §4・10 §10b）。

素子の式（網のまま。torch_group2 の _drive_core・_out_core と同じ形を1歩で）
  駆動 ＝ 持ち越し ＋ (Σ 下からの線の重さ × 放出 × 入口の盛り ＋ i0) ÷ (1 ＋ 抑制)
  駆動 ＞ 閾値 14.3 で撃つ（1歩に1回まで）。撃たなかったら 持ち越し ＝ exp(−10.67 ÷ τ) × 駆動、撃ったら 0
  τ：プルキンエ 40ms（核と同じ）・ほか 15ms ／ i0 はプルキンエだけ（42.4Hz で閾値に届く形、網の PC_VINF）
  放出：網と同じ人の ex→ex の表（torch_area.STP）。抑制の線 1本 ＝ W_INH_BU（0.02648）を分母へ
⚠️ 網と違う所（試し台の近似【C】）
  - 入力：橋核（苔状線維）・赤核は 網の測った率（wave111c：橋核 16.0Hz・赤核 16.2Hz）のくじ。皮質 → 橋核・小脳核 → 赤核 の輪は入れない
  - ゴルジ：網では顆粒の領野の中の抑制の行。ここは 顆粒 64体から受けて越えたら撃ち、顆粒の体ごとに切片のゴルジ 64体まで W_INH_BU
  - 平行線維の学び以外の学び・恒常性・刈り込みは入れない
  - VLp・CM・赤核へ出る先は数えるだけ（小脳核の率）
--io-osc：下オリーブが自分で揺れる（【み】12-01 20:40「2は入れていい」、10 §10b）【マカク】Turecek 2016 の切片
  閾値の下の揺れ 1.8Hz・大きさ（山から谷）6.0mV ⇒ 膜に ±3.0mV の正弦を足して閾値と比べる（持ち越しには入れない）。膜の時定数 10.0ms（マカク）
  体ごとの位相：⚠️ 隣どうし電気で繋がり揃う（同）⇒ 切片の下オリーブは同じ位相【C】（1体なら意味なし）

形（--mode）
  now    ：網のまま（盛り 7.14 を小脳の全部の下からの線に。重さは皮質の 1本 _ln_w）
  x1     ：版105 の決めを小脳にも（人の本数・64本の道は盛りなし：苔状線維 4本・橋核 → 小脳核 64・赤核 → 下オリーブ 64・
           下オリーブ → 小脳核 64・平行線維 は盛り 1。8本の道 顆粒 → 分子層 は 7.14 のまま。登上線維は 1本で越える 2 × 閾値）
  mammal ：x1 ＋ 哺乳類の1本（【み】12-01 12:35、10 §10b・30 §4）
           苔状線維 → 顆粒 1本 ＝ 閾値 ÷ 3.5（【ネコ】Jörntell & Ekerot 2006：4本のうち 3.51 本そろって撃つ。CV 0.24）
           平行線維 → プルキンエ：応える線 15%（【ラット】Isope & Barbour 2002：最大 85% が応えない）・1本 ＝ 閾値 ÷ 150（同：平均の1本 約150本で −70mV から閾値。CV 0.85）
           赤核 → 下オリーブ 1本 ＝ --w-io（mV。【マウス】Garden 2017：数本で 約1〜1.5mV ⇒ 1本はそれ以下。ノブ）

使い方：python3 bench_cb.py [--mode now|x1|mammal] [--k 32] [--steps 3000] [--w-io 1.0] [--pn-hz 16.0] [--rn-hz 16.2] [--seed 0]
"""
import sys, os, math, argparse, time
import torch

TREE = os.environ.get("ANAPLEX_TREE", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TREE)
import torch_area as T   # noqa: E402

DT = 10.67
TH = 16.0 / 1.12
X_NEW = 16.0 / 1.12 / 2.0
W_INH_BU = T.W_INH * 4.0
K_NUC, K_NEW, K_MF = 64, 8, 4
P_PF = 0.145
PC_HZ = (80 * 46.5 + 76 * 40.2 + 32 * 38.0) / 188.0
TAU_NUC, TAU_X = 40.0, 15.0
PF_WIN = 12
LN_LTD, LN_LTP = math.log(0.80) / 50.0, math.log(1.05) / 50.0
W_MED, W_MEAN, W_LO, W_HI = 0.46 / 1.12, 1.0, 0.1 / 1.12, 6.0 / 1.12
RATIO = {"顆粒": 2991.0, "ゴルジ": 1.5, "分子層": 50.1, "小脳核": 1.0 / 17.4, "下オリーブ": 1.0 / 22.3}

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="now", choices=("now", "x1", "mammal"))
ap.add_argument("--k", type=int, default=32)
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--skip", type=int, default=500)
ap.add_argument("--w-io", type=float, default=1.0, help="mammal：赤核 → 下オリーブ 1本の mV")
ap.add_argument("--io-inh-x", type=float, default=1.0, help="小脳核の抑制 → 下オリーブ の1本の倍（0 で切る。分けるため）")
ap.add_argument("--io-inh-mem", type=float, default=0.0, help="小脳核の抑制 → 下オリーブ を膜に効く形に：下オリーブ1体へ入る抑制の線が全部 同じ歩に撃ったときの過分極 mV（線の数で割って1本に。K によらない。【マウス】Loyola 2023 の形・強さはノブ）。0 で前の割り算の形")
ap.add_argument("--w-io-cv", type=float, default=0.5, help="mammal：赤核 → 下オリーブ 1本の重さのばらつき CV（対数正規。0.5 は【C】）")
ap.add_argument("--io-stp-off", action="store_true", help="赤核 → 下オリーブ に皮質の人の短期の増減の表（くじの放出・辺ごとの型）を当てない。当てているのは【C】（下オリーブへ入る線の値は人・霊長類になし）")
ap.add_argument("--mli-hz", type=float, default=0.0, help="分子層の介在が入力なしで撃つ率 Hz（【ラット・切片】興奮の入力なしで撃つ Häusser & Clark 1997・体温近くで 10Hz 超、【み】12-05 03:02）。0 ＝ 自分で撃たない（前のまま）")
ap.add_argument("--pfmli-n", type=int, default=0, help="分子層の介在1体の平行線維の本数（ノブ：哺乳類でも数なし）。0 ＝ 網の 8本の道（盛り 7.14）のまま")
ap.add_argument("--pfmli-div", type=float, default=3.0, help="平行線維 → 介在 1本の平均 ＝ 閾値 ÷ これ（【ラット】1本の EPSC 70〜100pA・1本で撃ちうる ⇒ 1本 数 mV【計算・粗い】）。盛りなし・短期の表なし・CV 0.5【C】")
ap.add_argument("--mlipc-x", type=float, default=1.0, help="分子層 → プルキンエ 1本の倍（W_INH_BU × これ）。【マカク】介在1発で つながるプルキンエを 約0.025発 減らす（Herzfeld, Hall & Lisberger 2025 図4C を目で読んだ）に合わせるノブ")
ap.add_argument("--pc-alone-hz", type=float, default=0.0, help="プルキンエが入力なしで撃つ率 Hz（i0 を決める）。0 ＝ 前のまま 42.4（霊長類の全体の率を そのまま自分で撃つ分に当てた【C】）。全体を霊長類 42.4 に合わせるノブ")
ap.add_argument("--pf-max", type=float, default=0.0, help="平行線維の強まりの頭打ち（初めの重さの倍）。強まりの量 × (1 − 今の倍 ÷ これ)。弱まりはかけ算で 0 へ近づく（【ラット】Lev-Ram 2003：強まり 1.8〜2.5倍で頭打ち・弱まり 3回で頭打ち、【み】12-05 16:09）。0 ＝ 前のまま")
ap.add_argument("--err-loop", type=float, default=0.0, help="閉じた輪：誤りの前の窓の 小脳核 A−B（Hz）がこれに届くと誤りが消える。赤核の誤り ＝ ふだん ＋ (誤り − ふだん) × (1 − 学び ÷ これ)。0 ＝ 開いたまま。強さはノブ【C】（【み】12-05 16:09）")
ap.add_argument("--io-inh-tau", type=float, default=60.0, help="その過分極の戻り ms（【マウス】Loyola 2023：GABA が糸球体に 約60ms 留まる見込み）")
ap.add_argument("--pn-hz", type=float, default=16.0)
ap.add_argument("--rn-hz", type=float, default=16.2)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-learn", action="store_true", help="平行線維の学びを止める（分けるためだけ）")
ap.add_argument("--dcn-hz", type=float, default=0.0, help="小脳核（両方）が自分で撃つ速さ Hz（0 ＝ 網のまま撃たない）。【マカク】Uematsu & Tanaka 2021・Holdefer 2005")
ap.add_argument("--task", action="store_true", help="登上線維の学びと出口の中身の試し：橋核を半分ずつ A／B の塊で上げ、A のあいだだけ赤核を上げる（誤り）")
ap.add_argument("--block", type=int, default=47, help="--task の塊の歩数（47 ≒ 0.5秒）")
ap.add_argument("--pn-lo", type=float, default=8.0)
ap.add_argument("--rn-err", type=float, default=40.0)
ap.add_argument("--win", default="1,12", help="弱まりの窓（平行線維が登上線維の何歩前に届いたか、両端を含む）。1,12 ＝ 網（版98）／ 9,23 ＝【マカク】Medina & Lisberger 2008 の 250〜100ms 前")
ap.add_argument("--err-at", type=int, default=-1, help="--task：A の塊の何歩目に誤りを入れるか（-1 ＝ 塊のあいだずっと、前の形）")
ap.add_argument("--err-len", type=int, default=10, help="--task：誤りの長さ 歩（10 ≒ 100ms）")
ap.add_argument("--ltd-x", type=float, default=1.0, help="弱まりの量の倍（1 ＝ 網 ln(0.8)/50）")
ap.add_argument("--ltp-x", type=float, default=1.0, help="強まりの量の倍（1 ＝ 網 ln(1.05)/50）")
ap.add_argument("--golgi-hz", type=float, default=0.0, help="ゴルジが自分で撃つ率（入力なし）。【ラット・切片 35℃】9 ± 5Hz（Kanichay & Silver 2008）・2〜20Hz（Forti 2006）")
ap.add_argument("--golgi-mf", type=int, default=0, help="苔状線維 → ゴルジ の本数（1体あたり）。哺乳類でも数は分かっていない【C】")
ap.add_argument("--golgi-ahp", type=int, default=0, help="ゴルジが撃ったあと 苔状線維が効かない歩数。【ラット】約50ms（Kanichay & Silver 2008）⇒ 5")
ap.add_argument("--grgo-n", type=int, default=64, help="顆粒 → ゴルジ の本数（ゴルジ1体あたり）。64 ＝ 前の【C】／【ラット】上る軸索の接点 約400（Cesana 2013）")
ap.add_argument("--grgo-rat", action="store_true", help="顆粒 → ゴルジ 1本をラットの値に：電荷 55fC ÷ 苔状線維 155fC × 閾値 ÷ 4・CV 0.6（Cesana 2013）")
ap.add_argument("--gogr-n", type=int, default=64, help="ゴルジ → 顆粒 の本数（顆粒1体あたり）。64 ＝ 前の【C】（ゴルジ 48 なら全部）／【ラット】4〜8（Jakab & Hámori 1988 からの見積もり）")
ap.add_argument("--gogr-w", type=float, default=-1.0, help="ゴルジ → 顆粒 1発の分母への足し（-1 ＝ W_INH_BU）")
ap.add_argument("--golgi-ahp-mv", type=float, default=0.0, help="ゴルジが撃ったあとの過分極の深さ mV（【ラット】約 −80mV まで、Kanichay & Silver 2008 ⇒ 25 を試す【計算・粗い】）")
ap.add_argument("--golgi-ahp-tau", type=float, default=75.0, help="過分極の戻りの時定数 ms（【ラット】撃つ見込みが半分に戻るのに 52 ± 29ms ⇒ 52/ln2 ≒ 75【計算・粗い】）")
ap.add_argument("--golgi-tau", type=float, default=0.0, help="ゴルジの膜の時定数 ms（0 ＝ 網の 15ms【C】）。【ラット】入力抵抗 約0.5GΩ・容量 約100pF（Dieudonné 1998）⇒ 約50【計算】")
ap.add_argument("--grgo-div", type=float, default=0.0, help="顆粒 → ゴルジ 1本 ＝ 閾値 ÷ この数（0 ＝ --grgo-rat の 閾値÷4×55/155）。【ラット】過分極の底から閾値まで 約2pC ÷ 1本 55fC ⇒ 約36（Dieudonné 1998）")
ap.add_argument("--ecb", type=float, default=0.0, help="登上線維1回で 窓の中で撃った平行線維を一時に抑える割合（内因性カンナビノイド・前シナプス）。【ラット・切片 34℃】平行線維のはじけ（3〜7発）＋登上線維 3発で 42 ± 7%（Carey & Regehr 2009）【み】12-06 19:42「入れていいよ」。0 ＝ なし")
ap.add_argument("--ecb-tau", type=float, default=3.0, help="その抑えが戻る時定数 秒（【マカク】次の試行の下がりは 2.5秒で残り 6秒で消える、Yang & Lisberger 2014 ／【ラット】数秒、Brenowitz & Regehr 2005）")
ap.add_argument("--trial-dump", default="", help="試行ごとの値（誤りの前の窓のプルキンエ Hz・自分の複雑スパイクの有無、試行 × プルキンエ）を torch.save で書き出す先")
ap.add_argument("--ecb-n", type=int, default=1, help="抑えに要る 窓の中の発火の数（【ラット】はじけ 3〜7発。1歩 10.67ms に1発までなので 3 ＝ 窓の中 3歩で撃った線）")
ap.add_argument("--pf-fast-tau", type=float, default=0.0, help="平行線維の学びを 速く消える分にする時定数 秒（0 ＝ 網のまま 消えない）。【マカク】1回の学びは 2試行のうちに消える（Yang & Lisberger 2017）・1試行 約2秒以上 ⇒ 数秒")
ap.add_argument("--dcn-learn", action="store_true", help="苔状線維 → 小脳核の学び（【マウス】Person & Raman 2010・Pugh & Raman 2008・【ラット】Zhang & Linden 2006、10 §10b【み】12-03 07:49）")
ap.add_argument("--device", default="cpu", help="cpu ／ cuda（arkhe の GPU。配線は CPU で同じ乱数から作ってから移す）")
ap.add_argument("--pf-x", type=float, default=1.0, help="平行線維 → プルキンエ の初めの重さの倍（0 で切る。プルキンエの率のうち平行線維の分を測るため）")
ap.add_argument("--pf-per-pc", type=float, default=0.0, help="プルキンエ1体の平行線維の数を K によらず一定に（0 ＝ 前のまま 確率 0.145 × 顆粒の数 ⇒ K とともに増える）。K 32 の 0.145 なら 約13,900")
ap.add_argument("--cyc", type=int, default=1, help="小脳の皮質（顆粒・ゴルジ・分子層・プルキンエ）を 1歩の中で この数の周（1歩 ÷ これ ms）で回す。中の線（平行線維・顆粒→ゴルジ・顆粒→分子層・分子層→プルキンエ・ゴルジ→顆粒）は周ごと・外から来る線は 送り手ごとに でたらめな1周に届く・外へは 1歩に1回 撃ったか。不応期 3周（網と同じ）。1 ＝ 今まで（12-07【み】「数値の合わせ直しがどのくらい要るのか見てから」）")
ap.add_argument("--elem3", action="store_true", help="--cyc と一緒に：小脳の皮質の4型を 周ごとのコンダクタンスの膜（皮質の型3 と同じ式）にする。部品（膜の時定数・閾値・撃ったあとの谷・不応・線ごとの届いた1発の減り）は 哺乳類の細胞の性質の測り（【み】12-08 12:18、10 §10b・組み表_小脳の周_案 §3）。届いた1発は1回だけ届き 線の時定数で減る・外から来る線は 送り手ごとに でたらめな1周に届く・外へは 1歩に1回 撃ったか")
ap.add_argument("--e3-golgi-ahp", type=float, default=-1.0, help="--elem3：ゴルジが撃つたびに足す 遅い過分極のコンダクタンス（漏れの倍、逆転は谷 −80mV）。負 ＝ calib_golgi_e3 の値【計算】（苔状線維 4本で でたらめな時刻に 50%、Kanichay & Silver 2008）。0 ＝ なし")
ap.add_argument("--e3-golgi-noise", type=float, default=-1.0, help="--elem3：ゴルジの膜のゆらぎ（定常の SD、mV）。負 ＝ calib_golgi_e3 の値【計算】（自分で撃つ CV 9.7%%、35〜37℃、Forti 2006）。0 ＝ なし")
ap.add_argument("--e3-golgi-ahp-tau", type=float, default=75.0, help="--elem3：遅い過分極の戻りの時定数 ms。測りは無い（【ラット】撃つ見込みが半分に戻る 52 ± 29ms、Kanichay & Silver 2008 ⇒ 52/ln2【計算・粗い】）")
ap.add_argument("--e3-nmda", type=float, default=0.35, help="--elem3：苔状線維 → 顆粒 の NMDA。−82mV で 1発の電荷のうち NMDA の割合（【ラット P17〜30・33℃】ひとつずつの EPSC 35 ± 20%・はじけの中 39〜46%、Schwartz 2012）。0 ＝ なし")
ap.add_argument("--e3-set", default="", help="--elem3：部品を置き換えて試す（分けるためだけ）。例 顆粒.tm=7,ゴルジ.th=20")
ap.add_argument("--e3-ext", default="rand", choices=("rand", "c0"), help="--elem3：外から来る線（苔状線維・登上線維）が この歩のどの周に届くか。rand ＝ 送り手ごとに でたらめな1周（人は連続の時刻）／ c0 ＝ 歩の頭")
ap.add_argument("--e3-onebit", action="store_true", help="--elem3：前の渡し方に戻す（外へは 1歩に撃ったか 0／1）。既定は 1歩に撃った数を渡す（10 §4 の B、【み】12-08 19:02「変えて」。領野どうしは 1歩に1回のまま【み】19:22）")
ap.add_argument("--e3-acg", type=int, default=200, help="--elem3：撃ったあとの倍率（自己相関 ÷ 30〜50ms の平均）を出す体の数（型ごと）。マーモセットの倍率（Fakharian 2025）と比べる確かめ")
ap.add_argument("--io-osc", action="store_true", help="下オリーブが自分で揺れる【マカク】Turecek 2016（【み】12-01 20:40、10 §10b）")
A = ap.parse_args()
LN_LTD, LN_LTP = LN_LTD * A.ltd_x, LN_LTP * A.ltp_x
torch.set_grad_enabled(False)
g = torch.Generator().manual_seed(A.seed)
STP_PATH = os.path.join(TREE, "synapse_model_human.json")


def ln_w(n, med=W_MED, mean=W_MEAN, lo=W_LO, hi=W_HI):
    sig = math.sqrt(2.0 * math.log(mean / med))
    w = torch.exp(math.log(med) + sig * torch.randn(n, generator=g))
    for _ in range(64):
        bad = (w < lo) | (w > hi)
        if not bad.any():
            break
        w[bad] = torch.exp(math.log(med) + sig * torch.randn(int(bad.sum()), generator=g))
    return w.clamp(lo, hi)


def ln_cv(n, mean, cv):
    s2 = math.log(1 + cv * cv)
    return torch.exp(math.log(mean) - s2 / 2 + math.sqrt(s2) * torch.randn(n, generator=g))


def pick(ns, nt, k):
    """受け手1体は送り手の別々の k 体（切片にそれより少なければ全部）"""
    k = min(k, ns)
    src = torch.stack([torch.randperm(ns, generator=g)[:k].clone() for _ in range(nt)]).reshape(-1)   # clone：切り出しが元の randperm 全体を抱えたままにならないように
    return src, torch.arange(nt).repeat_interleave(k)


class Line:
    def __init__(self, name, src, tgt, n_tgt, w, gain, inh=False, stp=True):
        self.name, self.src, self.tgt, self.n_tgt, self.w, self.gain, self.inh = name, src, tgt, n_tgt, w, gain, inh
        z = torch.zeros(len(src), dtype=torch.bool)
        self.stp = None if (inh or not stp) else T.STP(len(src), z, z, STP_PATH, "cpu", g)
        self.t = 0

    def drive(self, fired_src):
        out = torch.zeros(self.n_tgt)
        e = torch.nonzero(fired_src[self.src] > 0).squeeze(1)
        if len(e):
            a = self.w[e] if self.stp is None else self.w[e] * self.stp.release_at(e, self.t)
            out.index_add_(0, self.tgt[e], a * fired_src[self.src][e])   # 1歩に 2発以上なら その数だけ（短期の増減は 1歩に1回引いた値を使い回す【C】）
        self.t += 1
        return out * self.gain


K = A.k
N = {"プルキンエ": K, "顆粒": int(round(K * RATIO["顆粒"])), "ゴルジ": max(1, int(round(K * RATIO["ゴルジ"]))),
     "分子層": int(round(K * RATIO["分子層"])), "下オリーブ": max(1, int(round(K * RATIO["下オリーブ"])))}
n_dcn = max(2, int(round(K * RATIO["小脳核"])))
N["小脳核の抑制"] = max(1, int(round(n_dcn * 0.5)))
N["小脳核"] = n_dcn - N["小脳核の抑制"]
N["橋核"] = max(1, int(round(N["顆粒"] * 23.085e6 / 101.0e9)))
N["赤核"] = 64
CELLS = ("顆粒", "ゴルジ", "分子層", "プルキンエ", "小脳核", "小脳核の抑制", "下オリーブ")
SRC = ("橋核", "赤核")

xg_all = X_NEW                      # now：小脳の全部の領野の入口の盛り
x1 = A.mode in ("x1", "mammal")
gain = lambda path8: X_NEW if (not x1 or path8) else 1.0   # x1：8本の道だけ盛る

L = []
# 苔状線維 → 顆粒（4本）
s, t = pick(N["橋核"], N["顆粒"], K_MF)
w = ln_cv(len(s), TH / 3.5, 0.24) if A.mode == "mammal" else ln_w(len(s))
# mammal：短期の減りを外す（【ネコ・生体】2発目の戻りの時定数 約8ms < 1歩 10.67ms、Jörntell & Ekerot 2006。網は皮質の人の ex→ex の表）
L.append(Line("苔状線維", s, t, N["顆粒"], w, gain(False), stp=(A.mode != "mammal")))
# 苔状線維 → ゴルジ（--golgi-mf 本）。【ラット・切片】1本 EPSP 8.5 ± 2.2mV・同時に4本で 50% 撃つ（Kanichay & Silver 2008）⇒ 1本 閾値 ÷ 4・CV 0.26
if A.golgi_mf > 0:
    s, t = pick(N["橋核"], N["ゴルジ"], min(A.golgi_mf, N["橋核"]))
    L.append(Line("橋核→ゴルジ", s, t, N["ゴルジ"], ln_cv(len(s), TH / 4.0, 0.26), 1.0))
# 顆粒 → ゴルジ（64本、【C】）
s, t = pick(N["顆粒"], N["ゴルジ"], A.grgo_n)
w = ln_cv(len(s), (TH / A.grgo_div) if A.grgo_div > 0 else (TH / 4.0 * 55.0 / 155.0), 0.6) if (A.grgo_rat or A.grgo_div > 0) else ln_w(len(s))
L.append(Line("顆粒→ゴルジ", s, t, N["ゴルジ"], w, 1.0 if x1 else X_NEW))
# 顆粒 → 分子層（8本の道）
if A.pfmli_n > 0:   # 平行線維 → 介在 をプルキンエと同じ形に（本数はノブ・1本は【ラット】、【み】12-05 03:02）
    s, t = pick(N["顆粒"], N["分子層"], A.pfmli_n)
    L.append(Line("顆粒→分子層", s, t, N["分子層"], ln_cv(len(s), TH / A.pfmli_div, 0.5), 1.0, stp=False))
else:
    s, t = pick(N["顆粒"], N["分子層"], K_NEW)
    L.append(Line("顆粒→分子層", s, t, N["分子層"], ln_w(len(s)), gain(True)))
# 平行線維 → プルキンエ（確率 P_PF。mammal は 15% だけ応える）
gm = torch.rand((N["プルキンエ"], N["顆粒"]), generator=g) < (A.pf_per_pc / N["顆粒"] if A.pf_per_pc > 0 else P_PF)
t_pf, s_pf = torch.nonzero(gm, as_tuple=True)
if A.mode == "mammal":
    w = ln_cv(len(s_pf), TH / 150.0, 0.85) * (torch.rand(len(s_pf), generator=g) < 0.15).float()
else:
    w = ln_w(len(s_pf))
PF = Line("平行線維", s_pf, t_pf, N["プルキンエ"], w, gain(False))
L.append(PF)
# 登上線維（プルキンエ1体に1本）。網：CF_W ＝ 2 × 閾値 ÷ 7.14（盛り込みで 2 × 閾値）
s, t = pick(N["下オリーブ"], N["プルキンエ"], 1)
CF = Line("登上線維", s, t, N["プルキンエ"], torch.full((len(s),), 2.0 * TH / X_NEW * (X_NEW if x1 else 1.0)), gain(False))
L.append(CF)
# 苔状線維の側枝 → 小脳核・小脳核の抑制（64）
for nm in ("小脳核", "小脳核の抑制"):
    s, t = pick(N["橋核"], N[nm], K_NUC)
    L.append(Line(f"橋核→{nm}", s, t, N[nm], ln_w(len(s)), gain(False)))
    s, t = pick(N["下オリーブ"], N[nm], K_NUC)
    L.append(Line(f"下オリーブ→{nm}", s, t, N[nm], ln_w(len(s)), gain(False)))
# 赤核 → 下オリーブ（64）
s, t = pick(N["赤核"], N["下オリーブ"], K_NUC)
w = ln_cv(len(s), A.w_io / 1.12, A.w_io_cv) if A.mode == "mammal" else ln_w(len(s))
L.append(Line("赤核→下オリーブ", s, t, N["下オリーブ"], w, gain(False), stp=not A.io_stp_off))
# 抑制の線（W_INH_BU を分母へ）
for nm, (a, b) in {"プルキンエ→小脳核": ("プルキンエ", "小脳核"), "プルキンエ→小脳核の抑制": ("プルキンエ", "小脳核の抑制"),
                   "分子層→プルキンエ": ("分子層", "プルキンエ"), "小脳核の抑制→下オリーブ": ("小脳核の抑制", "下オリーブ"),
                   "ゴルジ→顆粒": ("ゴルジ", "顆粒")}.items():
    k, wi = K_NUC, W_INH_BU
    if nm == "ゴルジ→顆粒":
        k, wi = A.gogr_n, (A.gogr_w if A.gogr_w >= 0 else W_INH_BU)
    if nm == "小脳核の抑制→下オリーブ":
        n_in = min(k, N[a])                         # 下オリーブ1体へ入る抑制の線の数（pick は送り手の数までしか引かない）
        wi = (A.io_inh_mem / 1.12 / n_in if A.io_inh_mem > 0 else W_INH_BU) * A.io_inh_x
    if nm == "分子層→プルキンエ":
        wi = W_INH_BU * A.mlipc_x
    s, t = pick(N[a], N[b], k)
    L.append(Line(nm, s, t, N[b], torch.full((len(s),), wi), 1.0, inh=True))
SRC_OF = {ln.name: ln.name.split("→")[0] for ln in L}
SRC_OF.update({"苔状線維": "橋核", "平行線維": "顆粒", "登上線維": "下オリーブ"})
TGT_OF = {ln.name: (ln.name.split("→")[1] if "→" in ln.name else None) for ln in L}
TGT_OF.update({"苔状線維": "顆粒", "平行線維": "プルキンエ", "登上線維": "プルキンエ"})

dec = {nm: math.exp(-DT / (TAU_NUC if nm == "プルキンエ" else TAU_X)) for nm in CELLS}
if A.golgi_tau > 0:
    dec["ゴルジ"] = math.exp(-DT / A.golgi_tau)
if A.io_osc:
    dec["下オリーブ"] = math.exp(-DT / 10.0)          # 【マカク】膜の時定数 10.0 ± 0.7ms（Turecek 2016）
IO_F, IO_AMP = 1.8, 3.0 / 1.12                         # 【マカク】1.8Hz・山から谷 6.0mV の半分（1.12mV ＝ 1）
vinf = 1.0 / (1.0 - math.exp(-(1000.0 / (A.pc_alone_hz if A.pc_alone_hz > 0 else PC_HZ)) / TAU_NUC))
i0 = {nm: 0.0 for nm in CELLS}
i0["プルキンエ"] = vinf * TH * (1.0 - dec["プルキンエ"])
if A.dcn_hz > 0:     # 小脳核が自分で撃つ：プルキンエと同じ形（抑えも入力も無ければ dcn_hz で閾値に届く）
    for nm in ("小脳核", "小脳核の抑制"):
        vi = 1.0 / (1.0 - math.exp(-(1000.0 / A.dcn_hz) / TAU_X))
        i0[nm] = vi * TH * (1.0 - dec[nm])
AHP_A = A.golgi_ahp_mv / 1.12
AHP_D = math.exp(-DT / A.golgi_ahp_tau)
R_CYC = max(1, A.cyc)
GROUP = ("顆粒", "ゴルジ", "分子層", "プルキンエ") if R_CYC > 1 else ()
INNER = {"顆粒→ゴルジ", "顆粒→分子層", "平行線維", "分子層→プルキンエ", "ゴルジ→顆粒"} if R_CYC > 1 else set()
DTC = DT / R_CYC
if R_CYC > 1 and A.golgi_ahp > 0:
    sys.exit("--cyc と --golgi-ahp（歩で数える過分極）は一緒に使えない")
def _rate_alone(i, dt=DT, ref=1):          # 入力なしのゴルジ1体の率（過分極ありの式で）。dt ＝ 刻み ms・ref ＝ 不応の刻み
    dd = math.exp(-dt / (A.golgi_tau if A.golgi_tau > 0 else TAU_X)); ad = math.exp(-dt / A.golgi_ahp_tau)
    c = a = 0.0; n = 0; last = -10 ** 9; nst = int(4000 * DT / dt)
    for k in range(nst):
        d = c + i
        if d - a > TH and k - last >= ref:
            n += 1; c = 0.0; a = AHP_A; last = k
        else:
            c = dd * d
        a *= ad
    return n * 1000.0 / (nst * dt)
if A.golgi_hz > 0:   # ゴルジが自分で撃つ（【ラット】Forti 2006：速いシナプス・mGluR・GABAB を止めても撃つ）。入力なしで golgi_hz になる i0 を探す
    lo, hi = 0.0, 3.0 * TH
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _rate_alone(mid) < A.golgi_hz else (lo, mid)
    i0["ゴルジ"] = 0.5 * (lo + hi)
    print(f"ゴルジの i0 {i0['ゴルジ']:.3f}（入力なしで {_rate_alone(i0['ゴルジ']):.1f}Hz）", flush=True)
if A.mli_hz > 0:     # 分子層の介在が自分で撃つ（【ラット】Häusser & Clark 1997）。入力なしで mli_hz になる i0 を探す
    def _rate_mli(i, dt=DT, ref=1):
        dd = math.exp(-dt / TAU_X); c = 0.0; n = 0; last = -10 ** 9; nst = int(4000 * DT / dt)
        for k in range(nst):
            d = c + i
            if d > TH and k - last >= ref:
                n += 1; c = 0.0; last = k
            else:
                c = dd * d
        return n * 1000.0 / (nst * dt)
    lo, hi = 0.0, 3.0 * TH
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _rate_mli(mid) < A.mli_hz else (lo, mid)
    i0["分子層"] = 0.5 * (lo + hi)
    print(f"分子層の i0 {i0['分子層']:.3f}（入力なしで {_rate_mli(i0['分子層']):.1f}Hz）", flush=True)
if R_CYC > 1:
    print(f"周 {R_CYC}（1周 {DTC:.2f}ms、網の Group2 と同じ形）：1歩前の発火（外の線・中の線とも）は どの周にも同じに効く・中の線は この歩の中で撃った送り手が 次の周から足される（歩の終わりまで残る）・周の中では積み上げない（持ち越しは 1歩ごと）・不応期 3周・外へは 1歩に1回 撃ったか。中の線 " + "・".join(sorted(INNER)), flush=True)
E3 = bool(A.elem3)
if E3 and R_CYC <= 1:
    sys.exit("--elem3 は --cyc 2 以上と一緒に")
if E3:
    # 型ごとの部品（組み表_小脳の周_案 §3。v は基準からの mV・閾値 th・戻り先 reset・不応 r 周・興奮の逆転 erev ＝ 基準から 0mV まで）
    #   顆粒【マウス P39・37℃】静止 −78.6・閾値 −36.5（Cathala 2003）⇒ th 42.1 ／ 谷は閾値の 23.4mV 下（Eshra 2019、P70〜80・36℃）／
    #        膜 3.0pF ÷ 1.48nS ＝ 2.0ms【計算】／ 最短の間隔 2.0ms（はじめの2発 495.5Hz、Eshra）⇒ 不応 2周
    #   ゴルジ【ラット P25・35℃】閾値 −55・谷 −80（Kanichay & Silver 2008）⇒ 基準を谷（−80）に：th 25・reset 0 ／ 膜 330MΩ × 37pF ＝ 12.2ms【計算】
    #        ⚠️ 室温の Dieudonné 1998 からは 50ms。不応は 未 ⇒ 3周【C】
    #   分子層【マウス P18〜30・室温】静止 −50.6・閾値 −39.7（全細胞の初め）・自発の谷 −55.4（閾値 −38.7 の 16.7mV 下）（Alexander 2019）⇒ th 10.9・reset −5.8 ／
    #        膜 1.3GΩ × 6.7pF ＝ 8.7ms【計算】（P18〜25・32℃、Rizza 2021）／ 不応 未 ⇒ 3周【C】
    #   プルキンエ【ラット P21〜23・30℃】閾値 −45.1（−70mV に止めて測った）・谷は閾値の 12.2mV 下（Kim 2012）⇒ 基準 −70：th 25.1・reset 12.9 ／
    #        膜 見かけの 64.6ms（P12〜21・23℃、Roth & Häusser 2001）・R × C 55ms【計算】（Kim 2012）⇒ 60ms【C、2つの間】／ 250Hz まで撃てる（McKay & Turner 2005）⇒ 不応 3周（3.2ms）【C、4ms 以下】
    #   抑制の逆転 ＝ 基準（E_GABA ≈ 静止、皮質と同じ扱い【ヒト】Liu 2022。小脳で同じかは未確かめ）
    PARTS = {"顆粒": dict(tm=2.0, th=42.1, reset=42.1 - 23.4, r=2, erev=78.6),
             "ゴルジ": dict(tm=12.2, th=25.0, reset=0.0, r=3, erev=80.0),
             "分子層": dict(tm=8.7, th=10.9, reset=10.9 - 16.7, r=3, erev=50.6),
             "プルキンエ": dict(tm=60.0, th=25.1, reset=25.1 - 12.2, r=3, erev=70.0)}
    for kv in filter(None, A.e3_set.split(",")):
        k_, v_ = kv.split("="); nm_, prm_ = k_.split(".")
        PARTS[nm_][prm_] = type(PARTS[nm_][prm_])(float(v_)) if prm_ != "r" else int(float(v_))
    # 線ごとの届いた1発の減り ms（受け手で測った値、組み表 §3）
    #   苔状線維 → 顆粒 0.79（1量子・速い 0.43ms 91%＋遅い 4.38、Cathala 2003）・苔状線維 → ゴルジ 1.6（Kanichay & Silver）・顆粒 → ゴルジ 1.3（Cesana 2013）・
    #   平行線維 → 分子層 0.7（Beierlein & Regehr 2006）・平行線維 → プルキンエ 11.1（大人のラット 32℃、Isope & Barbour 2002）・登上線維 6.4（Llano 1991）・
    #   分子層 → プルキンエ 10【C】（ラット 7〜13ms・温度不明、Vincent 1992 の要旨。⚠️ 体温近くの値なし）・
    #   ゴルジ → 顆粒 15.6【計算】（1本の半分になる時間 平均 10.8ms ÷ ln2、Crowley 2009）
    # 12-08 20時：登上線維 6.4 → 4.5ms【マウス P13〜22・30〜33℃・0.05Hz】Rudolph 2011 Neuron（doi 10.1016/j.neuron.2011.03.029。2Hz で 5.3ms）
    #             分子層 → プルキンエ 10.0 → 1.9ms【ラット P12・37℃・中の Cl 10mM（生理に近い）】Houston 2009 J Neurosci（doi 10.1523/JNEUROSCI.1670-09.2009。Cl 150mM で 2.7ms・室温では 10ms）⚠️ P12（若い）
    TAU_SYN = {"苔状線維": [(0.43, 0.914 * 0.94), (4.38, 0.086 * 0.94), (12.1, 0.06)], "橋核→ゴルジ": [(0.6, 0.79), (4.4, 0.21)], "顆粒→ゴルジ": [(1.3, 1.0)],
               "顆粒→分子層": [(0.7, 1.0)], "平行線維": [(11.1, 1.0)], "登上線維": [(4.5, 1.0)], "分子層→プルキンエ": [(1.9, 1.0)],
               "ゴルジ→顆粒": [(15.6, 1.0)]}
    #   2つの成分（山の割合）：苔状線維 → 顆粒 速い 0.43ms 91.4%・遅い 4.38ms（1量子、Cathala 2003 表1）＋ 溢れ（spillover）山の 6%・12.1ms【計算】
    #     （【ラット P25〜35・36℃】溢れは 山の 約6%（180pS ÷ 2.3nS）で 1発の電荷の半分、DiGregorio 2007 ⇒ 6% × τ ＝ 94% × 0.77ms の積分 ⇒ τ 12.1ms。
    #      ゆっくり上がる（山まで 1.6ms・半値幅 7.4ms、DiGregorio 2002）のは入れていない【C】）／ 苔状線維 → ゴルジ 0.6ms 79%・4.4ms 21%（Kanichay & Silver）
    E3_IN = [l for l in L if TGT_OF[l.name] in GROUP]
    E3_EXT = [l for l in E3_IN if l.name not in INNER]
    for l in E3_IN:
        if l.name not in TAU_SYN:
            sys.exit(f"--elem3：線 {l.name} の減りが無い")
    def _peak_mv(p, comps, g_unit=1e-4):   # 静止から 山 g_unit（成分の割合で分けた）の1発を、周の解き方そのままで受けたときの膜の山 mV
        G = [g_unit * fr for _, fr in comps]; v = 0.0; pk = 0.0
        for _ in range(int(200.0 / DTC)):
            ge = sum(Gk * ts / DTC * (1.0 - math.exp(-DTC / ts)) for Gk, (ts, _) in zip(G, comps))
            gt = 1.0 + ge; vi = p["erev"] * ge / gt
            v = vi + (v - vi) * math.exp(-DTC * gt / p["tm"])
            pk = max(pk, v)
            G = [Gk * math.exp(-DTC / ts) for Gk, (ts, _) in zip(G, comps)]
        return pk / g_unit
    # 網の重さ（閾値 TH に対する割合）→ 山のコンダクタンス：1発で静止から「重さ ÷ TH × その型の閾値」mV の山になるように【計算】（型が変わっても 線の重さと閾値の比を保つ）
    # 抑制：前の形（1発が その歩 10.67ms のあいだ 漏れの w 倍）と同じ積分 ⇒ 山 ＝ w × 10.67 ÷ Σ 割合 × τ【C】
    E3_CONV, E3_DEC, E3_AVG = {}, {}, {}
    for l in E3_IN:
        p = PARTS[TGT_OF[l.name]]; comps = TAU_SYN[l.name]
        for k, (ts, fr) in enumerate(comps):
            E3_DEC[(l.name, k)] = math.exp(-DTC / ts)
            E3_AVG[(l.name, k)] = fr * ts / DTC * (1.0 - math.exp(-DTC / ts))   # 周のあいだの平均 ÷ 周の頭の山（割合を含む）
        E3_CONV[l.name] = (DT / sum(fr * ts for ts, fr in comps)) if l.inh else (p["th"] / TH / _peak_mv(p, comps))
    print("型3 1発の平均の山（静止から mV、重さの平均 × 換算）：" + "・".join(
        f"{l.name} {float(l.w[l.w > 0].mean()) / TH * PARTS[TGT_OF[l.name]]['th']:.2f}" for l in E3_IN if not l.inh and bool((l.w > 0).any())), flush=True)
    E3_TH = {nm: torch.full((N[nm],), PARTS[nm]["th"]) for nm in GROUP}
    e3_v = {nm: torch.zeros(N[nm]) for nm in GROUP}
    e3_G = {(l.name, k): torch.zeros(l.n_tgt) for l in E3_IN for k in range(len(TAU_SYN[l.name]))}
    e3_prev = {nm: torch.zeros(N[nm]) for nm in GROUP}        # 1周前に撃った（次の周に中の線で届く）
    e3_ahp = torch.zeros(N["ゴルジ"]); E3_AHP_D = math.exp(-DTC / A.e3_golgi_ahp_tau)
    def _e3_rate(nm, i0v, ahp=0.0, n_ms=4000.0):  # 入力なしの1体の率（i0v は 定常の電位 mV ＝ 電流 × 漏れの抵抗）
        p = PARTS[nm]; v = 0.0; a = 0.0; last = -10 ** 9; n = 0; nst = int(n_ms / DTC)
        for k in range(nst):
            gt = 1.0 + a; vi = i0v / gt
            v = vi + (v - vi) * math.exp(-DTC * gt / p["tm"])
            a *= E3_AHP_D
            if v > p["th"] and k - last >= p["r"]:
                v = p["reset"]; last = k; n += 1; a += ahp
        return n * 1000.0 / (nst * DTC)
    def _i0_for(nm, hz, ah):
        lo_, hi_ = PARTS[nm]["th"] * 0.5, PARTS[nm]["th"] * 200.0
        for _ in range(50):
            mid = 0.5 * (lo_ + hi_)
            lo_, hi_ = (mid, hi_) if _e3_rate(nm, mid, ah) < hz else (lo_, mid)
        return 0.5 * (lo_ + hi_)
    # ゴルジの膜のゆらぎ σ と 遅い過分極 A（漏れの倍）【計算】：calib_golgi_e3.py（data/container_calib_golgi_e3_1208.txt）
    #   自分で撃つ 9.3Hz・CV 9.7%（35〜37℃、シナプスを止めても CV は変わらない、Forti 2006）・苔状線維 4本で でたらめな時刻に 50%（35℃、Kanichay & Silver 2008）
    #   ⟲ 12-08 16時の 雑音の無い素子での二分（A 15.4）は「周期の半分まで撃てない壁」になった ⇒ 膜のゆらぎを 測りの CV から入れて出し直した
    #   出した値：τa 75ms σ 3.25・A 13.68 ／ 40ms 3.94・18.02 ／ 20ms 3.38・49.42（どれも 9.3Hz・CV 約0.10・4本で 50%）
    #   確かめ：撃ってから 4本で撃つ割合が一番高い所の半分に戻るのは 約55〜60ms（【ラット】52 ± 29ms）
    GO_CAL = {75.0: (3.25, 13.682), 40.0: (3.94, 18.018), 20.0: (3.38, 49.424)}   # 戻りの時定数 τa（ms）→ (σ mV, A)。τa の測りは無い
    _cal = GO_CAL.get(float(A.e3_golgi_ahp_tau))
    if _cal is None:
        print(f"⚠️ 型3 ゴルジ：τa {A.e3_golgi_ahp_tau:g}ms の calib が無い（{sorted(GO_CAL)}）⇒ σ・A は --e3-golgi-noise・--e3-golgi-ahp で渡す（無ければ 0）", flush=True)
        _cal = (0.0, 0.0)
    E3_GO_AHP = _cal[1] if A.e3_golgi_ahp < 0 else A.e3_golgi_ahp
    E3_SIG = {nm: 0.0 for nm in GROUP}
    E3_SIG["ゴルジ"] = _cal[0] if A.e3_golgi_noise < 0 else A.e3_golgi_noise
    def _e3_rate_v(nm, i0v, ahp, sig, n=200, n_ms=3000.0):   # 膜のゆらぎありの率（n 体を並べて、calib と同じ式）
        p = PARTS[nm]; v = torch.zeros(n); a = torch.zeros(n); age = torch.full((n,), 99, dtype=torch.long); cnt = 0.0
        gen = torch.Generator().manual_seed(1); nst = int(n_ms / DTC)
        for k in range(nst):
            gt = 1.0 + a; vi = i0v / gt; e = torch.exp(-DTC * gt / p["tm"])
            v = vi + (v - vi) * e + sig * torch.sqrt(1 - e * e) * torch.randn(n, generator=gen)
            a = a * E3_AHP_D; age += 1
            f = (v > p["th"]) & (age >= p["r"])
            v = torch.where(f, torch.full_like(v, p["reset"]), v); a = a + ahp * f.float(); age = torch.where(f, torch.zeros_like(age), age)
            if k * DTC >= 500.0:
                cnt += float(f.sum())
        return cnt * 1000.0 / (n * (n_ms - 500.0))
    _i0_scalar = _i0_for
    def _i0_for(nm, hz, ah):
        if E3_SIG[nm] <= 0:
            return _i0_scalar(nm, hz, ah)
        lo_, hi_ = 0.0, PARTS[nm]["th"] * 20.0
        for _ in range(18):
            mid = 0.5 * (lo_ + hi_)
            lo_, hi_ = (mid, hi_) if _e3_rate_v(nm, mid, ah, E3_SIG[nm]) < hz else (lo_, mid)
        return 0.5 * (lo_ + hi_)
    if "ゴルジ" in GROUP:
        print(f"型3 ゴルジ：膜のゆらぎ σ {E3_SIG['ゴルジ']:.2f}mV・遅い過分極 1発ごと {E3_GO_AHP:.3f}（漏れの倍・戻り {A.e3_golgi_ahp_tau:g}ms）【計算 calib_golgi_e3】", flush=True)
    E3_I0 = {nm: 0.0 for nm in GROUP}
    for nm, hz in (("プルキンエ", (A.pc_alone_hz if A.pc_alone_hz > 0 else PC_HZ)), ("分子層", A.mli_hz), ("ゴルジ", A.golgi_hz)):
        if hz <= 0:
            continue
        ah = E3_GO_AHP if nm == "ゴルジ" else 0.0
        E3_I0[nm] = _i0_for(nm, hz, ah)
        _hz = _e3_rate_v(nm, E3_I0[nm], ah, E3_SIG[nm]) if E3_SIG[nm] > 0 else _e3_rate(nm, E3_I0[nm], ah)
        print(f"型3 {nm}：入力なしで {_hz:.1f}Hz になる定常の電位 {E3_I0[nm]:.2f}mV（閾値 {PARTS[nm]['th']}）", flush=True)
    # 苔状線維 → 顆粒 の NMDA【ラット P17〜30・33℃・Mg 1.5mM】Schwartz 2012：
    #   形 上がり 1.14ms・減り 8.10ms 64.12%＋37.0ms 35.88% ⇒ 上がりは入れず（1周ほど）電荷を保つ山にする【計算】
    #   Mg の外れ m(V)（Woodhull、C1 3.70mM・C2 0.033mM・δ_bind 0.34・δ_perm 0.47、z 2・33℃）。式の形は PDF の抜き出しで符号が落ちていた ⇒
    #     m(−80mV) 7.8%（本文）に合う並べ方 m ＝ (C1 e^{δb ζV} ＋ C2 e^{−δp ζV}) ÷ (同 ＋ Mg e^{−δb ζV}) を選んだ（ほかの並べ方は合わない、30 §4）【C】
    #   大きさ：−82mV で 1発の電荷の 35%（ひとつずつの EPSC 35 ± 20%、n 10）＝ --e3-nmda。著者の模型の φ 1.0 は 著者の AMPA の形（溢れが山の 0.34 倍）に結びつく
    #   逆転 ＝ AMPA と同じ（0mV）。【ヒト】顆粒の核の GRIN2C 49.5%・GRIN2A 86.4%（Kozareva 2021、data/human_cb_kozareva_grin_frac.csv）
    E3_NMDA = A.e3_nmda > 0 and "顆粒" in GROUP and any(l.name == "苔状線維" for l in E3_IN)
    if E3_NMDA:
        _tr, _nd = 1.14, [(8.10, 0.6412), (37.0, 0.3588)]
        _ts = [i * 0.01 for i in range(1, 20000)]
        _pk = max((1.0 - math.exp(-t / _tr)) * sum(d * math.exp(-t / tdd) for tdd, d in _nd) for t in _ts)
        _sc = sum(d * tdd * tdd / (tdd + _tr) for tdd, d in _nd) / (_pk * sum(d * tdd for tdd, d in _nd))   # 上がりを入れない分（使うのは表示だけ。大きさは電荷で決める）
        _zeta = 2 * 96485.0 / (8.314 * (273.15 + 33.0)) / 1000.0
        def _mg_unblock(v_abs, mg=1.5, c1=3.70, c2=0.033, db=0.34, dp=0.47):
            v_abs = torch.as_tensor(v_abs, dtype=torch.float32)
            a_ = c1 * torch.exp(db * _zeta * v_abs); b_ = c2 * torch.exp(-dp * _zeta * v_abs); c_ = mg * torch.exp(-db * _zeta * v_abs)
            return (a_ + b_) / (a_ + b_ + c_)
        # 大きさ：−82mV で NMDA の電荷 ÷ (NMDA ＋ AMPA（直＋溢れ）) ＝ --e3-nmda になる山【計算】（φ は著者の AMPA の形に結びつくので使わない）
        _qa = sum(fr * ts for ts, fr in TAU_SYN["苔状線維"]); _qn1 = sum(d * tdd for tdd, d in _nd) * float(_mg_unblock(-82.0))
        E3_N_AMP = A.e3_nmda / (1.0 - A.e3_nmda) * _qa / _qn1 * E3_CONV["苔状線維"]
        _phi = E3_N_AMP / _sc / E3_CONV["苔状線維"] / sum(fr for ts, fr in TAU_SYN["苔状線維"] if ts < 10.0)
        E3_N_DEC = [math.exp(-DTC / tdd) for tdd, _ in _nd]
        E3_N_AVG = [d * tdd / DTC * (1.0 - math.exp(-DTC / tdd)) for tdd, d in _nd]
        e3_N = [torch.zeros(N["顆粒"]) for _ in _nd]
        _m = _mg_unblock(torch.tensor([-80.0, -60.0, -40.0]))
        print(f"型3 苔状線維 → 顆粒 の NMDA：−82mV で電荷の {A.e3_nmda:.0%} ⇒ φ（Mg を外した山 ÷ 直の AMPA の山）{_phi:.2f}（Schwartz の模型は 1.0、AMPA の形が違う）・上がりを入れない分 山 {_sc:.3f} 倍・Mg の外れ −80/−60/−40mV で "
              + "／".join(f"{float(x):.1%}" for x in _m), flush=True)
    print("型3（--elem3）部品：" + "　".join(f"{nm} 膜 {p['tm']}ms・閾値 {p['th']}・戻り {p['reset']:.1f}・不応 {p['r']}周" for nm, p in PARTS.items())
          + "　／ 届いた1発の減り " + "・".join(f"{k} " + "+".join(f"{ts}ms×{fr:g}" for ts, fr in v) for k, v in TAU_SYN.items()) + f" ／ 外から来る線 {A.e3_ext}", flush=True)
    E3_NS = {nm: min(A.e3_acg, N[nm]) for nm in GROUP}
    E3_NC = max(1, (A.steps - A.skip) * R_CYC)
    e3_rast = {nm: torch.zeros((E3_NC, E3_NS[nm]), dtype=torch.bool) for nm in GROUP}   # 確かめ：体の一部の 周ごとの発火（撃ったあとの倍率）
go_ahp = torch.zeros(N["ゴルジ"])
go_age = torch.full((N["ゴルジ"],), 10 ** 6, dtype=torch.long)
carry = {nm: torch.zeros(N[nm]) for nm in CELLS}
fired = {nm: torch.zeros(N[nm]) for nm in CELLS + SRC}
refr = {nm: torch.full((N[nm],), 99, dtype=torch.long) for nm in GROUP}   # 周：撃ってからの周の数
cntd = fired                                                # 率を数える分（網と同じ 1歩に撃ったか）
spk_tot = {nm: 0.0 for nm in GROUP}; spk_steps = {nm: 0.0 for nm in GROUP}   # 周：撃った歩の中の発火の数
cnt = {nm: 0.0 for nm in CELLS + SRC}
gr_hist = torch.zeros(N["顆粒"], dtype=torch.long)   # 顆粒が撃った歩の跡（bit k ＝ k 歩前）
# 1歩に撃った数を渡す（B）：送り手（橋核・赤核）は自分の中で周ごとに撃ち、外へは 1歩に撃った数だけ渡す（周の位置は渡さない）
BURST = E3 and not A.e3_onebit
n_multi, n_fstep = {}, {}                             # 確かめ：撃った歩のうち 2発以上の割合
if BURST:
    # 橋核（苔状線維）：撃ってからの撃ちやすさ ＝【マーモセット】苔状線維（軸索）1,716本の 自己相関 ÷ 30〜50ms の平均 の中央（Fakharian 2025、
    #   data/marmoset_cb_afterspike_curves_fakharian.csv）の 10ms までの戻り（1 未満の所）。11〜40ms の 1 を越える肩は 課題の率の動きが混ざる見込み【見】⇒ 1 とする【C】
    _MF_LAG = [0.0819, 0.3333, 0.4582, 0.5639, 0.6488, 0.7229, 0.7970, 0.8704, 0.9393, 1.0]   # 1〜10ms
    def _mf_mult(age_cyc):                            # age：撃ってからの周（撃った周 ＝ 0）
        lag = age_cyc.float() * DTC
        i = (lag - 1.0).clamp(min=0.0)
        lo = i.floor().long().clamp(max=9); hi = (lo + 1).clamp(max=9); fr = (i - lo.float()).clamp(0.0, 1.0)
        tab = torch.tensor(_MF_LAG)
        m = tab[lo] * (1 - fr) + tab[hi] * fr
        return torch.where(lag < 1.0, torch.full_like(m, _MF_LAG[0]) * lag.clamp(min=0.0), m).where(lag < 10.0, torch.ones_like(m))
    def _mf_mult_f(age_cyc):                          # 同じ倍を ふつうの数で（割り戻しの計算用、GPU を呼ばない）
        lag = age_cyc * DTC
        if lag >= 10.0:
            return 1.0
        if lag < 1.0:
            return _MF_LAG[0] * lag
        i = lag - 1.0; lo = min(int(i), 9); hi = min(lo + 1, 9); fr = min(max(i - lo, 0.0), 1.0)
        return _MF_LAG[lo] * (1 - fr) + _MF_LAG[hi] * fr
    def _mf_scale(hz):                                # 戻りで減る分を割り戻し、平均の率を hz に保つ倍【計算】（くり返しの間隔の平均 ＝ 1/hz）
        lo_, hi_ = 1.0, 3.0
        for _ in range(30):
            mid = 0.5 * (lo_ + hi_); surv = 1.0; mean = 0.0
            for a in range(1, 20000):
                h = min(1.0, hz * DTC / 1000.0 * mid * _mf_mult_f(a))
                mean += surv * h * a * DTC; surv *= (1 - h)
                if surv < 1e-9:
                    break
            lo_, hi_ = (mid, hi_) if mean > 1000.0 / hz else (lo_, mid)
        return 0.5 * (lo_ + hi_)
    _MF_SC = {}
    src_age = {nm: torch.full((N[nm],), 10 ** 6, dtype=torch.long) for nm in SRC}
    def src_gen(nm, rate_hz):
        """送り手を周ごとに撃たせる。返す：この歩の発火の数・周ごとの発火（R_CYC × 体）。橋核は苔状線維の戻り、赤核は戻りなし（値なし【C】）"""
        rate_hz = torch.as_tensor(rate_hz, dtype=torch.float32).expand(N[nm]).clone()
        if nm == "橋核":
            for hz in set(float(x) for x in rate_hz.unique()):
                if hz > 0 and hz not in _MF_SC:
                    _MF_SC[hz] = _mf_scale(hz)
            sc = torch.tensor([_MF_SC.get(float(x), 1.0) for x in rate_hz])
        ras = torch.zeros((R_CYC, N[nm]))
        for c in range(R_CYC):
            src_age[nm] += 1
            p_ = rate_hz * DTC / 1000.0
            if nm == "橋核":
                p_ = p_ * sc * _mf_mult(src_age[nm])
            f = (torch.rand(N[nm], generator=g, device="cpu").to(DEV) < p_).float()
            src_age[nm] = torch.where(f > 0, torch.zeros_like(src_age[nm]), src_age[nm])
            ras[c] = f
        return ras.sum(0), ras
WIN_LO, WIN_HI = (int(x) for x in A.win.split(","))
gr_cnt_hist = torch.zeros((WIN_HI + 1, N["顆粒"]), dtype=torch.int16)   # 顆粒の 歩ごとの発火の数（k 歩前）
WIN_MASK = ((1 << (WIN_HI - WIN_LO + 1)) - 1) << WIN_LO
cf_age = torch.full((N["プルキンエ"],), 10 ** 6, dtype=torch.long)
w_pf0 = PF.w.sum().item()
# 小脳核の学び：はじけ（6歩に5発以上 ≒ 80Hz 以上【C】）の1発ごとに弱まり ln(0.814)/30/15（はじけ 150ms ≒ 15発を 30回で −18.6%）。
# 下ごしらえ pr（1発で +1・数百ms で消える ⇒ τ 200ms【C】）。小脳核が 23歩（≒250ms の過分極）以上黙ったあとの最初の1発（戻り）で
# 強まり G × pr（G ＝ 30回で +29.9% から はじけの弱まりを引いた分 ÷ 戻りの時の pr 約2.96【計算】）
DL = {nm: next(ln for ln in L if ln.name == f"橋核→{nm}") for nm in ("小脳核",)}
DL_W0 = {nm: ln.w.sum().item() for nm, ln in DL.items()}
dl_pr = {nm: torch.zeros(len(ln.w)) for nm, ln in DL.items()}
pn_hist = torch.zeros(N["橋核"], dtype=torch.long)
dcn_quiet = torch.zeros(N["小脳核"], dtype=torch.long)
DL_LTD = math.log(0.814) / 30.0 / 15.0
DL_G = (math.log(1.299) / 30.0 - math.log(0.814) / 30.0) / 2.96
DL_PRD = math.exp(-DT / 200.0)
n_dl_ltd = n_dl_ltp = 0
PF.w *= A.pf_x
PF_W0 = PF.w.clone()
w_pf0 = PF.w.sum().item()   # 重さの和の「初め」は --pf-x を掛けたあと（前は掛ける前で、和が ×pf-x に見えた）
PF_RESP = PF.w > 0; n_cs_pc = 0; n_ltd_resp = 0          # 応える線（mammal は 15%）・複雑スパイク1回で弱まる応える線を数える
pf_u = torch.zeros_like(PF.w)          # 速く消える分（重さの ln）
PF_L = PF.w.clone()                    # 学んだ重さ（内因性カンナビノイドの一時の抑えを掛ける前）
pf_e = torch.zeros_like(PF.w)          # 一時の抑え（ln）。登上線維1回ごとに ln(1 − ecb)・ecb-tau で戻る
ECB_LN = math.log(1.0 - A.ecb) if A.ecb > 0 else 0.0
ECB_D = math.exp(-DT / (A.ecb_tau * 1000.0)) if A.ecb > 0 else 1.0
n_ecb_resp = 0
PF_FD = math.exp(-DT / (A.pf_fast_tau * 1000.0)) if A.pf_fast_tau > 0 else 1.0
n_ltd = n_ltp = 0
p_src = {"橋核": A.pn_hz * DT / 1000.0, "赤核": A.rn_hz * DT / 1000.0}
dcn_trace = []
tk = {}
trials = []
own_cf_age = torch.full((N["プルキンエ"],), 99, dtype=torch.long)
gr_ab = torch.zeros(2, N["顆粒"])        # --task：顆粒ごとの A・B の塊での発火の数

print(f"形 {A.mode}{' ＋ 下オリーブの揺れ' if A.io_osc else ''}{f' ＋ 小脳核 自分で {A.dcn_hz}Hz' if A.dcn_hz else ''}{f' ＋ ゴルジ 自分で {A.golgi_hz}Hz・苔状線維 {A.golgi_mf}本・過分極 {A.golgi_ahp}歩' if (A.golgi_hz or A.golgi_mf or A.golgi_ahp) else ''}  赤核→下オリーブ {A.w_io}mV  K {K}  体：" + "・".join(f"{k} {v:,}" for k, v in N.items()) + f"  平行線維 {len(s_pf):,} 本", flush=True)
DEV = torch.device(A.device)
if DEV.type != "cpu":                              # 配線は CPU の同じ乱数で作り、ここで GPU へ移す
    _gdev = torch.Generator(device=DEV).manual_seed(A.seed + 1)   # 短期の増減のくじ（STP の binom）は GPU の乱数で
    def _mv(o, depth=0):
        if torch.is_tensor(o):
            return o.to(DEV)
        if isinstance(o, torch.Generator):
            return _gdev
        if isinstance(o, dict):
            return {k: _mv(v, depth) for k, v in o.items()}
        if isinstance(o, list) and depth < 3:
            return [_mv(v, depth + 1) for v in o]
        if depth < 4 and hasattr(o, "__dict__") and type(o).__module__ in (__name__, T.__name__):
            for k, v in list(vars(o).items()):
                setattr(o, k, _mv(v, depth + 1))
        return o
    for _k, _v in list(globals().items()):
        if _k.startswith("_") or _k in ("g", "A", "T", "torch", "math", "os", "sys", "time", "argparse", "DEV"):
            continue
        globals()[_k] = _mv(_v)
    torch.set_default_device(DEV)
IOH_D = math.exp(-DT / A.io_inh_tau)
io_h = torch.zeros(N["下オリーブ"])          # 小脳核の抑制が下オリーブの膜に作る過分極（撃つかの判定にだけ足す。持ち越しには入れない）
_MP = [l for l in L if l.name == "分子層→プルキンエ"][0]
mp_prev = torch.zeros(N["分子層"]); mp_a = 0.0; mp_b = 0.0; mp_pc = 0.0; mp_n = 0   # 介在1発のあと次の歩のつながるプルキンエ（霊長類の介在 → プルキンエの相互相関と比べる）
loop_sum = [0.0, 0.0]; loop_n = [0, 0]; loop_ema = [None, None]; err_scale = 1.0; es_sum = 0.0; es_n = 0
io_cnt = torch.zeros(N["下オリーブ"])          # 下オリーブ1体ごとの数（細胞ごとのばらつきを霊長類と比べる）
t0 = time.time()
DUTY = min(max(float(os.environ.get("ANAPLEX_DUTY", "0.95")), 0.05), 1.0)   # 休み：1歩ごとに GPU の終わりを待ち、かかった時間の (1/DUTY − 1) 倍休む（life.py と同じ・60_環境 11-10）
for step in range(A.steps):
    if DUTY < 1.0 and DEV.type != "cpu":
        torch.cuda.synchronize(); _ts = time.perf_counter()
    X = {nm: torch.zeros(N[nm]) for nm in CELLS}
    I = {nm: torch.zeros(N[nm]) for nm in CELLS}
    for ln in L:                                     # 1歩前の発火が届く
        if E3 and TGT_OF[ln.name] in GROUP:          # 型3：小脳の皮質へ入る線は 下の周の中で1発ずつ届ける（短期の増減を2度引かない）
            continue
        v = ln.drive(fired[SRC_OF[ln.name]])
        if A.io_inh_mem > 0 and ln.name == "小脳核の抑制→下オリーブ":
            io_h = io_h * IOH_D + v
            continue
        (I if ln.inh else X)[TGT_OF[ln.name]] += v
    new = {}
    src_next = {}
    for nm in CELLS:
        if nm in GROUP:
            continue
        d = carry[nm] + (X[nm] + i0[nm]) / (1.0 + I[nm])
        osc = IO_AMP * math.sin(2 * math.pi * IO_F * step * DT / 1000.0) if (A.io_osc and nm == "下オリーブ") else 0.0
        hyp = (go_ahp if (nm == "ゴルジ" and AHP_A > 0) else 0.0) + (io_h if (nm == "下オリーブ" and A.io_inh_mem > 0) else 0.0)
        f = (d + osc - hyp > TH).float()   # 過分極は撃つかの判定だけに（持ち越しには入れない）
        if nm == "ゴルジ" and AHP_A > 0:
            go_ahp = torch.where(f > 0, torch.full_like(go_ahp, AHP_A), go_ahp) * AHP_D
        if nm == "ゴルジ" and A.golgi_ahp > 0:      # 撃ったあとの過分極のあいだは撃たない（【ラット】約50ms）
            f = f * (go_age >= A.golgi_ahp).float()
            go_age = torch.where(f > 0, torch.zeros_like(go_age), go_age + 1)
        carry[nm] = torch.where(f > 0, torch.zeros_like(d), dec[nm] * d)
        if nm == "ゴルジ" and A.golgi_ahp > 0:      # 過分極のあいだは入力を持ち越さない
            carry[nm] = carry[nm] * (go_age >= A.golgi_ahp).float()
        new[nm] = f
    if E3:                                           # 型3 の素子で周を回す（--elem3）
        spk = {nm: torch.zeros(N[nm]) for nm in GROUP}
        # 外から来る線：1歩前に撃った送り手の1発を この歩の1周に届ける（送り手ごとに でたらめな周、または歩の頭）
        ext_c = {}
        for l in E3_EXT:
            sp = SRC_OF[l.name]
            if sp not in ext_c:
                ext_c[sp] = (torch.randint(0, R_CYC, (N[sp],), generator=g, device="cpu").to(DEV) if A.e3_ext == "rand"
                             else torch.zeros(N[sp], dtype=torch.long))
        for c in range(R_CYC):
            for key in e3_G:
                e3_G[key] = e3_G[key] * E3_DEC[key]
            if E3_NMDA:
                e3_N = [x * d for x, d in zip(e3_N, E3_N_DEC)]
            for l in E3_IN:
                sp = SRC_OF[l.name]
                if l.name in INNER:
                    src = e3_prev[sp]
                elif BURST:
                    # 領野どうしは 1歩に1回・渡すのは 撃った数だけ（周の位置は渡さない：1歩はハードの制約【み】10-11・10-14、10 §4）。
                    #   受け手の側で 送り手ごとに でたらめな周から 1周に1発ずつ置く【C】
                    k_ = c - torch.minimum(ext_c[sp], (R_CYC - fired[sp]).clamp(min=0).long())   # 歩の中に収まるよう始めを前へ
                    src = ((k_ >= 0) & (k_.float() < fired[sp])).float()
                else:
                    src = fired[sp] * (ext_c[sp] == c).float()
                if float(src.sum()) == 0.0:
                    continue
                t_keep = l.t
                kick = l.drive(src)
                l.t = t_keep                         # 短期の増減の時計は 1歩に1つ（周の終わりで進める）
                for k in range(len(TAU_SYN[l.name])):
                    e3_G[(l.name, k)] = e3_G[(l.name, k)] + kick * E3_CONV[l.name]
                if E3_NMDA and l.name == "苔状線維":
                    e3_N = [x + kick * E3_N_AMP for x in e3_N]
            for nm in GROUP:
                p = PARTS[nm]
                ge = torch.zeros(N[nm]); gi = torch.zeros(N[nm])
                for l in E3_IN:
                    if TGT_OF[l.name] != nm:
                        continue
                    for k in range(len(TAU_SYN[l.name])):
                        if l.inh:
                            gi = gi + e3_G[(l.name, k)] * E3_AVG[(l.name, k)]
                        else:
                            ge = ge + e3_G[(l.name, k)] * E3_AVG[(l.name, k)]
                if nm == "ゴルジ":
                    gi = gi + e3_ahp
                if nm == "顆粒" and E3_NMDA:
                    ge = ge + sum(x * av for x, av in zip(e3_N, E3_N_AVG)) * _mg_unblock(e3_v[nm] - p["erev"])
                gt = 1.0 + ge + gi
                vinf_ = (p["erev"] * ge + E3_I0[nm]) / gt
                _e = torch.exp(-DTC * gt / p["tm"])
                e3_v[nm] = vinf_ + (e3_v[nm] - vinf_) * _e
                if E3_SIG[nm] > 0:                   # 膜のゆらぎ（ゴルジ、calib_golgi_e3）
                    e3_v[nm] = e3_v[nm] + E3_SIG[nm] * torch.sqrt(1 - _e * _e) * torch.randn(N[nm], generator=g, device="cpu").to(DEV)
                f = (e3_v[nm] > E3_TH[nm]) & (refr[nm] >= p["r"])
                e3_v[nm] = torch.where(f, torch.full_like(e3_v[nm], p["reset"]), e3_v[nm])
                refr[nm] = torch.where(f, torch.zeros_like(refr[nm]), refr[nm] + 1)
                ff = f.float()
                if nm == "ゴルジ":
                    e3_ahp = e3_ahp * E3_AHP_D + E3_GO_AHP * ff
                spk[nm] += ff
                e3_prev[nm] = ff
                if step >= A.skip and E3_NS[nm] > 0:
                    e3_rast[nm][(step - A.skip) * R_CYC + c] = f[:E3_NS[nm]]
        for l in E3_IN:
            l.t += 1
        for nm in GROUP:
            f = (spk[nm] > 0).float()
            new[nm] = spk[nm].clone() if BURST else f    # 外へ：この歩に撃った数（B）／ 撃ったか（前の形）
            if step >= A.skip:
                n_multi[nm] = n_multi.get(nm, 0.0) + float((spk[nm] >= 2).sum()); n_fstep[nm] = n_fstep.get(nm, 0.0) + float(f.sum())
                spk_tot[nm] += float(spk[nm].sum()); spk_steps[nm] += float(f.sum())
    elif R_CYC > 1:                                  # 小脳の皮質を周で回す（網の torch_group2 _drive_core・within と同じ形）
        INL = [l for l in L if l.name in INNER]
        sofar = {nm: torch.zeros(N[nm]) for nm in GROUP}   # この歩の中で撃った（新しく）送り手（網の within − base_on）
        spk = {nm: torch.zeros(N[nm]) for nm in GROUP}
        dlast = {}
        for c in range(R_CYC):
            Xw = {nm: torch.zeros(N[nm]) for nm in GROUP}
            Iw = {nm: torch.zeros(N[nm]) for nm in GROUP}
            if c > 0:
                for ln in INL:
                    sp = SRC_OF[ln.name]
                    nw = sofar[sp] * (1.0 - (fired[sp] > 0).float())     # 1歩前にも撃った送り手は もう足してある
                    if float(nw.sum()) == 0.0:
                        continue
                    t_keep = ln.t
                    v = ln.drive(nw)
                    ln.t = t_keep                    # 短期の増減の時計は 1歩に1つ（上の 1歩前の分で進めた）
                    (Iw if ln.inh else Xw)[TGT_OF[ln.name]] += v
            for nm in GROUP:
                d = carry[nm] + (X[nm] + Xw[nm] + i0[nm]) / (1.0 + I[nm] + Iw[nm])
                hyp = go_ahp if (nm == "ゴルジ" and AHP_A > 0) else 0.0
                f = ((d - hyp > TH) & (refr[nm] >= 3)).float()
                refr[nm] = torch.where(f > 0, torch.zeros_like(refr[nm]), refr[nm] + 1)
                spk[nm] += f
                sofar[nm] = torch.maximum(sofar[nm], f)
                dlast[nm] = d
        for nm in GROUP:
            f = (spk[nm] > 0).float()
            if nm == "ゴルジ" and AHP_A > 0:
                go_ahp = torch.where(f > 0, torch.full_like(go_ahp, AHP_A), go_ahp) * AHP_D
            carry[nm] = torch.where(f > 0, torch.zeros_like(dlast[nm]), dec[nm] * dlast[nm])
            new[nm] = f                              # 外へは 1歩に1回 撃ったか（網の領野どうしと同じ）
            if step >= A.skip:
                spk_tot[nm] += float(spk[nm].sum()); spk_steps[nm] += float(f.sum())
    if not A.no_learn:                               # 平行線維の学び（網の _pf_learn と同じ）
        pf_now = fired["顆粒"] > 0
        cf_now = torch.zeros(N["プルキンエ"], dtype=torch.bool)
        cf_now[CF.tgt] = fired["下オリーブ"][CF.src] > 0
        gr_hist = ((gr_hist << 1) | pf_now.long()) & ((1 << 62) - 1)
        cf_age = torch.where(cf_now, torch.zeros_like(cf_age), cf_age + 1)
        ltd = cf_now[PF.tgt] & ((gr_hist[PF.src] & WIN_MASK) != 0)     # 窓の中で 1回でも届いた平行線維は 1回弱まる
        ltp = pf_now[PF.src] & (cf_age[PF.tgt] > PF_WIN)
        if A.pf_fast_tau > 0:
            _ltp_g = (1.0 - torch.exp(pf_u) / A.pf_max).clamp(min=0.0) if A.pf_max > 0 else 1.0
            pf_u = (pf_u + LN_LTD * ltd.float() + LN_LTP * ltp.float() * _ltp_g) * PF_FD
            PF_L = PF_W0 * torch.exp(pf_u)
        else:
            _ltp_g = (1.0 - PF_L / PF_W0.clamp(min=1e-30) / A.pf_max).clamp(min=0.0) if A.pf_max > 0 else 1.0
            PF_L = PF_L * torch.exp(LN_LTD * ltd.float() + LN_LTP * ltp.float() * _ltp_g)
        if A.ecb > 0:                                 # 一時の抑え（窓の中で ecb-n 回以上撃った線・登上線維の来た歩）
            if BURST:                                 # 窓の中の平行線維の 発火の数（1歩に 2発以上も数える。【ラット】3〜7発の はじけ、Carey & Regehr 2009）
                gr_cnt_hist = torch.roll(gr_cnt_hist, 1, 0); gr_cnt_hist[0] = fired["顆粒"].to(torch.int16)
                g_cnt = gr_cnt_hist[WIN_LO:WIN_HI + 1].sum(0)
            else:
                g_cnt = torch.zeros(N["顆粒"], dtype=torch.long)
                for k in range(WIN_LO, WIN_HI + 1):
                    g_cnt += (gr_hist >> k) & 1
            ecb_hit = cf_now[PF.tgt] & (g_cnt[PF.src] >= A.ecb_n)
            pf_e = (pf_e + ECB_LN * ecb_hit.float()) * ECB_D
            PF.w = PF_L * torch.exp(pf_e)
            if step >= A.skip:
                n_ecb_resp += int((ecb_hit & PF_RESP).sum())
        else:
            PF.w = PF_L
        if A.dcn_learn:
            pn_now = fired["橋核"] > 0
            pn_hist = ((pn_hist << 1) | pn_now.long()) & 63
            burst = torch.tensor([bin(int(v)).count("1") >= 5 for v in pn_hist]) & pn_now
            dq = fired["小脳核"] > 0
            reb = dq & (dcn_quiet >= 23)
            dcn_quiet = torch.where(dq, torch.zeros_like(dcn_quiet), dcn_quiet + 1)
            for nm, ln in DL.items():
                pre = pn_now[ln.src].float()
                dl_pr[nm] = dl_pr[nm] * DL_PRD + pre
                d = DL_LTD * burst[ln.src].float() + DL_G * dl_pr[nm] * reb[ln.tgt].float()
                ln.w = ln.w * torch.exp(d)
                if step >= A.skip:
                    n_dl_ltd += int(burst[ln.src].sum()); n_dl_ltp += int(reb[ln.tgt].sum())
        if step >= A.skip:
            n_ltd += int(ltd.sum()); n_ltp += int(ltp.sum())
            n_cs_pc += int(cf_now.sum()); n_ltd_resp += int((ltd & PF_RESP).sum())
    if A.task:
        blk = (step // A.block) % 2                    # 0 ＝ A（誤りあり）・1 ＝ B
        h = N["橋核"] // 2
        rate = torch.full((N["橋核"],), A.pn_lo)
        if blk == 0: rate[:h] = A.pn_hz
        else: rate[h:] = A.pn_hz
        if BURST:
            new["橋核"], src_next["橋核"] = src_gen("橋核", rate)
        else:
            new["橋核"] = (torch.rand(N["橋核"], generator=g, device="cpu").to(DEV) < rate * DT / 1000.0).float()
        ib = step % A.block
        err_on = blk == 0 and (A.err_at < 0 or A.err_at <= ib < A.err_at + A.err_len)
        if A.err_loop > 0 and A.err_at >= 0:      # 閉じた輪：誤りの前の窓の小脳核を塊ごとに集め、A−B の学びで誤りを減らす
            if A.err_at - WIN_HI <= ib <= A.err_at - WIN_LO:
                loop_sum[blk] += float(fired["小脳核"].mean()); loop_n[blk] += 1
            if ib == A.block - 1 and loop_n[blk] > 0:
                r_ = loop_sum[blk] / loop_n[blk] * 1000.0 / DT
                loop_ema[blk] = r_ if loop_ema[blk] is None else loop_ema[blk] + (r_ - loop_ema[blk]) / 5.0
                loop_sum[blk] = 0.0; loop_n[blk] = 0
            if loop_ema[0] is not None and loop_ema[1] is not None:
                err_scale = min(max(1.0 - (loop_ema[0] - loop_ema[1]) / A.err_loop, 0.0), 1.0)
            if step >= A.skip:
                es_sum += err_scale; es_n += 1
        rn = (A.rn_hz + (A.rn_err - A.rn_hz) * err_scale) if err_on else A.rn_hz
        if BURST:
            new["赤核"], src_next["赤核"] = src_gen("赤核", rn)
        else:
            new["赤核"] = (torch.rand(N["赤核"], generator=g, device="cpu").to(DEV) < rn * DT / 1000.0).float()
        if step >= A.skip:
            gr_ab[blk] += cntd["顆粒"]
        if A.err_at >= 0:     # 自分の登上線維が来てからの歩（下オリーブが撃った歩 0 ⇒ 次の歩にプルキンエへ届く）
            own_cf_age = torch.where(fired["下オリーブ"][CF.src] > 0, torch.zeros_like(own_cf_age), own_cf_age + 1)
        if step >= A.skip and A.err_at >= 0 and blk == 0:
            if ib == 0:
                trials.append([torch.zeros(N["プルキンエ"]), 0, torch.zeros(N["下オリーブ"], dtype=torch.bool), torch.zeros(N["プルキンエ"]), torch.zeros(N["プルキンエ"])])
            if trials and A.err_at - WIN_HI <= ib <= A.err_at - WIN_LO:
                trials[-1][0] = trials[-1][0] + cntd["プルキンエ"]; trials[-1][1] += 1
                ok_ = ((own_cf_age < 1) | (own_cf_age > 2)).float()      # 霊長類の単純スパイクの数え方：登上線維の歩と そのあとの止まり（10〜25ms）を除く
                trials[-1][3] = trials[-1][3] + cntd["プルキンエ"] * ok_; trials[-1][4] = trials[-1][4] + ok_
            if trials and A.err_at + 7 <= ib < A.err_at + 17:
                trials[-1][2] = trials[-1][2] | (fired["下オリーブ"] > 0)
        if step >= A.skip:
            ph = 0 if (step - A.skip) < (A.steps - A.skip) // 4 else (1 if (step - A.skip) >= 3 * (A.steps - A.skip) // 4 else -1)
            if ph >= 0:
                for nm in ("プルキンエ", "小脳核", "下オリーブ", "顆粒"):
                    tk[(ph, blk, nm)] = tk.get((ph, blk, nm), 0.0) + float(cntd[nm].mean())
                tk[(ph, blk, "n")] = tk.get((ph, blk, "n"), 0.0) + 1
                if A.err_at >= 0 and A.err_at - WIN_HI <= ib <= A.err_at - WIN_LO:   # 誤りの 窓ぶん前（弱まるはずの所）のプルキンエ
                    tk[(ph, blk, "pre")] = tk.get((ph, blk, "pre"), 0.0) + float(cntd["プルキンエ"].mean())
                    tk[(ph, blk, "npre")] = tk.get((ph, blk, "npre"), 0.0) + 1
                if A.err_at >= 0 and blk == 0 and A.err_at + 7 <= ib < A.err_at + 17:   # 誤りのあと 75〜175ms の複雑スパイク（Medina & Lisberger の窓）
                    tk[(ph, "cs")] = tk.get((ph, "cs"), 0.0) + float(fired["下オリーブ"].mean())
                if A.err_at >= 0 and blk == 1 and A.err_at + 7 <= ib < A.err_at + 17:
                    tk[(ph, "cs0")] = tk.get((ph, "cs0"), 0.0) + float(fired["下オリーブ"].mean())
                if ib == 0 and blk == 0:
                    pass
                    tk[(ph, "nA")] = tk.get((ph, "nA"), 0.0) + 1
    else:
        for nm in SRC:
            if BURST:
                new[nm], src_next[nm] = src_gen(nm, (A.pn_hz if nm == "橋核" else A.rn_hz))
            else:
                new[nm] = (torch.rand(N[nm], generator=g, device="cpu").to(DEV) < p_src[nm]).float()
    fired = new
    if BURST and step >= A.skip:
        for nm in src_next:
            n_multi[nm] = n_multi.get(nm, 0.0) + float((new[nm] >= 2).sum()); n_fstep[nm] = n_fstep.get(nm, 0.0) + float((new[nm] > 0).sum())
    cntd = fired
    if step >= A.skip:
        for nm in CELLS + SRC:
            cnt[nm] += float((cntd[nm] > 0).float().mean())     # 1歩に撃ったか（表の率は前と同じ意味）
        io_cnt += fired["下オリーブ"]
        _ms = mp_prev[_MP.src]
        mp_a += float((_ms * fired["プルキンエ"][_MP.tgt]).sum()); mp_b += float(_ms.sum())
        mp_pc += float(fired["プルキンエ"].mean()); mp_n += 1
        dcn_trace.append(float(fired["小脳核"].mean()))
    mp_prev = fired["分子層"].clone()
    if DUTY < 1.0 and DEV.type != "cpu":
        torch.cuda.synchronize(); time.sleep((time.perf_counter() - _ts) * (1.0 / DUTY - 1.0))

T_s = (A.steps - A.skip) * DT / 1000.0
print(f"回した {A.steps} 歩（{time.time() - t0:.0f}秒）・数えた {T_s:.1f} 秒")
TGT = {"顆粒": "人・霊長類なし", "プルキンエ": "【マカク】42.4", "下オリーブ": "【マカク】約1",
       "小脳核": "【マカク】歯状核 59.4", "分子層": "【マカク】例 約30〜40・【マウス・起】27 ± 23", "ゴルジ": "【マカク】休み 10 ± 4（腕の所）", "小脳核の抑制": ""}
NET = {"顆粒": 10.5, "プルキンエ": 40.1, "下オリーブ": 43.4, "小脳核": 25.0, "小脳核の抑制": 43.0, "分子層": 13.75}
for nm in CELLS + SRC:
    hz = cnt[nm] / (A.steps - A.skip) * 1000.0 / DT
    print(f"  {nm:8s} {hz:6.2f} Hz   網 {NET.get(nm, '')!s:>6}   的 {TGT.get(nm, '入力')}")
if E3:
    print("  型3：発火の数そのもの（Hz、周で数えた）" + "・".join(f"{nm} {spk_tot[nm] / ((A.steps - A.skip) * DT / 1000.0) / N[nm]:.1f}" for nm in GROUP)
          + "（【マカク】ゴルジ 12.5・分子層 20.8・プルキンエ 46.9（片葉の側、見つめる、Herzfeld & Lisberger）／【マーモセット】分子層 27・プルキンエ 52・顆粒の層の介在 12.5（Fakharian））")
    print("  型3 渡し方：" + ("1歩に撃った数（B、受け手で でたらめな周から 1周に1発）。撃った歩のうち 2発以上：" + "・".join(f"{nm} {n_multi.get(nm, 0) / max(1.0, n_fstep.get(nm, 0)):.1%}" for nm in list(GROUP) + list(SRC))
                         if BURST else "1歩に撃ったか（前の形、--e3-onebit）"))
    MARM = {"プルキンエ": "1ms 0.01・3ms 0.02・5ms 0.09・7ms 0.30・10ms 0.85・15ms 1.16・半分 9ms",
            "分子層": "1ms 0.04・2ms 0.16・3ms 0.38・5ms 0.56・半分 5ms", "ゴルジ": "10ms 0.14・20ms 0.48・30ms 0.82・半分 21ms（顆粒の層の介在）", "顆粒": "（霊長類に無い）"}
    for nm in GROUP:
        if E3_NS[nm] == 0:
            continue
        X_ = e3_rast[nm].float().cpu()                        # 周 × 体
        tot_ = X_.sum(0)
        okc = tot_ >= 20                                     # 20発以上の体だけ
        if int(okc.sum()) < 3:
            print(f"  型3 撃ったあとの倍率 {nm}：20発以上の体が {int(okc.sum())}（出せない）"); continue
        X_ = X_[:, okc]
        maxl = int(round(50.0 / DTC))
        ac = torch.stack([(X_[:-k] * X_[k:]).sum(0) if k > 0 else X_.sum(0) for k in range(maxl + 1)])   # lag × 体
        lo30 = int(round(30.0 / DTC))
        base = ac[lo30:maxl + 1].mean(0).clamp(min=1e-9)
        mult = (ac / base).median(1).values
        def at(ms):
            return float(mult[max(1, int(round(ms / DTC)))])
        half = next((k * DTC for k in range(1, maxl + 1) if float(mult[k]) >= 0.5), float("nan"))
        print(f"  型3 撃ったあとの倍率 {nm}（{int(okc.sum())}体・体ごとに割って中央）：1ms {at(1):.2f}・2ms {at(2):.2f}・3ms {at(3):.2f}・5ms {at(5):.2f}・7ms {at(7):.2f}・10ms {at(10):.2f}・15ms {at(15):.2f}・20ms {at(20):.2f}・30ms {at(30):.2f}・半分 {half:.1f}ms ／ 【マーモセット】{MARM[nm]}")
if R_CYC > 1:
    print("  周：撃った歩の中の発火の数（平均）" + "・".join(f"{nm} {spk_tot[nm] / max(spk_steps[nm], 1):.2f}" for nm in GROUP) + "（網は 1歩に1回 撃ったかだけを外へ渡す。上の率も 1歩に撃ったかで数える）")
if A.err_loop > 0 and es_n > 0:
    print(f"  閉じた輪：誤りの大きさ 平均 {es_sum / es_n:.2f}・終わり {err_scale:.2f}（1 ＝ 学ぶ前と同じ）・誤りの前の窓の小脳核 A {loop_ema[0]:.1f}・B {loop_ema[1]:.1f} Hz")
if A.pf_max > 0 and bool((PF_W0 > 0).any()):   # --pf-x 0 で線が無いときは出さない
    _m = PF_W0 > 0
    _rel = (PF.w[_m] / PF_W0[_m]).cpu()   # 応える線だけ（mammal は 85% が 0）
    print(f"  平行線維の重さ（初め比）：中央 {_rel.median().item():.3f}・99% {_rel.quantile(0.99).item() if _rel.numel() < 16_000_000 else float('nan'):.3f}・最大 {_rel.max().item():.3f}（強まりの頭打ち {A.pf_max}）")
if not A.no_learn and n_cs_pc > 0:
    _resp = int(PF_RESP.sum()) / N["プルキンエ"]
    if A.ecb > 0:
        print(f"  複雑スパイク1回で一時に抑える 応える平行線維（窓で {A.ecb_n} 発以上）：{n_ecb_resp / max(n_cs_pc, 1):.0f} 本／プルキンエ・抑え {A.ecb:.2f}・戻り {A.ecb_tau:g}秒・終わりの抑えの平均（応える線）{float(torch.exp(pf_e[PF_RESP]).mean()):.3f}")
    print(f"  複雑スパイク1回で弱まる 応える平行線維：{n_ltd_resp / n_cs_pc:.0f} 本／プルキンエ（応える線 {_resp:.0f} 本の {100 * n_ltd_resp / n_cs_pc / max(_resp, 1):.1f}%）・応える線の重さ（初め比）の平均 {float((PF.w[PF_RESP] / PF_W0[PF_RESP]).mean()):.3f}")
if mp_b > 0:
    _pbar = mp_pc / max(mp_n, 1)
    print(f"  介在1発のあと次の歩（{DT:.1f}ms）のつながるプルキンエ：減り {(_pbar - mp_a / mp_b):.4f} 発／介在1発（撃つ見込み {mp_a / mp_b:.3f} 対 ふだん {_pbar:.3f}）（【マカク】約0.025 発、Herzfeld, Hall & Lisberger 2025 図4C を目で読んだ・23組）")
_io = (io_cnt / max(A.steps - A.skip, 1) * 1000.0 / DT).cpu()
if len(_io) > 1:
    print(f"  下オリーブ1体ごと {len(_io)}体：中央 {_io.median().item():.2f}・平均 {_io.mean().item():.2f}・SD {_io.std().item():.2f}・CV {_io.std().item() / max(_io.mean().item(), 1e-9):.2f}・最小 {_io.min().item():.2f}・最大 {_io.max().item():.2f} Hz（【霊長類】細胞ごと 約0.9〜1.0・CV 約0.2〜0.3、Sedaghat-Nejad 2021 の平均 ± SE と数から【計算】）")
if A.dcn_learn:
    print(f"  苔状線維 → 小脳核の重さの和 {DL['小脳核'].w.sum().item() / DL_W0['小脳核']:.3f} 倍（初め比）・はじけの弱まり {n_dl_ltd:,} 回・戻りの強まり {n_dl_ltp:,} 回")
print(f"  平行線維の重さの和 {PF.w.sum().item() / max(w_pf0, 1e-9):.3f} 倍（初め比）・弱まり {n_ltd:,} 組・強まり {n_ltp:,} 組")
if A.task:
    print("  --task（初め 1/4 → 終わり 1/4、Hz）：A ＝ 誤りあり（赤核 %.0fHz）・B ＝ なし" % A.rn_err)
    for nm in ("顆粒", "プルキンエ", "小脳核", "下オリーブ"):
        r = {(ph, b): tk.get((ph, b, nm), 0.0) / max(tk.get((ph, b, "n"), 0.0), 1.0) * 1000.0 / DT for ph in (0, 1) for b in (0, 1)}
        print(f"    {nm:6s} A {r[(0,0)]:6.2f} → {r[(1,0)]:6.2f}   B {r[(0,1)]:6.2f} → {r[(1,1)]:6.2f}   A−B {r[(0,0)]-r[(0,1)]:+6.2f} → {r[(1,0)]-r[(1,1)]:+6.2f}")
    if A.err_at >= 0:
        for ph, nm in ((0, "初め"), (1, "終わり")):
            pre = {b: tk.get((ph, b, "pre"), 0.0) / max(tk.get((ph, b, "npre"), 0.0), 1.0) * 1000.0 / DT for b in (0, 1)}
            nA = max(tk.get((ph, "nA"), 0.0), 1.0)
            print(f"    {nm} 1/4：誤りの {WIN_HI}〜{WIN_LO} 歩前のプルキンエ A {pre[0]:6.2f}・B {pre[1]:6.2f}（A−B {pre[0]-pre[1]:+6.2f} Hz）"
                  f"・複雑スパイク（誤りのあと 75〜175ms、下オリーブ1体あたり）A {tk.get((ph, 'cs'), 0.0) / nA:.2f}・B {tk.get((ph, 'cs0'), 0.0) / nA:.2f} 回／塊（【マカク】ふだん 0.1・誤り 0.2〜0.5）")
    if A.err_at >= 0 and len(trials) > 2:
        # プルキンエごとに、自分の登上線維（下オリーブ CF.src）に複雑スパイクがあったかで分ける
        tt = [t for t in trials if t[1] > 0]
        SS = torch.stack([t[0] / t[1] * 1000.0 / DT for t in tt]).cpu()          # 試行 × プルキンエ
        CSp = torch.stack([t[2][CF.src] for t in tt]).cpu()                    # 試行 × プルキンエ（自分の下オリーブ）
        dS = SS[1:] - SS[:-1]
        d10 = dS[CSp[:-1]].tolist()
        d00 = dS[~CSp[:-1]].tolist()
        ss = list(range(len(tt))); cs = [int(c.any()) for c in CSp]
        mean = lambda x: sum(x) / len(x) if x else float("nan")
        sd = lambda x: (sum((v - mean(x)) ** 2 for v in x) / max(len(x) - 1, 1)) ** 0.5 if len(x) > 1 else float("nan")
        print(f"    試行ごと（Medina & Lisberger の形）：A の塊 {len(ss)}・複雑スパイクあり {sum(cs)}"
              f"（プルキンエごと・自分の登上線維）／ 次の塊の誤りの前の窓のプルキンエの変わり：あり の次 {mean(d10):+.2f} ± {sd(d10):.2f} Hz（{len(d10)}）・なし の次 {mean(d00):+.2f} ± {sd(d00):.2f} Hz（{len(d00)}）"
              f"（【マカク】あり の次 約 −12 spikes/s・なし の次 ほぼ 0）")
        # 平均への戻りを分ける：前の塊（自分の値）がその体の平均からどれだけずれていたか・次の塊がどれだけずれたか
        dev = SS - SS.mean(0, keepdim=True)
        pre1 = dev[:-1][CSp[:-1]].tolist(); pre0 = dev[:-1][~CSp[:-1]].tolist()
        nx1 = dev[1:][CSp[:-1]].tolist(); nx0 = dev[1:][~CSp[:-1]].tolist()
        print(f"    試行ごとの分け（その体の平均からのずれ Hz）：あり の塊 {mean(pre1):+.2f}・なし の塊 {mean(pre0):+.2f} ／ その次の塊 あり の次 {mean(nx1):+.2f} ± {sd(nx1):.2f}・なし の次 {mean(nx0):+.2f} ± {sd(nx0):.2f}"
              f"（次 − 平均で比べると 前の塊のずれ＝平均への戻り が入らない）")
        SX = torch.stack([t[3] / t[4].clamp(min=1) * 1000.0 / DT for t in tt]).cpu()   # 登上線維の歩と止まりを除いた数え
        dX = SX[1:] - SX[:-1]
        x1 = dX[CSp[:-1]].tolist(); x0 = dX[~CSp[:-1]].tolist()
        print(f"    試行ごと（登上線維の歩と その後 2歩を除いて数えた、霊長類の単純スパイクの数え方）：あり の次 {mean(x1):+.2f} ± {sd(x1):.2f}・なし の次 {mean(x0):+.2f} ± {sd(x0):.2f} Hz")
        # 塊ごとにまとめる：プルキンエどうしは塊ごとに一緒に揺れ（共通の揺れ）、複雑スパイクも塊ごとにほぼ全部か無しかなので、体の数で割った ± は狭すぎる
        se = lambda x: sd(x) / len(x) ** 0.5 if len(x) > 1 else float("nan")
        t1 = [float(dS[i][CSp[i]].mean()) for i in range(len(dS)) if bool(CSp[i].any())]
        t0 = [float(dS[i][~CSp[i]].mean()) for i in range(len(dS)) if bool((~CSp[i]).any())]
        mx = [float(dS[i][CSp[i]].mean() - dS[i][~CSp[i]].mean()) for i in range(len(dS)) if bool(CSp[i].any()) and bool((~CSp[i]).any())]
        print(f"    試行ごと（塊を1つと数える）：あり の次 {mean(t1):+.2f} ± SE {se(t1):.2f}（{len(t1)}塊）・なし の次 {mean(t0):+.2f} ± SE {se(t0):.2f}（{len(t0)}塊）"
              f" ／ 同じ塊の中で あり − なし {mean(mx):+.2f} ± SE {se(mx):.2f}（{len(mx)}塊、共通の揺れが消える）"
              f" ／ 塊ごとの平均の揺れ SD {float(SS.mean(1).std()):.1f}・塊の中の体どうし SD {float(SS.std(1).mean()):.1f} Hz")
        if A.trial_dump:
            torch.save({"SS": SS, "CS": CSp, "SX": SX}, A.trial_dump)
    if A.task:
        a, b = gr_ab[0], gr_ab[1]
        tot = a + b
        act = tot > 0
        si = ((a - b) / tot.clamp(min=1))[act]
        n = int(act.sum())
        print(f"    顆粒の A・B の分け（撃った顆粒 {n:,} 体 ＝ {n / N['顆粒'] * 100:.1f}%）：(A−B)/(A+B) が +0.8 以上 {float((si >= 0.8).float().mean()) * 100:.1f}%・−0.8 以下 {float((si <= -0.8).float().mean()) * 100:.1f}%・|.|<0.2 {float((si.abs() < 0.2).float().mean()) * 100:.1f}%")
