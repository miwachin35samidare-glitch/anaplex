"""measure_isi118 — 網の 表現の体 の短い間隔（3.4ms 未満・10.7ms 未満）を 人（Kyzar 2024）と並べる（arkhe の ~/anaplex で。保存しない・網のファイルは変えない）
  何のため（組み表_網の型3 §7、【み】12-13 22:12）：海馬・扁桃体は 素子の規則が皮質と同じ手書きの式で、人の値がある ⇒ 人と違えば型3 へ（焼く前に）
  python3 measure_isi118.py [温め=300] [記録=1000]   （コンテナ：python3 measure_isi118.py 3 5 --test ⇒ CPU・相手 200）
  休み：暮らし（life.step）の休み ANAPLEX_DUTY と止め ANAPLEX_BRAKE がそのまま効く。軽く回すなら ANAPLEX_DUTY=0.5
  撃った時刻：Group2 の周の印（cbits、1周 1.067ms）⇒ 3.4ms 未満 ＝ 3周以内・10.7ms 未満 ＝ 10周以内
  人の値【ヒト】Kyzar 2024（DANDI 000469、てんかんの人・課題中、台帳_人の値）：皮質 939体の 3.4ms 未満 1Hz 未満 0.27%・1〜5Hz 0.67%・5〜10Hz 1.04%・10〜20Hz 1.71%・20Hz 以上 3.19%。
    海馬・扁桃体も同じ形（同じ台帳の行）。⚠️ 人の記録は仕分けで 2ms 未満が少なめに出る
"""
import sys, time, numpy as np, torch
import babble as B, brainstem as BS, torch_area as T, torch_brain as TB, life as L
from torch_brain import Brain, NAMES, PRIOR_TYPE

if B.VERSION != 118:
    sys.exit(f"⚠️ 版 {B.VERSION}：この道具は版118 のため")
TEST = "--test" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
WARM = int(args[0]) if args else 300
NS = int(args[1]) if len(args) > 1 else 1000
if TEST:
    B.DEV = "cpu"
dev = B.DEV
torch.manual_seed(0)
b = Brain(T.Prior.load("prior_v1.npz", dev=dev), n_partner=(200 if TEST else 9100), hippo_scale=20.0, n_ear=B.N_EAR, dev=dev)
b.bs.set_state(BS.WAKE)
life = B.life_of(b, True, np.random.default_rng(0), np.random.default_rng(1))
g = b.g
HIPPO = ("歯状回", "CA3", "CA1", "嗅内浅", "嗅内深") + TB.HP107
GROUPS = {"皮質": [nm for nm in NAMES if PRIOR_TYPE.get(nm) == "皮質"],
          "海馬": [nm for nm in NAMES if nm in HIPPO],
          "扁桃体（基底外側）": [nm for nm in NAMES if nm in TB.BLA]}
idx = {}
for k, nms in GROUPS.items():
    ii = []
    for nm in nms:
        o0 = int(b.off_ch[NAMES.index(nm)]); ii.append(torch.arange(o0, o0 + b.n[nm], device=dev))
    idx[k] = torch.cat(ii) if ii else torch.zeros(0, dtype=torch.long, device=dev)
import torch_group2 as _G2
print(f"版 {B.VERSION} ／ ANAPLEX_CX3={'1' if _G2.CX3 else '0'}・CX3T={'1' if TB.CX3T else '0'} ／ 温め {WARM}・記録 {NS} 歩 ／ "
      + "・".join(f"{k} {len(v)}体" for k, v in idx.items()), flush=True)
R = g.recur
# 周の印は 記録の歩ぶん GPU の置き場所へ写すだけ（歩ごとに GPU を待たない。12-13 の初版は 周ごとに待って 1歩 0.64秒 ⇒ 守りで止まった）
allv = torch.cat([v for v in idx.values()])
rec = torch.zeros((NS, len(allv)), dtype=torch.int32, device=dev)
t0 = time.time()
for i in range(WARM + NS):
    life.step()
    if (i + 1) % 200 == 0:
        L.beat()
        print(f"  {'温め' if i < WARM else '記録'} {i + 1} 歩（暮らし込み {(time.time() - t0) / (i + 1) * 1000:.1f}ms/歩）", flush=True)
    if i >= WARM:
        rec[i - WARM] = g._gp_state()["cbits"][allv]
bits_all = rec.cpu().numpy()
del rec
st = {}
o = 0
for k, v in idx.items():
    bk = bits_all[:, o:o + len(v)].astype(np.int64); o += len(v)
    n_c = len(v)
    last = np.full(n_c, -10 ** 9, dtype=np.int64)
    s = dict(n=np.zeros(n_c), le3=np.zeros(n_c), le10=np.zeros(n_c), isi=np.zeros(n_c))
    for t_ in range(NS):
        row = bk[t_]
        if not row.any():
            continue
        for c in range(R):
            f = ((row >> c) & 1) > 0
            if not f.any():
                continue
            t = t_ * R + c
            d = t - last
            had = f & (last > -10 ** 8)
            s["isi"] += had; s["le3"] += had & (d <= 3); s["le10"] += had & (d <= 10)
            s["n"] += f
            last = np.where(f, t, last)
    st[k] = s
dur_s = NS * 10.67 / 1000.0
HUM = {"1Hz 未満": 0.27, "1〜5Hz": 0.67, "5〜10Hz": 1.04, "10〜20Hz": 1.71, "20Hz 以上": 3.19}
BANDS = [("1Hz 未満", 0, 1), ("1〜5Hz", 1, 5), ("5〜10Hz", 5, 10), ("10〜20Hz", 10, 20), ("20Hz 以上", 20, 1e9)]
print(f"\n記録 {NS} 歩（{dur_s:.1f}秒）。3.4ms 未満 ＝ 3周以内・10.7ms 未満 ＝ 10周以内（間隔の数の割合）。人 ＝ Kyzar 2024 の皮質 939体（海馬・扁桃体も同じ形）")
for k, s in st.items():
    if len(idx[k]) == 0:
        continue
    rate = s["n"] / dur_s; le3 = s["le3"]; le10 = s["le10"]; n_isi = s["isi"]
    print(f"  {k}（{len(rate)}体・率 中央 {np.median(rate):.2f}Hz・平均 {rate.mean():.2f}Hz）")
    for nm_, lo, hi in BANDS:
        m = (rate >= lo) & (rate < hi)
        ni = n_isi[m].sum()
        if m.sum() == 0:
            continue
        p3 = 100 * le3[m].sum() / max(ni, 1); p10 = 100 * le10[m].sum() / max(ni, 1)
        print(f"    {nm_:9s} {int(m.sum()):6d}体・間隔 {int(ni):8d}：3.4ms 未満 {p3:6.2f}%（人 {HUM[nm_]}%）・10.7ms 未満 {p10:6.2f}%")
