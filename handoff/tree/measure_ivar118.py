"""measure_ivar118 — 網の皮質の表現の体が 1歩に受ける 抑制（と興奮）の揺れが、ばらばらに届く場合の何倍か（arkhe の ~/anaplex で。保存しない・網のファイルは変えない）
  何のため（組み表_網の型3 §8、【み】12-16 03:45「両方平行で」）：試し台の切片では 表現が受ける抑制の揺れが ばらばらの 6.7倍（抑制の体が揃って撃つ）
    ⇒ 平均場（ソルバーの前提）が当たらなかった。網でも同じかを見る
  量：体ごとに 1歩の入力の 分散 ÷（平均 × 1発の大きさの実効値 Σa² ÷ Σa）。送り手がばらばらに撃てば 約1（送り手が1歩に1回までの分 少し下がる）
    1発の大きさ a ＝ 網の足し方と同じ（抑制 4 × 重さ × 短期の増減 × 送る側の倍 × 恒常性の倍 ／ 興奮 c_exc × 重さ × …）・樹状突起へ着く抑制（SST・LAMP5）は除く（細胞体の抑制だけ）
    1歩の入力 ＝ 型3 の最後の周に届いた分の和（1歩前の送り手 ＋ 歩の中の新しい分）
  温めは ふだんの道（1歩まるごとグラフ）・記録の間だけ 周ごとの道（1歩 約0.27秒、版118d と同じ動き）
    ⚠️ 12-16 04:30 の初版は 始めから周ごとの道で 8歩目 0.54秒 ⇒ 守りが止めた ⇒ 温めは速い道で
  python3 measure_ivar118.py [温め=300] [記録=300]   （コンテナ：--test ⇒ CPU・相手 200）
"""
import os, sys, time
import numpy as np, torch
import babble as B, brainstem as BS, torch_area as T, torch_brain as TB, life as L
from torch_brain import Brain, NAMES, PRIOR_TYPE

if B.VERSION != 118:
    sys.exit(f"⚠️ 版 {B.VERSION}：この道具は版118 のため")
TEST = "--test" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
WARM = int(args[0]) if args else 300
NS = int(args[1]) if len(args) > 1 else 300
if TEST:
    B.DEV = "cpu"
dev = B.DEV
torch.manual_seed(0)
b = Brain(T.Prior.load("prior_v1.npz", dev=dev), n_partner=(200 if TEST else 9100), hippo_scale=20.0, n_ear=B.N_EAR, dev=dev)
b.bs.set_state(BS.WAKE)
life = B.life_of(b, True, np.random.default_rng(0), np.random.default_rng(1))
g = b.g
ch = torch.cat([torch.arange(int(b.off_ch[NAMES.index(nm)]), int(b.off_ch[NAMES.index(nm)]) + b.n[nm], device=dev)
                for nm in NAMES if PRIOR_TYPE.get(nm) == "皮質"])
rows = g.rep_i[ch]
import torch_group2 as G2
print(f"版 {B.VERSION} ／ 温めは速い道・記録は周ごとの道 ／ 温め {WARM}・記録 {NS} 歩 ／ 皮質の表現の体 {len(ch)}体", flush=True)
last = {}
_orig = g._cx3_pass


def _hook(first, exc, exc_mod, ihn, ihs, p, I):
    ih = ihn if ihs is None else ihs
    last["e"] = (exc, exc_mod)        # 周ごとに新しく作られる値 ⇒ 写さずに持つ（最後の周が残る）
    last["i"] = ih
    return _orig(first, exc, exc_mod, ihn, ihs, p, I)


g._cx3_pass = _hook
rec_e = torch.zeros((NS, len(ch)), device=dev)
rec_i = torch.zeros((NS, len(ch)), device=dev)
t0 = time.time()
for i in range(WARM + NS):
    if i == WARM:                      # 記録の間だけ 周ごとの道（型3 の関数を外から見るため）
        G2.CX3F = False; G2.CX3G = False
        g._graphs.clear()
    life.step()
    if (i + 1) % 100 == 0:
        L.beat()
        print(f"  {'温め' if i < WARM else '記録'} {i + 1} 歩（暮らし込み {(time.time() - t0) / (i + 1) * 1000:.1f}ms/歩）", flush=True)
    if i >= WARM:
        ex, em = last["e"]
        rec_e[i - WARM] = (ex - em)[g.rep_i[ch]]
        rec_i[i - WARM] = last["i"][rows]
L.beat()
# 1発の大きさ（網の足し方と同じ形）。受け手ごとに Σa・Σa²（抑制は細胞体へ着く分だけ）
n_r = g.n_recv_all
tgt = torch.zeros(n_r, dtype=torch.bool, device=dev); tgt[rows] = True
pos = torch.full((n_r,), -1, dtype=torch.long, device=dev); pos[rows] = torch.arange(len(rows), device=dev)
S1i = torch.zeros(len(rows), device=dev, dtype=torch.float64); S2i = torch.zeros_like(S1i)
S1e = torch.zeros_like(S1i); S2e = torch.zeros_like(S1i)
sc = g.scale if torch.is_tensor(g.scale) else torch.full((n_r,), float(g.scale), device=dev)
su = g.scale_up if torch.is_tensor(g.scale_up) else torch.full((n_r,), float(g.scale_up), device=dev)
dend = getattr(g, "cx3_dend_send", None)
reo = getattr(g, "cx3_re_row", None)
ampb = g._amp_buf if g.stp is not None else None
E = len(g.w)
for a_ in range(0, E, 1 << 24):
    b_ = min(E, a_ + (1 << 24))
    re_ = g.e_recv[a_:b_].long()
    m = tgt[re_]
    if not bool(m.any()):
        continue
    idx_ = torch.nonzero(m).squeeze(1) + a_
    re_ = g.e_recv[idx_].long(); se_ = g.e_src[idx_].long(); ie = g.e_inh[idx_].bool()
    amp = torch.where(ie, torch.full_like(g.w[idx_], 4.0), g.c_exc[re_]) * g.w[idx_]
    if ampb is not None:
        amp = amp * ampb[idx_]
    amp = (amp * g.send_gain[se_]).double()
    ai = amp * sc[re_].double()
    ae = amp * (sc[re_] * su[re_]).double()
    mi = ie.clone()
    if dend is not None and reo is not None:
        mi = mi & ~(dend[se_] & reo[re_])
    me = ~ie & ~g.mod_send[se_]
    p_ = pos[re_]
    S1i.index_add_(0, p_[mi], ai[mi]); S2i.index_add_(0, p_[mi], ai[mi] ** 2)
    S1e.index_add_(0, p_[me], ae[me]); S2e.index_add_(0, p_[me], ae[me] ** 2)
    L.beat()


def ratio(rec, S1, S2):
    x = rec.double()
    mu, var = x.mean(0), x.var(0)
    aeff = S2 / S1.clamp(min=1e-30)
    ok = (mu > 0) & (S1 > 0)
    r = (var / (mu * aeff).clamp(min=1e-30))[ok]
    return r.cpu().numpy(), float(mu[ok].mean()), float(aeff[ok].mean()), int(ok.sum())


for nm, rec, S1, S2 in (("抑制（細胞体へ）", rec_i, S1i, S2i), ("興奮（調整を除く）", rec_e, S1e, S2e)):
    r, mu, ae, n = ratio(rec, S1, S2)
    if n == 0:
        print(f"{nm}：入力のある体なし", flush=True); continue
    print(f"{nm}：体 {n}・1歩の入力の平均 {mu:.3g}・1発の実効の大きさ {ae:.3g} ／ 分散 ÷ ばらばらの分散：中央 {np.median(r):.2f}・"
          f"平均 {r.mean():.2f}・10% {np.percentile(r, 10):.2f}・90% {np.percentile(r, 90):.2f}", flush=True)
print("読み方：約1 ＝ ばらばらに届く（平均場の前提どおり）。1 より大きいほど 塊で届く。試し台の切片（12-16）は 抑制 6.7・興奮 1.0（周ごとの値）", flush=True)
