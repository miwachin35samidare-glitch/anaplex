"""measure_pfin116 — 平行線維 → プルキンエを 網の中（Group2 の辺・周ごと・撃った送り手だけ・グラフの中）へ移したときの 1歩の時間を測る
  （12-06【み】20:21「皮質は疎でやってるのに小脳はやってないの？」・20:29「じゃあ測って」。arkhe の ~/anaplex で。保存しない・網のファイルは変えない）
  ANAPLEX_OCC=0 python3 measure_pfin116.py [温め=2000] [記録=300]（ふさがり（版104）は A・B とも切って比べる）
  （コンテナ：python3 measure_pfin116.py 20 10 --test ⇒ CPU・相手 200）
  A：今の網のまま 記録の歩を測る（平行線維は 1歩に1回・網の外の下からの線）
  B：平行線維の線を 網の中の辺に足し（重さはそのまま・網の外の分は重さ 0 にして入力は二重にしない）、温め 300歩のあと 記録の歩を測る
     ⚠️ 網の外の平行線維の道は 重さ 0 で回り続ける（その分の時間は B に残る ⇒ 本当に移せば その分だけ減る）
     ⚠️ 平行線維 → 分子層・分子層 → プルキンエ は移していない（平行線維 → プルキンエ が線の大半）
  休み：暮らし（life.step）の休み ANAPLEX_DUTY（既定 0.95 ＝ 5% 空ける）と止め ANAPLEX_BRAKE がそのまま効く。軽く回すなら ANAPLEX_DUTY=0.5
  時間は 1歩ぜんぶ（Brain.step）の前後で GPU を待って取る（休みは入らない）
"""
import sys, time, numpy as np, torch
import babble as B, brainstem as BS, torch_area as T, torch_brain as TB, life as L
from torch_brain import Brain, NAMES, PF_KEY

if B.VERSION not in (114, 115, 116):
    sys.exit(f"⚠️ 版 {B.VERSION}：この道具は版114〜116 の網のため")
TEST = "--test" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
WARM = int(args[0]) if args else 2000
NS = int(args[1]) if len(args) > 1 else 300
if TEST:
    B.DEV = "cpu"
dev = B.DEV
cuda = str(dev).startswith("cuda")


def sync():
    if cuda:
        torch.cuda.synchronize()


torch.manual_seed(0)
b = Brain(T.Prior.load("prior_v1.npz", dev=dev), n_partner=(200 if TEST else 9100), hippo_scale=20.0, n_ear=B.N_EAR, dev=dev)
b.bs.set_state(BS.WAKE)
life = B.life_of(b, True, np.random.default_rng(0), np.random.default_rng(1))
g = b.g
print(f"版 {B.VERSION} ／ 温め {WARM}・記録 {NS} 歩 ／ 網の中の辺 {len(g.w):,}", flush=True)

rec = []
_bstep = b.step


def _timed(*a, **k):
    sync(); t1 = time.perf_counter()
    r = _bstep(*a, **k)
    sync(); rec.append((time.perf_counter() - t1) * 1000)
    return r


b.step = _timed


def run(n, label):
    rec.clear()
    t0 = time.time()
    for i in range(n):
        life.step()
        if (i + 1) % 200 == 0:
            L.beat()
            if label:
                print(f"  {label} {i + 1} 歩（暮らし込み {(time.time() - t0) / (i + 1) * 1000:.1f}ms/歩）", flush=True)
    return np.array(rec)


run(WARM, "温め")
a_ms = run(NS, "")
print(f"A 今の網：1歩ぜんぶ 中央 {np.median(a_ms):.2f}ms・平均 {a_ms.mean():.2f}ms（{NS} 歩）", flush=True)

# ── 平行線維 → プルキンエ を Group2 の辺へ ──
pf = b.bu[PF_KEY]
ig, ip = NAMES.index("顆粒"), NAMES.index("プルキンエ")
ag, ap = g.areas[ig], g.areas[ip]
off_ch = [int(x) for x in g.off_ch]
off_recv = [int(x) for x in g.off_recv]
send = g.within_index[off_ch[ig] + pf.src].to(g.e_src.dtype)          # 顆粒 j の「周の中で撃った」送り手
if hasattr(g, "rep_i") and len(g.rep_i) == g.n_ch_all:
    recv = g.rep_i[off_ch[ip] + pf.tgt].to(g.e_recv.dtype)              # プルキンエ j の表現の体の受け手の行
else:
    recv = (off_recv[ip] + ap.n_ch + pf.tgt).to(g.e_recv.dtype)
wn = pf.w.clone().to(g.w.dtype)
print(f"足す辺 {len(send):,}（顆粒 {ag.n_ch:,} → プルキンエ {ap.n_ch}）・受け手の行 {int(recv.min())}〜{int(recv.max())}"
      f"（プルキンエの受け手 {off_recv[ip]}〜{off_recv[ip + 1] - 1}）", flush=True)

# 差し込み：VRAM の山を増やさないよう、並べ替え（argsort）も全部の写しも作らない（版107h の _order_after_cut と同じ考え）。
#   今の辺は送り手の順に並んでいる ⇒ 新しい辺の行き先 ＝ 「その送り手以下の今の辺の数 ＋ 自分より前の新しい辺の数」・
#   今の辺の行き先 ＝ 自分の番号 ＋ 「自分の送り手より小さい新しい辺の数」（塊ごとに数える）。配列は1本ずつ作って古いのをすぐ手放す
#   ⟲ 12-06 22:4x 初めの版：cat ＋ argsort（64bit 1億本）で 1.54GiB を取ろうとして VRAM 12GB の守りで落ちた
CH = 1 << 22
with torch.no_grad():
    if getattr(g, "_occ", None) is not None:
        sys.exit("⚠️ ふさがり（版104）が入っている：ANAPLEX_OCC=0 で回す（A・B とも同じ条件で比べる）")
    g.flush_all()
    if cuda:
        torch.cuda.empty_cache()
    E0, n = len(g.w), len(send)
    k0 = g.k_start[0].item()
    ref = int(torch.nonzero(~g.e_inh[:CH]).squeeze(1)[0])                 # 短期の増減の行の置き場（あとで引き直す）
    ns, nperm = torch.sort(send.long())
    ns32 = ns.to(g.e_src.dtype)
    new_final = torch.searchsorted(g.e_src, ns32, right=True) + torch.arange(n, device=ns.device)
    old_src = g.e_src

    def place(t_old, new_vals):
        out = torch.empty(E0 + n, dtype=t_old.dtype, device=t_old.device)
        out[new_final] = new_vals.to(t_old.dtype)
        for a in range(0, E0, CH):
            b_ = min(E0, a + CH)
            idx = torch.arange(a, b_, device=t_old.device) + torch.searchsorted(ns32, old_src[a:b_], right=False)   # 同じ送り手では 今の辺が先・新しい辺が後
            out[idx] = t_old[a:b_]
        return out

    g.e_recv = place(g.e_recv, recv[nperm])
    g.w = place(g.w, wn[nperm])
    g.elig = place(g.elig, torch.zeros(n, device=wn.device))
    g.k_start = torch.full((E0 + n,), k0, dtype=g.k_start.dtype, device=g.w.device)
    if g.stp is not None:
        for nm in ("row", "state", "fac", "last", "deplete"):
            t_ = getattr(g.stp, nm)
            setattr(g.stp, nm, place(t_, t_[ref].expand(n) if t_.dim() == 1 else t_[ref].expand(n, *t_.shape[1:])))
    g.e_src = place(old_src, ns32)
    del old_src
    g.e_inh = torch.empty(E0 + n, dtype=torch.bool, device=g.w.device)
    torch.index_select(g.is_inh_all, 0, g.e_src, out=g.e_inh)          # 32bit の番号のまま（64bit の写しを作らない）
    if g.stp is not None:
        g.stp.redraw(new_final, g.e_inh[new_final], g.is_inh_r[g.e_recv[new_final].long()])
    g.start = g._starts()
    g._amp_buf = None; g._amp_prev = None; g._rr_idx = None
    g._fS = None                                                          # 辺の数で決まる置き場所を作り直させる
    getattr(g, "_graphs", {}).clear()                                                    # 撮ったグラフは古い辺の置き場所を覚えている ⇒ 撮り直す
    #   ⟲ 12-06 23:1x：_gX も空にして KeyError "send_gain"（_galias が「直に読む値」を覚えたまま X にだけ無くなった）。_gX は入力の置き場所で辺によらない ⇒ 触らない
    pf.w.zero_()                                                         # 網の外の分は 0（入力を二重にしない）
    if cuda:
        torch.cuda.empty_cache()
    ok = bool((g.e_src[1:] >= g.e_src[:-1]).all())
    print(f"  送り手の順に並んでいるか：{ok}", flush=True)
print(f"網の中の辺 {E0:,} → {len(g.w):,}", flush=True)

run(300, "B の温め")
b_ms = run(NS, "")
print(f"B 平行線維を網の中へ：1歩ぜんぶ 中央 {np.median(b_ms):.2f}ms・平均 {b_ms.mean():.2f}ms（{NS} 歩）", flush=True)
print(f"⇒ 差 中央 {np.median(b_ms) - np.median(a_ms):+.2f}ms・平均 {b_ms.mean() - a_ms.mean():+.2f}ms（実時間の1歩 10.67ms）", flush=True)
L.beat()
