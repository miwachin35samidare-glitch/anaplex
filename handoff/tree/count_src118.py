"""count_src118 — 網の皮質の表現の体1つが 受ける辺の 元の細胞（別々の送り手）が何体か（arkhe の ~/anaplex で。回さない・保存しない）
  何のため（組み表_網の型3 §8、【み】12-16 20:27「進めて」）：measure_ivar118 で 皮質の表現の体の興奮が 塊で届く（揺れ 5.4倍）
    ⇒ 相手 9,100本のうち 元の細胞は何体か・どこから（自分の領野の表現・外の領野の写し（ext 行）・抑制の体）・1体から何本（時間細胞・遅れの列）
  送り手の口 → 元の細胞：時間細胞 t ⇒ 元 ＝ t ÷（n_cell ＋ n_ramp）／ 遅れの列 b ⇒ 元 ＝ b ÷ D（Area の並び、Group2 の写し直し）
  元の細胞は 領野の中の通し番号（自分の表現 n_ch・外の写し n_ext・抑制の体 n_inh）。外の写しの行は 外の領野の細胞 1体ずつ
  人の値【ヒト】：L2/3 の錐体が受ける 興奮 7,644・抑制 1,456（シナプス 30,000 ÷ 接触 3.3 の 84:16、10 §… 相手 9,100 の元）
  python3 count_src118.py   （コンテナ：--test ⇒ CPU・相手 200）
"""
import sys, time
import numpy as np, torch
import babble as B, brainstem as BS, torch_area as T, torch_brain as TB, life as L
from torch_brain import Brain, NAMES, PRIOR_TYPE

TEST = "--test" in sys.argv
if TEST:
    B.DEV = "cpu"
dev = B.DEV
torch.manual_seed(0)
t0 = time.time()
b = Brain(T.Prior.load("prior_v1.npz", dev=dev), n_partner=(200 if TEST else 9100), hippo_scale=20.0, n_ear=B.N_EAR, dev=dev)
g = b.g
L.beat()
print(f"組んだ {time.time() - t0:.0f}秒 ／ 辺 {len(g.w):,}", flush=True)
A = g.areas
nA = len(A)
ch_off = torch.cumsum(torch.tensor([0] + [a.ch.n_cells for a in A], device=dev), 0)
buf_base = int(ch_off[-1])
buf_off = torch.cumsum(torch.tensor([0] + [a.n_src * a.D for a in A], device=dev), 0) + buf_base
per_tc = torch.tensor([a.ch.n_cell + a.ch.n_ramp for a in A], device=dev)
Dv = torch.tensor([a.D for a in A], device=dev)
nch = torch.tensor([a.n_ch for a in A], device=dev)
next_ = torch.tensor([a.n_src - a.n_ch - a.n_inh for a in A], device=dev)
off_src = torch.as_tensor(np.asarray(g.off_src), device=dev).long()


def origin(sid):
    """送り手の口（通し） → (領野, 領野の中の元の細胞, 口の種類 0 時間細胞・1 遅れの列)"""
    sid = sid.long()
    is_tc = sid < buf_base
    ai_tc = torch.searchsorted(ch_off[1:], sid, right=True)
    ai_bf = torch.searchsorted(buf_off[1:], sid, right=True)
    ai = torch.where(is_tc, ai_tc, ai_bf).clamp(max=nA - 1)
    loc = torch.where(is_tc, (sid - ch_off[ai]) // per_tc[ai], (sid - buf_off[ai]) // Dv[ai])
    return ai, loc, (~is_tc).long()


cx_areas = [i for i, nm in enumerate(NAMES) if PRIOR_TYPE.get(nm) == "皮質"]
NM = ("n_e", "n_i", "e_own", "e_ext", "e_inhrow", "e_tc", "e_bf", "u_e", "u_i", "u_own", "u_ext")
res = {k: [] for k in NM}
E = len(g.w)
S = int(g.n_src_all)
for i in cx_areas:
    a = A[i]
    lo = int(g.off_recv[i])
    sel = torch.zeros(g.n_recv_all, dtype=torch.bool, device=dev); sel[lo:lo + a.n_ch] = True   # 表現の行（Area の並びで 先頭 n_ch）
    acc = {k: torch.zeros(a.n_ch, device=dev) for k in NM[:7]}
    keys_e, own_e, ext_e, keys_i = [], [], [], []
    for a_ in range(0, E, 1 << 24):
        r_ = g.e_recv[a_:a_ + (1 << 24)].long()
        m = sel[r_]
        if not bool(m.any()):
            continue
        idx = torch.nonzero(m).squeeze(1) + a_
        rr = g.e_recv[idx].long() - lo
        ai, loc, kd = origin(g.e_src[idx])
        gsrc = off_src[ai] + loc
        inh = g.e_inh[idx].bool()
        own = (ai == i) & (loc < nch[i])
        ext = (ai == i) & (loc >= nch[i]) & (loc < nch[i] + next_[i])
        for nm_, mk in (("n_e", ~inh), ("n_i", inh), ("e_own", ~inh & own), ("e_ext", ~inh & ext), ("e_inhrow", ~inh & ~own & ~ext),
                        ("e_tc", ~inh & (kd == 0)), ("e_bf", ~inh & (kd == 1))):
            acc[nm_] += torch.bincount(rr[mk], minlength=a.n_ch).float()
        key = rr * S + gsrc
        keys_e.append(key[~inh]); own_e.append(own[~inh]); ext_e.append(ext[~inh]); keys_i.append(key[inh])
    for k in NM[:7]:
        res[k].append(acc[k])
    ke = torch.cat(keys_e); oe = torch.cat(own_e).float(); xe = torch.cat(ext_e).float()
    u, inv = torch.unique(ke, return_inverse=True)
    ru = u // S
    res["u_e"].append(torch.bincount(ru, minlength=a.n_ch).float())
    ou = torch.zeros(len(u), device=dev).scatter_(0, inv, oe); xu = torch.zeros(len(u), device=dev).scatter_(0, inv, xe)
    res["u_own"].append(torch.bincount(ru, weights=ou, minlength=a.n_ch).float())
    res["u_ext"].append(torch.bincount(ru, weights=xu, minlength=a.n_ch).float())
    ui = torch.unique(torch.cat(keys_i))
    res["u_i"].append(torch.bincount(ui // S, minlength=a.n_ch).float())
    L.beat()
V = {k: torch.cat(v).cpu().numpy() for k, v in res.items()}
q = lambda x: f"中央 {np.median(x):,.0f}（10% {np.percentile(x, 10):,.0f}・90% {np.percentile(x, 90):,.0f}）"
print(f"\n皮質の表現の体 {len(V['n_e']):,}体（{len(cx_areas)} 領野）", flush=True)
print(f"興奮の辺 {q(V['n_e'])} ／ うち 自分の領野の表現から {q(V['e_own'])}・外の写し（ext 行）から {q(V['e_ext'])}・ほか {q(V['e_inhrow'])}", flush=True)
print(f"  口の種類：時間細胞 {q(V['e_tc'])}・遅れの列 {q(V['e_bf'])}", flush=True)
print(f"興奮の元の細胞（別々の送り手）{q(V['u_e'])} ／ うち 自分の領野の表現 {q(V['u_own'])}・外の写し {q(V['u_ext'])}（人 7,644）", flush=True)
print(f"  1体の元から来る辺の数：平均 {np.mean(V['n_e'] / np.maximum(V['u_e'], 1)):.1f}", flush=True)
print(f"抑制の辺 {q(V['n_i'])} ／ 抑制の元の細胞 {q(V['u_i'])}（人 1,456）・1体の元から 平均 {np.mean(V['n_i'] / np.maximum(V['u_i'], 1)):.1f} 本", flush=True)
for i in cx_areas[:3] + cx_areas[-2:]:
    a = A[i]
    print(f"  {NAMES[i]}：表現 {a.n_ch}・外の写し {a.n_src - a.n_ch - a.n_inh}・抑制の体 {a.n_inh}・時間細胞/元 {a.ch.n_cell + a.ch.n_ramp}・遅れの列/元 {a.D}", flush=True)
