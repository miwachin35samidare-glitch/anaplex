# measure_pfcyc.py — 小脳の皮質の線（平行線維 → プルキンエ・平行線維 → 分子層・分子層 → プルキンエ）を
# 1歩に1回 足すときと、1歩の中の 10周（1.1ms）ごとに足すときの GPU の時間を比べる（12-06【み】「1msにして実時間に合わせる見込みはあるのか？」）
# 網そのものは使わない。線の数・発火の率は網・試し台と同じ形で置いた【C】。HIP グラフに撮った形（網と同じ）と、撮らない形の両方を測る
#   使い方：python3 measure_pfcyc.py [K_CB=32] [歩=2000]
import sys, time, math, torch

K = int(sys.argv[1]) if len(sys.argv) > 1 else 32
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 300
DEV = "cuda"
RECUR = 10
DT_MS = 10.67
N_GR = round(K * 2991)            # 顆粒（プルキンエ1体に 2,991、10 §10b）
N_MLI = round(K * 50.1)           # 分子層
PF_PER_PC = 13900                 # 平行線維 → プルキンエ（--pf-per-pc）
PF_PER_MLI = 100                  # 平行線維 → 分子層（--pfmli-n）
MLI_PER_PC = 64                   # 分子層 → プルキンエ（網のまま）
GR_HZ, MLI_HZ = 1.5, 34.0         # 試し台の率（顆粒 1.5Hz・分子層 約34Hz）

g = torch.Generator(device="cpu").manual_seed(0)
def lines(n_src, n_tgt, per_tgt):
    src = torch.randint(0, n_src, (n_tgt * per_tgt,), generator=g)
    tgt = torch.arange(n_tgt).repeat_interleave(per_tgt)
    w = torch.exp(torch.randn(n_tgt * per_tgt, generator=g) * 0.5)
    return src.to(DEV), tgt.to(DEV), w.to(DEV)

pf_s, pf_t, pf_w = lines(N_GR, K, PF_PER_PC)
pm_s, pm_t, pm_w = lines(N_GR, N_MLI, PF_PER_MLI)
mp_s, mp_t, mp_w = lines(N_MLI, K, MLI_PER_PC)
print(f"K {K}：顆粒 {N_GR:,}・分子層 {N_MLI:,}・平行線維 → プルキンエ {len(pf_s):,} 本・→ 分子層 {len(pm_s):,} 本・分子層 → プルキンエ {len(mp_s):,} 本")

gr = torch.zeros(N_GR, device=DEV); mli = torch.zeros(N_MLI, device=DEV)
pc_in = torch.zeros(K, device=DEV); mli_in = torch.zeros(N_MLI, device=DEV); pc_inh = torch.zeros(K, device=DEV)

# 網と同じ足し方（torch_brain _segsum、版95b・版103e）：受け手の順に並んだ線の値を 累積和の差で 受け手ごとに合計する
# ⟲ 前の版は index_add で、受け手 32体に 44万本が集まって渋滞した（網でも版103 に measure_pf103 で 5.05ms と測って やめた形）
def _ends(t, n):
    return torch.searchsorted(t, torch.arange(n, device=DEV, dtype=t.dtype), right=True)
def _segsum(v, ends):
    cs = torch.cat([torch.zeros(1, dtype=torch.float64, device=v.device), v.double().cumsum(0)])
    starts = torch.cat([torch.zeros(1, dtype=ends.dtype, device=ends.device), ends[:-1]])
    return (cs[ends] - cs[starts]).to(v.dtype)
pf_e, pm_e, mp_e = _ends(pf_t, K), _ends(pm_t, N_MLI), _ends(mp_t, K)

def add_once(p_gr, p_mli):
    gr.copy_((torch.rand(N_GR, device=DEV) < p_gr).float())
    mli.copy_((torch.rand(N_MLI, device=DEV) < p_mli).float())
    pc_in.copy_(_segsum(pf_w * gr[pf_s], pf_e))
    mli_in.copy_(_segsum(pm_w * gr[pm_s], pm_e))
    pc_inh.copy_(_segsum(mp_w * mli[mp_s], mp_e))

# 疎の形（網と同じ考え：撃った送り手の線だけを触る。torch_area の _fired_edges・torch_brain _BUSyn.drive の nonzero）
def _by_src(s, t, w, n_src):
    o = torch.argsort(s, stable=True)
    s, t, w = s[o], t[o], w[o]
    start = torch.searchsorted(s, torch.arange(n_src, device=DEV, dtype=s.dtype))
    lens = torch.bincount(s, minlength=n_src)
    return t, w, start, lens
pf_sp, pm_sp, mp_sp = _by_src(pf_s, pf_t, pf_w, N_GR), _by_src(pm_s, pm_t, pm_w, N_GR), _by_src(mp_s, mp_t, mp_w, N_MLI)
def _sparse_add(spk, sp, out):
    t, w, start, lens = sp
    f = torch.nonzero(spk > 0).squeeze(1)              # 撃った送り手（ここで CPU が GPU を待つ）
    ln = lens[f]
    e = start[f].repeat_interleave(ln) + (torch.arange(int(ln.sum()), device=DEV) -
                                          torch.cat([ln.new_zeros(1), ln.cumsum(0)[:-1]]).repeat_interleave(ln))
    out.zero_().index_add_(0, t[e], w[e])
def add_sparse(p_gr, p_mli):
    gr.copy_((torch.rand(N_GR, device=DEV) < p_gr).float())
    mli.copy_((torch.rand(N_MLI, device=DEV) < p_mli).float())
    _sparse_add(gr, pf_sp, pc_in); _sparse_add(gr, pm_sp, mli_in); _sparse_add(mli, mp_sp, pc_inh)
def step_once_sp():
    add_sparse(GR_HZ * DT_MS / 1000, MLI_HZ * DT_MS / 1000)
def step_cyc_sp():
    for _ in range(RECUR):
        add_sparse(GR_HZ * DT_MS / RECUR / 1000, MLI_HZ * DT_MS / RECUR / 1000)

def step_once():                 # 今の形：1歩に1回（1歩ぶんの発火の見込み）
    add_once(GR_HZ * DT_MS / 1000, MLI_HZ * DT_MS / 1000)

def step_cyc():                  # 周の形：1歩に 10回（1周ぶんの発火の見込み）
    for _ in range(RECUR):
        add_once(GR_HZ * DT_MS / RECUR / 1000, MLI_HZ * DT_MS / RECUR / 1000)

import os
DUTY = float(os.environ.get("ANAPLEX_DUTY", "0.5"))   # 休みの割合：1歩ごとに GPU の終わりを待ち、かかった時間の (1/DUTY − 1) 倍休む
                                                      # （life.py と同じ形、60_環境 11-10。この測りは既定 0.5 ＝ 半分休む【み】12-06「グラボ全開で回さないで」）
def timeit(fn, label):
    for _ in range(20):
        fn(); torch.cuda.synchronize(); time.sleep(0.005)
    tot, hist = 0.0, []
    for i in range(STEPS):
        t = time.perf_counter(); fn(); torch.cuda.synchronize()
        dt = time.perf_counter() - t
        tot += dt; hist.append(dt)
        if i >= 20 and sorted(hist[-9:])[4] > 2 * sorted(hist[:10])[5]:   # 止め（ANAPLEX_BRAKE と同じ：直近 9歩の中央値が はじめの 2倍）
            print(f"  止め：{i}歩目で遅くなった"); break
        time.sleep(dt * (1.0 / DUTY - 1.0))
    ms = tot * 1000 / len(hist)
    print(f"  {label}：1歩 {ms:.3f} ms（1歩ごとに待つので 少し多めに出る）")
    return ms

def graphed(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(5): fn()
    torch.cuda.current_stream().wait_stream(s)
    gph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gph): fn()
    return gph.replay

print("疎（撃った送り手の線だけ・網と同じ考え。nonzero があるのでグラフに撮れない）")
s1 = timeit(step_once_sp, "1歩に1回")
s2 = timeit(step_cyc_sp, "10周ごと")
print("密（線を全部 毎回足す・前の測り）")
a = timeit(step_once, "1歩に1回（グラフなし）")
b = timeit(step_cyc, "10周ごと（グラフなし）")
c = timeit(graphed(step_once), "1歩に1回（グラフあり）")
d = timeit(graphed(step_cyc), "10周ごと（グラフあり）")
print(f"⇒ 10周ごとにして増える分：疎 +{s2 - s1:.3f} ms・密 グラフなし +{b - a:.3f} ms・密 グラフあり +{d - c:.3f} ms（実時間の1歩 {DT_MS} ms）")
print(f"  GPU 使用の山 {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
