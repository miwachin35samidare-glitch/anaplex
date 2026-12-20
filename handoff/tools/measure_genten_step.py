"""measure_genten_step — 原点の形（genten の枝）の骨組みで 1歩の時間と VRAM を測る
  学びは入れない。決めた大きさの網を組み、決めた率で でたらめに撃たせて、素子・線・固定の時間を分けて測る（12-20【み】21:11「いいよ」）
  大きさ（組み表_原点の形_案 §9-2・9-3 の決め）：
    一枚 224 × 192（32×32 のタイル 7 × 6、タイルの中の体はメモリ上で隣り合わせ）＝ 43,008体・相手 平均 2,800（体ごとに対数正規で散らす）
    海馬 3,500・出口 1,120・学びの信号と覚醒 512（相手 平均 2,800）・耳 800（相手 2,800）・目 55,680（素子なし・相手 1,000）
    素子：12型（時定数 4段 × 興奮／細胞体側の抑え／樹状突起側の抑え）・型ごとに重みを共有（8 → 32 → 1）
    1歩 10.67ms を 10周。届く遅れは 1周。率：興奮 3.3Hz・抑え 4.7Hz・目と耳と他 3.3Hz
  使い方：python3 measure_genten_step.py [温め=300] [記録=300] [--x2]   （--x2：線を全部 2倍＝初めを多めにした網）
         コンテナ：python3 measure_genten_step.py 5 5 --test（CPU・小さい網・形だけ確かめる）
  休み：1歩ごとに GPU の終わりを待ち、かかった時間の (1/ANAPLEX_DUTY − 1) 倍休む（既定 0.95）。
  止め：直近 9歩の中央値が はじめ（10〜60歩目）の 2倍を越えたら その測りを止める（ANAPLEX_BRAKE=0 で外す）
  ノブ：ANAPLEX_GT_LOCAL（近くの線の割合 0.5）・ANAPLEX_GT_SIGMA（近くの広がり 24体）・ANAPLEX_GT_CV（相手の数のばらつき 0.5）
  出すもの：測り方ごとの 1歩の中央・平均、撃った辺の数、辺 100万本あたり、VRAM。網のファイルは読まず・書かない
"""
import os, sys, time, math
import numpy as np
import torch

TEST = "--test" in sys.argv
X2 = "--x2" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
WARM = int(args[0]) if args else 300
NS = int(args[1]) if len(args) > 1 else 300
DUTY = float(os.environ.get("ANAPLEX_DUTY", "0.95"))
BRAKE = os.environ.get("ANAPLEX_BRAKE", "1") != "0"
LOCAL = float(os.environ.get("ANAPLEX_GT_LOCAL", "0.5"))
SIGMA = float(os.environ.get("ANAPLEX_GT_SIGMA", "24"))
CV = float(os.environ.get("ANAPLEX_GT_CV", "0.5"))
dev = "cuda" if (torch.cuda.is_available() and not TEST) else "cpu"
gpu = dev == "cuda"
sync = torch.cuda.synchronize if gpu else (lambda: None)
STEP_MS, CYC = 10.67, 10
torch.manual_seed(0)
g_np = np.random.default_rng(0)

# ---- 大きさ ----
if TEST:
    TS, TW, TH = 8, 2, 2
    K, K_EYE = 40, 20
    N_HIP, N_OUT, N_SIG, N_EAR, N_EYE = 40, 20, 12, 16, 600
else:
    TS, TW, TH = 32, 7, 6
    K, K_EYE = 2800, 1000
    N_HIP, N_OUT, N_SIG, N_EAR, N_EYE = 3500, 1120, 512, 800, 55680
if X2:
    K, K_EYE = K * 2, K_EYE * 2
W_, H_ = TS * TW, TS * TH
N_SH = W_ * H_
NL = N_SH + N_HIP + N_OUT + N_SIG            # 素子を持つ体（ここまでが受け手）
o_hip, o_out, o_sig = N_SH, N_SH + N_HIP, N_SH + N_HIP + N_OUT
o_ear, o_eye = NL, NL + N_EAR
N = NL + N_EAR + N_EYE                        # 送り手ぜんぶ
print(f"原点の形の骨組み：一枚 {W_}×{H_}＝{N_SH:,}体（タイル {TS}×{TS} が {TW}×{TH}）・海馬 {N_HIP:,}・出口 {N_OUT:,}・信号 {N_SIG:,}・耳 {N_EAR:,}・目 {N_EYE:,}"
      f" ／ 相手 平均 {K:,}（目 {K_EYE:,}）{'・線 2倍' if X2 else ''} ／ 近く {LOCAL:.2f}・広がり {SIGMA:g}体・ばらつき {CV:g} ／ {'GPU' if gpu else 'CPU'} ／ 休み {DUTY:g}", flush=True)

# ---- 型（12型：時定数 4段 × 興奮・細胞体側の抑え・樹状突起側の抑え）----
kind = g_np.choice(3, size=NL, p=[0.8, 0.1, 0.1])     # 0 興奮・1 細胞体側の抑え・2 樹状突起側の抑え
tau_i = g_np.integers(0, 4, size=NL)
typ = kind * 4 + tau_i
rate = np.where(kind == 0, 3.3, 4.7)
rate = np.concatenate([rate, np.full(N_EAR + N_EYE, 3.3)])
p_cyc = torch.tensor(rate * STEP_MS / 1000.0 / CYC, dtype=torch.float32, device=dev)

# ---- 相手の数（送り手ごと、対数正規。細胞体側の抑えは多めに送る）----
sig_ln = math.sqrt(math.log(1 + CV * CV))
deg = np.exp(g_np.normal(-sig_ln * sig_ln / 2, sig_ln, size=N))
mult = np.ones(N)
mult[:NL][kind == 1] = 1.5
deg *= mult
base = np.full(N, float(K))
base[o_eye:] = K_EYE
deg[:o_eye] *= 1.0 / deg[:o_eye].mean()
deg[o_eye:] *= 1.0 / deg[o_eye:].mean()
deg = np.maximum(1, np.round(deg * base)).astype(np.int64)
E = int(deg.sum())
start = np.concatenate([[0], np.cumsum(deg)])
print(f"線 {E:,}本（一枚の送り手 平均 {deg[:N_SH].mean():,.0f}・99% {np.percentile(deg[:N_SH], 99):,.0f}・最大 {deg[:N_SH].max():,}）", flush=True)

# ---- 線を引く（送り手ごとに連ねて持つ。受け手は int32、重さは fp16）----
def sheet_index(x, y):
    tx, lx = x // TS, x % TS
    ty, ly = y // TS, y % TS
    return (ty * TW + tx) * (TS * TS) + ly * TS + lx

def reflect(v, n):
    v = v.abs()
    return torch.where(v > n - 1, 2 * (n - 1) - v, v).clamp(0, n - 1)

t0 = time.time()
recv = torch.empty(E, dtype=torch.int32, device=dev)
wgt = torch.empty(E, dtype=torch.float16, device=dev)
deg_t = torch.tensor(deg, device=dev)
start_t = torch.tensor(start, device=dev)
ii = torch.arange(N_SH, device=dev)
tid, wi = ii // (TS * TS), ii % (TS * TS)
sx = ((tid % TW) * TS + wi % TS).float()
sy = ((tid // TW) * TS + wi // TS).float()
eye_u = torch.rand(N_EYE, device=dev)
eye_v = torch.rand(N_EYE, device=dev)
is_inh = torch.zeros(N, dtype=torch.bool, device=dev)
is_inh[:NL] = torch.tensor(kind > 0, device=dev)
CH = 1 << 23
a = 0
while a < N:
    b = a
    while b < N and start[b + 1] - start[a] <= CH:
        b += 1
    b = max(b, a + 1)
    lo, hi = int(start[a]), int(start[b])
    snd = torch.repeat_interleave(torch.arange(a, b, device=dev), deg_t[a:b])
    n = hi - lo
    tgt = torch.randint(0, N_SH, (n,), device=dev)                       # 遠く：一枚のどこへでも
    far_other = torch.rand(n, device=dev) < 0.1                           # 遠くの 1割は 海馬・出口・信号へ
    tgt = torch.where(far_other, torch.randint(N_SH, NL, (n,), device=dev), tgt)
    m_sh = snd < N_SH
    near = m_sh & (torch.rand(n, device=dev) < LOCAL)                      # 一枚の近く：住所の近くに
    if near.any():
        s_ = snd[near]
        nx = reflect(torch.round(sx[s_] + torch.randn(len(s_), device=dev) * SIGMA), W_).long()
        ny = reflect(torch.round(sy[s_] + torch.randn(len(s_), device=dev) * SIGMA), H_).long()
        tgt[near] = sheet_index(nx, ny)
    m_ear = (snd >= o_ear) & (snd < o_eye)                                # 耳：一枚の左の決まった所の近くへ
    if m_ear.any():
        k_ = int(m_ear.sum())
        nx = reflect(torch.round(W_ * 0.15 + torch.randn(k_, device=dev) * 30), W_).long()
        ny = reflect(torch.round(H_ * 0.5 + torch.randn(k_, device=dev) * 30), H_).long()
        tgt[m_ear] = sheet_index(nx, ny)
    m_eye = snd >= o_eye                                                  # 目：網膜の並びを一枚の右の所へ（着き場所は仮）
    if m_eye.any():
        e_ = snd[m_eye] - o_eye
        cxe = W_ * 0.55 + (eye_u[e_] - 0.5) * W_ * 0.4
        cye = H_ * 0.5 + (eye_v[e_] - 0.5) * H_ * 0.6
        nx = reflect(torch.round(cxe + torch.randn(len(e_), device=dev) * 6), W_).long()
        ny = reflect(torch.round(cye + torch.randn(len(e_), device=dev) * 6), H_).long()
        tgt[m_eye] = sheet_index(nx, ny)
    recv[lo:hi] = tgt.to(torch.int32)
    wv = torch.rand(n, device=dev) * 0.02
    wgt[lo:hi] = torch.where(is_inh[snd], -wv, wv).to(torch.float16)
    del snd, tgt, far_other, m_sh, near, m_ear, m_eye, wv
    a = b
sync()
print(f"線を引いた：{time.time() - t0:.1f}秒", flush=True)
in_deg = torch.zeros(NL, dtype=torch.long, device=dev)
for lo_ in range(0, E, CH):
    in_deg += torch.bincount(recv[lo_:lo_ + CH].long(), minlength=NL)
in_deg = in_deg[:N_SH].float()
print(f"受ける線（一枚）：平均 {in_deg.mean():,.0f}・99% {torch.quantile(in_deg[torch.randperm(N_SH, device=dev)[:20000]], 0.99):,.0f}・最大 {in_deg.max():,.0f}", flush=True)
del in_deg

# ---- 1周に撃つ辺の箱の大きさ（見込み ＋ 8σ）----
p_np = rate * STEP_MS / 1000.0 / CYC
mean_e = float((p_np * deg).sum())
sd_e = float(np.sqrt((p_np * (1 - p_np) * deg.astype(float) ** 2).sum()))
C = int(mean_e + 8 * sd_e) + 4096
print(f"1周に撃つ辺：見込み {mean_e:,.0f}（1歩 {mean_e * CYC:,.0f}）・箱 {C:,}", flush=True)

# ---- 素子（型ごとに共有する 8 → 32 → 1）----
NT = 12
W1 = torch.randn(NT, 8, 32, device=dev) * 0.3
B1 = torch.zeros(NT, 32, device=dev)
W2 = torch.randn(NT, 32, 1, device=dev) * 0.3
B2 = torch.zeros(NT, 1, device=dev)
perm = torch.tensor(np.argsort(typ, kind="stable"), device=dev)
cnt = np.bincount(typ, minlength=NT)
seg = np.concatenate([[0], np.cumsum(cnt)])
TAUS_MS = torch.tensor([10, 20, 50, 100, 300, 1000, 2000], dtype=torch.float32, device=dev)
tr_decay = torch.exp(-(STEP_MS / CYC) / TAUS_MS)                         # 自分の撃ちの跡 7本
v_decay = torch.tensor(np.exp(-(STEP_MS / CYC) / np.array([5.0, 50.0, 300.0, 2000.0])[tau_i]), dtype=torch.float32, device=dev)

# ---- 状態（グラフのために置き場所を固定）----
tr = torch.zeros(NL, 7, device=dev)
v = torch.zeros(NL, device=dev)
I_now = torch.zeros(NL, device=dev)
I_nxt = torch.zeros(NL, device=dev)
fired = torch.zeros(N, dtype=torch.bool, device=dev)
jj = torch.arange(C, device=dev)
n_fired_e = torch.zeros((), dtype=torch.float64, device=dev)
n_over = torch.zeros((), dtype=torch.long, device=dev)
feat = torch.zeros(NL, 8, device=dev)
out_s = torch.zeros(NL, device=dev)
rate_scale = torch.ones((), device=dev)

def elements():
    feat[:, :7] = tr
    feat[:, 7] = I_now
    xs = feat[perm]
    outs = []
    for t in range(NT):
        lo, hi = int(seg[t]), int(seg[t + 1])
        if hi > lo:
            h = torch.relu(xs[lo:hi] @ W1[t] + B1[t])
            outs.append((h @ W2[t] + B2[t])[:, 0])
    out_s[perm] = torch.cat(outs)
    v.mul_(v_decay).add_(out_s)

def deliver():
    lens = torch.where(fired, deg_t, torch.zeros_like(deg_t))
    csum = lens.cumsum(0)
    tot = csum[-1]
    valid = jj < tot
    s = torch.searchsorted(csum, jj, right=True).clamp_(max=N - 1)
    e = start_t[s] + (jj - (csum[s] - lens[s]))
    e = torch.where(valid, e, torch.zeros_like(e))
    contrib = wgt[e].float() * valid
    I_nxt.index_add_(0, recv[e], contrib)
    n_fired_e.add_(tot.double())
    n_over.add_((tot > C).long())

def one_step(do_elem, do_line):
    for _ in range(CYC):
        fired.copy_(torch.rand(N, device=dev) < p_cyc * rate_scale)
        tr.mul_(tr_decay).add_(fired[:NL].float()[:, None])
        if do_elem:
            elements()
        if do_line:
            I_nxt.zero_()
            deliver()
            I_now.copy_(I_nxt)

def build(do_elem, do_line):
    if not gpu:
        return lambda: one_step(do_elem, do_line), "そのまま"
    try:
        s_ = torch.cuda.Stream()
        s_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_):
            for _ in range(3):
                one_step(do_elem, do_line)
        torch.cuda.current_stream().wait_stream(s_)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            one_step(do_elem, do_line)
        return gr.replay, "グラフ"
    except Exception as ex:
        print(f"  ⚠️ グラフに撮れない（{type(ex).__name__}）⇒ そのまま回す", flush=True)
        sync()
        return lambda: one_step(do_elem, do_line), "そのまま"

def measure(label, do_elem, do_line, scale):
    rate_scale.fill_(scale)
    fn, how = build(do_elem, do_line)
    n_fired_e.zero_(); n_over.zero_()
    rec = []
    total = WARM + NS
    base_med = None
    for i in range(total):
        if i == WARM:
            n_fired_e.zero_(); n_over.zero_()
        sync(); t1 = time.perf_counter()
        fn()
        sync(); dt = time.perf_counter() - t1
        if i >= WARM:
            rec.append(dt * 1000)
        if i == 60:
            base_med = float(np.median(_hist[10:60])) if len(_hist) >= 60 else None
        _hist.append(dt * 1000)
        if BRAKE and base_med and len(_hist) > 70 and float(np.median(_hist[-9:])) > 2 * base_med:
            print(f"  ⚠️ 止め：{i + 1}歩目で 直近 9歩の中央 {np.median(_hist[-9:]):.2f}ms ＞ はじめの 2倍（{base_med:.2f}ms）", flush=True)
            break
        if DUTY < 1:
            time.sleep(dt * (1 / DUTY - 1))
        if (i + 1) % 200 == 0:
            print(f"    {label} {i + 1}/{total} 歩", flush=True)
    _hist.clear()
    r = np.array(rec) if rec else np.array([float("nan")])
    fe = float(n_fired_e) / max(1, len(rec))
    print(f"  {label}（{how}）：1歩 中央 {np.median(r):.2f}ms・平均 {r.mean():.2f}ms・95% {np.percentile(r, 95):.2f}ms ／ 撃った辺 {fe:,.0f}本/歩"
          + (f" ／ 箱あふれ {int(n_over)}周" if do_line else ""), flush=True)
    return float(np.median(r)), fe

_hist = []
if gpu:
    torch.cuda.reset_peak_memory_stats()
print("測る（温め {} 歩・記録 {} 歩）".format(WARM, NS), flush=True)
t_all, fe_all = measure("全部（素子 ＋ 線）", True, True, 1.0)
t_line, fe_line = measure("線だけ", False, True, 1.0)
t_elem, _ = measure("素子だけ", True, False, 1.0)
t_none, _ = measure("どちらも無し（くじと跡だけ）", False, False, 1.0)
print("まとめ：", flush=True)
print(f"  全部 {t_all:.2f}ms（実時間の 1歩 {STEP_MS}ms の {t_all / STEP_MS * 100:.0f}%）", flush=True)
print(f"  どちらも無し {t_none:.2f}ms（くじ・跡・呼び出しの固定の時間に近い）", flush=True)
print(f"  素子の分 {t_elem - t_none:.2f}ms", flush=True)
if fe_line > 0:
    print(f"  線の分 {t_line - t_none:.2f}ms ／ 撃った辺 100万本あたり {(t_line - t_none) / (fe_line / 1e6):.2f}ms"
          f"（線は 1周ごとに箱 {C:,} 本ぶん回すので、撃った数より箱の大きさで決まる）", flush=True)
if gpu:
    fr, tot = torch.cuda.mem_get_info()
    print(f"VRAM：取り置きの山 {torch.cuda.max_memory_reserved() / 2 ** 30:.2f}GiB・使用の山 {torch.cuda.max_memory_allocated() / 2 ** 30:.2f}GiB ／ GPU 全体 {(tot - fr) / 2 ** 30:.2f}GiB 使用中", flush=True)
