"""measure_genten_step — 原点の形（genten の枝）の骨組みで 1歩の時間と VRAM を測る
  学びは入れない。決めた大きさの網を組み、決めた率で でたらめに撃たせて、素子・線・固定の時間を分けて測る（12-20【み】21:11「いいよ」）
  大きさ（組み表_原点の形_案 §9-2・9-3 の決め）：
    一枚 224 × 192（32×32 のタイル 7 × 6、タイルの中の体はメモリ上で隣り合わせ）＝ 43,008体・相手 平均 2,800（体ごとに対数正規で散らす）
    海馬 3,500・出口 1,120・学びの信号と覚醒 512（相手 平均 2,800）・耳 800（相手 2,800）・目 55,680（素子なし・相手 1,000）
    素子：12型（時定数 4段 × 興奮／細胞体側の抑え／樹状突起側の抑え）・型ごとに重みを共有（8 → 32 → 1）
    1歩 10.67ms を 10周。届く遅れは 1周。率：興奮 3.3Hz・抑え 4.7Hz・目と耳と他 3.3Hz
  使い方：python3 measure_genten_step.py [温め=300] [記録=300] [--x2]   （--x2：線を全部 2倍＝初めを多めにした網）
         python3 measure_genten_step.py [温め=300] [記録=300] --tag   （撃った辺に印。足し込みの核で書き、学びの回りは 印 × 信号）
         --quick：全部 ＋ 学びの回り だけを測る ／ ANAPLEX_GT_EL_DT＝bf16・fp16（素子の掛け算の型、既定 fp32）
         箱からあふれた送り手は 捨てずに次の周へ回す（12-21。ANAPLEX_GT_BOX_SIG で箱を縮めて余りを作る）
         python3 measure_genten_step.py [温め=20] [記録=100] --parts   （1周の中の部分を 1つずつ測る・足し方と素子の回し方を比べる）
         コンテナ：python3 measure_genten_step.py 5 5 --test（CPU・小さい網・形だけ確かめる）
         python3 measure_genten_step.py 300 300 --tag --quick --baked [--elem genten_elem_v7b.npz]   （12-22：焼いた素子を入れる。受け手の口を 3本に分け、体ごとに素子の跡を持つ。
             線に流す撃ちは 決めた率のくじのまま（値段をそろえるため）。素子は自分の入力で 撃つかまで計算するが、それは まだ線へ流さない）
  休み：1歩ごとに GPU の終わりを待ち、かかった時間の (1/ANAPLEX_DUTY − 1) 倍休む（既定 0.95）。
  止め：直近 9歩の中央値が はじめ（10〜60歩目）の 2倍を越えたら その測りを止める（ANAPLEX_BRAKE=0 で外す）
  ノブ：ANAPLEX_GT_LEARN_SPLIT（学びの回りで 全部の辺を何歩で1回りするか 20）・ANAPLEX_GT_LOCAL（近くの線の割合 0.5）・ANAPLEX_GT_SIGMA（近くの広がり 24体）・ANAPLEX_GT_CV（相手の数のばらつき 0.5）
  出すもの：測り方ごとの 1歩の中央・平均、撃った辺の数、辺 100万本あたり、VRAM。網のファイルは読まず・書かない
"""
import os, sys, time, math
import numpy as np
import torch

TEST = "--test" in sys.argv
X2 = "--x2" in sys.argv
PARTS = "--parts" in sys.argv
QUICK = "--quick" in sys.argv       # 12-21：全部 ＋ 学び だけを測る
TAG = "--tag" in sys.argv          # 12-21：撃った辺に印を付ける（足し込みのついでに書く）・回りは 印 × 信号 で重さに
CUT = "--cut" in sys.argv          # 12-23：焼いた素子を入れたら 9.3 ⇒ 15.7ms になった。線の口の分け方と 素子の掛け算の形を 同じ回の中で並べて測る（--baked --tag と一緒に）
BAKED = "--baked" in sys.argv      # 12-22：焼いた素子（genten_elem）を入れる
ELEM = sys.argv[sys.argv.index("--elem") + 1] if "--elem" in sys.argv else "genten_elem_v7b.npz"
args = [a for a in sys.argv[1:] if not a.startswith("--") and a != ELEM]
if BAKED:
    import genten_elem as GE
    if not os.path.exists(ELEM):
        sys.exit(f"焼いた素子 {ELEM} が見つからない（この道具と同じ所に置く）")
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
      f" ／ 相手 平均 {K:,}（目 {K_EYE:,}）{'・線 2倍' if X2 else ''} ／ 近く {LOCAL:.2f}・広がり {SIGMA:g}体・ばらつき {CV:g} ／ {'GPU' if gpu else 'CPU'} ／ 休み {DUTY:g}"
      f" ／ {'速い形（torch.compile）' if os.environ.get('ANAPLEX_GT_FAST', '1') != '0' else 'そのまま'}{' ／ 撃った辺に印' if TAG else ''}", flush=True)

# ---- 型（12型：時定数 4段 × 興奮・細胞体側の抑え・樹状突起側の抑え）----
kind = g_np.choice(3, size=NL, p=[0.8, 0.1, 0.1])     # 0 興奮・1 細胞体側の抑え・2 樹状突起側の抑え
tau_i = g_np.integers(0, 4, size=NL)
typ = kind * 4 + tau_i
SELF = float(os.environ.get("ANAPLEX_GT_SELF", "0.1"))     # 一人で撃つ体の割合（ノブ）
if BAKED:
    typ = GE.assign_types(kind, tau_i, np.random.default_rng(1).random(NL) < SELF)   # 別のくじ（相手の数の引き方を 前の形と同じに保つ）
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
# 受け手の 3本の口（--baked）：受け手の番号に 送り手の向き × NL を足して持つ ⇒ 足し込みの箱が 3本になるだけで 引く回数は増えない
NP = 3 if BAKED else 1
port = torch.zeros(N, dtype=torch.long, device=dev)
port[:NL] = torch.tensor(kind, device=dev)
if BAKED:   # 重さ：1体が受ける量の平均を 焼いたときの強さ 1倍（1ms に 0.24・0.08・0.08）にそろえる（値段の測りのための置き方。始めの重さは §9-4 で決める）
    send_k = np.concatenate([kind, np.zeros(N_EAR + N_EYE, dtype=int)])
    arr = np.array([(rate * deg)[send_k == k].sum() / 1000.0 / NL for k in range(3)])
    w_mean = torch.tensor(np.array([0.24, 0.08, 0.08]) / arr, dtype=torch.float32, device=dev)
    print("口ごとの 1本の重さの平均：" + "・".join(f"{x:.4f}" for x in w_mean.tolist()), flush=True)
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
    recv[lo:hi] = (tgt + port[snd] * NL if BAKED else tgt).to(torch.int32)
    if BAKED:
        wv = torch.rand(n, device=dev) * 2 * w_mean[port[snd]]              # どの口も 0 以上（引くか割るかは素子が決める）
        wgt[lo:hi] = wv.to(torch.float16)
    else:
        wv = torch.rand(n, device=dev) * 0.02
        wgt[lo:hi] = torch.where(is_inh[snd], -wv, wv).to(torch.float16)
    del snd, tgt, far_other, m_sh, near, m_ear, m_eye, wv
    a = b
sync()
print(f"線を引いた：{time.time() - t0:.1f}秒", flush=True)
in_deg = torch.zeros(NL, dtype=torch.long, device=dev)
for lo_ in range(0, E, CH):
    in_deg += torch.bincount(recv[lo_:lo_ + CH].long() % NL, minlength=NL)
in_deg = in_deg[:N_SH].float()
print(f"受ける線（一枚）：平均 {in_deg.mean():,.0f}・99% {torch.quantile(in_deg[torch.randperm(N_SH, device=dev)[:20000]], 0.99):,.0f}・最大 {in_deg.max():,.0f}", flush=True)
del in_deg

# ---- 1周に撃つ辺の箱の大きさ（見込み ＋ 8σ）----
p_np = rate * STEP_MS / 1000.0 / CYC
mean_e = float((p_np * deg).sum())
sd_e = float(np.sqrt((p_np * (1 - p_np) * deg.astype(float) ** 2).sum()))
BOX_SIG = float(os.environ.get("ANAPLEX_GT_BOX_SIG", "5"))        # 12-20：8σ ⇒ 5σ（線の値段は箱の大きさで決まる）
C = int(mean_e + BOX_SIG * sd_e) + int(os.environ.get("ANAPLEX_GT_BOX_PAD", "4096"))
print(f"1周に撃つ辺：見込み {mean_e:,.0f}（1歩 {mean_e * CYC:,.0f}）・箱 {C:,}（見込み ＋ {BOX_SIG:g}σ）", flush=True)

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
I_now = torch.zeros(NL * NP, device=dev)
I_nxt = torch.zeros(NL * NP, device=dev)
fired = torch.zeros(N, dtype=torch.bool, device=dev)
jj = torch.arange(C, device=dev)
n_fired_e = torch.zeros((), dtype=torch.float64, device=dev)
n_over = torch.zeros((), dtype=torch.long, device=dev)
feat = torch.zeros(NL, 8, device=dev)
out_s = torch.zeros(NL, device=dev)
rate_scale = torch.ones((), device=dev)

FAST = os.environ.get("ANAPLEX_GT_FAST", "1") != "0"      # 12-20 --parts：そのままの足し込みは 29ms／周、torch.compile で 0.73ms／周
import torch._inductor.config as _ic
_ic.assert_indirect_indexing = False                       # 版77 と同じ（RX 9070 XT で assert 入りの核が起動できない）

def elements_slow():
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

def deliver_slow():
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

if BAKED:
    EL = GE.Elements(ELEM, typ, dev, compile=FAST)
    own = torch.zeros(NL, dtype=torch.bool, device=dev)
    n_own = torch.zeros((), dtype=torch.long, device=dev)
    print(f"焼いた素子：15型（一人で撃つ体 {int((typ >= 12).sum()):,}）・詰め {EL.padded():,}（体 {NL:,}）・口 3本", flush=True)
# 速い形：興奮・細胞体側の抑え・樹状突起側の抑え の 3つごとに 4型を詰めて bmm（詰めの無駄を減らす）・線は 1つの核に
pads = []
for k in range(0 if BAKED else 3):
    ts = [k * 4 + t for t in range(4)]
    Mk = max(1, int(max(np.sum(typ == t) for t in ts)))
    pk = np.full((4, Mk), NL, dtype=np.int64)
    for j, t in enumerate(ts):
        it = np.nonzero(typ == t)[0]
        pk[j, :len(it)] = it
    pads.append(torch.tensor(pk, device=dev))
BAKED or print("素子の詰め：" + "・".join(f"{['興奮', '細胞体側の抑え', '樹状突起側の抑え'][k]} 4×{pads[k].shape[1]:,}" for k in range(3)), flush=True)

EL_DT = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(os.environ.get("ANAPLEX_GT_EL_DT", "fp32"), torch.float32)
W1d, W2d = W1.to(EL_DT), W2.to(EL_DT)
BAKED or print(f"素子の掛け算の型：{str(EL_DT).replace('torch.', '')}", flush=True)

def _el_core(tr_, I_, p0, p1, p2, W1_, B1_, W2_, B2_, v_, vd_):
    fx = torch.cat([torch.cat([tr_, I_[:, None]], 1), torch.zeros(1, 8, device=tr_.device)], 0).to(W1_.dtype)
    ox = torch.zeros(fx.shape[0], device=tr_.device)
    for k, pk in enumerate((p0, p1, p2)):
        xs = fx[pk]
        h = torch.relu(torch.bmm(xs, W1_[4 * k:4 * k + 4]).float() + B1_[4 * k:4 * k + 4, None, :])
        o = (torch.bmm(h.to(W2_.dtype), W2_[4 * k:4 * k + 4]).float() + B2_[4 * k:4 * k + 4, None, :])[..., 0]
        ox = ox.index_put((pk.reshape(-1),), o.reshape(-1))
    return v_ * vd_ + ox[:-1]

def _line_core(fired_, deg_, start_, jj_, wgt_, recv_, n_recv: int):
    lens = torch.where(fired_, deg_, torch.zeros_like(deg_))
    csum = lens.cumsum(0)
    fit = csum <= jj_.shape[0]                           # 箱に丸ごと入る送り手だけ（12-21：あふれた送り手は次の周へ）
    tot = torch.where(fit, csum, torch.zeros_like(csum)).max()
    carry = (lens > 0) & ~fit
    valid = jj_ < tot
    s_ = torch.searchsorted(csum, jj_, right=True).clamp(max=deg_.shape[0] - 1)
    e2 = start_[s_] + (jj_ - (csum[s_] - lens[s_]))
    e2 = torch.where(valid, e2, torch.zeros_like(e2))
    c2 = wgt_[e2].float() * valid
    return torch.zeros(n_recv, device=wgt_.device).index_add(0, recv_[e2].long(), c2), tot, carry

def _line_tag_core(fired_, deg_, start_, jj_, wgt_, recv_, tag_, post_, n_recv: int):
    """足し込み ＋ 撃った辺の印（印 += 受け手の短い跡。測りのための形で、強める側・弱める側の式は §9-4 で決める）"""
    lens = torch.where(fired_, deg_, torch.zeros_like(deg_))
    csum = lens.cumsum(0)
    fit = csum <= jj_.shape[0]                           # 箱に丸ごと入る送り手だけ（12-21：あふれた送り手は次の周へ）
    tot = torch.where(fit, csum, torch.zeros_like(csum)).max()
    carry = (lens > 0) & ~fit
    valid = jj_ < tot
    s_ = torch.searchsorted(csum, jj_, right=True).clamp(max=deg_.shape[0] - 1)
    e2 = start_[s_] + (jj_ - (csum[s_] - lens[s_]))
    e2 = torch.where(valid, e2, torch.zeros_like(e2))
    r = recv_[e2].long()
    c2 = wgt_[e2].float() * valid
    nt = (tag_[e2].float() + 0.1 * post_[r % post_.shape[0] if NP > 1 else r] * valid).to(tag_.dtype)
    return torch.zeros(n_recv, device=wgt_.device).index_add(0, r, c2), tot, e2, nt, carry

# --cut：3本の口の分け方の候補。中身は同じ（足し込む先の番号の作り方と、印のための受け手の番号の出し方だけが違う）
def _line_var(fired_, deg_, start_, jj_, wgt_, recv_, tag_, post_, port_, n_recv: int, mode: int, nl: int):
    lens = torch.where(fired_, deg_, torch.zeros_like(deg_))
    csum = lens.cumsum(0)
    fit = csum <= jj_.shape[0]
    tot = torch.where(fit, csum, torch.zeros_like(csum)).max()
    carry = (lens > 0) & ~fit
    valid = jj_ < tot
    s_ = torch.searchsorted(csum, jj_, right=True).clamp(max=deg_.shape[0] - 1)
    e2 = start_[s_] + (jj_ - (csum[s_] - lens[s_]))
    e2 = torch.where(valid, e2, torch.zeros_like(e2))
    r = recv_[e2].long()
    c2 = wgt_[e2].float() * valid
    ix = r + port_[s_] * nl if mode == 2 else (r * 3 + port_[s_] if mode == 3 else r)
    nt = (tag_[e2].float() + 0.1 * post_[r % nl if mode == 1 else r] * valid).to(tag_.dtype)
    return torch.zeros(n_recv, device=wgt_.device).index_add(0, ix, c2), tot, e2, nt, carry

# 12-23【測】arkhe：コンパイルした形は 1核も 2核も 撃った辺の番号が狂い、回すたびに違った。素の形は全部合った ⇒ 累積和（cumsum）をコンパイルの外へ出す
def _line_c(lens, csum, start_, jj_, wgt_, recv_, tag_, post_, port_, n_recv: int, mode: int, nl: int):
    """累積和だけ外（番号を探すのは中）"""
    s_ = torch.searchsorted(csum, jj_, right=True).clamp(max=start_.shape[0] - 2)
    return _line_d(s_, lens, csum, start_, jj_, wgt_, recv_, tag_, post_, port_, n_recv, mode, nl)

def _line_d(s_, lens, csum, start_, jj_, wgt_, recv_, tag_, post_, port_, n_recv: int, mode: int, nl: int):
    """累積和も 番号を探すのも外"""
    fit = csum <= jj_.shape[0]
    tot = torch.where(fit, csum, torch.zeros_like(csum)).max()
    carry = (lens > 0) & ~fit
    valid = jj_ < tot
    e2 = start_[s_] + (jj_ - (csum[s_] - lens[s_]))
    e2 = torch.where(valid, e2, torch.zeros_like(e2))
    r = recv_[e2].long()
    c2 = wgt_[e2].float() * valid
    ix = r + port_[s_] * nl if mode == 2 else (r * 3 + port_[s_] if mode == 3 else r)
    nt = (tag_[e2].float() + 0.1 * post_[r % nl if mode == 1 else r] * valid).to(tag_.dtype)
    return torch.zeros(n_recv, device=wgt_.device).index_add(0, ix, c2), tot, e2, nt, carry

def line_call(impl, send_, post, nb, mode):
    """impl：1核（累積和も中。12-23 に狂うと分かった形）／ 和は外 ／ 和も番号も外 ／ 素（コンパイルなし、確かめるときだけ）"""
    if impl in ("和は外", "和も番号も外"):
        lens = torch.where(send_, deg_t, 0)
        csum = lens.cumsum(0)
        a_ = (start_t, jj, wgt, recv, tag, post, port, NL * nb, mode, NL)
        if impl == "和は外":
            return _lcc(lens, csum, *a_)
        return _ldc(torch.searchsorted(csum, jj, right=True).clamp_(max=N - 1), lens, csum, *a_)
    return (_lvc if impl == "1核" else _line_var)(send_, deg_t, start_t, jj, wgt, recv, tag, post, port, NL * nb, mode, NL)

def post_for(pk):
    if pk == "one":
        return tr[:, 1]
    return post3.copy_(tr[:, 1].repeat(3) if pk == "tile" else tr[:, 1:2].expand(NL, 3).reshape(-1))

LINE_IMPL = "和は外"
#        名前                                           受け手の持ち方  印の跡   mode  箱   素子の並び
LINES = {"今の形（番号に口を足す・割り算で戻す）":        ("block", "one",   1, 3, "block"),
         "口なし（前の形、比べるため）":                  ("pure",  "one",   0, 1, None),
         "番号に口を足す・跡を 3つ並べる（割り算なし）":   ("block", "tile",  0, 3, "block"),
         "口は送り手から引く":                            ("pure",  "one",   2, 3, "block"),
         "口は送り手から引く・体ごとに 3口ずつ":           ("pure",  "one",   3, 3, "inter"),
         "体ごとに 3口ずつ・跡も 3つずつ":                 ("inter", "inter", 0, 3, "inter")}
LINE = None
_layout = ["block"]
def set_layout(kind_):
    """受け手の番号の持ち方を替える（block：受け手 ＋ 口×NL ／ inter：受け手×3 ＋ 口 ／ pure：受け手だけ）"""
    if kind_ == _layout[0]:
        return
    ends_ = start_t[1:].contiguous()
    for lo_ in range(0, E, CH):
        x = recv[lo_:lo_ + CH].long()
        r_ = x % NL if _layout[0] == "block" else (x // 3 if _layout[0] == "inter" else x)
        p_ = port[torch.searchsorted(ends_, torch.arange(lo_, lo_ + len(x), device=dev), right=True)]
        recv[lo_:lo_ + CH] = (r_ + p_ * NL if kind_ == "block" else (r_ * 3 + p_ if kind_ == "inter" else r_)).to(torch.int32)
    _layout[0] = kind_

_elc = torch.compile(_el_core, dynamic=False) if FAST else None

# 学びの回り（§9-4、12-20）：辺ごとの跡は持たず、送り手の跡 × 受け手の跡 × 信号 を その場で計算して重さを動かす。
#   全部の辺を SPLIT 歩に分けて 1回り（1歩に 1切れ）。測りは いつも信号 1（一番重い場合）
SPLIT = int(os.environ.get("ANAPLEX_GT_LEARN_SPLIT", "20"))
CS = (E + SPLIT - 1) // SPLIT
pre_tr = torch.zeros(N, device=dev)                       # 送り手の跡（1秒。目と耳も）
pre_decay = math.exp(-(STEP_MS / CYC) / 1000.0)
l_base = torch.zeros((), dtype=torch.long, device=dev)
l_ar = torch.arange(CS, device=dev)
l_sig = torch.ones((), device=dev)
ends_t = start_t[1:].contiguous()

def _learn_core(base_, ar_, ends_, recv_, wgt_, pre_, post_, sig_, n_e: int):
    idx = base_ + ar_
    valid = idx < n_e
    idx = torch.where(valid, idx, torch.zeros_like(idx))
    snd = torch.searchsorted(ends_, idx, right=True)
    r = recv_[idx].long()
    dw = 1e-4 * sig_ * pre_[snd] * post_[r % post_.shape[0] if NP > 1 else r] * valid
    return idx, (wgt_[idx].float() + dw).to(wgt_.dtype)

_lrc = torch.compile(_learn_core, dynamic=False) if FAST else _learn_core
tag_decay = math.exp(-SPLIT * STEP_MS / 1000.0)            # 印は 1秒ほどで減る（回りで1回りごとに掛ける）

def _learn_tag_core(base_, ar_, wgt_, tag_, sig_, td: float, n_e: int):
    idx = base_ + ar_
    valid = idx < n_e
    idx = torch.where(valid, idx, torch.zeros_like(idx))
    t = tag_[idx].float()
    nw = (wgt_[idx].float() + 1e-4 * sig_ * t * valid).to(wgt_.dtype)
    nt = (t * torch.where(valid, td, 1.0)).to(tag_.dtype)
    return idx, nw, nt

_ltlc = torch.compile(_learn_tag_core, dynamic=False) if (FAST and TAG) else _learn_tag_core

def learn_chunk():
    if TAG:
        idx, nw, nt = _ltlc(l_base, l_ar, wgt, tag, l_sig, tag_decay, E)
        wgt.index_put_((idx,), nw)
        tag.index_put_((idx,), nt)
    else:
        idx, nw = _lrc(l_base, l_ar, ends_t, recv, wgt, pre_tr, tr[:, 5], l_sig, E)
        wgt.index_put_((idx,), nw)
    l_base.add_(CS)
    l_base.remainder_(CS * SPLIT)
_lnc = torch.compile(_line_core, dynamic=False) if FAST else None
_ltc = torch.compile(_line_tag_core, dynamic=False) if (FAST and TAG) else None
post3 = torch.zeros(NL * 3, device=dev)
_lvc = torch.compile(_line_var, dynamic=False) if FAST else _line_var
_lcc = torch.compile(_line_c, dynamic=False) if FAST else _line_c
_ldc = torch.compile(_line_d, dynamic=False) if FAST else _line_d
tag = torch.zeros(E if TAG else 1, dtype=torch.float16, device=dev)
send = torch.zeros(N, dtype=torch.bool, device=dev)
carry_s = torch.zeros(N, dtype=torch.bool, device=dev)
n_carry = torch.zeros((), dtype=torch.long, device=dev)

def elements():
    if BAKED:
        EL.step(I_now, torch.rand(NL, device=dev), own)
        n_own.add_(own.sum())
        return
    if not FAST:
        return elements_slow()
    v.copy_(_elc(tr, I_now, pads[0], pads[1], pads[2], W1d, B1, W2d, B2, v, v_decay))

def deliver():
    if not FAST:
        return deliver_slow()
    send.copy_(fired | carry_s)
    if LINE is not None:
        _, pk, mode, nb, _ = LINES[LINE]
        I_, tot, e2, nt, cr = line_call(LINE_IMPL, send, post_for(pk), nb, mode)
        tag.index_put_((e2,), nt)
        carry_s.copy_(cr)
        I_nxt[:NL * nb].copy_(I_)
        n_fired_e.add_(tot.double()); n_over.add_(cr.any().long()); n_carry.add_(cr.sum())
        return
    if TAG:
        I_, tot, e2, nt, cr = _ltc(send, deg_t, start_t, jj, wgt, recv, tag, tr[:, 1], NL * NP)
        tag.index_put_((e2,), nt)
    else:
        I_, tot, cr = _lnc(send, deg_t, start_t, jj, wgt, recv, NL * NP)
    carry_s.copy_(cr)
    I_nxt.copy_(I_)
    n_fired_e.add_(tot.double())
    n_over.add_(cr.any().long())
    n_carry.add_(cr.sum())

def one_step(do_elem, do_line, do_learn=False):
    for _ in range(CYC):
        fired.copy_(torch.rand(N, device=dev) < p_cyc * rate_scale)
        tr.mul_(tr_decay).add_(fired[:NL].float()[:, None])
        pre_tr.mul_(pre_decay).add_(fired.float())
        if do_elem:
            elements()
        if do_line:
            I_nxt.zero_()
            deliver()
            I_now.copy_(I_nxt)
    if do_learn:
        learn_chunk()

def build(do_elem, do_line, do_learn=False):
    if not gpu:
        return lambda: one_step(do_elem, do_line, do_learn), "そのまま"
    try:
        s_ = torch.cuda.Stream()
        s_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_):
            for _ in range(3):
                one_step(do_elem, do_line, do_learn)
        torch.cuda.current_stream().wait_stream(s_)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            one_step(do_elem, do_line, do_learn)
        return gr.replay, "グラフ"
    except Exception as ex:
        print(f"  ⚠️ グラフに撮れない（{type(ex).__name__}）⇒ そのまま回す", flush=True)
        sync()
        return lambda: one_step(do_elem, do_line, do_learn), "そのまま"

def measure(label, do_elem, do_line, scale, do_learn=False):
    rate_scale.fill_(scale)
    fn, how = build(do_elem, do_line, do_learn)
    n_fired_e.zero_(); n_over.zero_(); n_carry.zero_(); carry_s.zero_()
    rec = []
    total = WARM + NS
    base_med = None
    for i in range(total):
        if i == WARM:
            n_fired_e.zero_(); n_over.zero_(); n_carry.zero_()
            if BAKED:
                n_own.zero_()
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
          + (f" ／ 箱あふれ {int(n_over)}周（次の周へ回した送り手 {int(n_carry):,}）" if do_line else ""), flush=True)
    if BAKED and do_elem and do_line:
        print(f"    素子が自分の入力で撃った数：1体 平均 {int(n_own) / NL / max(1, len(rec)) / (STEP_MS / 1000):.2f}Hz（線へは流していない。計算が通っているかの印だけ、率は読まない）", flush=True)
    return float(np.median(r)), fe


# ---- 部分を 1つずつ（--parts）：12-20 の測りで 線 33.8ms／100万本（版115 の 1.25 の 27倍）・素子 6.5ms（見込み 1.73）だったため ----
def bench(label, fn, reps=None, warm=None, per_step=True):
    reps = NS if reps is None else reps
    warm = WARM if warm is None else warm
    rec = []
    for i in range(warm + reps):
        fired.copy_(torch.rand(N, device=dev) < p_cyc)
        sync(); t1 = time.perf_counter()
        fn()
        sync(); dt = time.perf_counter() - t1
        if i >= warm:
            rec.append(dt * 1000)
        if DUTY < 1:
            time.sleep(dt * (1 / DUTY - 1))
    r = np.array(rec)
    print(f"  {label}：1周 中央 {np.median(r):.3f}ms" + (f"（1歩 10周で {np.median(r) * CYC:.2f}ms）" if per_step else ""), flush=True)
    return float(np.median(r))

def run_parts():
    import torch._inductor.config as _ic
    _ic.assert_indirect_indexing = False       # 版77 と同じ（RX 9070 XT で assert 入りの核が起動できない）
    print(f"部分を測る（温め {WARM}・記録 {NS} 回。1周ぶん）", flush=True)
    box = {}
    def p_index():
        lens = torch.where(fired, deg_t, torch.zeros_like(deg_t))
        csum = lens.cumsum(0)
        valid = jj < csum[-1]
        s_ = torch.searchsorted(csum, jj, right=True).clamp_(max=N - 1)
        e_ = start_t[s_] + (jj - (csum[s_] - lens[s_]))
        box["e"] = torch.where(valid, e_, torch.zeros_like(e_)); box["valid"] = valid
    bench("線 a 番号づけ（cumsum・searchsorted）", p_index)
    p_index()
    e_, valid = box["e"], box["valid"]
    def p_gather():
        box["c"] = wgt[e_].float() * valid; box["r32"] = recv[e_]
    bench("線 b 重さと受け手を引く", p_gather)
    p_gather()
    c_, r32 = box["c"], box["r32"]
    r64 = r32.long()
    bench("線 c 足し込み index_add（番号 int32）", lambda: I_nxt.zero_().index_add_(0, r32, c_))
    bench("線 d 足し込み index_add（番号 int64）", lambda: I_nxt.zero_().index_add_(0, r64, c_))
    bench("線 e 足し込み scatter_add（番号 int64）", lambda: I_nxt.zero_().scatter_add_(0, r64, c_))
    order = torch.argsort(r64)
    rs, cs_ = r64[order], c_[order]
    ends = torch.searchsorted(rs, torch.arange(1, NL + 1, device=dev))
    def p_seg():
        cs = torch.cat([torch.zeros(1, dtype=torch.float64, device=dev), cs_.double().cumsum(0)])
        st = torch.cat([torch.zeros(1, dtype=ends.dtype, device=dev), ends[:-1]])
        I_nxt.copy_((cs[ends] - cs[st]).float())
    bench("線 f 足し込み 累積和の差（受け手の順に並べたあと・並べる時間は入れない）", p_seg)
    bench("線 g 今の形ぜんぶ（a〜c、そのまま）", lambda: (I_nxt.zero_(), deliver_slow()))
    def core(fired_, deg_, start_, jj_, wgt_, recv_, I_):
        lens = torch.where(fired_, deg_, torch.zeros_like(deg_))
        csum = lens.cumsum(0)
        valid = jj_ < csum[-1]
        s_ = torch.searchsorted(csum, jj_, right=True).clamp(max=N - 1)
        e2 = start_[s_] + (jj_ - (csum[s_] - lens[s_]))
        e2 = torch.where(valid, e2, torch.zeros_like(e2))
        c2 = wgt_[e2].float() * valid
        return torch.zeros_like(I_).index_add(0, recv_[e2].long(), c2)
    try:
        cc = torch.compile(core, dynamic=False)
        bench("線 h 今の形ぜんぶを torch.compile（1つの核へ）", lambda: I_nxt.copy_(cc(fired, deg_t, start_t, jj, wgt, recv, I_nxt)))
    except Exception as ex:
        print(f"  線 h torch.compile：✗ {type(ex).__name__}", flush=True)
    # 素子
    bench("素子 a 今の形（型ごとに 12回）", elements_slow)
    cnt_t = np.bincount(typ, minlength=NT)
    M = int(cnt_t.max())
    pad = np.full((NT, M), NL, dtype=np.int64)
    for t in range(NT):
        idx_t = np.nonzero(typ == t)[0]
        pad[t, :len(idx_t)] = idx_t
    pad_t = torch.tensor(pad, device=dev)
    feat_x = torch.zeros(NL + 1, 8, device=dev)
    out_x = torch.zeros(NL + 1, device=dev)
    def el_bmm():
        feat_x[:NL, :7] = tr
        feat_x[:NL, 7] = I_now
        xs = feat_x[pad_t]                                   # [12, M, 8]
        h = torch.relu(torch.bmm(xs, W1) + B1[:, None, :])
        o = (torch.bmm(h, W2) + B2[:, None, :])[..., 0]
        out_x[pad_t.reshape(-1)] = o.reshape(-1)
        v.mul_(v_decay).add_(out_x[:NL])
    bench(f"素子 b 型ごとに詰めて 1回の bmm（詰め {NT}×{M:,}）", el_bmm)
    try:
        def el_core(tr_, I_, pad_, W1_, B1_, W2_, B2_, v_, vd_):
            fx = torch.cat([torch.cat([tr_, I_[:, None]], 1), torch.zeros(1, 8, device=tr_.device)], 0)
            xs = fx[pad_]
            h = torch.relu(torch.bmm(xs, W1_) + B1_[:, None, :])
            o = (torch.bmm(h, W2_) + B2_[:, None, :])[..., 0]
            ox = torch.zeros(fx.shape[0], device=tr_.device).index_put((pad_.reshape(-1),), o.reshape(-1))
            return v_ * vd_ + ox[:-1]
        ec = torch.compile(el_core, dynamic=False)
        bench("素子 c 詰めた bmm を torch.compile", lambda: v.copy_(ec(tr, I_now, pad_t, W1, B1, W2, B2, v, v_decay)))
    except Exception as ex:
        print(f"  素子 c torch.compile：✗ {type(ex).__name__}", flush=True)
    if gpu:
        print(f"VRAM：取り置きの山 {torch.cuda.max_memory_reserved() / 2 ** 30:.2f}GiB・使用の山 {torch.cuda.max_memory_allocated() / 2 ** 30:.2f}GiB", flush=True)

if PARTS:
    if BAKED:
        sys.exit("--parts は --baked と一緒には使わない")
    if not args:
        WARM, NS = 20, 100
    run_parts()
    sys.exit(0)

_hist = []
if gpu:
    torch.cuda.reset_peak_memory_stats()
print("測る（温め {} 歩・記録 {} 歩）".format(WARM, NS), flush=True)
if CUT:
    if not (BAKED and TAG):
        sys.exit("--cut は --baked --tag と一緒に使う")
    import torch._dynamo.config as _dc
    for k_ in ("recompile_limit", "cache_size_limit"):
        if hasattr(_dc, k_):
            setattr(_dc, k_, 64)
    names = list(LINES)
    # 先に：CPU（numpy）で出した答えと照らす。合ったものだけ測る（12-23：GPU だけ中身が違った）
    print("確かめ：CPU の答えと照らす（番号＝撃った辺の番号の違う数・届く量の差・印の差）", flush=True)
    tr[:, 1] = torch.rand(NL, device=dev)
    fired.copy_(torch.rand(N, device=dev) < p_cyc)
    send.copy_(fired); carry_s.zero_(); tag.zero_(); sync()
    recv_np = recv.cpu().numpy().astype(np.int64)              # block の持ち方（受け手 ＋ 口×NL）
    lens_ = np.where(send.cpu().numpy(), deg, 0); cs_ = np.cumsum(lens_)
    tot_ = int(np.where(cs_ <= C, cs_, 0).max()); jn = np.arange(C); va_ = jn < tot_
    sn = np.minimum(np.searchsorted(cs_, jn, side="right"), N - 1)
    en = np.where(va_, start[sn] + (jn - (cs_[sn] - lens_[sn])), 0)
    wn = wgt[torch.tensor(en, device=dev)].float().cpu().numpy() * va_
    I_np = np.bincount(recv_np[en], weights=wn, minlength=NL * 3)
    nt_np = (0.1 * tr[:, 1].cpu().numpy()[recv_np[en] % NL] * va_).astype(np.float16).astype(np.float64)
    def agree(I_, tot, e2, nt, nb, il):
        g = I_.double().cpu().numpy()
        g = g.reshape(NL, 3).T.reshape(-1) if il == "inter" else g
        want = I_np if nb == 3 else I_np.reshape(3, NL).sum(0)
        de = int((e2.cpu().numpy() != en).sum()); d1 = float(np.abs(g - want).max()); d2 = float(np.abs(nt.double().cpu().numpy() - nt_np).max())
        ok = int(tot) == tot_ and de == 0 and d1 < 1e-4 and d2 < 1e-3
        return ok, f"{'○' if ok else '✗'} 本数 {int(tot):,}／{tot_:,}・番号 {de:,}・届く量 {d1:.1e}（{int((np.abs(g - want) > 1e-4).sum()):,}体）・印 {d2:.1e}"
    good = {}
    for nm in names:
        lay_, pk, mode, nb, il = LINES[nm]
        set_layout(lay_); sync()
        rn = recv_np if lay_ == "block" else (recv_np % NL if lay_ == "pure" else recv_np % NL * 3 + recv_np // NL)
        bad = int((recv.cpu().numpy() != rn).sum())
        print(f"  {nm}" + (f"  ⚠️ 受け手の表の書き替えが {bad:,}本ちがう" if bad else ""), flush=True)
        for impl in (("素", "1核") if nm == names[0] else ()) + ("和は外", "和も番号も外"):
            try:
                a_ = [agree(*[x for k_, x in enumerate(line_call(impl, send, post_for(pk), nb, mode)) if k_ < 4], nb, il) for _ in range(2)]
            except Exception as ex:
                print(f"      {impl}：✗ {type(ex).__name__} {str(ex)[:120]}", flush=True)
                continue
            print(f"      {impl}：{a_[0][1]}" + ("" if a_[0] == a_[1] else f" ／ 2回目 {a_[1][1]}"), flush=True)
            if impl not in ("素", "1核") and a_[0][0] and a_[1][0] and not bad:
                good.setdefault(nm, []).append(impl)
    del recv_np
    keep = (fired.clone(), tr[:, 1].clone())                 # あとで グラフに撮った形も同じ答えかを見る
    # 素子も：CPU で回した撃ちと 200周 照らす
    egood = []
    EFORMS = (("groups", 0), ("block", 256), ("block", 512), ("block", 1024), ("fused", 512))
    gc = torch.Generator().manual_seed(3)
    seq = [(torch.poisson(torch.tensor([0.26, 0.085, 0.085]).repeat_interleave(NL) * 4, generator=gc) * 0.25, torch.rand(NL, generator=gc)) for _ in range(200)]
    ec, out_c = GE.Elements(ELEM, typ, "cpu", compile=False, form="block"), []
    for x_, u_ in seq:
        o_ = torch.zeros(NL, dtype=torch.bool); ec.step(x_, u_, o_); out_c.append(o_)
    for form, sg in EFORMS:
        eg, bad, o_ = GE.Elements(ELEM, typ, dev, compile=FAST, form=form, seg=sg or 512), 0, torch.zeros(NL, dtype=torch.bool, device=dev)
        for (x_, u_), w_ in zip(seq, out_c):
            eg.step(x_.to(dev), u_.to(dev), o_); bad += int((o_.cpu() ^ w_).sum())
        n_ = int(sum(int(w_.sum()) for w_ in out_c)); ok = bad <= max(2, n_ * 0.002)
        print(f"  素子 {form}{' 段 ' + str(sg) if sg else ''}：{'○' if ok else '✗'} 違う撃ち {bad:,}／{n_:,}", flush=True)
        if ok:
            egood.append((form, sg))
    # 学びの回りも
    tag[:CS] = torch.rand(CS, device=dev)
    x1, x2 = _ltlc(l_base, l_ar, wgt, tag, l_sig, tag_decay, E), _learn_tag_core(l_base, l_ar, wgt, tag, l_sig, tag_decay, E)
    print(f"  学びの回り：番号 {int((x1[0] != x2[0]).sum()):,}・重さ {float((x1[1].float() - x2[1].float()).abs().max()):.1e}・印 {float((x1[2].float() - x2[2].float()).abs().max()):.1e}", flush=True)
    tag.zero_()
    if not any(LINES[nm][3] == 3 for nm in good) or not egood:
        sys.exit("  ⚠️ 合う形が無い ⇒ 時間は測らない")
    set_layout("block"); tr.zero_()
    res = {}
    todo = [(nm, impl) for nm in names for impl in good.get(nm, [])]
    for key in todo + todo[:1]:                            # 初めの形を 終わりにもう一度（回の中のずれを見る）
        LINE, LINE_IMPL = key
        set_layout(LINES[LINE][0])
        t_, _ = measure(f"線：{LINE}・{LINE_IMPL}", False, True, 1.0)
        res.setdefault(key, []).append(t_)
    eres = {}
    for form, sg in egood + egood[:1]:
        EL = GE.Elements(ELEM, typ, dev, compile=FAST, form=form, seg=sg or 512)
        t_, _ = measure(f"素子：{form}{' 段 ' + str(sg) if sg else ''}（詰め {EL.padded():,}）", True, False, 1.0)
        eres.setdefault((form, sg), []).append(t_)
    t0_, _ = measure("どちらも無し", False, False, 1.0)
    print("まとめ（1歩 ms、どちらも無し を引いた分）", flush=True)
    for (nm, impl), x in res.items():
        print(f"  線：{nm}・{impl}  " + "・".join(f"{y - t0_:.2f}" for y in x), flush=True)
    for (form, sg), x in eres.items():
        print(f"  素子：{form}{' 段 ' + str(sg) if sg else ''}  " + "・".join(f"{y - t0_:.2f}" for y in x), flush=True)
    LINE, LINE_IMPL = min((k_ for k_ in res if LINES[k_[0]][3] == 3), key=lambda k_: min(res[k_]))
    form, sg = min(eres, key=lambda k_: min(eres[k_]))
    set_layout(LINES[LINE][0])
    if gpu:   # グラフに撮って回したときも CPU の答えと同じか
        def one_():
            I_nxt.zero_(); deliver()
        one_(); g_ = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_):
            one_()
        fired.copy_(keep[0]); tr[:, 1] = keep[1]; carry_s.zero_(); tag.zero_()
        g_.replay(); sync()
        d_ = float(np.abs(tag[torch.tensor(en[:tot_], device=dev)].double().cpu().numpy() - nt_np[:tot_]).max())
        g3 = I_nxt.double().cpu().numpy(); g3 = g3.reshape(NL, 3).T.reshape(-1) if LINES[LINE][4] == "inter" else g3
        d1 = float(np.abs(g3 - I_np).max())
        print(f"  グラフで回した形：{'○' if d1 < 1e-4 and d_ < 1e-3 else '✗'} 届く量 {d1:.1e}・印 {d_:.1e}", flush=True)
        del g_; tr.zero_(); tag.zero_(); carry_s.zero_()
    EL = GE.Elements(ELEM, typ, dev, compile=FAST, form=form, seg=sg or 512, layout=LINES[LINE][4])
    t_, _ = measure(f"一番速い組（線：{LINE}・{LINE_IMPL} ／ 素子：{form} {sg}）で 全部 ＋ 学び", True, True, 1.0, True)
    print(f"  ⇒ 全部 ＋ 学び {t_:.2f}ms（実時間の {t_ / STEP_MS * 100:.0f}%）・休み 0.95 なら {t_ / 0.95:.2f}ms（{t_ / 0.95 / STEP_MS * 100:.0f}%）", flush=True)
    if gpu:
        print(f"VRAM：使用の山 {torch.cuda.max_memory_allocated() / 2 ** 30:.2f}GiB", flush=True)
    sys.exit(0)
if QUICK:
    t_learn, _ = measure(f"全部 ＋ 学びの回り（全部の辺 {E:,}本を {SPLIT}歩で1回り・1歩に {CS:,}本）", True, True, 1.0, True)
    print(f"まとめ：全部 ＋ 学び {t_learn:.2f}ms（実時間の {t_learn / STEP_MS * 100:.0f}%）・休み 0.95 なら {t_learn / 0.95:.2f}ms（{t_learn / 0.95 / STEP_MS * 100:.0f}%）", flush=True)
    if gpu:
        print(f"VRAM：使用の山 {torch.cuda.max_memory_allocated() / 2 ** 30:.2f}GiB", flush=True)
    sys.exit(0)
t_all, fe_all = measure("全部（素子 ＋ 線）", True, True, 1.0)
t_line, fe_line = measure("線だけ", False, True, 1.0)
t_elem, _ = measure("素子だけ", True, False, 1.0)
t_none, _ = measure("どちらも無し（くじと跡だけ）", False, False, 1.0)
t_learn, _ = measure(f"全部 ＋ 学びの回り（全部の辺 {E:,}本を {SPLIT}歩で1回り・1歩に {CS:,}本）", True, True, 1.0, True)
print("まとめ：", flush=True)
print(f"  全部 {t_all:.2f}ms（実時間の 1歩 {STEP_MS}ms の {t_all / STEP_MS * 100:.0f}%）", flush=True)
print(f"  どちらも無し {t_none:.2f}ms（くじ・跡・呼び出しの固定の時間に近い）", flush=True)
print(f"  素子の分 {t_elem - t_none:.2f}ms", flush=True)
print(f"  学びの回りの分 {t_learn - t_all:.2f}ms（1歩に {CS:,}本 ⇒ 100万本あたり {(t_learn - t_all) / (CS / 1e6):.3f}ms ／ 全部の辺を {SPLIT}歩＝{SPLIT * STEP_MS / 1000:.2f}秒で1回り）"
      f" ／ 全部 ＋ 学び {t_learn:.2f}ms（実時間の {t_learn / STEP_MS * 100:.0f}%）", flush=True)
if fe_line > 0:
    print(f"  線の分 {t_line - t_none:.2f}ms ／ 撃った辺 100万本あたり {(t_line - t_none) / (fe_line / 1e6):.2f}ms"
          f"（線は 1周ごとに箱 {C:,} 本ぶん回すので、撃った数より箱の大きさで決まる）", flush=True)
if gpu:
    fr, tot = torch.cuda.mem_get_info()
    print(f"VRAM：取り置きの山 {torch.cuda.max_memory_reserved() / 2 ** 30:.2f}GiB・使用の山 {torch.cuda.max_memory_allocated() / 2 ** 30:.2f}GiB ／ GPU 全体 {(tot - fr) / 2 ** 30:.2f}GiB 使用中", flush=True)
