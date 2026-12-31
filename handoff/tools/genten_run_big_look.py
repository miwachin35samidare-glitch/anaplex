"""genten_run_big_look — 本番の大きさで 10分育てた網（~/genten_out/big_案8_0/net.pt）が なぜ崩れたかを見る。学ばせない・net.pt は読むだけ（arkhe 用。計画の段3。12-31 17:47 の結果を受けて）
  使い方：python3 genten_run_big_look.py [乱数 0]   TOI=0 で 案7・GRP（④で戻す組の名前を / で。書かなければ 全部）・RP（1つの物を見せる回数 3）・ONLY=speed で ① だけ・CPU で通しだけ：SMALL=1
  ① 1歩の時間が どこに掛かっているか（部品ごと。箱 3通り）② 束ごとに 表現の体へ入る重さの合計が 始めの何倍か ③ 撃ち方（どこが・どれだけ一斉に）④ 束の組を 始めの線に戻すと 毎回のばらつきが戻るか
"""
import os, sys, time
for k_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k_] = "4"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import genten_net_try as G, genten_net_gpu as B
sd = int((sys.argv[1:] or ["0"])[0]); SMALL = "SMALL" in os.environ; TOI = int(os.environ.get("TOI", 1)); DUTY = float(os.environ.get("ANAPLEX_DUTY", ".9")); RP = int(os.environ.get("RP", 3)); dev = "cpu" if SMALL else "cuda"; st = 1000 / G.STEP
O = os.path.join(os.path.expanduser("~"), "genten_out", f"{'small' if SMALL else 'big'}_{'案8' if TOI else '案7'}_{sd}"); pt = f"{O}/net.pt"; G.Net.kap *= 1 / 30; torch.set_num_threads(2 if SMALL else 4)
if not os.path.exists(pt): sys.exit(f"育てた網がありません（{pt}）")
LOG = open(f"{O}/見る.txt", "a")
def P(*a): x = " ".join(map(str, a)); print("\r" + x + " " * 12, flush=True); LOG.write(x + "\n"); LOG.flush()
sync = (lambda: None) if SMALL else torch.cuda.synchronize
if not SMALL:
    if not torch.cuda.is_available(): sys.exit("GPU が見えません")
    import torch._inductor.config as _ic; _ic.assert_indirect_indexing = False
    if torch.cuda.mem_get_info()[0] < 7 * 2**30: sys.exit("GPU の空きが 7GiB より少ないので始めません")


def main():
    T0 = time.time(); P(f"== {time.strftime('%m-%d %H:%M')} 育てた網を見る（学ばせない）・{'小さい網' if SMALL else '本番の大きさ'}・{'案8' if TOI else '案7'}・乱数 {sd}"); print("網を組んでいます（1分ほど）", flush=True)
    N = G.Net((G.small if SMALL else G.full)(seed=sd, dev="cpu", try_=("r0", "tg", "lf", "s1"), nearP=3, toI=TOI, entI=0, **({} if SMALL else dict(lean=1, dz=3.5)))); s = B.Big(N, dev, compile=not SMALL, room=5); names = [b[0] for b in N.BUNDLES]; dz = s.c.get("dz", 1.)
    r0, w0 = s.recv.cpu().clone(), s.w.cpu().clone(); S0 = N.S0.numpy().copy(); bun = s.bun.long()[:s.E]; del N.w, N.tag, N.recv, N.bun, N.hin; d = torch.load(pt, weights_only=True); s.restore(d["net"]); keep = s.state(); P(f"{d['sec'] / 60:.0f}分まで育てた網を読みました（{time.time() - T0:.0f}秒）")
    E_, V = s.c["ears"], s.c["eyes"]; q = np.random.default_rng(sd + 50); sym = (q.random((8, 40)) < .25).astype(float); seq = q.integers(8, size=(6, 6)); pic = (q.random((6, V)) < .2).astype(float); PIN = {}
    def pin(w, v, j):
        k = (w, v, j if j < 6 else 9)
        if k not in PIN: b_ = sym[seq[w][j]] if w >= 0 and j < 6 else np.zeros(40); PIN[k] = torch.tensor(np.r_[2 + 58 * np.repeat(b_, E_ // 40), 1 + 25 * (pic[v] if v >= 0 else np.zeros(V))] * G.DT / 1000, dtype=torch.float32, device=s.dev)
        return PIN[k]
    # ① 部品ごとの時間（グラフに撮らず、1つずつ終わりを待って測る。待つぶん 本当より少し長い）
    for room in (5, 1.25, .3) if not SMALL else (5,):
        s.restore(keep); s.box(room); s.c["learn"] = 1; TM = {}; F0 = {}
        def wrap(k, f):
            def g_(*a):
                sync(); t = time.perf_counter(); o = f(*a); sync(); TM[k] = TM.get(k, 0.) + time.perf_counter() - t; return o
            return g_
        for i in range(12): s.step(pin(i // 72, i // 72, i // 9 % 8))
        for k in ("k_del", "k_late", "k_body", "k_hin", "k_hout", "k_sw"): F0[k] = getattr(s, k); setattr(s, k, wrap(k, F0[k]))
        sync(); t1 = time.perf_counter()
        for i in range(20): s.step(pin(0, 0, i // 9 % 8)); time.sleep(0 if SMALL else .005)
        sync(); al = (time.perf_counter() - t1) / 20 * 1000 - (0 if SMALL else 5)
        for k, f in F0.items(): setattr(s, k, f)
        nm = dict(k_del="届ける", k_late="もう一度訪ねる", k_body="体", k_hin="海馬へ", k_hout="海馬から", k_sw="重さへ移す・付け替え"); P(f"① 箱 {s.C1 / 1e4:.0f}万（海馬 {s.CH1 / 1e4:.0f}万・もう一度 {s.C2 / 1e4:.0f}万）：1歩 {al:.1f}ms ＝ " + "・".join(f"{nm[k]} {v / 20 * 1000:.1f}" for k, v in TM.items()) + f"・ほか {al - sum(TM.values()) / 20 * 1000:.1f}")
    if os.environ.get("ONLY") == "speed": return
    s.box(5); s.restore(keep); s.c["learn"] = 0
    if not SMALL: s.capture(((False, False, True),))
    # ② 束ごとの重さ
    rep = np.flatnonzero(s.cls == G.REP); isr = torch.as_tensor(s.cls == G.REP, device=s.dev); nb = len(names); inh = torch.as_tensor(np.isin(s.cls, (G.INS, G.IND)), device=s.dev); r0d, w0d = r0.to(s.dev), w0.to(s.dev); CH = 1 << 23
    def by(m, rv, w):
        o = torch.zeros(nb, device=s.dev, dtype=torch.float64)
        for a in range(0, s.E, CH): e = slice(a, min(s.E, a + CH)); o.index_add_(0, bun[e], (w[e] * m[rv[e].long() >> 3]).double())
        return o.cpu().numpy()
    for t_, m in (("表現の体", isr), ("一枚の抑えの体", inh)):
        a, b = by(m, r0d, w0d), by(m, s.recv, s.w); P(f"② {t_}へ入る重さ（1体あたり 始め → いま）：" + "・".join(f"{names[k]} {a[k] / int(m.sum()):.1f}→{b[k] / int(m.sum()):.1f}" for k in range(nb) if a[k] + b[k] > 0))
    Sn = s.Sum.cpu().numpy(); f = lambda c_: "／".join(f"{x:.2f}" for x in np.percentile((Sn[rep, c_] / np.maximum(S0[rep, c_], 1e-9)), (5, 50, 95))); P(f"   総量の目標 ÷ 始め（下から 5%・真ん中・95%）：下から {f(0)}・それ以外 {f(1)}")
    # ③④ 撃ち方
    dp = s.depth[rep] / dz; L_ = s.side[rep] == 0; Z = [("耳のそば", L_ & (dp <= .5)), ("耳側の手前・中", L_ & (dp > .5) & (dp <= 11.5)), ("奥", dp > 11.5), ("目側の手前・中", ~L_ & (dp > .5) & (dp <= 11.5)), ("目のそば", ~L_ & (dp <= .5))]; rt = torch.as_tensor(rep, device=s.dev); hip = torch.as_tensor(s.cls == G.HE, device=s.dev)
    gx = torch.as_tensor((N.X[rep] * 8 // s.c["W"]).astype(int) + 8 * (N.Y[rep] * 6 // s.c["H"]).astype(int), device=s.dev); gn = torch.zeros(48, device=s.dev).index_add_(0, gx, torch.ones(len(rep), device=s.dev))
    def cen(C, l, m, v): M = np.stack([((C[l == k] - m) / v).mean(0) for k in range(6)]); return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    def dec(C, l):
        n = 0
        for k in range(RP): t = np.arange(len(l)) // 6 == k; a = ~t; m, v = C[a].mean(0), C[a].std(0) + .5; n += (((C[t] - m) / v @ cen(C[a], l[a], m, v).T).argmax(1) == l[t]).sum()
        return n / len(l)
    def vary(C, l): v = np.mean([C[l == k].var(0, ddof=1) for k in range(6)], 0); m = C.mean(0); k = m > .05; return float(v[k].sum() / max(m[k].sum(), 1e-9))
    def look(tag, full=False):
        torch.manual_seed(5); g = np.random.default_rng(999); R = []; A = []; HI = []; res = {}; c0 = int(s.cntr["carry"]); t1 = time.time()
        for i in range(60): s.step(pin(-1, -1, 9))
        for kind in ("聞く", "見る"):
            o = np.concatenate([g.permutation(6) for _ in range(RP)]); C = []
            for w in o:
                a = torch.zeros(len(rep), device=s.dev)
                for k in range(72):
                    t2 = time.perf_counter(); y = s.step(pin(w, -1, k // 9) if kind == "聞く" else pin(-1, w, k // 9)); z = y[:s.n][rt].clone(); a += z; R.append(z.mean()); A.append(torch.zeros(48, device=s.dev).index_add_(0, gx, z) / gn); HI.append(y[:s.n][hip].mean()); sync()
                    if not SMALL and DUTY < 1: time.sleep((time.perf_counter() - t2) * (1 / DUTY - 1))
                C.append(a)
            res[kind] = (torch.stack(C).cpu().numpy(), o)
        R, A, HI = torch.stack(R).cpu().numpy() * st, torch.stack(A).cpu().numpy() * st, torch.stack(HI).cpu().numpy() * st; (a, la), (b, lb) = res["聞く"], res["見る"]; far = Z[2][1]
        P(f"④ {tag}：毎回のばらつき {(vary(a, la) + vary(b, lb)) / 2:.1f}・奥 聞いて {dec(a[:, far], la):.2f}／見て {dec(b[:, far], lb):.2f}・表現 平均 {R.mean():.2f}Hz（1歩の 95% {np.percentile(R, 95):.1f}・最大 {R.max():.1f}）・海馬 平均 {HI.mean():.2f}Hz（最大 {HI.max():.1f}）・あふれ {int(s.cntr['carry']) - c0:,}　[{time.time() - t1:.0f}秒]")
        if not full: return
        C = np.concatenate([a, b]); mx = C.max(0); v = C.var(0); P(f"③ 1回（0.77秒）に いちばん多く撃った体：真ん中 {np.median(mx):.0f}発・上位1% {np.percentile(mx, 99):.0f}発・最大 {mx.max():.0f}発・散りの半分を持つ体の割合 {(np.cumsum(np.sort(v)[::-1]) < v.sum() / 2).mean():.1%}")
        P("   所ごと：" + "・".join(f"{n_} 平均 {C[:, z].mean() / .768:.1f}Hz・1回ごとの幅 {C[:, z].mean(1).min() / .768:.1f}〜{C[:, z].mean(1).max() / .768:.1f}" for n_, z in Z)); hot = R > 3 * np.median(R) + 1; k_ = np.flatnonzero(np.diff(np.r_[0, hot, 0])); L = (k_[1::2] - k_[::2]) * G.STEP
        P(f"   一斉の山（ふだんの3倍より上）：{len(L)}回・長さ 真ん中 {np.median(L) if len(L) else 0:.0f}ms・最長 {L.max() if len(L) else 0:.0f}ms・その間に撃つ割合 {R[hot].sum() / R.sum():.0%}。山の時と 海馬の撃ちの重なり（相関） {np.corrcoef(R, HI)[0, 1]:.2f}")
        t = int(R.argmax()); P(f"   いちばん高い山の前後（1歩 10.7ms・全体 Hz）：" + " ".join(f"{x:.0f}" for x in R[max(0, t - 10):t + 14])); P("   その時の一枚（左が耳と目・右が奥。横8×縦6・Hz）：" + " / ".join(" ".join(f"{x:.0f}" for x in A[t].reshape(6, 8)[y]) for y in range(6))); P("   山の始まり 5歩前：" + " / ".join(" ".join(f"{x:.0f}" for x in A[max(0, t - 5)].reshape(6, 8)[y]) for y in range(6)))
    look("そのまま", True); ix = lambda *k: [i for i, n_ in enumerate(names) if any(q_ in n_ for q_ in k)]
    GR = [("近く・遠く", ix("表現 → 表現")), ("抑え → 一枚", ix("抑え(細) → 一枚", "抑え(樹) → 一枚")), ("→ 抑え", ix("入口 → 抑え", "表現 → 抑え")), ("近く・遠く・抑え →・→ 抑え", ix("表現 → 表現", "→ 一枚", "入口 → 抑え", "表現 → 抑え")), ("海馬 → 表現", ix("海馬 → 表現")), ("海馬の全部", ix("海馬")), ("縦（入口・下から）", ix("入口 → 表現", "誤差（下）→ 表現（上）")), ("出口の写し →", ix("出口の写し → 表現"))]
    if os.environ.get("GRP"): GR = [g for g in GR if g[0] in os.environ["GRP"].split("/")]
    for nm, k in GR:
        s.restore(keep); K = torch.zeros(nb, dtype=torch.bool, device=s.dev); K[k] = True
        for a in range(0, s.E, CH): e = slice(a, min(s.E, a + CH)); m = K[bun[e]]; s.recv[e] = torch.where(m, r0d[e], s.recv[e]); s.w[e] = torch.where(m, w0d[e], s.w[e])
        look(f"「{nm}」だけ 始めの線に戻す")
    P(f"おわり {time.strftime('%H:%M')}（{(time.time() - T0) / 60:.0f}分）。書き先 {O}/見る.txt")


try: main()
except KeyboardInterrupt: P("止めました"); sys.exit(1)
except RuntimeError as e: P("⚠️", str(e)[:1500]); sys.exit(1)
