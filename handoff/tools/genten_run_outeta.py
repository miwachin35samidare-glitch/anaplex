"""genten_run_outeta — 声の線（表現 → 出口）の学びの速さを 1/3・1/10・1/30 に並べて回す（組み表_泣き笑い §28）。1つの速さに 6本（乱数3つ × 返す相手2通り）。CPU だけ・写しだけ
  使い方：python3 genten_run_outeta.py [分 30] [同時に何本 6]。書き先 ~/genten_out/outeta_○min/結果.txt。Ctrl+C で全部止まる・もう出来た分は 回し直さない
"""
import os, sys, time, subprocess, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); MIN = float(sys.argv[1]) if len(sys.argv) > 1 else 30; NP = int(sys.argv[2]) if len(sys.argv) > 2 else 6
O = os.path.join(os.path.expanduser("~"), "genten_out", f"outeta_{MIN:g}min"); os.makedirs(O, exist_ok=True); st = 1000 / 10.67; EV = {"1/3": .3333, "1/10": .1, "1/30": .0333}; JOB = [(v, s, p) for v in ("1/10", "1/3", "1/30") for s in (0, 1, 2) for p in "01"]
nm = lambda j: f"{j[0].replace('/', '_')}_{j[1]}_{j[2]}"; F = lambda *j: f"{O}/v{nm(j)}.npz"
ENV = dict(os.environ, OUTH="0", OUTE="0", OUTI="1", ENTI="0", OUTS="1", OUTPOS="1", S1MED="1", DEC="1", TRC="1", TRCW="120", PROBE="60", SNAP=str(int(MIN * 60 - 1)), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NOGPU="1")


def run():
    todo = [j for j in JOB if not os.path.exists(F(*j)[:-4] + "_trc.npz")]; live = {}; t0 = time.time(); bad = 0; sys.path.insert(0, H); import genten_net_fast as Q; Q.lib()
    subprocess.Popen([sys.executable, os.path.join(H, "genten_duty.py"), os.environ.get("DUTY", "0.9"), "-q"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)      # コア1つごとの使用率を 90% までに（DUTY で変える。【み】12-29 00:42）
    try:
        while todo or live:
            while todo and len(live) < NP:
                j = todo.pop(0); lg = open(f"{O}/log_{nm(j)}.txt", "w"); os.path.exists(f"{O}/prog_{nm(j)}") and os.remove(f"{O}/prog_{nm(j)}")
                live[j] = subprocess.Popen(["nice", "-n", "15", sys.executable, os.path.join(H, "genten_net_try_wheel.py"), str(j[1]), str(MIN * 60), F(*j)], env=dict(ENV, PICK=j[2], OUTETA=str(EV[j[0]]), PROG=f"{O}/prog_{nm(j)}"), stdout=lg, stderr=lg, cwd=H)
            time.sleep(5)
            for j in [j for j, p in live.items() if p.poll() is not None]:
                if live.pop(j).returncode: bad += 1; print(f"\n{j} が止まった：", open(f"{O}/log_{nm(j)}.txt").read()[-600:])
            if bad >= 3: raise KeyboardInterrupt
            g = lambda j: open(f"{O}/prog_{nm(j)}").read() if os.path.exists(f"{O}/prog_{nm(j)}") else "0"
            print(f"\r経過 {(time.time() - t0) / 60:.1f}分・残り {len(todo) + len(live)}/{len(JOB)}本・網の中の時間（{MIN:g}分まで）：" + " ".join(g(j) for j in live) + "      ", end="", flush=True)
    except KeyboardInterrupt:
        for p in live.values(): p.terminate()
        print("\n止めました"); sys.exit(1)
    print(f"\n計算 {(time.time() - t0) / 60:.1f}分・止まった {bad}本")


def one(v, s, p):
    z = np.load(F(v, s, p)); T_ = np.load(F(v, s, p)[:-4] + "_trc.npz"); N = int(z["n0"]); L = z["L"][:N]; k = L[:, 11].astype(int); g = L[:, 7] - 1; q = z["said"]; q = q[q[:, 0] < N]; t = q[:, 0].astype(int); m = q[:, 3].astype(int); e = m % 2 == 0; h = t >= N // 2; ans = np.zeros(len(q), bool)
    for x in np.flatnonzero((k[1:] == 6) & (k[:-1] != 6)) + 1:
        j = np.searchsorted(t, x) - 1
        if j >= 0 and x - t[j] < 7 * st: ans[j] = True
    rows = []
    for i in np.flatnonzero((m % 2 == int(p)) & (t > N // 6)):                                      # 返事は くじ ⇒ もらった声と もらわなかった声（どちらも返す種類）で、その後 1〜10分に 同じ音が出る割合を比べる
        w = (t > t[i] + 60 * st) & (t <= t[i] + 600 * st)
        if w.sum() >= 10: rows.append((m[i] > 1, ans[i], (m[w] == m[i]).mean()))
    r = np.array(rows, float).reshape(-1, 3); df = [100 * (r[(r[:, 0] == c) & (r[:, 1] == 1), 2].mean() - r[(r[:, 0] == c) & (r[:, 1] == 0), 2].mean()) if ((r[:, 0] == c) & (r[:, 1] == 1)).sum() > 2 and ((r[:, 0] == c) & (r[:, 1] == 0)).sum() > 2 else np.nan for c in (0, 1)]
    R = T_["TR"]; i = R[:, 0].astype(int); i_ok = i < len(q); R, i = R[i_ok], i[i_ok]; tr = [np.nanmean(R[ans[i] & (t[i] > N // 6), 1 + c]) - np.nanmean(R[~ans[i] & (t[i] > N // 6), 1 + c]) for c in (2, 6, 8)] if len(i) else [np.nan] * 3
    V, W = T_["WS"].astype(np.float32), T_["WR"]; va, vb = int(T_["va"]), int(T_["vb"]); cr = []
    for d in (1, 5):
        c = [np.corrcoef(V[b][x], V[b + d][x])[0, 1] for b in range(len(V) // 3, len(V) - d) for x in [(W[b] == W[b + d]) & (W[b] >= va) & (W[b] < vb)]]; cr.append(np.mean(c) if c else np.nan)
    o = q[h]; gp = (o[1:, 0] - o[:-1, 0] - o[:-1, 2]) / st; own = np.isin(k, (1, 2, 3)); hh = np.arange(N) >= N // 2
    return dict(n=[int((e & h).sum()), int((~e & h).sum())], v=h.sum() / (MIN / 2), hz=((gp >= 1).sum() + 1) / (MIN / 2), kinds=len(set(m[h])), cry=(m[h] < 2).mean() if h.any() else np.nan, own=g[own & hh].mean() if (own & hh).any() else np.nan, tr=tr, cr=cr, df=df, S=z["ES"][-1].mean() if len(z["ES"]) else np.nan, mx=np.convolve(L[:, 12], np.ones(94) / 94, "valid").max(), inc=z["DC"][len(z["DC"]) // 2:, 0].mean() if len(z["DC"]) else np.nan)


def show():
    out = []; P = lambda *a: (print(*a), out.append(" ".join(map(str, a)))); ms = lambda x: (lambda y: f"{y.mean():+.2f}±{y.std(ddof=1) / len(y) ** .5:.2f}" if len(y) > 1 else "-")(np.array(x, float)[~np.isnan(np.array(x, float))]); P(f"§28 声の線の学びの速さ・{MIN:g}分・後ろ半分")
    for v in EV:
        if not all(os.path.exists(F(v, s, p)[:-4] + "_trc.npz") for s in (0, 1, 2) for p in "01"): continue
        D = {(s, p): one(v, s, p) for s in (0, 1, 2) for p in "01"}; X = list(D.values()); A = []; a = lambda f: " ".join(f(x) for x in X)
        for s in (0, 1, 2): a0, b0 = D[s, "0"]["n"]; a1, b1 = D[s, "1"]["n"]; A.append(np.log((a0 + .5) * (b1 + .5) / ((b0 + .5) * (a1 + .5))))
        P(f"■ 速さ {v}　オッズ比 " + " ".join(f"{np.exp(x):.2f}" for x in A) + "（まとめ %.2f、誤差 %.2f〜%.2f）" % (np.exp(np.mean(A)), *np.exp(np.mean(A) + np.array([-1, 1]) * np.std(A, ddof=1) / 3 ** .5)), "数", a(lambda x: f"{x['n'][0]}/{x['n'][1]}"))
        P("  もらった音が 1〜10分後に出る割合の差（%）：泣き笑い", ms([x["df"][0] for x in X]), "ほかの音", ms([x["df"][1] for x in X]), "｜ほめの差が線に残る 3秒", ms([x["tr"][0] for x in X]), "40秒", ms([x["tr"][1] for x in X]), "160秒", ms([x["tr"][2] for x in X]))
        P("  線の相関 2分後", a(lambda x: f"{x['cr'][0]:.2f}"), "10分後", a(lambda x: f"{x['cr'][1]:.2f}"), "｜増", a(lambda x: f"{x['inc']:.0f}"), "総量", a(lambda x: f"{x['S']:.0f}"))
        P("  声/分", a(lambda x: f"{x['v']:.0f}"), "ひと続き", a(lambda x: f"{x['hz']:.0f}"), "種類", a(lambda x: str(x["kinds"])), "泣き笑い", a(lambda x: f"{x['cry']:.2f}"), "自分の声の①", a(lambda x: f"{x['own']:+.2f}"), "表現 最大 %.1f" % max(x["mx"] for x in X))
    open(f"{O}/結果.txt", "w").write("\n".join(out) + "\n")


if __name__ == "__main__": run(); show()
