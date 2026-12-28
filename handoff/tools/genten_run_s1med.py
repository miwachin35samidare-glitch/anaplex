"""genten_run_s1med — 組み表_泣き笑い §27 の形（静かな時が 0点）を 6本（乱数3つ × 返す相手2通り）同時に回して、結果を短い字で出す。CPU だけ・GPU は使わない・写しだけ
  使い方：python3 genten_run_s1med.py [分 30] [同時に何本 6]。結果の字は 書き先/結果.txt にも残る。Ctrl+C で全部止まる。もう出来た分は 回し直さない
"""
import os, sys, time, subprocess, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); MIN = float(sys.argv[1]) if len(sys.argv) > 1 else 30; NP = int(sys.argv[2]) if len(sys.argv) > 2 else 6
O = os.path.join(os.path.expanduser("~"), "genten_out", f"s1med_{MIN:g}min"); os.makedirs(O, exist_ok=True); st = 1000 / 10.67; JOB = [(s, p) for s in (0, 1, 2) for p in "01"]; F = lambda s, p: f"{O}/pm_{s}_{p}.npz"
ENV = dict(os.environ, OUTH="0", OUTE="0", OUTI="1", ENTI="0", OUTS="1", OUTPOS="1", S1MED="1", DEC="1", PROBE="60", SNAP=str(int(MIN * 60 - 1)), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NOGPU="1")


def run():
    todo = [j for j in JOB if not os.path.exists(F(*j))]; live = {}; t0 = time.time(); bad = 0
    sys.path.insert(0, H); import genten_net_fast as Q; Q.lib()                                 # C の部分を 先に1度だけ作る
    subprocess.Popen([sys.executable, os.path.join(H, "genten_duty.py"), os.environ.get("DUTY", "0.9"), "-q"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)      # コア1つごとの使用率を 90% までに（DUTY で変える。【み】12-29 00:42）
    try:
        while todo or live:
            while todo and len(live) < NP:
                j = todo.pop(0); lg = open(f"{O}/log_{j[0]}_{j[1]}.txt", "w"); live[j] = subprocess.Popen(["nice", "-n", "15", sys.executable, os.path.join(H, "genten_net_try_wheel.py"), str(j[0]), str(MIN * 60), F(*j)], env=dict(ENV, PICK=j[1], PROG=f"{O}/prog_{j[0]}_{j[1]}"), stdout=lg, stderr=lg, cwd=H)
            time.sleep(5)
            for j in [j for j, p in live.items() if p.poll() is not None]:
                if live.pop(j).returncode: bad += 1; print(f"\n{j} が止まった：", open(f"{O}/log_{j[0]}_{j[1]}.txt").read()[-600:])
            g = lambda j: open(f"{O}/prog_{j[0]}_{j[1]}").read() if os.path.exists(f"{O}/prog_{j[0]}_{j[1]}") else "0"
            print(f"\r経過 {(time.time() - t0) / 60:.1f}分・網の中の時間（{MIN:g}分まで）：" + " ".join(g(j) for j in live) + "   ", end="", flush=True)
    except KeyboardInterrupt:
        for p in live.values(): p.terminate()
        print("\n止めました"); sys.exit(1)
    print(f"\n計算 {(time.time() - t0) / 60:.1f}分・止まった {bad}本")


def show():
    out = []; P = lambda *a: (print(*a), out.append(" ".join(map(str, a)))); A = []; nb = max(1, int(MIN // 5)); B = [(i * 300, (i + 1) * 300) for i in range(nb)] if MIN >= 5 else [(0, MIN * 60)]; half = MIN * 30
    P(f"§27 の形・{MIN:g}分・5分ごと"); f2 = lambda v: " ".join("  - " if v_ != v_ else f"{v_:+.2f}" for v_ in v)
    for s in (0, 1, 2):
        if not all(os.path.exists(F(s, p)) for p in "01"): continue
        R = []; E = []
        for p in "01":
            z = np.load(F(s, p)); N = int(z["n0"]); L = z["L"][:N]; k = L[:, 11].astype(int); g1 = L[:, 7].astype(float) - 1; q = z["said"]; t = q[:, 0].astype(int); e = q[:, 3].astype(int) % 2 == 0; T = len(k); a = np.exp(-1 / (2 * st)); C = np.zeros(T + 1)
            for i in range(T - 1, -1, -1): C[i] = a * C[i + 1] + (1 - a) * g1[i]
            last = np.zeros(T); c = 1e9
            for i in range(T): c = 0 if k[i] else c + 1; last[i] = c / st
            m = np.arange(T) / st; I = [(m >= x) & (m < y) for x, y in B]; J = [(t >= x * st) & (t < y * st) for x, y in B]; mean = lambda v, i: float(v[i].mean()) if i.any() else np.nan; on = np.flatnonzero((k[1:] == 6) & (k[:-1] != 6)) + 1; ans = np.zeros(len(q), bool)
            for x in on:
                j = np.searchsorted(t, x) - 1
                if j >= 0 and x - t[j] < 7 * st: ans[j] = True
            v = C[t.clip(0, T)]; h = (t >= half * st) & (t < N); own = np.isin(k, (1, 2, 3)); R += [int((e & h).sum()), int((~e & h).sum())]; E.append([mean(e, j) for j in J]); w = h & (t < N - 600); o = q[h]; gp = (o[1:, 0] - o[:-1, 0] - o[:-1, 2]) / st; pr = t >= N; mo_ = q[:, 3].astype(int)
            P(f"乱数{s} 返す{p} 声/分", *[int(j.sum() / ((y - x) / 60)) for j, (x, y) in zip(J, B)], "｜自分の声の間の①", f2([mean(g1, own & i) for i in I]), "｜返事中", f2([mean(g1, (k == 6) & i) for i in I]))
            P(f"   後ろ半分：掛かる 来た{mean(v, w & ans):+.2f} 来ない{mean(v, w & ~ans):+.2f}｜無音1〜4秒{mean(g1, (last > 1) & (last <= 4) & (m >= half)):+.2f} 8秒〜{mean(g1, (last > 8) & (m >= half)):+.2f}｜ひと続き/分 {((gp >= 1).sum() + 1) / (MIN / 2):.1f} 種類 {len(set(mo_[h]))} 泣き笑い {mean(mo_ < 2, h):.2f}｜休ませ {int(pr.sum())}音 偶{mean(e, pr):.2f}｜表現 最大{np.convolve(L[:, 12], np.ones(94) / 94, 'valid').max():.1f}｜総量 {z['ES'][-1].mean():.0f} 増{z['DC'][len(z['DC']) // 2:, 0].mean():.0f} 減{z['DC'][len(z['DC']) // 2:, 1].mean():.0f}")
        d = np.array(E[0]) - np.array(E[1]); lo = np.log((R[0] + .5) * (R[3] + .5) / ((R[1] + .5) * (R[2] + .5))); A.append(lo); P("   返された声の差", f2(d), f"｜後ろ半分 {R} オッズ比 {np.exp(lo):.2f}")
    if len(A) > 1: P("まとめ オッズ比 %.2f（誤差 %.2f〜%.2f）" % (np.exp(np.mean(A)), *np.exp(np.mean(A) + np.array([-1, 1]) * np.std(A, ddof=1) / len(A) ** .5)))
    open(f"{O}/結果.txt", "w").write("\n".join(out) + "\n")


if __name__ == "__main__": run(); show()
