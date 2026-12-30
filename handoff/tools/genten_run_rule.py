"""genten_run_rule — 興奮の線の学びの式を 4つ並べて回す（37 の 12-29 夜）。いま・案1（一枚どうしの線を 自分の撃ち − 一枚からの見込み で）・案2（抑えを その場の撃ちに合わせる）・案3（両方）× 乱数3つ。12-30：案4（案1 で 一枚どうしの線を 総量を戻す決まりから外す）・案5（案4 ＋ 案2）・案4b（案4 で 付け替えも 重さを足さない）・案6（一枚どうしの線の先生を 自分の撃ちでなく 下からの入りに）・案7（下からの入り − 一枚からの見込み）・案8（案7 ＋ 抑えへ入る線は学ばない）・案9（案7 ＋ 抑えへ入る線の向きを逆に）・案0b（いまの式のまま 案4b と同じく外す）。CPU だけ・写しだけ
  使い方：python3 genten_run_rule.py [分 30] [同時に何本 6] [案4,案5 …（書かなければ 上の4つ）] [乱数 0,1,2]。書き先 ~/genten_out/rule_○min/結果.txt。Ctrl+C で全部止まる・もう出来た分は 回し直さない
  2分・10分・終わりの姿を 学びを止めて測る（genten_net_try_same.py）。姿は 終わりの分だけ残す（1本 約30MB）
"""
import os, sys, time, subprocess, threading, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); MIN = float(sys.argv[1]) if len(sys.argv) > 1 else 30; NP = int(sys.argv[2]) if len(sys.argv) > 2 else 6
O = os.path.join(os.path.expanduser("~"), "genten_out", f"rule_{MIN:g}min"); os.makedirs(O, exist_ok=True); st = 1000 / 10.67; END = int(MIN * 60 - 1); TS = [t for t in (120, 600) if t < END] + [END]
ALL = {"いま": ("0", "0", "0"), "案1": ("1", "0", "0"), "案2": ("0", "2", "0"), "案3": ("1", "2", "0"), "案4": ("1", "0", "1"), "案5": ("1", "2", "1"), "案4b": ("1", "0", "2"), "案0b": ("0", "0", "2"), "案6": ("2", "0", "0"), "案7": ("3", "0", "0"), "案8": ("3", "0", "0", "1"), "案9": ("3", "0", "0", "2")}; KEY = dict(zip(ALL, "ABCDEFGHIJKL")); ARM = {a: ALL[a] for a in (sys.argv[3].split(",") if len(sys.argv) > 3 else list(ALL)[:4])}; SD = [int(q) for q in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0, 1, 2]; JOB = [(a, s) for s in SD for a in ARM]; F = lambda a, s: f"{O}/{KEY[a]}_{s}"; SM = lambda a, s, t: f"{F(a, s)}_m{t}.npz"
ENV = dict(os.environ, OUTH="0", OUTE="0", OUTI="1", ENTI="0", OUTS="1", OUTPOS="1", S1MED="1", OUTETA="0.1", SNAP=",".join(map(str, TS)), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NOGPU="1")
for k in ("TALK", "OFF", "OFFB", "OFFAT", "PICK", "PROBE", "DIAL", "NEARX", "NEARP", "INHB", "NEARF", "TOI", "WHO", "TRC", "DEC"): ENV.pop(k, None)
live, bad, stop, lock = {}, [], threading.Event(), threading.Lock()


def sh(j, args, env):
    lg = open(f"{F(*j[:2])}_log.txt", "a"); p = subprocess.Popen(["nice", "-n", "15", sys.executable, *args], env=env, stdout=lg, stderr=lg, cwd=H)
    with lock: live[j] = p
    r = p.wait(); live.pop(j, None); return r == 0


def job(j):
    a, s = j; env = dict(ENV, NEARP=ARM[a][0], INHB=ARM[a][1], NEARF=ARM[a][2], TOI=(ARM[a] + ("0",))[3], PROG=f"{F(a, s)}_prog"); todo = [t for t in TS if not os.path.exists(SM(a, s, t))]
    if not todo: return
    ok = os.path.exists(F(a, s) + ".npz") and all(os.path.exists(f"{F(a, s)}_s{t}.pt") for t in todo) or sh(j, ["genten_net_try_wheel.py", str(s), str(MIN * 60), F(a, s) + ".npz"], env)
    for t in todo: ok = ok and not stop.is_set() and sh(j, ["genten_net_try_same.py", str(s), f"{F(a, s)}_s{t}.pt", SM(a, s, t)], env)
    if not ok:
        if not stop.is_set(): bad.append(j); print(f"\n{a} 乱数{s} が止まった：", open(f"{F(a, s)}_log.txt").read()[-600:])
        return
    for t in TS[:-1]: os.path.exists(f"{F(a, s)}_s{t}.pt") and os.remove(f"{F(a, s)}_s{t}.pt")


def run():
    sys.path.insert(0, H); import genten_net_fast as Q; Q.lib(); q = list(JOB); t0 = time.time(); [os.remove(f"{F(*j[:2])}_prog") for j in JOB if os.path.exists(f"{F(*j[:2])}_prog")]
    subprocess.Popen([sys.executable, os.path.join(H, "genten_duty.py"), os.environ.get("DUTY", "0.9"), "-q"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)      # コア1つごとの使用率を 90% までに（【み】12-29 00:42）
    def loop():
        while not stop.is_set() and len(bad) < 3:
            with lock: j = q.pop(0) if q else None
            if j is None: return
            job(j)
    T = [threading.Thread(target=loop, daemon=True) for _ in range(NP)]; [t.start() for t in T]
    try:
        while any(t.is_alive() for t in T):
            time.sleep(5); g = lambda j: open(f"{F(*j[:2])}_prog").read() if os.path.exists(f"{F(*j[:2])}_prog") else "-"; l = list(live)
            print(f"\r経過 {(time.time() - t0) / 60:.1f}分・待ち {len(q)}本・いま {len(l)}本・網の中の時間（{MIN:g}分まで）：" + " ".join(g(j) for j in l) + "      ", end="", flush=True)
    except KeyboardInterrupt:
        stop.set(); [p.terminate() for p in list(live.values())]; print("\n止めました"); sys.exit(1)
    print(f"\n計算 {(time.time() - t0) / 60:.1f}分・止まった {len(bad)}本")


def meas(p):
    z = np.load(p); S, Z, cl, od, T = z["S"].astype(float), z["Z"], z["cl"], z["od"], z["T"]; o = []; l = od[od < 3]
    for j in range(4):
        X = S[od < 3][:, 0][:, Z[j] & (cl == 0)]; v = np.mean([X[l == a].var(0, ddof=1) for a in range(3)], 0); m = X.mean(0); k = m > .05; o.append((T[j, 0], T[j, 2], T[j, 3], T[j, 5], v[k].sum() / max(m[k].sum(), 1e-9), X.mean() / 46 / .01067))      # 似かた・当て（聞いた・初めて）・見込み（来た）・毎回のばらつき÷平均・撃ち
    return np.array(o)


def inside(p):
    import torch
    s = torch.load(p, map_location="cpu")["net"]; b = s["bun"].numpy(); rc = s["recv"].numpy() >> 2; sn = np.repeat(np.arange(len(s["deg"])), s["deg"].numpy()); w = s["w"].numpy(); m = np.isin(b, (2, 3)); n = len(s["deg"]) + 1; k = rc[m].astype(np.int64) * n + sn[m]; k2 = sn[m].astype(np.int64) * n + rc[m]; u = np.unique(k); h = u[np.minimum(np.searchsorted(u, k2), len(u) - 1)] == k2
    rep = s["is_rep"].numpy(); r = s["rate"].numpy()[rep]; A = lambda q: np.bincount(rc[b == q], w[b == q], len(rep))[rep].mean(); return (w[m] * h).sum() / w[m].sum(), (r < .1).mean(), A(2), A(3), A(12) + A(13)


def show():
    out = []; P = lambda *a: (print(*a), out.append(" ".join(map(str, a)))); P(f"興奮の線の学びの式・{MIN:g}分・小さい網の写し。並びは 耳・下・中・上（乱数の平均）。ばら ＝ 同じ言葉の時の 毎回のばらつき÷平均")
    for a in ARM:
        ss = [s for s in SD if all(os.path.exists(SM(a, s, t)) for t in TS)]
        if not ss: continue
        P(f"■ {a}（乱数 {len(ss)}つ）")
        for t in TS:
            R = np.stack([meas(SM(a, s, t)) for s in ss]); m = R.mean(0); f = lambda c, n=2: " ".join(f"{x:.{n}f}" for x in m[:, c]); P(f"  {t:>4}秒 似かた {f(0)}｜当て {f(1)}｜初めて {f(2)}｜見込み来た {f(3)}｜ばら {f(4, 1)}｜撃ち {f(5, 1)}｜中・上の似かた 乱数ごと", " ".join(f"{x[2, 0]:+.2f}/{x[3, 0]:+.2f}" for x in R)); g_ = lambda c, q: " ".join(f"{x[2:, c].mean():.{q}f}" for x in R); P(f"       乱数ごと（中・上の平均）当 {g_(1, 2)}｜ばら {g_(4, 1)}")
        I = np.array([inside(f"{F(a, s)}_s{END}.pt") for s in ss]); P("  終わりの網：行き帰りの線の割合", " ".join(f"{x:.2f}" for x in I[:, 0]), "｜黙る体", " ".join(f"{x:.2f}" for x in I[:, 1]), "｜総量 近く %.0f 遠く %.0f 抑え %.0f" % tuple(I[:, 2:].mean(0)))
        V = []
        for s in ss: z = np.load(F(a, s) + ".npz"); L = z["L"]; q = z["said"]; h = len(L) // 2; k = L[h:, 11].astype(int); V.append(((q[:, 0] >= h).sum() / (MIN / 2), len(set(q[q[:, 0] >= h, 3])), 100 * np.isin(k, (1, 2, 3)).mean(), np.convolve(L[:, 12], np.ones(94) / 94, "valid").max(), L[h:, 12].mean()))
        P("  後ろ半分：声/分", " ".join(f"{v[0]:.0f}" for v in V), "種類", " ".join(str(v[1]) for v in V), "自分の声の時間%", " ".join(f"{v[2]:.0f}" for v in V), "｜表現 平均", " ".join(f"{v[4]:.1f}" for v in V), "最大", " ".join(f"{v[3]:.1f}" for v in V))
    open(f"{O}/結果.txt", "w").write("\n".join(out) + "\n")


if __name__ == "__main__": run(); show()
