"""genten_run_life — 目と耳を一緒に使う暮らしを 長く回す（みわ 12-30 21:10「間の調整は一枚が掘れたらいけるかな？」）。写しだけ・CPU だけ
  網：耳と目を どちらも左に差し、手前だけを 感覚ごとに分け、奥を広くした形（FORM r0,tg,lf,s1。環境変数 SPLIT=s1,sp なら 中も分ける形 sp と両方。eq ＝ 手前だけ分けて 線の本数を半々。DUTY=0.8 で コアの使用率の上限を変える）・案8（NEARP=3 TOI=1）
  使い方：python3 genten_run_life.py [分 120] [同時に何本 6] [乱数 0,1,2,3,4,5]。書き先 ~/genten_out/life_s1_○min/結果.txt。Ctrl+C で全部止まる・終わった乱数は 回し直さない
"""
import os, re, sys, time, subprocess
H = os.path.dirname(os.path.abspath(__file__)); A = sys.argv[1:] + [None] * 3; MIN = float(A[0] or 120); NP = int(A[1] or 6); SPS = os.environ.get("SPLIT", "s1").split(","); DU = float(os.environ.get("DUTY", "0.9")); NAME = dict(eq="手前だけ分ける＋中と奥の線の本数を 耳と目で半々", s1="手前だけ分ける", sp="手前と中を分ける"); SD = [int(x) for x in (A[2] or "0,1,2,3,4,5").split(",")]
O = {k: os.path.join(os.path.expanduser("~"), "genten_out", f"life_{k}_{MIN:g}min") for k in SPS}; [os.makedirs(o, exist_ok=True) for o in O.values()]; JOB = [(k, s) for k in SPS for s in SD]; TS = [t for t in (600, 1800) if t < MIN * 60] + [int(MIN * 60)]; F = lambda j: f"{O[j[0]]}/{j[1]}"; Z = ["耳", "下", "中", "上", "目側の中", "目側の下", "目"]
ENV = dict(os.environ, ENTI="0", NOGPU="1", NEARP="3", TOI="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"); [ENV.pop(k, None) for k in ("EYER", "LFY", "KH", "TH", "SAVE")]
fin = lambda s: os.path.exists(F(s) + ".txt") and "秒で計算" in open(F(s) + ".txt").read()


def cpu(p):
    try: a = open(f"/proc/{p.pid}/stat").read().rsplit(")", 1)[1].split(); return (int(a[11]) + int(a[12])) / os.sysconf("SC_CLK_TCK")
    except OSError: return None


def run():
    sys.path.insert(0, H); import genten_net_fast as Q; Q.lib(); q = [j for j in JOB if not fin(j)]; [os.remove(F(j) + "_prog") for j in q if os.path.exists(F(j) + "_prog")]; live, bad, t0 = {}, [], time.time(); old = {}
    duty = subprocess.Popen([sys.executable, os.path.join(H, "genten_duty.py"), str(DU), "-q"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)      # コア1つごとの使用率を 90% までに（【み】12-29 00:42）
    try:
        while q or live:
            while q and len(live) < NP:
                s = q.pop(0); f = open(F(s) + ".txt", "w"); live[s] = subprocess.Popen(["nice", "-n", "15", sys.executable, "genten_net_try_life.py", "pair", str(s[1]), ",".join(map(str, TS))], env=dict(ENV, FORM="r0,tg,lf," + dict(eq="s1,eq").get(s[0], s[0]), PROG=F(s) + "_prog"), stdout=f, stderr=f, cwd=H)
            time.sleep(5)
            for s in [s for s, p in live.items() if p.poll() is not None]:
                live.pop(s)
                if not fin(s): bad.append(s); print(f"\n{NAME[s[0]]} 乱数{s[1]} が止まった：", open(F(s) + ".txt").read()[-600:])
            now = {s: (time.time(), cpu(p)) for s, p in live.items()}; u = [(now[s][1] - old[s][1]) / (now[s][0] - old[s][0]) for s in now if s in old and None not in (now[s][1], old[s][1])]; old = now
            g = lambda s: open(F(s) + "_prog").read() if os.path.exists(F(s) + "_prog") else "-"; print(f"\r経過 {(time.time() - t0) / 60:.1f}分・待ち {len(q)}本・いま {len(live)}本・コアの使用率 {max(u) * 100 if u else 0:.0f}%（上限 {DU * 100:.0f}%）・網の中の時間（{MIN:g}分まで）：" + " ".join(map(g, live)) + "      ", end="", flush=True)
    except KeyboardInterrupt: [p.terminate() for p in live.values()]; print("\n止めました"); sys.exit(1)
    print(f"\n計算 {(time.time() - t0) / 60:.1f}分・止まった {len(bad)}本")


def show():
    out = []; P = lambda x: (print(x), out.append(x)); P(f"目と耳の暮らし・{MIN:g}分・左に耳と目／奥を広く・案8。聞いて／見て／結びつき（6択 ＝ .17）")
    for k in SPS:
        ss = [(k, s) for s in SD if fin((k, s))]; P(f"■ {NAME[k]}（乱数 {len(ss)}つ）")
        for t in [0] + TS:
            R = [[tuple(map(float, x)) for x in re.findall(r"([\d.]+)/([\d.]+)/([\d.]+)", l)] for j in ss for l in open(F(j) + ".txt") if l.strip().startswith(f"{t}秒 ")]
            if not R: continue
            P(f"  {t:>4}秒 " + "　".join(z + " " + "/".join(f"{sum(r[i][j] for r in R) / len(R):.2f}" for j in range(3)) for i, z in enumerate(Z))); P("        上（奥）を 乱数ごと " + " ".join("/".join(f"{v:.2f}" for v in r[3]) for r in R))
    for o in O.values(): open(f"{o}/結果.txt", "w").write("\n".join(out) + "\n")


if __name__ == "__main__": run(); show()
