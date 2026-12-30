"""genten_run_swap — 案7・案8 で 何が中身を消すか：前の網と 後の網で、線の束を1組ずつ入れ替えて測る（37 の 12-30）。CPU だけ・写しだけ
  使い方：python3 genten_run_swap.py [同時に何本 6] [乱数 2,3,4,5,6,7]。書き先 ~/genten_out/swap/結果.txt。Ctrl+C で全部止まる・もう出来た分は 回し直さない
  案8：2分の網 と 10分の網。案7：10分の網 と 2時間の網（~/genten_out/rule_120min に残っている物。無い乱数は 2分と10分で比べる）
  SWADD ＝ 束の組を足す（例 "輪=2,3,6,7,12,13/ぜんぶ=all"。入れ替えない と 足した組だけを測る。書き先は 結果_組.txt）・SWARM ＝ 案（書かなければ 案8,案7）
  「後へ 前の束」＝ 後の網の その束だけを 前の物に戻す（中身が戻れば その束が元）・「前へ 後の束」＝ その逆（中身が消えれば その束だけで足りる）。率・抑えは 合わせ直さない ⇒ 撃ちが飛んだ行（最大 8Hz 超に ⚠️）は 釣り合いが壊れた物で、読まない
"""
import os, sys, numpy as np
NP = sys.argv[1] if len(sys.argv) > 1 else "6"; SD = [int(q) for q in (sys.argv[2] if len(sys.argv) > 2 else "2,3,4,5,6,7").split(",")]; MIN = float(os.environ.get("NETMIN", 10)); sys.argv = [sys.argv[0], f"{MIN:g}", NP, os.environ.get("SWARM", "案8,案7"), ",".join(map(str, SD))]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import genten_run_rule as R
H0 = os.path.join(os.path.expanduser("~"), "genten_out"); O = os.path.join(H0, "swap"); os.makedirs(O, exist_ok=True); R.O = O; T1, T2 = 120, R.END; R.ENV["SNAP"] = f"{T1},{T2}"
GR = [("入れ替えない", "none"), ("近く", "2"), ("遠く", "3"), ("近く＋遠く", "2,3"), ("縦（入口・下から）", "0,1"), ("→ 抑え", "6,7"), ("抑え →", "12,13"), ("→抑え・抑え→ 両方", "6,7,12,13"), ("誤差へ", "8,9,10,11"), ("海馬・写し →", "4,5")]
ADD = os.environ.get("SWADD"); GR = [GR[0]] + [tuple(x.split("=")) for x in ADD.split("/")] if ADD else GR
if os.environ.get("SWGR"): GR = [g for g in GR if g[1] in os.environ["SWGR"].split("/")]
F = lambda a, s: f"{O}/{R.KEY[a]}_{s}"; R.F = F; OLD = lambda s: f"{H0}/rule_120min/{R.KEY['案7']}_{s}_s7199.pt"


def pair(a, s): return (f"{F(a, s)}_s{T2}.pt", OLD(s)) if a == "案7" and os.path.exists(OLD(s)) else (f"{F(a, s)}_s{T1}.pt", f"{F(a, s)}_s{T2}.pt")      # 前・後


def res(a, s, d, g): return f"{O}/x_{R.KEY[a]}_{s}_{d}_{g.replace(',', '-')}.npz"


def job(j):
    a, s = j[:2]
    if len(j) == 2:                                                                 # 網を 10分 回す
        if all(os.path.exists(p) for p in pair(a, s)): return
        ok = R.sh(j, ["genten_net_try_wheel.py", str(s), str(MIN * 60), F(a, s) + ".npz"], dict(R.ENV, NEARP=R.ARM[a][0], INHB="0", NEARF="0", TOI=(R.ARM[a] + ("0",))[3], PROG=f"{F(a, s)}_prog"))
    else:                                                                           # 束を入れ替えて測る
        d, g = j[2:]; o = res(a, s, d, g); p, q = pair(a, s)
        if os.path.exists(o): return
        ok = R.sh(j, ["genten_net_try_swap.py", str(s), *((q, p) if d == "back" else (p, q)), g, o], R.ENV)
    if not ok and not R.stop.is_set(): R.bad.append(j); print(f"\n{j} が止まった：", open(f"{F(a, s)}_log.txt").read()[-600:])


def show():
    out = []; P = lambda *x: (print(*x), out.append(" ".join(map(str, x)))); P("線の束の入れ替え・小さい網の写し。並びは 耳・下・中・上（乱数の平均）。良くなった ＝ 入れ替えないより 中・上の似かたの平均が 上がった乱数の数")
    for a in R.ARM:
        w = [s for s in SD if all(os.path.exists(res(a, s, d, g)) for d in ("back", "fwd") for _, g in GR)]
        if not w: continue
        P(f"■ {a}（乱数 {len(w)}つ。" + ("前 ＝ 10分・後 ＝ 2時間" if a == "案7" and all(os.path.exists(OLD(s)) for s in w) else "前 ＝ 2分・後 ＝ %g分" % MIN + ("。⚠️ 案7 の 2時間の網が 無い乱数がある" if a == "案7" else "")) + "）")
        for d, l in (("back", "後の網へ 前の束を戻す"), ("fwd", "前の網へ 後の束を入れる")):
            P(f"  {l}"); b = None
            for n, g in GR:
                M = np.stack([R.meas(res(a, s, d, g)) for s in w]); c = M[:, 2:, 0].mean(1); b = c if b is None else b; m = M.mean(0); f = lambda k, q=2: " ".join(f"{x:.{q}f}" for x in m[:, k])
                P(f"    {n}：似かた {f(0)}｜当て {f(1)}｜初めて {f(2)}｜ばら {f(4, 1)}｜撃ち {f(5, 1)}{' ⚠️' if M[:, :, 5].max() > 8 else ''}｜良くなった {(c > b).sum()}/{len(w)}｜中・上 乱数ごと", " ".join(f"{x[2, 0]:+.2f}/{x[3, 0]:+.2f}" for x in M))
        P("  乱数ごと（中・上の平均。撃ちは いちばん高い所）")
        for d, l in (("back", "後へ前"), ("fwd", "前へ後")):
            for n, g in GR: M = np.stack([R.meas(res(a, s, d, g)) for s in w]); m = M[:, 2:].mean(1); f = lambda x, q: " ".join(f"{v:.{q}f}" for v in x); P(f"    {l}｜{n}｜似 {f(m[:, 0], 2)}｜当 {f(m[:, 1], 2)}｜ばら {f(m[:, 4], 1)}｜撃ち {f(M[:, :, 5].max(1), 1)}")
    open(f"{O}/結果{'_組' if ADD else ''}.txt", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    R.job = job
    for l, J in (("網を回す", [(a, s) for s in SD for a in R.ARM]), ("入れ替えて測る", [(a, s, d, g) for a in R.ARM for s in SD for d in ("back", "fwd") for _, g in GR])): print(l, len(J), "本"); R.JOB = J; R.run()
    show()
