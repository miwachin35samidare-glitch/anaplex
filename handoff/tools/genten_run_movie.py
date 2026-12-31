"""genten_run_movie — 動画と音の暮らしで 奥が 長いつながりを使うようになるかを見る（みわ 12-31 09:01「アニメ見せるとか長い文脈の入力が要るとかじゃなくて？」・10:17「道具を作って」）。写しだけ・CPU だけ
  網：耳と目を どちらも左に差し、手前だけを 感覚ごとに分け、奥を広くした形（FORM r0,tg,lf,s1）・案8（NEARP=3 TOI=1）。くじ違いの網 6つ × 暮らし 2通り（動画をそのまま ／ 同じ動画を 0.8秒ごとに ばらばら）
  使い方：python3 genten_run_movie.py 動画かフォルダ [分。書かなければ 動画をちょうど1周] [同時に何本 12] [乱数 0,1,2,3,4,5]。DUTY=0.8 で コアの使用率の上限。見るだけ：最後に look を付けると 変えた絵と音の様子だけを出して終わる
  書き先 ~/genten_out/movie_動画の印_○min/結果.txt。Ctrl+C で全部止まる・終わった本は 回し直さない。動画と 変えた物は この機械の中だけに置く
"""
import os, re, sys, time, subprocess
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); LOOK = "look" in sys.argv[2:]; A = [a for a in sys.argv[1:] if a != "look"] + [None] * 4
if not A[0]: sys.exit(__doc__)
import genten_movie_in as I
NP = int(A[2] or 12); SD = [int(x) for x in (A[3] or "0,1,2,3,4,5").split(",")]; DU = float(os.environ.get("DUTY", "0.8")); MD = ["そのまま", "ばらばら"]; Z = ["耳", "下", "中", "上", "目側の中", "目側の下", "目"]; ZN = ["耳のそば", "耳側の手前", "耳側の中", "奥", "目側の中", "目側の手前", "目のそば"]
try: Q = I.make(A[0]); LEN = I.tell(Q)
except AssertionError as e: sys.exit(f"\n{e}")
if LOOK: sys.exit(0)
if LEN < 200: sys.exit(f"\n動画が短すぎます（{LEN:.0f}秒）。合計 6分以上、できれば 20分以上")
TEST = int(os.environ.get("TESTSEC", 120 if LEN >= 360 else 80)); MIN = float(A[1]) if A[1] else int((LEN - TEST) / 6) / 10; O = os.path.join(os.path.expanduser("~"), "genten_out", f"movie_{os.path.basename(Q)[:-4]}_{MIN:g}min"); os.makedirs(O, exist_ok=True); JOB = [(m, s) for s in SD for m in MD]; TS = [t for t in (600,) if t < MIN * 30] + [int(MIN * 60)]; F = lambda j: f"{O}/{j[0]}_{j[1]}"
ENV = dict(os.environ, ENTI="0", NOGPU="1", NEARP="3", TOI="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", FORM="r0,tg,lf,s1", TESTSEC=str(TEST)); [ENV.pop(k, None) for k in ("EYER", "LFY", "KH", "TH", "SAVE")]
text = lambda j: open(F(j) + ".txt").read() if os.path.exists(F(j) + ".txt") else ""; fin = lambda j: "秒で計算" in text(j)


def cpu(p):
    try: a = open(f"/proc/{p.pid}/stat").read().rsplit(")", 1)[1].split(); return (int(a[11]) + int(a[12])) / os.sysconf("SC_CLK_TCK")
    except OSError: return None


def run():
    import genten_net_fast as K; K.lib(); q = [j for j in JOB if not fin(j)]; [os.remove(F(j) + "_prog") for j in q if os.path.exists(F(j) + "_prog")]; live, bad, t0, old = {}, [], time.time(), {}
    duty = subprocess.Popen([sys.executable, os.path.join(H, "genten_duty.py"), str(DU), "-q"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        while q or live:
            while q and len(live) < NP:
                j = q.pop(0); f = open(F(j) + ".txt", "w"); live[j] = subprocess.Popen(["nice", "-n", "15", sys.executable, "genten_net_try_movie.py", j[0], str(j[1]), ",".join(map(str, TS)), Q], env=dict(ENV, PROG=F(j) + "_prog"), stdout=f, stderr=f, cwd=H)
            time.sleep(5)
            for j in [j for j, p in live.items() if p.poll() is not None]:
                live.pop(j)
                if not fin(j): bad.append(j); print(f"\n{j[0]} 乱数{j[1]} が止まった：", text(j)[-600:])
            now = {j: (time.time(), cpu(p)) for j, p in live.items()}; u = [(now[j][1] - old[j][1]) / (now[j][0] - old[j][0]) for j in now if j in old and None not in (now[j][1], old[j][1])]; old = now
            g = lambda j: open(F(j) + "_prog").read() if os.path.exists(F(j) + "_prog") else "測り"; print(f"\r経過 {(time.time() - t0) / 60:.1f}分・待ち {len(q)}本・いま {len(live)}本・コアの使用率 {max(u) * 100 if u else 0:.0f}%（上限 {DU * 100:.0f}%）・網の中の時間（{MIN:g}分まで）：" + " ".join(map(g, live)) + "      ", end="", flush=True)
    except KeyboardInterrupt: [p.terminate() for p in live.values()]; print("\n止めました"); sys.exit(1)
    print(f"\n計算 {(time.time() - t0) / 60:.1f}分・止まった {len(bad)}本")


def show():
    out = []; P = lambda x="": (print(x), out.append(x)); av = lambda v: "-" if not (w := [float(x) for x in v if x != "-"]) else f"{sum(w) / len(w):.2f}" + (f"（{len(w)}つ）" if len(w) < len(v) else "")
    P(f"動画の暮らし・{MIN:g}分（{MIN * 60 / (LEN - TEST):.1f}周）・動画 {LEN / 60:.1f}分（最後の {TEST}秒は 見せずに 測りだけに使う）・左に耳と目／手前だけ分ける／奥を広く・案8"); P("そろい ＝ 同じ物を2回見せて 同じ形になるか（0 でたらめ・1 同じ）。前後いらず ＝ 前後が違っても 同じ形か（1 ＝ 前後によらない・低いほど 前後で変わる ＝ 長いつながりを使う）。後ろ半分 ＝ 切れ目から 4秒（8秒の方）・20秒（40秒の方）より後だけ。- ＝ そろいが足りず測れない")
    P("並び：" + "／".join(ZN))
    for m in MD:
        js = [(m, s) for s in SD if fin((m, s))]; P(f"■ 育て方：{m}（網 {len(js)}つ）")
        for t in [0] + TS:
            D = {}
            for j in js:
                for l in text(j).splitlines():
                    if (r := re.match(rf"\s*{t}秒 (そろい|前後いらず)（(.+?)）", l)): D.setdefault(r[1] + "（" + r[2] + "）", []).append([re.search(rf"(?:^|\s){z} (-?[\d.]+|-)(?=\s|$)", l[r.end():])[1] for z in Z])
            if not D: continue
            P(f" {t // 60}分")
            for k, R in D.items(): P(f"  {k} " + "／".join(av([r[i] for r in R]) for i in range(7)) + "　奥を網ごと " + " ".join(r[3] for r in R))
            P("  " + " ".join(re.search(rf"^\s*{t}秒 (撃つ数.*)$", text(j), re.M)[1] for j in js[:1]) + "（1つめの網）")
    open(f"{O}/結果.txt", "w").write("\n".join(out) + "\n"); print(f"\n書き先：{O}/結果.txt")


if __name__ == "__main__": run(); show()
