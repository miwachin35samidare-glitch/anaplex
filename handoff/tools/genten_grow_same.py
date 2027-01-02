"""genten_grow_same — 散らした網は 育っているか（01-02 19:24。組み表_部屋_案 §27）：撃ちの目標を 散らして育てた網と そろえて育てた網に、**同じ1分の 音と絵** を流して比べる
  SPREAD=1 python3 genten_grow_same.py [乱数 1]     要る物（どれも読むだけ）：room_big_案8_乱数_目人_核_散/net.pt・room_big_案8_乱数_目人_核/net.pt・same_big_乱数/写し.pt と 似かた.npz
  暮らしの中で比べると、返し手の言葉も 声の数も 網ごとに違う（散らした方は 返事が半分）ので、育ちの差と 聞いた物の差を 分けられない
  流す物：そろえた網の1分（前に書き留めた物）と 散らした網の1分（ここで書き留める）。自分の1分に慣れている分を 見るため 両方に流す。始めの網（育つ前）にも流す ＝ 育っていなくても出る分
  ① そろい ＝ 2回流した時、同じ時刻どうしが ほかの時刻より どれだけ似るか ② 当て率 ＝ 1回目の形から 2回目の同じ時刻を言い当てる割合（でたらめ 約1.5%）。学びは止めない・音と絵は両方"""
import os, sys
os.environ["SPREAD"] = "1"; SD_ = int(sys.argv[1]) if len(sys.argv) > 1 else 1; sys.argv = ["x", "20", str(SD_)]
import time, numpy as np, torch, genten_same_room as SR
from genten_keep_like import like
P, O, S = SR.P, SR.O, SR.S; U = O[:-len("_散")]; UN = SR.RR.O[:-len("_散")]


def hit(a, b, skip=6):
    skip = min(skip, len(a) // 4); Z = []
    for X in (a, b): X = np.sqrt(X[skip:].astype(np.float32)); X = X - X.mean(0); Z.append(X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9))
    C = Z[0] @ Z[1].T; n = len(C); i = np.arange(n); near = (np.abs(np.subtract.outer(i, i)) < 3) & (i[:, None] != i); C = np.where(near, -9, C); return ((C.argmax(1) == i) * .5 + (C.argmax(0) == i) * .5)


def line(a, b, snd):
    v, h = like(a, b), hit(a, b); n = len(v); I = np.random.default_rng(0).integers(0, n, (2000, n)); q = np.percentile(v[I].mean(1), [5, 95]); r = a.mean(0) / .768; m = snd[len(snd) - n:]
    return f"そろい {v.mean():.3f}［{q[0]:.3f}〜{q[1]:.3f}］（声のあった時 {f'{v[m].mean():.3f}' if m.any() else '-'}・無い時 {f'{v[~m].mean():.3f}' if (~m).any() else '-'}）・当て率 {h.mean():.0%}・撃ち {r.mean():.2f}Hz（まん中 {np.median(r):.2f}）"


def main():
    t0 = time.time(); P(f"== {time.strftime('%m-%d %H:%M')} 育っているか：同じ1分を 散らした網と そろえた網へ・{'小さい網' if S else '本番の大きさ'}・乱数 {SD_}"); SR.YOUNG = True; l = SR.Lab(); s, c = l.s, l.cut; spread = s.tg.clone(); rep = torch.nonzero(s.is_rep)[:, 0]; even = spread.clone(); even[rep] = s.tg[rep].mean()
    z = torch.load(f"{UN}/net.pt", weights_only=True); un, us = z["net"], z["sec"]; z = torch.load(f"{U}/写し.pt", weights_only=False); tu, gu = z["tape"], z["tags"]; assert z["sec"] == us, "そろえた網が 書き留めた時と違う"; del z; f = np.load(f"{U}/似かた.npz"); B0 = {str(k): x for k, x in zip(f["names"], f["X"])}
    P(f"  散らした網 {l.sec / 60:.1f}分・そろえた網 {us / 60:.1f}分"); s.cntr["bad"] *= 0; ts, x0, gs = l.live(len(tu) / SR.st / 60, len(tu), nm="散らした網の1分を書き留める")
    R = {"そろえた網の1分": {}, "散らした網の1分": {}}; R["そろえた網の1分"]["そろえて育てた網"] = [B0["前"], B0["前（もう一度）"]]; R["散らした網の1分"]["散らして育てた網"] = [x0]
    J = [(tn, nm, st_, tg, 2 - len(R[tn].get(nm, []))) for tn in R for nm, st_, tg in (("育つ前（そろえた目標）", l.young, even), ("育つ前（散らした目標）", l.young, spread), ("そろえて育てた網", un, even), ("散らして育てた網", l.old, spread)) if not (tn == "散らした網の1分" and "育つ前" in nm)]
    for tn, nm, st_, tg, k in J:
        for i in range(k):
            s.restore(st_); s.tg.copy_(tg)
            if "育つ前" in nm: s.rate[rep] = tg[rep]
            R[tn].setdefault(nm, []).append(l.replay(tu if tn[0] == "そ" else ts, f"「{tn}」→ {nm} {i + 1}／{k}"))
    if int(s.cntr["bad"]): raise RuntimeError("線の番号が 範囲の外へ出ました。この回の数は使えません")
    for tn, g in (("そろえた網の1分", gu), ("散らした網の1分", gs)):
        nw = len(next(iter(R[tn].values()))[0]); snd = np.zeros(nw, bool)
        for k, a, _ in g:
            if a in ("返し手", "Ana の声") and k // SR.W < nw: snd[k // SR.W] = True; snd[min(k // SR.W + 1, nw - 1)] = True
        P(f"■ {tn}を流す（返し手 {sum(x[1] == '返し手' for x in g)}回・Ana の声 {sum(x[1] == 'Ana の声' for x in g)}回・声のあった窓 {snd.sum()}／{nw}）")
        for nm in ("育つ前（そろえた目標）", "育つ前（散らした目標）", "そろえて育てた網", "散らして育てた網"):
            if nm in R[tn]:
                for j, gn in enumerate(l.NM): a, b = (x[:, c[j]:c[j + 1]] for x in R[tn][nm]); P(f"  {nm}・{gn}：{line(a, b, snd)}")
    np.savez_compressed(f"{O}/育ち.npz", cut=c[1:], **{f"{tn}|{nm}|{i}": x for tn in R for nm in R[tn] for i, x in enumerate(R[tn][nm])}); P(f"おわり {(time.time() - t0) / 60:.0f}分。書き先 {O}")


if __name__ == "__main__":
    try: main()
    except RuntimeError as e: P("⚠️", str(e)[:1500]); sys.exit(1)
