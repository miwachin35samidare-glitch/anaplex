"""genten_net_try_movie — 動画と音の暮らしで育て、奥が 長いつながりを使うかを見る（みわ 12-31 09:01・10:17）。写しだけ
  使い方：FORM=r0,tg,lf,s1 ENTI=0 NOGPU=1 NEARP=3 TOI=1 python3 genten_net_try_movie.py そのまま|ばらばら 乱数 秒（600,3600 のように並べてよい） 変えた動画.npz（genten_movie_in が書く）
    そのまま ＝ 動画を頭から順に流す（足りなければ頭へ戻る） ／ ばらばら ＝ 0.8秒ごとに切って くじの順に 1回ずつ流す（中身は同じで 長いつながりだけが無い）
  測り（学びを止めて）：動画の最後の 120秒（育てる時には見せない）を、そのまま・0.8秒・8秒・40秒で ばらばら、の4通りで 2回ずつ（Lerner 2011 と同じ形）。ほかに 声だけ・絵だけ を2回ずつ。0.8秒ごとの撃ちの形で比べる
    そろい ＝ 同じ物を2回見せた時、同じ瞬間の形が 違う瞬間より どれだけ似るか（0 ＝ でたらめ・1 ＝ まったく同じ）
    前後いらず ＝ 同じ 0.8秒が 前後の違う所に置かれても 同じ形か（1 ＝ 前後によらない ＝ 短い所・0 に近い ＝ 前後で変わる ＝ 長いつながりを使う所）。そろいが .06 に届かない所は「-」。「8秒の後ろ半分」は 切れ目から 4秒より後だけ・「40秒の後ろ半分」は 20秒より後だけで比べる ⇒ ここが 1 より低ければ それより昔のつながりを使っている
"""
import sys, os
MODE, MOV = sys.argv[1], sys.argv[4]; sys.argv = [sys.argv[0], "pair", sys.argv[2], sys.argv[3]]; H = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(H, "genten_net_try_life.py")).read(); src = src.replace("N = F.Fast(G.small(seed=sd,", "N = F.Fast(G.small(eyeUV=MUV, seed=sd,"); import numpy as np
M = np.load(MOV); MUV = (M["u"], M["w"]); assert MODE in ("そのまま", "ばらばら"); exec(compile(src[:src.index('print(f"== 暮らし')], os.path.join(H, "genten_net_try_life.py"), "exec")); SV = None
NS = [0]; B = 75; TL = max(1, round(float(os.environ.get("TESTSEC", 120)) * st / (B * 50))) * (B * 50); n_ = len(M["ear"]) // B * B; TR = n_ - TL; assert TR >= TL, f"動画が短すぎます（{n_ / st:.0f}秒）。{2 * TL / st:.0f}秒より長い物が要ります"; EAR, EYE = M["ear"][:n_], M["eye"][:n_ // 4 + 1]; assert E == 200 and V == 400
pm = lambda k, au=True, vi=True: torch.from_numpy(np.concatenate([2 + 58 * (EAR[k].astype(np.float32) / 255) if au else np.full(E, 2, np.float32), 1 + 25 * (EYE[k // 4].astype(np.float32) / 255) if vi else np.full(V, 1, np.float32)]).astype(np.float32) * np.float32(G.DT / 1000))


def live(sec, g, od_=[]):
    for i in range(round(sec * st / B)):
        if PG and i % 60 == 0: PG[1] += (i > 0) * 60 * B / st / 60; open(PG[0], "w").write(f"{PG[1]:.0f}")
        if not od_: od_ += list(range(TR // B)) if MODE == "そのまま" else g.permutation(TR // B).tolist()      # 1周ぶんの順。ばらばら も 同じ中身を 1周に1回ずつ
        j = od_.pop(0)
        for k in range(j * B, j * B + B): N.step(pm(k))


def show(o, au=True, vi=True):
    """o：最後の区間を 0.8秒ごとに切った物の 出す順 ⇒ 撃ちの形 [出した番, 体]"""
    C = np.zeros((len(o), len(rep)), np.float32)
    if PG: NS[0] += 1; open(PG[0], "w").write(f"測り{(NS[0] - 1) % 12 + 1}/12")
    for i, j in enumerate(o):
        for k in range(TR + j * B, TR + j * B + B): C[i] += N.step(pm(k, au, vi)).numpy()[rep]
    return C


nz = lambda C: (C - C.mean(0)) / (C.std(0) + .3)


def same(P, Q):
    f = lambda C: (lambda D: D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-9))(nz(C) - nz(C).mean(1, keepdims=True)); R = f(P) @ f(Q).T; n = len(R); return float(np.trace(R) / n - (R.sum() - np.trace(R)) / (n * (n - 1)))


def watch(tag):
    N.c["learn"] = 0; g = np.random.default_rng(4242); nb = TL // B; I = np.arange(nb); od = {"そのまま": I}
    for nm, w in (("0.8秒", 1), ("8秒", 10), ("40秒", 50)):
        q = np.arange(nb // w); p = g.permutation(q)
        while len(q) > 1 and (p == q).mean() > .1: p = g.permutation(q)
        od[nm] = (p[:, None] * w + np.arange(w)).ravel()
    P = {(nm, r): show(o) for r in (0, 1) for nm, o in od.items()}; P.update({(nm, r): show(I, au, vi) for r in (0, 1) for nm, au, vi in (("声だけ", True, False), ("絵だけ", False, True))}); line = lambda t, f: print(f"  {tag:>4.0f}秒 {t} " + "　".join(f"{n__} {f(z)}" for n__, z in Z), flush=True)
    rl = {(nm, i): same(P[nm, 0][:, z], P[nm, 1][:, z]) for nm in list(od) + ["声だけ", "絵だけ"] for i, (_, z) in enumerate(Z)}; ix = {id(z): i for i, (_, z) in enumerate(Z)}
    for nm in list(od) + ["声だけ", "絵だけ"]: line(f"そろい（{nm}）", lambda z: f"{rl[nm, ix[id(z)]]:.2f}")
    al = lambda nm, r: P[nm, r][np.argsort(od[nm])]                              # 動画の順に並べ直した物
    for nm, w, half in (("0.8秒", 1, 0), ("8秒", 10, 0), ("40秒", 50, 0), ("8秒の後ろ半分", 10, 1), ("40秒の後ろ半分", 50, 1)):
        k = nm.split("の")[0]; q = I[I % w >= w // 2] if half else I                # 後ろ半分 ＝ 切れ目から 4秒・20秒より たった所だけ（切れ目の すぐ後の影響を除く）
        def ctx(z):
            A, B_ = [[al(n, r)[q][:, z] for r in (0, 1)] for n in ("そのまま", k)]; a, b = same(*A), same(*B_)
            return "-" if min(a, b) < .06 else f"{np.mean([same(x, y) for x in A for y in B_]) / np.sqrt(a * b):.2f}"
        line(f"前後いらず（{nm}）", ctx)
    print(f"  {tag:>4.0f}秒 撃つ数 {np.mean([P['そのまま', r].sum(0).mean() for r in (0, 1)]) / (TL / st):.2f}Hz・黙る体 {(P['そのまま', 0].sum(0) == 0).mean():.0%}", flush=True); N.c["learn"] = 1


if __name__ == "__main__":
    print(f"== 動画 {MODE}・乱数 {sd}・形 {it}・育てる分 {TR / st / 60:.1f}分・測る分 {TL / st:.0f}秒", flush=True); g = np.random.default_rng(sd + 7); watch(0)
    for a_, b_ in zip([0] + TT[:-1], TT): live(b_ - a_, g); watch(b_)
    print(f"  （{time.time() - t0:.0f}秒で計算）")
