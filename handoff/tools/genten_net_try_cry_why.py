"""genten_net_try_cry_why — 見込みが外れても「来ない」の体が撃たない元を分ける：見込みが 目の側の誤差の体まで届いていないのか・届いているのに撃たないのか（genten_net_try_cry の暮らし cue。集まりは足さない）
  絵ごとに その絵で強く入る 目の側の「来ない」の体（いつもの組で 実際の入りが 何も無いときより増えた上位 1割）を選び、名前だけを聞かせたときの 上からの見込みの入り（trk 6）・実際の入り（trk 0）・撃ちを、A の名前（この絵が来るはず）と B の名前で比べる
  使い方：python3 genten_net_try_cry_why.py 乱数 学ばせる秒"""
import os, sys; os.environ["E1"] = ""; src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "genten_net_try_cry.py"), encoding="utf8").read(); exec(src[:src.index('print(f"== 乱数')])
em = np.flatnonzero((N.cls == G.EM) & (x > .6)); rep = np.flatnonzero(N.cls == G.REP); dr = N.depth[rep]


def rec(w, name, im, n=16):
    """名前 w・絵 im を n 回：いつもの 0.77秒 の間の [実際・見込み・撃ち]（目の側の来ないの体）と 表現の撃ち"""
    a = np.zeros((3, len(em))); r = np.zeros((n, len(rep)))
    for i in range(n):
        for k in range(144):
            on = k >= 72; j = (k - 72) // 9; sp = N.step(pin(sym[seq[w][j]] if on and name and j < 6 else Z0, im if on else V0)).numpy()
            if on: t_ = N.el.trk.numpy(); a += np.stack([t_[em, 0], t_[em, 6], sp[em]]) / 72 / n; r[i] += sp[rep]
    return a, r


def look(tag):
    N.c["learn"] = 0; no, _ = rec(0, False, V0); wp = [rec(w, True, pic[w]) for w in range(3)]; al = [rec(w, True, V0) for w in range(6)]; D = []
    for w in range(3):
        top = np.argsort(wp[w][0][0] - no[0])[-len(em) // 10:]
        for q in range(3): D.append((q, wp[w][0][q][top].mean(), al[w][0][q][top].mean(), np.mean([al[v][0][q][top].mean() for v in (3, 4, 5)]), np.mean([al[v][0][q][top].mean() for v in range(3) if v != w]), no[q][top].mean()))
    print(f"  {tag:.0f}秒　その絵の体で：いつもの組 ／ その名前だけ ／ B の名前だけ ／ ほかの A の名前だけ ／ 何も無い")
    for q, nm in enumerate(("実際の入り", "上からの見込み", "撃ち（Hz）")): v = np.array([d[1:] for d in D if d[0] == q]).mean(0) * (st if q == 2 else 1); print(f"      {nm}：" + " ／ ".join(f"{a:.4f}" for a in v), flush=True)
    for nm, z in (("耳のそば", (dr <= .5) & (N.X[rep] < 20)), ("入口から 6 まで", (dr > .5) & (dr <= 6)), ("6〜11.5", (dr > 6) & (dr <= 11.5)), ("それより奥", dr > 11.5), ("目の側", (dr <= .5) & (N.X[rep] > 40))):      # 名前だけを聞いて 6つのどれかを当てる（最近い平均。前半で作り 後半で当てる）
        M = np.stack([a[1][:8][:, z].mean(0) for a in al]); s_ = np.concatenate([a[1][:, z] for a in al]).std(0) + .5; ok = np.mean([((np.linalg.norm((a[1][8:][:, z][:, None] - M[None]) / s_, axis=2)).argmin(1) == w).mean() for w, a in enumerate(al)]); print(f"      名前を当てる（6択 .17）{nm} {ok:.2f}", end="")
    print(flush=True); N.c["learn"] = 1


print(f"== 乱数 {sd}・形 {it}・暮らし cue", flush=True); g = np.random.default_rng(sd + 7); look(0); r = life(T, g, None); look(T); print(f"  （{time.time() - t0:.0f}秒で計算）", flush=True)
