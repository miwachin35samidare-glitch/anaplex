"""genten_net_try_blur — 奥が「絵で見ても音で聞いても同じ形」になるか・絵が当てにならない時に 音へ寄るか（12-31。人では 奥は同じ話なら 聞いても読んでも同じ動き Regev 2013・はっきりしている感覚のほうと強くつながる Nath 2011）。写しだけ・小さい大きさ・CPU
  使い方：FORM=r0,tg,lf,s1 ENTI=0 NOGPU=1 NEARP=3 TOI=1 python3 genten_net_try_blur.py 乱数 学ばせる秒（600 など。カンマで並べてよい）
  育て方は genten_net_try_life の pair（絵と名前が いつも揃う）。測り（学びを止めて）：
    見て/聞いて/結びつき ＝ life と同じ（6択 .17）
    取り合い ＝ 絵と名前を わざと食い違わせ、奥の形が「名前のほうの物」と「絵のほうの物」の どちらに似ているか。名前のほうに似た割合（.5 ＝ 半々）
      ざらざら ＝ 絵（か音）の点を その割合だけ でたらめに入れ替える（撃つ量は同じ）／ 薄く ＝ 絵を弱くする（撃つ量も減る）
"""
import sys, os
A_ = sys.argv[1:]; sys.argv = [sys.argv[0], "pair", A_[0], A_[1]]; H = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(H, "genten_net_try_life.py")).read(); exec(compile(src[:src.index('print(f"== 暮らし')], os.path.join(H, "genten_net_try_life.py"), "exec")); SV = None
CON = [("そのまま", 0, 0, 1)] + [(f"絵ざらざら{int(p * 100)}%", p, 0, 1) for p in (.25, .5, .75, 1)] + [(f"絵を薄く{int(c * 100)}%", 0, 0, c) for c in (.5, .25, 0)] + [(f"音ざらざら{int(p * 100)}%", 0, p, 1) for p in (.5, 1)]


def both(P, g, pv=0, pa=0, c=1):
    """P：[(音の物, 絵の物)] ⇒ 撃ちの形"""
    R = []
    for w, v in P:
        a = np.zeros(len(rep))
        for k in range(72):
            j = k // 9
            if k % 9 == 0: im = np.where(g.random(V) < pv, g.random(V) < .2, pic[v]) * c; b = np.where(g.random(40) < pa, g.random(40) < .25, sym[seq[w][j]]) if j < 6 else np.zeros(40)
            a += N.step(pin(b.astype(float), im.astype(float))).numpy()[rep]
        R.append(a)
    return np.array(R)


def fight(tag):
    N.c["learn"] = 0; g = np.random.default_rng(777); o = np.concatenate([g.permutation(6) for _ in range(10)]); T0 = both([(w, w) for w in o], g); PR = [(w, v) for w in range(6) for v in range(6) if w != v] * 2; la, lv = np.array(PR).T; out = {}
    for nm, pv, pa, c in CON: out[nm] = both(PR, g, pv, pa, c)
    for nm in out:
        r = []
        for _, z in Z: m, s_ = T0[:, z].mean(0), T0[:, z].std(0) + .5; S = ((out[nm][:, z] - m) / s_) @ cen(T0[:, z], o, m, s_).T; i = np.arange(len(PR)); r.append((S[i, la] > S[i, lv]).mean())
        print(f"  {tag:>4.0f}秒 取り合い {nm}：" + "　".join(f"{n_} {x:.2f}" for (n_, _), x in zip(Z, r)), flush=True)
    N.c["learn"] = 1


print(f"== 取り合い・乱数 {sd}・形 {it}", flush=True); g = np.random.default_rng(sd + 7); test(0); fight(0)
for a_, b_ in zip([0] + TT[:-1], TT): run(b_ - a_, g, None); test(b_); fight(b_)
print(f"  （{time.time() - t0:.0f}秒で計算）", flush=True)
