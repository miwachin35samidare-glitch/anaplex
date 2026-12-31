"""genten_net_try_story — 奥は 長いつながりの入力があると育つか（みわ 12-31 09:01「奥って長い時間の文脈を扱うところだよね」「長い文脈の入力が要るとかじゃなくて？」）。写しだけ
  使い方：FORM=r0,tg,lf,s1 ENTI=0 NOGPU=1 NEARP=3 TOI=1 python3 genten_net_try_story.py 物語|ばらばら 乱数 秒（600,1800 のように並べてよい）
    物の名前と絵は genten_net_try_life と同じ6つ（1つ 0.77秒）。物語 ＝ 6つを決まった順に並べた話が4つ（1話 4.6秒）。どの話も 最後は同じ物で、その前の並びが違う。話の順は くじ
    ばらばら ＝ 同じ話の中の物を 毎回くじで並べ替える（物の出る回数は同じ。Lerner 2011 の「単語をばらばら」に当たる）
  測り（学びを止めて、4話 × 12回。絵と声の両方／声だけ）：最後の物（どの話でも同じ）を出している 0.77秒の撃ちから、どの話だったかを当てる割合（でたらめ .25）＝ 前の並びを持っているか。いつもの測り（1つの物を当てる）も出す
"""
import sys, os
MODE = sys.argv[1]; sys.argv = [sys.argv[0], "pair", sys.argv[2], sys.argv[3]]; H = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(H, "genten_net_try_life.py")).read(); exec(compile(src[:src.index('print(f"== 暮らし')], os.path.join(H, "genten_net_try_life.py"), "exec")); SV = None
ST = np.array([[1, 2, 3, 4, 5, 0], [2, 1, 4, 5, 3, 0], [3, 5, 2, 1, 4, 0], [4, 3, 5, 2, 1, 0]]); ST = np.random.default_rng(sd + 90).permutation(6)[ST]      # 1つ前の物が 4話とも違う


def play(w, au=True, vi=True, rec=False):
    a = np.zeros(len(rep))
    for k in range(72):
        j = k // 9; o = N.step(pin(sym[seq[w][j]] if au and j < 6 else np.zeros(40), pic[w] if vi else np.zeros(V)))
        if rec: a += o.numpy()[rep]
    return a


def tell(sec, g):
    for _ in range(int(round(sec / (6 * .768)))):
        s = ST[int(g.integers(4))]
        for w in (s if MODE == "物語" else g.permutation(s)): play(w)


def dec4(C, l):
    ok = 0; n = len(l) // 4
    for k in range(n):
        t = np.arange(len(l)) // 4 == k; a = ~t; m, s_ = C[a].mean(0), C[a].std(0) + .5; Q = (C - m) / s_; M = np.stack([Q[a & (l == q)].mean(0) for q in range(4)]); M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-9; ok += ((Q[t] @ M.T).argmax(1) == l[t]).sum()
    return ok / len(l)


def ctx(tag):
    N.c["learn"] = 0; g = np.random.default_rng(777); o = np.concatenate([g.permutation(4) for _ in range(12)])
    for nm, au, vi in (("絵と声", True, True), ("声だけ", True, False)):
        C = []
        for q in o:
            for w in ST[q][:-1]: play(w, au, vi)
            C.append(play(ST[q][-1], au, vi, True))
        C = np.array(C); print(f"  {tag:>4.0f}秒 前の並び（{nm}） " + "　".join(f"{n_} {dec4(C[:, z], o):.2f}" for n_, z in Z), flush=True)
    N.c["learn"] = 1


if __name__ == "__main__":
    print(f"== {MODE}・乱数 {sd}・形 {it}（どの話か ＝ でたらめ .25・どの物か ＝ .17）", flush=True); tau = N.tau[rep] if len(N.tau) >= len(rep) else None
    if tau is not None: print("    持ち時間の段（0〜3 の4段。真ん中と 上位1割）" + "　".join(f"{n_} {np.median(tau[z]):.0f}/{np.percentile(tau[z], 90):.0f}" for n_, z in Z), flush=True)
    g = np.random.default_rng(sd + 7); test(0); ctx(0)
    for a_, b_ in zip([0] + TT[:-1], TT): tell(b_ - a_, g); test(b_); ctx(b_)
    print(f"  （{time.time() - t0:.0f}秒で計算）")
