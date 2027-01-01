"""genten_keep_room — 前半に出た 奥の形が 後半まで残ったか（みわ 01-02 01:58「OK進めて」。勝ち負けを この一点に置く）。撃ち_…秒から.npz を読むだけ（CPU で 1分以内。網は動かさない）
  python3 genten_keep_room.py 撃ち_0秒から.npz [ほかの npz …]
  形：出来事から 0.77秒の 奥の体ごとの撃ちの数（√）から、前後 60秒に来た ほかの出来事の平均を引いた物（genten_read_room と同じ）
  見る数：同じ出来事どうしの似方 − 別の出来事との似方 を、①前半の中 ②後半の中 ③前半と後半の間 で出す
  残った割合 ＝ ③ ÷ √(①×②)。1 なら 同じ形のまま・0 なら すっかり別の形に替わった。①か②が でたらめの上限を越えない出来事は 読まない（元の形が無い）
  範囲 ＝ 出来事を 引き直した 400回の 5〜95%。比べ ＝ 2分の中で 名前を混ぜ直した 400回。作り物（各8通り）で確かめた【計算】：中身なし ⇒ 読めた 0／8・残る ⇒ .92〜1.00・半分 ⇒ 約 .5・すっかり替わる ⇒ −.02〜.06
  「何もない時」が わずかに ＋ になるのは 漏れではない：出来事が無い という形が ほかの出来事と違うだけ（作り物でも そう出る）
  ⚠️ 同じ音に 同じように応えるだけでも 残った と出る（学んだ中身か、生まれつきの応え方かは これでは分けられない）"""
import sys
import numpy as np
S = 93.75


def shape(X, t, near=60.):
    X = np.sqrt(X.astype(np.float32)); D = np.abs(t[:, None] - t[None]); K = ((D < near) & (D > 1.5)).astype(np.float32); ok = K.sum(1) >= 4; Z = X - (K @ X) / np.maximum(K.sum(1), 1)[:, None]; n = np.linalg.norm(Z, axis=1, keepdims=True); return Z / (n + 1e-9), ok & (n[:, 0] > 0), D


def keep(X, t, w, A, B, seed=0, n=400, only=None):
    """⇒ {出来事: dict(①②③ と その でたらめの上限, 残った割合, 5%, 95%, 回数)}"""
    g = np.random.default_rng(seed); Z, ok, D = shape(X, t); i = ok & (((t >= A[0]) & (t < A[1])) | ((t >= B[0]) & (t < B[1]))); Z, D, t, w = Z[i], D[np.ix_(i, i)], t[i], w[i]; C = Z @ Z.T; C[D < 1.5] = np.nan; e, l = np.flatnonzero(t < A[1]), np.flatnonzero(t >= B[0])

    def mean(a, b):
        M = C[np.ix_(a, b)]; return np.nanmean(M) if len(a) and len(b) and np.isfinite(M).any() else np.nan

    def three(v, a, E, L):
        Ea, Eo, La, Lo = E[v[E] == a], E[v[E] != a], L[v[L] == a], L[v[L] != a]; return np.array([mean(Ea, Ea) - mean(Ea, Eo), mean(La, La) - mean(La, Lo), mean(Ea, La) - (mean(Ea, Lo) + mean(Eo, La)) / 2])
    blk = (t // 120).astype(int); out = {}

    def one(v, a):
        if (v[e] == a).sum() < 4 or (v[l] == a).sum() < 4: return None
        x = three(v, a, e, l); z = []
        for _ in range(n):
            u = v.copy()
            for k in set(blk): j = np.flatnonzero(blk == k); u[j] = u[g.permutation(j)]
            z.append(three(u, a, e, l))
        r = []
        for _ in range(n):
            E, L = (np.r_[g.choice(h[v[h] == a], (v[h] == a).sum()), h[v[h] != a]] for h in (e, l)); y = three(v, a, E, L); r.append(y[2] / np.sqrt(y[0] * y[1]) if y[0] > 0 and y[1] > 0 else np.nan)
        up = np.nanpercentile(z, 97.5, axis=0); lo, hi = np.nanpercentile(r, [5, 95]) if np.isfinite(r).any() else (np.nan, np.nan); return dict(x=x, up=up, keep=x[2] / np.sqrt(x[0] * x[1]) if x[0] > 0 and x[1] > 0 else np.nan, lo=lo, hi=hi, n=(int((v[e] == a).sum()), int((v[l] == a).sum())), read=bool(x[0] > up[0] and x[1] > up[1]))
    for a in ([only] if only else sorted(set(w))):
        r = one(w, a)
        if r: out[str(a)] = r
    return out


def load(fs):
    """同じ網の 続きの記録を 時刻の順につなぐ（時刻は ファイル名の「N秒から」）"""
    o = []
    for f in sorted(fs, key=sec): d = np.load(f, allow_pickle=True); o.append((sec(f), d["X"], d["t"] / S + sec(f), d["w"].astype(str), len(d["L"]) / S))
    return np.concatenate([x[1] for x in o]), np.concatenate([x[2] for x in o]), np.concatenate([x[3] for x in o]), o[-1][0] + o[-1][4]


def sec(f): return float(f.split("撃ち_")[-1].split("秒")[0])


def tell(fs, say=print):
    X, t, w, T = load(fs); say(f"== {fs[0].split('/')[-2] if '/' in fs[0] else ''}  {T / 60:.0f}分（{len(fs)}つの記録）・奥の体 {X.shape[1]:,}・出来事 {len(t)}"); m = lambda a: f"{a / 60:.3g}"
    W = [((0., T / 2), (T / 2, T)), ((0., T * .3), (T * .3, T)), ((T * .3, T * .65), (T * .65, T))] if T < 900 else [((300., 600.), (600., 1200.)), ((300., 600.), (1200., T)), ((600., 1200.), (1200., T)), ((0., 180.), (1200., T))]
    for A, B in W:
        say(f"■ {m(A[0])}〜{m(A[1])}分 と {m(B[0])}〜{m(B[1])}分：①前の中・②後の中・③前と後の間（でたらめの上限）⇒ 残った割合［5〜95%］")
        for a, r in keep(X, t, w, A, B).items(): say(f"  {a}（{r['n'][0]}・{r['n'][1]}回）：" + "・".join(f"{x:+.3f}（{u:+.3f}）{'○' if x > u else ''}" for x, u in zip(r["x"], r["up"])) + (f" ⇒ {r['keep']:.2f}［{r['lo']:.2f}〜{r['hi']:.2f}］" if r["read"] else " ⇒ 前か後に 形が出ていないので 割合は出さない"))

    if T >= 900:
        say("■ 5分ごとに区切って：形の強さ（＊＝でたらめの上限越え）と、どの5分どうしが どれだけ同じか（1 ＝ 同じ・0 ＝ 別）"); V = [(q * 300., (q + 1) * 300.) for q in range(int(T // 300 + .1))]
        for a in sorted(set(w)):
            G = {(i, j): keep(X, t, w, V[i], V[j], n=100, only=a).get(a) for i in range(len(V)) for j in range(i + 1, len(V))}; st = {}
            for (i, j), r in G.items():
                if r: st[i] = (r["x"][0], r["x"][0] > r["up"][0]); st[j] = (r["x"][1], r["x"][1] > r["up"][1])
            if sum(v[1] for v in st.values()) < 3: continue
            say(f"  {a}：強さ " + "・".join(f"{5 * i}〜{5 * i + 5}分 {st[i][0]:+.3f}{'＊' if st[i][1] else ''}" for i in sorted(st))); ok = {k: r for k, r in G.items() if r and r["read"]}
            for i in range(len(V)):
                o = [f"{5 * j}〜{5 * j + 5}分 {ok[i, j]['keep']:.2f}" for j in range(i + 1, len(V)) if (i, j) in ok]
                if o: say(f"    {5 * i}〜{5 * i + 5}分 と：" + "・".join(o))
            z = {}; [z.setdefault(j - i, []).append(r["keep"]) for (i, j), r in ok.items()]; say("    離れた時間ごとの平均：" + "・".join(f"{5 * k}分 {np.mean(v):.2f}（{len(v)}組）" for k, v in sorted(z.items())))


if __name__ == "__main__":
    by = {}
    for f in sys.argv[1:]: by.setdefault("/".join(f.split("/")[:-1]), []).append(f)
    for fs in by.values(): tell(fs)
