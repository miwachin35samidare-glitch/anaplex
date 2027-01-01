"""genten_read_room — 部屋で暮らした撃ち（撃ち_…秒から.npz）を 読み直す（CPU で 数秒。網は動かさない）
  python3 genten_read_room.py 撃ち_600秒から.npz
  奥の形：⚠️ 01-01 の最初の読み方は 誤り（全部の平均を引いていたので、撃ち方が ゆっくり移るだけで 前半の出来事が どれも似て見えた。中身の無い作り物でも 前半 .35・後半 .06 と出る【計算】）
  直した読み方：ある出来事の形から 前後 60秒に来た ほかの出来事の平均を引く（自分は入れない）。同じ出来事どうしと 別の出来事どうしを、**時間の離れ方を そろえて** 比べる。差が 0 なら 中身なし。でたらめとの比べ ＝ 2分の中で 出来事の名前を 混ぜ直したもの 300回
  誤差：出来事のあと 0.5秒 ÷ 前 0.5秒。何もない時の同じ数で割る"""
import sys
import numpy as np
S = 93.75


def deep(X, t, w, seed=0, n=300, near=60.):
    """⇒ {出来事: (差, でたらめの 95%, 組の数)}。t は 秒"""
    X = np.sqrt(X.astype(np.float32)); D = np.abs(t[:, None] - t[None]); K = ((D < near) & (D > 1.5)).astype(np.float32); ok = K.sum(1) >= 4; Z = X - (K @ X) / np.maximum(K.sum(1), 1)[:, None]; Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9; C = Z @ Z.T; E = np.array([1.5, 10, 30, 60, 120, 240, 480, 1e9]); b = np.digitize(D, E) - 1; b[~ok] = -1; b[:, ~ok] = -1; np.fill_diagonal(b, -1); g = np.random.default_rng(seed)
    def dif(w, a):
        i = w == a; s = np.outer(i, i); o = np.outer(i, ~i); r = []
        for k in range(len(E) - 1):
            p, q = s & (b == k), o & (b == k)
            if p.sum() >= 6 and q.sum() >= 6: r.append((C[p].mean() - C[q].mean(), p.sum()))
        return (sum(x * m for x, m in r) / sum(m for _, m in r), sum(m for _, m in r) // 2) if r else (np.nan, 0)
    out = {}; blk = (t // 120).astype(int); sh = []
    for _ in range(n):
        v = w.copy()
        for q in set(blk): j = np.flatnonzero(blk == q); v[j] = v[g.permutation(j)]
        sh.append(v)
    for a in sorted(set(w)):
        x, m = dif(w, a)
        if m: z = np.array([dif(v, a)[0] for v in sh]); out[str(a)] = (float(x), float(np.nanpercentile(z, 97.5)), float(np.nanmean(z)), int(m))
    return out


def err(L, t, w, lo, hi, n=47):
    """⇒ {出来事: (耳側, 目側, 回数)}（何もない時で割る）"""
    k = np.round(t * S).astype(int); r = {}
    for a in sorted(set(w)):
        q = [i for i in k[w == a] if i >= max(lo, n) and i + n < hi]
        if len(q) >= 3: r[str(a)] = [np.mean([L[i:i + n, c].mean() for i in q]) / max(np.mean([L[i - n:i, c].mean() for i in q]), 1e-9) for c in (slice(2, 4), slice(4, 6))] + [len(q)]
    z = r.get("何もない時", [1, 1, 0]); return {a: (x[0] / z[0], x[1] / z[1], x[2]) for a, x in r.items() if a != "何もない時"}


def tell(d, say=print):
    L, X, t, w = d["L"], d["X"], d["t"] / S, d["w"].astype(str); n = len(L); m = int(round(n / S / 60)); say("■ 読み直し（1分ごと）  表現Hz・奥Hz・耳側の誤差・目側の誤差" + ("・雨" if "rain" in d else ""))
    for q in range(max(m, 1)): s = slice(int(q * 60 * S), int((q + 1) * 60 * S)); say(f"  {q:>3}分 {L[s, 0].mean():.2f}・{L[s, 1].mean():.2f}・{L[s, 2:4].mean():.2f}・{L[s, 4:6].mean():.2f}" + (f"・{d['rain'][s].mean():.2f}" if "rain" in d else ""))
    h = n // 2; say("■ 出来事のあとの誤差（何もない時 ＝ 1）【耳側・目側】 前半 ／ 後半"); a, b = err(L, t, w, 0, h), err(L, t, w, h, n); f = lambda x: f"{x[0]:.2f}・{x[1]:.2f}（{x[2]}回）" if x else "-"; [say(f"  {k}：{f(a.get(k))} ／ {f(b.get(k))}") for k in sorted(set(a) | set(b))]
    say("■ 奥の形：同じ出来事どうしが 別の出来事どうしより どれだけ似るか（時間の離れ方をそろえた。でたらめの上限を越えたら ○）"); R = {nm: deep(X[i], t[i], w[i]) for nm, i in (("ぜんぶ", t > -1), ("前半", t < h / S), ("後半", t >= h / S))}
    for k in sorted(R["ぜんぶ"]): say(f"  {k}：" + " ／ ".join(f"{nm} {r[k][0]:+.3f}（上限 {r[k][1]:+.3f}、{r[k][3]}組）{'○' if r[k][0] > r[k][1] else ''}" if k in r else f"{nm} -" for nm, r in R.items()))


if __name__ == "__main__": tell(dict(np.load(sys.argv[1], allow_pickle=True)))
