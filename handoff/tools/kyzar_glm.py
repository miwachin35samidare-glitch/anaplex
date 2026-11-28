"""人の自然な状態の並びから、撃ったあとの抑え（自分の跡の効き）を、まわりの体の発火で状態を除いて引く
（Kyzar 2024 Sci Data、DANDI 000469。arkhe の ~/data/000469 にある。新しく落とさない。網は使わない・GPU を使わない）
  ~/dandi-venv/bin/python kyzar_glm.py ~/data/000469
  python3 kyzar_glm.py selftest      （容器の確かめ：作り物で、入れた跡の効きが戻るか）
なぜ（36_仕組みの棚卸し・組み表_版116 §43）
  kyzar_isi の戻りの曲線は、課題の最中の入力の上下（状態）が混ざって、撃ったあとの抑えが見えなかった
  ⇒ Truccolo ほか 2010（人・サルの運動の皮質、ユタ）と同じ形：1ms ごとの撃つ見込みを
     自分の跡（過去 200ms ＋ 200〜1000ms の数）と、同時に記録したまわりの体の跡（同じ部位・ほかの部位）で表す（点過程の一般化線形の模型）
     まわりの体の跡が状態を受け持つ分、自分の跡の効きは「撃ったあとの抑え」に近づく
  網の素子の形（凍結の小さな網：自分の跡 ＋ 届いた入力 → 撃つ見込み、10 §2）と同じ入れ物で、人の値を引く
出すもの（部位の組・率で分けて体ごとの中央）
  A 自分の跡だけの模型 ／ B 自分の跡 ＋ まわりの体の跡 の模型
  ① 前に撃ってから τ ms の撃ちやすさの倍率 exp(自分の跡の効き)（1 ＝ 覚えていない、1 より下 ＝ 抑え）
  ② 200〜1000ms 前に撃った数 1発あたりの倍率（続けて撃つとより撃たないか）
  ③ B のまわりの体 1発あたりの倍率（同じ部位・ほかの部位、遅れ 1〜5・5〜20・20〜100・100〜1000ms）
  ④ 当てはまりの良さ：差し出しの半分の時間で当てはめ、残り半分で確かめた対数尤度の増え（1発あたり bit、A と B）
⚠️ まわりの体はたまたま記録された数体〜数十体（本当の相手 約9,100 のごく一部）⇒ 記録されていない入力の上下は、まだ自分の跡の効きに混ざりうる（Truccolo 2005・Stevenson 2012 の注意）
⚠️ 同じ線（微小電極 8本の束）の体どうしは、仕分けで 1ms 前後が欠ける ⇒ まわりの跡は 1ms より前から
⚠️ てんかんの人・課題の最中・錐体と抑制を分けていない・細胞の外の記録
"""
import os
import sys
import glob
import collections
import numpy as np

BIN_MS = 1.0
OWN_MAX = 200                       # 自分の跡の基底は 1〜200ms
LONG = (200, 1000)                  # 200〜1000ms 前の数
ENS_WIN = [(1, 5), (5, 20), (20, 100), (100, 1000)]
TAUS = [1, 2, 3, 4, 5, 7, 10, 15, 21, 30, 50, 75, 100, 150, 200]
MIN_SPK = 500
N_ZERO = 300000                     # 撃たない刻みの見本の数（撃った刻みは全部）
NAME = {"dorsal_anterior_cingulate_cortex": "皮質", "pre_supplementary_motor_area": "皮質",
        "ventral_medial_prefrontal_cortex": "皮質", "hippocampus": "海馬", "amygdala": "扁桃体"}


def s_(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def ragged(f, name):
    d = f[name][()]
    ix = f[name + "_index"][()] if name + "_index" in f else None
    if ix is None:
        return [np.atleast_1d(v) for v in d]
    ix = np.rint(np.asarray(ix, dtype=float)).astype(np.int64)
    st = np.concatenate([[0], ix[:-1]])
    return [d[a:b] for a, b in zip(st, ix)]


def area_of(loc):
    loc = loc.lower()
    for k in NAME:
        if loc.startswith(k):
            return NAME[k]
    return None


def basis():
    """自分の跡の基底：1ms・2ms の刻み2つ ＋ 3〜200ms の対数に並べた余弦の山 8つ（Pillow 2008 の形）"""
    lag = np.arange(1, OWN_MAX + 1, dtype=float)
    B = [(lag == 1).astype(float), (lag == 2).astype(float)]
    a = 1.0
    lo, hi = np.log(3 + a), np.log(OWN_MAX + a)
    cen = np.linspace(lo, hi, 8)
    wd = (cen[1] - cen[0]) * 1.0
    x = np.log(lag + a)
    for c in cen:
        b = 0.5 * (1 + np.cos(np.clip((x - c) * np.pi / (2 * wd), -np.pi, np.pi)))
        b[lag < 3] = 0.0
        B.append(b)
    return np.array(B)                                            # 基底 × 遅れ


BASIS = basis()


def hist_feats(spk_bins, rows, B=BASIS):
    """rows の刻みで、自分の跡の基底の値（その刻みより前の発火だけ）"""
    sb = np.sort(spk_bins)
    lo = np.searchsorted(sb, rows - OWN_MAX, side="left")
    hi = np.searchsorted(sb, rows, side="left")                    # 同じ刻みは入れない
    n = hi - lo
    ri = np.repeat(np.arange(len(rows)), n)                        # 行ごとの前の発火を平らに並べる
    off = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
    lags = rows[ri] - sb[np.repeat(lo, n) + off]
    out = np.zeros((len(rows), B.shape[0]))
    for k in range(B.shape[0]):
        out[:, k] = np.bincount(ri, weights=B[k, lags - 1], minlength=len(rows))
    return out


def count_win(spk_bins, rows, a, b):
    sb = np.sort(spk_bins)
    return (np.searchsorted(sb, rows - a, side="right") - np.searchsorted(sb, rows - b, side="left")).astype(float)


def fit_poisson(X, y, w, lam=1e-3, it=40):
    n, p = X.shape
    beta = np.zeros(p)
    beta[0] = np.log(max(1e-6, np.sum(w * y) / np.sum(w)))
    for _ in range(it):
        eta = np.clip(X @ beta, -20, 5)
        mu = np.exp(eta)
        z = eta + (y - mu) / mu
        W = w * mu
        A = X.T @ (X * W[:, None]) + lam * np.eye(p)
        nb = np.linalg.solve(A, X.T @ (W * z))
        if np.max(np.abs(nb - beta)) < 1e-6:
            beta = nb
            break
        beta = nb
    return beta


def loglik(X, y, w, beta):
    eta = np.clip(X @ beta, -20, 5)
    return float(np.sum(w * (y * eta - np.exp(eta))))


def unit_model(own, others_same, others_far, t0, t1, rng):
    """own・others は刻みの番号。A・B を当てはめ、跡の効き・確かめの尤度を返す"""
    T = int(t1 - t0)
    own = own[(own >= t0 + LONG[1]) & (own < t1)]
    yrow = np.unique(own)
    zr = rng.integers(t0 + LONG[1], t1, size=N_ZERO)
    zr = np.setdiff1d(zr, yrow)
    rows = np.concatenate([yrow, zr])
    y = np.concatenate([np.ones(len(yrow)), np.zeros(len(zr))])
    n_zero_all = (t1 - t0 - LONG[1]) - len(yrow)
    w = np.concatenate([np.ones(len(yrow)), np.full(len(zr), n_zero_all / len(zr))])
    H = hist_feats(own, rows)
    L = count_win(own, rows, *LONG)[:, None]
    XA = np.column_stack([np.ones(len(rows)), H, L])
    E = []
    for grp in (others_same, others_far):
        for a, b in ENS_WIN:
            E.append(count_win(grp, rows, a, b) if len(grp) else np.zeros(len(rows)))
    E = np.column_stack(E)
    E = E / np.maximum(1e-9, E.std(0, keepdims=True)) * (E.std(0, keepdims=True) > 0)   # 尺をそろえる（倍率は元の尺へ戻す）
    XB = np.column_stack([XA, E])
    half = rows < (t0 + LONG[1] + t1) / 2
    out = {}
    for nm, X in (("A", XA), ("B", XB)):
        b_tr = fit_poisson(X[half], y[half], w[half])
        b0 = np.array(b_tr); b0[1:] = 0.0
        b0[0] = np.log(max(1e-9, np.sum(w[~half] * y[~half]) / np.sum(w[~half])))
        nsp = max(1.0, np.sum(y[~half]))
        out[nm + "_bits"] = (loglik(X[~half], y[~half], w[~half], b_tr) - loglik(X[~half], y[~half], w[~half], b0)) / nsp / np.log(2)
        b = fit_poisson(X, y, w)
        k = BASIS.T @ b[1:1 + BASIS.shape[0]]                     # 遅れ 1〜200ms の効き
        out[nm + "_kern"] = np.exp(k[np.array(TAUS) - 1])
        out[nm + "_long"] = float(np.exp(b[1 + BASIS.shape[0]]))
        if nm == "B":
            sd = []
            for grp in (others_same, others_far):
                for a, bb in ENS_WIN:
                    c = count_win(grp, rows, a, bb) if len(grp) else np.zeros(len(rows))
                    sd.append(c.std())
            coef = b[2 + BASIS.shape[0]:]
            out["B_ens"] = np.array([np.exp(cf / s) if s > 0 else np.nan for cf, s in zip(coef, sd)])   # 1発あたりの倍率
    out["rate"] = len(own) / ((t1 - t0 - LONG[1]) * BIN_MS / 1000.0)
    return out


def report(groups):
    for key in sorted(groups):
        rs = groups[key]
        print(f"\n{key[0]}・{key[1]}：{len(rs)}体（まわりの体 中央 {np.median([r['n_ens'] for r in rs]):.0f}）・率 中央 {np.median([r['rate'] for r in rs]):.2f}Hz", flush=True)
        for nm, lab in (("A", "A 自分の跡だけ"), ("B", "B ＋まわりの体")):
            K = np.array([r[nm + "_kern"] for r in rs])
            print(f"  ① {lab}：" + "  ".join(f"{t}ms {np.nanmedian(K[:, i]):.2f}" for i, t in enumerate(TAUS)))
            print(f"  ② {lab}：200〜1000ms 前の1発ごと ×{np.nanmedian([r[nm + '_long'] for r in rs]):.3f}"
                  f" ／ ④ 確かめの尤度の増え 中央 {np.nanmedian([r[nm + '_bits'] for r in rs]):.3f} bit/発")
        Eb = np.array([r["B_ens"] for r in rs])
        labs = [f"同じ部位 {a}〜{b}ms" for a, b in ENS_WIN] + [f"ほかの部位 {a}〜{b}ms" for a, b in ENS_WIN]
        print("  ③ B まわりの体 1発あたり：" + "  ".join(f"{l} ×{np.nanmedian(Eb[:, i]):.4f}" for i, l in enumerate(labs)))


def main(src):
    import h5py
    files = sorted(glob.glob(os.path.join(os.path.expanduser(src), "**", "*.nwb"), recursive=True))
    if not files:
        sys.exit(f"⚠️ {src} に .nwb が無い")
    rng = np.random.default_rng(0)
    groups = collections.defaultdict(list)
    for fn in files:
        with h5py.File(fn, "r") as f:
            if "units" not in f:
                continue
            locs = [s_(v) for v in f["general/extracellular_ephys/electrodes/location"][()]]
            spk = ragged(f["units"], "spike_times")
            u = f["units"]
            el = ragged(u, "electrodes") if "electrodes" in u else [[0]] * len(spk)
        eidx = np.array([int(np.rint(float(np.atleast_1d(e)[0]))) for e in el])
        base = 1 if len(eidx) and (eidx.max() >= len(locs) or eidx.min() < 0) else 0
        ar = [area_of(locs[e - base]) if 0 <= e - base < len(locs) else None for e in eidx]
        bins = [np.floor(np.asarray(t, dtype=float) * 1000.0 / BIN_MS).astype(np.int64) for t in spk]
        allb = np.concatenate([b for b in bins if len(b)]) if any(len(b) for b in bins) else np.array([0])
        t0, t1 = int(allb.min()), int(allb.max()) + 1
        n_fit = 0
        for i, (b, a) in enumerate(zip(bins, ar)):
            if a is None or len(b) < MIN_SPK:
                continue
            same = [bins[j] for j in range(len(bins)) if j != i and ar[j] == a and len(bins[j])]
            far = [bins[j] for j in range(len(bins)) if j != i and ar[j] != a and len(bins[j])]
            if len(same) + len(far) < 3:
                continue
            r = unit_model(b, np.concatenate(same) if same else np.array([], dtype=np.int64),
                           np.concatenate(far) if far else np.array([], dtype=np.int64), t0, t1, rng)
            r["n_ens"] = len(same) + len(far)
            groups[(a, "5Hz 未満" if r["rate"] < 5 else "5Hz 以上")].append(r)
            n_fit += 1
        print(f"{os.path.basename(fn)}：当てはめた体 {n_fit}", flush=True)
    report(groups)


def selftest():
    """作り物：まわり 12体が遅い状態（4秒ごとに 0.3〜3倍）でそろって上下・目の体はその状態 ＋ まわりの 5〜20ms の発火に押され、
    自分の跡で 2ms 死に・τ 20ms で戻る抑え・200〜1000ms の1発ごとに ×0.9。A では状態が自分の跡に混ざり、B で抑えが戻るか"""
    rng = np.random.default_rng(1)
    T = 1_200_000                                            # 1ms × 20分
    state = np.repeat(rng.uniform(0.3, 3.0, T // 4000 + 1), 4000)[:T]
    ens = [np.nonzero(rng.random(T) < 5e-3 * state)[0] for _ in range(12)]
    ens_all = np.sort(np.concatenate(ens))
    ecnt = np.zeros(T)
    np.add.at(ecnt, ens_all, 1.0)
    cs = np.concatenate([[0], np.cumsum(ecnt)])
    own, last, longq = [], -10 ** 9, collections.deque()
    for t in range(T):
        while longq and t - longq[0] > 1000:
            longq.popleft()
        n_long = sum(1 for x in longq if t - x >= 200)
        since = t - last
        h = 0.0 if since <= 2 else 1 - np.exp(-(since - 2) / 20.0)
        e = cs[max(0, t - 5)] - cs[max(0, t - 20)]
        p = 4e-3 * state[t] * h * (0.9 ** n_long) * (1.05 ** e)
        if rng.random() < p:
            own.append(t); last = t; longq.append(t)
    own = np.array(own)
    r = unit_model(own, ens_all, np.array([], dtype=np.int64), 0, T, rng)
    true = np.array([0.0 if tau <= 2 else 1 - np.exp(-(tau - 2) / 20.0) for tau in TAUS])
    print("作り物の体：率 %.2fHz" % r["rate"])
    print("入れた形     ：" + "  ".join(f"{t}ms {v:.2f}" for t, v in zip(TAUS, true)))
    for nm in ("A", "B"):
        print(f"{nm} 戻った形  ：" + "  ".join(f"{t}ms {v:.2f}" for t, v in zip(TAUS, r[nm + '_kern'])) +
              f" ／ 200〜1000ms ×{r[nm + '_long']:.3f} ／ 確かめ {r[nm + '_bits']:.3f} bit")
    print("B まわり 1発あたり：" + "  ".join(f"{v:.3f}" for v in r["B_ens"][:4]) + "（入れたのは 5〜20ms に ×1.05）")
    iA, iB = r["A_kern"], r["B_kern"]
    sel = [TAUS.index(t) for t in (10, 15, 21, 30)]
    errA = np.mean(np.abs(np.log(np.maximum(iA[sel], 1e-3) / true[sel])))
    errB = np.mean(np.abs(np.log(np.maximum(iB[sel], 1e-3) / true[sel])))
    assert iB[0] < 0.1 and iB[1] < 0.1, "死に 2ms が戻らない"
    assert errB < errA, (errA, errB)
    assert errB < 0.35, errB
    assert r["B_bits"] > r["A_bits"]
    assert 1.01 < r["B_ens"][1] < 1.10, r["B_ens"][1]
    print(f"✓ 10〜30ms のずれ（対数）A {errA:.2f} → B {errB:.2f}。まわりの体で状態を除くと、入れた抑えの形に近づく")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "~/data/000469")
