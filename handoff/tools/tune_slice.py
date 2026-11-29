"""切片での自動の合わせ（組み表_版116 §45・36）【み】11-30 01:35「続けて」
bench_slice の切片（前頭前野・net・素子の型3・周で届く・抑制の入りの重なり 23%）で、本当のノブの組を掃き、
人の的を同時に満たす所を探す。合わせに使わない人の値（撃ったあとの倍率の形・3ms 未満の割合）は確かめにだけ使う。
  python3 tune_slice.py [歩 800] [出力 tune_slice.tsv]
ノブ（人の値で決まらない・人の幅の中）
  tc   切片の外の代わりの重さ（今は人の幅 × 0.35）に掛ける倍率
  ii   抑制の体どうしの応える抑制の本数【ヒト】H01 から 344〜501本
  ei   抑制の体が受ける切片の錐体の割合【ヒト】局所 錐体 → 抑制 20〜23%（Allen synphys）
的（合わせる）
  錐体の率 3.3Hz【ヒト】Verma 2024 ／ 抑制の体 ÷ 錐体 1.4〜2.5【ヒト】／ 揃い 9〜13%【ヒト】／
  間隔 10.7ms 未満 2.1〜5.7%【ヒト】Kyzar 2024（kyzar_isi）／ CV 0.8〜1.5【ヒト】Kyzar の皮質の体の幅【C の目安】
確かめ（合わせに使わない）
  間隔 3.4ms 未満 0.3〜0.8%【ヒト】Kyzar ／ 撃ってから 2・5・10・21ms の倍率（kyzar_glm の A の模型を切片の錐体に当てる）
     人の皮質 5Hz 未満：0.75・0.99・1.23・1.38 ／ 5Hz 以上：0.58・0.76・0.84・1.02（A、data/arkhe_kyzar_glm_1129.txt）
⚠️ 測るためだけ（網は変えない）。くじの ext・試しの作り（応える抑制・抑制の体どうし）は 36 の段2 のとおり
"""
import os
import sys
import math
import time
import itertools
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_slice as BS     # noqa: E402
import kyzar_glm as KG       # noqa: E402

TARGET = {"rate": (3.3, 3.3), "ratio": (1.4, 2.5), "sync": (0.09, 0.13), "lt10": (0.021, 0.057), "cv": (0.8, 1.5)}


def dist(x, lo, hi):
    """幅の外なら対数のずれ、幅の中なら 0"""
    x = max(x, 0.1 * lo)          # 0 の近くで1つの的が全部を決めないように（幅の下の 1/10 で止める）
    if x < lo:
        return math.log(lo / x)
    if x > hi:
        return math.log(x / hi)
    return 0.0


def kernel_of(cyc_all, n_ch, skip, rng, max_units=60):
    """切片の錐体の発火（周 ＝ 1.067ms の刻み）に kyzar_glm の A（自分の跡だけ）を当て、体ごとの倍率の中央"""
    x = cyc_all[skip:, :, :n_ch].reshape(-1, n_ch)              # 刻み × 体
    ks = []
    for b in rng.permutation(n_ch)[:max_units]:
        sp = np.nonzero(x[:, b])[0].astype(np.int64)
        if len(sp) < 80:
            continue
        T = x.shape[0]
        own = sp
        rows_y = np.unique(own[own >= KG.LONG[1]])
        zr = np.setdiff1d(rng.integers(KG.LONG[1], T, size=60000), rows_y)
        rows = np.concatenate([rows_y, zr])
        y = np.concatenate([np.ones(len(rows_y)), np.zeros(len(zr))])
        w = np.concatenate([np.ones(len(rows_y)), np.full(len(zr), (T - KG.LONG[1] - len(rows_y)) / len(zr))])
        H = KG.hist_feats(own, rows)
        L = KG.count_win(own, rows, *KG.LONG)[:, None]
        X = np.column_stack([np.ones(len(rows)), H, L])
        beta = KG.fit_poisson(X, y, w)
        k = np.exp(KG.BASIS.T @ beta[1:1 + KG.BASIS.shape[0]])
        ks.append(k[[1, 4, 9, 20]])                              # 2・5・10・21ms
    return np.nanmedian(np.array(ks), 0) if ks else np.full(4, np.nan)


def evaluate(tc, ii, ei, n_step, seed=0, n_ch=318, n_ext=661):
    s, cyc_all, dr = BS.run(n_step, n_ch=n_ch, n_ext=n_ext, mode="net", ext_hz=3.3, stp=True, seed=seed, ei_slice=ei,
                            neuron={"cond": 1, "r2": 1}, arrive="cycle", inh_local="p23", inh_inh=ii, tc_scale=tc)
    skip = min(300, n_step // 4)
    st = BS.stats(cyc_all, s.n_ch, skip)
    r, i = st["表現"], st["抑制の体"]
    m = {"rate": r["率Hz"], "ratio": i["率Hz"] / max(1e-6, r["率Hz"]), "sync": r["揃う歩(20%以上)の発火の割合"],
         "lt10": r.get("間隔<10.7ms", float("nan")), "cv": r.get("CV", float("nan")), "lt3": r.get("間隔<3.4ms", float("nan"))}
    m["loss"] = sum(dist(m[k], *TARGET[k]) ** 2 for k in TARGET if np.isfinite(m[k]))
    m["kern"] = kernel_of(cyc_all, s.n_ch, skip, np.random.default_rng(seed))
    m["n_inh"] = s.n_inh
    m["ei_used"] = float(np.mean(s.ei_used)) if getattr(s, "ei_used", None) else 0.0
    return m


def main(n_step, out):
    grid = list(itertools.product([0.15, 0.25, 0.35], [344, 420, 501], [0.20, 0.23]))
    head = "tc\tii\tei\t率Hz\t抑制÷錐体\t揃い\t10.7ms未満\tCV\tloss\t|確かめ\t3.4ms未満\t倍率2ms\t5ms\t10ms\t21ms\n"
    with open(out, "w") as f:
        f.write(head)
    print(head, end="", flush=True)
    t0 = time.time()
    res = []
    for tc, ii, ei in grid:
        m = evaluate(tc, ii, ei, n_step)
        res.append(((tc, ii, ei), m))
        line = (f"{tc}\t{ii}\t{ei}\t{m['rate']:.2f}\t{m['ratio']:.2f}\t{m['sync']:.3f}\t{m['lt10']:.3f}\t{m['cv']:.2f}\t{m['loss']:.3f}\t|\t"
                f"{m['lt3']:.4f}\t" + "\t".join(f"{v:.2f}" for v in m["kern"]) + f"\t（{time.time() - t0:.0f}秒）\n")
        with open(out, "a") as f:
            f.write(line)
        print(line, end="", flush=True)
    best = sorted(res, key=lambda x: x[1]["loss"])[:3]
    print("\nよい順 3つ：" + " ／ ".join(f"tc {k[0]}・ii {k[1]}・ei {k[2]}（loss {m['loss']:.3f}）" for k, m in best))


def selftest():
    assert dist(3.3, 3.3, 3.3) == 0 and dist(0.1, 0.09, 0.13) == 0
    assert abs(dist(6.6, 3.3, 3.3) - math.log(2)) < 1e-9
    m = evaluate(0.25, 344, 0.23, 120)
    assert all(k in m for k in ("rate", "ratio", "sync", "lt10", "cv", "loss", "kern"))
    print("selftest ✓", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items() if k != "kern"})


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 800, sys.argv[2] if len(sys.argv) > 2 else "tune_slice.tsv")
