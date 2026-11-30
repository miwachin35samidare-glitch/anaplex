"""人の体ごとの短い間隔を、率の帯に分けて数える（Kyzar 2024、DANDI 000469。arkhe で。CPU だけ・読むだけ）
  ~/dandi-venv/bin/python kyzar_isi.py ~/data/000469
何のため（36_仕組みの棚卸し の終わり、11-30 20:1x）
  試し台では よく撃つ体が 1〜3ms おきに続けて撃つ（3.4ms 未満 14〜33%）。人のよく撃つ体でも短い間隔は少ないかを確かめる
出すもの（部位 × 率の帯：1Hz 未満・1〜5・5〜10・10〜20・20Hz 以上）
  体の数・間隔のうち 2ms 未満・3.4ms 未満・10.7ms 未満の割合（全部の間隔を足して）・体ごとの CV の中央
  ⚠️ 細胞の外の記録：仕分けの欠け（2ms 未満の違反を消す処理）で短い間隔は少なめに出る見込み
"""
import os
import sys
import glob
import collections
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kyzar_glm import area_of, ragged, s_          # noqa: E402

BANDS = [(0, 1), (1, 5), (5, 10), (10, 20), (20, 1e9)]
CUTS = (2.0, 3.4, 10.7)


def main(src):
    import h5py
    files = sorted(glob.glob(os.path.join(os.path.expanduser(src), "**", "*.nwb"), recursive=True))
    if not files:
        sys.exit(f"⚠️ {src} に .nwb が無い")
    acc = collections.defaultdict(lambda: {"n": 0, "isi": 0, "cut": np.zeros(len(CUTS)), "cv": []})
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
        for t, e in zip(spk, eidx):
            a = area_of(locs[e - base]) if 0 <= e - base < len(locs) else None
            t = np.sort(np.asarray(t, dtype=float))
            if a is None or len(t) < 20:
                continue
            rate = (len(t) - 1) / (t[-1] - t[0])
            band = next(f"{lo:g}〜{hi:g}Hz" if hi < 1e9 else f"{lo:g}Hz 以上" for lo, hi in BANDS if lo <= rate < hi)
            d = np.diff(t) * 1000.0
            r = acc[(a, band)]
            r["n"] += 1
            r["isi"] += len(d)
            r["cut"] += np.array([(d < c).sum() for c in CUTS])
            r["cv"].append(d.std() / d.mean())
        print(f"{os.path.basename(fn)} 読んだ", flush=True)
    order = {f"{lo:g}〜{hi:g}Hz" if hi < 1e9 else f"{lo:g}Hz 以上": i for i, (lo, hi) in enumerate(BANDS)}
    for key in sorted(acc, key=lambda k: (k[0], order[k[1]])):
        r = acc[key]
        fr = r["cut"] / max(r["isi"], 1)
        print(f"{key[0]} {key[1]:9s} 体 {r['n']:4d}・間隔 {r['isi']:8d}  2ms 未満 {fr[0]:.2%}・3.4ms 未満 {fr[1]:.2%}・10.7ms 未満 {fr[2]:.2%}・CV 中央 {np.median(r['cv']):.2f}")
    print("\n比べる値：試し台のよく撃つ切片 3.4ms 未満 14〜33%（体ごとの率 中央 7Hz・90% 32〜66Hz）")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "~/data/000469")
