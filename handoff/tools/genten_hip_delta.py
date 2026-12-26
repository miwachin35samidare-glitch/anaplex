"""genten_hip_delta — 海馬の書き方：今の形へ寄せる ／ 実際 − 予測 の差（予測の線と同じ決まり）で、似た記憶がどれだけ残るか（12-26。CPU、撃ちの時刻を省いた計算。中身は genten_hip_delta.c）
  きっかけ【み】12-26 13:31「大量に増えたシナプスを刈ることで成長するのって、画像AIの彫って生成するタイプのやつになんか似ているな　もしかして活かせるか？」。乱れを混ぜた入力から元を当てさせる（拡散モデルの学び方）も nz で試せる
"""
import ctypes as ct, numpy as np, os, subprocess, sys, tempfile
def lib():
    H = os.path.dirname(os.path.abspath(__file__)); so = os.path.join(tempfile.gettempdir(), f"ghd_{os.getpid()}.so"); subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-o", so, os.path.join(H, "genten_hip_delta.c"), "-lm"], check=True); return ct.CDLL(so)
def run(l, seed, H=2800, a=.01, be=.2, pen=2., cv=.3, ov=.2, EV=18, NL=6, gs=1., m=(0, 0, 0), nz=0.):
    """返すのは 前の出来事の 仲間 X・仲間でない Y・あとの X・あとの Y の思い出し（その回だけの中身、でたらめ 約0.05）と、番号順の全部"""
    o, k = np.zeros(EV, "f"), np.zeros(EV, "i"); f, i = ct.c_float, ct.c_int
    l.delta(i(seed), i(H), f(a), f(be), f(pen), f(cv), f(ov), i(EV), i(NL), f(gs), i(m[0]), i(m[1]), i(m[2]), f(nz), o.ctypes.data_as(ct.POINTER(f)), k.ctypes.data_as(ct.POINTER(i))); e = np.arange(EV) < EV - NL
    return np.array([o[e & (k == 0)].mean(), o[e & (k == 1)].mean(), o[~e & (k == 0)].mean(), o[~e & (k == 1)].mean()]), o
