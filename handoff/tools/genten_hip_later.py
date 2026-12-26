"""genten_hip_later — 何でもない出来事が、あとで仲間に良いことが起きたとき 強まるか（37_足りないもの の 5、12-26。CPU、撃ちの時刻を省いた計算。中身は genten_hip_later.c）
  人の記録に合うか：直後には差が無く、間を置くと（流し直しのあと）良いことのあった仲間 X の 前の出来事だけが よく思い出せる（Patil 2017・Dunsmoor 2015）
"""
import ctypes as ct, numpy as np, os, subprocess, sys, tempfile
def lib():
    H = os.path.dirname(os.path.abspath(__file__)); so = os.path.join(tempfile.gettempdir(), f"ghl_{os.getpid()}.so")
    subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-o", so, os.path.join(H, "genten_hip_later.c"), "-lm"], check=True); return ct.CDLL(so)
def run(l, seed, H=2800, a=.01, be=.2, pen=2., cv=.3, ov=.2, N0=12, N1=6, gs=1., NR=40, gr=.5):
    o = np.zeros(8, "f"); f, i = ct.c_float, ct.c_int; l.later(i(seed), i(H), f(a), f(be), f(pen), f(cv), f(ov), i(N0), i(N1), f(gs), i(NR), f(gr), o.ctypes.data_as(ct.POINTER(f))); return o
