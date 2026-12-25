"""genten_hip_separate — 似た出来事を海馬が分けて覚えられるか（組み表_本番の網 §4-3、12-25。CPU、撃ちの時刻を省いた計算。中身は genten_hip_separate.c）
  1つの出来事 ＝ 1秒 ＝ 10場面。続けて見せて1回ずつ覚え、始めの2場面だけ見せて 残り8場面を海馬だけで続ける
  出すもの：中身（一枚に戻った模様の一致）・その回だけの中身・音の種類の当たり／ 0〜4・5〜14・15〜29個前。重なり ＝ 同じ音の 前の回と 海馬の撃ちが重なる割合
  使い方：python3 genten_hip_separate.py 乱数 H a be pen lam ND CD aD bD penD 音の種類 共通の割合 出来事の数
"""
import ctypes as ct, numpy as np, os, subprocess, sys, tempfile
def lib(so=None):
    H = os.path.dirname(os.path.abspath(__file__)); so = so or os.path.join(tempfile.gettempdir(), f"ghs_{os.getpid()}.so")
    if not os.path.exists(so): subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-o", so, os.path.join(H, "genten_hip_separate.c"), "-lm"], check=True)
    return ct.CDLL(so)
def run(l, seed, H=2800, a=.02, be=.2, pen=2., lam=0., ND=0, CD=1000, aD=.01, bD=0., penD=0., NS=40, ov=.3, EV=40):
    EV = int(EV); f = ct.c_float; i = ct.c_int; o = [np.zeros(EV, "f") for _ in range(3)]; v = f(0); P = lambda x: x.ctypes.data_as(ct.POINTER(f))
    l.sim(i(int(seed)), i(int(H)), f(a), f(be), f(pen), f(lam), i(int(ND)), i(int(CD)), f(aD), f(bD), f(penD), i(int(NS)), f(ov), i(int(EV)), *map(P, o), ct.byref(v))
    return [[float(x[p:q].mean()) for p, q in ((0, 5), (5, 15), (15, 30))] for x in o] + [v.value]
if __name__ == "__main__":
    k = "seed H a be pen lam ND CD aD bD penD NS ov EV".split(); r = run(lib(), **dict(zip(k, map(float, sys.argv[1:]))))
    print("  ".join(n + " " + "/".join(f"{x:.2f}" for x in y) for n, y in zip(("中身", "その回だけ", "音"), r)), f" 重なり {r[3]:.2f}")
