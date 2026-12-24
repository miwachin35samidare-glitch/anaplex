"""genten_hip_capacity — 海馬の「1回で覚える」規則が いくつ前の出来事まで残るか（組み表_本番の網 §4-3、12-25。CPU、中身は genten_hip_capacity.c）
  撃ちの時刻を省いた形の計算（周ごとの素子は回さない）。表現 17,200体のうち 5% が 0.1秒ごとに撃つ・海馬 2,800体から 撃つ割合ぶんを選ぶ・1つの出来事 ＝ 10段・始めの2段だけ見せて 残りを海馬だけで続ける
  書くとき 海馬の体は 一枚からの入力だけで選ぶ（海馬どうしの線を効かせたまま書くと 同じ体が撃ち続けて壊れる ⇒ 組み表の「海馬の型」）
  使い方：python3 genten_hip_capacity.py 乱数 撃つ割合 入る 戻る 中身(0 毎回ちがう／1 40種の音) 散らす 海馬どうし(書くとき 0) 重なり
  例（組み表の値）：python3 genten_hip_capacity.py 0 0.02 0.2 0.2 1 2.0 0 0.3
"""
import ctypes as ct, numpy as np, os, subprocess, sys, tempfile
H = os.path.dirname(os.path.abspath(__file__)); so = os.path.join(tempfile.gettempdir(), f"ghip_{os.getpid()}.so")
subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-o", so, os.path.join(H, "genten_hip_capacity.c"), "-lm"], check=True)
lib = ct.CDLL(so); os.unlink(so); f = ct.c_float; F = ct.POINTER(f); EV = 60
seed, a, be, beo, kind, pen, lam, ov = [float(x) for x in sys.argv[1:9]]
h = np.zeros(EV, np.float32); r = np.zeros(EV, np.float32)
lib.sim(ct.c_int(int(seed)), f(a), f(be), ct.c_int(int(kind)), ct.c_int(0), f(pen), f(300), ct.c_int(EV), f(lam), f(beo), f(ov), h.ctypes.data_as(F), r.ctypes.data_as(F))
lib.getsame.restype = ct.c_double
print(f"続けて同じ体 {lib.getsame() / (EV * 9):.2f} ／ いくつ前か：海馬の続き／一枚に戻った中身（でたらめ 0.05）")
for i, j in ((0, 1), (1, 5), (5, 10), (10, 20), (20, 40), (40, 60)): print(f"  {i}〜{j - 1}：{h[i:j].mean():.2f} ／ {r[i:j].mean():.2f}")
