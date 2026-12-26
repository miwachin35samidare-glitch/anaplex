"""genten_slp — 眠気を持つ体だけの小さな試し（37_足りないもの の 9、12-26。CPU。中身は genten_slp.c）
  形：誤差の体から線を受ける興奮の集まり（いつもは静か・互いにつながる）＋ その抑え（② と 眠気の体から受ける）
  眠気 ＝ 入る線の総量。「率を目標へ戻す」いつもの式（1 ＋ kap ×（1 − 率 ÷ 目標））だけで、静かな間に育ち、撃ち始めると細る。素子でない値は置かない
"""
import ctypes as ct, numpy as np, os, subprocess, tempfile
H = os.path.dirname(os.path.abspath(__file__)); _l = None
def lib():
    global _l
    if _l is None: so = os.path.join(tempfile.gettempdir(), f"gslp_{os.getpid()}.so"); subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-o", so, os.path.join(H, "genten_slp.c"), "-lm"], check=True); _l = ct.CDLL(so)
    return _l
def run(T, err=1., s2=1., seed=0, tau=3, ti=5, n=40, m=8, w0=28., rec=15., mask=0., wake=0., gi=0., kap=.01, tgt=8., both=1, cl=0.):
    """T 秒。err・s2 は 数か 1歩ごとの列。返すのは 1秒ごとの 率・総量（始めに対して）"""
    d = np.load(os.path.join(H, "../data/genten_elem_v11.npz")); t = [tau, ti]; F = lambda a: np.ascontiguousarray(a, "f"); K = int(T * 1000 / 10.67); W1 = d["W1"].astype(float) / d["sd"].astype(float)[:, :, None]; B1 = d["B1"] - np.einsum("ti,tij->tj", d["mu"].astype(float), W1)
    a = [F(W1[t]), F(B1[t]), F(d["W2"][t]).reshape(2, 32), F(d["B2"][t]).reshape(2), F(np.exp(-1.067 / d["tq"][t])), F(np.exp(-1.067 / d["tth"][t])), F(np.broadcast_to(err, K)), F(np.broadcast_to(s2, K))]; r, s = np.zeros(K, "f"), np.zeros(K, "f"); P = lambda x: x.ctypes.data_as(ct.POINTER(ct.c_float)); f, i = ct.c_float, ct.c_int
    lib().slp(i(seed), i(K), i(n), i(m), *map(P, a), f(w0), f(rec), f(mask), f(wake), f(gi), f(kap), f(tgt), i(both), f(cl), P(r), P(s)); k = 94; q = K // k; return r[:q * k].reshape(q, k).mean(1), s[:q * k].reshape(q, k).mean(1)
def spells(r, th=5.):
    """起きている／眠っている の続いた長さ（秒）。th Hz を越えたら眠り"""
    on = np.r_[r > th]; ch = np.flatnonzero(np.diff(on.astype(int))) + 1; e = np.r_[0, ch, len(on)]; return [("眠" if on[a] else "起", int(b - a)) for a, b in zip(e[:-1], e[1:])]
