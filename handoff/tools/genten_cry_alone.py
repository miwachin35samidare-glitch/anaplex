"""genten_cry_alone — 泣き・笑いの集まりだけを取り出した試し台（37_足りないもの「次に試す形」の「先に見る」）。一枚なし・学びなし・率を戻す力なし ⇒ 出る・止まるが 素子（v11）と 集まりの中の線の強さだけで決まる
  集まりは genten_net_try の e2 と同じ作り：20体・1割（2体）が一人で撃つ型 12・残りは時定数の一番長い型 3・1体に入る線 約10本（相手は くじ）・重さは対数正規
  強さ J ＝ 1体に入る「集まりの中の線」の総量（網の S0 と同じ単位。写し e2 の始めは 9.3、e2o は 28）
  一枚からの入り（ext）は 決まった平均の でたらめな撃ち（本物の一枚の 揺れ・そろいは 入っていない）⇒ 網の答えの代わりにはしない
  声の読みは genten_net_try_cry の Route と同じ筋・同じ敷居 .20。1回 ＝ .20 を越えてから .10 を下回るまで（.10 は【C】、数え方だけ）
"""
import ctypes as C, math, os, subprocess, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
DT, STEP = 1.067, 10.67; st = 1000 / STEP


def lib():
    so = os.path.join(os.environ.get("TMPDIR", "/tmp"), "genten_cry_alone.so"); cs = os.path.join(HERE, "genten_cry_alone.c")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(cs): subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-o", so + str(os.getpid()), cs, "-lm"], check=True); os.replace(so + str(os.getpid()), so)
    return C.CDLL(so)


def muscle():
    w = 2 * math.pi * 6.1; h = STEP / 1000 / 20; M = np.eye(3)
    for _ in range(20): S = np.array([[1, 0, 0], [-w * w * h, 1 - 2 * .69 * w * h, w * w * h], [0, 0, 1.]]); S[0] = S[0] + h * S[1]; M = S @ M
    return M


def run(J, sec, seed=0, K=20, nself=2, tau=3, npz=None, ext=None, we=None, kick=None, fan=None, ninh=0, Gi=0., ityp=13, selfoff=1.1, win=None, drv=None):
    """J [G]：集まりごとの強さ ／ tau：ふつうの体の時定数の段（数か [G]）／ ext, we [G×3]：一枚から 1周に来る撃ちの平均・1発の重さ ／ ninh, Gi：集まりの中の抑えの体の数・1体に入る その総量（[G]。ityp 13 ＝ 一人で撃つ抑え・5 ＝ ふつうの抑え。全部の興奮の体へ 1本ずつ）。ext は その抑えだけに入る ／ selfoff：一人で撃つ型への押し（1.1 ＝ 網と同じ・0 ＝ 押さない）／ win（秒の組）：ext が来ている間だけ ／ drv [周 × 体]：網から録った入り ⇒ frac, 率（1歩ごと、[T×G]）"""
    d = np.load(npz or os.path.join(HERE, "../data/genten_elem_v11.npz")); g = np.random.default_rng(seed); J = np.asarray(J, float); G = len(J); Ke = K; K = K + ninh; n = G * K; f = lambda a: np.ascontiguousarray(a, np.float32)
    W1 = d["W1"].astype(float) / d["sd"].astype(float)[:, :, None]; B1 = d["B1"].astype(float) - np.einsum("ti,tij->tj", d["mu"].astype(float), W1)
    typ = np.repeat(np.broadcast_to(tau, G), K).astype(np.int32); typ[np.arange(n) % K < nself] = 12; typ[np.arange(n) % K >= Ke] = ityp
    m = np.maximum(1, np.round((fan or Ke // 2) * np.exp(g.normal(-.02, .2, n)))).astype(int); m[np.arange(n) % K >= Ke] = 0; r = np.repeat(np.arange(n), m); s = r // K * K + g.integers(0, Ke, len(r)); w = np.exp(g.normal(-.111, .47, len(r))) * (J[r // K] / m[r]); r = r * 3
    if ninh: e_ = np.flatnonzero(np.arange(n) % K < Ke); ri = np.repeat(e_, ninh); si = ri // K * K + Ke + np.tile(np.arange(ninh), len(e_)); s = np.r_[s, si]; r = np.r_[r, ri * 3 + 1]; w = np.r_[w, np.broadcast_to(Gi, G)[ri // K] / ninh * np.exp(g.normal(-.111, .47, len(ri)))]
    o = np.argsort(s, kind="stable")
    start = np.r_[0, np.cumsum(np.bincount(s, minlength=n))].astype(np.int64); T = int(sec * st); z = np.zeros((G, 3)); a = dict(typ=typ, off=f(g.normal(0, .08, n) + selfoff * d["self_type"][typ]))
    A = [start, r[o].astype(np.int32), f(w[o]), typ, a["off"], f(np.exp(-DT / d["tq"])[typ]), f(np.exp(-DT / d["tth"])[typ]), f(np.exp(-DT / d["tc"])[typ]), f(W1), f(B1), f(d["W2"]), f(d["B2"]), f(z if ext is None else ext), f(z if we is None else we), g.integers(1, 2**63, 4).astype(np.uint64),
         np.zeros((n, 3), np.float32), np.zeros((n, 7), np.float32), np.zeros(n, np.uint8), np.zeros((n, 3), np.float32), np.zeros(n, np.uint8)]
    fr, ct = np.zeros((T, G), np.float32), np.zeros((T, G), np.float32); A += [fr, ct, f(np.zeros(G) if kick is None else np.broadcast_to(kick, G))]
    L = lib(); L.window(C.c_int64(int(win[0] * st) if win else 0), C.c_int64(int(win[1] * st) if win else -1))
    dv = None if drv is None else f(drv); L.drive(None if dv is None else dv.ctypes.data_as(C.c_void_p))
    L.run(C.c_int64(G), C.c_int64(K), C.c_int64(T), *[x.ctypes.data_as(C.c_void_p) for x in A], C.c_int64(Ke if ninh else 0)); return fr, ct / Ke * st


def bouts(fr, hi=.20, lo=.10):
    """読みの筋を通し、集まりごとに [(始まり, 長さ（秒）, 終わったか)]"""
    M = muscle(); T, G = fr.shape; y = np.zeros(G); v = np.zeros(G); u = np.zeros(G); on = np.full(G, -1); out = [[] for _ in range(G)]; Y = np.zeros((T, G), np.float32)
    for t in range(T):
        y, v = M[0, 0] * y + M[0, 1] * v + M[0, 2] * u, M[1, 0] * y + M[1, 1] * v + M[1, 2] * u; u = fr[t]; Y[t] = y
        for i in np.flatnonzero((on < 0) & (y >= hi)): on[i] = t
        for i in np.flatnonzero((on >= 0) & (y < lo)): out[i].append((on[i] / st, (t - on[i]) / st, True)); on[i] = -1
    for i in np.flatnonzero(on >= 0): out[i].append((on[i] / st, (T - on[i]) / st, False))
    return out, Y


def table(J, fr, rt, sec, keys):
    """keys：行の名（集まりごと）。1分の回数・1回の長さ・終わらなかった割合・静かなときの率"""
    b, Y = bouts(fr); rows = []
    for k in dict.fromkeys(keys):
        i = [j for j, q in enumerate(keys) if q == k]; al = [x for j in i for x in b[j]]; L_ = [x[1] for x in al if x[2]]; hung = np.mean([any(not x[2] and x[1] > 10 for x in b[j]) for j in i])
        rows.append(dict(key=k, n=len(i), per_min=len(al) / len(i) / sec * 60, any=np.mean([len(b[j]) > 0 for j in i]), hung=hung, med=np.median(L_) if L_ else np.nan, p90=np.percentile(L_, 90) if L_ else np.nan, rate=rt[:, i].mean(), quiet=np.median(rt[:, i].mean(0)), first=np.median([b[j][0][0] if b[j] else np.nan for j in i]) if any(b[j] for j in i) else np.nan))
    return rows


def show(rows):
    print("   条件 ｜ 出た集まり ｜ 1分の回数 ｜ 1回の長さ 中央・9割（終わったものだけ）｜ 10秒を越えて付きっぱなしで終わり ｜ 平均の率")
    for r in rows: print(f"   {r['key']} ｜ {r['any']:.2f} ｜ {r['per_min']:.2f} ｜ {r['med']:.2f}・{r['p90']:.2f}秒 ｜ {r['hung']:.2f} ｜ {r['rate']:.2f}Hz")
