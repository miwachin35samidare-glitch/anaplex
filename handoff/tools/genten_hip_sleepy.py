"""genten_hip_sleepy — 何を基準に眠くなるか（組み表_本番の網 §4-3、12-25。CPU、撃ちの時刻を省いた計算。中身は genten_hip_sleepy.c）
  出来事 1つ ＝ 1秒 ＝ 10場面。言葉（決まった音の並び）を よく出るもの・まれなものを混ぜて次々に。一枚の代わりは「次の場面を見込む線」（差で学ぶ）1つ。眠りの効き目は入れていない（眠る時刻と、その時に覚えているかだけ）
  world：慣れる（言葉 60 のまま）・途中で新しい所（半ばで言葉も音も総替え）・ぼんやり（どの音も 8割同じ体）・くっきりへ（ぼんやりから 半ばで はっきり）
"""
import ctypes as ct, numpy as np, os, subprocess, sys, tempfile
R, K, L, NS = 4000, 200, 10, 40
def lib(so=None):
    H = os.path.dirname(os.path.abspath(__file__)); so = so or os.path.join(tempfile.gettempdir(), f"ghy_{os.getpid()}.so")
    if not os.path.exists(so): subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-o", so, os.path.join(H, "genten_hip_sleepy.c"), "-lm"], check=True)
    return ct.CDLL(so)
def world(kind, seed, EV, ov=.7, words=60):
    """P（場面ごとの撃った体）・word（出来事ごとの言葉の番号）・new（その言葉が初めてか）"""
    g = np.random.default_rng(seed); mk = lambda: np.array([g.permutation(R)[:K] for _ in range(NS)]); com = g.permutation(R)[:K]
    def vague(s): o = s.copy(); o[:, :int(.8 * K)] = com[:int(.8 * K)]; return np.array([np.unique(np.r_[x, g.permutation(R)])[:0] if False else _fix(x, g) for x in o])
    def _fix(x, g):
        u = list(dict.fromkeys(x.tolist())); s = set(u)
        while len(u) < K:
            j = int(g.integers(R))
            if j not in s: s.add(j); u.append(j)
        return np.array(u)
    A, B = mk(), mk(); VA = vague(A); W = [g.integers(NS, size=(words, L)) for _ in range(2)]; z = 1 / (1 + np.arange(words)); z /= z.sum(); P = np.zeros((EV * L, K), np.int32); wd = np.zeros(EV, int); seen = set(); new = np.zeros(EV, bool); ks = int(ov * K)
    for e in range(EV):
        late = e >= EV // 2; q = 1 if kind == "途中で新しい所" and late else 0; sy = B if q else (VA if kind == "ぼんやり" or (kind == "くっきりへ" and not late) else A)
        w = int(g.choice(words, p=z)); wd[e] = w + 1000 * q; new[e] = wd[e] not in seen; seen.add(wd[e])
        for t in range(L):
            x = sy[W[q][w, t]][g.permutation(K)[:ks]]; m = np.zeros(R, bool); m[x] = True; r = np.flatnonzero(~m); P[e * L + t] = np.r_[x, r[g.permutation(len(r))[:K - ks]]]
    return P, wd, new
def cortex(l, P, eta=.5): e = np.zeros(len(P), "f"); C = P.ctypes.data_as(ct.POINTER(ct.c_int)); l.cortex(ct.c_int(R), ct.c_int(K), ct.c_int(len(P)), C, ct.c_float(eta), None, e.ctypes.data_as(ct.POINTER(ct.c_float))); return e.reshape(-1, L).mean(1) / 1.
def hip(l, seed, P, g, slp, H=2800, kh=28):
    EV = len(g); g = np.asarray(g, "f"); s = np.asarray(slp, np.uint8); mv, rec = np.zeros(EV, "f"), np.full(EV, np.nan, "f"); f = lambda a, t: a.ctypes.data_as(ct.POINTER(t)); i = ct.c_int
    l.hip(i(seed), i(R), i(K), i(H), i(kh), i(1000), i(1000), i(420), i(L), i(EV), f(P, i), f(g, ct.c_float), f(s, ct.c_uint8), f(mv, ct.c_float), f(rec, ct.c_float)); return mv, rec
def naps(F, th):
    """たまる量 F（出来事ごと）が th に届いたら眠る ⇒ 眠る印"""
    s = np.zeros(len(F), bool); a = 0.
    for i, x in enumerate(F):
        a += x
        if a >= th: s[i] = True; a = 0.
    return s
# ---- 一枚が覚えていくと仮定した 外れ（出来事ごと）。何も見込めなければ 1・覚えきっても FL（7割共通なら 残り3割は毎回ちがう ⇒ 0.6）
FL, VAGUE = .6, .71                                                          # VAGUE：ぼんやりの並びで cortex() が 150秒以内に落ち着いた値
def surprise(kind, wd, n0):
    EV = len(wd); c = {}; e = np.zeros(EV)
    for i, w in enumerate(wd):
        if kind == "ぼんやり" or (kind == "くっきりへ" and i < EV // 2): e[i] = VAGUE; continue
        n = c.get(w, 0); e[i] = 1 - n / (n + n0) * (1 - FL); c[w] = n + 1
    return e
def words(kind, seed, EV, n=60): g = np.random.default_rng(seed); z = 1 / (1 + np.arange(n)); z /= z.sum(); w = g.choice(n, size=EV, p=z); return w + 1000 * ((np.arange(EV) >= EV // 2) & (kind == "途中で新しい所"))
def gate(rule, e, th=.8):
    """書く強さ（1 ＝ 2割書く）"""
    if rule == "普段との比":
        u = np.zeros(len(e)); m = e[0]
        for i, x in enumerate(e): u[i] = x / m; m += (1 - np.exp(-.5)) * (x - m)
        return u
    return {"いつも": np.ones(len(e)), "外れそのまま": e, "敷居": np.clip((e - th) / (1 - th), 0, 1), "敷居を越えたら全力": (e > th).astype(float)}[rule]
