"""genten_net_fast — 写し genten_net_try を そのまま速く回す（CPU の試し用。1周と 40歩の1回りだけ C）。くじは元と同じ順に torch で引く ⇒ 同じ乱数なら 元と同じ答え
  対応している項目：なし・u1・u2・r0・r1・r2・tg（ほかの項目は 元の genten_net_try で）。確かめ：python3 genten_net_fast.py
"""
import ctypes as C, math, os, subprocess, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import genten_net_try as G
SO = os.path.join(os.environ.get("TMPDIR", "/tmp"), "genten_net_fast.so"); CS = os.path.join(HERE, "genten_net_fast.c")
PTR = "start degp recv bun snd w tag I cur trk rate yf amean mark spk pre50 srate pre_g ring fired own W1 B1 W2 B2 dq dth d0 offset tg is_err is_out exc quiet typ br bco bnear S0 Sum cnt fac acc moved nswap px py isp is_rep pv pvf pvm mkp ef jf eref iref".split()
FL = "target clip etaW etaP etaI smax prune pprune near S1x pos".split()


class Par(C.Structure):
    _fields_ = [(k, C.c_int64) for k in ("n", "N", "nx", "E", "lag_", "late", "round_", "va", "vb", "pa", "pb", "fp", "fi", "fn", "ti")] + [("learn", C.c_int)] + [(k, C.c_void_p) for k in PTR] + [(k, C.c_float) for k in FL]


def lib():
    if not os.path.exists(SO) or os.path.getmtime(SO) < os.path.getmtime(CS): subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-o", SO + str(os.getpid()), CS, "-lm"], check=True); os.replace(SO + str(os.getpid()), SO)
    return C.CDLL(SO)


def state(N):
    """網の姿（変わりうる物ぜんぶ）。同じ設定で作り直した網へ load で書き戻す"""
    f = lambda o: {k: v.clone() for k, v in vars(o).items() if torch.is_tensor(v)}
    return dict(net=f(N), el=f(N.el), gen=N.gen.get_state(), t=N.t, nstep=N.nstep)


def load(N, d):
    for o, q in ((N, d["net"]), (N.el, d["el"])):
        for k, v in q.items():
            t = getattr(o, k)
            if t.dim() == 0 or t.shape != v.shape: setattr(o, k, v.clone())
            else: t.copy_(v)
    N.gen.set_state(d["gen"]); N.t, N.nstep = d["t"], d["nstep"]


class Fast(G.Net):
    def __init__(s, cfg):
        super().__init__(cfg); assert s.on <= {"u1", "u2", "r0", "r1", "r2", "tg", "lf", "sp", "s1", "eq", "e1", "e1r", "e2", "e2n", "e2o", "e3", "e4"} and cfg["dev"] == "cpu" and cfg["errinh"] == "up"; s.lib = lib(); s.keep = {}; d = np.load(cfg["npz"]); el = s.el
        W1 = d["W1"].astype(np.float64) / d["sd"].astype(np.float64)[:, :, None]; B1 = d["B1"].astype(np.float64) - np.einsum("ti,tij->tj", d["mu"].astype(np.float64), W1); f = lambda a: np.ascontiguousarray(a, dtype=np.float32)
        snd = np.repeat(np.arange(s.N), s.deg.numpy()).astype(np.int32); o = dict(W1=f(W1), B1=f(B1), W2=f(d["W2"]), B2=f(d["B2"]), snd=snd, typ=s.typ.astype(np.int32), cur=el.cur, trk=el.trk, dq=el.dq, dth=el.dth, d0=el.d0, offset=el.offset, I=torch.zeros(s.n * 4)); p = s.p = Par(); s.o = o; s.p_snd = snd
        for k in PTR:
            v = o.get(k, None); v = getattr(s, k) if v is None else v; v = v.numpy() if torch.is_tensor(v) else v; assert v.flags["C_CONTIGUOUS"], k; s.keep[k] = v; setattr(p, k, v.ctypes.data)
        p.n, p.N, p.nx, p.E, p.lag_, p.late, p.round_ = s.n, s.N, s.nx, s.E, s.LAG, s.LATE, s.ROUND; p.va, p.vb = s.outs["声"] if cfg.get("outS", 1) == 2 else (0, 0); p.pa, p.pb = s.outs["声"] if cfg.get("outPos") else (0, 0); p.fp, p.fi, p.fn = int(cfg.get("nearP", 0)), int(cfg.get("inhB", 0)), int(cfg.get("nearF", 0)); p.ti = int(cfg.get("toI", 0))
        for k in FL: setattr(p, k, cfg["near"] if k == "near" else 1. if k == "S1x" else float(cfg.get("emPos", 0)) if k == "pos" else getattr(s, k))
        m = (s.E + s.ROUND - 1) // s.ROUND; s.t1, s.t2, s.t3 = np.zeros(m, np.float32), np.zeros(m, np.int32), np.zeros(m, np.uint8); s.q = lambda a: a.ctypes.data_as(C.c_void_p)

    def cycle(s, pin):
        u, x = torch.rand(s.n, generator=s.gen), torch.rand(s.nx, generator=s.gen); s.p.learn = int(bool(s.c["learn"])); s.lib.cycle(C.byref(s.p), C.c_int64(s.t), C.c_float(float(s.S2)), s.q(u.numpy()), s.q(x.numpy()), s.q(pin.numpy())); s.t += 1

    def sweep(s):
        if s.c.get("emR") == "X": s.old1 = getattr(s, "old1", []) + [float(s.S1)]; s.p.S1x = s.old1.pop(0) if len(s.old1) > int(s.c.get("emLag", 20) * 1000 / G.STEP) else 1.
        k = s.nstep % s.ROUND; rd = s.nstep // s.ROUND; Cn = (s.E + s.ROUND - 1) // s.ROUND; a, b = k * Cn, min(s.E, (k + 1) * Cn); m = b - a; ar = int(torch.randint(0, m, (1,), generator=s.gen)); q = torch.rand(m, generator=s.gen)
        s.lib.sweep(C.byref(s.p), C.c_int64(a), C.c_int64(b), C.c_float(1 + (float(s.S1) - 1) * float(s.c.get("outEta", 1))), C.c_int64(ar), s.q(q.numpy()), int(rd % s.NORM == 0), s.q(s.t1), s.q(s.t2), s.q(s.t3))
        if k == s.ROUND - 1:
            s.fac.fill_(1.); f = torch.where(s.homeo, (1 + s.kap * (1 - s.rate / s.tg)).clamp(min=.7), 1.)[:, None]; f = torch.where(s.quiet, (1 + s.kz * (1 - s.rate / s.tg)).clamp(min=.7), f[:, 0])[:, None]; o = s.Sum[:, :2].clone(); s.Sum[:, :2] = torch.minimum(torch.maximum(o * f, .25 * s.S0[:, :2]), s.sumx * s.S0[:, :2]); s.fac[:, :2] = torch.where(o > 0, s.Sum[:, :2] / o.clamp(min=1e-9), 1.)
            s.free_sum(rd)
            if rd % s.NORM == 0: s.fac[:, :2] = torch.where(s.acc[:, :2] > 0, s.Sum[:, :2] / s.acc[:, :2].clamp(min=1e-9), 1.); s.acc.zero_()


if __name__ == "__main__":
    import time
    torch.set_num_threads(1)
    for on in ((), ("u2",)):
        A, B = G.Net(G.small(seed=3, try_=on)), Fast(G.small(seed=3, try_=on)); g = np.random.default_rng(0); d = 0; ta = tb = 0
        for k in range(int(sys.argv[1]) if len(sys.argv) > 1 else 200):
            if k % 9 == 0: pin = torch.tensor(np.r_[2 + 58 * np.repeat(g.random(40) < .25, 5), 1 + 25 * (g.random(400) < .2)] * G.DT / 1000, dtype=torch.float32)
            t = time.time(); x = A.step(pin).clone(); ta += time.time() - t; t = time.time(); y = B.step(pin); tb += time.time() - t; d += int((x != y).sum())
            if d and k % 20 == 0: print("  歩", k, "まで 撃ちの違い", d)
        print(on, k + 1, "歩：撃ちの違い", d, "・重さの違い（最大）", float((A.w - B.w).abs().max()), "÷ 重さの最大", float(A.w.max()), "・相手の違い", int((A.recv != B.recv).sum()), f"・1歩 {ta / (k + 1) * 1000:.1f} ⇒ {tb / (k + 1) * 1000:.1f}ms")
