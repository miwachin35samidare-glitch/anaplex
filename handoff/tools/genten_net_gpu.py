"""genten_net_gpu — 写し genten_net_try を GPU で回す形（計画の段3「器」。12-31【み】14:36「いいけど」）。式は写しと同じで、書き方だけ違う。答えは check() で写しと照らす
  組み立ては CPU の写し（G.Net）に任せ、線と体の値だけを GPU へ移す。1周ぶんを 決まった大きさの箱で書き、torch.compile で核にまとめ、1歩を丸ごとグラフに撮る
  前に測って分かったこと（組み表_原点の形_案 §9-2 の 5）を守る：累積和は コンパイルの外（大きさを固定したコンパイルの中では 64,000個から狂う）・足し込みは 1つの核で1回・素子は fused
  対応：r0・tg・lf・s1・sp・eq・gz（視線の核） ／ nearP 3・toI 0〜2・entI（案7・案8）。ほか（泣き笑い・海馬の差の書き方 など）は まだ
  受け手の番号に 印の選び方も詰める：recv ＝ 体 × 8 ＋ 符（符 & 3 ＝ 足し込む口、符 ＝ 印の表 M の列）。表現の体が一枚から受ける線は 空いている口3 に足す ⇒「一枚からの入り」と「下からの入り」が 1回の足し込みで分かれる
  箱からあふれた送り手は 次の周へ回す（海馬の書き込みの箱だけは 捨てて数える）。くじは 箱 U・UX・Q・A に入れてから使う ⇒ 確かめでは CPU と同じくじを入れる
"""
import math, os, sys, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import genten_net_try as G, genten_elem as GE
DT, CYC, STEP = G.DT, G.CYC, G.STEP


_G = [None]


def the_guard():
    import genten_guard
    if _G[0] is None: _G[0] = genten_guard.Guard()
    return _G[0]


class Big:
    def __init__(s, N, dev="cuda", compile=True, room=1.25):
        c = s.c = N.c; assert s_ok(N), "まだ対応していない項目"; s.dev = dev = torch.device(dev); s.n, s.N, s.nx, s.E, s.ns = N.n, N.N, N.nx, N.E, N.ns; n, NN, E = s.n, s.N, s.E
        for k in ("cls", "typ", "X", "Y", "depth", "side", "outs", "ents", "names", "lines", "BUNDLES"): setattr(s, k, getattr(N, k))
        d = lambda t: t.to(dev); f_ = lambda t: d(t).float().contiguous().clone()
        # ---- 線（終わりの1本 E は 空き ＝ 箱の余りの行き先）----
        isp = N.isp.numpy(); pt = np.array([b[4] for b in N.BUNDLES]); s.code = torch.as_tensor(np.array([(3 if q & 2 else 7) if q & 1 else 4 if q & 8 else p for q, p in zip(isp, pt)], np.int32)); L1 = lambda t, dt: torch.cat([t.to(dt), torch.zeros(1, dtype=dt)]).to(dev)
        s.recv, s.w, s.tag, s.bun = L1(s.pack(N), torch.int32), L1(N.w, torch.float32), L1(N.tag, torch.float32), L1(N.bun, torch.uint8); s.start, s.deg, s.degp = d(N.start), d(N.deg), d(N.degp); s.st2 = torch.cat([s.start[:-1] + s.degp, s.start[:-1]])
        s.br, s.bco, s.bnear = d(N.br).clone(), d(N.bco), d(N.bnear); s.bsw = torch.ones(len(N.BUNDLES), dtype=torch.bool, device=dev); s.bnew = f_(N.bnew).clone(); s.S0, s.Sum, s.cnt, s.fac, s.acc = (f_(getattr(N, k)) for k in ("S0", "Sum", "cnt", "fac", "acc")); s.px, s.py = f_(N.px), f_(N.py)
        hs = N.hs.numpy(); hid = N.hids.numpy(); s.hids = d(N.hids); s.hin = d(N.hin); s.h0, s.hl = d(torch.as_tensor(hs[hid])), d(torch.as_tensor(hs[hid + 1] - hs[hid])); s.hsd = d((torch.searchsorted(N.start, N.hin, right=True) - 1).int()); s.hco = d(N.bco[N.bun[N.hin].long()].to(torch.uint8))
        # ---- 体 ----
        s.el = GE.Elements(c["npz"], N.typ, dev, seed=c["seed"], compile=False, form="fused", layout="inter", seg=256 if n > 20000 else 64, ports=4); s.el.offset.copy_(N.el.offset)
        for k in ("rate", "yf", "amean", "tg", "srate", "pre_g", "pre50", "old50", "pvf", "pvm", "ef", "sf", "ss"): setattr(s, k, f_(getattr(N, k)))
        s.is_rep, s.is_err, s.is_out, s.exc, s.homeo, s.is_h = (d(getattr(N, k)) for k in ("is_rep", "is_err", "is_out", "exc", "homeo", "is_h")); s.core = d(N.core) if "gz" in N.on else None; s.jm = f_(N.jf[n:]); s.S1, s.S2 = f_(N.S1), f_(N.S2); s.sigid = [d(q) for q in N.sigid]; s.tis = {1: 0., 2: -1.}.get(c.get("toI", 0), 1.)
        z = lambda *k, dt=torch.float32: torch.zeros(*k, dtype=dt, device=dev); s.M = z(n * 8); s.ring = d(N.ring).clone(); s.spk = z(NN); s.I = z(n * 4); s.crr = z(2 * NN, dt=torch.bool); s.crl = z(NN, dt=torch.bool); s.own = z(n, dt=torch.bool); s.dl = z(n); s.pin = z(s.nx); s.push = z(n); s.t = N.t; s.nstep = N.nstep; s.tp = z(1, dt=torch.long); s.base = z(1, dt=torch.long)
        s.C = (E + N.ROUND - 1) // N.ROUND; s.U, s.UX, s.Q, s.A = z(CYC, n), z(CYC, s.nx), z(s.C), z(1, dt=torch.long); s.ar = torch.arange(s.C, device=dev); s.m = z(1, dt=torch.long)
        # ---- 箱の大きさ：ふだんの率での見込み × room ＋ 6σ ----
        r_ = np.full(NN, 15.); r_[:n] = np.where(np.isin(N.cls, (G.INS, G.IND, G.HS, G.HD, G.S1I, G.S2I, G.S3I)), 4.7, 3.3); r_[n:] = np.where(np.arange(s.nx) < c["ears"], 15., 6.); p = r_ * DT / 1000; dg, dp = N.deg.numpy().astype(float), N.degp.numpy().astype(float)
        s.bx = (p, dg, dp, hid); s.gr = {}; s.box(room); NN2 = 2 * NN; s.deg2 = torch.cat([s.deg - s.degp, s.degp]); s.l1, s.c1, s.l2, s.c2 = z(NN2, dt=s.deg.dtype), z(NN2, dt=torch.long), z(NN, dt=s.deg.dtype), z(NN, dt=torch.long); s.need = z(2, dt=torch.long); s.ci = z(1, dt=torch.long); s.h1, s.hc1, s.h2, s.hc2 = (z(len(hid), dt=torch.long) for _ in range(4)); s.hL = z(len(hid)); s.pick = {}; s.tm = None; s.duty = float(os.environ.get("ANAPLEX_DUTY", .85)); s.dt = 0.; s.guard = the_guard() if s.dev.type == "cuda" else None      # 画面を止めない守り（genten_guard）。GPU なら 必ず立つ。1歩・撮る・測る のどれも 1つずつ待って休む
        s.snd = torch.cat([torch.repeat_interleave(torch.arange(NN, dtype=torch.int32), N.deg.cpu().long()), torch.zeros(1, dtype=torch.int32)]).to(dev)      # 線ごとの送り手（付け替えても 送り手は動かない）
        s.cntr = {k: z(1, dt=torch.long) for k in ("lines", "late", "carry", "lost", "swap", "bad")}      # bad ＝ 範囲の外へ出た線の番号（01-02 14:57 に arkhe の GPU が ここの書き込みで落ちた。ふつうは 0）
        if compile:
            import torch._dynamo.config as dc                                    # 同じ形の核を 小さい網・本番の大きさの両方で作るので、作り直しの上限を上げる（越えると 黙って遅い形へ落ちる）
            for k_ in ("recompile_limit", "cache_size_limit"):
                if hasattr(dc, k_): setattr(dc, k_, 64)
        s.kernels(N, compile); s.marks(N)

    def box(s, room):
        """1周に届けられる線の数（箱）を決める。入りきらない送り手は 次の周へ回る。照らす時は広く、回す時は狭く（広いほど遅い）。グラフに撮る前に呼ぶ"""
        assert not s.gr, "箱は グラフに撮る前に決める"; p, dg, dp, hid = s.bx; nh = len(hid); bx = lambda q, a: int(min(a.sum(), (q * a).sum() * room + 6 * math.sqrt((q * a * a).sum()) + a.max() + 1024)); s.C1, s.C2 = bx(p, dg), bx(p, dp)
        mh = min(nh, int((4 * nh * .5 * STEP / 1000 + 24) * max(1, room / 1.25))); s.CH1, s.CH2 = int(mh * s.hl.float().mean()) + 1024, int(mh * dg[hid].mean()) + 1024; FR = (.09, .3, 1.) if s.n > 20000 else (.25, 1.); FD = (.05, .09, .16, .3, .55, 1.) if s.n > 20000 else (.25, 1.); s.sz = [[torch.arange(max(1024, int(k * f)) if f < 1 else k, device=s.dev) for f in F] for k, F in ((s.C1, FD), (s.C2, FR), (s.CH1, FR), (s.CH2, FR))]; s.KD = [16] * len(FD)      # 箱は 小さい順（届けるは 6通り）。周ごとに 届ける本数を先に数え、入る中で いちばん小さい箱で計算する（12-31 夜。毎周 大の箱を回して 5.6倍遅かった）

    def pack(s, N): return (N.recv >> 2) * 8 + s.code[N.bun.int()]

    def marks(s, N):
        """写しの印（受け手 × 口）と 一枚どうしの印を M の形に"""
        m = N.mark.view(s.n, 4); M = torch.zeros(s.n, 8); M[:, 0], M[:, 1], M[:, 2], M[:, 3], M[:, 4], M[:, 7] = m[:, 0], m[:, 1], m[:, 2], torch.where(N.is_rep, N.mkp, m[:, 3]), m[:, 0] * s.tis, m[:, 0]; s.M.copy_(M.reshape(-1))

    def kernels(s, N, comp):
        n, NN, E = s.n, s.N, s.E; T, clip, etaW, etaP, etaI, smax, prune, ppr, beta = N.target, N.clip, N.etaW, N.etaP, N.etaI, N.smax, N.prune, N.pprune, N.beta; DR, D30, D50 = (math.exp(-DT / x) for x in (2000, 30, 50)); k1 = 1000 / DT; tis = s.tis; dec = math.exp(-N.ROUND * STEP / 2000); lim = 2.5 * s.c["near"]; TC = (lambda f: torch.compile(f, dynamic=False)) if comp else (lambda f: f)

        def walk(lens, cs, st, jj, nb):
            """撃った送り手の線を 箱 jj に並べる ⇒ 線の番号（余りは E）・送り手・使っている席・入りきらなかった送り手・本数"""
            fit = cs <= jj.shape[0]; tot = torch.where(fit, cs, torch.zeros_like(cs)).max(); ok = jj < tot; q = torch.searchsorted(cs, jj, right=True).clamp(max=nb - 1); return st[q] + (jj - (cs[q] - lens[q])), q, ok, (lens > 0) & ~fit, tot

        # 足し込みの下書き KD 枚（前の網の版82・103c と同じ手。同じ所へ同時に足す渋滞を避ける）。torch は 線 ÷ 足す先 が 4以上の時だけ 自分で分けるので、小さい箱は渋滞したまま 1周 5.9ms かかった（12-31 19:29。12-23 の「小さい箱に分けると遅い」も同じ元とみられる）
        def deliver(lens, cs, st, jj, w, recv, tag, pre_g, M, learn: bool, KD: int):
            e, q, ok, cr, tot = walk(lens, cs, st, jj, 2 * NN); e = torch.where(ok, e, torch.full_like(e, E)); bad = ((e < 0) | (e > E)).sum(); e = e.clamp(0, E); r = recv[e].long(); I = torch.zeros(KD * n * 4, device=w.device).index_add(0, (jj & (KD - 1)) * (n * 4) + (r >> 3) * 4 + (r & 3), w[e] * ok).view(KD, n * 4).sum(0)
            return (I, e, cr, tot, tag[e] + pre_g[q % NN] * M[r] * ok, bad) if learn else (I, e, cr, tot, None, bad)

        def late(lens, cs, st, jj, recv, tag, d):
            e, q, ok, cr, tot = walk(lens, cs, st, jj, NN); e = torch.where(ok, e, torch.full_like(e, E)); return e, cr, tot, tag[e] + d[recv[e].long() >> 3] * ok

        def body(I, u, ux, pin, cur, trk, el, rep, err, isO, exc, tg, S2, rate, yf, amean, pvf, pvm, ef, jm, srate, pre50, learn: bool):
            J = I.view(n, 4); z = torch.zeros_like(J[:, 0]); pv, jf = torch.where(rep, J[:, 3], z), torch.where(rep, J[:, 0], z); inp = torch.stack([J[:, 0] + pv, J[:, 1], J[:, 2], torch.where(rep, z, J[:, 3])], 1); off, dq, dth, grp, d0, er2 = el
            cur, trk, own = GE._core_fused(inp.reshape(-1), u, cur, trk, off, dq, dth, grp, True, d0, er2); new = torch.cat([own, ux < pin])
            if not learn: return cur, trk, new
            sp = own.float() * k1; rate = rate * DR + (1 - DR) * sp; yf = yf * D30 + (1 - D30) * sp; a = trk[:, 0]; amean = amean * DR + (1 - DR) * a; rt = (rate / tg).clamp(max=1); own_ = (yf / rate.clamp(min=.3)).clamp(max=clip)
            rel = torch.where(err, (a / amean.clamp(min=1e-4)).clamp(max=clip) - 1, (own_ - 1) * rt); m0 = rel * torch.where(isO, torch.ones_like(S2), S2); v = rate / tg - 1; v = torch.where(err, v.clamp(min=0), v)
            pvf = pvf * D30 + (1 - D30) * pv; pvm = pvm * DR + (1 - DR) * pv; ef = ef * D30 + (1 - D30) * jf; jm = jm * DR + (1 - DR) * jf; mk = ((ef / jm.clamp(min=1e-6)).clamp(max=clip) - (pvf / pvm.clamp(min=1e-6)).clamp(max=clip)) * rt * S2
            M = torch.stack([m0, v, v, torch.where(rep, mk, z), m0 * tis, z, z, m0], 1).reshape(-1); nf = new.float(); srate = srate * DR + (1 - DR) * k1 * nf; pg = torch.where(exc, T / srate.clamp(min=.5), torch.ones_like(srate)); pre50 = pre50 * D50 + (1 - D50) * nf
            return cur, trk, new, rate, yf, amean, pvf, pvm, ef, jm, srate, pg, pre50, M, torch.where(err, trk[:, 0] - trk[:, 6], z) * S2

        def hin(lens, cs, st, jj, hin_, hsd, hco, hids, w, old, pre50, L, Sum):
            nh = lens.shape[0]; q, h, ok, cr, tot = walk(lens, cs, st, jj, nh); q = torch.where(ok, q, torch.zeros_like(q)); e = hin_[q]; co = hco[q].long(); sd = hsd[q].long(); x = torch.where(co == 1, old[sd], pre50[sd]) * ok; K = h * 2 + co; t = torch.zeros(nh * 2, device=w.device).index_add(0, K, x)[K]
            new = x / t.clamp(min=1e-6) * Sum.view(-1)[hids[h] * 5 + co]; return torch.where(ok, e, torch.full_like(e, E)), torch.where(ok & (t > 1e-6), w[e] + L[h] * (new - w[e]), torch.where(ok, w[e], torch.zeros_like(x))), cr

        hk = s.hk = N.hk
        def hout(lens, cs, st, jj, recv, w, L, Sum, rep, yf, rate):
            e, h, ok, cr, tot = walk(lens, cs, st, jj, lens.shape[0]); e = torch.where(ok, e, torch.full_like(e, E)); r = recv[e].long() >> 3; k = ok & rep[r]; S = Sum[r]; on = (smax * S.sum(1) - S[:, 2:].sum(1) * smax) * hk; return e, w[e] + torch.where(k, L[h] * (on * (yf[r] > rate[r].clamp(min=1.)) - w[e]), torch.zeros_like(on)), cr

        def sweep(base, ar, m, A, Q, bun, recv, w, tag, snd, br, bco, bnear, bsw, bnew, Sum, cnt, S0, fac, px, py, S1, acc: bool):
            ok = ar < m; e = torch.where(ok, base + ar, torch.full_like(ar, E)); b = bun[e].long(); r8 = recv[e]; r = r8.long() >> 3; ru, co = br[b], bco[b]; x = r * 5 + co; w0, t = w[e], tag[e]; Sv, cv, S0v = Sum.view(-1), cnt.view(-1), S0.view(-1); S, k = Sv[x], cv[x]; z = torch.zeros_like(w0)
            dE = etaW * S / k * t; dw = torch.where(ru == 0, dE, torch.where(ru == 1, etaP * t / cv[r * 5 + 4], torch.where(ru == 2, etaI * t / k, torch.where(ru == 3, dE * (S1 - 1), z)))); cap = torch.where(ru == 2, 1200 / k, torch.where(ru == 1, torch.full_like(z, 1e9), smax * (Sv[r * 5] + Sv[r * 5 + 1])))
            nw = torch.minimum((w0 + dw).clamp(min=0), torch.maximum(cap, w0 * (ru >= 4))) * torch.where((ru == 0) | (ru >= 3), fac.view(-1)[x], torch.ones_like(z)); t = torch.where(ru == 3, t * dec, z); j = torch.remainder(A - ar, m)
            weak = (nw < prune * (S0v[x] / k) * (S / S0v[x].clamp(min=1e-9))) & (ru < 4) & bsw[b]; q = Q < ppr; sd = snd[e].long(); rj = r[j]; near = ~bnear[b] | (((px[sd] - px[rj]).abs() <= lim) & ((py[sd] - py[rj]).abs() <= lim)); g = weak & near & (sd != rj) & ok; sw = g & g[j] & (b == b[j]) & (q | q[j]) & (j != ar)
            r8n = torch.where(sw, r8[j], r8); xn = (r8n.long() >> 3) * 5 + co; nw = torch.where(sw, bnew[b] * Sv[xn] / cv[xn], nw) * ok; t = torch.where(sw, z, t) * ok; out = (e, r8n * ok, nw, t, sw.sum()); return (*out, torch.zeros(n * 5, device=w.device).index_add(0, xn, nw)) if acc else out

        s.k_del, s.k_late, s.k_body, s.k_hin, s.k_hout, s.k_sw = (TC(f) for f in (deliver, late, body, hin, hout, sweep)); s.kap, s.sumx, s.ROUND, s.NORM, s.LAG, s.LATE, s.beta, s.clip = N.kap, N.sumx, N.ROUND, N.NORM, N.LAG, N.LATE, beta, clip

    # ---- 1周 ----
    def at(s, back): return s.ring.index_select(0, torch.remainder(s.tp - back, 64))[0]

    # 1歩 ＝ pre → 10周（fire → late）→ post → hipp → last。1つ1つを 箱の大きさごとに グラフに撮り、どれを回すかは 本数を読んでから選ぶ
    def prep(s, learn):
        """次の周に届ける線の本数（need）を数える。箱の大きさは これで選ぶ"""
        l = torch.where(torch.cat([s.at(1), s.at(s.LAG)]) | s.crr, s.deg2, 0); s.l1.copy_(l); s.c1.copy_(l.cumsum(0))
        if learn: l = torch.where(s.at(s.LATE) | s.crl, s.degp, 0); s.l2.copy_(l); s.c2.copy_(l.cumsum(0))
        s.need.copy_(torch.stack([s.c1[-1], s.c2[-1]]))

    def pre(s, learn, draw):
        if draw: s.U.uniform_(); s.UX.uniform_()
        s.spk.zero_(); s.ci.zero_(); s.prep(learn)

    def fire(s, learn, k):
        n = s.n; o = s.k_del(s.l1, s.c1, s.st2, s.sz[0][k], s.w, s.recv, s.tag, s.pre_g, s.M, learn, s.KD[k]); s.crr.copy_(o[2]); s.cntr["lines"] += o[3]; s.cntr["bad"] += o[5]; s.cntr["carry"] += o[2].sum()
        if learn: s.tag.index_put_((o[1],), o[4])
        el = (s.el.offset, s.el.dq, s.el.dth, s.el.groups, s.el.d0, s.el.err); I = o[0]; I.view(n, 4)[:, 0] += s.push; b = s.k_body(I, s.U.index_select(0, s.ci)[0], s.UX.index_select(0, s.ci)[0], s.pin, s.el.cur, s.el.trk, el, s.is_rep, s.is_err, s.is_out, s.exc, s.tg, s.S2, s.rate, s.yf, s.amean, s.pvf, s.pvm, s.ef, s.jm, s.srate, s.pre50, learn); s.el.cur.copy_(b[0]); s.el.trk.copy_(b[1]); new = b[2]
        if learn:
            for q, v in zip(("rate", "yf", "amean", "pvf", "pvm", "ef", "jm", "srate", "pre_g", "pre50", "M"), b[3:14]): getattr(s, q).copy_(v)
            s.dl.copy_(b[14])
        s.ring.index_copy_(0, torch.remainder(s.tp, 64), new[None]); s.spk += new; s.tp += 1; s.ci += 1
        if not learn: s.prep(False)

    def late(s, k):
        q = s.k_late(s.l2, s.c2, s.start[:-1], s.sz[1][k], s.recv, s.tag, s.dl); s.crl.copy_(q[1]); s.tag.index_put_((q[0],), q[3]); s.cntr["late"] += q[2]; s.cntr["carry"] += q[1].sum(); s.prep(True)

    def post(s, learn):
        r = torch.stack([s.spk[q].mean() for q in s.sigid]) * 1000 / STEP; kf = 1 - torch.exp(-STEP / s.tf); s.sf.add_(kf * (r - s.sf)); s.ss.add_((1 - math.exp(-STEP / 2000)) * (r - s.ss)); v = (s.sf / s.ss.clamp(min=.3)).clamp(max=s.clip); s.S1.copy_(v[0]); s.S2.copy_(v[1])
        if learn: f = s.spk[s.hids]; s.hL.copy_(((1 - torch.pow(1 - s.beta, f)) * s.S2).clamp(max=1)); s.h1.copy_(torch.where(f > 0, s.hl, 0)); s.h2.copy_(torch.where(f > 0, s.deg[s.hids], 0)); s.hc1.copy_(s.h1.cumsum(0)); s.hc2.copy_(s.h2.cumsum(0)); s.need.copy_(torch.stack([s.hc1[-1], s.hc2[-1]]))
        else: s.old50.copy_(torch.cat([s.pre50[None], s.old50[:-1]]))

    def hipp(s, k):
        a = s.k_hin(s.h1, s.hc1, s.h0, s.sz[2][k], s.hin, s.hsd, s.hco, s.hids, s.w, s.old50[4], s.pre50, s.hL, s.Sum); s.w.index_put_((a[0],), a[1])
        b = s.k_hout(s.h2, s.hc2, s.start[s.hids], s.sz[3][k], s.recv, s.w, s.hL, s.Sum, s.is_rep, s.yf, s.rate); s.w.index_put_((b[0],), b[1]); s.cntr["lost"] += a[2].sum() + b[2].sum()

    def last(s, acc, draw):
        if draw: s.Q.uniform_(); s.A.copy_((s.Q[:1].double() * 7919 % 1 * s.m).long())      # 組の相手を決める数：くじの1つ目から作る
        o = s.k_sw(s.base, s.ar, s.m, s.A, s.Q, s.bun, s.recv, s.w, s.tag, s.snd, s.br, s.bco, s.bnear, s.bsw, s.bnew, s.Sum, s.cnt, s.S0, s.fac, s.px, s.py, s.S1, acc); s.recv.index_put_((o[0],), o[1]); s.w.index_put_((o[0],), o[2]); s.tag.index_put_((o[0],), o[3]); s.cntr["swap"] += o[4]
        if acc: s.acc.view(-1).add_(o[5])
        s.old50.copy_(torch.cat([s.pre50[None], s.old50[:-1]]))

    def run(s, nm, *a):
        g = s.gr.get((nm, *a)); f = g.replay if g is not None else lambda: getattr(s, nm)(*a)
        if s.tm is None: return f()
        sy = s.guard.sync if s.guard else (lambda: None); sy(); t = time.perf_counter(); f(); sy(); v = s.tm.setdefault((nm, *a), [0., 0]); v[0] += time.perf_counter() - t; v[1] += 1

    def prof(s, f, steps):
        """部品ごとの時間（1つずつ終わりを待つので、合計は ふだんの1歩より長い）。f(i) ＝ 1歩"""
        s.tm = {}
        for i in range(steps):
            f(i)
            if s.guard: time.sleep(.003)
        r, s.tm = s.tm, None; J = dict(pre="数える", fire="届ける＋体", late="もう一度訪ねる", post="信号", hipp="海馬", last="重さへ移す・付け替え"); bx = dict(fire=0, late=1, hipp=2); o = {}
        for (nm, *a), (t, c) in r.items(): u = o.setdefault(nm, [0., []]); u[0] += t; u[1].append((f"{s.sz[bx[nm]][a[-1]].shape[0] / 1e4:.0f}万 " if nm in bx else "総量の回 " if nm == "last" and a[0] else "") + f"{t / c * 1000:.2f}ms×{c / steps:.2g}回")
        return f"{sum(u[0] for u in o.values()) / steps * 1000:.1f}ms ＝ " + "・".join(f"{J[k]} {u[0] / steps * 1000:.1f}（{'、'.join(sorted(u[1]))}）" for k, u in o.items())

    def tune(s, path=None, reps=20, say=print):
        """届ける箱ごとに 下書きの枚数を測って選ぶ（1 ＝ torch に任せる）。答えは同じで 速さだけ違う。一度測ったら path に残す"""
        import json; key = "/".join(str(j.shape[0]) for j in s.sz[0]); old = json.load(open(path)) if path and os.path.exists(path) else {}
        if key in old: s.KD = old[key]; say("  下書きの枚数（前に測った物）：" + "/".join(map(str, s.KD))); return
        sy = s.guard.sync if s.guard else (lambda: None); g = np.random.default_rng(0); d2 = s.deg2.cpu().numpy(); out = []
        for i, j in enumerate(s.sz[0]):
            o = g.permutation(len(d2)); m = np.cumsum(d2[o]) <= .75 * j.shape[0]; l = np.zeros_like(d2); l[o[m]] = d2[o[m]]; l = torch.as_tensor(l, device=s.dev); c = l.cumsum(0); T = {}      # 箱の 75% が埋まる数の送り手を くじで撃たせる
            for K in (1, 8, 16, 32, 64):
                f = lambda: s.k_del(l, c, s.st2, j, s.w, s.recv, s.tag, s.pre_g, s.M, True, K); D = s.guard.do if s.guard else lambda f: (f(), 0.)      # 1つずつ待って休む
                D(f); D(f); q = []
                for _ in range(reps): sy(); t = time.perf_counter(); D(lambda: (f(), sy(), q.append(time.perf_counter() - t)))
                T[K] = float(np.median(q)) * 1000
            s.KD[i] = min(T, key=T.get); out.append(f"{j.shape[0] / 1e4:.0f}万 " + " ".join(f"{K}枚 {t:.2f}" for K, t in T.items()))
        say("  下書きの枚数を測った（ms／周）：" + "・".join(out) + "　⇒ " + "/".join(map(str, s.KD)))
        if path: old[key] = s.KD; json.dump(old, open(path, "w"))

    def still(s, names=(), noswap=()):
        """試し：束の名前 names の学びを止める（重さは 総量を戻す分だけ動く・付け替えも無い）／ noswap の束は 付け替えだけ止める（重さは学ぶ）。撮ったグラフのまま効く。何も渡さなければ 元に戻す"""
        nm = [b[0] for b in s.BUNDLES]; assert all(k in nm for k in (*names, *noswap)); br = s.br.cpu() if not hasattr(s, "br0") else s.br0.clone(); s.br0 = br.clone(); sw = torch.ones(len(nm), dtype=torch.bool)
        for k in names: br[nm.index(k)] = 5
        for k in noswap: sw[nm.index(k)] = False
        s.br.copy_(br); s.bsw.copy_(sw)

    def silent(s, on=True, N=None):
        """試し：付け替えた **興奮の** 線を 太さ 0（黙った線）から始める（印は付くので 学べば太る）。抑えの線は そのまま。N（写し）にも 同じ物を入れると 照らせる"""
        v = torch.where(s.br == 1, .25, .5).to(s.bnew.dtype); k = (s.br == 0) | (s.br == 3); s.bnew.copy_(torch.where(k, torch.zeros_like(v), v) if on else v)
        if N is not None: N.bnew.copy_(s.bnew.cpu())
        return [b[0] for b, q in zip(s.BUNDLES, k.tolist()) if q]

    def fit(s, box, m):
        """m 本が入る いちばん小さい箱の番号（どれにも入らなければ 大。余りは次の周へ）"""
        k = next((i for i, j in enumerate(s.sz[box]) if m <= j.shape[0]), len(s.sz[box]) - 1); s.pick[box, k] = s.pick.get((box, k), 0) + 1; return k

    def read(s): return s.guard.wait(s.need.tolist) if s.guard else s.need.tolist()

    def step(s, pin, draw=True):
        """1歩。GPU なら 終わりを待ち、掛かった時間（s.dt 秒）に合わせて休む"""
        if s.guard is None or s.tm is not None: return s.step_(pin, draw)
        t = time.perf_counter(); y = s.step_(pin, draw); s.guard.sync(); s.dt = time.perf_counter() - t; time.sleep(max(.001, s.dt * (1 / s.duty - 1))); return y

    def step_(s, pin, draw=True):
        learn = bool(s.c["learn"]); k, rd = s.nstep % s.ROUND, s.nstep // s.ROUND; acc = learn and rd % s.NORM == 0
        if not hasattr(s, "tf"): s.tf = torch.tensor([427., 100., 100.], device=s.dev); s.tp.fill_(s.t)
        s.pin.copy_(torch.as_tensor(pin, dtype=torch.float32), non_blocking=False); s.base.fill_(k * s.C); s.m.fill_(min(s.C, s.E - k * s.C)); s.run("pre", learn, draw)
        for _ in range(CYC):
            a, b = s.read(); s.run("fire", learn, s.fit(0, a))
            if learn: s.run("late", s.fit(1, b))
        s.run("post", learn)
        if learn:
            a, b = s.read()
            if a or b: s.run("hipp", max(s.fit(2, a), s.fit(3, b)))      # 海馬が1つも撃たない歩は 飛ばす
            s.run("last", acc, draw)
            if k == s.ROUND - 1: s.end_round(rd)
        s.t += CYC; s.nstep += learn; return s.spk

    def capture(s, learn=(True, False), draw=(True,)):
        """部品ごと・箱の大きさごとに グラフに撮る。撮る間も網は進むので、撮る前の姿へ戻す"""
        keep = s.state(); t, ns = s.t, s.nstep; s.tf = torch.tensor([427., 100., 100.], device=s.dev); s.m.fill_(s.C); s.base.fill_(0); s.tp.fill_(s.t); K = range(len(s.sz[1]))
        keys = [("pre", l, d) for l in learn for d in draw] + [("fire", l, k) for l in learn for k in range(len(s.sz[0]))] + [("post", l) for l in learn] + ([("late", k) for k in K] + [("hipp", k) for k in K] + [("last", a, d) for a in (False, True) for d in draw] if True in learn else [])
        for nm, *a in keys:
            f = lambda: (s.ci.zero_(), getattr(s, nm)(*a)); st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(3): s.guard.do(f) if s.guard else f()
            torch.cuda.current_stream().wait_stream(st); g = torch.cuda.CUDAGraph()
            s.ci.zero_()
            with torch.cuda.graph(g): getattr(s, nm)(*a)
            s.gr[(nm, *a)] = g
            if s.guard: s.guard.do(lambda: None)
        s.restore(keep); s.t, s.nstep = t, ns; s.tp.fill_(s.t)

    TS = "recv w tag Sum fac acc rate yf amean pvf pvm ef jm srate pre_g pre50 old50 M ring sf ss S1 S2 crr crl".split()

    def state(s): return {**{k: getattr(s, k).cpu().clone() for k in s.TS}, "cur": s.el.cur.cpu().clone(), "trk": s.el.trk.cpu().clone(), "t": s.t, "nstep": s.nstep}

    def restore(s, d):
        for k in s.TS: getattr(s, k).copy_(d[k])
        s.el.cur.copy_(d["cur"]); s.el.trk.copy_(d["trk"]); s.t, s.nstep = d["t"], d["nstep"]; s.tp.fill_(s.t)

    def end_round(s, rd):
        """40歩で1回りの終わり（写しの sweep の終わりと同じ）"""
        f = torch.where(s.homeo, (1 + s.kap * (1 - s.rate / s.tg)).clamp(min=.7), 1.)[:, None]; o = s.Sum[:, :2].clone(); s.Sum[:, :2] = torch.minimum(torch.maximum(o * f, .25 * s.S0[:, :2]), s.sumx * s.S0[:, :2]); s.fac.fill_(1.); s.fac[:, :2] = torch.where(o > 0, s.Sum[:, :2] / o.clamp(min=1e-9), 1.)
        if rd % s.NORM == 0: s.fac[:, :2] = torch.where(s.acc[:, :2] > 0, s.Sum[:, :2] / s.acc[:, :2].clamp(min=1e-9), 1.); s.acc.zero_()

    def put(s, N):
        """写し N の いまの姿を そのまま入れる（確かめ用）"""
        c = lambda a, b: a.copy_(b.to(a.dtype)); c(s.recv[:-1], s.pack(N)); c(s.w[:-1], N.w); c(s.tag[:-1], N.tag)
        for k in ("Sum", "fac", "acc", "rate", "yf", "amean", "pvf", "pvm", "ef", "srate", "pre_g", "pre50", "old50", "sf", "ss", "S1", "S2", "ring"): c(getattr(s, k), getattr(N, k))
        c(s.jm, N.jf[s.n:]); c(s.el.cur, N.el.cur); c(s.el.trk, N.el.trk); s.crr.zero_(); s.crl.zero_(); s.t, s.nstep = N.t, N.nstep; s.tp.fill_(s.t); s.marks(N)

    def dice(s, N):
        """写しが 次の1歩で引くのと同じくじを 箱に入れる"""
        g = torch.Generator(); g.set_state(N.gen.get_state())
        for i in range(CYC): s.U[i].copy_(torch.rand(s.n, generator=g)); s.UX[i].copy_(torch.rand(s.nx, generator=g))
        if s.c["learn"]: m = min(s.C, s.E - (N.nstep % s.ROUND) * s.C); s.A.fill_(int(torch.randint(0, m, (1,), generator=g))); s.Q[:m].copy_(torch.rand(m, generator=g))


def s_ok(N): c = N.c; return N.on <= {"r0", "tg", "lf", "s1", "sp", "eq", "gz", "sd"} and c.get("nearP") == 3 and c["errinh"] == "up" and not any(c.get(k) for k in ("nearF", "inhB", "outE", "outPos", "s1med", "emR")) and c.get("outS", 1) == 1 and c.get("outH", 1) and c.get("outI", 1)


def pins(N, g): E_, V = N.c["ears"], N.c["eyes"]; return torch.tensor(np.r_[2 + 58 * np.repeat(g.random(40) < .25, E_ // 40), 1 + 25 * (g.random(V) < .2)] * DT / 1000, dtype=torch.float32)


def check(N, B, steps=50, say=print, seed=0, loose=False):
    """1歩ごとに 写しの姿とくじを入れてから 両方を1歩進め、撃ち・重さ・印・相手を照らす"""
    for v_ in B.cntr.values(): v_.zero_()
    g = np.random.default_rng(seed); bad = {}; pin = pins(N, g); ns = 0; flip = 0; calm = 0
    for i in range(steps):
        if i % 9 == 0: pin = pins(N, g)
        B.put(N); B.dice(N); y = B.step(pin, draw=False).cpu(); x = N.step(pin); ns += int(x.sum())
        D = dict(撃ち=(x != y).float().sum(), 重さ=((N.w - B.w[:-1].cpu()).abs() / N.w.clamp(min=.05)).max(), 印=((N.tag - B.tag[:-1].cpu()).abs() / N.tag.abs().clamp(min=1)).max(), 相手=(B.pack(N) != B.recv[:-1].cpu()).float().sum())
        for k, a, b in (("総量", N.Sum, B.Sum), ("総量の倍", N.fac, B.fac), ("総量の数え", N.acc, B.acc), ("率", N.rate, B.rate), ("一枚からの入り", N.pvf, B.pvf), ("下からの入り", N.ef, B.ef), ("信号", torch.stack([N.S1, N.S2]), torch.stack([B.S1, B.S2]))): D[k] = ((a - b.cpu()).abs() / a.abs().clamp(min=.05)).max()
        flip += int(D["撃ち"]); calm += int(D["撃ち"]) == 0
        if int(D["撃ち"]) == 0:                                            # 撃ちが1つでも違う歩は その先の値も違って当たり前 ⇒ 数えるだけにして、値は 撃ちが全部合った歩で比べる
            for k, v in D.items(): bad[k] = max(bad.get(k, 0.), float(v))
    c = {k: int(v) for k, v in B.cntr.items()}; ok = flip <= max(2, ns * .001) and calm > steps / 2 and bad["相手"] == 0 and bad["重さ"] < 1e-4 and (bad["印"] < 1e-3 or (loose and c["carry"] > 0)) and all(bad[k] < 1e-3 for k in ("総量", "総量の倍", "総量の数え", "率", "一枚からの入り", "下からの入り", "信号")) and (c["carry"] == 0 or loose) and c["lost"] == 0
    say(f"  {'○' if ok else '✗'} 写しと照らした {steps}歩：撃ちの違い {flip}／{ns:,}・いちばん大きい違い " + "・".join(f"{k} {v:.0e}" for k, v in bad.items() if k != "撃ち") + f" ／ 届けた線 {c['lines']:,}・もう一度訪ねた {c['late']:,}・付け替え {c['swap']:,}・箱あふれ {c['carry']}・海馬の取りこぼし {c['lost']}", flush=True); return ok
