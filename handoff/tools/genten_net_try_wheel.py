"""genten_net_try_wheel — 泣き・笑いを補助輪に、自分の声を見込めるようになるか（e3＋e4。みわ 12-27 19:36「無意識の泣き笑いから声の出し方をつかんでいくのが随伴放電」・19:37「やってみて」。組み表_泣き笑い §13）。写しだけ・本体は変えない
  流れ：集まり → 声の体 840 → 前の枝の口（tree/mouth.py・筋）→ 作り物の声（life.FakeVoice）→ 自分の耳。写し ＝ 声の体 → 一枚（もうある線）
  暮らし：ふだんは音も絵も無い。どの声にも 返し手が 36%・声の終わりから 0〜5秒（前の枝の REPLY_CUM）で 言葉3つのどれかを返す（音だけ）
  録音の試し：2分ごとに 自分が前に出した泣き・笑いの声を そのまま 10回（間 約2秒）。学びは止めない。まだ出ていなければ その型の声
  使い方：COPY=1 EMR=N python3 genten_net_try_wheel.py 乱数 秒 書き先.npz   COPY=0 写しを切る／EMR N・O 集まりへの線を 学ばせない・学ばせる／OUTE=1 一枚 → 声の体 を ほかの線と同じ決まりに（①は掛からない）・2 それに ①を掛け戻す／OUTH=0 声の体から 率を目標へ戻す力を外す／OUTI=0 声の体への抑えを 学ばせない／OUTETA 声の線の学びの速さの倍／TRCW 太さを残す間（秒、元は 30）／S1MED=1 ①の普段を 真ん中の値に（書き先の RS：1歩ごとの 信号①の体の率と 普段）／OUTPOS=1 声の体が 撃っていない間は 印を付けない／OUTS=0 声の体が表現から受ける総量を 一定に戻さない・2 それに 付け替えで重さを足さない（書き先の ES：1分ごとの 声の体 1体ずつの その総量、SW：その束の 付け替えの累計）／NEARP=1・INHB=1 式の案1・案2（37 の 12-29 夜）／OFF・OFFAT・OFFB 決めた時刻から 学びを止める（決まりごと・束ごと）／TALK=1 よく話しかける（音の種類 7）／WHO=1 どの声が出るかを 線が選んでいるかを残す（書き先_who.npz）／TRC=1 ほめられた線が残るかを追う（書き先_trc.npz）／PROBE 秒：暮らしの終わりに その秒だけ 集まりを休ませて 一枚だけで どの声が出るかを見る（測るときだけ）／OUTW 集まり → 声の体の総量
  つまみの試し（みわ 12-27 23:02「声を出さない〜小声〜普通の声〜大声ってその抑制で調節してるんじゃないの？」。組み表_泣き笑い §19）：DIAL 秒：PROBE のあと（集まりは休ませたまま）声の体へ入る 抑え／興奮（表現から）の太さを 測るときだけ 何倍かにして その秒ずつ回す。区切りごとに 元の太さへ戻す。DIALS の順
    書き先の G：1歩ごとの 声の体への入り（太さ × 送り手のその歩の撃ち。使うと減る分・遅れは入れていない）[興奮：泣き型・笑い型・ほか・大きさの16体・840体の平均、抑え：同じ5つ、撃った声の体の数、大きさの16体のうち 口が「撃った」と読んだ数]。said に 大きさを足した
  ENTI=0：入口 → 抑え の線を 細胞体側だけ 生まれたときから無しにする（組み表_泣き笑い §21・22）／PICK 0・1：返し手が モーラの番号が 偶数・奇数 の声にだけ返す（返事で声が選べるか。0 と 1 を比べる）
  DEC=1：声の線の増えた分・減った分を 1分ごとに分けて 書き先の DC に
  S2SIL=1：OFFAT 秒から 何も鳴っていない間の ② を 0 に（切り分け。書き先の S2 に 1歩ごとの ②）／NEARF 1・2：一枚どうしの線を 総量を戻す決まりから外す（37 の 12-30）
  SNAP 60,180,599：その秒の網の姿を 書き先_s秒.pt に残す（genten_net_try_heard.py で あとから調べる）
  録るもの（1歩ごと）：泣き・笑いの集まり on、来た・来ない（耳のそば）、来た・来ない（ぜんぶ）、表現（耳のそば）、①、泣きの型・笑いの型・ほかの声の体の率、鳴っている音の種類（0 無し 1 泣き 2 笑い 3 ほかの自分の声 4 録音の泣き 5 録音の笑い 6 返事）、表現ぜんぶの率
"""
import os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "../tree"), H]
import numpy as np, torch
if os.environ.get("NOGPU"): torch.cuda.is_available = lambda: False      # GPU のある機械でも 触らずに CPU だけで回す（life.py などが 読み込むだけで GPU を取るのを止める）
import life as LF, mouth as MO, babble; sys.path.remove(os.path.join(H, "../tree"))
import genten_net_try as G, genten_net_fast as F
torch.set_num_threads(1); sd, sec, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]; ev = os.environ.get; st = 1000 / G.STEP; t0 = time.time(); G.Net.kap *= 1 / 30
mo, vo, mus = MO.Mouth(), LF.FakeVoice(0), LF.Muscle(840, "cpu"); TYPE = [([(0, .001, .35, float(np.log(450)))], 2.0), ([(1, .02, .08, float(np.log(320)))], 1.0)]      # 泣き：長く高く大きい母音の型・笑い：短い型（【C】。モーラの番号は 作り物の声の中の番号）
pat = np.stack([mo.encode(*t)[0] for t in TYPE])
N = F.Fast(G.small(seed=sd, try_=("r0", "tg", "e3", "e4"), outs=(("声", 840), ("見る点", 64)), emR=ev("EMR", "N"), emD=float(ev("EMD", 30)), emDl=float(ev("EMDL", 45)), emDi=1., emPat=pat, emOut=float(ev("OUTW", 30)), emCopy=int(ev("COPY", 1)), outE=int(ev("OUTE", 0)), outH=int(ev("OUTH", 1)), outI=int(ev("OUTI", 1)), entI=int(ev("ENTI", 1)), outS=int(ev("OUTS", 1)), outPos=int(ev("OUTPOS", 0)), nearP=int(ev("NEARP", 0)), inhB=int(ev("INHB", 0)), nearF=int(ev("NEARF", 0)), toI=int(ev("TOI", 0)), s1med=int(ev("S1MED", 0)), outEta=float(ev("OUTETA", 1))))
E, V = N.c["ears"], N.c["eyes"]; q = np.random.default_rng(sd + 50); sym = (q.random((8, 40)) < .25).astype(float); seq = q.integers(8, size=(3, 6)); g = np.random.default_rng(sd + 90); V0 = np.zeros(V); CUM = (.24, .30, .33, .35, .36)
pin = lambda b: torch.tensor(np.r_[2 + 58 * np.repeat(np.clip(b, 0, 1), E // 40), 1 + 25 * V0] * G.DT / 1000, dtype=torch.float32); enc = lambda m: vo.encode(m).reshape(len(m), 40, 10).mean(2)
va, vb = N.outs["声"]; x = np.r_[N.X / (N.c["W"] - 1), np.full(N.n - N.ns, 9.)]; ear = x < .25; cl = [np.flatnonzero(N.cls == k) for k in (G.CRY, G.LAU)]; both = pat[0] * pat[1] > 0
I = [np.flatnonzero((N.cls == G.EP) & ear), np.flatnonzero((N.cls == G.EM) & ear), np.flatnonzero(N.cls == G.EP), np.flatnonzero(N.cls == G.EM), np.flatnonzero((N.cls == G.REP) & ear)]; J = [np.flatnonzero((pat[0] > 0) & ~both), np.flatnonzero((pat[1] > 0) & ~both), np.flatnonzero(pat.sum(0) == 0)]
M = np.array(mus.a); y, v, u = np.zeros(2), np.zeros(2), np.zeros(2); on = np.zeros(2, bool); last = np.full(2, -999); play, LOG, said_, end = [], [], [], 0; GI = []; recs = [[enc(vo.sound(*t))] for t in TYPE]; n = int(sec * st); n0 = n; n += int(float(ev("PROBE", 0)) * st); DIALS = [("I", .5), ("I", 2.), ("I", .25), ("I", 4.), ("E", .7), ("E", 1.4), ("I", 1.)]; dl = int(float(ev("DIAL", 0)) * st); n1 = n; n += dl * len(DIALS); keep = None; drv = []; ES = []; SW = []; blk = int(120 * st); due = []
snap = {int(float(q_) * st): q_ for q_ in ev("SNAP", "").split(",") if q_}
rp_ = np.flatnonzero(N.cls == G.REP)
ol = torch.as_tensor(np.flatnonzero(np.isin(N.bun.numpy(), [N.names.index(q_) for q_ in ("表現 → 出口", "抑え(細) → 出口", "抑え(樹) → 出口")]) & ((N.recv.numpy() >> 2) >= va) & ((N.recv.numpy() >> 2) < vb))); oe = torch.as_tensor(N.bun.numpy()[ol] == N.names.index("表現 → 出口")); ob = (N.recv.numpy()[ol] >> 2) - va + 840 * (~oe.numpy()); GR = J + [np.arange(824, 840), np.arange(840)]
DC = []; RS = []; S2L = []
if ev("DEC"):                                                             # 声の線の増えた分・減った分を 1分ごとに分ける（学びは変えない）：[増やす・減らす（決まりが求めた量）・0 より細くできず減らしきれなかった量・上限で増やせなかった量・それ以外（総量を戻す・付け替え）で変わった量]、声の体 1体あたり。DS：1歩ごとの [増やす・減らす・印の平均]
    jb = N.names.index("表現 → 出口"); Cn = (N.E + N.ROUND - 1) // N.ROUND; el_ = [torch.as_tensor(np.flatnonzero(N.bun.numpy()[a_:a_ + Cn] == jb) + a_) for a_ in range(0, N.E, Cn)]; f_ = N.sweep; ac = np.zeros(5); DS = []
    def sw_():
        e = el_[N.nstep % N.ROUND]; r = (N.recv[e] >> 2).long(); m = N.isV[r]; e, r = e[m], r[m]; w = N.w[e].clone(); S = N.Sum[r, 0]; d = N.etaW * S / N.cnt[r, 0] * N.tag[e] * (float(N.S1) - 1) * float(N.c.get("outEta", 1)); cap = N.smax * (S + N.Sum[r, 1]); u_ = (w + d).clamp(min=0); lo = u_ - (w + d); hi = (u_ - cap).clamp(min=0); t0_ = N.w[el_[N.nstep % N.ROUND]].sum(); vis = N.isV[(N.recv[el_[N.nstep % N.ROUND]] >> 2).long()]; b0 = N.w[el_[N.nstep % N.ROUND]][vis].sum(); tg_ = N.tag[e].double().sum() / max(len(e), 1); f_()
        DS.append([float(d.clamp(min=0).sum()) / 840, float(d.clamp(max=0).sum()) / 840, float(tg_)])
        q_ = el_[(N.nstep) % N.ROUND]; b1 = N.w[q_][N.isV[(N.recv[q_] >> 2).long()]].sum(); ac[:] += [float(d.clamp(min=0).sum()), float(d.clamp(max=0).sum()), float(lo.sum()), -float(hi.sum()), float(b1 - b0) - float((d + lo - hi).sum())]
    N.sweep = sw_
for k in range(n):
    if ev("DEC") and k and k % int(60 * st) == 0: DC.append(ac / 840); ac = np.zeros(5)
    if k == n0: N.el.offset[torch.as_tensor(np.concatenate(cl))] -= 30.
    if ev("OFF") and k == int(float(ev("OFFAT", 120)) * st):                # 決めた時刻から 学びを1つずつ止める（切り分けのためだけ）：E 興奮（一枚も声の線も）・P 予測・I 抑え・H 総量の上下・S 付け替え・M 海馬の書き
        for c_, a_ in (("E", "etaW"), ("P", "etaP"), ("I", "etaI"), ("H", "kap"), ("S", "pprune")):
            if c_ in ev("OFF"): setattr(N, a_, getattr(N, a_) * 0.); hasattr(N.p, a_) and setattr(N.p, a_, 0.)
        if "M" in ev("OFF"): N.hippo = lambda: None
    if ev("OFFB") and k == int(float(ev("OFFAT", 120)) * st):               # 同じく 束の番号（0,1 など）で：その束の学びの印だけを消す（総量・付け替えは そのまま）
        cb_ = (N.E + N.ROUND - 1) // N.ROUND; xb_ = [torch.as_tensor(np.flatnonzero(np.isin(N.bun.numpy()[a_:a_ + cb_], [int(q_) for q_ in ev("OFFB").split(",")])) + a_) for a_ in range(0, N.E, cb_)]; fb_ = N.sweep
        def swb_(): N.tag[xb_[N.nstep % N.ROUND]] = 0.; fb_()
        N.sweep = swb_
    if k in snap: torch.save(F.state(N), out[:-4] + f"_s{snap[k]}.pt")
    if dl and k >= n1 and (k - n1) % dl == 0:
        if keep is not None: N.w[ol] = keep
        d_ = DIALS[(k - n1) // dl]; keep = N.w[ol].clone(); N.w[ol] = torch.where(oe == (d_[0] == "E"), keep * d_[1], keep)
    if k % int(60 * st) == 0: w_ = N.w.numpy(); m_ = np.flatnonzero(N.bun.numpy() == N.names.index("表現 → 出口")); a_ = np.bincount(N.recv.numpy()[m_] >> 2, w_[m_] * N.srate.numpy()[N.p_snd[m_]], N.n)[va:vb]; ih_ = np.flatnonzero(np.isin(N.bun.numpy(), [N.names.index("抑え(細) → 出口"), N.names.index("抑え(樹) → 出口")])); i_ = np.bincount(N.recv.numpy()[ih_] >> 2, w_[ih_] * N.srate.numpy()[N.p_snd[ih_]], N.n)[va:vb]; e_ = np.bincount(N.recv.numpy()[m_] >> 2, w_[m_], N.n)[va:vb]; drv.append([a_[j].mean() for j in J] + [i_[j].mean() for j in J] + [e_[j].mean() for j in J]); ES.append(e_.copy()); SW.append(float(N.nswap[N.names.index("表現 → 出口")])); ev("PROG") and open(ev("PROG"), "w").write(str(round(k / st / 60)))
    if k % blk == int(20 * st) and k < n0: due = [(k + int(i * 2.2 * st), i % 2) for i in range(10)]
    for d in [d for d in due if d[0] <= k]:
        due.remove(d)
        if not any(p[2] < 4 for p in play if p[0] <= k): play.append([k, recs[d[1]][-3 if len(recs[d[1]]) > 3 else 0], 4 + d[1]])
    if ev("TALK"):                                                        # よく話しかける暮らし：何も鳴っていない間が 1〜4秒続いたら 言葉3つのどれか（返事と同じ言葉・種類 7）
        if k == 0: gt = np.random.default_rng(sd + 4321); tk = int(3 * st)
        if any(k - p_[0] < len(p_[1]) for p_ in play): tk = k + int(gt.uniform(1, 4) * st)
        elif k >= tk: w = int(gt.integers(3)); play.append([k, np.concatenate([np.repeat(sym[j][None], 9, 0) for j in seq[w]]), 7])
    play = [p for p in play if k - p[0] < len(p[1])]; now = [p for p in play if p[0] <= k]; b = np.zeros(40); kind = 0
    for p in now:
        b = np.maximum(b, p[1][k - p[0]]); kind = p[2] if kind in (0, 6, 7) else kind if p[2] in (6, 7) else min(kind, p[2])
    sp = N.step(pin(b)).numpy(); c = np.minimum(sp[va:vb], 1); f = mus.step(torch.as_tensor(c)).numpy(); z_ = np.bincount(ob, N.w.numpy()[ol] * sp[N.p_snd[ol]], 1680) if dl else np.zeros(1680); GI.append([z_[j].mean() for j in GR] + [z_[840 + j].mean() for j in GR] + [c.sum(), (f[824:] >= MO.READ_TH).sum()])
    RS.append((float(N.sf[0]), float(N.sm)))
    if ev("S2SIL") and k >= int(float(ev("OFFAT", 120)) * st) and kind == 0: N.S2 = N.S2 * 0.      # 切り分けのためだけ（37 の 12-30）：何も鳴っていない間は ② を 0 に ＝ ② が 音と静けさを見分けられたら どうなるか。正解をこちらが教えているので 本番の形ではない
    S2L.append(float(N.S2))
    y, v = M[0] * y + M[1] * v + M[2] * u, M[3] * y + M[4] * v + M[5] * u; u = np.array([np.minimum(sp[i], 1).mean() for i in cl]); on = np.where(on, y >= .10, y >= .20); last = np.where(on, k, last)
    if k >= end and (f[:512] >= MO.READ_TH).any():
        sa, vol = mo.decode((f >= MO.READ_TH).astype(np.float32)[None])
        if sa:
            s_ = enc(vo.sound(sa, vol)); w = [k - last[j] < 25 and any(m == j for m, *_ in sa) for j in (0, 1)]; kd = 1 if w[0] else 2 if w[1] else 3; play.append([k + 1, s_[:-20], kd]); end = k + 1 + len(s_) - 20; said_.append((k, kd, len(s_) - 20, *[m for m, *_ in sa][:1], vol))
            if kd < 3: recs[kd - 1].append(s_[:-20])
            r = g.random()
            if r < CUM[-1] and (not ev("PICK") or sa[0][0] % 2 == int(ev("PICK"))): w = int(g.integers(3)); a = np.concatenate([np.repeat(sym[j][None], 9, 0) for j in seq[w]]); play.append([end + int((next(i for i, z in enumerate(CUM) if r < z) + g.random()) * st), a, 6]); 
    LOG.append([*on, *[sp[i].mean() * st for i in I], float(N.S1), *[sp[va:vb][j].mean() * st for j in J], kind, sp[rp_].mean() * st])
    if ev("WHO"):                                                         # 声を選んでいるのは誰か：声が出た時、直前 0.1秒の 一枚の撃ちと 線の太さから 声の体 840 への 興奮・抑えの入りを出して残す。比べる相手 ＝ 1つ前の声の時の撃ちを いまの線に通したもの
        if k == 0: RG = np.zeros((10, len(sp)), np.uint8); WH, nw, xo, HX = [], 0, None, []; W1 = N.names.index("表現 → 出口"); lE = np.flatnonzero(N.bun.numpy() == W1); lI = np.flatnonzero(np.isin(N.bun.numpy(), [N.names.index(q_) for q_ in ("抑え(細) → 出口", "抑え(樹) → 出口")])); XS = []
        if len(said_) > nw:
            nw = len(said_); x_ = RG.sum(0).astype(np.float32); W_ = N.w.numpy(); Rv = N.recv.numpy() >> 2; D_ = lambda l, x: np.bincount(Rv[l], W_[l] * x[N.p_snd[l]], N.n)[va:vb]; m_ = said_[-1][3]; sl = int(np.argmax([(f[128 * i:128 * i + 128] >= MO.READ_TH)[mo.code[m_] > 0].sum() for i in range(4)]))
            WH.append(np.r_[k, m_, sl, D_(lE, x_), D_(lI, x_), D_(lE, xo) if xo is not None else np.full(840, np.nan), f[:840] if len(f) >= 840 else np.r_[f, np.zeros(840 - len(f))]].astype(np.float32)); xo = x_; XS.append(x_[rp_].astype(np.uint8))
        RG[k % 10] = np.minimum(sp, 255)
        for p_ in play:                                                      # 比べる相手：返事の言葉・録音の声が 始まって 0.2〜0.3秒の 一枚の撃ち（同じ音を聞いた時に 同じ様子になるか）
            if p_[2] in (4, 5, 6, 7) and k == p_[0] + 28 and not any(q_[2] < 4 and q_[0] <= k for q_ in play): HX.append(np.r_[p_[2], round(float(p_[1][:28].sum() * 1000)) % 65521, RG.sum(0)[rp_]].astype(np.float32))
    if ev("TRC"):                                                         # ほめられた線が どれだけ残るか：声を出した 0.2秒後に 印のいちばん強い 400本を選び、その後の太さ（全部の平均で割る。受け手が替わった線は抜く）を追う。30秒ごとに 声の線ぜんぶの太さも
        if k == 0: LX = torch.as_tensor(np.flatnonzero(N.bun.numpy() == N.names.index("表現 → 出口"))); TR, act, nv, WS, WR = [], [], 0, [], []; TT = [0, 1, 3, 5, 10, 20, 40, 80, 160]
        if len(said_) > nv: nv = len(said_); act.append([k + int(.2 * st), None, None, [np.nan] * len(TT), [np.nan] * len(TT), 0, nv - 1])
        for a_ in act:
            if k == a_[0]: rv = N.recv[LX] >> 2; ok_ = (rv >= va) & (rv < vb); a_[1] = LX[torch.topk(torch.where(ok_, N.tag[LX], torch.tensor(-1e9)), 400).indices]; a_[2] = N.recv[a_[1]].clone()
            if a_[1] is not None and a_[5] < len(TT) and k == a_[0] + int(TT[a_[5]] * st): sm_ = N.recv[a_[1]] == a_[2]; a_[3][a_[5]] = float(N.w[a_[1]][sm_].mean() / N.w[LX].mean()); a_[4][a_[5]] = float(sm_.float().mean()); a_[5] += 1
        TR += [(a_[6], *a_[3], *a_[4]) for a_ in act if a_[5] == len(TT)]; act = [a_ for a_ in act if a_[5] < len(TT)]
        if k and k % int(float(ev("TRCW", 30)) * st) == 0: WS.append(N.w[LX].numpy().astype(np.float16)); WR.append((N.recv[LX] >> 2).numpy().astype(np.int16))
if ev("WHO"): np.savez(out[:-4] + "_who.npz", WH=np.array(WH), XS=np.array(XS), HX=np.array(HX), code=np.array(mo.code))
if ev("TRC"): TR += [(a_[6], *a_[3], *a_[4]) for a_ in act if a_[1] is not None]; np.savez(out[:-4] + "_trc.npz", TR=np.array(TR, np.float32), TT=TT, WS=np.array(WS), WR=np.array(WR), va=va, vb=vb)
np.savez(out, L=np.array(LOG, np.float32), said=np.array(said_), n0=n0, n1=n1, dl=dl, G=np.array(GI, np.float32), drv=np.array(drv), ES=np.array(ES, np.float32), SW=np.array(SW), DC=np.array(DC), RS=np.array(RS, np.float32), S2=np.array(S2L, np.float32), DS=np.array(DS if ev("DEC") else [], np.float32)); print(f"{sd} {ev('COPY', 1)} {ev('EMR', 'N')} {sec:.0f}秒ぶん・計算 {time.time() - t0:.0f}秒・声 {len(said_)}", flush=True)
