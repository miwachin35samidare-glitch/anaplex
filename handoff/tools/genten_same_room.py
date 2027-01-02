"""genten_same_room — 同じ1分間の暮らしを、時間のたった網へ もう一度 流して比べる（01-02。「形が替わった」が 網の書き換わりか、聞こえた物の違いかを 分ける。元の線の束も 同じ回しで見る）
  python3 genten_same_room.py [暮らす分 20] [乱数 1]     もとは room_big_案8_乱数_目人_核/net.pt（読むだけ）。書き先 ~/genten_out/same_{big|small}_乱数/（結果.txt・似かた.npz・後.pt・写し.pt）。もう一度回すと 暮らしは飛ばして 比べだけ。FRESH=1 で 始めから
  ① 暮らしの続きを回す。初めの1分の 目・耳・体の押しを そのまま書き留める ② その1分を 前の網（もう一度）・半ばの網・後の網（2回）・後の網に 前の線の束を戻した物 へ流す。学びは止めない・音と絵は両方
  読み方：0.77秒ずつに切り、奥の体の撃ちの数（√、その網の平均を引く）が「同じ時刻どうし」で「ほかの時刻」より どれだけ似るか。前の網どうしの2回（くじだけ違う）が 上の限り
  残った割合 ＝ 前と後の似かた ÷ √(前どうし × 後どうし)。1 なら 同じ場面に 同じ形で応える・0 なら すっかり別の形
  ⚠️ 流し直しでは 網が何を撃っても 世界は変わらない（前の網の1分のまま）。同じ音と絵を 2度見せるための形"""
import os, sys, time
A = sys.argv[1:] + [None] * 2; LIFE, SD = float(A[0] or 20), int(A[1] or 1); sys.argv = ["x", "0", str(SD)]
import numpy as np, torch
import genten_run_room as RR, genten_net_gpu as B, genten_net_try as G, genten_room as M, genten_avatar as AV, genten_body as BD
from concurrent.futures import ThreadPoolExecutor
from genten_keep_like import like
import genten_measure as MS
S, dev, st = RR.SMALL, RR.dev, RR.st; TAPE = int(float(os.environ.get("TAPE", 60)) * st); W = 72; YOUNG = False; FAKE = "FAKE" in os.environ
O = os.path.join(os.path.dirname(RR.O), f"same_{'small' if S else 'big'}_{SD}{'_散' if RR.SPREAD else ''}{'' if RR.ELEM == '11' else '_素' + RR.ELEM}"); os.makedirs(O, exist_ok=True); LOG = open(f"{O}/結果.txt", "a")
def P(*a, **k): x = " ".join(map(str, a)); print("\r" + x + " " * 12, flush=True); LOG.write(x + "\n"); LOG.flush()


class Lab:
    """網を組み、もとの網（room_…/net.pt）を old に持つ。live＝部屋で暮らす・replay＝書き留めた1分を流す"""
    NM = ["奥", "耳側", "目側"]
    def __init__(l):
        print("網を組んでいます（1〜3分）", flush=True)
        N = G.Net((G.small if S else G.full)(seed=SD, dev="cpu", **RR.FORM, **({} if S else dict(lean=1, dz=3.5)))); s = l.s = B.Big(N, dev, compile=not S, room=5); p0 = B.pins(N, np.random.default_rng(1)); [N.step(p0) for _ in range(8)]
        if not S: s.tune(os.path.join(os.path.dirname(RR.O), "big_下書き.json"), say=print); s.capture(learn=(True,), draw=(False, True))
        if not B.check(N, s, 3, P): sys.exit("⚠️ GPU の答えが写しと合いません。ここまでの字をそのまま貼ってください")
        s.put(N); e = next(e for e in N.ent if e["name"] == "目"); l.u, l.v = np.asarray(e["u"]), np.asarray(e["v"]); d = np.asarray(N.depth[:N.ns]) / s.c.get("dz", 1.); side = np.asarray(N.side[:N.ns]); rep = np.asarray(N.cls)[:N.ns] == G.REP; l.gp = [torch.as_tensor(np.flatnonzero(rep & m), device=s.dev) for m in (d > 11.5, (d <= 11.5) & (side == 0), (d <= 11.5) & (side == 1))]; l.names = list(N.names); l.typ, l.cls = np.asarray(N.typ).copy(), np.asarray(N.cls)[:N.n].copy(); l.allr = torch.cat(l.gp); l.cut = np.cumsum([0] + [len(g) for g in l.gp]); del N.w, N.tag, N.recv, N.bun, N.hin
        l.young = s.state() if YOUNG else None
        pt = f"{RR.O}/net.pt"; l.sec = 0.
        if os.path.exists(pt): z = torch.load(pt, weights_only=True); s.restore(z["net"]); l.sec = z["sec"]; del z
        P(f"  もとの網：{l.sec / 60:.1f}分 暮らした物" if l.sec else "  ⚠️ 暮らした網が無いので 始めから"); l.old = s.state(); l.world()
    def world(l):
        """部屋を 始めから（同じ乱数なので、どの試しも 同じ部屋から始まる）"""
        R = l.R = M.Room(SD + 10, hour=14.); R.next_v = R.g.uniform(10, 30); R.cloud, R.rain, R.wind = .2, 0., .2; R.goal = (.2, 0., .2); R.next_w = 1e9; s = l.s
        b = l.body = BD.Body(R, s.outs, s.n, l.u, l.v, s.c["ears"], seed=SD + 10, fake=FAKE); R.partner = AV.Partner(R, seed=SD + 10, voice=AV.Voice(url="http://127.0.0.1:1") if FAKE else None); b.core.th = 55. if S else 40.; l.oi = slice(b.a0, b.a0 + b.m); l.nx = b.sense()
    def step(l, ef, af, push):
        Hz = G.DT / 1000; s = l.s; s.push[l.oi] = torch.from_numpy(push).to(s.dev); return s.step(torch.cat([(2 + 58 * torch.from_numpy(af)) * Hz, (1 + 25 * torch.from_numpy(ef.astype(np.float32))) * Hz]).to(s.dev))
    def live(l, minutes, rec=0, mid=None, nm="暮らし"):
        """⇒ 書き留めた歩・その間の撃ち・出来事。mid(k) は 毎歩よぶ"""
        s, R, body = l.s, l.R, l.body; n = int(minutes * 60 * st); tape, tags, cut = [], [], Cut(l); ex = ThreadPoolExecutor(1); last = eh = None; t = time.time(); n0 = nl = len(R.log); acc = 0.; hot = 0; c0 = {k: int(v) for k, v in s.cntr.items()}; r0 = R.t
        for k in range(n):
            ef, af = l.nx; push = body.drive().astype(np.float32).copy(); fu = ex.submit(body.sense)
            if k < rec: eh = eh if ef is last else ef.astype(np.float16); last = ef; tape.append((eh, af.copy(), push))
            y = l.step(ef, af, push); cut.add(y) if k < rec else None; o = y[l.oi].cpu().numpy(); l.nx = fu.result(); body.act(o)
            if k < rec: tags += [(k, q[1], str(q[2][0]) if q[1] == "返し手" else str(q[2]) if q[1] == "Ana の声" else "") for q in R.log[nl:]]
            nl = len(R.log)
            if k % 8 == 0: acc += (float(y[l.gp[0]].mean()) * st - acc) * .1
            if k % 94 == 93:
                if int(s.cntr["bad"]): raise RuntimeError(f"線の番号が {int(s.cntr['bad'])}本 範囲の外へ出ました（計算が化けた印）。この回の数は使えません")
                bar(nm, k, n, t); hot = hot + 1 if acc > 40 or acc != acc else 0
                if hot >= 5: raise RuntimeError(f"奥の体が 5秒より長く {acc:.0f}Hz を越えたので止めました")
            if mid: mid(k, n)
        ex.shutdown(wait=True); c = {k: int(v) - c0[k] for k, v in s.cntr.items()}; from collections import Counter; q = Counter((x[1], int(x[0] >= r0 + minutes * 30)) for x in R.log[n0:]); P(f"  {minutes:g}分 暮らした。1歩 {(time.time() - t) / n * 1000:.1f}ms・海馬の取りこぼし {c['lost']:,}・付け替え {c['swap'] / 1e6:.1f}百万本・出来事（前半／後半）" + "・".join(f"{a} {q[a, 0]}／{q[a, 1]}" for a in sorted({a for a, _ in q}))); return tape, np.stack(cut.X) if cut.X else None, tags
    def replay(l, tape, nm):
        cut = Cut(l); t = time.time()
        for k, x in enumerate(tape):
            cut.add(l.step(*x))
            if k % 94 == 93: bar(nm, k, len(tape), t)
        return np.stack(cut.X)


class Cut:
    """0.77秒ごとの 体ごとの撃ちの数"""
    def __init__(c, l): c.a = l.allr; c.b = torch.zeros(len(c.a), device=l.s.dev); c.X = []; c.k = 0
    def add(c, y):
        c.b += y[c.a]; c.k += 1
        if c.k % W == 0: c.X.append(c.b.clamp(max=255).to(torch.uint8).cpu().numpy()); c.b.zero_()


def bar(nm, k, n, t): print(f"\r  {nm} {(k + 1) / st / 60:.1f}／{n / st / 60:.1f}分・1歩 {(time.time() - t) / (k + 1) * 1000:.0f}ms・この段 あと 約{(n - k) * (time.time() - t) / (k + 1) / 60:.0f}分   ", end="", flush=True)


def main():
    t0 = time.time(); P(f"== {time.strftime('%m-%d %H:%M')} 同じ1分を流し直す・{'小さい網' if S else '本番の大きさ'}・乱数 {SD}・暮らし {LIFE:g}分"); l = Lab(); s, old, sec, names = l.s, l.old, l.sec, l.names; fl, ft = f"{O}/後.pt", f"{O}/写し.pt"; X = {}
    if os.path.exists(fl) and os.path.exists(ft) and "FRESH" not in os.environ and torch.load(ft, weights_only=False)["sec"] == sec: z = torch.load(ft, weights_only=False); tape, half, X["前"], tags, LF = z["tape"], z["half"], z["X"], z["tags"], z["life"]; late = torch.load(fl, weights_only=True)["net"]; P(f"  前に暮らした {LF:g}分の続きを使う（暮らしは飛ばす）")
    else:
        LF = LIFE; H = []; tape, X["前"], tags = l.live(LIFE, TAPE, lambda k, n: H.append(s.state()) if k == n // 2 else None); half = H[0]; late = s.state()
        for f, z in ((fl, dict(net=late, sec=sec + LIFE * 60)), (ft, dict(tape=tape, half=half, X=X["前"], tags=tags, life=LIFE, sec=sec))): torch.save(z, f + "_"); os.replace(f + "_", f)
    P(f"  流し直す1分の中身：" + "・".join(f"{a} {sum(x[1] == a for x in tags)}回" for a in ("返し手", "Ana の声", "外でさえずり", "窓の小鳥がさえずる", "けんばん", "玉が鳴った") if any(x[1] == a for x in tags)) + f"（返し手の言葉 {' '.join(x[2] for x in tags if x[1] == '返し手')}）")
    f = lambda *q: [i for i, a in enumerate(names) if a in q]; side_ = f("表現 → 表現（近く）", "表現 → 表現（遠く）"); wheel = side_ + f("入口 → 抑え", "表現 → 抑え", "抑え(細) → 一枚", "抑え(樹) → 一枚"); up = f("入口 → 表現", "誤差（下）→ 表現（上）", "入口 → 誤差（実際）", "表現 → 誤差（実際）", "表現（上）→ 誤差（予測）"); assert len(side_) == 2 and len(wheel) == 6 and len(up) == 5
    JOB = [("前（もう一度）", old, ()), ("半ば", half, ()), ("後", late, ()), ("後（もう一度）", late, ()), ("後に 前の横（近く・遠く）", late, side_), ("後に 前の横と抑え", late, wheel), ("後に 前の縦（下から・予測）", late, up)]
    for i, (nm, z, q) in enumerate(JOB):
        s.restore(z)
        if q:
            h = torch.zeros(256, dtype=torch.bool, device=s.dev); h[list(q)] = True; h = h[s.bun.long()]
            for k in ("recv", "w", "tag"): a = getattr(s, k); a[:len(h)] = torch.where(h[:len(a)], old[k].to(s.dev)[:len(h)], a[:len(h)])
            del h
        X[nm] = l.replay(tape, f"流し直し {i + 1}／{len(JOB)}「{nm}」")
    np.savez_compressed(f"{O}/似かた.npz", names=list(X), X=np.stack([X[a] for a in X]), cut=l.cut[1:], tags=np.array([f"{a[0]}|{a[1]}|{a[2]}" for a in tags])); tell(X, l.cut, l.NM, LF); P(f"おわり {(time.time() - t0) / 60:.0f}分。書き先 {O}")


def hz(x): r = x.mean(0) / .768; return f"{r.mean():.2f}Hz（まん中 {np.median(r):.2f}・1Hz未満 {(r < 1).mean():.0%}）"


def tell(X, c, NM, life, say=P):
    g = np.random.default_rng(0); K = list(X); a1, a2, h, b1, b2 = K[:5]; say(f"■ 同じ1分に 同じ形で応えるか（残った割合［5〜95%］。1 ＝ 同じ・0 ＝ 別）")
    for j, nm in enumerate(NM):
        Y = {k: X[k][:, c[j]:c[j + 1]] for k in K}; AA = like(Y[a1], Y[a2]); BB = like(Y[b1], Y[b2]); AB = np.mean([like(Y[p], Y[q]) for p in (a1, a2) for q in (b1, b2)], 0); AH = np.mean([like(Y[p], Y[h]) for p in (a1, a2)], 0); n = len(AA); I = g.integers(0, n, (2000, n))
        def r(x, d): z = x[I].mean(1) / np.sqrt(np.maximum(d[0][I].mean(1) * d[1][I].mean(1), 1e-9)); return f"{x.mean() / np.sqrt(max(d[0].mean() * d[1].mean(), 1e-9)):.2f}［{np.percentile(z, 5):.2f}〜{np.percentile(z, 95):.2f}］"
        say(f"  {nm}（{c[j + 1] - c[j]:,}体）：{life / 2:g}分後 {r(AH, (AA, AA))}・{life:g}分後 {r(AB, (AA, BB))} ／ 似かたの元の数 前どうし {AA.mean():.3f}・後どうし {BB.mean():.3f}・前と後 {AB.mean():.3f} ／ 撃ち 前 {hz(Y[a1])}・後 {hz(Y[b1])}")
    for j, nm in enumerate(NM):
        a, b = ([X[k][:, c[j]:c[j + 1]] for k in q] for q in ((a1, a2), (b1, b2))); f, q = MS.form(a, b), MS.relation(MS.table(a), MS.table(b)); say(f"  物差し {nm}：応えの強さ {MS.strength(a):.2f} → {MS.strength(b):.2f}・形 {f[0]:+.2f}±{f[1]:.2f}・関係 {q[0]:+.2f}±{q[1]:.2f}（表のそろい {q[2]:.2f}・{q[3]:.2f}）")
    say("■ 後の網に 前の線の束を戻すと 前の形へ戻るか（前の網との似かた／後の網との似かた・撃ち）")
    for j, nm in enumerate(NM):
        Y = {k: X[k][:, c[j]:c[j + 1]] for k in K}; say(f"  {nm}：" + " ｜ ".join(f"{k} {np.mean([like(Y[k], Y[p]).mean() for p in (a1, a2) if p != k]):.3f}／{np.mean([like(Y[k], Y[p]).mean() for p in (b1, b2) if p != k]):.3f}・{Y[k].mean() / .768:.1f}Hz" for k in [a2] + K[3:4] + K[5:]))


if __name__ == "__main__":
    try: main()
    except RuntimeError as e: P("⚠️", str(e)[:1500]); sys.exit(1)
