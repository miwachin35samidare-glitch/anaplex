"""genten_run_big — 本番の大きさ（一枚 224×192 ＝ 43,008体・線 約1.2億本）の写しを GPU で回す（arkhe 用。計画の段3「器」。みわ 12-31 14:36「いいけど」）
  順：① 小さい網で GPU の答えが CPU の写しと合うかを照らす（合わなければ止まる）② 本番の大きさを組んで 1歩の時間と VRAM ③ 目と耳を一緒に使う暮らし（絵と名前）で 0・2・10分の姿
  使い方：python3 genten_run_big.py [分 10] [乱数 0]   GPU は 1歩ごとに終わりを待って休む（ANAPLEX_DUTY 既定 .85。0.5秒返らなければ 見張りが落とす）・遅くなったら／撃ちが跳ねたら 自分で止まる
    HIPK：海馬 → 表現 の1本の強さを 本数で割る基準（既定 20 ＝ 小さい網の本数。0 ＝ 12-31 16時の 崩れた形）
    TOI=0 で 案7・ONLY=speed で ②まで ／ 終わりの姿は ~/genten_out/big_○_乱数/net.pt に残し、分を増やして もう一度回すと 続きから（FRESH=1 なら 始めから）。2分の姿は net_2分.pt にも残す（genten_run_big_look の比べる相手）
    PIC：絵の粗さ（何点ぶんの模様か。既定 400 ＝ 小さい網と同じ。0 ＝ 目の点ごとに でたらめ ＝ 12-31 22時までの絵。本番では 1体の受ける範囲で ならされて 濃淡が 1/6 に消えていた【測】12-31 23:40）
    WHY=1：崩れの元さがし。① 見える絵で 始めから 4分 ② 崩れたら その2分の姿から（崩れなければ 前の絵の big_案8そろえ_0/net_2分.pt から）、一枚の横の線の学びを 1つずつ止めて 4分まで。続きからは 回さない
    見る：回している間は 画面に出る http://127.0.0.1:8770（VIEW=0 で切る）、終わったあとは 同じ場所の 見る.html（genten_film）。SEE="網.pt 網.pt …" なら 育てずに、残した網へ 聞かせて 見せて 撮るだけ
    CPU で通しだけ見る：SMALL=1 python3 genten_run_big.py 0.2
"""
import os, sys, time, json, resource, shutil
for k_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k_] = "4"      # CPU は 4本まで（numpy の行列の掛け算も）
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import genten_net_try as G, genten_net_gpu as B, genten_film
A = sys.argv[1:] + [None] * 2; MIN, sd = float(A[0] or 10), int(A[1] or 0); SMALL = "SMALL" in os.environ; TOI = int(os.environ.get("TOI", 1)); DUTY = float(os.environ.get("ANAPLEX_DUTY", ".85")); ROOM = float(os.environ.get("ROOM", 5)); dev = "cpu" if SMALL else "cuda"; st = 1000 / G.STEP; RP = 2 if SMALL else int(os.environ.get("RP", 5))
HIPK = int(os.environ.get("HIPK", 20)); PIC = int(os.environ.get("PIC", 400)); WHY = "WHY" in os.environ; O0 = os.path.join(os.path.expanduser("~"), "genten_out", f"{'small' if SMALL else 'big'}_{'案8' if TOI else '案7'}{'そろえ' if HIPK else ''}"); O = f"{O0}{f'_絵{PIC}' if PIC else ''}{'_元さがし' if WHY else ''}_{sd}"; os.makedirs(O, exist_ok=True); LOG = open(f"{O}/結果.txt", "a"); G.Net.kap *= 1 / 30; FORM = dict(try_=("r0", "tg", "lf", "s1"), nearP=3, toI=TOI, entI=0, hipK=HIPK); torch.set_num_threads(2 if SMALL else 4)
def P(*a, **k): x = " ".join(map(str, a)); print("\r" + x + " " * 20, flush=True); LOG.write(x + "\n"); LOG.flush()
GD = None if SMALL else B.the_guard()
if not SMALL:
    if not torch.cuda.is_available(): sys.exit("GPU が見えません")
    import torch._inductor.config as _ic; _ic.assert_indirect_indexing = False                    # RX 9070 XT で assert 入りの核が起動できない（版77 と同じ）
    f_, t_ = torch.cuda.mem_get_info(); P(f"GPU の空き {f_ / 2**30:.1f} / {t_ / 2**30:.1f}GiB")
    if f_ < 7 * 2**30: sys.exit("GPU の空きが 7GiB より少ないので始めません（ほかの物を閉じてから もう一度）")


class Hot(RuntimeError): pass


def use(t0, c0): return f"CPU 平均 {(time.process_time() - c0) / max(time.time() - t0, 1e-9):.1f}本ぶん（{os.cpu_count()}本のうち）・RAM いま {int(open('/proc/self/statm').read().split()[1]) * 4096 / 2**30:.1f}GiB・ここまでの山 {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f}GiB"


def main():
    T0, C0 = time.time(), time.process_time()
    P(f"== {time.strftime('%m-%d %H:%M')} {'崩れの元さがし・' if WHY else ''}{'小さい網（通しの確かめ）' if SMALL else '本番の大きさ'}・{'案8' if TOI else '案7'}{f"・海馬の戻りの合計をそろえる（基準 {HIPK}本）" if HIPK else ""}・左に耳と目／手前だけ分ける／奥を広く・乱数 {sd}")
    # ① 小さい網で照らす
    N = G.Net(G.small(seed=0, **FORM)); b = B.Big(N, dev, compile=not SMALL, room=5)
    if not SMALL: b.capture(learn=(True,), draw=(False,))
    ok = B.check(N, b, 42, P)
    if not ok: sys.exit("⚠️ GPU の答えが写しと合いません。ここまでの字をそのまま貼ってください")
    del N, b
    if not SMALL: torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    # ② 本番の大きさ
    t = time.time(); print("本番の大きさを組んでいます（2分ほど・RAM 7GB ほど）", flush=True); N = G.Net((G.small if SMALL else G.full)(seed=sd, dev="cpu", **FORM, **({} if SMALL else dict(lean=1, dz=3.5)))); s = B.Big(N, dev, compile=not SMALL, room=ROOM); p0 = B.pins(N, np.random.default_rng(1))
    for _ in range(8): N.step(p0)                                         # 始めの一斉の撃ちを過ごさせてから照らす
    if not SMALL: print("計算の核を作っています（初めてだけ 数分）", flush=True); s.tune(os.path.join(os.path.dirname(O), "big_下書き.json"), say=P); s.capture(draw=(False, True))
    ok = B.check(N, s, 3, P); N.c["learn"] = 0; ok = B.check(N, s, 2, P) and ok; N.c["learn"] = 1
    if not ok: sys.exit("⚠️ 本番の大きさで GPU の答えが写しと合いません。ここまでの字をそのまま貼ってください")
    s.put(N); [v.zero_() for v in s.cntr.values()]; del N.w, N.tag, N.recv, N.bun, N.hin; dz = s.c.get("dz", 1.); s.ents_uv = [np.asarray(next(e for e in N.ent if e["name"] == "目")[k_]) for k_ in "uv"]
    P(f"体 {s.n:,}・入口 {s.nx:,}・線 {s.E:,}本・組み立て {time.time() - t:.0f}秒・1周の箱 {s.C1:,}本"); P(f"  ここまで {use(T0, C0)}")
    E_, V = s.c["ears"], s.c["eyes"]; q = np.random.default_rng(sd + 50); sym = (q.random((8, 40)) < .25).astype(float); seq = q.integers(8, size=(6, 6)); pic = {"細かい": (q.random((6, V)) < .2).astype(float)}; PIN = {}
    e_ = s.ents_uv; gp = np.random.default_rng(sd + 51); m_ = PIC or 400; cx, cy = gp.random((2, m_)); ax, ay = .35 * s.c["W"], .72 * s.c["H"]; lab = np.concatenate([(((e_[0][i:i + 4000, None] - cx) * ax) ** 2 + ((e_[1][i:i + 4000, None] - cy) * ay) ** 2).argmin(1) for i in range(0, V, 4000)]); pic["粗い"] = (gp.random((6, m_)) < .2).astype(float)[:, lab]; now = ["粗い" if PIC else "細かい"]
    def pin(w, v, j):                                                     # 名前 w の j 番目の音・絵 v（−1 ＝ 無し）
        k = (now[0], w, v, j if j < 6 else 9)
        if k not in PIN: b_ = sym[seq[w][j]] if w >= 0 and j < 6 else np.zeros(40); PIN[k] = torch.tensor(np.r_[2 + 58 * np.repeat(b_, E_ // 40), 1 + 25 * (pic[now[0]][v] if v >= 0 else np.zeros(V))] * G.DT / 1000, dtype=torch.float32, device=s.dev)
        return PIN[k]
    SEE = os.environ.get("SEE", "").split(); F = genten_film.Film(s, f"{O}/見る{'くらべ' if SEE else ''}.html", f"{'小さい網' if SMALL else '本番の大きさ'}・{'案8' if TOI else '案7'}・乱数 {sd}（{time.strftime('%m-%d %H:%M')}）", port=int(os.environ.get("VIEW", 8770)), dz=dz, ents=N.ent); kd = ["測る"]
    if F.url: P(f"いまの発火と視界は ブラウザで {F.url}（この PC の中だけ）")
    H, base, rep_ = [], [None], torch.as_tensor(s.cls == G.REP, device=s.dev)
    def go(p):
        t1 = time.perf_counter(); y = s.step(p); F.push(y, p); H.append((s.dt or time.perf_counter() - t1) * 1000)
        if base[0] and len(H) % 20 == 0 and np.median(H[-9:]) > max(2.5 * base[0], 80): raise RuntimeError(f"1歩が はじめの 2.5倍より遅くなったので止めました（{np.median(H[-9:]):.1f}ms）")
        return y
    pt = f"{O}/net.pt"; done = 0.
    if os.path.exists(pt) and "FRESH" not in os.environ and not WHY: d = torch.load(pt, weights_only=True); s.restore(d["net"]); done = d["sec"]; P(f"前の続き（{done / 60:.0f}分まで育てた網）から")
    else:
        keep = s.state()
        k0 = {k: int(v) for k, v in s.cntr.items()}; n_ = 60 if SMALL else 300
        for i in range(n_): go(pin(i // 72 % 6, i // 72 % 6, i // 9 % 8))
        r = np.array(H[n_ // 5:]); c = {k: int(v) - k0[k] for k, v in s.cntr.items()}; P(f"1歩 平均 {r.mean():.2f}ms・中央 {np.median(r):.2f}ms・95% {np.percentile(r, 95):.2f}ms（平均で 実時間 10.67ms の {r.mean() / G.STEP * 100:.0f}%、休み込み {r.mean() / G.STEP / DUTY * 100:.0f}%）・届けた線 {c['lines'] / n_:,.0f}本／歩・次の周へ回した送り手 {c['carry']}・海馬の取りこぼし {c['lost']}" + ("" if SMALL else f"・VRAM 使用の山 {torch.cuda.max_memory_allocated() / 2**30:.2f}GiB・取り置き {torch.cuda.max_memory_reserved() / 2**30:.2f}GiB")); s.restore(keep); H.clear(); base[0] = None; P("  箱の選ばれ方（届ける・もう一度・海馬へ・海馬から の 小さい順）" + "・".join("/".join(str(s.pick.get((b_, k_), 0)) for k_ in range(len(s.sz[b_]))) for b_ in range(4))); P("  内わけ：" + s.prof(lambda i: s.step(pin(0, 0, i // 9 % 8)), 40)); s.restore(keep)
    if os.environ.get("ONLY") == "speed": return
    # ③ 暮らし
    rep = np.flatnonzero(s.cls == G.REP); rt = torch.as_tensor(rep, device=s.dev); dp = s.depth[rep] / dz; L_ = s.side[rep] == 0; Z = [("耳のそば", L_ & (dp <= .5)), ("耳側の手前", L_ & (dp > .5) & (dp <= 6)), ("耳側の中", L_ & (dp > 6) & (dp <= 11.5)), ("奥", dp > 11.5), ("目側の中", ~L_ & (dp > 6) & (dp <= 11.5)), ("目側の手前", ~L_ & (dp > .5) & (dp <= 6)), ("目のそば", ~L_ & (dp <= .5))]
    sec_ = [0.]
    def show(kind, g):
        o = np.concatenate([g.permutation(6) for _ in range(RP)]); C = []
        for i_, w in enumerate(o):
            a = torch.zeros(len(rep), device=s.dev); F.mark(f"単語{w + 1}を{kind}", sec_[0], i_ < 6, kd[0])
            for k in range(72): a += go(pin(w, -1, k // 9) if kind == "聞く" else pin(-1, w, k // 9))[rt]
            C.append(a)
        return torch.stack(C).cpu().numpy(), o
    def cen(C, l, m, d): M = np.stack([((C[l == q_] - m) / d).mean(0) for q_ in range(6)]); return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    def dec(C, l):
        n = 0
        for k in range(RP): t = np.arange(len(l)) // 6 == k; a = ~t; m, d = C[a].mean(0), C[a].std(0) + .5; n += (((C[t] - m) / d @ cen(C[a], l[a], m, d).T).argmax(1) == l[t]).sum()
        return n / len(l)
    cross = lambda A1, l1, A2, l2: float(np.mean([(((Q - Q.mean(0)) / (Q.std(0) + .5) @ cen(P_, p_, P_.mean(0), P_.std(0) + .5).T).argmax(1) == q_).mean() for P_, p_, Q, q_ in ((A1, l1, A2, l2), (A2, l2, A1, l1))]))
    def vary(C, l, z): X_ = C[:, z]; v = np.mean([X_[l == q_].var(0, ddof=1) for q_ in range(6)], 0); m = X_.mean(0); k = m > .05; return float(v[k].sum() / max(m[k].sum(), 1e-9))      # genten_run_rule の「毎回のばらつき ÷ 平均」と同じ式（1回の長さは 72歩）
    def test(sec):
        base[0] = None; sec_[0] = sec; s.c["learn"] = 0; g = np.random.default_rng(999); a, la = show("聞く", g); b, lb = show("見る", g); s.c["learn"] = 1; P(f"■ {sec / 60:g}分  聞いて／見て／結びつき（6択 ＝ .17）・毎回のばらつき（散り ÷ 平均）")
        for nm, z in Z: P(f"   {nm}（{int(z.sum()):,}体） {dec(a[:, z], la):.2f}／{dec(b[:, z], lb):.2f}／{cross(a[:, z], la, b[:, z], lb):.2f}・ばらつき {(vary(a, la, z) + vary(b, lb, z)) / 2:.1f}")
        P(f"   表現の体 平均 {(a.mean() + b.mean()) / 2 / (72 / st):.2f}Hz・一度も撃たない体 {((a.sum(0) + b.sum(0)) == 0).mean():.0%}"); F.save(); z = Z[3][1]; return dec(a[:, z], la), dec(b[:, z], lb), (vary(a, la, z) + vary(b, lb, z)) / 2
    def live(a, b, g):
        c0 = {k: int(v) for k, v in s.cntr.items()}; hot = 0; n = int((b - a) * st); t1 = time.time(); c1 = time.process_time(); acc_ = torch.zeros((), device=s.dev); top = 0.; base[0] = None; h0 = len(H)
        for i in range(n):
            if i % 72 == 0: w = int(g.integers(6)); F.mark(f"単語{w + 1}（音と絵を一緒に）", a + i / st, i // 72 % 20 == 0)
            if i == 400: base[0] = float(np.median(H[h0 + 100:h0 + 400]))
            y = go(pin(w, w, i // 9 % 8)); acc_ += y[:s.n][rep_].mean()
            if (i + 1) % 100 == 0:
                hz = float(acc_) / 100 * st; acc_.zero_(); top = max(top, hz); hot = hot + 1 if hz > 40 or hz != hz else 0
                if hot >= 5: raise Hot(f"表現の体が 5秒より長く {hz:.0f}Hz を越えたので止めました")
                print(f"\r  網の中 {(a + (i + 1) / st) / 60:.1f}分・いま {hz:.1f}Hz・1歩 {np.median(H[-100:]):.1f}ms・あと 約{(n - i) * (time.time() - t1) / (i + 1) / 60:.0f}分   ", end="", flush=True)
        c = {k: int(v) - c0[k] for k, v in s.cntr.items()}; P(f"  {a / 60:g}〜{b / 60:g}分：1歩 平均 {np.mean(H[-n:]):.2f}ms・いちばん上がった1秒 {top:.1f}Hz・次の周へ回した送り手 {c['carry']:,}・海馬の取りこぼし {c['lost']:,}・付け替え {c['swap']:,}本"); P(f"  この間 {use(t1, c1)}")
    g = np.random.default_rng([sd + 7, int(done)]); T = [x for x in (120., 240., 360., 480., 600., 1800., 3600., 7200.) if x < MIN * 60] + [MIN * 60]; T = [x for x in T if x > done]
    if SEE:
        for p_ in SEE: d = torch.load(os.path.expanduser(p_), weights_only=True); s.restore(d["net"]); kd[0] = f"{d['sec'] / 60:.0f}分の網"; P(f"— {p_}"); test(d["sec"])
        P(f"見る：{F.path}（{F.save():.0f}MB）"); return
    if WHY:
        T1 = time.time(); old = f"{O0}_{sd}/net_2分.pt"; NF = ("表現 → 表現（近く）", "表現 → 表現（遠く）"); m2, m4 = (120., 240.) if not SMALL else (1., 2.); R = {}; ln = lambda: " ／ ".join(f"{k} {a_:.2f}/{b_:.2f}・{v_:.1f}" for k, (a_, b_, v_) in R.items())
        P("① 見える絵で 始めから 4分。前の（ぼやけた）絵では 奥の 聞いて/見て・ばらつき：2分 .43/.43・0.5 → 4分 .17/.27・1.9"); R["0分"] = test(0); live(0., m2, g); R["2分"] = test(m2); base2 = s.state(); torch.save(dict(net=base2, sec=m2), f"{O}/net_2分.pt")
        try: live(m2, m4, g); R["4分（何も止めない）"] = test(m4)
        except Hot as e: P("⚠️", e); R["4分（何も止めない）"] = (0., 0., 99.)
        v2, v4 = R["2分"][2], R["4分（何も止めない）"][2]; bad = v4 > max(1., 2 * v2); P(f"  ⇒ 見える絵で {'崩れる' if bad else '4分では 崩れない'}（奥のばらつき {v2:.1f} → {v4:.1f}）")
        if bad: P("② この網の 2分の姿から、一枚の横の線を 1つずつ止めて 4分まで")
        elif os.path.exists(old): base2 = torch.load(old, weights_only=True)["net"]; now[0] = "細かい"; P("② 崩れることが分かっている 前の絵の 2分の網から、一枚の横の線を 1つずつ止めて 4分まで。比べる相手 ＝ 4分 .17/.27・1.9")
        else: base2 = None; P(f"② 前の絵の 2分の網（{old}）が無いので 飛ばします")
        for nm, a in (("近く・遠くの学びを止める", dict(names=NF)), ("近く・遠くの付け替えだけ止める", dict(noswap=NF)), ("近くの学びだけ止める", dict(names=NF[:1])), ("遠くの学びだけ止める", dict(names=NF[1:]))) if base2 else ():
            P(f"— {nm}"); kd[0] = nm; s.restore(base2); s.still(**a)
            try: live(m2, m4, np.random.default_rng([sd + 7, 120])); R[nm] = test(m4)
            except Hot as e: P("⚠️", e)
        P(f"まとめ（奥の 聞いて/見て・ばらつき。.17 ＝ でたらめ）：{ln()}"); P(f"おわり {time.strftime('%H:%M')}（①② で {(time.time() - T1) / 60:.0f}分）。書き先 {O}/結果.txt・見る {F.path}（{F.save():.0f}MB）"); return
    if not done: test(0)
    for x in T: live(done, x, g); done = x; test(x); torch.save(dict(net=s.state(), sec=done), pt + "_"); os.replace(pt + "_", pt); (shutil.copyfile(pt, f"{O}/net_2分.pt") if x == min(120., MIN * 60) else None)
    P(f"おわり {time.strftime('%H:%M')}。書き先 {O}/結果.txt・見る {F.path}（{F.save():.0f}MB）")


try: main()
except KeyboardInterrupt: P("止めました"); sys.exit(1)
except RuntimeError as e: P("⚠️", str(e)[:1500]); sys.exit(1)
