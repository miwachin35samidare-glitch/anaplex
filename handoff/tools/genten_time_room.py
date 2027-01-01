"""genten_time_room — 網の1歩が なぜ 大晦日（平均 8.95ms）より遅いかを 短く測る（みわ 01-02 08:30「先に短く測って」）
  python3 genten_time_room.py [歩数 500]     ふだんの網を組み（1分ほど）、同じ姿から 6回、500歩ずつ。何も上書きしない。SMALL=1 で 小さい網（CPU、通しの確かめ）
  1 いまの形（部屋＝同じプログラムの別の糸・部屋の動画・発火の絵・撃ちの書き留め） 2 動画と絵と書き留めなし 3 網だけ（2 の入力をそのまま） 4 2 の部屋を 別のプログラムに 5 網だけ・育つ前の網（撃ちが少ない） 6 1 をもう一度（順番や熱のせいでないかの確かめ）
  残り待ち ＝ 前の歩で GPU に頼んだ 絵や書き留めの計算が 終わるのを待つ時間（genten_run_room の「網」には これも入っている）"""
import os, sys, time
import numpy as np


def room(seed, outs, n, u, v, ears, th):
    import genten_avatar as AV, genten_body as BD, genten_room as M
    R = M.Room(seed, hour=14.); R.cloud, R.rain, R.wind = .2, 0., .2; R.goal = (.2, 0., .2); R.next_w = 1e9; b = BD.Body(R, outs, n, u, v, ears, seed=seed, fake=True); R.partner = AV.Partner(R, seed=seed, voice=AV.Voice(url="http://127.0.0.1:1")); b.core.th = th; return R, b


def work(a, mem, sem, stop):
    """別のプログラムの側：体を動かす → 反射 → 次の光と音"""
    R, b = room(*a); ef, af, pu, o = (np.frombuffer(m, np.float32) for m in mem); go, d1, d2 = sem; x = b.sense(); ef[:], af[:] = x; d2.release()
    while True:
        go.acquire()
        if stop.value: return
        b.act(o.astype(float)); pu[:] = b.drive(); d1.release(); ef[:], af[:] = b.sense(); d2.release()


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500; sys.argv = sys.argv[:1]
    import multiprocessing as mp, torch, genten_net_gpu as B, genten_net_try as G, genten_run_room as RR, genten_film, genten_room as M
    from concurrent.futures import ThreadPoolExecutor
    S, dev = RR.SMALL, RR.dev; t0 = time.time(); print("網を組んでいます（1〜3分）", flush=True); N = G.Net((G.small if S else G.full)(seed=0, dev="cpu", **RR.FORM, **({} if S else dict(lean=1, dz=3.5)))); s = B.Big(N, dev, compile=not S, room=5); p0 = B.pins(N, np.random.default_rng(1)); [N.step(p0) for _ in range(8)]
    if not S: s.tune(os.path.join(os.path.dirname(RR.O), "big_下書き.json"), say=print); s.capture(learn=(True,), draw=(False, True))
    s.put(N); e = next(e for e in N.ent if e["name"] == "目"); ent = N.ent; a = (0, s.outs, s.n, np.asarray(e["u"]), np.asarray(e["v"]), s.c["ears"], 55. if S else 40.); rep = torch.as_tensor(np.flatnonzero(s.cls == G.REP), device=s.dev); rd = lambda: RR.Read(s, N, s.c.get('dz', 1.)); del N.w, N.tag, N.recv, N.bun, N.hin; young = s.state(); pt = f"{RR.O}/net.pt"
    if os.path.exists(pt): d = torch.load(pt, weights_only=True); s.restore(d["net"]); print(f"  {d['sec'] / 60:.0f}分 暮らした網を読んだ（読むだけ）")
    else: print("  ⚠️ 暮らした網が無いので、育つ前の網で測る")
    old = s.state(); Hz = G.DT / 1000; R, body = room(*a); oi = slice(body.a0, body.a0 + body.m); ex = ThreadPoolExecutor(1); print(f"  ここまで {time.time() - t0:.0f}秒・{n}歩ずつ", flush=True); ctx = mp.get_context("spawn"); rows = {}

    def pin(ef, af): return torch.cat([(2 + 58 * torch.from_numpy(af)) * Hz, (1 + 25 * torch.from_numpy(ef)) * Hz]).to(s.dev)

    def run(name, kind, state, full=False, tape=None):
        s.restore(state); cam = F = None
        if full: cam = RR.Cam(R, f"{td}/{len(rows)}.mp4"); F = genten_film.Film(s, f"{td}/x.html", "", dz=s.c.get('dz', 1.), ents=ent); F.eye = M.EyeView(body.eye); wr = rd(); pv = rv = None
        c0 = int(s.cntr["lines"]); T = []; out = []; se = [[], []]; hz = 0.; nx = body.sense() if kind == "糸" else None

        def sense(i): z = time.perf_counter(); x = body.sense(); se[int(body.k % 4 != 0)].append(time.perf_counter() - z); return x
        if kind == "別":
            m = [ctx.RawArray("f", k) for k in (s.c["eyes"], s.c["ears"], body.m, body.m)]; sem = [ctx.Semaphore(0) for _ in range(3)]; stop = ctx.Value("i", 0); w = ctx.Process(target=work, args=(a, m, sem, stop), daemon=True); w.start(); V = [np.frombuffer(x, np.float32) for x in m]; push = np.zeros(body.m, np.float32); sem[2].acquire(timeout=60); ef, af = V[0].copy(), V[1].copy()
        for k in range(n):
            z0 = time.perf_counter()
            if kind == "糸":
                ef, af = nx; raw = body.raw; push = body.drive().copy()
                if cam: cam.step(k, body.sound, [])
                fu = ex.submit(sense, k); out.append((ef, af, push))
            elif kind == "なし": ef, af, push = tape[k]
            z1 = time.perf_counter(); p = pin(ef, af); s.push[oi] = torch.from_numpy(push).to(s.dev); zb = time.perf_counter(); s.guard.sync() if s.guard else None; za = time.perf_counter(); y = s.step(p); z2 = time.perf_counter(); net = s.dt if s.guard else z2 - za
            if F: pv, rv = (p, raw) if k % 4 == 0 else (pv, rv); F.mark("", k / 94, False) if k % 72 == 0 else None; F.push(y, pv, rv)
            o = y[oi].cpu().numpy(); z3 = time.perf_counter(); wait = 0.
            if kind == "糸": nx = fu.result(); wait = time.perf_counter() - z3; body.act(o)
            if F: wr.step(k, y, ["何もない時"] if k % 200 == 0 else [])
            if kind == "別": V[3][:] = o; sem[2].acquire() if k else None; wait = time.perf_counter() - z3; ef, af = V[0].copy(), V[1].copy(); sem[0].release(); sem[1].acquire(); push = V[2].copy()
            T.append((time.perf_counter() - z0, net, z2 - za - net, za - zb, wait))
            if k % 10 == 0: hz += float(y[rep].mean()) / (n / 10) * 1000 / G.STEP
        if cam: cam.close()
        if kind == "別": stop.value = 1; sem[0].release(); w.join(10); w.is_alive() and w.terminate()
        T = np.array(T[60:]) * 1000; m = T.mean(0); rows[name] = m; print(f"  {name:　<16} 1歩 {m[0]:5.1f}ms ＝ 網の計算 {m[1]:5.1f}（中央 {np.median(T[:, 1]):.1f}）・休み {m[2]:.1f}・残り待ち {m[3]:.1f}・部屋を待つ {m[4]:.1f}・ほか {m[0] - m[1:].sum():.1f} ／ 届けた線 1歩 {(int(s.cntr['lines']) - c0) / n / 1e6:.2f}百万・表現 {hz:.1f}Hz" + (f" ／ 部屋の計算 目を描く歩 {np.mean(se[0]) * 1000:.1f}ms・ほか {np.mean(se[1]) * 1000:.1f}ms" if se[0] else ""), flush=True); return out
    print("■ 測り（始めの60歩は 数えない）", flush=True); import tempfile, shutil; td = tempfile.mkdtemp()
    try:
        run("1 いまの形", "糸", old, full=True); tape = run("2 絵と書き留めなし", "糸", old); run("3 網だけ", "なし", old, tape=tape); run("4 2の部屋を別のプログラム", "別", old); run("5 網だけ・育つ前", "なし", young, tape=tape); run("6 1をもう一度", "糸", old, full=True)
    finally: shutil.rmtree(td, ignore_errors=True)
    print(f"おわり {time.time() - t0:.0f}秒", flush=True)


if __name__ == "__main__": main()
